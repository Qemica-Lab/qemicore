//! Bounded request/source/reference/payload binding; full audit still recomputes.
use super::super::{invalid, properties, resource::digest};
use super::{ALGORITHM, Ctx, Input, LIMITS, Polarizability, Result, Solved, cphf, requested};
use qemicore_common::schema::{
    interaction::{InteractionInfo, InteractionProperties, InteractionResponse},
    job::JobSpec,
    result::{CalcResult, HartreeFockResponseBlock, PolarizabilityBlock},
};

pub(in crate::interaction) fn attach(
    ctx: &Ctx,
    input: &Input<'_>,
    source: &InteractionInfo,
    binding: &mut InteractionProperties,
    result: &mut CalcResult,
    solved: Solved,
) -> Result<()> {
    ctx.check_cancelled()?;
    if !requested(&input.spec) {
        return Err(invalid(
            "response attachment requires a polarizability request",
        ));
    }
    let p = solved.polarizability;
    let block = PolarizabilityBlock {
        method: "analytic".into(),
        iterations: Some(solved.raw.iterations.clone()),
        kohn_sham: None,
        au: p.tensor_au,
        isotropic_au: p.isotropic(),
        anisotropy_au: p.anisotropy(),
        field_au: 0.,
        asymmetry: p.asymmetry,
    };
    let mut response = InteractionResponse {
        frame_hash: solved.frame_hash,
        electronic: HartreeFockResponseBlock {
            algorithm: ALGORITHM.into(),
            reference: solved.reference.into(),
            raw_au: std::array::from_fn(|i| std::array::from_fn(|j| solved.raw.tensor[i][j])),
            iterations: solved.raw.iterations,
            relative_residual: solved.raw.residual,
            tolerance: cphf::TOLERANCE,
        },
        report_hash: String::new(),
        limitations: LIMITS.into(),
    };
    response.report_hash = report_hash(ctx, source, binding, &response, &block)?;
    binding.response = Some(response);
    binding.report_hash = properties::report_hash(
        ctx,
        source,
        binding,
        result
            .props
            .as_ref()
            .ok_or_else(|| invalid("missing retained reference properties"))?,
    )?;
    result.polarizability = Some(block);
    Ok(())
}

pub(super) fn report_hash(
    ctx: &Ctx,
    source: &InteractionInfo,
    binding: &InteractionProperties,
    response: &InteractionResponse,
    block: &PolarizabilityBlock,
) -> Result<String> {
    digest::hash(
        ctx,
        &(
            &source.basis_hash,
            &source.retained_hash,
            &source.request,
            &binding.request_hash,
            &binding.density_hash,
            &response.frame_hash,
            &response.electronic,
            &response.limitations,
            block,
        ),
        "retained-static-response-report/1",
    )
}

fn hash_shape(value: &str) -> bool {
    value.len() == 64 && value.bytes().all(|b| b.is_ascii_hexdigit())
}

pub(in crate::interaction) fn current(
    ctx: &Ctx,
    result: &CalcResult,
    spec: &JobSpec,
    source: &InteractionInfo,
) -> bool {
    if result.hyperpolarizability.is_some() {
        return false;
    }
    let binding = source.properties.as_ref();
    if !requested(spec) {
        return result.polarizability.is_none() && binding.is_none_or(|p| p.response.is_none());
    }
    let (Some(binding), Some(block)) = (binding, result.polarizability.as_ref()) else {
        return false;
    };
    let Some(response) = binding.response.as_ref() else {
        return false;
    };
    let e = &response.electronic;
    let reference = if spec.method.method == "ROHF" {
        "ROHF"
    } else if spec.method.method == "UHF" || spec.mol.mult != 1 {
        "UHF"
    } else {
        "RHF"
    };
    if spec.engine.response.as_deref() != Some("analytic")
        || !["HF", "RHF", "UHF", "ROHF"].contains(&spec.method.method.as_str())
        || response.limitations != LIMITS
        || !hash_shape(&response.frame_hash)
        || !hash_shape(&response.report_hash)
        || e.algorithm != ALGORITHM
        || e.reference != reference
        || e.iterations.len() != 3
        || e.iterations.iter().any(|&n| n > cphf::MAX_ITERATIONS)
        || e.tolerance.to_bits() != cphf::TOLERANCE.to_bits()
        || !e.relative_residual.is_finite()
        || !(0.0..=cphf::TOLERANCE).contains(&e.relative_residual)
        || e.raw_au.iter().flatten().any(|v| !v.is_finite())
        || block.method != "analytic"
        || block.field_au.to_bits() != 0
        || block.iterations.as_ref() != Some(&e.iterations)
        || block.kohn_sham.is_some()
        || block.au.iter().flatten().any(|v| !v.is_finite())
        || !block.asymmetry.is_finite()
        || !block.isotropic_au.is_finite()
        || !block.anisotropy_au.is_finite()
    {
        return false;
    }
    let mut asymmetry = 0.0_f64;
    for i in 0..3 {
        for j in 0..3 {
            if block.au[i][j].to_bits() != (0.5 * (e.raw_au[i][j] + e.raw_au[j][i])).to_bits() {
                return false;
            }
            asymmetry = asymmetry.max((e.raw_au[i][j] - e.raw_au[j][i]).abs());
        }
    }
    let p = Polarizability {
        tensor_au: block.au,
        field: 0.,
        asymmetry,
    };
    asymmetry.is_finite()
        && block.asymmetry.to_bits() == asymmetry.to_bits()
        && block.isotropic_au.to_bits() == p.isotropic().to_bits()
        && block.anisotropy_au.to_bits() == p.anisotropy().to_bits()
        && report_hash(ctx, source, binding, response, block)
            .is_ok_and(|h| h == response.report_hash)
}
