//! Additive gradient wire conversion and bounded borrowed checks.
//! Content binding is not a native replay or a derivative error certificate.
use super::{Ctx, Input, Molecule, Owned, Result, digest, invalid, selection_report};
use crate::interaction::{
    CONVENTION as SOURCE_CONVENTION, InteractionInfo, InteractionSpec, OMISSION,
};
use qemicore_common::schema::{
    interaction_nuclear::{Geometry, Journal, Payload, Record},
    result::{CalcResult, GradientBlock, Status},
};

#[cfg(test)]
mod tests;

const CONVENTION: &str = "retained-nuclear-wire/1";
const RECORD: &str = "retained-nuclear-wire-displacement/1";

/// Keep the journal's parent reservation through conversion and attachment.
pub(in crate::interaction::nuclear_energy) struct Bound {
    pub(in crate::interaction::nuclear_energy) block: GradientBlock,
    pub(in crate::interaction::nuclear_energy) memory: Ctx,
}

fn geometry(mol: &Molecule) -> Geometry {
    Geometry {
        atomic_numbers: mol.atoms.iter().map(|a| a.z).collect(),
        positions_bohr: mol
            .atoms
            .iter()
            .map(|a| [a.position.x, a.position.y, a.position.z])
            .collect(),
        charge: mol.charge,
        multiplicity: mol.multiplicity,
    }
}

fn primary_hash(ctx: &Ctx, result: &CalcResult) -> Result<String> {
    if result.status == Status::Fail
        || result.error.is_some()
        || !result.diag.converged
        || !energy_valid(&result.energy)
        || !result.diag.residual.is_finite()
    {
        return Err(invalid(
            "retained gradient requires a completed primary energy",
        ));
    }
    primary_payload_hash(ctx, result)
}

/// Hash completed primary data independently of the enclosing task's status.
/// The gradient producer/checker validates electronic success separately;
/// optimization may later report its own cycle-limit failure.
pub(in crate::interaction::nuclear_energy) fn primary_payload_hash(
    ctx: &Ctx,
    result: &CalcResult,
) -> Result<String> {
    digest::hash(
        ctx,
        &(
            &result.energy,
            &result.correlation,
            &result.diag,
            &result.warnings,
            &result.factorization,
        ),
        "retained-nuclear-primary/1",
    )
}

/// Move large source histories, never clone them. Returned data precedes its
/// owner in drop order, including cancellation and serialization failures.
pub(in crate::interaction::nuclear_energy) fn bind(
    ctx: &Ctx,
    primary: &CalcResult,
    native: Owned,
) -> Result<Bound> {
    ctx.check_cancelled()?;
    // Declaration order is deliberate: every moved/converted payload must drop
    // before this owner on any subsequent fallible operation.
    let memory = native.memory;
    let native = native.journal;
    if primary.run.id != native.primary_request_hash[..8]
        || primary.gradient.is_some()
        || primary
            .factorization
            .as_ref()
            .and_then(|f| f.interaction.as_ref())
            .and_then(|s| s.properties.as_ref())
            .is_none_or(|p| p.request_hash != native.primary_request_hash)
    {
        return Err(invalid(
            "retained stencil primary identity or attachment mismatch",
        ));
    }
    let primary_payload_hash = primary_hash(ctx, primary)?;
    let mut records = Vec::with_capacity(native.records.len());
    for row in native.records {
        ctx.check_cancelled()?;
        let p = row.payload;
        let payload = Payload {
            atom: p.atom,
            axis: p.axis,
            positive: p.positive,
            geometry: geometry(&p.geometry),
            energy: p.energy,
            correlation: p.correlation,
            diagnostics: p.diagnostics,
            warnings: p.warnings,
            source: p.source,
            reference: p.reference,
            density_hash: p.density_hash,
        };
        let hash = digest::hash(ctx, &payload, RECORD)?;
        records.push(Record { payload, hash });
    }
    let max_component = native.gradient.max_component();
    let net = native.gradient.net_gradient();
    let mut block = GradientBlock {
        charges: None,
        learned: None,
        retained: Some(Box::new(Journal {
            convention: CONVENTION.into(),
            primary_request_hash: native.primary_request_hash,
            primary_payload_hash,
            primary_geometry: geometry(&native.primary_geometry),
            records,
            report_hash: String::new(),
            limitations: super::LIMITS.into(),
        })),
        method: "finite-difference".into(),
        step: Some(native.gradient.step),
        components: native.gradient.components,
        max_component,
        net,
    };
    let hash = report_hash(ctx, &block)?;
    block
        .retained
        .as_mut()
        .expect("created journal")
        .report_hash = hash;
    ctx.check_cancelled()?;
    Ok(Bound { block, memory })
}

pub(in crate::interaction::nuclear_energy) fn report_hash(
    ctx: &Ctx,
    block: &GradientBlock,
) -> Result<String> {
    let j = block
        .retained
        .as_ref()
        .ok_or_else(|| invalid("missing retained gradient journal"))?;
    let components: Vec<_> = block
        .components
        .iter()
        .map(|c| c.map(f64::to_bits))
        .collect();
    let rows: Vec<_> = j.records.iter().map(|r| &r.hash).collect();
    digest::hash(
        ctx,
        &(
            &j.convention,
            &j.primary_request_hash,
            &j.primary_payload_hash,
            &j.primary_geometry,
            &block.method,
            block.step.map(f64::to_bits),
            components,
            block.max_component.to_bits(),
            block.net.map(f64::to_bits),
            rows,
            &j.limitations,
        ),
        CONVENTION,
    )
}

fn hash(value: &str) -> bool {
    value.len() == 64 && value.bytes().all(|c| c.is_ascii_hexdigit())
}

fn same_geometry(
    value: &Geometry,
    primary: &Molecule,
    change: Option<(usize, usize, f64)>,
) -> bool {
    value.charge == primary.charge
        && value.multiplicity == primary.multiplicity
        && value.atomic_numbers.len() == primary.len()
        && value.positions_bohr.len() == primary.len()
        && primary.atoms.iter().enumerate().all(|(i, atom)| {
            if value.atomic_numbers[i] != atom.z {
                return false;
            }
            let before = [atom.position.x, atom.position.y, atom.position.z];
            before.iter().enumerate().all(|(axis, &old)| {
                let expected =
                    if let Some((_, _, delta)) = change.filter(|(a, d, _)| *a == i && *d == axis) {
                        let moved = old + delta;
                        if moved.to_bits() == old.to_bits() {
                            return false;
                        }
                        moved
                    } else {
                        old
                    };
                expected.is_finite()
                    && value.positions_bohr[i][axis].to_bits() == expected.to_bits()
            })
        })
}

/// No cloned payload or recursive source metadata before these bounds pass.
fn source_bounded(s: &InteractionInfo, input: &Input<'_>) -> bool {
    let n = input.basis.n_functions();
    if s.family.is_some()
        || s.resource.is_some()
        || s.properties.is_some()
        || s.convention != SOURCE_CONVENTION
        || s.limitations != OMISSION
        || Some(&s.request) != input.spec.engine.interaction.as_ref()
        || !hash(&s.basis_hash)
        || !hash(&s.retained_hash)
        || s.source_rank > n * n
        || !s.source_residual_trace.is_finite()
        || s.source_residual_trace < 0.
    {
        return false;
    }
    match &s.request {
        InteractionSpec::Automatic { .. } => false,
        InteractionSpec::Spectral { .. } => {
            s.thc.is_none()
                && s.selection.is_none()
                && s.spectral_eigenvectors
                    .is_some_and(|v| v <= n * s.source_rank.max(1))
        }
        InteractionSpec::Thc { max_iterations, .. } => {
            s.spectral_eigenvectors.is_none()
                && selection_report::bounded(s)
                && s.thc.as_ref().is_some_and(|f| {
                    matches!(
                        f.stop.as_str(),
                        "residual_target"
                            | "stationary"
                            | "iteration_limit"
                            | "line_search_stalled"
                    ) && !f.loss_history.is_empty()
                        && f.loss_history.len() <= max_iterations.unwrap_or(0) + 1
                        && f.loss_history.len() <= 10_001
                        && f.loss_history.iter().all(|v| v.is_finite() && *v >= 0.)
                        && [
                            f.relative_residual,
                            f.factor_relative_residual,
                            f.gradient_norm,
                            f.metric_ratio,
                        ]
                        .iter()
                        .all(|v| v.is_finite() && *v >= 0.)
                        && f.metric_ratio > 0.
                        && f.metric_ratio <= 1.
                })
        }
    }
}

fn energy_valid(e: &qemicore_common::schema::result::Energies) -> bool {
    [e.total, e.scf, e.nuclear].iter().all(|v| v.is_finite())
        && e.correlation.is_none_or(f64::is_finite)
        && e.total.to_bits() == e.correlation.map_or(e.scf, |c| e.scf + c).to_bits()
}

fn payload_bounded(p: &Payload, input: &Input<'_>) -> bool {
    let e = &p.energy;
    let d = &p.diagnostics;
    let reference = if input.spec.method.method == "ROHF" {
        "rohf"
    } else if input.spec.method.method == "UHF" || input.mol.multiplicity != 1 {
        "unrestricted"
    } else {
        "restricted"
    };
    if !energy_valid(e)
        || !d.residual.is_finite()
        || !d.converged
        || d.iterations == 0
        || d.iterations > input.resolved.scf.max_iterations
        || d.residual < 0.
        || [
            d.homo,
            d.lumo,
            d.xc_electrons,
            d.s_squared,
            d.s_squared_exact,
        ]
        .iter()
        .flatten()
        .any(|v| !v.is_finite())
        || p.reference != reference
        || !hash(&p.density_hash)
        || p.warnings.len() > 512
        || p.warnings
            .iter()
            .any(|w| w.code.len() > 256 || w.stage.len() > 1024 || w.message.len() > 65_536)
        || !source_bounded(&p.source, input)
    {
        return false;
    }
    if input.spec.method.method != "MP2" {
        return p.correlation.is_none() && e.correlation.is_none();
    }
    let Some(c) = &p.correlation else {
        return false;
    };
    e.correlation.is_some()
        && c.frozen_core == input.resolved.frozen_core
        && [c.same_spin, c.opposite_spin, c.smallest_denominator]
            .iter()
            .all(|v| v.is_finite())
        && match (&c.fno, input.resolved.fno_threshold) {
            (None, None) => true,
            (Some(f), Some(t)) => {
                f.threshold.to_bits() == t.to_bits()
                    && f.kept
                        .checked_add(f.discarded)
                        .is_some_and(|v| v <= input.basis.n_functions())
                    && [f.discarded_occupation, f.full_correlation, f.correction]
                        .iter()
                        .all(|v| v.is_finite())
            }
            _ => false,
        }
}

/// A borrowed internally consistent block, not a certificate of native origin.
pub(in crate::interaction::nuclear_energy) struct Checked<'a>(&'a GradientBlock);

impl Checked<'_> {
    /// `fresh` must come from an independent complete native evaluation under
    /// this request. Rebinding altered values alone cannot satisfy this check.
    pub(in crate::interaction::nuclear_energy) fn matches_native(
        &self,
        ctx: &Ctx,
        input: &Input<'_>,
        primary: &CalcResult,
        fresh: &GradientBlock,
    ) -> Result<bool> {
        let other = check(ctx, input, primary, fresh)?;
        Ok(self.0.retained.as_ref().expect("checked").report_hash
            == other.0.retained.as_ref().expect("checked").report_hash)
    }
}

/// Validate bounded structure/arithmetic and bindings without copying untrusted
/// source histories. `primary` is the separately validated primary energy.
pub(in crate::interaction::nuclear_energy) fn check<'a>(
    ctx: &Ctx,
    input: &Input<'_>,
    primary: &CalcResult,
    block: &'a GradientBlock,
) -> Result<Checked<'a>> {
    ctx.check_cancelled()?;
    let j = block
        .retained
        .as_ref()
        .ok_or_else(|| invalid("missing retained gradient journal"))?;
    let step = block
        .step
        .ok_or_else(|| invalid("missing retained gradient step"))?;
    if j.convention != CONVENTION
        || j.limitations != super::LIMITS
        || !hash(&j.primary_request_hash)
        || !hash(&j.primary_payload_hash)
        || !hash(&j.report_hash)
        || j.primary_request_hash != input.spec.content_hash()?.to_hex()
        || j.primary_payload_hash != primary_hash(ctx, primary)?
        || !same_geometry(&j.primary_geometry, &input.mol, None)
        || block.method != "finite-difference"
        || !step.is_finite()
        || step <= 0.
        || !(2. * step).is_finite()
        || j.records.len() != 6 * input.mol.len()
        || block.components.len() != input.mol.len()
        || block.components.iter().flatten().any(|v| !v.is_finite())
    {
        return Err(invalid("retained gradient header/shape mismatch"));
    }
    for (index, row) in j.records.iter().enumerate() {
        ctx.check_cancelled()?;
        let p = &row.payload;
        let positive = index.is_multiple_of(2);
        if (p.atom, p.axis, p.positive) != (index / 6, (index / 2) % 3, positive)
            || !same_geometry(
                &p.geometry,
                &input.mol,
                Some((p.atom, p.axis, if positive { step } else { -step })),
            )
            || !hash(&row.hash)
            || !payload_bounded(p, input)
            || row.hash != digest::hash(ctx, p, RECORD)?
        {
            return Err(invalid(
                "retained displacement order/geometry/payload mismatch",
            ));
        }
    }
    for (index, pair) in j.records.chunks_exact(2).enumerate() {
        let value = (pair[0].payload.energy.total - pair[1].payload.energy.total) / (2. * step);
        if !value.is_finite() || block.components[index / 3][index % 3].to_bits() != value.to_bits()
        {
            return Err(invalid(
                "retained gradient does not differentiate recorded total energies",
            ));
        }
    }
    let gradient = qemicore_scf::grad::numerical::Gradient {
        components: block.components.clone(),
        step,
    };
    let net = gradient.net_gradient();
    if !net.iter().all(|v| v.is_finite())
        || block.net.map(f64::to_bits) != net.map(f64::to_bits)
        || block.max_component.to_bits() != gradient.max_component().to_bits()
        || j.report_hash != report_hash(ctx, block)?
    {
        return Err(invalid("retained gradient summary/report binding mismatch"));
    }
    ctx.check_cancelled()?;
    Ok(Checked(block))
}
