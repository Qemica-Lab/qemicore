use super::{
    CalcResult, Candidate, Ctx, EncodingInfo, Info, JobSpec, METHOD, MODEL, Result, Spec, count,
    encoding, invalid, native, selected, settings, stage,
};
use qemicore_common::schema::error_term::TermKind;

pub(crate) fn bind(
    ctx: &Ctx,
    rows: &mut [EncodingInfo],
    info: Option<&Info>,
    n: usize,
) -> Result<()> {
    let Some(c) = selected(info) else {
        return Ok(());
    };
    stage(ctx, "df_enclosed_job_binding")?;
    let row = rows
        .iter_mut()
        .find(|r| r.encoding == "double-factorization")
        .ok_or_else(|| invalid("selected DF row missing"))?;
    if let Some([root_bits, conditional_bits]) = c.preparation_bits {
        crate::resource_uniform::enclosure::attach(
            ctx,
            row,
            n,
            Spec {
                root_bits,
                conditional_bits,
            },
        )?;
    }
    check_selected(row, c)?;
    stage(ctx, "df_enclosed_job_binding_publish")
}
fn check_selected(row: &EncodingInfo, c: &Candidate) -> Result<()> {
    let e = row
        .df_operator_bound
        .as_ref()
        .ok_or_else(|| invalid("selected DF enclosure missing"))?;
    let op = c
        .operator
        .as_ref()
        .ok_or_else(|| invalid("selected DF evidence missing"))?;
    let counts = c
        .counts
        .ok_or_else(|| invalid("selected DF counts missing"))?;
    if c.outcome != "feasible"
        || e.threshold_ha.to_bits() != c.threshold_ha.to_bits()
        || e.coefficient_bits != c.coefficient_bits
        || e.rotation_bits != c.rotation_bits
        || e.orbitals != op.orbitals
        || row.rank != c.rank
        || row.eigenvectors != Some(c.eigenvectors)
        || row.lambda.to_bits() != op.lambda_ha.to_bits()
        || e.lambda_ha.to_bits() != op.lambda_ha.to_bits()
        || e.restored_total_ha.to_bits() != c.restored_total_ha.to_bits()
        || [e.scalar_upper_ha, e.one_body_upper_ha, e.two_body_upper_ha].map(f64::to_bits)
            != op.components_ha.map(f64::to_bits)
        || e.operator_norm_upper_ha.to_bits() != op.operator_norm_upper_ha.to_bits()
        || (
            row.toffolis_per_step,
            row.steps,
            row.toffolis,
            row.logical_qubits,
        ) != (
            counts.toffolis_per_step,
            counts.steps,
            counts.toffolis,
            counts.logical_qubits,
        )
        || row.budget.as_ref().is_none_or(|b| {
            b.terms
                .iter()
                .filter(|t| {
                    t.kind == TermKind::QpePrecision
                        && Some(t.magnitude().to_bits()) == c.qpe_precision_ha.map(f64::to_bits)
                })
                .count()
                != 1
        })
    {
        return Err(invalid("selected DF source/cost/allowance mismatch"));
    }
    let combined = if let Some(p) = &c.preparation {
        let u = row
            .uniform_preparation
            .as_ref()
            .and_then(|u| u.enclosure.as_ref())
            .ok_or_else(|| invalid("selected DF preparation missing"))?;
        if p.root != u.root
            || p.branches != u.branches
            || p.denominator != u.denominator
            || p.root_upper_ha.to_bits() != u.root_upper_ha.to_bits()
            || p.conditional_upper_ha.to_bits() != u.conditional_upper_ha.to_bits()
            || p.operator_norm_upper_ha.to_bits() != u.operator_norm_upper_ha.to_bits()
        {
            return Err(invalid("selected DF exact preparation mismatch"));
        }
        u.combined_minus_ha.max(u.combined_plus_ha)
    } else {
        if row.uniform_preparation.is_some() {
            return Err(invalid("unexpected DF finite preparation"));
        }
        e.combined_minus_ha.max(e.combined_plus_ha)
    };
    if Some(combined.to_bits()) != c.non_qpe_bound_ha.map(f64::to_bits) {
        return Err(invalid("selected DF total allowance mismatch"));
    }
    Ok(())
}

/// Declaration/selected-row guard only; native source replay precedes lookup.
pub(crate) fn current(ctx: &Ctx, result: &CalcResult, spec: &JobSpec) -> bool {
    let request = spec
        .task
        .encoding
        .as_ref()
        .and_then(|e| e.df_allocation.as_ref());
    let Some(resource) = &result.resource else {
        return request.is_none();
    };
    let Some(request) = request else {
        return resource.df_enclosed_allocation.is_none();
    };
    let Some(i) = &resource.df_enclosed_allocation else {
        return false;
    };
    let rotation = spec
        .task
        .encoding
        .as_ref()
        .and_then(|e| e.rotation_bits)
        .unwrap_or(encoding::DEFAULT_ROTATION_BITS);
    let Ok(s) = settings(request, rotation, i.prior_bound_ha) else {
        return false;
    };
    let Some(bound) = resource
        .active_space
        .as_ref()
        .and_then(|a| a.bound.as_ref())
    else {
        return false;
    };
    let Ok((prior, factors)) = crate::resource_active_bound::source_binding(bound) else {
        return false;
    };
    if ctx.check_cancelled().is_err()
        || resource.df_allocation.is_some()
        || i.method != METHOD
        || i.native_method != native::METHOD
        || i.model != MODEL
        || i.reference_factors != factors
        || i.prior_correction_ha.map(f64::to_bits)
            != [prior.combined_minus_ha, prior.combined_plus_ha].map(f64::to_bits)
        || i.prior_bound_ha.to_bits()
            != prior
                .combined_minus_ha
                .max(prior.combined_plus_ha)
                .to_bits()
        || i.target_ha.to_bits() != s.target.as_hartree().to_bits()
        || i.coefficient_bits != s.coefficient_bits
        || i.rotation_bits != s.rotation_bits
        || i.uniform_preparation
            != request
                .uniform_preparation
                .map(super::super::uniform::window_info)
        || i.thresholds_ha.len() != s.thresholds.len()
        || !i
            .thresholds_ha
            .iter()
            .zip(&s.thresholds)
            .all(|(a, b)| a.to_bits() == b.as_hartree().to_bits())
        || !count(&s).is_ok_and(|n| n == i.candidates.len() as u64)
    {
        return false;
    }
    let minimum = i
        .candidates
        .iter()
        .enumerate()
        .filter_map(|(index, c)| key(c).map(|k| (k, index)))
        .min_by_key(|(k, _)| *k)
        .map(|(_, index)| index);
    if i.selected != minimum {
        return false;
    }
    if let Some(c) = selected(Some(i)) {
        resource
            .encodings
            .iter()
            .find(|r| r.encoding == "double-factorization")
            .is_some_and(|row| row.model.contains(MODEL) && check_selected(row, c).is_ok())
    } else {
        true
    }
}
type Key = (u64, u64, u64, usize, usize, usize, u32, u32, u32, u32);
fn key(c: &Candidate) -> Option<Key> {
    let v = c.counts?;
    let p = c.preparation_bits.unwrap_or([0, 0]);
    Some((
        v.toffolis,
        v.logical_qubits,
        v.steps,
        c.rank,
        c.eigenvectors,
        c.threshold_index,
        c.coefficient_bits,
        c.rotation_bits,
        p[0],
        p[1],
    ))
}
