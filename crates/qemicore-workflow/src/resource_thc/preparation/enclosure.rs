//! Bind the actual live preparation to native finite-THC source evidence.
use super::{Ctx, EncodingInfo, JobSpec, Result, invalid};
use qemicore_common::schema::{
    active_bound::{THC_METHOD, THC_RETAINED_METHOD},
    error_term::{ConfidenceBasis, ErrorTerm, TermKind},
    thc_preparation_bound::{Info, METHOD, MODEL},
    uniform_bound::Register,
};
use qemicore_resource::{
    budget::active_subspace::determinants::transformed::factorized::{
        residual, thc, thc::preparation as native, uniform as enclosed_uniform,
    },
    encoding::uniform,
};

pub(crate) const OMISSION: &str = "The source-replayed AO/active/THC/preparation comparison encloses the stated finite operator, including fitting and representation discrepancies once; earlier AO integral generation/screening, physical orthonormality, basis/physical accuracy and omitted sectors remain unestimated. Spin/pair-order/SELECT are ideal; catalyst initialization, synthesis, QPE and physical circuit errors are not certified. Only the explicit combined correction uses outward addition, not ordinary aggregate budget summation.";

pub(crate) fn present(row: &EncodingInfo) -> bool {
    row.thc_preparation
        .as_ref()
        .is_some_and(|p| p.enclosure.is_some())
}
pub(crate) fn expected(row: &EncodingInfo, spec: &JobSpec) -> bool {
    present(row)
        == (row.encoding == "tensor-hypercontraction"
            && super::super::enclosure::requested(spec)
            && (super::requested(spec).is_some()
                || super::super::allocation::requested(spec).is_some()))
}
pub(crate) fn workspace_bytes() -> Result<u64> {
    Ok(4096 + native::workspace_bytes()?)
}
fn term(info: &Info) -> ErrorTerm {
    let mut t = ErrorTerm::symmetric(
        TermKind::Numeric,
        info.operator_norm_upper_ha,
        ConfidenceBasis::Bound,
    );
    t.source = Some(format!("{METHOD}: {MODEL}"));
    t
}

pub(crate) fn attach(
    ctx: &Ctx,
    row: &mut EncodingInfo,
    base: &thc::Evidence,
    prepared: uniform::Prepared,
) -> Result<()> {
    ctx.child("thc_preparation_enclosure_binding")
        .progress(None, None, None);
    ctx.check_cancelled()?;
    let work = ctx.reserve_memory(workspace_bytes()?)?;
    let native = native::run(
        &work,
        base,
        enclosed_uniform::Control::from_prepared(&prepared),
    )?;
    let b = row
        .thc_operator_bound
        .as_ref()
        .ok_or_else(|| invalid("missing base THC enclosure"))?;
    let combined = residual::compose_correction(
        native.preparation_upper_ha(),
        b.combined_minus_ha,
        b.combined_plus_ha,
    )?;
    let c = native.preparation().control();
    let info = Info {
        method: METHOD.into(),
        native_method: native::METHOD.into(),
        model: MODEL.into(),
        base_method: b.method.clone(),
        orbitals: base.orbitals(),
        leaves: base.leaves(),
        lambda_ha: base.lambda_ha(),
        restored_total_ha: b.restored_total_ha,
        register: Register {
            valid_states: c.valid_states,
            index_bits: c.index_bits,
            angle_bits: c.angle_bits,
            numerator: c.numerator.map(|n| n.to_string()),
            failure: native.preparation().failure(),
            success: native.preparation().success(),
        },
        failure_identity_ha: native.failure_identity_ha(),
        preparation_upper_ha: native.preparation_upper_ha(),
        operator_norm_upper_ha: native.operator_norm_upper_ha(),
        combined_minus_ha: combined[0],
        combined_plus_ha: combined[1],
    };
    install(ctx, row, info)
}

fn install(ctx: &Ctx, row: &mut EncodingInfo, info: Info) -> Result<()> {
    let b = row
        .thc_operator_bound
        .as_ref()
        .ok_or_else(|| invalid("missing base THC enclosure"))?;
    let p = row
        .thc_preparation
        .as_ref()
        .ok_or_else(|| invalid("missing preparation diagnostics"))?;
    if p.enclosure.is_some() || !controls_match(row, &info) {
        return Err(invalid("live preparation and row controls differ"));
    }
    let old = [
        super::super::enclosure::term(b),
        super::term(p.preparation_bound),
    ];
    let budget = row
        .budget
        .as_mut()
        .ok_or_else(|| invalid("missing preparation budget"))?;
    if old.iter().any(|t| {
        budget.terms.iter().filter(|v| v.source == t.source).count() != 1
            || !budget.terms.contains(t)
    }) {
        return Err(invalid(
            "expected one base THC and one legacy preparation term",
        ));
    }
    budget
        .terms
        .retain(|t| !old.iter().any(|o| o.source == t.source));
    budget.terms.push(term(&info));
    budget
        .omitted
        .retain(|s| s != super::OMISSION && s != super::super::enclosure::OMISSION);
    budget.omitted.push(OMISSION.into());
    row.model = row
        .model
        .replace(super::OMISSION, OMISSION)
        .replace(super::super::enclosure::OMISSION, OMISSION);
    row.model.push('\n');
    row.model.push_str(MODEL);
    ctx.child("thc_preparation_enclosure_binding_publish")
        .progress(None, None, None);
    ctx.check_cancelled()?;
    row.thc_preparation
        .as_mut()
        .ok_or_else(|| invalid("missing preparation diagnostics"))?
        .enclosure = Some(info);
    Ok(())
}

fn controls_match(row: &EncodingInfo, i: &Info) -> bool {
    let (Some(p), Some(b)) = (&row.thc_preparation, &row.thc_operator_bound) else {
        return false;
    };
    let r = &p.register;
    i.orbitals == b.orbitals
        && i.leaves == row.rank
        && i.leaves == b.leaves
        && r.orbitals == i.orbitals
        && r.rank == i.leaves
        && i.lambda_ha.to_bits() == row.lambda.to_bits()
        && i.lambda_ha.to_bits() == b.lambda_ha.to_bits()
        && i.restored_total_ha.to_bits() == b.restored_total_ha.to_bits()
        && i.register.valid_states == r.entries as u64
        && Some(i.register.index_bits) == r.register_bits.checked_mul(2)
        && i.register.angle_bits == r.angle_bits
        && row.preparation_rotation_bits == Some(r.angle_bits)
        && i.register.numerator.as_deref() == Some(r.numerator.as_str())
}

/// Declaration/budget guard only; full source replay authenticates all science.
pub(crate) fn current(row: &EncodingInfo) -> bool {
    let (Some(i), Some(base), Some(budget)) = (
        row.thc_preparation
            .as_ref()
            .and_then(|p| p.enclosure.as_ref()),
        &row.thc_operator_bound,
        &row.budget,
    ) else {
        return false;
    };
    let wanted = term(i);
    let old = super::super::enclosure::term(base);
    let interval = |[lo, hi]: [f64; 2], max: f64| {
        lo.is_finite() && hi.is_finite() && lo >= 0. && lo <= hi && hi <= max
    };
    row.encoding == "tensor-hypercontraction"
        && row
            .thc_allocation
            .as_ref()
            .is_none_or(|_| super::super::allocation::enclosed::current(row))
        && i.method == METHOD
        && i.native_method == native::METHOD
        && i.model == MODEL
        && i.base_method == base.method
        && [THC_METHOD, THC_RETAINED_METHOD].contains(&base.method.as_str())
        && controls_match(row, i)
        && (3..=64).contains(&i.register.angle_bits)
        && interval(i.register.failure, 1.)
        && interval(i.register.success, 1.)
        && interval(i.failure_identity_ha, i.lambda_ha)
        && [
            i.preparation_upper_ha,
            i.operator_norm_upper_ha,
            i.combined_minus_ha,
            i.combined_plus_ha,
        ]
        .iter()
        .all(|v| v.is_finite() && *v >= 0.)
        && i.operator_norm_upper_ha >= base.operator_norm_upper_ha
        && residual::compose_correction(
            i.preparation_upper_ha,
            base.combined_minus_ha,
            base.combined_plus_ha,
        )
        .is_ok_and(|v| {
            v.map(f64::to_bits) == [i.combined_minus_ha, i.combined_plus_ha].map(f64::to_bits)
        })
        && budget
            .terms
            .iter()
            .filter(|t| t.source == wanted.source)
            .count()
            == 1
        && budget.terms.contains(&wanted)
        && !budget
            .terms
            .iter()
            .any(|t| t.source == old.source || t.source.as_deref() == Some(super::SOURCE))
        && budget
            .omitted
            .iter()
            .filter(|s| s.as_str() == OMISSION)
            .count()
            == 1
        && !budget
            .omitted
            .iter()
            .any(|s| s == super::OMISSION || s == super::super::enclosure::OMISSION)
        && row.model.contains(MODEL)
        && row.model.contains(OMISSION)
}
