//! Bind exact uniform controls after the actual pre-uniform source enclosure.
use super::{Ctx, EncodingInfo, ErrorTerm, JobSpec, Result, Spec, invalid};
use qemicore_common::schema::uniform_bound::{Branch, Info, METHOD, MODEL, Register};
use qemicore_resource::budget::active_subspace::determinants::transformed::factorized::{
    residual, uniform as native,
};

pub(crate) const OMISSION: &str = "The source-replayed AO/active/SF-or-explicit-angle-DF/uniform comparison is outward enclosed for the stated finite model. Earlier AO integral generation/screening, physical orthonormality, basis/physical accuracy and omitted sectors remain unestimated. Flags, spin/swap, SELECT and reflection operations are ideal; catalyst initialization, synthesis, QPE and physical circuit errors are not certified. Only the explicit combined correction uses outward addition, not ordinary aggregate budget summation.";

pub(crate) fn present(row: &EncodingInfo) -> bool {
    row.uniform_preparation
        .as_ref()
        .is_some_and(|i| i.enclosure.is_some())
}

/// Route guard only. Mandatory whole-job source replay authenticates the inputs.
pub(crate) fn expected_df(
    row: &EncodingInfo,
    spec: &JobSpec,
    df_enclosed: Option<&qemicore_common::schema::df_allocation::enclosed::Info>,
) -> bool {
    let request = crate::resource_active_bound::factor_source_requested(spec)
        && spec.task.encoding.as_ref().is_some_and(|e| {
            (e.uniform_preparation.is_some()
                && (row.encoding == "single-factorization"
                    || (row.encoding == "double-factorization"
                        && e.df_rotation_precision == Some(true))))
                || (row.encoding == "single-factorization"
                    && crate::resource_allocation::selected_preparation(row, spec).is_some())
                || crate::resource_df_allocation::enclosed::selected_preparation(row, df_enclosed)
                    .is_some()
        });
    present(row) == request
}

/// Native history, alias/controls, copied typed output and serialization scratch.
pub(crate) fn workspace_bytes(factors: usize) -> Result<u64> {
    let rows = factors
        .checked_add(1)
        .ok_or_else(|| invalid("row overflow"))?;
    let native = native::workspace_bytes(rows)?;
    super::workspace_bytes(factors)?
        .checked_mul(2)
        .and_then(|v| v.checked_add(native))
        .ok_or_else(|| invalid("uniform enclosure workspace overflow"))
}

pub(crate) fn register(p: native::Prepared) -> Register {
    let c = p.control();
    Register {
        valid_states: c.valid_states,
        index_bits: c.index_bits,
        angle_bits: c.angle_bits,
        numerator: c.numerator.map(|n| n.to_string()),
        failure: p.failure(),
        success: p.success(),
    }
}

/// Reconstruct from original native weights, not rounded reported probabilities.
/// This arithmetic replay is additional to (not a substitute for) source replay.
pub(crate) fn analyze(ctx: &Ctx, row: &EncodingInfo, n: usize, controls: Spec) -> Result<Info> {
    ctx.check_cancelled()?;
    super::validate(controls)?;
    let bits = row
        .coefficient_bits
        .ok_or_else(|| invalid("missing alias width"))?;
    let offset = row
        .energy_offset
        .as_ref()
        .ok_or_else(|| invalid("missing restoration"))?;
    let (method, orbitals, base_bits, lambda, restored, minus, plus) = match (
        row.encoding.as_str(),
        &row.sf_operator_bound,
        &row.df_operator_bound,
    ) {
        ("single-factorization", Some(b), None) => (
            b.method.as_str(),
            b.orbitals,
            b.coefficient_bits,
            b.lambda_ha,
            b.restored_total_ha,
            b.combined_minus_ha,
            b.combined_plus_ha,
        ),
        ("double-factorization", None, Some(b)) if row.df_rotation_precision.is_some() => (
            b.method.as_str(),
            b.orbitals,
            b.coefficient_bits,
            b.lambda_ha,
            b.restored_total_ha,
            b.combined_minus_ha,
            b.combined_plus_ha,
        ),
        _ => return Err(invalid("missing matching pre-uniform source enclosure")),
    };
    if !(1..=8).contains(&n)
        || orbitals != n
        || bits != base_bits
        || lambda.to_bits() != row.lambda.to_bits()
        || !lambda.is_finite()
        || lambda <= 0.
        || restored.to_bits() != offset.total.to_bits()
        || !restored.is_finite()
    {
        return Err(invalid(
            "uniform/source normalization or restoration mismatch",
        ));
    }
    let work = ctx.reserve_memory(workspace_bytes(row.rank)?)?;
    let rows = row.rank + 1;
    let registers = super::registers(&work, row, n, rows, controls.conditional_bits)?;
    let table = super::alias::build(&work, &registers.weights, bits)?;
    let root = super::uniform::prepare(
        &work,
        rows as u64,
        super::index_bits(rows)?,
        controls.root_bits,
    )?;
    let conditional: Vec<_> = registers
        .preparations
        .iter()
        .map(native::Control::from_prepared)
        .collect();
    let evidence = native::run_nested(
        &work,
        lambda,
        native::Control::from_prepared(&root),
        &table,
        &conditional,
    )?;
    let combined = residual::compose_correction(evidence.operator_norm_upper_ha(), minus, plus)?;
    let branches = report_branches(&evidence, &table, &registers.labels);
    ctx.check_cancelled()?;
    Ok(Info {
        method: METHOD.into(),
        native_method: native::METHOD.into(),
        model: MODEL.into(),
        base_method: method.into(),
        orbitals: n,
        coefficient_bits: bits,
        lambda_ha: lambda,
        restored_total_ha: restored,
        denominator: table.denominator().to_string(),
        root: register(evidence.root()),
        branches,
        root_upper_ha: evidence.root_upper_ha(),
        conditional_upper_ha: evidence.conditional_upper_ha(),
        operator_norm_upper_ha: evidence.operator_norm_upper_ha(),
        combined_minus_ha: combined[0],
        combined_plus_ha: combined[1],
    })
}

fn report_branches(
    evidence: &native::Evidence,
    table: &super::alias::Table<'_>,
    labels: &[usize],
) -> Vec<Branch> {
    evidence
        .branches()
        .iter()
        .enumerate()
        .map(|(k, b)| Branch {
            label: labels[k],
            count: table.counts()[k].to_string(),
            probability: b.probability,
            preparation: register(b.preparation),
            operator_upper: b.operator_upper,
            weighted_upper_ha: b.weighted_upper_ha,
        })
        .collect()
}

pub(crate) fn term(info: &Info) -> ErrorTerm {
    let mut term = super::term(info.operator_norm_upper_ha);
    term.source = Some(format!("{METHOD}: {MODEL}"));
    term
}

fn obsolete(s: &str) -> bool {
    [
        super::OMISSION,
        super::DF_OMISSION,
        crate::resource_precision::enclosure::OMISSION,
        crate::resource_precision::df_enclosure::OMISSION,
    ]
    .contains(&s)
}

pub(crate) fn attach(ctx: &Ctx, row: &mut EncodingInfo, n: usize, controls: Spec) -> Result<()> {
    let info = analyze(ctx, row, n, controls)?;
    let uniform = row
        .uniform_preparation
        .as_mut()
        .ok_or_else(|| invalid("missing uniform diagnostics"))?;
    let budget = row
        .budget
        .as_mut()
        .ok_or_else(|| invalid("missing uniform budget"))?;
    if uniform.enclosure.is_some()
        || budget
            .terms
            .iter()
            .filter(|t| t.source.as_deref() == Some(super::SOURCE))
            .count()
            != 1
        || !budget.terms.contains(&super::term(uniform.bound))
    {
        return Err(invalid("expected exactly one legacy uniform contribution"));
    }
    budget
        .terms
        .retain(|t| t.source.as_deref() != Some(super::SOURCE));
    budget.terms.push(term(&info));
    budget.omitted.retain(|s| !obsolete(s));
    budget.omitted.push(OMISSION.into());
    row.model = row
        .model
        .replace(super::OMISSION, OMISSION)
        .replace(super::DF_OMISSION, OMISSION);
    row.model.push('\n');
    row.model.push_str(MODEL);
    uniform.enclosure = Some(info);
    ctx.check_cancelled()
}

/// Used after exact arithmetic/control replay in the parent freshness guard.
pub(crate) fn budget_current(row: &EncodingInfo, info: &Info) -> bool {
    let expected = term(info);
    row.model.contains(MODEL)
        && row.budget.as_ref().is_some_and(|b| {
            b.terms
                .iter()
                .filter(|t| t.source == expected.source)
                .count()
                == 1
                && b.terms.contains(&expected)
                && !b
                    .terms
                    .iter()
                    .any(|t| t.source.as_deref() == Some(super::SOURCE))
                && b.omitted.iter().filter(|s| s.as_str() == OMISSION).count() == 1
                && !b
                    .omitted
                    .iter()
                    .any(|s| obsolete(s) || super::legacy_omission(s))
        })
}
