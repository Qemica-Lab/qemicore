//! Actual finite-angle DF binding on the source-replayed ordinary enclosed route.
use super::enclosure::Prior;
use super::{ConfidenceBasis, Ctx, EncodingInfo, ErrorTerm, Matrix, QError, Result, TermKind};
use qemicore_common::schema::{
    active_bound::{ActiveBoundInfo, DF_METHOD, DF_MODEL, DfOperatorBound},
    job::JobSpec,
};
use qemicore_resource::budget::active_subspace::determinants::transformed::factorized::{
    Active, df, residual,
};

pub(crate) const OMISSION: &str = "The DF finite-table/integer-angle operator discrepancy is enclosed, including truncation, numerical control generation, coefficients, angles, normal ordering and scalar restoration once; earlier AO integral generation/screening, physical orthonormality, basis/physical accuracy and omitted sectors remain unestimated. Uniform/spin/SELECT/reflection operations are ideal; synthesis, QPE and other circuit errors are not certified. Only the explicit combined correction uses outward addition, not ordinary aggregate budget summation.";
const ROUNDING: &str =
    "floating-point arithmetic: representation bounds are not outward-rounded enclosures";

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "resource.df_operator_bound".into(),
        message: message.into(),
    }
}

// Only these four overlapping terms are replaced. Earlier AO/active/QPE terms
// are independent and survive unchanged; cardinality is checked before mutation.
fn legacy(t: &ErrorTerm) -> Option<usize> {
    let source = t.source.as_deref()?;
    match t.kind {
        TermKind::Numeric if source == super::df::SOURCE => Some(0),
        TermKind::Numeric if source == crate::resource_rotation::SOURCE => Some(1),
        TermKind::Factorization if source.starts_with("second-factorization:") => Some(2),
        TermKind::Factorization if source.starts_with("DF normal-ordering one-body shift:") => {
            Some(3)
        }
        _ => None,
    }
}
fn obsolete(s: &str) -> bool {
    [
        qemicore_resource::encoding::df_precision::OMISSION,
        qemicore_resource::encoding::df_rotation::OMISSION,
        crate::resource_active_bound::factors::OMISSION,
        ROUNDING,
    ]
    .contains(&s)
}
fn term(i: &DfOperatorBound) -> ErrorTerm {
    let mut t = ErrorTerm::symmetric(
        TermKind::Numeric,
        i.operator_norm_upper_ha,
        ConfidenceBasis::Bound,
    );
    t.source = Some(format!("{}: {}", i.method, i.model));
    t
}

/// Metadata guard only; full source replay authenticates every scientific field.
pub(crate) fn expected(
    row: &EncodingInfo,
    spec: &JobSpec,
    allocation: Option<&qemicore_common::schema::df_allocation::enclosed::Info>,
) -> bool {
    let requested = row.encoding == "double-factorization"
        && crate::resource_active_bound::factor_source_requested(spec)
        && spec.task.encoding.as_ref().is_some_and(|e| {
            e.df_rotation_precision == Some(true)
                || e.df_allocation
                    .as_ref()
                    .is_some_and(crate::resource_df_allocation::rotations_requested)
        });
    row.df_operator_bound.is_some() == requested
        && row.df_operator_bound.as_ref().is_none_or(|i| {
            Some(i.threshold_ha.to_bits())
                == crate::resource_df_allocation::enclosed::selected(allocation)
                    .map(|c| c.threshold_ha.to_bits())
                    .or_else(|| {
                        spec.engine
                            .interaction
                            .as_ref()
                            .map(|_| 0_f64.to_bits())
                            .or_else(|| spec.engine.cholesky_threshold.map(f64::to_bits))
                    })
        })
}

pub(crate) fn attach(
    ctx: &Ctx,
    row: &mut EncodingInfo,
    inputs: (&Matrix<f64>, &Matrix<f64>, &[Matrix<f64>]),
    active: &ActiveBoundInfo,
    threshold: f64,
) -> Result<()> {
    let source = crate::resource_active_bound::source_residual(active)?;
    attach_with_prior(
        ctx,
        row,
        inputs,
        Prior {
            scalar: active.active_scalar_ha,
            minus: source.combined_minus_ha,
            plus: source.combined_plus_ha,
            method: DF_METHOD,
            model: DF_MODEL,
        },
        threshold,
    )
}

/// Caller authenticates the prior comparison to the actual reference factors.
pub(crate) fn attach_with_prior(
    ctx: &Ctx,
    row: &mut EncodingInfo,
    inputs: (&Matrix<f64>, &Matrix<f64>, &[Matrix<f64>]),
    prior: Prior,
    threshold: f64,
) -> Result<()> {
    let (h, corrected, factors) = inputs;
    let offset = row
        .energy_offset
        .as_ref()
        .ok_or_else(|| invalid("missing actual restoration"))?;
    let bits = row
        .coefficient_bits
        .ok_or_else(|| invalid("missing keep width"))?;
    let rotations = row
        .rotation_bits
        .ok_or_else(|| invalid("missing angle width"))?;
    if row.encoding != "double-factorization"
        || row.df_rotation_precision.is_none()
        || offset.core_energy.to_bits() != prior.scalar.to_bits()
    {
        return Err(invalid(
            "DF source/offset/explicit-angle declaration mismatch",
        ));
    }
    let e = df::run(
        ctx,
        Active {
            one_body: h,
            factors,
            scalar_ha: prior.scalar,
        },
        corrected,
        offset.total,
        offset.nuclear_repulsion,
        df::Settings {
            coefficient_bits: bits,
            rotation_bits: rotations,
            threshold,
        },
    )?;
    if row.lambda.to_bits() != e.lambda_ha().to_bits()
        || row.rank != e.retained_factors()
        || row.eigenvectors != Some(e.eigenvectors())
    {
        return Err(invalid(
            "native DF representation does not match the cost row",
        ));
    }
    let combined =
        residual::compose_correction(e.operator_norm_upper_ha(), prior.minus, prior.plus)?;
    let info = DfOperatorBound {
        method: prior.method.into(),
        native_method: df::METHOD.into(),
        model: prior.model.into(),
        orbitals: e.orbitals(),
        factors: e.factors(),
        retained_factors: e.retained_factors(),
        eigenvectors: e.eigenvectors(),
        threshold_ha: threshold,
        coefficient_bits: bits,
        rotation_bits: rotations,
        lambda_ha: e.lambda_ha(),
        reference_scalar_ha: prior.scalar,
        common_scalar_ha: offset.nuclear_repulsion,
        restored_total_ha: offset.total,
        scalar_upper_ha: e.scalar_upper_ha(),
        one_body_upper_ha: e.one_body_upper_ha(),
        two_body_upper_ha: e.two_body_upper_ha(),
        operator_norm_upper_ha: e.operator_norm_upper_ha(),
        combined_minus_ha: combined[0],
        combined_plus_ha: combined[1],
    };
    install(ctx, row, info)
}

fn install(ctx: &Ctx, row: &mut EncodingInfo, info: DfOperatorBound) -> Result<()> {
    let budget = row
        .budget
        .as_mut()
        .ok_or_else(|| invalid("missing DF budget"))?;
    let mut counts = [0; 4];
    for t in &budget.terms {
        if let Some(i) = legacy(t) {
            counts[i] += 1;
        }
    }
    if counts != [1; 4] {
        return Err(invalid(
            "expected one each of DF truncation, shift, coefficient and rotation terms",
        ));
    }
    budget.terms.retain(|t| legacy(t).is_none());
    budget.terms.push(term(&info));
    budget.omitted.retain(|s| !obsolete(s));
    budget.omitted.push(OMISSION.into());
    row.model = row
        .model
        .replace(qemicore_resource::encoding::df_rotation::OMISSION, OMISSION)
        .replace(
            "circuit compilation and finite-precision certification are not provided",
            "full circuit compilation/accuracy certification is not provided",
        );
    row.model.push('\n');
    row.model.push_str(&info.model);
    ctx.check_cancelled()?;
    row.df_operator_bound = Some(info);
    Ok(())
}

pub(crate) fn current(row: &EncodingInfo, n: usize) -> bool {
    let (Some(i), Some(b), Some(o), Some(c)) = (
        &row.df_operator_bound,
        &row.budget,
        &row.energy_offset,
        &row.df_coefficient_precision,
    ) else {
        return false;
    };
    let expected = term(i);
    row.encoding == "double-factorization"
        && row.df_rotation_precision.is_some()
        && row.sf_operator_bound.is_none()
        && i.method == DF_METHOD
        && i.native_method == df::METHOD
        && i.model == DF_MODEL
        && i.orbitals == n
        && (1..=8).contains(&n)
        && i.factors <= 1024
        && c.branches.len() == i.factors + 1
        && i.retained_factors == row.rank
        && i.retained_factors <= i.factors
        && Some(i.eigenvectors) == row.eigenvectors
        && i.eigenvectors <= i.factors * n
        && i.threshold_ha.is_finite()
        && i.threshold_ha >= 0.
        && (1..=64).contains(&i.coefficient_bits)
        && (3..=64).contains(&i.rotation_bits)
        && row.coefficient_bits == Some(i.coefficient_bits)
        && row.rotation_bits == Some(i.rotation_bits)
        && i.lambda_ha.to_bits() == row.lambda.to_bits()
        && i.lambda_ha.is_finite()
        && i.lambda_ha > 0.
        && i.reference_scalar_ha.to_bits() == o.core_energy.to_bits()
        && i.common_scalar_ha.to_bits() == o.nuclear_repulsion.to_bits()
        && i.restored_total_ha.to_bits() == o.total.to_bits()
        && [
            i.reference_scalar_ha,
            i.common_scalar_ha,
            i.restored_total_ha,
        ]
        .iter()
        .all(|v| v.is_finite())
        && [
            i.scalar_upper_ha,
            i.one_body_upper_ha,
            i.two_body_upper_ha,
            i.operator_norm_upper_ha,
            i.combined_minus_ha,
            i.combined_plus_ha,
        ]
        .iter()
        .all(|v| v.is_finite() && *v >= 0.)
        && b.terms
            .iter()
            .filter(|t| t.source == expected.source)
            .count()
            == 1
        && b.terms.contains(&expected)
        && !b.terms.iter().any(|t| legacy(t).is_some())
        && b.omitted
            .iter()
            .filter(|s| s.as_str() == crate::resource_uniform::omission(row, OMISSION))
            .count()
            == 1
        && !b.omitted.iter().any(|s| obsolete(s))
        && row.model.contains(DF_MODEL)
}
