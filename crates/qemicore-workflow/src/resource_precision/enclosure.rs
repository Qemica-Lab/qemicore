//! Row-specific actual SF binding; full native replay authenticates its inputs.
use super::{ConfidenceBasis, Ctx, EncodingInfo, ErrorTerm, Matrix, QError, Result, TermKind};
use qemicore_common::schema::{
    active_bound::{ActiveBoundInfo, SF_METHOD, SF_MODEL, SfOperatorBound},
    job::JobSpec,
};
use qemicore_resource::budget::active_subspace::determinants::transformed::factorized::{
    Active, residual, sf,
};

pub(crate) const OMISSION: &str = "The SF finite-table operator discrepancy is enclosed, including coefficients, normal ordering and scalar restoration once; earlier AO integral generation/screening, physical orthonormality, basis/physical accuracy and omitted sectors remain unestimated. Uniform/spin/swap/SELECT/reflection operations are ideal; synthesis, QPE and other circuit errors are not certified. Only the explicit combined correction uses outward addition, not ordinary aggregate budget summation.";
const SHIFT: &str = "SF normal-ordering one-body shift:";
const ROUNDING: &str =
    "floating-point arithmetic: representation bounds are not outward-rounded enclosures";

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "resource.sf_operator_bound".into(),
        message: message.into(),
    }
}

fn old_shift(t: &ErrorTerm) -> bool {
    t.kind == TermKind::Factorization && t.source.as_deref().is_some_and(|s| s.starts_with(SHIFT))
}
fn term(info: &SfOperatorBound) -> ErrorTerm {
    let mut t = ErrorTerm::symmetric(
        TermKind::Numeric,
        info.operator_norm_upper_ha,
        ConfidenceBasis::Bound,
    );
    t.source = Some(format!("{}: {}", info.method, info.model));
    t
}

/// Restrict certificate reuse to source-replayed factor routes.
pub(crate) fn expected(row: &EncodingInfo, spec: &JobSpec) -> bool {
    row.sf_operator_bound.is_some()
        == (row.encoding == "single-factorization"
            && crate::resource_active_bound::factor_source_requested(spec))
}

pub(crate) fn attach(
    ctx: &Ctx,
    row: &mut EncodingInfo,
    h: &Matrix<f64>,
    corrected: &Matrix<f64>,
    factors: &[Matrix<f64>],
    active: &ActiveBoundInfo,
) -> Result<()> {
    let source = crate::resource_active_bound::source_residual(active)?;
    attach_with_prior(
        ctx,
        row,
        (h, corrected, factors),
        Prior {
            scalar: active.active_scalar_ha,
            minus: source.combined_minus_ha,
            plus: source.combined_plus_ha,
            method: SF_METHOD,
            model: SF_MODEL,
        },
    )
}

/// An authenticated caller-owned comparison to the actual factor Hamiltonian.
/// Does not imply the ordinary AO Cholesky source model.
#[derive(Clone, Copy)]
pub(crate) struct Prior {
    pub scalar: f64,
    pub minus: f64,
    pub plus: f64,
    pub method: &'static str,
    pub model: &'static str,
}

pub(crate) fn attach_with_prior(
    ctx: &Ctx,
    row: &mut EncodingInfo,
    inputs: (&Matrix<f64>, &Matrix<f64>, &[Matrix<f64>]),
    prior: Prior,
) -> Result<()> {
    let (h, corrected, factors) = inputs;
    let offset = row
        .energy_offset
        .as_ref()
        .ok_or_else(|| invalid("missing actual restoration"))?;
    let bits = row
        .coefficient_bits
        .ok_or_else(|| invalid("missing actual keep width"))?;
    if row.encoding != "single-factorization"
        || row.rank > factors.len()
        || (row.rank != factors.len() && row.sf_enclosed_allocation.is_none())
        || offset.core_energy.to_bits() != prior.scalar.to_bits()
    {
        return Err(invalid("SF source/offset declaration mismatch"));
    }
    let evidence = sf::run_prefix(
        ctx,
        Active {
            one_body: h,
            factors,
            scalar_ha: prior.scalar,
        },
        corrected,
        row.rank,
        offset.total,
        offset.nuclear_repulsion,
        bits,
    )?;
    if row.lambda.to_bits() != evidence.lambda_ha().to_bits() {
        return Err(invalid(
            "actual SF normalization does not match the cost row",
        ));
    }
    let combined =
        residual::compose_correction(evidence.operator_norm_upper_ha(), prior.minus, prior.plus)?;
    let info = SfOperatorBound {
        method: prior.method.into(),
        native_method: sf::METHOD.into(),
        model: prior.model.into(),
        orbitals: evidence.orbitals(),
        factors: evidence.encoded_factors(),
        reference_factors: (evidence.factors() != evidence.encoded_factors())
            .then_some(evidence.factors()),
        coefficient_bits: bits,
        lambda_ha: evidence.lambda_ha(),
        reference_scalar_ha: prior.scalar,
        common_scalar_ha: offset.nuclear_repulsion,
        restored_total_ha: offset.total,
        scalar_upper_ha: evidence.scalar_upper_ha(),
        one_body_upper_ha: evidence.one_body_upper_ha(),
        two_body_upper_ha: evidence.two_body_upper_ha(),
        operator_norm_upper_ha: evidence.operator_norm_upper_ha(),
        combined_minus_ha: combined[0],
        combined_plus_ha: combined[1],
    };
    crate::resource_allocation::enclosed::check_selected(row, &info)?;
    install(ctx, row, info)
}

fn install(ctx: &Ctx, row: &mut EncodingInfo, info: SfOperatorBound) -> Result<()> {
    let budget = row
        .budget
        .as_mut()
        .ok_or_else(|| invalid("missing SF budget"))?;
    if budget
        .terms
        .iter()
        .filter(|t| t.source.as_deref() == Some(super::SOURCE))
        .count()
        != 1
        || budget.terms.iter().filter(|t| old_shift(t)).count() != 1
    {
        return Err(invalid(
            "expected exactly one legacy coefficient and SF shift term",
        ));
    }
    budget
        .terms
        .retain(|t| t.source.as_deref() != Some(super::SOURCE) && !old_shift(t));
    budget.terms.push(term(&info));
    budget.omitted.retain(|s| {
        ![
            super::sf_precision::OMISSION,
            crate::resource_active_bound::factors::OMISSION,
            ROUNDING,
        ]
        .contains(&s.as_str())
    });
    budget.omitted.push(OMISSION.into());
    row.model = row
        .model
        .replace(super::sf_precision::OMISSION, OMISSION)
        .replace(
            "circuit compilation and finite-precision certification are not provided",
            "full circuit compilation/accuracy certification is not provided",
        );
    row.model.push('\n');
    row.model.push_str(&info.model);
    ctx.check_cancelled()?;
    row.sf_operator_bound = Some(info);
    Ok(())
}

/// Shape/control checks only. Full source replay remains mandatory for reuse.
pub(crate) fn current(row: &EncodingInfo, n: usize) -> bool {
    let Some(i) = &row.sf_operator_bound else {
        return false;
    };
    let Some(b) = &row.budget else {
        return false;
    };
    let Some(o) = &row.energy_offset else {
        return false;
    };
    let expected = term(i);
    row.encoding == "single-factorization"
        && i.method == SF_METHOD
        && i.native_method == sf::METHOD
        && i.model == SF_MODEL
        && i.orbitals == n
        && (1..=8).contains(&n)
        && i.factors == row.rank
        && i.factors <= 1024
        && i.reference_factors
            .is_none_or(|r| r > i.factors && r <= 1024)
        && row.coefficient_bits == Some(i.coefficient_bits)
        && i.lambda_ha.to_bits() == row.lambda.to_bits()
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
        && !b
            .terms
            .iter()
            .any(|t| t.source.as_deref() == Some(super::SOURCE) || old_shift(t))
        && b.omitted
            .iter()
            .any(|s| s == crate::resource_uniform::omission(row, OMISSION))
        && !b.omitted.iter().any(|s| {
            [
                super::sf_precision::OMISSION,
                ROUNDING,
                crate::resource_active_bound::factors::OMISSION,
            ]
            .contains(&s.as_str())
        })
        && row.model.contains(SF_MODEL)
}
