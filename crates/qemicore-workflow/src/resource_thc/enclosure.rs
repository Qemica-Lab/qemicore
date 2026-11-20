//! Bind actual fitted or retained transported THC operators to replayed sources.
pub(crate) mod retained;
use super::preparation::enclosure as prepared;
use super::{Ctx, EncodingInfo, Matrix, QError, Result};
use crate::resource_precision::enclosure::Prior;
use qemicore_common::schema::{
    active_bound::{
        ActiveBoundInfo, THC_METHOD, THC_MODEL, THC_RETAINED_METHOD, THC_RETAINED_MODEL,
        ThcOperatorBound,
    },
    error_term::{ConfidenceBasis, ErrorTerm, TermKind},
    job::JobSpec,
};
use qemicore_resource::budget::active_subspace::determinants::transformed::factorized::{
    Active, residual, thc as native,
};

/// Source-specific authenticated prior; paired callers do not fabricate AO factors.
#[derive(Clone, Copy)]
pub(crate) enum Source<'a> {
    Ordinary(&'a ActiveBoundInfo),
    Paired(Prior),
}
impl Source<'_> {
    fn prior(self) -> Result<Prior> {
        match self {
            Self::Paired(p) => Ok(p),
            Self::Ordinary(a) => {
                let p = a
                    .factor_input
                    .as_ref()
                    .and_then(|f| f.source_residual.as_ref())
                    .ok_or_else(|| invalid("missing AO/active source binding"))?;
                Ok(Prior {
                    scalar: a.active_scalar_ha,
                    minus: p.combined_minus_ha,
                    plus: p.combined_plus_ha,
                    method: THC_METHOD,
                    model: THC_MODEL,
                })
            }
        }
    }
}

pub(crate) const OMISSION: &str = "The actual finite THC operator discrepancy is enclosed, including fitting, numerical control generation, coefficients, angles, normal ordering and restoration once; earlier AO integral generation/screening, physical orthonormality, basis/physical accuracy and omitted sectors remain unestimated. Uniform/spin/pair-order/SELECT operations are ideal; synthesis and QPE are not certified. Only the explicit combined correction uses outward addition, not ordinary aggregate budget summation.";
const ROUNDING: &str =
    "floating-point arithmetic: representation bounds are not outward-rounded enclosures";

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "resource.thc_operator_bound".into(),
        message: message.into(),
    }
}
pub(crate) fn requested(spec: &JobSpec) -> bool {
    crate::resource_active_bound::factor_source_requested(spec)
        && spec.task.encoding.as_ref().is_some_and(|e| {
            (e.thc.is_some()
                || spec
                    .engine
                    .interaction
                    .as_ref()
                    .and_then(super::precision::retained_rank)
                    .is_some())
                && (e.thc_rotation_precision == Some(true)
                    || e.thc_preparation_bits.is_some()
                    || e.thc_allocation.is_some())
        })
}
pub(crate) fn expected(row: &EncodingInfo, spec: &JobSpec) -> bool {
    row.thc_operator_bound.is_some()
        == (row.encoding == "tensor-hypercontraction" && requested(spec))
        && row.thc_operator_bound.as_ref().is_none_or(|i| {
            i.method
                == if spec.engine.interaction.is_some() {
                    THC_RETAINED_METHOD
                } else {
                    THC_METHOD
                }
                && i.qpe_precision_ha.to_bits()
                    == row
                        .thc_allocation
                        .as_ref()
                        .and_then(qemicore_common::schema::thc_allocation::Report::selected_qpe)
                        .unwrap_or_else(|| {
                            spec.task
                                .precision
                                .unwrap_or(crate::settings::DEFAULT_PRECISION)
                        })
                        .to_bits()
        })
}
pub(crate) fn workspace_bytes(resolved: &crate::settings::Resolved, n: usize) -> Result<u64> {
    if !requested(&resolved.spec) {
        return Ok(0);
    }
    let settings = resolved
        .encoding
        .as_ref()
        .and_then(|e| e.thc)
        .ok_or_else(|| invalid("missing fit controls"))?;
    let n = n.clamp(2, 8);
    let extra = if super::preparation::requested(&resolved.spec).is_some()
        || super::allocation::requested(&resolved.spec).is_some()
    {
        prepared::workspace_bytes()?
    } else {
        0
    };
    native::workspace_bytes(n, settings.rank.max(n), 1024)?
        .checked_add(extra)
        .ok_or_else(|| invalid("THC preparation workspace overflow"))
}
pub(crate) fn term(info: &ThcOperatorBound) -> ErrorTerm {
    let mut term = ErrorTerm::symmetric(
        TermKind::Numeric,
        info.operator_norm_upper_ha,
        ConfidenceBasis::Bound,
    );
    term.source = Some(format!("{}: {}", info.method, info.model));
    term
}
fn legacy(t: &ErrorTerm, fit: &ErrorTerm) -> Option<usize> {
    if t == fit {
        return Some(0);
    }
    if t.kind != TermKind::Numeric {
        return None;
    }
    match t.source.as_deref() {
        Some(super::precision::SOURCE) => Some(1),
        Some(super::rotation::SOURCE) => Some(2),
        _ => None,
    }
}
fn obsolete(s: &str) -> bool {
    [
        qemicore_resource::encoding::thc::precision::OMISSION,
        qemicore_resource::encoding::thc::rotation::OMISSION,
        crate::resource_active_bound::factors::OMISSION,
        ROUNDING,
    ]
    .contains(&s)
}

pub(crate) fn attach(
    ctx: &Ctx,
    row: &mut EncodingInfo,
    (h, factors, fit): (
        &Matrix<f64>,
        &[Matrix<f64>],
        &qemicore_resource::thc::Factorization<'_>,
    ),
    source: Source<'_>,
    qpe_precision_ha: f64,
    preparation: Option<qemicore_resource::encoding::uniform::Prepared>,
) -> Result<()> {
    ctx.child("thc_enclosure_binding")
        .progress(None, None, None);
    ctx.check_cancelled()?;
    let prior = source.prior()?;
    let offset = row
        .energy_offset
        .as_ref()
        .ok_or_else(|| invalid("missing actual restoration"))?;
    let settings = native::Settings {
        coefficient_bits: row
            .coefficient_bits
            .ok_or_else(|| invalid("missing keep width"))?,
        rotation_bits: row
            .rotation_bits
            .ok_or_else(|| invalid("missing angle width"))?,
        qpe_precision_ha,
    };
    if row.encoding != "tensor-hypercontraction"
        || row.thc_rotation_precision.is_none()
        || row.thc_preparation.is_some() != preparation.is_some()
        || row.thc_allocation.is_some()
        || offset.core_energy.to_bits() != prior.scalar.to_bits()
    {
        return Err(invalid(
            "THC source/offset/explicit-angle declaration mismatch",
        ));
    }
    let e = native::run(
        ctx,
        Active {
            one_body: h,
            factors,
            scalar_ha: prior.scalar,
        },
        fit,
        offset.total,
        offset.nuclear_repulsion,
        settings,
    )?;
    if e.lambda_ha().to_bits() != row.lambda.to_bits() || e.leaves() != row.rank {
        return Err(invalid("actual live THC fit does not match report row"));
    }
    let [minus, plus] =
        residual::compose_correction(e.operator_norm_upper_ha(), prior.minus, prior.plus)?;
    let info = ThcOperatorBound {
        method: prior.method.into(),
        native_method: native::METHOD.into(),
        model: prior.model.into(),
        orbitals: e.orbitals(),
        factors: e.reference_factors(),
        leaves: e.leaves(),
        coefficient_bits: settings.coefficient_bits,
        rotation_bits: settings.rotation_bits,
        qpe_precision_ha,
        lambda_ha: e.lambda_ha(),
        reference_scalar_ha: prior.scalar,
        common_scalar_ha: offset.nuclear_repulsion,
        restored_total_ha: offset.total,
        scalar_upper_ha: e.scalar_upper_ha(),
        one_body_upper_ha: e.one_body_upper_ha(),
        two_body_upper_ha: e.two_body_upper_ha(),
        operator_norm_upper_ha: e.operator_norm_upper_ha(),
        combined_minus_ha: minus,
        combined_plus_ha: plus,
    };
    install(ctx, row, info)?;
    if let Some(p) = preparation {
        prepared::attach(ctx, row, &e, p)?;
    }
    Ok(())
}

fn install(ctx: &Ctx, row: &mut EncodingInfo, info: ThcOperatorBound) -> Result<()> {
    let fit = &row
        .thc_fit
        .as_ref()
        .ok_or_else(|| invalid("missing fit diagnostics"))?
        .replacement_error;
    let budget = row
        .budget
        .as_mut()
        .ok_or_else(|| invalid("missing THC budget"))?;
    let mut counts = [0; 3];
    for t in &budget.terms {
        if let Some(i) = legacy(t, fit) {
            counts[i] += 1;
        }
    }
    if counts != [1; 3] {
        return Err(invalid(
            "expected exactly one fit, coefficient and rotation term",
        ));
    }
    budget.terms.retain(|t| legacy(t, fit).is_none());
    budget.terms.push(term(&info));
    budget.omitted.retain(|s| !obsolete(s));
    budget.omitted.push(OMISSION.into());
    row.model = row.model.replace(qemicore_resource::encoding::thc::rotation::OMISSION, OMISSION)
        .replace("Its separate replacement bound is added to prior factorization, active-space and QPE terms; ordinary f64 is not an outward-rounded enclosure.", "Its legacy fit/coefficient/rotation diagnostics are replaced by one enclosed operator term; only the explicit combined correction is outward-rounded.");
    row.model.push('\n');
    row.model.push_str(&info.model);
    ctx.child("thc_enclosure_binding_publish")
        .progress(None, None, None);
    ctx.check_cancelled()?;
    row.thc_operator_bound = Some(info);
    Ok(())
}

/// Declaration/budget guard; mandatory full native replay authenticates science.
pub(crate) fn current(row: &EncodingInfo, n: usize) -> bool {
    let (Some(i), Some(b), Some(o)) = (&row.thc_operator_bound, &row.budget, &row.energy_offset)
    else {
        return false;
    };
    row.encoding == "tensor-hypercontraction"
        && row.thc_rotation_precision.is_some()
        && row.sf_operator_bound.is_none()
        && row.df_operator_bound.is_none()
        && row
            .thc_allocation
            .as_ref()
            .is_none_or(|_| super::allocation::enclosed::current(row))
        && match (&row.thc_fit, i.method.as_str()) {
            (Some(_), THC_METHOD) => i.model == THC_MODEL,
            (None, THC_RETAINED_METHOD) => i.model == THC_RETAINED_MODEL,
            _ => false,
        }
        && i.native_method == native::METHOD
        && i.orbitals == n
        && (2..=8).contains(&n)
        && i.factors <= 1024
        && i.leaves == row.rank
        && (n..=native::MAX_LEAVES).contains(&i.leaves)
        && (1..=64).contains(&i.coefficient_bits)
        && (3..=64).contains(&i.rotation_bits)
        && row.coefficient_bits == Some(i.coefficient_bits)
        && row.rotation_bits == Some(i.rotation_bits)
        && i.lambda_ha.to_bits() == row.lambda.to_bits()
        && i.lambda_ha.is_finite()
        && i.lambda_ha > 0.
        && i.qpe_precision_ha.is_finite()
        && i.qpe_precision_ha > 0.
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
        && budget_current(row, i)
        && !b.terms.iter().any(|t| {
            row.thc_fit.as_ref().map_or_else(
                || retained::legacy(t),
                |fit| legacy(t, &fit.replacement_error).is_some(),
            )
        })
        && !b.omitted.iter().any(|s| obsolete(s))
        && row.model.contains(&i.model)
}

fn budget_current(row: &EncodingInfo, info: &ThcOperatorBound) -> bool {
    if row.thc_preparation.is_some() {
        return prepared::current(row);
    }
    let expected = term(info);
    row.budget.as_ref().is_some_and(|b| {
        b.terms
            .iter()
            .filter(|t| t.source == expected.source)
            .count()
            == 1
            && b.terms.contains(&expected)
            && b.omitted.iter().filter(|s| s.as_str() == OMISSION).count() == 1
    })
}
