//! SF/DF coefficient-only error accounting, independent of classical uncertainty.
use qemicore_common::schema::{
    error_term::{ConfidenceBasis, ErrorTerm, TermKind},
    result::{CoefficientBranchInfo, CoefficientPrecisionInfo, EncodingInfo},
};
use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_resource::budget::active_subspace::determinants::transformed::factorized;
use qemicore_resource::encoding::{FINITE_PRECISION_OMISSION, sf_precision};
use qemicore_tensor::{dense::Matrix, reduce};

pub(crate) mod df;
pub(crate) mod df_enclosure;
pub(crate) mod enclosure;

const SOURCE: &str = "SF coefficient precision: native-sf-nested-alias/1; root-weight and conditional-matrix triangle bounds for the amplified operator at fixed ideal scalar restoration; ordinary f64, not an outward-rounded enclosure";
const CONVENTION: &str = "native-sf-nested-alias/1: lambda [q0 C(B0) + sum_l ql (2 C(Bl)^2 - I)]; C(M)=sum_(pq,spin) M_pq a†_p a_q-tr(M) I; triangular pairs q ascending then p<=q, off-diagonal mass |M_pq+M_qp| split equally between orientations, exact spin/swap averaging; Hermitian part of supplied matrices; shared keep bits at both levels; original cost normalization and ideal nuclear/core/amplification restoration fixed; no uniform-state or gate-synthesis certificate; floating-point roundoff not enclosed";

pub(crate) fn workspace_bytes(resolved: &crate::settings::Resolved, ao: usize) -> Result<u64> {
    if resolved.encoding.is_none() {
        return Ok(0);
    }
    let n = resolved
        .active_space
        .as_ref()
        .filter(|a| a.orbitals > 0)
        .map_or(ao, |a| a.orbitals);
    let factors = ao
        .checked_add(1)
        .and_then(|a| ao.checked_mul(a))
        .map(|v| v / 2)
        .ok_or_else(|| QError::InvalidInput {
            field: "task.encoding".into(),
            message: "SF factor-count planning overflow".into(),
        })?;
    let df = if resolved
        .encoding
        .as_ref()
        .is_some_and(|e| e.df_rotation_precision)
    {
        crate::resource_rotation::workspace_bytes(n, factors)?
    } else {
        qemicore_resource::encoding::df_precision::workspace_bytes(n, factors)?
    };
    let uniform = if resolved
        .encoding
        .as_ref()
        .is_some_and(|e| e.uniform_preparation.is_some())
    {
        crate::resource_uniform::workspace_bytes(factors)?
    } else {
        0
    };
    let enclosed = if resolved.cholesky.is_some()
        && resolved.active_space.as_ref().is_some_and(|a| a.enclosed)
    {
        let m = n.min(8);
        let mut sf = factorized::sf::workspace_bytes(m, m * m)?;
        if resolved
            .encoding
            .as_ref()
            .is_some_and(|e| e.uniform_preparation.is_some())
        {
            sf = sf.max(crate::resource_uniform::enclosure::workspace_bytes(m * m)?);
        }
        if resolved
            .encoding
            .as_ref()
            .is_some_and(|e| e.df_rotation_precision)
        {
            sf.max(factorized::df::workspace_bytes(m, m * m)?)
        } else {
            sf
        }
    } else {
        0
    };
    Ok(sf_precision::workspace_bytes(n, factors)?
        .max(enclosed)
        .max(df)
        .max(uniform))
}

fn term(bound: f64) -> ErrorTerm {
    let mut t = ErrorTerm::symmetric(TermKind::Numeric, bound, ConfidenceBasis::Bound);
    t.source = Some(SOURCE.into());
    t
}

pub(crate) fn attach(
    ctx: &Ctx,
    encoding: &mut EncodingInfo,
    corrected: &Matrix<f64>,
    vectors: &[Matrix<f64>],
    bits: u32,
) -> Result<()> {
    let scoped = ctx.child("sf-coefficient-precision");
    let analysis = sf_precision::analyze(&scoped, corrected, vectors, bits)?;
    let n = corrected.rows();
    let info = CoefficientPrecisionInfo {
        method: sf_precision::METHOD.into(),
        coefficient_bits: bits,
        orbital_pairs: n * (n + 1) / 2,
        branches: analysis
            .branches
            .iter()
            .map(|b| CoefficientBranchInfo {
                original_weight: b.original_weight,
                encoded_weight: b.encoded_weight,
                l1_error: b.l1_error,
                ideal_norm: b.ideal_norm,
                encoded_norm: b.encoded_norm,
                root_bound: b.root_bound,
                conditional_bound: b.conditional_bound,
            })
            .collect(),
        root_bound: analysis.root_bound.as_hartree(),
        conditional_bound: analysis.conditional_bound.as_hartree(),
        bound: analysis.bound.as_hartree(),
        convention: CONVENTION.into(),
    };
    let budget = encoding.budget.as_mut().ok_or_else(|| QError::Internal {
        location: "resource_precision::attach".into(),
        message: "SF representation budget missing".into(),
    })?;
    budget.terms.push(term(info.bound));
    budget.omitted.retain(|s| s != FINITE_PRECISION_OMISSION);
    budget.omitted.push(sf_precision::OMISSION.into());
    encoding.model = encoding
        .model
        .replace(FINITE_PRECISION_OMISSION, sf_precision::OMISSION);
    encoding.coefficient_precision = Some(info);
    ctx.check_cancelled()?;
    Ok(())
}

fn omission(encoding: &EncodingInfo) -> &'static str {
    crate::resource_uniform::omission(
        encoding,
        if encoding.sf_operator_bound.is_some() {
            enclosure::OMISSION
        } else {
            sf_precision::OMISSION
        },
    )
}

fn operator_bounds_current(encoding: &EncodingInfo, n: usize) -> bool {
    (encoding.thc_operator_bound.is_none() || crate::resource_thc::enclosure::current(encoding, n))
        && (encoding.df_operator_bound.is_none() || df_enclosure::current(encoding, n))
        && (encoding.sf_operator_bound.is_none() || enclosure::current(encoding, n))
}

pub(crate) fn current(ctx: &Ctx, encoding: &EncodingInfo, n: usize) -> bool {
    if !operator_bounds_current(encoding, n) {
        return false;
    }
    if !crate::resource_thc::precision::current(ctx, encoding, n) {
        return false;
    }
    if ctx.check_cancelled().is_err() {
        return false;
    }
    if encoding.encoding != "single-factorization" {
        return encoding.coefficient_precision.is_none()
            && if encoding.encoding == "double-factorization" {
                df::current(ctx, encoding, n)
            } else {
                encoding.df_coefficient_precision.is_none()
            };
    }
    if encoding.df_coefficient_precision.is_some() {
        return false;
    }
    let Some(info) = &encoding.coefficient_precision else {
        return false;
    };
    let pairs = n
        .checked_add(1)
        .and_then(|v| n.checked_mul(v))
        .map(|v| v / 2);
    if info.method != sf_precision::METHOD
        || info.convention != CONVENTION
        || !(1..=64).contains(&info.coefficient_bits)
        || encoding.coefficient_bits != Some(info.coefficient_bits)
        || pairs != Some(info.orbital_pairs)
        || n == 0
        || encoding.rank.checked_add(1) != Some(info.branches.len())
        || info.branches.is_empty()
        || !encoding.model.contains(omission(encoding))
    {
        return false;
    }
    let bytes = (info.branches.len() as u64).saturating_mul(16);
    let Ok(_scratch) = qemicore_tensor::workspace::Reservation::new(ctx, bytes) else {
        return false;
    };
    for (i, b) in info.branches.iter().enumerate() {
        if ctx.check_cancelled().is_err() {
            return false;
        }
        if !branch_is_current(i, b) {
            return false;
        }
    }
    let sum = |f: fn(&CoefficientBranchInfo) -> f64| {
        reduce::sum(&info.branches.iter().map(f).collect::<Vec<_>>())
    };
    if ![info.root_bound, info.conditional_bound, info.bound]
        .iter()
        .all(|v| v.is_finite() && *v >= 0.0)
        || info.root_bound.to_bits() != sum(|b| b.root_bound).to_bits()
        || info.conditional_bound.to_bits() != sum(|b| b.conditional_bound).to_bits()
        || info.bound.to_bits() != (info.root_bound + info.conditional_bound).to_bits()
    {
        return false;
    }
    // Only normalization consistency, not a physical recomputation certificate.
    // Reported arithmetic identities above use exact bits; differently ordered
    // reductions of root weights and legacy lambda can differ by roundoff.
    let close = |a: f64, b: f64| {
        a.is_finite()
            && b.is_finite()
            && (a - b).abs()
                <= 64.0
                    * f64::EPSILON
                    * info.branches.len().saturating_add(n.saturating_mul(n)) as f64
                    * a.abs().max(b.abs()).max(f64::MIN_POSITIVE)
    };
    close(sum(|b| b.encoded_weight), encoding.lambda)
        && close(info.branches[0].original_weight, encoding.lambda_one_body)
        && close(sum(|b| b.original_weight), encoding.lambda)
        && encoding.budget.as_ref().is_some_and(|budget| {
            (if encoding.sf_operator_bound.is_some() {
                enclosure::current(encoding, n)
            } else {
                budget
                    .terms
                    .iter()
                    .filter(|t| t.source.as_deref() == Some(SOURCE))
                    .count()
                    == 1
                    && budget.terms.contains(&term(info.bound))
            }) && budget.omitted.iter().any(|s| s == omission(encoding))
                && !budget
                    .omitted
                    .iter()
                    .any(|s| s == FINITE_PRECISION_OMISSION)
        })
        && ctx.check_cancelled().is_ok()
}

fn branch_is_current(i: usize, b: &CoefficientBranchInfo) -> bool {
    if ![
        b.original_weight,
        b.encoded_weight,
        b.l1_error,
        b.ideal_norm,
        b.encoded_norm,
        b.root_bound,
        b.conditional_bound,
    ]
    .iter()
    .all(|v| v.is_finite() && *v >= 0.0)
    {
        return false;
    }
    let (norm, difference) = if i == 0 {
        (b.ideal_norm, b.l1_error)
    } else {
        (
            (2.0 * b.ideal_norm * b.ideal_norm - 1.0).max(1.0),
            2.0 * b.l1_error * (b.ideal_norm + b.encoded_norm),
        )
    };
    b.root_bound.to_bits() == ((b.encoded_weight - b.original_weight).abs() * norm).to_bits()
        && b.conditional_bound.to_bits() == (b.encoded_weight * difference).to_bits()
}

pub(crate) fn capabilities() -> serde_json::Value {
    serde_json::json!({
        "applies_to": ["single-factorization"],
        "path": "resource.encodings[].coefficient_precision",
        "method": sf_precision::METHOD,
        "nested_root_and_pair_tables": true,
        "fixed_ideal_scalar_restoration": true,
        "budget_term": "numeric",
        "omission": sf_precision::OMISSION,
        "complete_circuit_accuracy_certified": false,
        "automatic_width_allocation": true,
        "allocation_path": "task.encoding.sf_allocation",
        "double_factorization": df::capabilities()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cached_coefficient_validation_accounts_for_scratch_and_cancellation() {
        let spec = qemicore_common::schema::job::JobSpec::from_json(r#"{"mol":{"geom":"H 0 0 0\nH 0 0 0.74"},"method":{"method":"RHF","basis":"STO-3G"},"engine":{"cholesky_threshold":0.01,"stability":{"mode":"off"}},"task":{"prop":"resource","encoding":{"coefficient_bits":1}}}"#).unwrap();
        let result = crate::execute::execute(&Ctx::new(), &spec).unwrap();
        let mut e = result.resource.unwrap().encodings.remove(0);
        assert!(current(&Ctx::new().with_memory_limit(0), &e, 2));
        // Zero-padding preserves the coefficient arithmetic identities. This
        // component fixture is not a claim about the unchanged logical costs.
        e.coefficient_precision.as_mut().unwrap().branches.resize(
            70_000,
            CoefficientBranchInfo {
                original_weight: 0.0,
                encoded_weight: 0.0,
                l1_error: 0.0,
                ideal_norm: 0.0,
                encoded_norm: 0.0,
                root_bound: 0.0,
                conditional_bound: 0.0,
            },
        );
        e.rank = 69_999;
        let ctx = Ctx::new();
        assert!(current(&ctx, &e, 2));
        assert_eq!(ctx.memory().used(), 0);
        let limited = Ctx::new().with_memory_limit(16 * 70_000 - 1);
        assert!(!current(&limited, &e, 2));
        assert_eq!(limited.memory().used(), 0);
        ctx.cancel_token().cancel();
        assert!(!current(&ctx, &e, 2));
    }
}
