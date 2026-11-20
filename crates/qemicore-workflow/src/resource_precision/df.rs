//! DF coefficient accounting over the actual spectra already retained for costs.
use qemicore_common::schema::{
    error_term::{ConfidenceBasis, ErrorTerm, TermKind},
    result::{CoefficientBranchInfo, DfCoefficientPrecisionInfo, EncodingInfo},
};
use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_resource::encoding::{DoubleFactors, FINITE_PRECISION_OMISSION, df_precision};
use qemicore_tensor::{dense::Matrix, reduce, workspace::Reservation};

pub(super) const SOURCE: &str = "DF coefficient precision: native-df-nested-alias/2; root-weight and conditional-spectrum triangle bounds for the amplified operator at fixed ideal rotations and scalar restoration; ordinary f64, not an outward-rounded enclosure";
const CONVENTION: &str = "native-df-nested-alias/2: lambda [q0 C(B0) + sum_l ql (2 C(Bl)^2 - I)]; C(M)=sum_(pq,spin) M_pq a†_p a_q-tr(M) I; signed spectral coefficients in retained eigenvalue order, fixed ideal orthogonal rotations and exact spin averaging; compact root sampler over one-body plus nonempty factors, root_labels maps to original diagnostic labels; shared keep bits at both levels; original cost normalization and ideal nuclear/core/amplification restoration fixed; no Givens/uniform-state or gate-synthesis certificate; eigensolver and floating-point roundoff not enclosed";

fn term(bound: f64) -> ErrorTerm {
    let mut t = ErrorTerm::symmetric(TermKind::Numeric, bound, ConfidenceBasis::Bound);
    t.source = Some(SOURCE.into());
    t
}

pub(crate) fn attach(
    ctx: &Ctx,
    encoding: &mut EncodingInfo,
    corrected: &Matrix<f64>,
    factors: &DoubleFactors,
    bits: u32,
) -> Result<()> {
    let scoped = ctx.child("df-coefficient-precision");
    let analysis = df_precision::analyze(&scoped, corrected, factors, bits)?;
    if analysis.lambda.as_hartree().to_bits() != encoding.lambda.to_bits() {
        return Err(QError::Internal {
            location: "resource_precision::df::attach".into(),
            message: "DF coefficient model and cost normalization differ".into(),
        });
    }
    let info = DfCoefficientPrecisionInfo {
        method: df_precision::METHOD.into(),
        coefficient_bits: bits,
        root_labels: analysis.root_labels.clone(),
        conditional_eigenvalues: std::iter::once(corrected.rows())
            .chain(factors.eigenvalues.iter().map(Vec::len))
            .collect(),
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
        location: "resource_precision::df::attach".into(),
        message: "DF representation budget missing".into(),
    })?;
    budget.terms.push(term(info.bound));
    budget.omitted.retain(|s| s != FINITE_PRECISION_OMISSION);
    budget.omitted.push(df_precision::OMISSION.into());
    encoding.model = encoding
        .model
        .replace(FINITE_PRECISION_OMISSION, df_precision::OMISSION);
    encoding.df_coefficient_precision = Some(info);
    ctx.check_cancelled()?;
    Ok(())
}

pub(super) fn current(ctx: &Ctx, encoding: &EncodingInfo, n: usize) -> bool {
    let omission = if encoding.df_operator_bound.is_some() {
        super::df_enclosure::OMISSION
    } else if encoding.df_rotation_precision.is_some() {
        qemicore_resource::encoding::df_rotation::OMISSION
    } else {
        df_precision::OMISSION
    };
    let omission = crate::resource_uniform::omission(encoding, omission);
    if ctx.check_cancelled().is_err() || n == 0 || encoding.rank == 0 {
        return false;
    }
    let Some(info) = &encoding.df_coefficient_precision else {
        return false;
    };
    if info.method != df_precision::METHOD
        || info.convention != CONVENTION
        || !(1..=64).contains(&info.coefficient_bits)
        || encoding.coefficient_bits != Some(info.coefficient_bits)
        || !encoding.model.contains(omission)
        || !counts_match(ctx, encoding, info, n)
    {
        return false;
    }
    let Ok(_scratch) = Reservation::new(ctx, (info.branches.len() as u64).saturating_mul(16))
    else {
        return false;
    };
    for (i, b) in info.branches.iter().enumerate() {
        if ctx.check_cancelled().is_err() || !super::branch_is_current(i, b) {
            return false;
        }
        if info.conditional_eigenvalues[i] == 0
            && [
                b.original_weight,
                b.encoded_weight,
                b.ideal_norm,
                b.encoded_norm,
                b.l1_error,
            ]
            .iter()
            .any(|v| *v != 0.0)
        {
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
    // Consistency only: a cache audit, not these floating-point identities,
    // independently recomputes the chemistry and coefficient model.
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
            (if encoding.df_operator_bound.is_some() {
                super::df_enclosure::current(encoding, n)
            } else {
                budget
                    .terms
                    .iter()
                    .filter(|t| t.source.as_deref() == Some(SOURCE))
                    .count()
                    == 1
                    && budget.terms.contains(&term(info.bound))
            }) && budget.omitted.iter().any(|s| s == omission)
                && !budget
                    .omitted
                    .iter()
                    .any(|s| s == FINITE_PRECISION_OMISSION)
        })
        && ctx.check_cancelled().is_ok()
}

pub(crate) fn requested_widths_match(
    encoding: &EncodingInfo,
    spec: &qemicore_common::schema::job::JobSpec,
    selected_bits: Option<u32>,
    selected_rotation_bits: Option<u32>,
) -> bool {
    if encoding.encoding != "double-factorization" {
        return true;
    }
    let coefficient = spec
        .task
        .encoding
        .as_ref()
        .and_then(|e| e.coefficient_bits)
        .unwrap_or(qemicore_resource::encoding::DEFAULT_COEFFICIENT_BITS);
    let rotation = spec
        .task
        .encoding
        .as_ref()
        .and_then(|e| e.rotation_bits)
        .unwrap_or(qemicore_resource::encoding::DEFAULT_ROTATION_BITS);
    encoding.coefficient_bits == Some(selected_bits.unwrap_or(coefficient))
        && encoding.rotation_bits == Some(selected_rotation_bits.unwrap_or(rotation))
}

fn counts_match(
    ctx: &Ctx,
    encoding: &EncodingInfo,
    info: &DfCoefficientPrecisionInfo,
    n: usize,
) -> bool {
    if info.conditional_eigenvalues.first() != Some(&n)
        || info.conditional_eigenvalues.len() != info.branches.len()
        || info.root_labels.first() != Some(&0)
        || encoding.rank.checked_add(1) != Some(info.root_labels.len())
    {
        return false;
    }
    let mut rank = 0;
    let mut total = 0_usize;
    for (i, &count) in info.conditional_eigenvalues[1..].iter().enumerate() {
        if ctx.check_cancelled().is_err() || count > n {
            return false;
        }
        if count > 0 {
            rank += 1;
            if info.root_labels.get(rank) != Some(&(i + 1)) {
                return false;
            }
        }
        let Some(next) = total.checked_add(count) else {
            return false;
        };
        total = next;
    }
    rank == encoding.rank && encoding.eigenvectors == Some(total)
}

pub(super) fn capabilities() -> serde_json::Value {
    serde_json::json!({
        "applies_to": ["double-factorization"],
        "path": "resource.encodings[].df_coefficient_precision",
        "method": df_precision::METHOD,
        "nested_root_and_spectral_tables": true,
        "compact_nonempty_factor_root": true,
        "fixed_ideal_rotations": true,
        "fixed_ideal_scalar_restoration": true,
        "budget_term": "numeric",
        "omission": df_precision::OMISSION,
        "complete_circuit_accuracy_certified": false,
        "automatic_width_allocation": true,
        "allocation_path": "task.encoding.df_allocation"
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cache_shape_checks_keep_empty_factor_labels_and_account_for_scratch() {
        let spec = qemicore_common::schema::job::JobSpec::from_json(r#"{"mol":{"geom":"H 0 0 0\nH 0 0 0.74"},"method":{"method":"RHF","basis":"STO-3G"},"engine":{"cholesky_threshold":0.01,"stability":{"mode":"off"}},"task":{"prop":"resource","encoding":{"coefficient_bits":1}}}"#).unwrap();
        let result = crate::execute::execute(&Ctx::new(), &spec).unwrap();
        let mut e = result.resource.unwrap().encodings.remove(1);
        assert!(current(&Ctx::new().with_memory_limit(0), &e, 2));
        let p = e.df_coefficient_precision.as_mut().unwrap();
        p.conditional_eigenvalues.resize(70_000, 0);
        p.branches.resize(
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
        // Diagnostic labels may exceed rank, but empty retained factors add
        // neither compact root rows nor eigenvectors/nonempty-factor rank.
        let ctx = Ctx::new();
        assert!(current(&ctx, &e, 2));
        assert_eq!(ctx.memory().used(), 0);
        let short = Ctx::new().with_memory_limit(16 * 70_000 - 1);
        assert!(!current(&short, &e, 2));
        assert_eq!(short.memory().used(), 0);
        ctx.cancel_token().cancel();
        assert!(!current(&ctx, &e, 2));
    }
}
