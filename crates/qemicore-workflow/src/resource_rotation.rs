//! Opt-in DF rotation accounting over the actual selected cost representation.
use qemicore_common::schema::{
    df_allocation::DfAllocationInfo,
    df_rotation::{DfRotationBranchInfo, DfRotationPrecisionInfo},
    error_term::{ConfidenceBasis, ErrorTerm, TermKind},
    job::JobSpec,
    result::EncodingInfo,
};
use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_resource::encoding::{self, df_precision, df_rotation};
use qemicore_tensor::{dense::Matrix, reduce, workspace::Reservation};

#[cfg(test)]
mod tests;

pub(crate) const SOURCE: &str = "DF orbital rotation precision: native-df-coefficient-rotation/1; finite-root-weighted orbital projector and squared-operator replacement bounds; ordinary f64, not an outward-rounded enclosure";
const CONVENTION: &str = "native-df-coefficient-rotation/1: adjacent-plane nearest-dyadic-turn orbital rotations, ties away from zero; individual normalized projectors, no orthogonality assumption for rounded columns; eta=2 sum_i |b_i| projector_error_i; one-body contribution=w0 eta0 and squared contribution=wl 4 tl etal with finite alias weights/coefficients; fixed original scalar restoration; coefficient and rotation terms included separately once; existing DF allocation excludes rotation error from its searched allowance; no uniform-state, gate-synthesis, physical or outward-rounded certificate";

const ENCLOSED_CONVENTION: &str = "Original-source enclosed DF allocation: these native point orbital diagnostics describe the selected controls but are not additional allowance terms. The source DF enclosure replaces overlapping truncation, coefficients, orbital and restoration discrepancies once; actual selected widths and downward QPE determine costs.";

pub(crate) fn mark_enclosed(row: &mut EncodingInfo) {
    if let Some(i) = &mut row.df_rotation_precision {
        i.convention = ENCLOSED_CONVENTION.into();
    }
}

fn term(bound: f64) -> ErrorTerm {
    let mut term = ErrorTerm::symmetric(TermKind::Numeric, bound, ConfidenceBasis::Bound);
    term.source = Some(SOURCE.into());
    term
}

fn convention(joint: bool) -> String {
    if joint {
        CONVENTION.replace(
            "existing DF allocation excludes rotation error from its searched allowance",
            "rotation-aware DF allocation includes rotation error for every searched candidate; an unmet search retains the reference without claiming the allowance is met",
        )
    } else {
        CONVENTION.into()
    }
}

fn summary_bytes(n: usize, factors: usize) -> Result<u64> {
    (n as u64)
        .checked_mul(8)
        .and_then(|v| v.checked_add(64))
        .and_then(|v| v.checked_mul(factors as u64))
        .ok_or_else(|| internal("factor summary storage overflow"))
}

pub(crate) fn workspace_bytes(n: usize, factors: usize) -> Result<u64> {
    df_rotation::workspace_bytes(n, factors)?
        .checked_add(summary_bytes(n, factors)?)
        .and_then(|v| {
            (factors as u64)
                .checked_add(1)?
                .checked_mul(512)?
                .checked_add(v)
        })
        .ok_or_else(|| internal("rotation report workspace overflow"))
}

pub(crate) fn apply(
    ctx: &Ctx,
    rows: &mut [EncodingInfo],
    corrected: &Matrix<f64>,
    vectors: &[Matrix<f64>],
    reference_threshold: f64,
    allocation: Option<&DfAllocationInfo>,
) -> Result<()> {
    ctx.check_cancelled()?;
    let Some(row) = rows
        .iter_mut()
        .find(|e| e.encoding == "double-factorization")
    else {
        return Ok(()); // No fictitious rotation diagnostic for an absent DF row.
    };
    let threshold = allocation
        .and_then(|a| a.selected.and_then(|i| a.candidates.get(i)))
        .map_or(reference_threshold, |c| c.threshold);
    let cb = row
        .coefficient_bits
        .ok_or_else(|| internal("missing DF coefficient width"))?;
    let rb = row
        .rotation_bits
        .ok_or_else(|| internal("missing DF angle width"))?;
    let n = corrected.rows();
    let scoped = ctx.child("df-orbital-precision");
    scoped.memory().check(workspace_bytes(n, vectors.len())?)?;
    let _summary = Reservation::new(&scoped, summary_bytes(n, vectors.len())?)?;
    let summary = {
        let _scratch = Reservation::new(&scoped, 128 * n as u64 * n as u64)?;
        encoding::double_factorize(&scoped, vectors, threshold)?
    };
    let a = df_rotation::analyze_vectors(&scoped, corrected, vectors, &summary, cb, rb)?;
    let coefficient = row
        .df_coefficient_precision
        .as_ref()
        .ok_or_else(|| internal("missing DF coefficient metadata"))?;
    if a.coefficients.lambda.as_hartree().to_bits() != row.lambda.to_bits()
        || a.coefficients.bound.as_hartree().to_bits() != coefficient.bound.to_bits()
        || summary.rank != row.rank
        || Some(summary.eigenvectors) != row.eigenvectors
    {
        return Err(internal(
            "rotation model and selected DF cost representation differ",
        ));
    }
    let _report = Reservation::new(&scoped, 512 * (vectors.len() as u64 + 1))?;
    let info = DfRotationPrecisionInfo {
        method: df_rotation::METHOD.into(),
        coefficient_bits: cb,
        rotation_bits: rb,
        branches: a
            .branches
            .iter()
            .map(|b| DfRotationBranchInfo {
                encoded_weight: b.encoded_weight.as_hartree(),
                encoded_norm: b.encoded_norm,
                conditional_bound: b.conditional_bound,
                bound: b.bound.as_hartree(),
                reconstruction_residual: b.reconstruction_residual,
                angles: b.angles,
            })
            .collect(),
        coefficient_bound: a.coefficients.bound.as_hartree(),
        rotation_bound: a.rotation_bound.as_hartree(),
        combined_bound: a.bound.as_hartree(),
        convention: convention(allocation.is_some_and(|a| a.min_rotation_bits.is_some())),
    };
    if let Some(selected) = allocation.and_then(|a| a.selected.and_then(|i| a.candidates.get(i)))
        && selected.rotation_bits.is_some()
        && (selected.rotation_bits != Some(rb)
            || selected.rotation_bound.map(f64::to_bits) != Some(info.rotation_bound.to_bits()))
    {
        return Err(internal(
            "selected rotation bound/width differs from reconstructed DF row",
        ));
    }
    let budget = row
        .budget
        .as_mut()
        .ok_or_else(|| internal("missing DF budget"))?;
    budget.terms.push(term(info.rotation_bound));
    budget.omitted.retain(|s| s != df_precision::OMISSION);
    budget.omitted.push(df_rotation::OMISSION.into());
    row.model = row
        .model
        .replace(df_precision::OMISSION, df_rotation::OMISSION);
    row.df_rotation_precision = Some(info);
    ctx.check_cancelled()?;
    Ok(())
}

#[cfg(test)]
pub(crate) fn current(ctx: &Ctx, row: &EncodingInfo, n: usize, spec: &JobSpec) -> bool {
    current_enclosed(ctx, row, n, spec, None)
}

pub(crate) fn current_enclosed(
    ctx: &Ctx,
    row: &EncodingInfo,
    n: usize,
    spec: &JobSpec,
    enclosed: Option<&qemicore_common::schema::df_allocation::enclosed::Info>,
) -> bool {
    let omission = crate::resource_uniform::omission(
        row,
        if row.df_operator_bound.is_some() {
            crate::resource_precision::df_enclosure::OMISSION
        } else {
            df_rotation::OMISSION
        },
    );
    let joint = enclosed.is_none()
        && spec
            .task
            .encoding
            .as_ref()
            .and_then(|e| e.df_allocation.as_ref())
            .is_some_and(crate::resource_df_allocation::rotations_requested);
    let requested = spec.task.encoding.as_ref().is_some_and(|e| {
        e.df_rotation_precision.unwrap_or(false)
            || e.df_allocation
                .as_ref()
                .is_some_and(crate::resource_df_allocation::rotations_requested)
    });
    if !requested || row.encoding != "double-factorization" {
        return row.df_rotation_precision.is_none();
    }
    let (Some(info), Some(coefficient), Some(budget)) = (
        &row.df_rotation_precision,
        &row.df_coefficient_precision,
        &row.budget,
    ) else {
        return false;
    };
    if n == 0
        || ctx.check_cancelled().is_err()
        || info.method != df_rotation::METHOD
        || info.convention
            != if crate::resource_df_allocation::enclosed::selected(enclosed).is_some() {
                ENCLOSED_CONVENTION.into()
            } else {
                convention(joint)
            }
        || Some(info.rotation_bits) != row.rotation_bits
        || Some(info.coefficient_bits) != row.coefficient_bits
        || info.branches.len() != coefficient.branches.len()
        || info.branches.len() != coefficient.conditional_eigenvalues.len()
        || info.coefficient_bound.to_bits() != coefficient.bound.to_bits()
        || !row.model.contains(omission)
    {
        return false;
    }
    for (i, ((b, c), &count)) in info
        .branches
        .iter()
        .zip(&coefficient.branches)
        .zip(&coefficient.conditional_eigenvalues)
        .enumerate()
    {
        if ctx.check_cancelled().is_err() || !branch_current(i, b, c, count, n) {
            return false;
        }
    }
    let Ok(_scratch) = Reservation::new(ctx, (info.branches.len() as u64).saturating_mul(16))
    else {
        return false;
    };
    let sum = reduce::sum(&info.branches.iter().map(|b| b.bound).collect::<Vec<_>>());
    [info.rotation_bound, info.combined_bound]
        .iter()
        .all(|v| v.is_finite() && *v >= 0.0)
        && info.rotation_bound.to_bits() == sum.to_bits()
        && info.combined_bound.to_bits() == (info.coefficient_bound + sum).to_bits()
        && (if row.df_operator_bound.is_some() {
            crate::resource_precision::df_enclosure::current(row, n)
        } else {
            budget
                .terms
                .iter()
                .filter(|t| t.source.as_deref() == Some(SOURCE))
                .count()
                == 1
                && budget.terms.contains(&term(info.rotation_bound))
        })
        && budget.omitted.iter().filter(|s| *s == omission).count() == 1
        && !budget.omitted.iter().any(|s| s == df_precision::OMISSION)
        && ctx.check_cancelled().is_ok()
}

fn branch_current(
    i: usize,
    b: &DfRotationBranchInfo,
    c: &qemicore_common::schema::result::CoefficientBranchInfo,
    count: usize,
    n: usize,
) -> bool {
    if ![
        b.encoded_weight,
        b.encoded_norm,
        b.conditional_bound,
        b.bound,
        b.reconstruction_residual,
    ]
    .iter()
    .all(|v| v.is_finite() && *v >= 0.0)
        || count.checked_mul(n - 1) != Some(b.angles)
        || b.encoded_weight.to_bits() != c.encoded_weight.to_bits()
        || b.encoded_norm.to_bits() != c.encoded_norm.to_bits()
        || b.conditional_bound > 2.0 * b.encoded_norm * (1.0 + 64.0 * f64::EPSILON)
        || (count == 0
            && [b.bound, b.conditional_bound, b.reconstruction_residual]
                .iter()
                .any(|v| *v != 0.0))
    {
        return false;
    }
    let polynomial = if i == 0 {
        b.conditional_bound
    } else {
        4.0 * b.encoded_norm * b.conditional_bound
    };
    b.bound.to_bits() == (b.encoded_weight * polynomial).to_bits()
}

fn internal(message: &str) -> QError {
    QError::Internal {
        location: "resource_rotation".into(),
        message: message.into(),
    }
}
