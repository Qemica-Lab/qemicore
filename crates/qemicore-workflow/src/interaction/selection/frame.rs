//! Full-rank canonical fitting frame for retained-interaction rank selection.
//!
//! This adapter is used by retained rank-search dispatch and tested directly. It
//! composes native orthogonalization and factor congruence, never projects away
//! an overlap direction or attaches an AO coefficient residual to an energy.
use qemicore_common::{QError, Result, ctx::Ctx, hash::content_hash};
use qemicore_tensor::{dense::Matrix, linalg::sqrt_inv_sym, workspace::Reservation};

pub(crate) const ACCEPTANCE: f64 = 1e-8;

/// Owned matrices and transformed factors stay charged through selection/use.
pub(crate) struct Frame<'ctx> {
    pub q: Matrix<f64>,
    pub back: Matrix<f64>,
    pub factors: Vec<Matrix<f64>>,
    pub q_hash: String,
    pub back_hash: String,
    pub metric_residual: f64,
    pub inverse_residual: f64,
    _memory: Reservation<'ctx>,
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "engine.interaction.replacement_target_ha".into(),
        message: message.into(),
    }
}

fn overflow() -> QError {
    invalid("canonical rank-selection frame workspace overflow")
}

fn rounded(bytes: usize) -> Result<u64> {
    u64::try_from(bytes)
        .ok()
        .and_then(|v| v.checked_add((1 << 20) - 1))
        .map(|v| (v >> 20) << 20)
        .filter(|&v| isize::try_from(v).is_ok())
        .ok_or_else(overflow)
}

fn regions(n: usize, factors: usize) -> Result<(u64, u64)> {
    if n == 0 || factors == 0 {
        return Err(invalid(
            "canonical frame requires nonempty overlap and factors",
        ));
    }
    let matrix = n
        .checked_mul(n)
        .and_then(|v| v.checked_mul(8))
        .ok_or_else(overflow)?;
    let owned = factors
        .checked_add(2)
        .and_then(|v| matrix.checked_mul(v))
        .and_then(|v| {
            factors
                .checked_mul(size_of::<Matrix<f64>>())
                .and_then(|h| v.checked_add(h))
        })
        .and_then(|v| v.checked_add(4096))
        .ok_or_else(overflow)?;
    // Native eigensolver temporaries, transposes/congruences, identity checks
    // and serialized frame hashes coexist with the owned output region.
    let scratch = matrix
        .checked_mul(32)
        .and_then(|v| v.checked_add(1 << 20))
        .ok_or_else(overflow)?;
    Ok((rounded(owned)?, rounded(scratch)?))
}

/// Construction peak, excluding caller-owned overlap and source AO factors.
pub(crate) fn workspace_bytes(n: usize, factors: usize) -> Result<u64> {
    let (owned, scratch) = regions(n, factors)?;
    owned
        .checked_add(scratch)
        .filter(|&v| isize::try_from(v).is_ok())
        .ok_or_else(overflow)
}

fn identity_residual(ctx: &Ctx, value: &Matrix<f64>) -> Result<f64> {
    let mut residual = 0.0_f64;
    for i in 0..value.rows() {
        ctx.check_cancelled()?;
        for j in 0..value.cols() {
            let entry = value.get(i, j);
            if !entry.is_finite() {
                return Err(invalid("nonfinite canonical frame identity"));
            }
            residual = residual.max((entry - if i == j { 1. } else { 0. }).abs());
        }
    }
    Ok(residual)
}

fn validate(overlap: &Matrix<f64>, threshold: f64) -> Result<()> {
    if overlap.rows() == 0
        || overlap.cols() != overlap.rows()
        || !overlap.all_finite()
        || !overlap.is_symmetric(1e-12)
        || !threshold.is_finite()
        || threshold <= 0.
    {
        return Err(invalid(
            "finite symmetric overlap and positive finite dependency threshold required",
        ));
    }
    Ok(())
}

pub(crate) fn build<'ctx>(
    ctx: &'ctx Ctx,
    overlap: &Matrix<f64>,
    vectors: &[Matrix<f64>],
    threshold: f64,
) -> Result<Frame<'ctx>> {
    ctx.check_cancelled()?;
    validate(overlap, threshold)?;
    let n = overlap.rows();
    for vector in vectors {
        ctx.check_cancelled()?;
        if vector.rows() != n
            || vector.cols() != n
            || !vector.all_finite()
            || !vector.is_symmetric(1e-12 * vector.max_abs().max(1.))
        {
            return Err(invalid(
                "finite symmetric AO factors matching the overlap required",
            ));
        }
    }
    ctx.memory().check(workspace_bytes(n, vectors.len())?)?;
    let (owned, scratch) = regions(n, vectors.len())?;
    let memory = Reservation::new(ctx, owned)?;
    let _scratch = Reservation::new(ctx, scratch)?;
    let q = sqrt_inv_sym(ctx, overlap, threshold)?;
    if q.cols() != n {
        return Err(invalid(
            "full-space rank selection refuses a rank-deficient overlap; no projected-space allowance is defined",
        ));
    }
    let back = overlap.matmul(&q)?;
    let qt = q.transpose();
    let metric_residual = identity_residual(ctx, &qt.matmul(overlap)?.matmul(&q)?)?;
    let inverse_residual = identity_residual(ctx, &qt.matmul(&back)?)?
        .max(identity_residual(ctx, &back.matmul(&qt)?)?);
    if metric_residual > ACCEPTANCE || inverse_residual > ACCEPTANCE {
        return Err(invalid("canonical metric or inverse identity exceeds 1e-8"));
    }
    let q_hash = content_hash(&(n, n, q.as_slice()), "retained-thc-canonical-frame/1")?.to_string();
    let back_hash =
        content_hash(&(n, n, back.as_slice()), "retained-thc-inverse-frame/1")?.to_string();
    let mut factors = Vec::with_capacity(vectors.len());
    for vector in vectors {
        ctx.check_cancelled()?;
        let factor = qemicore_corr::ao2mo::one_electron(vector, &q)?;
        if !factor.all_finite() {
            return Err(invalid("nonfinite orthonormal source factor"));
        }
        factors.push(factor);
    }
    ctx.check_cancelled()?;
    Ok(Frame {
        q,
        back,
        factors,
        q_hash,
        back_hash,
        metric_residual,
        inverse_residual,
        _memory: memory,
    })
}
