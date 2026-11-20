//! Reference-shape and resource admission before constructing Hessian operators.
use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_tensor::{dense::Matrix, operator::matrix_bytes};

// The orbital frame is assumed orthonormal in its own overlap metric, which
// this matrix-only interface does not receive. Do not confuse shape/finite
// validation with a stationarity, full-rank, or physical-reference certificate.
pub(super) fn reference(
    ctx: &Ctx,
    focks: &[&Matrix<f64>],
    coefficients: &[&Matrix<f64>],
    occupations: &[usize],
    exact_exchange: f64,
) -> Result<()> {
    ctx.check_cancelled()?;
    if focks.is_empty()
        || focks.len() != coefficients.len()
        || focks.len() != occupations.len()
        || !exact_exchange.is_finite()
    {
        return Err(invalid(
            "matching spin channels and finite exact exchange are required",
        ));
    }
    let n = focks[0].rows();
    let bytes = reference_bytes(n, focks.len())?;
    for ((fock, c), &occupied) in focks.iter().zip(coefficients).zip(occupations) {
        if fock.rows() != n
            || fock.cols() != n
            || c.rows() != n
            || c.cols() == 0
            || c.cols() > n
            || occupied > c.cols()
        {
            return Err(invalid(
                "require square common-basis Fock matrices, compatible orbital frames and occupations within their columns",
            ));
        }
        for matrix in [*fock, *c] {
            for chunk in matrix.as_slice().chunks(256) {
                ctx.check_cancelled()?;
                if chunk.iter().any(|v| !v.is_finite()) {
                    return Err(invalid(
                        "Fock matrices and orbital coefficients must be finite",
                    ));
                }
            }
        }
        let tolerance = 1e-10 * fock.max_abs().max(1.);
        for i in 0..n {
            ctx.check_cancelled()?;
            for j in 0..i {
                if (fock.get(i, j) - fock.get(j, i)).abs() > tolerance {
                    return Err(invalid(
                        "real orbital Hessians require symmetric Fock matrices",
                    ));
                }
            }
        }
    }
    // Admission-only, matching caller-owned matrices elsewhere: 8 n^2 per
    // channel covers split frames, retained blocks and construction products.
    // Provider storage, Hessian applications and simultaneous operators are
    // additional. No reservation is silently held after returning an operator.
    ctx.memory().check(bytes)
}

/// Bytes [`reference`] admits for an operator over `channels` spin channels in
/// `functions` basis functions: eight square matrices a channel.
pub(crate) fn reference_bytes(functions: usize, channels: usize) -> Result<u64> {
    matrix_bytes::<f64>(functions)?
        .checked_mul(8 * channels as u64)
        .ok_or_else(|| invalid("Hessian reference workspace size overflow"))
}

pub(super) fn rohf(ctx: &Ctx, occupations: [usize; 2]) -> Result<()> {
    ctx.check_cancelled()?;
    if occupations[0] < occupations[1] {
        return Err(invalid(
            "ROHF requires alpha occupation at least beta occupation",
        ));
    }
    Ok(())
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "scf.second_order.reference".into(),
        message: message.into(),
    }
}
