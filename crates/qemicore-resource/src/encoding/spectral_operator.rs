//! Common ordered spectral arithmetic; transported columns need not be orthonormal.
use super::{spectral_bytes, spectral_invalid, spectral_numeric};
use qemicore_common::{Result, ctx::Ctx};
use qemicore_tensor::{dense::Matrix, workspace::Reservation};

/// Kernel peak and scratch; original rank <= n retains its previous 5/3 matrix admission.
pub(super) fn workspace_bytes(n: usize, rank: usize) -> Result<(u64, u64)> {
    let square = qemicore_tensor::operator::matrix_bytes::<f64>(n)?;
    let rectangular = n
        .checked_mul(rank)
        .and_then(|v| v.checked_mul(2))
        .and_then(|v| rank.checked_mul(rank).and_then(|r| v.checked_add(r)))
        .and_then(|v| v.checked_mul(8))
        .and_then(|v| u64::try_from(v).ok())
        .ok_or_else(|| spectral_invalid("spectral kernel workspace overflow"))?;
    let scratch = rectangular.max(
        square
            .checked_mul(3)
            .ok_or_else(|| spectral_invalid("spectral kernel workspace overflow"))?,
    );
    let total = square
        .checked_mul(2)
        .and_then(|v| v.checked_add(scratch))
        .filter(|&v| isize::try_from(v).is_ok())
        .ok_or_else(|| spectral_invalid("spectral kernel workspace overflow"))?;
    Ok((total, scratch))
}

pub(super) fn reconstruct(
    ctx: &Ctx,
    n: usize,
    rotations: &[Matrix<f64>],
    values: &[Vec<f64>],
    index: usize,
) -> Result<Matrix<f64>> {
    ctx.check_cancelled()?;
    let Some(u) = rotations.get(index) else {
        return Err(spectral_invalid("factor index is out of range"));
    };
    ctx.memory().check(spectral_bytes(n, 1))?;
    let mut w = Matrix::zeros(n, n);
    for p in 0..n {
        ctx.check_cancelled()?;
        for q in 0..=p {
            let value = values[index]
                .iter()
                .enumerate()
                .map(|(i, f)| f * u.get(p, i) * u.get(q, i))
                .sum();
            w.set(p, q, value);
            w.set(q, p, value);
        }
    }
    if !w.all_finite() {
        return Err(spectral_numeric("nonfinite reconstructed factor"));
    }
    Ok(w)
}

pub(super) fn contract(
    ctx: &Ctx,
    n: usize,
    rotations: &[Matrix<f64>],
    values: &[Vec<f64>],
    density: &Matrix<f64>,
) -> Result<(Matrix<f64>, Matrix<f64>)> {
    ctx.check_cancelled()?;
    if density.rows() != n || density.cols() != n || !density.all_finite() {
        return Err(spectral_invalid(
            "expected a finite density matching the orbital count",
        ));
    }
    let rank = values.iter().map(Vec::len).max().unwrap_or(0);
    let (total, scratch) = workspace_bytes(n, rank)?;
    ctx.memory().check(total)?;
    let _scratch = Reservation::new(ctx, scratch)?;
    let mut j = Matrix::zeros(n, n);
    let mut k = Matrix::zeros(n, n);
    for (u, f) in rotations.iter().zip(values) {
        ctx.check_cancelled()?;
        let r = f.len();
        if r == 0 {
            continue;
        }
        let mut pu = Matrix::<f64>::zeros(n, r);
        for p in 0..n {
            ctx.check_cancelled()?;
            for a in 0..r {
                pu.set(p, a, (0..n).map(|q| density.get(p, q) * u.get(q, a)).sum());
            }
        }
        let mut d = Matrix::<f64>::zeros(r, r);
        for a in 0..r {
            ctx.check_cancelled()?;
            for b in 0..r {
                d.set(a, b, (0..n).map(|p| u.get(p, a) * pu.get(p, b)).sum());
            }
        }
        let trace: f64 = f
            .iter()
            .enumerate()
            .map(|(a, value)| value * d.get(a, a))
            .sum();
        let mut ud = Matrix::<f64>::zeros(n, r);
        for p in 0..n {
            ctx.check_cancelled()?;
            for (b, fb) in f.iter().enumerate() {
                ud.set(
                    p,
                    b,
                    f.iter()
                        .enumerate()
                        .map(|(a, fa)| u.get(p, a) * fa * d.get(a, b) * fb)
                        .sum(),
                );
            }
            for q in 0..n {
                let w: f64 = f
                    .iter()
                    .enumerate()
                    .map(|(a, fa)| fa * u.get(p, a) * u.get(q, a))
                    .sum();
                j.set(p, q, j.get(p, q) + w * trace);
                k.set(
                    p,
                    q,
                    k.get(p, q) + (0..r).map(|a| ud.get(p, a) * u.get(q, a)).sum::<f64>(),
                );
            }
        }
        if !j.all_finite() || !k.all_finite() {
            return Err(spectral_numeric("nonfinite Coulomb/exchange contraction"));
        }
    }
    Ok((j, k))
}
