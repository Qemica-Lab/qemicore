//! Frozen pre-transport ordered contraction, kept independent as a bitwise oracle.
use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_resource::encoding::DoubleFactorized;
use qemicore_tensor::{dense::Matrix, workspace::Reservation};
fn spectral_bytes(n: usize, matrices: u64) -> u64 {
    (n as u64)
        .saturating_mul(n as u64)
        .saturating_mul(8)
        .saturating_mul(matrices)
}
fn spectral_invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "legacy spectral oracle".into(),
        message: message.into(),
    }
}
fn spectral_numeric(message: &str) -> QError {
    QError::Numeric {
        operation: "legacy spectral oracle".into(),
        message: message.into(),
    }
}
pub(super) fn contract(
    ctx: &Ctx,
    source: &DoubleFactorized<'_>,
    density: &Matrix<f64>,
) -> Result<(Matrix<f64>, Matrix<f64>)> {
    ctx.check_cancelled()?;
    let n = source.orbitals();
    if density.rows() != n || density.cols() != n || !density.all_finite() {
        return Err(spectral_invalid(
            "expected a finite density matching the orbital count",
        ));
    }
    ctx.memory().check(spectral_bytes(n, 5))?;
    let _scratch = Reservation::new(ctx, spectral_bytes(n, 3))?;
    let mut j = Matrix::zeros(n, n);
    let mut k = Matrix::zeros(n, n);
    for (u, f) in source.rotations().iter().zip(&source.summary().eigenvalues) {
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
