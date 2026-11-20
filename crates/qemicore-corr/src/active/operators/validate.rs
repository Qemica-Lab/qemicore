//! Boundary checks for shared active Hamiltonian construction.
use super::{ActiveSpace, Hamiltonian, Matrix};
use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_tensor::linalg;

pub(super) fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "active.operators".into(),
        message: message.into(),
    }
}

pub(super) fn finite(ctx: &Ctx, values: &[f64]) -> Result<()> {
    for chunk in values.chunks(256) {
        ctx.check_cancelled()?;
        if chunk.iter().any(|v| !v.is_finite()) {
            return Err(invalid("finite matrix and energy values required"));
        }
    }
    Ok(())
}

pub(super) fn symmetric(ctx: &Ctx, m: &Matrix<f64>, n: usize, relative: f64) -> Result<()> {
    if m.rows() != n || m.cols() != n {
        return Err(invalid("square common-basis operator required"));
    }
    finite(ctx, m.as_slice())?;
    let tolerance = relative * m.max_abs().max(1.);
    for i in 0..n {
        ctx.check_cancelled()?;
        for j in 0..i {
            if (m.get(i, j) - m.get(j, i)).abs() > tolerance {
                return Err(invalid("symmetric operator required"));
            }
        }
    }
    Ok(())
}

pub(super) fn inputs(
    ctx: &Ctx,
    h: Hamiltonian<'_>,
    c: &Matrix<f64>,
    space: &ActiveSpace,
) -> Result<()> {
    ctx.check_cancelled()?;
    let n = h.overlap.rows();
    if n == 0 || c.rows() != n || c.cols() == 0 || c.cols() > n {
        return Err(invalid(
            "nonempty compatible input basis and orbital frame required",
        ));
    }
    symmetric(ctx, h.overlap, n, 1e-12)?;
    symmetric(ctx, h.core, n, 1e-12)?;
    finite(ctx, c.as_slice())?;
    finite(ctx, &[h.constant.as_hartree()])?;
    for indices in [&space.core, &space.active] {
        if indices.iter().any(|&i| i >= c.cols()) || indices.windows(2).any(|p| p[0] >= p[1]) {
            return Err(invalid(
                "orbital indices must be strictly ascending and in range",
            ));
        }
    }
    if space
        .core
        .iter()
        .any(|i| space.active.binary_search(i).is_ok())
        || space.electrons > space.active.len().saturating_mul(2)
    {
        return Err(invalid(
            "disjoint core/active indices and valid active electron count required",
        ));
    }
    Ok(())
}

pub(super) fn frame(ctx: &Ctx, s: &Matrix<f64>, c: &Matrix<f64>) -> Result<()> {
    let (values, _) = linalg::eigh(ctx, s)?;
    let tolerance = 1e-12 * s.max_abs().max(1.);
    if values.iter().any(|&v| !v.is_finite() || v < -tolerance) {
        return Err(invalid("positive-semidefinite overlap required"));
    }
    let metric = c.transpose().matmul(s)?.matmul(c)?;
    finite(ctx, metric.as_slice())?;
    for i in 0..metric.rows() {
        ctx.check_cancelled()?;
        for j in 0..metric.cols() {
            if (metric.get(i, j) - f64::from(i == j)).abs() > 1e-8 {
                return Err(invalid("orbital frame must be metric-orthonormal"));
            }
        }
    }
    Ok(())
}

pub(super) fn tensor(ctx: &Ctx, eri: &[f64], m: usize) -> Result<()> {
    finite(ctx, eri)?;
    let tolerance = 1e-10 * eri.iter().fold(1.0_f64, |a, v| a.max(v.abs()));
    let at = |p, q, r, s| eri[((p * m + q) * m + r) * m + s];
    for p in 0..m {
        for q in 0..m {
            ctx.check_cancelled()?;
            for r in 0..m {
                for s in 0..m {
                    let value = at(p, q, r, s);
                    if (value - at(q, p, r, s)).abs() > tolerance
                        || (value - at(r, s, p, q)).abs() > tolerance
                    {
                        return Err(invalid(
                            "interaction must obey real chemists' integral symmetries",
                        ));
                    }
                }
            }
        }
    }
    Ok(())
}
