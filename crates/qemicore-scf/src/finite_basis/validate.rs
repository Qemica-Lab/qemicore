//! Validation for the supplied finite-basis solver boundary.
use super::{Hamiltonian, Settings};
use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_tensor::{dense::Matrix, linalg};

pub(super) fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "scf.finite_basis".into(),
        message: message.into(),
    }
}

pub(super) fn inputs(
    ctx: &Ctx,
    h: Hamiltonian<'_>,
    occ: [usize; 2],
    settings: Settings,
) -> Result<()> {
    ctx.check_cancelled()?;
    let n = h.overlap.rows();
    if n == 0 || occ[0] < occ[1] || occ[0] > n || !h.constant.as_hartree().is_finite() {
        return Err(invalid(
            "nonempty basis, valid alpha>=beta occupations and finite constant required",
        ));
    }
    symmetric(ctx, h.overlap, n)?;
    symmetric(ctx, h.core, n)?;
    controls(settings)
}

fn controls(settings: Settings) -> Result<()> {
    let second = settings.second_order;
    let stability = settings.stability;
    if !settings.convergence.is_finite()
        || settings.convergence <= 0.
        || settings.max_iterations == 0
        || !settings.linear_dependency_threshold.is_finite()
        || settings.linear_dependency_threshold <= 0.
        || !settings.level_shift.as_hartree().is_finite()
        || settings.level_shift.as_hartree() < 0.
        || second.max_micro == 0
        || !second.initial_trust.is_finite()
        || second.initial_trust <= 0.
        || !second.max_trust.is_finite()
        || second.max_trust <= 0.
        || second.max_trust > std::f64::consts::FRAC_PI_2
        || !second.stall_improvement.is_finite()
        || !(0. ..=1.).contains(&second.stall_improvement)
        || !stability.threshold.is_finite()
        || stability.threshold < 0.
        || stability.max_iterations == 0
        || !stability.tolerance.is_finite()
        || stability.tolerance <= 0.
        || !stability.follow_step.is_finite()
        || stability.follow_step <= 0.
        || stability.follow_step > std::f64::consts::FRAC_PI_2
    {
        return Err(invalid(
            "finite positive solver tolerances/limits and nonnegative shifts required",
        ));
    }
    Ok(())
}

fn symmetric(ctx: &Ctx, m: &Matrix<f64>, n: usize) -> Result<()> {
    if m.rows() != n || m.cols() != n {
        return Err(invalid(
            "square common-basis overlap and core matrices required",
        ));
    }
    finite(ctx, m)?;
    let tolerance = 1e-12 * m.max_abs().max(1.);
    for i in 0..n {
        ctx.check_cancelled()?;
        for j in 0..i {
            if (m.get(i, j) - m.get(j, i)).abs() > tolerance {
                return Err(invalid("overlap and core matrices must be symmetric"));
            }
        }
    }
    Ok(())
}

fn finite(ctx: &Ctx, m: &Matrix<f64>) -> Result<()> {
    for chunk in m.as_slice().chunks(256) {
        ctx.check_cancelled()?;
        if chunk.iter().any(|v| !v.is_finite()) {
            return Err(invalid("finite matrix entries required"));
        }
    }
    Ok(())
}

pub(super) fn orthogonalizer(
    ctx: &Ctx,
    overlap: &Matrix<f64>,
    occupied: usize,
    settings: Settings,
) -> Result<Matrix<f64>> {
    // Refuse an indefinite metric rather than silently treating a negative
    // direction as an ordinary linear dependency. The shared native helper
    // keeps its exact orthogonalizer arithmetic after this extra validation.
    let (values, _) = linalg::eigh(ctx, overlap)?;
    let tolerance = 1e-12 * overlap.max_abs().max(1.);
    if values.iter().any(|&v| v < -tolerance) {
        return Err(invalid("overlap must be positive semidefinite"));
    }
    let x = linalg::sqrt_inv_sym(ctx, overlap, settings.linear_dependency_threshold)?;
    if x.cols() < occupied {
        return Err(invalid("retained overlap rank cannot hold the occupation"));
    }
    orthonormal(ctx, overlap, &x)?;
    Ok(x)
}

pub(super) fn guess(
    ctx: &Ctx,
    h: Hamiltonian<'_>,
    x: &Matrix<f64>,
    supplied: Option<&Matrix<f64>>,
) -> Result<Matrix<f64>> {
    let Some(c) = supplied else {
        return crate::driver::diagonalize(ctx, h.core, x).map(|(_, c)| c);
    };
    if c.rows() != x.rows() || c.cols() != x.cols() {
        return Err(invalid(
            "guess must span the complete retained orbital space",
        ));
    }
    orthonormal(ctx, h.overlap, c)?;
    // Metric-orthonormal columns can still include discarded directions when
    // the overlap cutoff is nonzero. Require the accepted numerical subspace.
    let projected = x.matmul(&x.transpose().matmul(h.overlap)?.matmul(c)?)?;
    if projected.axpy(-1., c)?.max_abs() > 1e-8 * c.max_abs().max(1.) {
        return Err(invalid("guess lies outside the retained overlap subspace"));
    }
    Ok(c.clone())
}

fn orthonormal(ctx: &Ctx, overlap: &Matrix<f64>, c: &Matrix<f64>) -> Result<()> {
    finite(ctx, c)?;
    let metric = c.transpose().matmul(overlap)?.matmul(c)?;
    for i in 0..metric.rows() {
        ctx.check_cancelled()?;
        for j in 0..metric.cols() {
            let expected = f64::from(i == j);
            if !metric.get(i, j).is_finite() || (metric.get(i, j) - expected).abs() > 1e-8 {
                return Err(invalid("orbital frame must be metric-orthonormal"));
            }
        }
    }
    Ok(())
}

pub(super) fn output(
    ctx: &Ctx,
    overlap: &Matrix<f64>,
    c: &Matrix<f64>,
    density: &Matrix<f64>,
    occupied: usize,
    scale: f64,
    settings: Settings,
) -> Result<()> {
    orthonormal(ctx, overlap, c)?;
    finite(ctx, density)?;
    let reconstructed = crate::driver::density_from_coefficients(c, occupied, c.rows(), scale);
    // Independently guard the shared drivers' occupied-first final frame.
    // Preserving a converged projector is not iterative root tracking.
    let tolerance = settings.convergence.sqrt().clamp(1e-7, 1e-3) * density.max_abs().max(1.);
    finite(ctx, &reconstructed)?;
    if reconstructed.axpy(-1., density)?.max_abs() > tolerance {
        return Err(invalid(
            "final occupied orbital labels do not represent the converged density",
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn final_density_must_match_the_reported_occupation_not_just_stationarity() {
        let ctx = Ctx::new();
        let c = Matrix::identity(2);
        let mut p = Matrix::zeros(2, 2);
        p.set(1, 1, 2.);
        assert!(output(&ctx, &c, &c, &p, 1, 2., Settings::default()).is_err());
        p.set(1, 1, 0.);
        p.set(0, 0, 2.);
        assert!(output(&ctx, &c, &c, &p, 1, 2., Settings::default()).is_ok());
    }
}
