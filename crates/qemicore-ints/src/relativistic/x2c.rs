//! Native spin-free one-electron exact two-component (SF-X2C-1e) decoupling.
//!
//! Restricted kinetic balance, with the rest mass subtracted:
//! `D = [[V,T],[T,W/(4c²)-T]]`, `M = diag(S,T/(2c²))`, `W = p·V·p`.
//! The upper N roots define the electronic subspace (not the roots above zero).
//! `X = C_small C_large^-1`, `S_tilde = S + X^T T X/(2c²)`, and
//! `h = R^T [V + TX + X^T T + X^T(W/(4c²)-T)X] R`, with
//! `R = S^-1/2 (S^-1/2 S_tilde S^-1/2)^-1/2 S^1/2`.
//! Equations: <https://orca-manual.mpi-muelheim.mpg.de/contents/essentialelements/relativistic.html#exact-two-component-theory-x2c>.
//!
//! We obtain R through the polar decomposition of the electronic large-component
//! block, avoiding a general nonsymmetric inverse. This is a finite-basis
//! one-electron library API. [`point_nuclear_hamiltonian`] and
//! [`gaussian_nuclear_hamiltonian`] decontract and recontract the supplied basis.
//! Normal X2C SCF jobs accept point or explicit Gaussian nuclei.
//! [`picture_change`] supplies scalar position and second-moment operators; [`response`] supplies
//! analytic first and mixed matrix/nuclear derivatives including decoupling response.
//! The decoupling is spin-free; [`crate::relativistic::soc::x2c`] transforms
//! the one-electron spin–orbit operator with it. No two-electron picture
//! change or heavy-element accuracy certification is implied.

use qemicore_common::{QError, Result, ctx::Ctx, units::SPEED_OF_LIGHT_AU};
use qemicore_tensor::{dense::Matrix, linalg::eigh, workspace::Reservation};

mod integrals;
pub use integrals::{Integrals, gaussian_nuclear_integrals, point_nuclear_integrals};
mod nuclei;
pub use nuclei::{GaussianNuclei, NuclearModel};
#[cfg(test)]
mod gaussian_tests;
mod molecular;
pub mod picture_change;
pub mod response;
pub use molecular::{
    MolecularHamiltonian, WorkPlan, gaussian_nuclear_hamiltonian, gaussian_nuclear_work_plan,
    point_nuclear_hamiltonian, point_nuclear_work_plan,
};

/// Validated size of the dense reference decoupling, not a theoretical limit.
pub const MAX_AOS: usize = 128;
const METRIC_FLOOR: f64 = 1e-10;
const RESIDUAL_TOL: f64 = 1e-8;

/// Decoupled Hamiltonian and transformation, all in the supplied AO ordering.
/// The context reservation is retained for as long as these arrays are alive.
#[derive(Debug)]
pub struct Hamiltonian<'ctx> {
    /// Scalar one-electron Hamiltonian in Hartree; replaces T+V, not the ERIs.
    pub hcore: Matrix<f64>,
    /// Original overlap (unchanged; no basis functions are discarded).
    pub overlap: Matrix<f64>,
    /// Small-to-large coefficient map X in the restricted-kinetic-balance basis.
    pub decoupling: Matrix<f64>,
    /// Large-component renormalizer R, satisfying R^T S_tilde R = S.
    pub renormalization: Matrix<f64>,
    /// Upper N generalized Dirac eigenvalues in Hartree, rest mass subtracted.
    pub electronic_energies: Vec<f64>,
    /// Separation between the highest lower-branch and lowest upper-branch root.
    pub branch_gap: f64,
    /// Maximum absolute error in the renormalized metric after S orthogonalization.
    pub metric_residual: f64,
    /// Maximum absolute scaled Dirac eigenproblem residual.
    pub eigen_residual: f64,
    _reservation: Reservation<'ctx>,
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "relativistic.x2c".into(),
        message: message.into(),
    }
}

fn numeric(message: &str) -> QError {
    QError::Numeric {
        operation: "spin-free X2C decoupling".into(),
        message: message.into(),
    }
}

/// Decouple finite real symmetric S, T, V and W matrices in atomic units.
///
/// Uses CODATA 2018 c and native deterministic f64 eigensolvers. W must contain
/// the SAME scalar potential as V; consistency cannot be inferred from matrices.
/// Inputs must share a 1..=128 dimensional AO basis. S and T must have relative
/// smallest eigenvalues greater than 1e-10; no silent linear-dependence pruning.
///
/// # Errors
/// Rejects malformed/nonfinite/asymmetric inputs; ill-conditioned metrics or
/// large-component projection; a branch gap below c²; orthogonalized Dirac
/// elements above 100 c²; residuals above 1e-8; cancellation or insufficient
/// memory. These bounded numerical guards are not a physical accuracy claim.
pub fn decouple<'ctx>(
    ctx: &'ctx Ctx,
    s: &Matrix<f64>,
    t: &Matrix<f64>,
    v: &Matrix<f64>,
    w: &Matrix<f64>,
) -> Result<Hamiltonian<'ctx>> {
    decouple_at_speed(ctx, s, t, v, w, SPEED_OF_LIGHT_AU)
}

pub(crate) fn decouple_at_speed<'ctx>(
    ctx: &'ctx Ctx,
    s: &Matrix<f64>,
    t: &Matrix<f64>,
    v: &Matrix<f64>,
    w: &Matrix<f64>,
    c: f64,
) -> Result<Hamiltonian<'ctx>> {
    ctx.check_cancelled()?;
    let n = s.rows();
    if !(1..=MAX_AOS).contains(&n) {
        return Err(invalid("require 1..=128 AOs"));
    }
    for matrix in [s, t, v, w] {
        if matrix.rows() != n
            || matrix.cols() != n
            || !matrix.all_finite()
            || !matrix.is_symmetric(1e-12 * matrix.max_abs())
        {
            return Err(invalid(
                "S, T, V, W must be finite symmetric matrices of the same size",
            ));
        }
    }
    let retained = reserve(ctx, (4 * n * n + n) * 8)?;
    let _scratch = reserve(ctx, 80 * n * n * 8)?;
    let (sh, si) = roots(ctx, s)?;
    let (_, ti) = roots(ctx, t)?;
    let small_basis = scale(&ti, 2.0_f64.sqrt() * c);
    let lower = scale(w, 1.0 / (4.0 * c * c)).axpy(-1.0, t)?;
    let d = dirac(&si, &small_basis, t, v, &lower)?;
    let dscale = d.max_abs().max(1.0);
    if !d.all_finite() || dscale > 100.0 * c * c {
        return Err(numeric("Dirac matrix exceeds the validated scaling range"));
    }
    let scaled = scale(&d, 1.0 / dscale);
    let (energies, vectors) = eigh(ctx, &scaled)?;
    let eigen_residual = eigen_residual(&scaled, &energies, &vectors)?;
    let branch_gap = (energies[n] - energies[n - 1]) * dscale;
    if !branch_gap.is_finite() || branch_gap < c * c || eigen_residual > RESIDUAL_TOL {
        return Err(numeric(
            "unresolved electronic branch or Dirac eigenproblem residual",
        ));
    }
    ctx.check_cancelled()?;
    let (a, b) = electronic_blocks(&vectors, n);
    let (polar, polar_inv) = roots(ctx, &a.matmul(&a.transpose())?)?;
    if polar_inv.norm() > 1e4 {
        return Err(numeric(
            "electronic large-component projection is too small",
        ));
    }
    let q = a.transpose().matmul(&polar_inv)?;
    let r = si.matmul(&polar)?.matmul(&sh)?;
    let xr = small_basis.matmul(&b)?.matmul(&q)?.matmul(&sh)?;
    let x = xr.matmul(&si.matmul(&polar_inv)?.matmul(&sh)?)?;
    let metric = congruence(&r, s)?.axpy(1.0 / (2.0 * c * c), &congruence(&xr, t)?)?;
    let metric_error = congruence(&si, &metric)?.axpy(-1.0, &Matrix::identity(n))?;
    let metric_residual = metric_error.max_abs();
    if !metric_error.all_finite() || metric_residual > RESIDUAL_TOL {
        return Err(numeric("renormalized overlap residual exceeds 1e-8"));
    }
    // Evaluate the block expression, not E+ minus a rest-mass-sized number.
    let cross = r.transpose().matmul(t)?.matmul(&xr)?;
    let h = congruence(&r, v)?
        .axpy(1.0, &cross)?
        .axpy(1.0, &cross.transpose())?
        .axpy(1.0, &congruence(&xr, &lower)?)?;
    if !h.all_finite() || !x.all_finite() || !r.all_finite() {
        return Err(numeric("nonfinite transformed Hamiltonian"));
    }
    ctx.check_cancelled()?;
    Ok(Hamiltonian {
        hcore: symmetric(&h),
        overlap: s.clone(),
        decoupling: x,
        renormalization: r,
        electronic_energies: energies[n..].iter().map(|e| e * dscale).collect(),
        branch_gap,
        metric_residual,
        eigen_residual,
        _reservation: retained,
    })
}

// Minimum 1 MiB makes even bounded small-job reservations visible to admission
// control, and covers vector/allocator overhead beyond the dense-array estimate.
fn reserve(ctx: &Ctx, bytes: usize) -> Result<Reservation<'_>> {
    Reservation::new(ctx, (bytes as u64).max(1 << 20))
}

fn scale(a: &Matrix<f64>, factor: f64) -> Matrix<f64> {
    let mut out = Matrix::zeros(a.rows(), a.cols());
    for j in 0..a.cols() {
        for i in 0..a.rows() {
            out.set(i, j, a.get(i, j) * factor);
        }
    }
    out
}

fn symmetric(a: &Matrix<f64>) -> Matrix<f64> {
    let mut out = a.clone();
    for j in 0..a.cols() {
        for i in 0..j {
            let value = 0.5 * a.get(i, j) + 0.5 * a.get(j, i);
            out.set(i, j, value);
            out.set(j, i, value);
        }
    }
    out
}

fn congruence(c: &Matrix<f64>, a: &Matrix<f64>) -> Result<Matrix<f64>> {
    Ok(symmetric(&c.transpose().matmul(a)?.matmul(c)?))
}

fn roots(ctx: &Ctx, a: &Matrix<f64>) -> Result<(Matrix<f64>, Matrix<f64>)> {
    ctx.check_cancelled()?;
    let magnitude = a.max_abs();
    if !a.all_finite() || magnitude <= f64::MIN_POSITIVE {
        return Err(numeric("singular or nonfinite metric"));
    }
    let scaled = scale(&symmetric(a), 1.0 / magnitude);
    let (values, vectors) = eigh(ctx, &scaled)?;
    if values[0] <= METRIC_FLOOR * values[values.len() - 1] || values[0] <= 0.0 {
        return Err(numeric(
            "metric or large-component projection is not well-conditioned positive definite",
        ));
    }
    if eigen_residual(&scaled, &values, &vectors)? > RESIDUAL_TOL {
        return Err(numeric("metric eigensolver residual exceeds 1e-8"));
    }
    let mut root = vectors.clone();
    let mut inverse = vectors.clone();
    for (j, &value) in values.iter().enumerate() {
        let factor = value.sqrt() * magnitude.sqrt();
        for i in 0..values.len() {
            root.set(i, j, vectors.get(i, j) * factor);
            inverse.set(i, j, vectors.get(i, j) / factor);
        }
    }
    Ok((
        symmetric(&root.matmul(&vectors.transpose())?),
        symmetric(&inverse.matmul(&vectors.transpose())?),
    ))
}

fn dirac(
    si: &Matrix<f64>,
    bi: &Matrix<f64>,
    t: &Matrix<f64>,
    v: &Matrix<f64>,
    lower: &Matrix<f64>,
) -> Result<Matrix<f64>> {
    let n = si.rows();
    let mut d = Matrix::square(2 * n);
    let vv = congruence(si, v)?;
    let tt = si.transpose().matmul(t)?.matmul(bi)?;
    let ww = congruence(bi, lower)?;
    for j in 0..n {
        for i in 0..n {
            d.set(i, j, vv.get(i, j));
            d.set(i, j + n, tt.get(i, j));
            d.set(j + n, i, tt.get(i, j));
            d.set(i + n, j + n, ww.get(i, j));
        }
    }
    Ok(d)
}

fn electronic_blocks(vectors: &Matrix<f64>, n: usize) -> (Matrix<f64>, Matrix<f64>) {
    let (mut a, mut b) = (Matrix::square(n), Matrix::square(n));
    for j in 0..n {
        for i in 0..n {
            a.set(i, j, vectors.get(i, j + n));
            b.set(i, j, vectors.get(i + n, j + n));
        }
    }
    (a, b)
}

fn eigen_residual(a: &Matrix<f64>, values: &[f64], vectors: &Matrix<f64>) -> Result<f64> {
    let mut rhs = vectors.clone();
    for (j, &value) in values.iter().enumerate() {
        for i in 0..values.len() {
            rhs.set(i, j, vectors.get(i, j) * value);
        }
    }
    let residual = a.matmul(vectors)?.axpy(-1.0, &rhs)?;
    if !residual.all_finite() {
        return Err(numeric("nonfinite eigensolver residual"));
    }
    Ok(residual.max_abs())
}

#[cfg(test)]
mod tests;
