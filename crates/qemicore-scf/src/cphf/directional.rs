//! Implicit RHF derivatives for a supplied differentiable AO Hamiltonian.
//!
//! Write `C' = C U`, `s = Cᵀ S' C`, and `U = -s/2 + K`, where K has only
//! antisymmetric occupied–virtual blocks. This symmetric metric transport
//! fixes the redundant occupied/occupied and virtual/virtual gauge without
//! dividing by energy gaps inside either subspace. It is not the derivative
//! of individually canonicalized orbitals.
//!
//! The metric transport produces P_m'. With the caller's explicit fixed-density
//! Fock derivative B = h' + G'(P), form
//! `D = Cᵀ [B + G(P_m')] C - (s F_MO + F_MO s)/2`.
//! The existing RHF orbital Hessian solves `H K_ai = -4 D_ai`. Thus the
//! response differentiates stationarity, not the SCF iteration history.
//! Full overlap rank and a smooth fixed-occupation root are required. CG tests
//! positive curvature in its search space, not global stability. No XC kernel,
//! automatic integral differentiation, second response, or root tracking is
//! implicit. The supplied integral provider must be the reference Hamiltonian.

use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_ints::Repulsion;
use qemicore_tensor::{dense::Matrix, workspace::Reservation};

use super::{conjugate_gradient, open_shell};
use crate::soscf;

pub mod molecular;
pub mod restricted_open;
pub mod unrestricted;

/// Maximum absolute defect of `Cᵀ S C = I` in the supplied full-rank reference.
pub const METRIC_TOLERANCE: f64 = 1e-8;

/// Largest admitted asymmetry `|M_ij - M_ji|` of a metric, a metric derivative
/// or a Fock matrix or derivative, as a fraction of a magnitude the whole matrix
/// is measured against: its own largest element `max |M_kl|` in `symmetric`,
/// and the larger of that and a caller's resolution in
/// [`symmetrize_unresolved`]. It is never relative to the pair it is applied
/// to. An element that vanishes by symmetry comes out of a quadrature or a
/// contraction as rounding noise of either sign, of the size of the last bits
/// of the elements that do not vanish, and has no magnitude of its own to be
/// compared with.
pub const SYMMETRY_TOLERANCE: f64 = 1e-12;

/// A stationary closed-shell reference, with occupied columns first.
#[derive(Debug, Clone, Copy)]
pub struct Reference<'a> {
    /// AO overlap metric. Projected/rectangular coefficient spaces are refused.
    pub overlap: &'a Matrix<f64>,
    /// Physical converged AO Fock matrix, not orbital eigenvalues.
    pub fock: &'a Matrix<f64>,
    /// Square complete coefficient matrix; each occupied column holds two electrons.
    pub coefficients: &'a Matrix<f64>,
    /// Number of occupied columns (zero and fully occupied spaces are allowed).
    pub occupied: usize,
    /// The same dense, fitted or direct two-electron operator as the reference.
    pub repulsion: &'a Repulsion,
}

/// Explicit derivatives in one caller-defined parameter direction.
#[derive(Debug, Clone, Copy)]
pub struct Perturbation<'a> {
    /// AO overlap derivative S'. Units follow the caller's parameter.
    pub overlap: &'a Matrix<f64>,
    /// `h' + G'(P)` at fixed reference AO density, including basis/operator
    /// motion and any two-electron derivative. Do not include `G(P')` here:
    /// the response solver adds it. For a fixed-basis one-electron field this
    /// is just the perturbing AO operator.
    pub fock_explicit: &'a Matrix<f64>,
}

/// One implicit directional response. Output memory remains reserved until drop.
#[derive(Debug)]
pub struct Response<'a> {
    /// C' in the symmetric metric-transport gauge, not canonical MO derivatives.
    pub coefficients: Matrix<f64>,
    /// Spin-summed AO P', including overlap-metric and orbital-relaxation terms.
    pub density: Matrix<f64>,
    /// Total AO F' = explicit derivative + G(P').
    pub fock: Matrix<f64>,
    /// Total transported MO Fock derivative, including C' on both sides.
    /// Its occupied–virtual blocks vanish to the response/reference tolerances.
    /// Its occupied and virtual diagonal blocks need not be diagonal.
    pub mo_fock: Matrix<f64>,
    /// CG iterations for this direction.
    pub iterations: usize,
    /// Relative CG residual (zero for a zero right-hand side).
    pub residual: f64,
    _memory: Reservation<'a>,
}

/// Retained output admission in fixed MiB classes; inputs/provider scratch extra.
///
/// # Errors
/// Refuses zero dimensions and byte-count overflow.
pub fn output_bytes(functions: usize) -> Result<u64> {
    let bytes = functions
        .checked_mul(functions)
        .and_then(|n| n.checked_mul(4 * 8))
        .and_then(|n| n.checked_add(4096 + (1 << 20) - 1))
        .filter(|&n| functions > 0 && isize::try_from(n).is_ok())
        .ok_or_else(|| invalid("output workspace overflow or empty basis"))?;
    u64::try_from((bytes >> 20) << 20).map_err(|_| invalid("output workspace overflow"))
}

/// Differentiate the stationary RHF density and a transported orbital frame.
///
/// Besides retained [`output_bytes`], reserves the existing conservative RHF
/// response scratch class from [`open_shell::workspace_bytes`]. Integral-provider
/// scratch and caller-owned inputs are additional. No finite differences run here.
/// One-body expectations can be differentiated as `Tr(P' V) + Tr(P V')` using
/// these density derivatives and the caller's explicit operator derivative.
///
/// # Errors
/// Refuses nonfinite/asymmetric/malformed data, incomplete or nonorthonormal
/// orbitals, a nonstationary reference, nonpositive CG search curvature,
/// nonconvergence, insufficient memory and cancellation. Hamiltonian provenance
/// and the correctness of explicit derivatives remain the caller's responsibility.
pub fn solve<'a>(
    ctx: &'a Ctx,
    reference: Reference<'_>,
    perturbation: Perturbation<'_>,
) -> Result<Response<'a>> {
    ctx.check_cancelled()?;
    let n = reference.coefficients.rows();
    if reference.coefficients.cols() != n {
        return Err(invalid(
            "full overlap rank and square coefficients are required",
        ));
    }
    open_shell::validate(
        ctx,
        [reference.fock; 2],
        [reference.coefficients; 2],
        [reference.occupied; 2],
        reference.repulsion,
        std::slice::from_ref(perturbation.fock_explicit),
    )?;
    symmetric(ctx, reference.overlap, n)?;
    symmetric(ctx, perturbation.overlap, n)?;
    let memory = Reservation::new(ctx, output_bytes(n)?)?;
    let _scratch = Reservation::new(ctx, open_shell::workspace_bytes(n, 1)?)?;
    let c = reference.coefficients;
    let ct = c.transpose();
    let metric = ct.matmul(reference.overlap)?.matmul(c)?;
    for i in 0..n {
        ctx.check_cancelled()?;
        for j in 0..n {
            let target = if i == j { 1. } else { 0. };
            if !metric.get(i, j).is_finite() || (metric.get(i, j) - target).abs() > METRIC_TOLERANCE
            {
                return Err(invalid(
                    "coefficients are not orthonormal in the supplied overlap",
                ));
            }
        }
    }
    let problem = soscf::Rhf::new(
        ctx,
        reference.fock,
        c,
        reference.occupied,
        reference.repulsion,
    )?;
    open_shell::stationary(&problem, [reference.fock; 2])?;
    let s = ct.matmul(perturbation.overlap)?.matmul(c)?;
    let mut u = soscf::scaled(&s, -0.5);
    let metric_c = c.matmul(&u)?;
    let metric_p = density_derivative(ctx, c, &metric_c, reference.occupied)?;
    let fmo = ct.matmul(reference.fock)?.matmul(c)?;
    let explicit = perturbation
        .fock_explicit
        .axpy(1., &reference.repulsion.build_g(ctx, &metric_p)?)?;
    let driving = ct
        .matmul(&explicit)?
        .matmul(c)?
        .axpy(-0.5, &s.matmul(&fmo)?.axpy(1., &fmo.matmul(&s)?)?)?;
    let mut rhs = Matrix::zeros(n - reference.occupied, reference.occupied);
    for a in reference.occupied..n {
        for i in 0..reference.occupied {
            rhs.set(a - reference.occupied, i, -driving.get(a, i));
        }
    }
    let (k, iterations, residual) = conjugate_gradient(ctx, &problem, &rhs)?;
    for a in reference.occupied..n {
        for i in 0..reference.occupied {
            let value = k.get(a - reference.occupied, i);
            u.set(a, i, u.get(a, i) + value);
            u.set(i, a, u.get(i, a) - value);
        }
    }
    let coefficients = c.matmul(&u)?;
    let density = density_derivative(ctx, c, &coefficients, reference.occupied)?;
    let fock = perturbation
        .fock_explicit
        .axpy(1., &reference.repulsion.build_g(ctx, &density)?)?;
    let mo_fock = ct
        .matmul(&fock)?
        .matmul(c)?
        .axpy(1., &u.transpose().matmul(&fmo)?)?
        .axpy(1., &fmo.matmul(&u)?)?;
    for m in [&coefficients, &density, &fock, &mo_fock] {
        for chunk in m.as_slice().chunks(8192) {
            ctx.check_cancelled()?;
            if chunk.iter().any(|v| !v.is_finite()) {
                return Err(invalid("nonfinite implicit response"));
            }
        }
    }
    Ok(Response {
        coefficients,
        density,
        fock,
        mo_fock,
        iterations,
        residual,
        _memory: memory,
    })
}

fn density_derivative(
    ctx: &Ctx,
    c: &Matrix<f64>,
    dc: &Matrix<f64>,
    occupied: usize,
) -> Result<Matrix<f64>> {
    let n = c.rows();
    let mut p = Matrix::zeros(n, n);
    for mu in 0..n {
        ctx.check_cancelled()?;
        for nu in 0..=mu {
            let mut value = 0.;
            for i in 0..occupied {
                value += 2. * (dc.get(mu, i) * c.get(nu, i) + c.get(mu, i) * dc.get(nu, i));
            }
            p.set(mu, nu, value);
            p.set(nu, mu, value);
        }
    }
    Ok(p)
}

/// Refuse a matrix that is not `n` by `n`, finite and symmetric to
/// [`SYMMETRY_TOLERANCE`] of its largest element.
///
/// The bound on a pair is `SYMMETRY_TOLERANCE * max(|a|, |b|, scale)` with
/// `scale` the largest element; `scale` is never below either member, so the
/// product is that bound. A zero matrix is symmetric.
pub(crate) fn symmetric(ctx: &Ctx, matrix: &Matrix<f64>, n: usize) -> Result<()> {
    match asymmetry(ctx, matrix, n)? {
        Measured::Nonconforming => Err(invalid("nonconforming overlap derivative or metric")),
        Measured::Finite { scale, defect } if defect <= SYMMETRY_TOLERANCE * scale => Ok(()),
        Measured::Nonfinite | Measured::Finite { .. } => Err(invalid(
            "overlap metric and derivative must be finite and symmetric",
        )),
    }
}

/// Bring a matrix that is symmetric by construction, but was summed in an
/// order that is not, to the symmetry `symmetric` and the response solvers
/// require. Returns whether the matrix was changed.
///
/// `resolution` is a magnitude in the matrix's own units below which the
/// caller's arithmetic does not resolve an element: for an explicit Fock
/// derivative, the largest element of the Fock matrix it is the derivative of.
/// The matrix's own largest element cannot serve. Where a whole derivative
/// vanishes by symmetry every element of it is rounding noise, and just off
/// such a geometry the elements that do not vanish are themselves smaller than
/// the noise is against them.
///
/// * A matrix already symmetric to [`SYMMETRY_TOLERANCE`] of its own largest
///   element is left bit for bit as it is.
/// * One that is not, and whose asymmetry is within `SYMMETRY_TOLERANCE *
///   resolution`, is replaced by its symmetric part `(M + Mᵀ)/2`: what is
///   removed is below the resolution.
/// * Any larger asymmetry is refused, as are nonfinite or nonconforming
///   matrices and a nonfinite or negative resolution.
///
/// A sum is not resolved by resolving its terms. A term left as it is, because
/// it is symmetric to its own largest element, carries an asymmetry that is
/// measured again against the sum, and where the terms cancel the sum's
/// largest element is the smaller one. The matrix a solver is handed is the
/// one to bring here, with the same resolution.
///
/// # Errors
/// Refuses a nonconforming or nonfinite matrix, a nonfinite or negative
/// resolution, an asymmetry above `SYMMETRY_TOLERANCE * resolution`, and
/// cancellation.
pub fn symmetrize_unresolved(
    ctx: &Ctx,
    matrix: &mut Matrix<f64>,
    n: usize,
    resolution: f64,
) -> Result<bool> {
    let (scale, defect) = match asymmetry(ctx, matrix, n)? {
        Measured::Nonconforming => {
            return Err(invalid("nonconforming explicit Fock derivative"));
        }
        Measured::Nonfinite => return Err(unresolved()),
        Measured::Finite { scale, defect } => (scale, defect),
    };
    if !resolution.is_finite() || resolution < 0. {
        return Err(invalid(
            "finite nonnegative symmetry resolution is required",
        ));
    }
    if defect <= SYMMETRY_TOLERANCE * scale {
        return Ok(false);
    }
    if defect > SYMMETRY_TOLERANCE * resolution {
        return Err(unresolved());
    }
    for i in 0..n {
        ctx.check_cancelled()?;
        for j in 0..i {
            let part = 0.5 * (matrix.get(i, j) + matrix.get(j, i));
            matrix.set(i, j, part);
            matrix.set(j, i, part);
        }
    }
    Ok(true)
}

/// What [`asymmetry`] found. Which message a refusal carries is the caller's:
/// the same measurement serves a metric and a Fock derivative.
enum Measured {
    /// Not `n` by `n`.
    Nonconforming,
    /// A NaN or an infinity somewhere.
    Nonfinite,
    /// Largest element `max |M_kl|` and largest defect `max |M_ij - M_ji|`.
    Finite { scale: f64, defect: f64 },
}

/// Largest element and largest `|M_ij - M_ji|` of a finite `n` by `n` matrix.
fn asymmetry(ctx: &Ctx, matrix: &Matrix<f64>, n: usize) -> Result<Measured> {
    if matrix.rows() != n || matrix.cols() != n {
        return Ok(Measured::Nonconforming);
    }
    let mut scale = 0.0_f64;
    for chunk in matrix.as_slice().chunks(8192) {
        ctx.check_cancelled()?;
        for v in chunk {
            if !v.is_finite() {
                return Ok(Measured::Nonfinite);
            }
            scale = scale.max(v.abs());
        }
    }
    let mut defect = 0.0_f64;
    for i in 0..n {
        ctx.check_cancelled()?;
        for j in 0..i {
            defect = defect.max((matrix.get(i, j) - matrix.get(j, i)).abs());
        }
    }
    Ok(Measured::Finite { scale, defect })
}

fn unresolved() -> QError {
    invalid(
        "explicit Fock derivative must be finite and symmetric to the resolution of its operator",
    )
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "cphf.directional".into(),
        message: message.into(),
    }
}

#[cfg(test)]
mod tests;
