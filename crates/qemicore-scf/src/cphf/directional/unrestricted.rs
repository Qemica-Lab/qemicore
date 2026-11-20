//! Coupled UHF derivatives with a moving AO metric and fixed occupations.
//!
//! Each spin uses `U_s = -C_s^T S' C_s/2 + K_s`. Its metric density derivative
//! contributes to both Coulomb fields and its own exchange field. The driving
//! MO derivative is `C_s^T (B_s + G_s(P'_metric)) C_s - {s_s,F_s}/2`.
//! The existing coupled UHF Hessian solves `H K = -2 D_vo`. No division by
//! occupied/occupied or virtual/virtual gaps fixes this transported-frame gauge.
//! This is differentiation of stationarity, not of SCF iteration history.

use super::{METRIC_TOLERANCE, invalid, symmetric};
use crate::{
    cphf::{conjugate_gradient_rotation, open_shell},
    soscf,
};
use qemicore_common::{Result, ctx::Ctx};
use qemicore_ints::Repulsion;
use qemicore_tensor::{dense::Matrix, workspace::Reservation};

pub mod molecular;

/// Stationary full-rank collinear reference, alpha then beta.
#[derive(Debug, Clone, Copy)]
pub struct Reference<'a> {
    /// Common AO overlap metric.
    pub overlap: &'a Matrix<f64>,
    /// Physical converged spin Fock matrices.
    pub fock: [&'a Matrix<f64>; 2],
    /// Complete square metric-orthonormal spin orbital frames, occupied first.
    pub coefficients: [&'a Matrix<f64>; 2],
    /// Occupations; either spin can be empty or fully occupied.
    pub occupied: [usize; 2],
    /// Same dense/direct/fitted two-electron operator as the reference.
    pub repulsion: &'a Repulsion,
}

/// Explicit derivatives in one caller-defined parameter direction.
#[derive(Debug, Clone, Copy)]
pub struct Perturbation<'a> {
    /// Common overlap derivative S'.
    pub overlap: &'a Matrix<f64>,
    /// `h_s' + G_s'(P_alpha,P_beta)` at fixed AO densities. Do not include
    /// density response: the coupled solver supplies that contribution.
    pub fock_explicit: [&'a Matrix<f64>; 2],
}

/// One spin's relaxed derivative, with one electron per occupied orbital.
#[derive(Debug)]
pub struct Channel {
    /// Orbital-frame derivative C', not canonical eigenvector derivatives.
    pub coefficients: Matrix<f64>,
    /// AO density derivative including metric transport and orbital response.
    pub density: Matrix<f64>,
    /// Total AO Fock derivative, explicit plus coupled density response.
    pub fock: Matrix<f64>,
    /// Transported MO Fock derivative, including both orbital derivatives.
    /// Occupied–virtual blocks vanish at response/reference convergence.
    pub mo_fock: Matrix<f64>,
}

/// Coupled first response; output storage remains reserved until drop.
#[derive(Debug)]
pub struct Response<'ctx> {
    /// Alpha and beta channels in that order.
    pub spin: [Channel; 2],
    /// Iterations of the single coupled solve.
    pub iterations: usize,
    /// Relative CG residual; zero for a zero right-hand side.
    pub residual: f64,
    _memory: Reservation<'ctx>,
}

/// Conservative retained output admission for both spin channels.
///
/// # Errors
/// Refuses empty dimensions or byte-count overflow.
pub fn output_bytes(functions: usize) -> Result<u64> {
    super::output_bytes(functions)?
        .checked_mul(2)
        .filter(|&bytes| isize::try_from(bytes).is_ok())
        .ok_or_else(|| invalid("unrestricted response output workspace overflow"))
}

/// Differentiate a stationary UHF reference without additional SCF solves.
///
/// Uses the supplied provider unchanged, symmetric metric transport and one
/// coupled occupied–virtual solve. Retains [`output_bytes`] and temporarily
/// reserves [`open_shell::workspace_bytes`] for one direction. The shared
/// Hessian constructor additionally admits `16 * nbf^2 * 8` bytes without a
/// retained reservation; provider scratch and caller-owned inputs are extra.
/// Smooth fixed-rank/fixed-occupation roots
/// are required. CG checks search curvature, not global stability or physical
/// accuracy. No XC kernel, molecular integral assembly, spin-flip response,
/// second derivative or root tracking is implicit. Caller-supplied explicit
/// derivatives and Hamiltonian provenance cannot be certified by this API.
///
/// # Errors
/// Refuses malformed/nonfinite/asymmetric inputs, incomplete/nonorthonormal
/// frames, nonstationary references, nonpositive CG curvature, nonconvergence,
/// insufficient memory and cancellation. No partial response is returned.
#[allow(clippy::too_many_lines)]
pub fn solve<'ctx>(
    ctx: &'ctx Ctx,
    reference: Reference<'_>,
    perturbation: Perturbation<'_>,
) -> Result<Response<'ctx>> {
    ctx.check_cancelled()?;
    let n = reference.coefficients[0].rows();
    if reference
        .coefficients
        .iter()
        .any(|c| c.rows() != n || c.cols() != n)
    {
        return Err(invalid(
            "full overlap rank and square spin coefficients are required",
        ));
    }
    // Validate each explicit spin matrix without cloning an untrusted large input.
    for explicit in perturbation.fock_explicit {
        open_shell::validate(
            ctx,
            reference.fock,
            reference.coefficients,
            reference.occupied,
            reference.repulsion,
            std::slice::from_ref(explicit),
        )?;
    }
    symmetric(ctx, reference.overlap, n)?;
    symmetric(ctx, perturbation.overlap, n)?;
    let memory = Reservation::new(ctx, output_bytes(n)?)?;
    let _scratch = Reservation::new(ctx, open_shell::workspace_bytes(n, 1)?)?;
    let stage = ctx.stage("cphf/directional/uhf");
    let ctx = stage.ctx();
    ctx.check_cancelled()?;
    for c in reference.coefficients {
        let metric = c.transpose().matmul(reference.overlap)?.matmul(c)?;
        for i in 0..n {
            ctx.check_cancelled()?;
            for j in 0..n {
                let expected = if i == j { 1. } else { 0. };
                if !metric.get(i, j).is_finite()
                    || (metric.get(i, j) - expected).abs() > METRIC_TOLERANCE
                {
                    return Err(invalid(
                        "spin coefficients are not orthonormal in the supplied overlap",
                    ));
                }
            }
        }
    }
    let problem = soscf::Uhf::new(
        ctx,
        reference.fock,
        reference.coefficients,
        reference.occupied,
        reference.repulsion,
    )?;
    open_shell::stationary(&problem, reference.fock)?;
    let [a, b] = reference.coefficients;
    let s = [
        a.transpose().matmul(perturbation.overlap)?.matmul(a)?,
        b.transpose().matmul(perturbation.overlap)?.matmul(b)?,
    ];
    let mut u = s.each_ref().map(|s| soscf::scaled(s, -0.5));
    let metric_p = [
        density_derivative(ctx, a, &a.matmul(&u[0])?, reference.occupied[0])?,
        density_derivative(ctx, b, &b.matmul(&u[1])?, reference.occupied[1])?,
    ];
    let metric_g = spin_fock(ctx, reference.repulsion, [&metric_p[0], &metric_p[1]])?;
    let fmo = [
        a.transpose().matmul(reference.fock[0])?.matmul(a)?,
        b.transpose().matmul(reference.fock[1])?.matmul(b)?,
    ];
    let mut rhs = Vec::with_capacity(2);
    for spin in 0..2 {
        let c = reference.coefficients[spin];
        let explicit = perturbation.fock_explicit[spin].axpy(1., &metric_g[spin])?;
        let drive = c.transpose().matmul(&explicit)?.matmul(c)?.axpy(
            -0.5,
            &s[spin]
                .matmul(&fmo[spin])?
                .axpy(1., &fmo[spin].matmul(&s[spin])?)?,
        )?;
        let occupied = reference.occupied[spin];
        let mut block = Matrix::zeros(n - occupied, occupied);
        for a in occupied..n {
            for i in 0..occupied {
                block.set(a - occupied, i, -2. * drive.get(a, i));
            }
        }
        rhs.push(block);
    }
    let (k, iterations, residual) = conjugate_gradient_rotation(ctx, &problem, &rhs)?;
    for spin in 0..2 {
        for a in reference.occupied[spin]..n {
            for i in 0..reference.occupied[spin] {
                let value = k[spin].get(a - reference.occupied[spin], i);
                u[spin].set(a, i, u[spin].get(a, i) + value);
                u[spin].set(i, a, u[spin].get(i, a) - value);
            }
        }
    }
    let dc = [a.matmul(&u[0])?, b.matmul(&u[1])?];
    let dp = [
        density_derivative(ctx, a, &dc[0], reference.occupied[0])?,
        density_derivative(ctx, b, &dc[1], reference.occupied[1])?,
    ];
    let dg = spin_fock(ctx, reference.repulsion, [&dp[0], &dp[1]])?;
    let mut channels = Vec::with_capacity(2);
    for (spin, (coefficients, density)) in dc.into_iter().zip(dp).enumerate() {
        let c = reference.coefficients[spin];
        let fock = perturbation.fock_explicit[spin].axpy(1., &dg[spin])?;
        let mo_fock = c
            .transpose()
            .matmul(&fock)?
            .matmul(c)?
            .axpy(1., &u[spin].transpose().matmul(&fmo[spin])?)?
            .axpy(1., &fmo[spin].matmul(&u[spin])?)?;
        for m in [&coefficients, &density, &fock, &mo_fock] {
            for chunk in m.as_slice().chunks(8192) {
                ctx.check_cancelled()?;
                if chunk.iter().any(|x| !x.is_finite()) {
                    return Err(invalid("nonfinite unrestricted response"));
                }
            }
        }
        channels.push(Channel {
            coefficients,
            density,
            fock,
            mo_fock,
        });
    }
    ctx.check_cancelled()?;
    let spin = channels
        .try_into()
        .map_err(|_| invalid("two spin response channels are required"))?;
    Ok(Response {
        spin,
        iterations,
        residual,
        _memory: memory,
    })
}

pub(crate) fn density_derivative(
    ctx: &Ctx,
    c: &Matrix<f64>,
    dc: &Matrix<f64>,
    occupied: usize,
) -> Result<Matrix<f64>> {
    // Parent has a factor two per orbital. Scaling retains its exact symmetric
    // storage convention, while UHF has one electron per occupied spin orbital.
    Ok(soscf::scaled(
        &super::density_derivative(ctx, c, dc, occupied)?,
        0.5,
    ))
}

pub(crate) fn spin_fock(
    ctx: &Ctx,
    eri: &Repulsion,
    density: [&Matrix<f64>; 2],
) -> Result<[Matrix<f64>; 2]> {
    let (ja, ka) = eri.build_jk(ctx, density[0])?;
    let (jb, kb) = eri.build_jk(ctx, density[1])?;
    let j = ja.axpy(1., &jb)?;
    Ok([j.axpy(-1., &ka)?, j.axpy(-1., &kb)?])
}

#[cfg(test)]
mod tests;
