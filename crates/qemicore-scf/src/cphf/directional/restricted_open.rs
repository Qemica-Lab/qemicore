//! ROHF moving-metric response in the nonredundant shared-orbital space.
//!
//! One frame has U = -CᵀS'C/2 + K. Metric density transport induces both spin
//! Focks. The explicit transported derivatives D_s drive closed/open,
//! closed/virtual and open/virtual rotations through -2(D_beta, D_alpha+D_beta,
//! D_alpha). The full shared-rotation ROHF Hessian includes the terms from
//! opposing spin gradients; stationarity of either spin alone is not required.
//! No effective ROHF orbital energies or canonical eigenvector derivatives enter.

use super::{METRIC_TOLERANCE, invalid, symmetric, unrestricted};
use crate::{
    cphf::{conjugate_gradient_rotation, open_shell},
    soscf,
};
use qemicore_common::{Result, ctx::Ctx};
use qemicore_ints::Repulsion;
use qemicore_tensor::{dense::Matrix, workspace::Reservation};

pub mod molecular;

/// Stationary full-rank ROHF reference; closed, open, virtual orbitals in order.
#[derive(Debug, Clone, Copy)]
pub struct Reference<'a> {
    /// Common AO overlap.
    pub overlap: &'a Matrix<f64>,
    /// Physical alpha/beta Focks, not a convention-dependent effective Fock.
    pub fock: [&'a Matrix<f64>; 2],
    /// One complete shared metric-orthonormal orbital frame.
    pub coefficients: &'a Matrix<f64>,
    /// Alpha/beta counts; alpha must be at least beta.
    pub occupied: [usize; 2],
    /// Same dense/direct/fitted two-electron provider as the reference.
    pub repulsion: &'a Repulsion,
}

/// Explicit S' and separate spin-Fock derivatives at fixed AO spin densities.
pub use unrestricted::Perturbation;

/// Shared-frame and spin-resolved first derivatives, retaining output storage.
#[derive(Debug)]
pub struct Response<'ctx> {
    /// Shared transported frame C', not effective-Fock eigenvector derivatives.
    pub coefficients: Matrix<f64>,
    /// Alpha/beta AO density derivatives, including metric transport.
    pub density: [Matrix<f64>; 2],
    /// Total AO Fock derivatives (explicit plus induced).
    pub fock: [Matrix<f64>; 2],
    /// Total transported MO Fock derivatives. Only the ROHF projected gradient
    /// vanishes: beta_oc, alpha_vo and (alpha+beta)_vc, not every spin vo block.
    pub mo_fock: [Matrix<f64>; 2],
    /// Iterations of the shared three-block response solve.
    pub iterations: usize,
    /// CG recurrence residual, not an independent error/root certificate.
    pub residual: f64,
    _memory: Reservation<'ctx>,
}

/// Conservative retained admission; the two-spin allowance also covers C'.
///
/// # Errors
/// Refuses empty or overflowing dimensions.
pub fn output_bytes(functions: usize) -> Result<u64> {
    unrestricted::output_bytes(functions)
}

/// Differentiate ROHF stationarity with one shared orbital response.
///
/// Requires a smooth full-rank fixed-occupation root. Internal closed/open/virtual
/// degeneracies use transported frames, not divisions by within-space gaps.
/// Uses the physical spin Focks and existing shared-rotation Hessian, independent
/// of Roothaan/Davidson effective-spectrum conventions. No SCF iteration, molecular
/// derivative assembly, XC kernel, Hessian job or physical-accuracy certificate
/// is implied. The caller owns the explicit derivatives and Hamiltonian identity.
///
/// # Errors
/// Refuses malformed/nonfinite/asymmetric data, incomplete/nonorthonormal frames,
/// beta occupation above alpha, nonstationarity in the shared rotation space,
/// nonpositive searched curvature, nonconvergence, memory failure or cancellation.
/// Retains output admission and temporarily reserves the one-direction two-spin
/// workspace. Provider scratch and the shared Hessian's 16-matrix admission are
/// additional. Failures return no partial response and release all reservations.
#[allow(clippy::too_many_lines)]
pub fn solve<'ctx>(
    ctx: &'ctx Ctx,
    reference: Reference<'_>,
    perturbation: Perturbation<'_>,
) -> Result<Response<'ctx>> {
    ctx.check_cancelled()?;
    let c = reference.coefficients;
    let n = c.rows();
    let [alpha, beta] = reference.occupied;
    if c.cols() != n || beta > alpha {
        return Err(invalid(
            "full-rank square shared frame and alpha >= beta are required",
        ));
    }
    for explicit in perturbation.fock_explicit {
        open_shell::validate(
            ctx,
            reference.fock,
            [c; 2],
            reference.occupied,
            reference.repulsion,
            std::slice::from_ref(explicit),
        )?;
    }
    symmetric(ctx, reference.overlap, n)?;
    symmetric(ctx, perturbation.overlap, n)?;
    let memory = Reservation::new(ctx, output_bytes(n)?)?;
    let _scratch = Reservation::new(ctx, open_shell::workspace_bytes(n, 1)?)?;
    let stage = ctx.stage("cphf/directional/rohf");
    let ctx = stage.ctx();
    let ct = c.transpose();
    let metric = ct.matmul(reference.overlap)?.matmul(c)?;
    for i in 0..n {
        ctx.check_cancelled()?;
        for j in 0..n {
            let expected = if i == j { 1. } else { 0. };
            if !metric.get(i, j).is_finite()
                || (metric.get(i, j) - expected).abs() > METRIC_TOLERANCE
            {
                return Err(invalid(
                    "shared frame is not orthonormal in the supplied overlap",
                ));
            }
        }
    }
    let problem = soscf::Rohf::new(
        ctx,
        reference.fock,
        c,
        reference.occupied,
        reference.repulsion,
    )?;
    open_shell::stationary(&problem, reference.fock)?;
    let s = ct.matmul(perturbation.overlap)?.matmul(c)?;
    let mut u = soscf::scaled(&s, -0.5);
    let metric_c = c.matmul(&u)?;
    let metric_p = [
        unrestricted::density_derivative(ctx, c, &metric_c, alpha)?,
        unrestricted::density_derivative(ctx, c, &metric_c, beta)?,
    ];
    let metric_g = unrestricted::spin_fock(ctx, reference.repulsion, metric_p.each_ref())?;
    let fmo = [
        ct.matmul(reference.fock[0])?.matmul(c)?,
        ct.matmul(reference.fock[1])?.matmul(c)?,
    ];
    let drive = |spin: usize| -> Result<Matrix<f64>> {
        ct.matmul(&perturbation.fock_explicit[spin].axpy(1., &metric_g[spin])?)?
            .matmul(c)?
            .axpy(
                -0.5,
                &s.matmul(&fmo[spin])?.axpy(1., &fmo[spin].matmul(&s)?)?,
            )
    };
    let d = [drive(0)?, drive(1)?];
    let spaces = [
        (beta..alpha, 0..beta),
        (alpha..n, 0..beta),
        (alpha..n, beta..alpha),
    ];
    let mut rhs = Vec::with_capacity(3);
    for (block, (rows, cols)) in spaces.iter().enumerate() {
        let mut values = Matrix::zeros(rows.len(), cols.len());
        for (i, row) in rows.clone().enumerate() {
            ctx.check_cancelled()?;
            for (j, col) in cols.clone().enumerate() {
                let value = match block {
                    0 => d[1].get(row, col),
                    1 => d[0].get(row, col) + d[1].get(row, col),
                    _ => d[0].get(row, col),
                };
                values.set(i, j, -2. * value);
            }
        }
        rhs.push(values);
    }
    let (k, iterations, residual) = conjugate_gradient_rotation(ctx, &problem, &rhs)?;
    for (block, (rows, cols)) in spaces.into_iter().enumerate() {
        for (i, row) in rows.enumerate() {
            for (j, col) in cols.clone().enumerate() {
                let value = k[block].get(i, j);
                u.set(row, col, u.get(row, col) + value);
                u.set(col, row, u.get(col, row) - value);
            }
        }
    }
    let coefficients = c.matmul(&u)?;
    let density = [
        unrestricted::density_derivative(ctx, c, &coefficients, alpha)?,
        unrestricted::density_derivative(ctx, c, &coefficients, beta)?,
    ];
    let induced = unrestricted::spin_fock(ctx, reference.repulsion, density.each_ref())?;
    let fock = [
        perturbation.fock_explicit[0].axpy(1., &induced[0])?,
        perturbation.fock_explicit[1].axpy(1., &induced[1])?,
    ];
    let mo = |spin: usize| -> Result<Matrix<f64>> {
        ct.matmul(&fock[spin])?
            .matmul(c)?
            .axpy(1., &u.transpose().matmul(&fmo[spin])?)?
            .axpy(1., &fmo[spin].matmul(&u)?)
    };
    let mo_fock = [mo(0)?, mo(1)?];
    for m in std::iter::once(&coefficients)
        .chain(&density)
        .chain(&fock)
        .chain(&mo_fock)
    {
        for chunk in m.as_slice().chunks(8192) {
            ctx.check_cancelled()?;
            if chunk.iter().any(|v| !v.is_finite()) {
                return Err(invalid("nonfinite shared-orbital response"));
            }
        }
    }
    ctx.check_cancelled()?;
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

#[cfg(test)]
mod tests;
