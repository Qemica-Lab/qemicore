//! Implicit KS response with a moving AO metric and fixed occupations.
//!
//! Symmetric metric transport gives `C'_s = C_s(-C_s^T S' C_s/2 + K_s)`.
//! Both hybrid J/K and the XC kernel act on the resulting metric-density
//! derivative before solving the coupled orbital equation with native GMRES.
//! No canonical occupied/occupied or virtual/virtual energy gaps are divided.
//! Explicit nuclear integral/grid derivatives are supplied by the caller, not
//! assembled here. This interface alone is not a molecular KS Hessian.
//! Direct screening is frozen at the reference density as in the static API;
//! explicit derivatives must use this same piecewise convention. Screening
//! threshold crossings, basis-rank changes and root changes are not smooth here.

use super::{OrbitalResponse, gmres, invalid, numeric, project};
use crate::{
    cphf::{directional as hf, open_shell},
    fock::FockResponse,
    soscf::{self, SecondOrder},
};
use qemicore_common::{Result, ctx::Ctx};
use qemicore_tensor::{dense::Matrix, workspace::Reservation};

pub use hf::unrestricted::{Channel, Reference, output_bytes};

pub mod block;
pub mod operators;

/// Explicit derivatives in one caller-defined parameter direction.
#[derive(Debug, Clone, Copy)]
pub struct Perturbation<'a> {
    /// Common AO overlap derivative S'.
    pub overlap: &'a Matrix<f64>,
    /// Full fixed-density Fock derivatives, alpha then beta, including explicit
    /// core, hybrid two-electron, XC basis/grid/operator changes. Do not include
    /// density response; this solver adds it. Hybrid fractions are fixed.
    pub fock_explicit: [&'a Matrix<f64>; 2],
}

/// Relaxed KS derivative, retaining output storage until drop.
#[derive(Debug)]
pub struct Response<'ctx> {
    /// One-electron-per-orbital alpha/beta channels, including metric transport.
    /// RKS densities/coefficients coincide; sum both densities for total P'.
    pub spin: [Channel; 2],
    /// Arnoldi iterations across all restarts.
    pub iterations: usize,
    /// True relative orbital-equation residual, zero for a zero drive.
    pub residual: f64,
    _memory: Reservation<'ctx>,
}

/// Combined output, solver scratch and callback/constructor admission.
///
/// Caller-owned inputs, persistent grid tables and integral-provider scratch
/// are additional. The callback must reserve its own advertised scratch.
/// Only [`output_bytes`] remains reserved after a successful solve.
///
/// # Errors
/// Refuses empty/overflowed dimensions or unavailable callback estimates.
pub fn workspace_bytes(functions: usize, kernel: &dyn FockResponse) -> Result<u64> {
    estimate_workspace_bytes(functions, kernel.response_workspace_bytes()?)
}

/// Shape-only admission using a caller-supplied bound on kernel scratch.
/// Persistent kernel tables and integral-provider scratch are additional.
/// # Errors
/// Refuses empty/overflowed dimensions or size overflow.
pub fn estimate_workspace_bytes(functions: usize, callback: u64) -> Result<u64> {
    let constructor = functions
        .checked_mul(functions)
        .and_then(|n| n.checked_mul(16 * 8))
        .and_then(|n| u64::try_from(n).ok())
        .ok_or_else(|| invalid("directional constructor workspace overflow"))?;
    output_bytes(functions)?
        .checked_add(super::workspace_bytes(functions, 1)?)
        .and_then(|n| n.checked_add(constructor.max(callback)))
        .ok_or_else(|| invalid("directional combined workspace overflow"))
}

/// Differentiate a full-rank stationary UKS determinant without another SCF.
///
/// The reference's physical Focks must include XC and its integral provider
/// must match the Hamiltonian used to converge it. Fixed occupations, a smooth
/// root and the caller's explicit derivatives are prerequisites, not certified
/// by shape/stationarity checks. The kernel supplies the exact-exchange fraction.
/// A nonsymmetric/indefinite Jacobian is allowed; convergence is not stability.
/// No finite difference, molecular derivative assembly or root tracking occurs.
///
/// # Errors
/// Refuses malformed/nonfinite/asymmetric data, projected/nonorthonormal frames,
/// nonstationarity, invalid exchange/callback output, failed GMRES, cancellation
/// or insufficient memory. No partial derivative is returned.
pub fn solve_uks<'ctx>(
    ctx: &'ctx Ctx,
    reference: Reference<'_>,
    perturbation: Perturbation<'_>,
    kernel: &dyn FockResponse,
) -> Result<Response<'ctx>> {
    solve(ctx, reference, perturbation, kernel, false)
}

/// Shared-orbital restricted KS response, with one common explicit spin Fock.
///
/// Uses the closed-shell HF input shapes, but the Fock/explicit derivative must
/// include the actual functional and its explicit geometry response. The XC
/// callback always receives separate one-spin densities. With a spin-asymmetric
/// kernel the *sum* of transported spin occupied–virtual Fock derivatives
/// vanishes, not necessarily each one separately.
///
/// # Errors
/// As [`solve_uks`].
pub fn solve_rks<'ctx>(
    ctx: &'ctx Ctx,
    reference: hf::Reference<'_>,
    perturbation: hf::Perturbation<'_>,
    kernel: &dyn FockResponse,
) -> Result<Response<'ctx>> {
    solve(
        ctx,
        Reference {
            overlap: reference.overlap,
            fock: [reference.fock; 2],
            coefficients: [reference.coefficients; 2],
            occupied: [reference.occupied; 2],
            repulsion: reference.repulsion,
        },
        Perturbation {
            overlap: perturbation.overlap,
            fock_explicit: [perturbation.fock_explicit; 2],
        },
        kernel,
        true,
    )
}

fn validate(ctx: &Ctx, reference: Reference<'_>, perturbation: Perturbation<'_>) -> Result<()> {
    let n = reference.coefficients[0].rows();
    if reference
        .coefficients
        .iter()
        .any(|c| c.rows() != n || c.cols() != n)
    {
        return Err(invalid(
            "directional response requires complete square spin frames",
        ));
    }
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
    hf::symmetric(ctx, reference.overlap, n)?;
    hf::symmetric(ctx, perturbation.overlap, n)?;
    Ok(())
}

fn validate_metric(ctx: &Ctx, reference: operators::Reference<'_>) -> Result<()> {
    for c in reference.coefficients {
        let metric = c.transpose().matmul(reference.overlap)?.matmul(c)?;
        for i in 0..c.rows() {
            ctx.check_cancelled()?;
            for j in 0..c.rows() {
                let expected = if i == j { 1.0 } else { 0.0 };
                if !metric.get(i, j).is_finite()
                    || (metric.get(i, j) - expected).abs() > hf::METRIC_TOLERANCE
                {
                    return Err(invalid(
                        "spin coefficients are not orthonormal in the supplied overlap",
                    ));
                }
            }
        }
    }
    Ok(())
}

fn density_response(
    problem: &OrbitalResponse<'_>,
    direction: [&Matrix<f64>; 2],
    exchange: f64,
) -> Result<[Matrix<f64>; 2]> {
    let (ja, ka) = problem.interaction.build_jk(problem.ctx, direction[0])?;
    let (jb, kb) = problem.interaction.build_jk(problem.ctx, direction[1])?;
    let j = ja.axpy(1.0, &jb)?;
    let xc = problem.xc_response(direction)?;
    Ok([
        j.axpy(-exchange, &ka)?.axpy(1.0, xc.alpha())?,
        j.axpy(-exchange, &kb)?.axpy(1.0, xc.beta())?,
    ])
}

fn solve<'ctx>(
    ctx: &'ctx Ctx,
    reference: Reference<'_>,
    perturbation: Perturbation<'_>,
    kernel: &dyn FockResponse,
    restricted: bool,
) -> Result<Response<'ctx>> {
    ctx.check_cancelled()?;
    validate(ctx, reference, perturbation)?;
    let n = reference.coefficients[0].rows();
    let exchange = kernel.exact_exchange();
    if !exchange.is_finite() || !(0.0..=1.0).contains(&exchange) {
        return Err(invalid("exact exchange must be finite and in [0, 1]"));
    }
    ctx.memory().check(workspace_bytes(n, kernel)?)?;
    let memory = Reservation::new(ctx, output_bytes(n)?)?;
    let _scratch = Reservation::new(ctx, super::workspace_bytes(n, 1)?)?;
    let stage = ctx.stage("cpks/directional");
    let ctx = stage.ctx();
    validate_metric(ctx, reference.into())?;
    let interaction = super::interaction::linearized(
        ctx,
        reference.repulsion,
        reference.coefficients,
        reference.occupied,
        restricted,
    )?;
    let (spin, iterations, residual) = solve_operator_space(
        ctx,
        operators::Reference {
            interaction: super::operators::Interaction {
                operator: &interaction,
                extra_workspace_bytes: 0,
            },
            ..reference.into()
        },
        perturbation,
        kernel,
        ctx,
        restricted,
        exchange,
    )?;
    Ok(Response {
        spin,
        iterations,
        residual,
        _memory: memory,
    })
}

fn solve_operator_space(
    ctx: &Ctx,
    reference: operators::Reference<'_>,
    perturbation: Perturbation<'_>,
    kernel: &dyn FockResponse,
    kernel_ctx: &Ctx,
    restricted: bool,
    exchange: f64,
) -> Result<([Channel; 2], usize, f64)> {
    let n = reference.coefficients[0].rows();
    let hybrid = soscf::Uhf::with_exact_exchange(
        ctx,
        reference.fock,
        reference.coefficients,
        reference.occupied,
        reference.interaction.operator,
        exchange,
    )?;
    open_shell::stationary(&hybrid, reference.fock)?;
    let mut problem = OrbitalResponse::new(
        ctx,
        hybrid,
        reference.coefficients,
        reference.occupied,
        kernel,
        reference.interaction.operator,
    )?;
    problem.kernel_ctx = kernel_ctx;
    let diagonal = problem.hybrid.preconditioner();
    // Check the callback's full AO zero image, even when the final drive is zero.
    problem.apply(&soscf::zeros_like(&diagonal))?;
    let diagonal = project(diagonal, restricted)?;
    let Transport { mut u, fmo, rhs } = transport(&problem, reference, perturbation, exchange)?;
    let rhs = project(rhs, restricted)?;
    let (rotations, iterations, residual) =
        gmres::solve(ctx, &rhs, &diagonal, |v| problem.apply_space(v, restricted))?;
    for (spin, transport) in u.iter_mut().enumerate() {
        let k = &rotations[if restricted { 0 } else { spin }];
        for a in reference.occupied[spin]..n {
            for i in 0..reference.occupied[spin] {
                let v = k.get(a - reference.occupied[spin], i);
                transport.set(a, i, transport.get(a, i) + v);
                transport.set(i, a, transport.get(i, a) - v);
            }
        }
    }
    let spin = finish(&problem, reference, perturbation, &u, &fmo, exchange)?;
    ctx.check_cancelled()?;
    Ok((spin, iterations, residual))
}

struct Transport {
    u: Vec<Matrix<f64>>,
    fmo: Vec<Matrix<f64>>,
    rhs: soscf::Rotation,
}

fn transport(
    problem: &OrbitalResponse<'_>,
    reference: operators::Reference<'_>,
    perturbation: Perturbation<'_>,
    exchange: f64,
) -> Result<Transport> {
    let ctx = problem.ctx;
    let n = reference.coefficients[0].rows();
    let mut u = Vec::with_capacity(2);
    let mut metric_p = Vec::with_capacity(2);
    let mut fmo = Vec::with_capacity(2);
    for spin in 0..2 {
        let c = reference.coefficients[spin];
        let transport = soscf::scaled(
            &c.transpose().matmul(perturbation.overlap)?.matmul(c)?,
            -0.5,
        );
        metric_p.push(hf::unrestricted::density_derivative(
            ctx,
            c,
            &c.matmul(&transport)?,
            reference.occupied[spin],
        )?);
        u.push(transport);
        fmo.push(c.transpose().matmul(reference.fock[spin])?.matmul(c)?);
    }
    let metric_g = density_response(problem, [&metric_p[0], &metric_p[1]], exchange)?;
    let mut rhs = Vec::with_capacity(2);
    for spin in 0..2 {
        let c = reference.coefficients[spin];
        let explicit = perturbation.fock_explicit[spin].axpy(1.0, &metric_g[spin])?;
        let drive = c
            .transpose()
            .matmul(&explicit)?
            .matmul(c)?
            .axpy(1.0, &u[spin].matmul(&fmo[spin])?)?
            .axpy(1.0, &fmo[spin].matmul(&u[spin])?)?;
        let occupied = reference.occupied[spin];
        let mut block = Matrix::zeros(n - occupied, occupied);
        for a in occupied..n {
            for i in 0..occupied {
                block.set(a - occupied, i, -2.0 * drive.get(a, i));
            }
        }
        rhs.push(block);
    }
    Ok(Transport { u, fmo, rhs })
}

fn finish(
    problem: &OrbitalResponse<'_>,
    reference: operators::Reference<'_>,
    perturbation: Perturbation<'_>,
    u: &[Matrix<f64>],
    fmo: &[Matrix<f64>],
    exchange: f64,
) -> Result<[Channel; 2]> {
    let ctx = problem.ctx;
    let dc = [
        reference.coefficients[0].matmul(&u[0])?,
        reference.coefficients[1].matmul(&u[1])?,
    ];
    let dp = [
        hf::unrestricted::density_derivative(
            ctx,
            reference.coefficients[0],
            &dc[0],
            reference.occupied[0],
        )?,
        hf::unrestricted::density_derivative(
            ctx,
            reference.coefficients[1],
            &dc[1],
            reference.occupied[1],
        )?,
    ];
    let dg = density_response(problem, dp.each_ref(), exchange)?;
    let mut channels = Vec::with_capacity(2);
    for (spin, (coefficients, density)) in dc.into_iter().zip(dp).enumerate() {
        let c = reference.coefficients[spin];
        let fock = perturbation.fock_explicit[spin].axpy(1.0, &dg[spin])?;
        let mo_fock = c
            .transpose()
            .matmul(&fock)?
            .matmul(c)?
            .axpy(1.0, &u[spin].transpose().matmul(&fmo[spin])?)?
            .axpy(1.0, &fmo[spin].matmul(&u[spin])?)?;
        for m in [&coefficients, &density, &fock, &mo_fock] {
            for chunk in m.as_slice().chunks(8192) {
                ctx.check_cancelled()?;
                if chunk.iter().any(|x| !x.is_finite()) {
                    return Err(numeric("nonfinite directional KS response"));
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
    channels
        .try_into()
        .map_err(|_| invalid("two spin channels required"))
}

#[cfg(test)]
mod tests;
