//! Moving-metric real KS response through supplied linear operators.
//!
//! The caller supplies explicit overlap and fixed-density Fock derivatives,
//! including any basis/grid/operator changes. No molecular geometry assembly,
//! integral conversion or provider differentiation is implicit. Providers must
//! already be linearized and support signed densities; screening crossings,
//! changing occupations/rank, complex frames and root tracking are outside scope.

use super::{hf, invalid, open_shell, solve_operator_space, validate_metric};
use crate::{cpks::operators as static_operators, finite_basis::provider::Provider};
use qemicore_common::{Result, ctx::Ctx};
use qemicore_tensor::{dense::Matrix, workspace::Reservation};

pub use super::{Channel, Perturbation, Response, output_bytes};
pub use crate::{cpks::operators::Interaction, fock::FockResponse};

/// Full-rank stationary reference in a common real basis, alpha then beta.
#[derive(Clone, Copy)]
pub struct Reference<'a> {
    /// Symmetric common overlap metric.
    pub overlap: &'a Matrix<f64>,
    /// Physical stationary spin Focks, including the supplied XC contribution.
    pub fock: [&'a Matrix<f64>; 2],
    /// Complete square metric-orthonormal spin frames, occupied columns first.
    pub coefficients: [&'a Matrix<f64>; 2],
    /// Per-spin occupations; empty and fully occupied channels are supported.
    pub occupied: [usize; 2],
    /// Actual fixed linear common-basis interaction and extra scratch quota.
    /// Consistency with the reference Hamiltonian is a caller assertion.
    pub interaction: Interaction<'a>,
}

impl<'a> From<super::Reference<'a>> for Reference<'a> {
    fn from(r: super::Reference<'a>) -> Self {
        Self {
            overlap: r.overlap,
            fock: r.fock,
            coefficients: r.coefficients,
            occupied: r.occupied,
            interaction: Interaction {
                operator: r.repulsion,
                extra_workspace_bytes: 0,
            },
        }
    }
}

/// Closed-shell reference with one common physical Fock and orbital frame.
#[derive(Clone, Copy)]
pub struct RestrictedReference<'a> {
    /// Symmetric common overlap metric.
    pub overlap: &'a Matrix<f64>,
    /// Physical stationary Fock, including XC.
    pub fock: &'a Matrix<f64>,
    /// Complete square metric-orthonormal frame, occupied columns first.
    pub coefficients: &'a Matrix<f64>,
    /// Number of doubly occupied spatial orbitals.
    pub occupied: usize,
    /// Actual fixed linear interaction and extra scratch quota.
    pub interaction: Interaction<'a>,
}

/// One shared overlap and explicit physical Fock derivative for RKS.
pub use hf::Perturbation as RestrictedPerturbation;

/// Combined lifetime-reserved output and separately funded transient quotas.
///
/// `callback_bytes` is the kernel's response estimate. Provider scratch has the
/// same eight-matrix/4096-byte base and explicit extra allowance as static
/// supplied response. Solver, provider and callback regions are each MiB-rounded.
/// Persistent inputs remain caller-accounted. Only output storage stays charged
/// after return, unless a provider/callback retains a funded context clone.
/// Cooperative accounting is required; these quotas are not an allocation sandbox.
///
/// # Errors
/// Refuses empty dimensions and byte/address-space overflow.
pub fn workspace_bytes(n: usize, callback_bytes: u64, provider_extra: u64) -> Result<u64> {
    output_bytes(n)?
        .checked_add(static_operators::workspace_bytes(
            n,
            1,
            callback_bytes,
            provider_extra,
        )?)
        .filter(|&bytes| isize::try_from(bytes).is_ok())
        .ok_or_else(|| invalid("supplied directional workspace overflow"))
}

/// Differentiate a stationary UKS state with supplied explicit derivatives.
///
/// Metric transport and the coupled native GMRES solve preserve both frames.
/// Returns relaxed coefficient/density and AO/transported-MO Fock derivatives.
/// The exchange fraction and callback estimate are captured once per solve.
/// Convergence does not certify stability, root continuity or physical accuracy.
///
/// # Errors
/// Refuses malformed/nonfinite/asymmetric inputs, incomplete/nonorthonormal
/// frames, invalid occupations/exchange, nonstationarity, invalid callback
/// outputs, failed solves, exhausted quotas and cancellation. No partial output.
pub fn solve_uks<'ctx>(
    ctx: &'ctx Ctx,
    reference: Reference<'_>,
    perturbation: Perturbation<'_>,
    kernel: &dyn FockResponse,
) -> Result<Response<'ctx>> {
    solve(ctx, reference, perturbation, kernel, false)
}

/// Restricted derivative with shared spatial rotations and one-spin callbacks.
/// Sum both output density channels for the spin-summed density derivative.
/// With a spin-asymmetric kernel it is the sum of transported occupied-virtual
/// spin Fock derivatives that vanishes, not necessarily each spin separately.
///
/// # Errors
/// As [`solve_uks`].
pub fn solve_rks<'ctx>(
    ctx: &'ctx Ctx,
    reference: RestrictedReference<'_>,
    perturbation: RestrictedPerturbation<'_>,
    kernel: &dyn FockResponse,
) -> Result<Response<'ctx>> {
    solve(
        ctx,
        Reference {
            overlap: reference.overlap,
            fock: [reference.fock; 2],
            coefficients: [reference.coefficients; 2],
            occupied: [reference.occupied; 2],
            interaction: reference.interaction,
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
    ctx.check_cancelled()?;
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
        open_shell::validate_reference(
            ctx,
            reference.fock,
            reference.coefficients,
            reference.occupied,
            std::slice::from_ref(explicit),
        )?;
    }
    hf::symmetric(ctx, reference.overlap, n)?;
    hf::symmetric(ctx, perturbation.overlap, n)?;
    Ok(())
}

fn solve<'ctx>(
    ctx: &'ctx Ctx,
    reference: Reference<'_>,
    perturbation: Perturbation<'_>,
    kernel: &dyn FockResponse,
    restricted: bool,
) -> Result<Response<'ctx>> {
    validate(ctx, reference, perturbation)?;
    let n = reference.coefficients[0].rows();
    let exchange = kernel.exact_exchange();
    if !exchange.is_finite() || !(0. ..=1.).contains(&exchange) {
        return Err(invalid("exact exchange must be finite and in [0, 1]"));
    }
    let callback = kernel.response_workspace_bytes()?;
    let extra = reference.interaction.extra_workspace_bytes;
    ctx.memory().check(workspace_bytes(n, callback, extra)?)?;
    let memory = Reservation::new(ctx, output_bytes(n)?)?;
    let work = ctx
        .child("cpks/directional/operators")
        .reserve_memory(static_operators::workspace_bytes(n, 1, callback, extra)?)?;
    let [solver_bytes, provider_bytes, kernel_bytes] =
        static_operators::regions(n, 1, callback, extra)?;
    let solver = work.child("solver").reserve_memory(solver_bytes)?;
    let _arrays = Reservation::new(&solver, super::super::workspace_bytes(n, 1)?)?;
    let provider = Provider::funded(&work, reference.interaction.operator, provider_bytes)?;
    let callback_ctx = work.child("callback").reserve_memory(kernel_bytes)?;
    let stage = solver.stage("cpks/directional");
    validate_metric(stage.ctx(), reference)?;
    let (spin, iterations, residual) = solve_operator_space(
        stage.ctx(),
        Reference {
            interaction: Interaction {
                operator: &provider,
                extra_workspace_bytes: 0,
            },
            ..reference
        },
        perturbation,
        kernel,
        &callback_ctx,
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

#[cfg(test)]
mod tests;
