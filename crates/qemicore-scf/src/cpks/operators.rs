//! Static real KS response through supplied two-electron and XC operators.
//!
//! Reuses the native coupled-spin GMRES solve without constructing integrals,
//! atoms or a molecular reference. Orbitals must be metric-orthonormal with
//! occupied columns first, and Fock matrices must be the physical matrices of
//! that same stationary state, including XC and the same exchange fraction.
//! The unavailable overlap and common Hamiltonian identity are caller assertions.
//!
//! Providers must be fixed linear maps supporting signed response densities.
//! This boundary does not freeze state-dependent screening: supply an already
//! linearized provider when necessary. Ordinary molecular entry points retain
//! their reference-frozen direct screening. Raw tensor ordering, shared closed-
//! shell rotations and true-residual verification are unchanged. No complex,
//! moving-basis, finite-frequency, stability or physical-accuracy claim is made.

use super::{OperatorInput, Response, invalid, solve_operator_space};
use crate::{cphf::open_shell, finite_basis::provider::Provider, fock::FockResponse};
use qemicore_common::{Result, ctx::Ctx};
use qemicore_tensor::{
    dense::Matrix, mean_field::TwoElectron, operator::matrix_bytes, workspace::Reservation,
};

/// The actual fixed linear interaction and its extra transient scratch quota.
#[derive(Clone, Copy)]
pub struct Interaction<'a> {
    /// Common-basis real Coulomb/exchange provider, not an integral conversion.
    pub operator: &'a dyn TwoElectron<Value = f64>,
    /// Extra bytes beyond eight matrices plus 4096 bytes, rounded to a MiB.
    /// Persistent provider data remain caller-accounted. No allocation sandbox
    /// is implied; the provider must account its scratch on the passed context.
    pub extra_workspace_bytes: u64,
}

fn rounded(bytes: Option<u64>) -> Result<u64> {
    bytes
        .and_then(|n| n.checked_add((1 << 20) - 1))
        .map(|n| (n >> 20).max(1) << 20)
        .filter(|&n| isize::try_from(n).is_ok())
        .ok_or_else(|| invalid("supplied response workspace overflow"))
}

pub(super) fn regions(
    n: usize,
    perturbations: usize,
    callback: u64,
    extra: u64,
) -> Result<[u64; 3]> {
    let matrix = matrix_bytes::<f64>(n)?;
    let own = super::workspace_bytes(n, perturbations)?;
    Ok([
        rounded(
            matrix
                .checked_mul(16)
                .and_then(|headroom| own.checked_add(headroom)),
        )?,
        rounded(
            matrix
                .checked_mul(8)
                .and_then(|v| v.checked_add(4096))
                .and_then(|v| v.checked_add(extra)),
        )?,
        rounded(Some(callback))?,
    ])
}

/// Combined parent-funded solver, interaction and callback quota.
///
/// `callback_bytes` is the callback's response estimate; `provider_extra` is
/// the interaction's explicit extra allowance. Each region is rounded to a
/// MiB class. Solver storage includes Hessian admission headroom. Persistent
/// tables/inputs are excluded; result matrix lifetimes are caller-accounted.
/// Retained provider/callback context clones retain parent funding after return.
///
/// # Errors
/// Refuses empty spaces/perturbations and byte/address-space overflow.
pub fn workspace_bytes(
    n: usize,
    perturbations: usize,
    callback_bytes: u64,
    provider_extra: u64,
) -> Result<u64> {
    regions(n, perturbations, callback_bytes, provider_extra)?
        .into_iter()
        .try_fold(0_u64, u64::checked_add)
        .filter(|&n| isize::try_from(n).is_ok())
        .ok_or_else(|| invalid("combined supplied response workspace overflow"))
}

/// Static restricted response with a shared orbital rotation for both spins.
/// `occupied` counts spatial orbitals. Callback references and directions are
/// always one-spin densities, never spin-summed. For a variational kernel the
/// tensor is `-d²E/dλ_k dλ_l` for `H=H0+sum λ_k V_k`; nonvariational kernels
/// retain the raw orbital response in the ordinary CPKS field-row ordering.
///
/// # Errors
/// As [`solve_uks`].
pub fn solve_rks(
    ctx: &Ctx,
    fock: &Matrix<f64>,
    coefficients: &Matrix<f64>,
    occupied: usize,
    interaction: Interaction<'_>,
    perturbations: &[Matrix<f64>],
    kernel: &dyn FockResponse,
) -> Result<Response> {
    solve(
        ctx,
        OperatorInput {
            fock: [fock; 2],
            coefficients: [coefficients; 2],
            occupation: [occupied; 2],
            interaction: interaction.operator,
        },
        perturbations,
        kernel,
        true,
        interaction.extra_workspace_bytes,
    )
}

/// Static coupled-spin unrestricted response, preserving both orbital frames.
/// Empty/full spin channels and rectangular retained coefficient spaces are
/// supported. The raw result is not symmetrized; nonsingular indefinite or
/// nonsymmetric Jacobians can converge without certifying SCF stability.
///
/// # Errors
/// Refuses malformed/nonfinite inputs, nonstationarity, invalid exchange,
/// malformed/affine callback outputs, solver failure, exhausted quotas and
/// cancellation. Provider/kernel failures propagate without fallback.
pub fn solve_uks(
    ctx: &Ctx,
    fock: [&Matrix<f64>; 2],
    coefficients: [&Matrix<f64>; 2],
    occupation: [usize; 2],
    interaction: Interaction<'_>,
    perturbations: &[Matrix<f64>],
    kernel: &dyn FockResponse,
) -> Result<Response> {
    solve(
        ctx,
        OperatorInput {
            fock,
            coefficients,
            occupation,
            interaction: interaction.operator,
        },
        perturbations,
        kernel,
        false,
        interaction.extra_workspace_bytes,
    )
}

fn solve(
    ctx: &Ctx,
    input: OperatorInput<'_>,
    perturbations: &[Matrix<f64>],
    kernel: &dyn FockResponse,
    restricted: bool,
    extra: u64,
) -> Result<Response> {
    open_shell::validate_reference(
        ctx,
        input.fock,
        input.coefficients,
        input.occupation,
        perturbations,
    )?;
    let exchange = kernel.exact_exchange();
    if !exchange.is_finite() || !(0. ..=1.).contains(&exchange) {
        return Err(invalid("exact exchange must be finite and in [0, 1]"));
    }
    let n = input.coefficients[0].rows();
    let callback = kernel.response_workspace_bytes()?;
    let work = ctx.child("cpks/operators").reserve_memory(workspace_bytes(
        n,
        perturbations.len(),
        callback,
        extra,
    )?)?;
    let [solver_bytes, provider_bytes, kernel_bytes] =
        regions(n, perturbations.len(), callback, extra)?;
    let solver = work.child("solver").reserve_memory(solver_bytes)?;
    let _arrays = Reservation::new(&solver, super::workspace_bytes(n, perturbations.len())?)?;
    let provider = Provider::funded(&work, input.interaction, provider_bytes)?;
    let callback_ctx = work.child("callback").reserve_memory(kernel_bytes)?;
    let stage = solver.stage("cpks");
    solve_operator_space(
        stage.ctx(),
        OperatorInput {
            interaction: &provider,
            ..input
        },
        perturbations,
        kernel,
        &callback_ctx,
        restricted,
        exchange,
    )
}

#[cfg(test)]
mod tests;
