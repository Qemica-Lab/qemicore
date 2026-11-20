//! Static HF response through the actual supplied two-electron operator.
//!
//! These entry points reuse the native CPHF loops and RHF/UHF/ROHF Hessians.
//! They neither reconstruct integrals nor prepare a molecular Hamiltonian or
//! run SCF. The caller supplies the reference's physical Fock matrices and
//! orbitals, orthonormal in their AO metric. The projected gradient is checked;
//! this interface has no overlap matrix with which to certify orthonormality.
//!
//! The provider must implement the same fixed linear interaction as the reference
//! and support signed response densities. Its trait validation and error handling
//! remain in force. Provider storage/scratch and caller inputs are additional to
//! response admission. Positive CG search curvature is not a global stability
//! certificate. No XC kernel, finite frequency, picture change or nuclear/basis
//! derivative is implied. Returned response storage is caller-owned.

use super::{Response, open_shell, restricted_response};
use crate::soscf;
use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_tensor::{dense::Matrix, mean_field::TwoElectron, workspace::Reservation};

/// Conservative response workspace plus the native Hessian's admission check.
///
/// This quote includes the check that runs while response scratch is reserved;
/// provider workspace and caller-owned input/output lifetimes are additional.
/// It does not certify resident process memory or reserve returned storage.
/// # Errors
/// Refuses empty dimensions, empty perturbations and arithmetic overflow.
pub fn workspace_bytes(functions: usize, perturbations: usize) -> Result<u64> {
    let matrices = functions
        .checked_mul(functions)
        .and_then(|n| n.checked_mul(16 * 8))
        .and_then(|n| u64::try_from(n).ok())
        .ok_or_else(overflow)?;
    open_shell::workspace_bytes(functions, perturbations)?
        .checked_add(matrices)
        .filter(|&n| isize::try_from(n).is_ok())
        .ok_or_else(overflow)
}

fn overflow() -> QError {
    QError::InvalidInput {
        field: "cphf.operators.workspace".into(),
        message: "response workspace overflow".into(),
    }
}

/// Closed-shell response to static one-electron perturbations, with full HF exchange.
///
/// Uses the same fused restricted contraction and spin factors as [`super::solve`].
/// # Errors
/// Refuses malformed/nonfinite/asymmetric inputs, nonstationary references,
/// nonpositive search curvature, nonconvergence, exhausted memory or cancellation.
/// Propagates provider failures without falling back to another interaction.
pub fn solve_rhf(
    ctx: &Ctx,
    fock: &Matrix<f64>,
    coefficients: &Matrix<f64>,
    occupied: usize,
    interaction: &dyn TwoElectron<Value = f64>,
    perturbations: &[Matrix<f64>],
) -> Result<Response> {
    open_shell::validate_reference(
        ctx,
        [fock; 2],
        [coefficients; 2],
        [occupied; 2],
        perturbations,
    )?;
    ctx.memory()
        .check(workspace_bytes(coefficients.rows(), perturbations.len())?)?;
    let _memory = Reservation::new(
        ctx,
        open_shell::workspace_bytes(coefficients.rows(), perturbations.len())?,
    )?;
    let stage = ctx.stage("cphf/rhf");
    let ctx = stage.ctx();
    let problem = soscf::Rhf::new(ctx, fock, coefficients, occupied, interaction)?;
    open_shell::stationary(&problem, [fock; 2])?;
    let result = restricted_response(ctx, &problem, coefficients, occupied, perturbations)?;
    ctx.check_cancelled()?;
    if result.tensor.iter().flatten().any(|v| !v.is_finite()) {
        return Err(QError::Numeric {
            operation: "cphf.operators.rhf".into(),
            message: "nonfinite response contraction".into(),
        });
    }
    Ok(result)
}

/// Coupled UHF response, preserving both actual spin frames and occupations.
/// # Errors
/// As [`solve_rhf`]; one spin occupation may be zero.
pub fn solve_uhf(
    ctx: &Ctx,
    fock: [&Matrix<f64>; 2],
    coefficients: [&Matrix<f64>; 2],
    occupation: [usize; 2],
    interaction: &dyn TwoElectron<Value = f64>,
    perturbations: &[Matrix<f64>],
) -> Result<Response> {
    open_shell::validate_reference(ctx, fock, coefficients, occupation, perturbations)?;
    ctx.memory().check(workspace_bytes(
        coefficients[0].rows(),
        perturbations.len(),
    )?)?;
    open_shell::uhf_response(
        ctx,
        fock,
        coefficients,
        occupation,
        interaction,
        perturbations,
    )
}

/// Shared-orbital ROHF response using physical alpha/beta Fock matrices.
///
/// Effective ROHF energies do not substitute for either physical spin Fock.
/// # Errors
/// As [`solve_rhf`]; also refuses beta occupation greater than alpha occupation.
pub fn solve_rohf(
    ctx: &Ctx,
    fock: [&Matrix<f64>; 2],
    coefficients: &Matrix<f64>,
    occupation: [usize; 2],
    interaction: &dyn TwoElectron<Value = f64>,
    perturbations: &[Matrix<f64>],
) -> Result<Response> {
    open_shell::validate_reference(ctx, fock, [coefficients; 2], occupation, perturbations)?;
    ctx.memory()
        .check(workspace_bytes(coefficients.rows(), perturbations.len())?)?;
    open_shell::rohf_response(
        ctx,
        fock,
        coefficients,
        occupation,
        interaction,
        perturbations,
    )
}

#[cfg(test)]
mod tests;
