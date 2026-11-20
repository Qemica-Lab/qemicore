//! Explicit stationary model energy derivatives on the wider radial domain.
//!
//! Reuses the ordinary native kinetic/ERI/attraction/effective-ion/Pulay
//! contraction and exact component-identity checks. Assumes a smooth stationary
//! branch, full overlap rank and fixed exponent-based mesh choices. Mesh
//! adaptation and SCF/DIIS iterations are not differentiated. No physical ECP
//! accuracy, ground-state stability or production-domain certificate is implied.

use super::{Assembly, ModelDirectionalDerivative, ModelGradient};
use qemicore_basis::BasisSet;
use qemicore_common::{Result, ctx::Ctx};
use qemicore_ints::relativistic::semilocal::{Site, analytic::wide::DirectionalSettings};
use qemicore_mol::Molecule;

/// Adapt wider radial values/derivatives, solve that exact Hamiltonian, and
/// contract a stationary energy derivative. Different seeds may select different
/// meshes; use [`gradient`] for a single common finest-mesh reference.
///
/// SCF convergence is `1e-11`, with at most 200 iterations and ordinary native
/// `1e-12` ERI screening; the derivative energy reconstruction is unscreened.
///
/// # Errors
/// Inherits wider integral and model RHF refusals. Rejects projected overlap
/// rank, mismatched Hamiltonian/reports and reconstructed energy discrepancy
/// above `1e-8` Ha. Retains 8 MiB state/report admission plus temporary wider
/// integral/SCF/contraction workspaces; all reservations release on exit.
pub fn directional(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    sites: &[Site<'_>],
    direction: &[[f64; 3]],
    settings: DirectionalSettings,
) -> Result<ModelDirectionalDerivative> {
    let ctx = ctx.child("scf/wide-analytic-model-directional");
    super::directional_impl(&ctx, mol, basis, sites, direction, Assembly::Wide(settings))
}

/// Stream all Cartesian energy derivatives against one wider finest-mesh RHF
/// reference. Forces are available as the exact negative gradient on the common
/// result type. Every component must pass independent value/derivative radial
/// convergence and exact Hamiltonian/value-report identity.
///
/// # Errors
/// Inherits [`directional`], including admission, full-rank and reconstruction
/// checks. Returns no partial gradient if a later component fails.
pub fn gradient(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    sites: &[Site<'_>],
    settings: DirectionalSettings,
) -> Result<ModelGradient> {
    let ctx = ctx.child("scf/wide-analytic-model-gradient");
    super::gradient_impl(&ctx, mol, basis, sites, Assembly::Wide(settings))
}

#[cfg(test)]
mod tests;
