//! Explicit wider-domain analytic-angular model integrals.
//!
//! Unlike the default [`analytic`](crate::relativistic::semilocal::analytic)
//! driver, this route uses exponent-only composite
//! radial panels covering scaled AO/site distances up to 128 and exponent ratios
//! up to 65536. Absolute exponents remain in `[1e-6,1e6]` Bohr^-2, normalized AO
//! and raw correction coefficients have magnitude at most 1e6, and the existing
//! 32-atom/shell/AO, atom-attached Cartesian/pure s/p/d and 12-primitive limits
//! remain. Local-only sites keep the existing local operator's behavior.
//!
//! Every value and derivative requires independent net AND sum-of-raw-term
//! radial convergence. Reports contain total radial node counts; changes are
//! diagnostics, not certified integration or physical-accuracy bounds. Nodes
//! depend on exponents only, not geometry or derivative seeds. Both live meshes
//! retain scalar-sized memory admission, in addition to the shared driver/local
//! assembly workspace. Public output matrices are caller-owned on return.
//!
//! This is an explicit integral API, not automatic wider SCF/job support or
//! validation of a physical ECP/basis pair. Existing default APIs are unchanged.

use super::{DirectionalTerms, Mesh, Strategy, Terms};
use crate::relativistic::semilocal::Site;
use qemicore_basis::BasisSet;
use qemicore_common::{Result, ctx::Ctx};
use qemicore_mol::Molecule;

/// Wider-mesh convergence controls, not physical accuracy targets.
#[derive(Debug, Clone, Copy)]
pub struct Settings {
    /// Absolute net AND sum-of-term matrix changes in Ha, in `[1e-13,1e-6]`.
    pub tolerance: f64,
    /// One or two rounds, using fine/comparison orders 16/12 then 24/20 per
    /// finite panel. The infinite tail receives four times each panel order.
    /// Reports give total nodes, not these per-panel orders (at most 4096).
    pub max_rounds: usize,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            tolerance: 1e-10,
            max_rounds: 2,
        }
    }
}

impl Settings {
    fn native(self) -> super::Settings {
        super::Settings {
            tolerance: self.tolerance,
            max_rounds: self.max_rounds,
        }
    }
}

/// Independently required wider-mesh value and first-directional convergence.
#[derive(Debug, Clone, Copy)]
pub struct DirectionalSettings {
    /// Matrix-value threshold and radial refinement rounds.
    pub value: Settings,
    /// Net AND sum-of-term derivative changes in Ha/Bohr, in `[1e-13,1e-6]`.
    pub derivative_tolerance: f64,
}

impl Default for DirectionalSettings {
    fn default() -> Self {
        Self {
            value: Settings::default(),
            derivative_tolerance: 1e-10,
        }
    }
}

impl DirectionalSettings {
    fn native(self) -> super::DirectionalSettings {
        super::DirectionalSettings {
            value: self.value.native(),
            derivative_tolerance: self.derivative_tolerance,
        }
    }
}

/// Assemble native local plus semilocal terms on the wider radial domain.
/// Uses 2 MiB driver scratch plus local assembly and both live radial quotes.
///
/// # Errors
/// Refuses inputs outside this module's domain, invalid settings, cancellation,
/// insufficient memory, nonfinite results or failed radial convergence. Never
/// returns a partially converged Hamiltonian.
pub fn terms(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    sites: &[Site<'_>],
    settings: Settings,
) -> Result<Terms> {
    super::terms_impl(ctx, mol, basis, sites, settings.native(), Mesh::Wide)
}

/// Differentiate native model terms along atom-attached AO/site motion.
/// Seeds and units follow [`crate::relativistic::ecp::local_directional_terms`].
/// Uses 4 MiB driver scratch plus local assembly and both scalar-sized grids.
///
/// # Errors
/// Inherits [`terms`]; independently refuses invalid derivative controls/seeds
/// and failure of net or termwise derivative convergence.
pub fn directional_terms(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    sites: &[Site<'_>],
    direction: &[[f64; 3]],
    settings: DirectionalSettings,
) -> Result<DirectionalTerms> {
    super::directional_impl(
        ctx,
        mol,
        basis,
        sites,
        direction,
        settings.native(),
        Strategy {
            mesh: Mesh::Wide,
            first: 0,
        },
    )
}

/// Use only the finest allowed wider mesh, with seed-independent value bits.
/// Value AND derivative convergence remain mandatory; there is no fallback to
/// an earlier mesh, even if that mesh would pass.
///
/// # Errors
/// Inherits [`directional_terms`].
pub fn directional_terms_on_finest_mesh(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    sites: &[Site<'_>],
    direction: &[[f64; 3]],
    settings: DirectionalSettings,
) -> Result<DirectionalTerms> {
    super::directional_impl(
        ctx,
        mol,
        basis,
        sites,
        direction,
        settings.native(),
        Strategy {
            mesh: Mesh::Wide,
            first: settings.value.max_rounds.saturating_sub(1),
        },
    )
}

#[cfg(test)]
mod tests;
