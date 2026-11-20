//! Explicit wider-domain native analytic-angular model RHF.
//!
//! Uses the ordinary dense model solver and the verified wider integral route.
//! Does not change defaults, job dispatch or physical parameter-pair validation.

use super::ModelRhfResult;
use qemicore_basis::BasisSet;
use qemicore_common::{Result, ctx::Ctx};
use qemicore_ints::relativistic::semilocal::{Site, analytic::wide};
use qemicore_mol::Molecule;
use qemicore_tensor::workspace::Reservation;

/// Ordinary RHF controls plus explicit wider radial refinement.
#[derive(Debug, Clone, Copy)]
pub struct Settings {
    /// Stationarity threshold in `[1e-12,1e-6]`, not an energy-error bound.
    pub convergence: f64,
    /// Iteration limit in `1..=256`.
    pub max_iterations: u32,
    /// Overlap eigenvalue cutoff in `[1e-12,1e-4]`.
    pub linear_dependency_threshold: f64,
    /// Retained DIIS history length in `2..=16`.
    pub diis_space: usize,
    /// Wider radial controls: fine/comparison panel orders 16/12 then 24/20.
    pub radial: wide::Settings,
}

impl Default for Settings {
    fn default() -> Self {
        let scf = super::Settings::default();
        Self {
            convergence: scf.convergence,
            max_iterations: scf.max_iterations,
            linear_dependency_threshold: scf.linear_dependency_threshold,
            diis_space: scf.diis_space,
            radial: wide::Settings::default(),
        }
    }
}

impl Settings {
    pub(crate) fn scf_controls(self) -> crate::rhf::ModelSettings {
        // The legacy quadrature field is not used by the supplied-Hamiltonian
        // solver; wide integral validation and assembly are performed below.
        crate::rhf::ModelSettings {
            convergence: self.convergence,
            max_iterations: self.max_iterations,
            linear_dependency_threshold: self.linear_dependency_threshold,
            diis_space: self.diis_space,
            ..crate::rhf::ModelSettings::default()
        }
    }
}

/// Solve native model RHF using the explicit wider analytic-angular integrals.
/// Core guess, dense ERIs, zero field and ordinary DIIS; no stability certificate.
///
/// # Errors
/// Inherits [`wide::terms`] domain/refinement and ordinary model SCF/occupation
/// refusals. Admits 16 MiB SCF workspace plus temporary integral workspaces,
/// released on every exit. User-supplied models are not validated physical ECPs.
pub fn run(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    sites: &[Site<'_>],
    settings: Settings,
) -> Result<ModelRhfResult> {
    let ctx = ctx.child("scf/wide-analytic-model");
    ctx.check_cancelled()?;
    let controls = settings.scf_controls();
    crate::rhf::validate_model_settings(controls)?;
    let model = {
        let _memory = Reservation::new(&ctx, crate::rhf::MODEL_WORKSPACE_BYTES)?;
        wide::terms(&ctx, mol, basis, sites, settings.radial)?
    };
    super::solve(&ctx, mol, basis, model, controls)
}
