//! Opt-in bounded model RHF with native analytic angular ECP projections.
//!
//! Shares the ordinary model solver; neither legacy defaults nor workflow
//! dispatch change. User-supplied potentials are not validated physical ECPs.

use qemicore_basis::BasisSet;
use qemicore_common::{Result, ctx::Ctx};
use qemicore_ints::relativistic::semilocal::{Site, analytic};
use qemicore_mol::Molecule;
use qemicore_tensor::workspace::Reservation;

pub mod wide;

/// Core guess, dense native ERIs, zero field, ordinary DIIS, no stability test.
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
    /// Radial-only refinement; no angular grid is sampled.
    pub radial: analytic::Settings,
}

impl Default for Settings {
    fn default() -> Self {
        let scf = super::ModelSettings::default();
        Self {
            convergence: scf.convergence,
            max_iterations: scf.max_iterations,
            linear_dependency_threshold: scf.linear_dependency_threshold,
            diis_space: scf.diis_space,
            radial: analytic::Settings::default(),
        }
    }
}

impl Settings {
    fn scf_controls(self) -> super::ModelSettings {
        // Only these four controls are consumed by the shared solver. Its
        // legacy quadrature field never enters assembly on this route.
        super::ModelSettings {
            convergence: self.convergence,
            max_iterations: self.max_iterations,
            linear_dependency_threshold: self.linear_dependency_threshold,
            diis_space: self.diis_space,
            ..super::ModelSettings::default()
        }
    }
}

/// Valence RHF state with its exact model Hamiltonian and radial-only reports.
#[derive(Debug)]
pub struct ModelRhfResult {
    /// Stationarity residual budget is heuristic, not a physical accuracy bound.
    pub scf: super::RhfResult,
    /// Complete attraction, effective ion/core bookkeeping and radial changes.
    pub model: analytic::Terms,
}

/// Solve native analytic-angular model RHF without changing existing defaults.
///
/// # Errors
/// Inherits [`analytic::terms`] domain/refinement refusals and
/// [`super::run_model`] SCF/occupation limits. Admits 16 MiB of SCF workspace
/// plus temporary model/integral workspaces, released on every exit. No
/// physical parameter/basis pair, stability or error certificate is implied.
pub fn run(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    sites: &[Site<'_>],
    settings: Settings,
) -> Result<ModelRhfResult> {
    let ctx = ctx.child("scf/analytic-model");
    ctx.check_cancelled()?;
    super::validate_model_settings(settings.scf_controls())?;
    let model = {
        let _memory = Reservation::new(&ctx, super::MODEL_WORKSPACE_BYTES)?;
        analytic::terms(&ctx, mol, basis, sites, settings.radial)?
    };
    solve(&ctx, mol, basis, model, settings.scf_controls())
}

// Only native, validated assembly for this molecule/basis may call this.
pub(crate) fn solve(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    model: analytic::Terms,
    settings: super::ModelSettings,
) -> Result<ModelRhfResult> {
    let scf = super::solve_model_hamiltonian(ctx, mol, basis, &model.hamiltonian, settings)?;
    Ok(ModelRhfResult { scf, model })
}
