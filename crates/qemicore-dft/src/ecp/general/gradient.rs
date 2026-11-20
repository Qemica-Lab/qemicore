//! Analytic valence Kohn–Sham gradients on the general ECP model, including
//! basis and grid response.
//!
//! The same functional object and ordered grid samples serve the SCF and the
//! explicit nuclear response (basis-function motion, moving grid points and
//! Becke-weight derivatives at fixed AO density, [`super::super::gradient`]'s
//! retained molecular tables); the model terms are differentiated by
//! [`qemicore_scf::model::ks::general::gradient`].
//!
//! The kinetic, two-electron and Pulay terms are the ordinary analytic
//! derivative integrals, so every molecule the energy admits has a gradient
//! (f-shell centres such as Ag, Au and Ba; molecules past 32 AOs).
//!
//! # What is not here
//!
//! The valence guess (references start from the core guess) and any physical
//! accuracy certificate.

use super::{DENSITY_MODEL, OMISSION, Settings as EnergySettings, Spin};
use crate::{
    basis_eval,
    ecp::gradient::{Contribution, DftGradient},
    functional::Functional,
    grid::{GridSettings, MolecularGrid},
    xc::sampled::molecular::Molecular,
};
use qemicore_basis::BasisSet;
use qemicore_common::{Result, ctx::Ctx};
use qemicore_ints::relativistic::semilocal::Site;
use qemicore_mol::Molecule;
use qemicore_scf::model::ks::general::gradient as native;

/// Molecular controls; gradient stationarity defaults to 1e-11/256 iterations.
#[derive(Debug, Clone, Copy)]
pub struct Settings {
    /// Actual general-model SCF, quadrature and level-shift controls; the
    /// guess must be the core guess.
    pub energy: EnergySettings,
}

impl Default for Settings {
    fn default() -> Self {
        let native = native::Settings::default();
        Self {
            energy: EnergySettings {
                model: native.ks.model,
                level_shift: native.ks.level_shift,
            },
        }
    }
}

/// Conservative construction and full-gradient admission.
#[derive(Debug, Clone, Copy)]
pub struct WorkPlan {
    /// Grid/sampling plan and checked valence bookkeeping of the reference.
    pub energy: super::WorkPlan,
    /// Actual settings with owned-XC callback quotes.
    pub settings: native::Settings,
    /// Complete native stationary gradient work quote.
    pub native: native::WorkPlan,
    /// Conservatively priced GGA Hessians and parallel scratch, also for LDA.
    pub hessian_bytes: u64,
    /// Persistent sampled XC, physical grid and GGA Hessian allowance.
    pub retained_bytes: u64,
    /// Conservative simultaneous grid/sampling/Hessian construction admission.
    pub construction_bytes: u64,
    /// Retained XC/geometry plus native reference/gradient/callback admission.
    pub gradient_bytes: u64,
    /// Larger complete peak, excluding caller-owned basis and functional storage.
    pub memory_bytes: u64,
}

/// Plan the gradient before grid construction or radial integration.
///
/// # Errors
/// Inherits [`super::work_plan`] and the native gradient's domain, tight
/// stationarity, core-guess, overflow, memory and cancellation guards.
pub fn work_plan(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    sites: &[Site<'_>],
    controls: Settings,
    spin: Spin,
    grid: GridSettings,
) -> Result<WorkPlan> {
    let energy = super::work_plan(ctx, mol, basis, sites, controls.energy, spin, grid)?;
    let settings = native::Settings {
        ks: energy.settings,
        nuclear_workspace_bytes: energy
            .settings
            .contribution_workspace_bytes
            .max(Molecular::gradient_bytes(basis.n_functions(), mol.len())),
    };
    let native = native::work_plan(ctx, mol, basis, sites, settings, spin)?;
    let hessian_bytes =
        basis_eval::hessian_workspace_bytes(ctx, basis, energy.max_points)?.max(1 << 20);
    let retained_bytes = energy.grid_bytes + energy.xc_storage_bytes + hessian_bytes;
    let construction_bytes = energy.construction_bytes + hessian_bytes;
    let gradient_bytes = retained_bytes + native.memory_bytes;
    Ok(WorkPlan {
        energy,
        settings,
        native,
        hessian_bytes,
        retained_bytes,
        construction_bytes,
        gradient_bytes,
        memory_bytes: construction_bytes.max(gradient_bytes),
    })
}

/// Solve and analytically differentiate the native LDA/GGA/hybrid model.
///
/// # Errors
/// Applies [`work_plan`] and complete preconstruction admission; propagates
/// functional, sampling, SCF, reference, general-evaluator, memory and
/// cancellation failures. Requires a smooth stationary full-rank branch. No
/// partial vector is returned.
pub fn run<'ctx>(
    ctx: &'ctx Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    sites: &[Site<'_>],
    controls: Settings,
    spin: Spin,
    functional: Box<dyn Functional>,
    grid: GridSettings,
) -> Result<DftGradient<'ctx>> {
    let plan = work_plan(ctx, mol, basis, sites, controls, spin, grid)?;
    ctx.memory().check(plan.memory_bytes)?;
    let stage = ctx.stage("dft/ecp/general/gradient");
    let grid_owner = ctx
        .child("dft/ecp/general/gradient/grid")
        .reserve_memory(plan.energy.grid_bytes)?;
    let points = MolecularGrid::build(&grid_owner, mol, grid)?;
    let xc = Molecular::new(
        ctx,
        functional,
        basis,
        points,
        grid_owner,
        plan.energy.sampling_extra_bytes,
        plan.hessian_bytes,
    )?;
    let term = Contribution {
        xc: &xc,
        closed: spin == Spin::Restricted,
    };
    let state = native::run(ctx, mol, basis, sites, plan.settings, spin, &term)?;
    let diagnostics = xc.sampled().evaluate(
        ctx,
        &state.reference.alpha().density,
        &state.reference.beta().density,
    )?;
    let points = xc.sampled().points();
    drop(stage);
    ctx.check_cancelled()?;
    Ok(DftGradient {
        state,
        grid,
        points,
        integrated_electrons: diagnostics.electrons,
        xc_energy: diagnostics.energy,
        density_model: DENSITY_MODEL,
        uncertainty_omission: OMISSION,
    })
}
