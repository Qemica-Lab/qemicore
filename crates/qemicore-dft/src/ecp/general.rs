//! Native valence Kohn–Sham energies on the general semilocal ECP model (the
//! def2 ECP on Rb–La and Hf–Rn: s–f projectors, no envelope).
//!
//! The functional, grid and sampled quadrature are those of the paired route
//! ([`super::run`]): physical nuclei set the molecular grid, and the
//! exchange-correlation functional consumes only the valence AO spin
//! densities. The model Hamiltonian — complete valence attraction with the
//! ECP terms, effective-ion repulsion and valence occupation — is
//! [`qemicore_scf::model::ks::general`]'s, so the core Hamiltonian carries
//! the potentials and the exact-exchange fraction of a hybrid scales the
//! native dense exchange exactly as on the all-electron route.
//!
//! # What is not here
//!
//! A reconstructed core density or nonlinear core correction (the core is
//! absent from the XC energy, as in PySCF and every Gaussian ECP code that
//! does not add one), spin-orbit terms, response, frequencies, and any
//! physical accuracy certificate. [`gradient`] differentiates the same model.

use super::{DENSITY_MODEL, DftState, OMISSION, Spin};
use crate::{
    basis_eval::{self, Gaussian},
    functional::Functional,
    grid::{GridSettings, MolecularGrid},
    xc::sampled,
};
use qemicore_basis::BasisSet;
use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_ints::relativistic::semilocal::Site;
use qemicore_mol::Molecule;
use qemicore_scf::model::{general as model, ks::general as ks};

pub mod gradient;

/// Explicit model/SCF controls, without an automatic convergence fallback.
#[derive(Debug, Clone, Copy, Default)]
pub struct Settings {
    /// SCF thresholds, general-evaluator quadrature and the starting guess.
    pub model: model::Settings,
    /// Virtual-orbital shift in Ha, finite in 0..=1; zero by default. Final
    /// stationarity, energies and spectra always use unshifted operators.
    pub level_shift: f64,
}

/// Conservative construction and solve peaks, independent of worker count.
#[derive(Debug, Clone, Copy)]
pub struct WorkPlan {
    /// Actual bounded native model controls and priced callback allowance.
    pub settings: ks::Settings,
    /// Native model/SCF peak and valence bookkeeping.
    pub native: ks::WorkPlan,
    /// Requested grid controls; no automatic refinement or normalization.
    pub grid: GridSettings,
    /// Upper bound on the retained number of points (pruning included).
    pub max_points: usize,
    /// Temporary grid geometry, vector capacity growth and quadrature rules.
    pub grid_bytes: u64,
    /// Upper bound for owned sampled values/gradients and copied weights.
    pub xc_storage_bytes: u64,
    /// Native Gaussian scratch beyond the sampled integrator's table admission.
    pub sampling_extra_bytes: u64,
    /// Grid, retained XC and simultaneously live sampling admission.
    pub construction_bytes: u64,
    /// Retained XC plus native solver/output/callback admission.
    pub solve_bytes: u64,
    /// Larger of construction and solve; caller inputs are additional.
    pub memory_bytes: u64,
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "dft.ecp.general".into(),
        message: message.into(),
    }
}

/// Refuse a molecule the molecular grid has no reviewed data for, by name.
pub(super) fn grid_elements(mol: &Molecule) -> Result<()> {
    if let Some(atom) = mol
        .atoms
        .iter()
        .find(|a| !crate::grid::has_reviewed_atomic_data(a.z))
    {
        return Err(QError::Unsupported {
            what: format!("native molecular-grid metadata for Z={}", atom.z),
            hint: Some(
                "reviewed atomic-grid data cover H-La and Hf-Rn (Z 1-57, 72-86); ECP pairing \
                 does not supply DFT radii"
                    .into(),
            ),
        });
    }
    Ok(())
}

/// Plan valence RKS/UKS and complete grid/sampling admission without building
/// a molecular grid, radial ECP quadrature or SCF. The quote covers gradient
/// tables even for LDA, so it does not depend on mutable functional metadata.
///
/// # Errors
/// Requires reviewed molecular-grid data for every atom, 1..=90 radial points
/// and degree 5..=41. Propagates the native model's control, valence and
/// occupation refusals, size, planning-memory and cancellation failures.
pub fn work_plan(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    sites: &[Site<'_>],
    controls: Settings,
    spin: Spin,
    grid: GridSettings,
) -> Result<WorkPlan> {
    ctx.check_cancelled()?;
    if !(1..=90).contains(&grid.radial) || !(5..=41).contains(&grid.angular_degree) {
        return Err(invalid(
            "requires radial points 1..=90 and angular degree 5..=41",
        ));
    }
    grid_elements(mol)?;
    let mut settings = ks::Settings {
        model: controls.model,
        level_shift: controls.level_shift,
        contribution_workspace_bytes: 0,
    };
    let max_points = grid.pruned_points(mol)?;
    let n = basis.n_functions();
    let grid_bytes = 128_u64
        .checked_mul(max_points as u64)
        .and_then(|b| b.checked_add(1 << 20))
        .ok_or_else(|| invalid("grid workspace overflow"))?;
    let xc_storage_bytes = sampled::storage_bytes(n, max_points, true)?;
    let table_bytes = 32 * (n as u64) * (max_points as u64);
    let sampling_extra_bytes =
        basis_eval::workspace_bytes(ctx, basis, max_points, true)?.saturating_sub(table_bytes);
    let sampling = sampled::sampling_workspace_bytes(n, max_points, true, sampling_extra_bytes)?;
    settings.contribution_workspace_bytes =
        sampled::Integrator::<f64>::estimate_workspace_bytes(n, max_points, false)?;
    let native = ks::work_plan(ctx, mol, basis, sites, settings, spin)?;
    let overflow = || invalid("ECP KS workspace overflow");
    let construction_bytes = grid_bytes
        .checked_add(xc_storage_bytes)
        .and_then(|b| b.checked_add(sampling))
        .ok_or_else(overflow)?;
    let solve_bytes = xc_storage_bytes
        .checked_add(native.memory_bytes)
        .ok_or_else(overflow)?;
    ctx.check_cancelled()?;
    Ok(WorkPlan {
        settings,
        native,
        grid,
        max_points,
        grid_bytes,
        xc_storage_bytes,
        sampling_extra_bytes,
        construction_bytes,
        solve_bytes,
        memory_bytes: construction_bytes.max(solve_bytes),
    })
}

/// Solve with an existing native LDA/GGA/hybrid functional on valence density.
///
/// The owned sampled integrator captures the functional name, gradient need
/// and exchange fraction once; a custom functional must stay fixed and
/// variationally consistent.
///
/// # Errors
/// Applies [`work_plan`] and complete preconstruction admission, then
/// propagates grid, sampling, functional, valence guess, general-evaluator,
/// SCF and cancellation failures. No partially converged reference or
/// diagnostic is returned on failure.
pub fn run<'ctx>(
    ctx: &'ctx Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    sites: &[Site<'_>],
    controls: Settings,
    spin: Spin,
    functional: Box<dyn Functional>,
    grid: GridSettings,
) -> Result<DftState<'ctx>> {
    let plan = work_plan(ctx, mol, basis, sites, controls, spin, grid)?;
    ctx.memory().check(plan.memory_bytes)?;
    let stage = ctx.stage("dft/ecp/general");
    let xc = {
        let grid_owner = ctx
            .child("dft/ecp/general/grid")
            .reserve_memory(plan.grid_bytes)?;
        let points = MolecularGrid::build(&grid_owner, mol, grid)?;
        let gaussian = Gaussian::new(ctx, basis)?;
        sampled::Integrator::new(
            ctx,
            functional,
            &gaussian,
            &points.points,
            &points.weights,
            plan.sampling_extra_bytes,
        )?
    };
    let points = xc.points();
    let state = ks::run(ctx, mol, basis, sites, plan.settings, spin, &xc)?;
    let diagnostics = xc.evaluate(ctx, &state.alpha().density, &state.beta().density)?;
    drop(stage);
    ctx.check_cancelled()?;
    Ok(DftState {
        state,
        grid,
        points,
        integrated_electrons: diagnostics.electrons,
        xc_energy: diagnostics.energy,
        density_model: DENSITY_MODEL,
        uncertainty_omission: OMISSION,
    })
}
