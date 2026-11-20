//! Native valence-only ECP density-functional energies on molecular grids.
//!
//! Physical nuclear identities determine the existing radial/Becke grid; XC
//! consumes only the actual valence AO spin densities. No reconstructed core,
//! nonlinear core correction, spin-orbit term or all-electron energy reference
//! is inferred. Paired data identity does not certify DFT transferability.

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
pub use qemicore_scf::model::ks::Spin;
use qemicore_scf::model::{extended, ks};

pub mod general;
pub mod gradient;
pub mod response;

/// Explicit approximation; core density is absent, not replaced by zero-error data.
pub const DENSITY_MODEL: &str = "ecp-valence-ao-density/no-core-correction/1";
/// Unestimated physical/contribution errors; stationarity does not bound them.
pub use qemicore_scf::model::ks::UNCERTAINTY_OMISSION as OMISSION;

/// Explicit model/SCF controls, without an automatic convergence fallback.
#[derive(Debug, Clone, Copy, Default)]
pub struct Settings {
    /// Extended radial envelope and existing native SCF thresholds.
    pub model: extended::Settings,
    /// Virtual-orbital shift in Ha, finite in 0..=1; zero by default. Final
    /// stationarity, energies and spectra always use unshifted operators.
    pub level_shift: f64,
    /// Internal Kohn–Sham stability analysis, and following, of an
    /// unrestricted solution ([`ks::Settings::stability`]); `None` by default.
    pub stability: Option<qemicore_scf::stability::StabilitySettings>,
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
    /// Unpruned upper bound on the retained number of points.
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

/// Distinct native valence reference and final grid diagnostics, not an ordinary
/// HF/gradient reference. The grid/functional are released after diagnostics;
/// the contained reference retains its own eight-MiB output allowance.
#[derive(Debug)]
pub struct DftState<'ctx> {
    /// Immutable native valence KS reference with model and contribution identity.
    pub state: ks::KohnSham<'ctx>,
    /// Native radial/angular controls actually used.
    pub grid: GridSettings,
    /// Actual retained point count after pruning/weight screening.
    pub points: usize,
    /// Integral of the returned valence spin density; not renormalized or certified.
    pub integrated_electrons: f64,
    /// Native XC energy at that same returned density, in Hartree.
    pub xc_energy: f64,
    /// Versioned valence-only approximation label.
    pub density_model: &'static str,
    /// Explicitly unestimated physical contributions.
    pub uncertainty_omission: &'static str,
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "dft.ecp".into(),
        message: message.into(),
    }
}

/// Plan valence RKS/UKS and complete grid/sampling admission without building a
/// molecular grid, radial ECP quadrature or SCF. The quote covers gradient tables
/// even for LDA, so it does not depend on mutable functional metadata.
///
/// # Errors
/// Requires the native extended model domain, reviewed molecular-grid data,
/// 1..=90 radial points and degree 5..=41. Propagates native local validation,
/// valence/occupation, size, planning-memory and cancellation failures.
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
    general::grid_elements(mol)?;
    let mut settings = ks::Settings {
        model: controls.model,
        level_shift: controls.level_shift,
        stability: controls.stability,
        ..ks::Settings::default()
    };
    let mut native = ks::work_plan(ctx, mol, basis, sites, settings, spin)?;
    let max_points = grid.max_points(mol.atoms.len())?;
    let n = native.integrals.functions;
    // Native validation bounds atoms/AOs by 32, and grid dimensions above bound
    // max_points. All products below therefore fit u64 and the address space.
    let grid_bytes = 128 * max_points as u64 + (1 << 20);
    let xc_storage_bytes = sampled::storage_bytes(n, max_points, true)?;
    let table_bytes = 32 * (n * max_points) as u64;
    let sampling_extra_bytes =
        basis_eval::workspace_bytes(ctx, basis, max_points, true)? - table_bytes;
    let sampling = sampled::sampling_workspace_bytes(n, max_points, true, sampling_extra_bytes)?;
    settings.contribution_workspace_bytes =
        sampled::Integrator::<f64>::estimate_workspace_bytes(n, max_points, false)?;
    // Reuse the solver's checked rounding and complete peak definition; local
    // validation is repeated, but neither call builds radial quadrature or SCF.
    native = ks::work_plan(ctx, mol, basis, sites, settings, spin)?;
    let construction_bytes = grid_bytes + xc_storage_bytes + sampling;
    let solve_bytes = xc_storage_bytes + native.memory_bytes;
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
/// The owned sampled integrator captures functional name, gradient need and
/// exchange once and checks finite outputs and closed-spin derivatives. A custom
/// functional must remain fixed and variationally consistent; its own persistent
/// storage is caller-accounted and its display name is not a composition hash.
/// No response/gradient or ordinary public-job routing is enabled by this API.
///
/// # Errors
/// Applies [`work_plan`] and complete preconstruction admission, then propagates
/// grid, sampling, functional, native integral/SCF and cancellation failures.
/// No partially converged reference or diagnostic is returned on failure.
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
    let stage = ctx.stage("dft/ecp");
    let xc = {
        let grid_owner = ctx.child("dft/ecp/grid").reserve_memory(plan.grid_bytes)?;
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
