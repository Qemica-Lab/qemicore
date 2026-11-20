//! Native molecular valence ECP KS gradients including basis and grid response.
use super::{DENSITY_MODEL, OMISSION, Settings as EnergySettings, Spin};
use crate::{
    basis_eval,
    functional::Functional,
    grid::{GridSettings, MolecularGrid},
    xc::sampled::molecular::Molecular,
};
use qemicore_basis::BasisSet;
use qemicore_common::{Result, ctx::Ctx};
use qemicore_ints::relativistic::semilocal::Site;
use qemicore_mol::Molecule;
use qemicore_scf::{
    fock::{Density, Evaluated, FockContribution},
    model::ks::gradient::{self as native, NuclearContribution, NuclearTerms},
};
use qemicore_tensor::dense::Matrix;

/// Molecular controls; gradient stationarity defaults to 1e-11/256 iterations.
#[derive(Debug, Clone, Copy)]
pub struct Settings {
    /// Actual ECP/SCF and explicit level-shift controls.
    pub energy: EnergySettings,
    /// Independent radial derivative comparison tolerance in Ha/Bohr.
    pub derivative_tolerance: f64,
}
impl Default for Settings {
    fn default() -> Self {
        let native = native::Settings::default();
        Self {
            energy: EnergySettings {
                model: native.ks.model,
                level_shift: native.ks.level_shift,
                stability: native.ks.stability,
            },
            derivative_tolerance: native.derivative_tolerance,
        }
    }
}

/// Conservative construction and full-gradient admission, independent of metadata.
#[derive(Debug, Clone, Copy)]
pub struct WorkPlan {
    /// Existing physical grid/sampling plan and checked valence bookkeeping.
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

/// Full analytic valence gradient with common-mesh reference and raw diagnostics.
#[derive(Debug)]
pub struct DftGradient<'ctx> {
    /// Actual common-mesh stationary reference, Cartesian gradients and refinements.
    pub state: native::Gradient<'ctx>,
    /// Requested fixed molecular grid controls.
    pub grid: GridSettings,
    /// Actual retained grid points.
    pub points: usize,
    /// Raw integrated valence density, without renormalization or certification.
    pub integrated_electrons: f64,
    /// XC energy at the actual converged valence density, Ha.
    pub xc_energy: f64,
    /// Explicit no-core-correction approximation.
    pub density_model: &'static str,
    /// Unestimated physical errors and supplied-functional consistency.
    pub uncertainty_omission: &'static str,
}

/// Plan native molecular gradients before grid construction or radial integration.
/// Reviewed physical grid metadata and existing bounded sampling controls are retained.
///
/// # Errors
/// Inherits energy/native gradient domain, tight stationarity, overflow, memory
/// and cancellation guards. No refinement/convergence success is promised.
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
        derivative_tolerance: controls.derivative_tolerance,
        nuclear_workspace_bytes: energy
            .settings
            .contribution_workspace_bytes
            .max(Molecular::GRADIENT_BYTES),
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

/// Solve and analytically differentiate the actual native LDA/GGA/hybrid model.
/// Physical atoms set the grid; only valence spin densities enter XC. The same
/// functional object and ordered samples are retained through SCF and basis/grid
/// differentiation. Uses only first functional derivatives, not a kernel action.
/// Pruning/cutoffs and basis topology are fixed; no core reconstruction/NLCC,
/// spin-orbit, numerical gradient fallback or physical accuracy claim is made.
/// Grid/XC owners release after final diagnostics; native output retains 16 MiB.
///
/// # Errors
/// Applies [`work_plan`] and complete preconstruction admission; propagates
/// functional, sampling, SCF, reference/radial, memory and cancellation failures.
/// Requires a smooth stationary full-rank branch. No partial vector is returned.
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
    let stage = ctx.stage("dft/ecp/gradient");
    let grid_owner = ctx
        .child("dft/ecp/gradient/grid")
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

/// The retained molecular XC as both the SCF term and its nuclear response.
pub(crate) struct Contribution<'a> {
    pub(crate) xc: &'a Molecular,
    pub(crate) closed: bool,
}
impl FockContribution for Contribution<'_> {
    fn name(&self) -> &'static str {
        self.xc.sampled().name()
    }
    fn exact_exchange(&self) -> f64 {
        self.xc.sampled().exact_exchange()
    }
    fn evaluate(&self, ctx: &Ctx, density: &Density<'_>) -> Result<Evaluated> {
        FockContribution::evaluate(self.xc.sampled(), ctx, density)
    }
    fn density_kernel(&self) -> Option<&dyn qemicore_scf::fock::FockResponse> {
        Some(self.xc.sampled())
    }
}
impl NuclearContribution for Contribution<'_> {
    fn nuclear_terms(&self, ctx: &Ctx, p: [&Matrix<f64>; 2]) -> Result<NuclearTerms> {
        let energy = self.xc.sampled().evaluate(ctx, p[0], p[1])?.energy;
        let gradient = self.xc.gradient_terms(ctx, p, self.closed)?.total();
        Ok(NuclearTerms { energy, gradient })
    }
}
