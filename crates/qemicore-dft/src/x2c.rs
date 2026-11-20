//! Native SF-X2C-1e density-functional energies and stationary nuclear gradients.
//! XC uses the untransformed two-component AO density and ordinary native
//! LDA/GGA/hybrid functionals. Density/XC and two-electron picture change are
//! omitted explicitly. This is not a full four-component density functional,
//! physical heavy-element validation, or permission to use ordinary properties.

use crate::{contribution::XcContribution, functional::Functional, grid::GridSettings};
use qemicore_basis::BasisSet;
use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_mol::Molecule;
pub use qemicore_scf::x2c::ks::Spin;
pub use qemicore_scf::x2c::{GaussianNuclei, NuclearModel};
use qemicore_scf::{
    fock::Density,
    x2c::{
        Settings,
        ks::{self, KohnSham},
    },
};
use qemicore_tensor::workspace::Reservation;

pub mod gradient;
pub mod response;

/// Explicit density/operator approximation, not a full relativistic XC model.
pub const DENSITY_MODEL: &str = "untransformed-two-component-ao-density/1";
/// No measured/calibrated physical uncertainty is supplied by this reference.
pub use qemicore_scf::x2c::ks::UNCERTAINTY_OMISSION as OMISSION;

/// Conservative combined grid and native SCF admission; no integrals are built.
#[derive(Debug, Clone)]
pub struct WorkPlan {
    /// Underlying primitive-aware Hamiltonian/SCF plan.
    pub native: ks::WorkPlan,
    /// Radial/angular controls used by the native grid.
    pub grid: GridSettings,
    /// Unpruned upper bound on grid points.
    pub max_points: usize,
    /// Conservative retained-grid and value/gradient table reservation.
    pub grid_bytes: u64,
    /// Admission ceiling including nested allocation checks and XC scratch.
    pub memory_bytes: u64,
}

/// A native X2C KS state with grid and approximation provenance.
#[derive(Debug)]
pub struct DftState<'ctx> {
    /// Distinct relativistic determinant; never an ordinary HF reference.
    pub state: KohnSham<'ctx>,
    /// Native grid settings actually used.
    pub grid: GridSettings,
    /// Actual retained (possibly pruned) point count during iteration.
    pub points: usize,
    /// Integral of the auxiliary two-component density, not an error bound.
    pub integrated_electrons: f64,
    /// XC energy at the returned density, in Hartree.
    pub xc_energy: f64,
    /// Versioned approximation label.
    pub density_model: &'static str,
    /// Unestimated contributions; these prohibit a complete accuracy claim.
    pub uncertainty_omission: &'static str,
}

/// Plan native restricted/unrestricted X2C DFT and grid storage before allocation.
/// The functional's value and gradient tables share one conservative class.
///
/// # Errors
/// Requires 1..=90 radial points, degree 5..=41, at most 128 atoms, and the
/// native 32-original/128-primitive AO and occupation domain. Does not certify
/// quadrature convergence, conditioning, SCF convergence or physical accuracy.
pub fn work_plan(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    settings: Settings,
    spin: Spin,
    grid: GridSettings,
) -> Result<WorkPlan> {
    work_plan_with_nuclei(ctx, mol, basis, settings, spin, grid, &NuclearModel::Point)
}

/// Plan native X2C DFT with explicit point or Gaussian nuclei before allocation.
///
/// # Errors
/// Applies [`work_plan`] and validates explicit radii/count against the molecule.
pub fn work_plan_with_nuclei(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    settings: Settings,
    spin: Spin,
    grid: GridSettings,
    nuclei: &NuclearModel,
) -> Result<WorkPlan> {
    ctx.check_cancelled()?;
    if !(1..=90).contains(&grid.radial)
        || !(5..=41).contains(&grid.angular_degree)
        || mol.atoms.is_empty()
        || mol.atoms.len() > 128
    {
        return Err(QError::InvalidInput {
            field: "dft.x2c.grid".into(),
            message: "requires 1..=90 radial points, angular degree 5..=41 and 1..=128 atoms"
                .into(),
        });
    }
    let native = qemicore_scf::x2c::work_plan_with_nuclei(ctx, mol, basis, settings, spin, nuclei)?;
    // The product angular rule uses (degree/2+1)*(degree+1) points.
    // Pruning never exceeds that rule because degree >= 5. All factors have
    // bounded domains above, so these usize/u64 products cannot overflow.
    let degree = grid.angular_degree as usize;
    let max_points = mol.atoms.len() * grid.radial * (degree / 2 + 1) * (degree + 1);
    // 128 bytes/point also covers geometric Vec capacity growth while the
    // grid is built, not just its logical 48-byte point/weight/owner records.
    let grid_bytes = (max_points * (128 + 32 * basis.n_functions())) as u64 + (1 << 20);
    // An additional table class covers the existing per-allocation admission
    // check during precomputation; 128 bytes/point covers quadrature terms.
    let memory_bytes = native.memory_bytes + 2 * grid_bytes + 128 * max_points as u64 + (1 << 20);
    Ok(WorkPlan {
        native,
        grid,
        max_points,
        grid_bytes,
        memory_bytes,
    })
}

/// Solve with a native LDA/GGA/hybrid functional on the two-component AO density.
/// A supplied functional owns its declared name and any custom composition;
/// the name alone is not a canonical composition hash. The workflow layer adds
/// canonical JobSpec/CLI functional/grid identity; ordinary DFT is unchanged.
///
/// # Errors
/// Applies [`work_plan`], checks combined admission before building a grid, and
/// propagates functional, integral, memory, cancellation and convergence errors.
pub fn run<'ctx>(
    ctx: &'ctx Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    settings: Settings,
    spin: Spin,
    functional: Box<dyn Functional>,
    grid: GridSettings,
) -> Result<DftState<'ctx>> {
    run_with_nuclei(
        ctx,
        mol,
        basis,
        settings,
        spin,
        functional,
        grid,
        &NuclearModel::Point,
    )
}

/// Solve native X2C RKS/UKS with explicit point or Gaussian nuclei.
/// The same model determines V/W and nuclear pair energy, without nuclear self
/// energies. Model/radii are retained in `state.hamiltonian.nuclear_model`.
/// No isotope defaults, physical radius calibration or XC picture change.
///
/// # Errors
/// Applies [`run`] and validates nuclei before grid or SCF allocations.
pub fn run_with_nuclei<'ctx>(
    ctx: &'ctx Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    settings: Settings,
    spin: Spin,
    functional: Box<dyn Functional>,
    grid: GridSettings,
    nuclei: &NuclearModel,
) -> Result<DftState<'ctx>> {
    with_reference(
        ctx,
        mol,
        basis,
        settings,
        spin,
        functional,
        grid,
        nuclei,
        |_, _| Ok(()),
    )
    .map(|(state, ())| state)
}

// Run a consumer before the actual functional/grid and their reservation drop.
// Energy-only callers do not retain new storage or evaluate derivative tables.
fn with_reference<'ctx, T>(
    ctx: &'ctx Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    settings: Settings,
    spin: Spin,
    functional: Box<dyn Functional>,
    grid: GridSettings,
    nuclei: &NuclearModel,
    consume: impl FnOnce(&DftState<'ctx>, &XcContribution) -> Result<T>,
) -> Result<(DftState<'ctx>, T)> {
    if !(0.0..=1.0).contains(&functional.exact_exchange()) {
        return Err(QError::InvalidInput {
            field: "dft.x2c.exact_exchange".into(),
            message: "requires a finite fraction in [0,1]".into(),
        });
    }
    let plan = work_plan_with_nuclei(ctx, mol, basis, settings, spin, grid, nuclei)?;
    ctx.memory().check(plan.memory_bytes)?;
    let _grid_memory = Reservation::new(ctx, plan.grid_bytes)?;
    let contribution = XcContribution::new(ctx, mol, basis, functional, grid)?;
    let points = contribution.points();
    let state = ks::run_with_nuclei(ctx, mol, basis, settings, spin, &contribution, nuclei)?;
    let alpha = &state.alpha().density;
    let beta = &state.beta().density;
    let integrated_electrons =
        contribution.electrons(ctx, &Density::Unrestricted { alpha, beta })?;
    let xc_energy = contribution.evaluate_energy(ctx, alpha, beta)?;
    if !integrated_electrons.is_finite() || !xc_energy.is_finite() {
        return Err(QError::InvalidInput {
            field: "dft.x2c.diagnostics".into(),
            message: "nonfinite final grid diagnostic".into(),
        });
    }
    ctx.check_cancelled()?;
    let state = DftState {
        state,
        grid,
        points,
        integrated_electrons,
        xc_energy,
        density_model: DENSITY_MODEL,
        uncertainty_omission: OMISSION,
    };
    let output = consume(&state, &contribution)?;
    ctx.check_cancelled()?;
    Ok((state, output))
}

#[cfg(test)]
mod tests;
