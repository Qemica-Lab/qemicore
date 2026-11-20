//! Bounded native spin-free X2C-1e HF and contributed KS energies.
//!
//! Only the one-electron Hamiltonian is transformed. Coulomb/exchange use
//! ordinary native ERIs in the original basis; spin-orbit and two-electron
//! picture-change corrections are absent. This is not a heavy-element accuracy
//! certificate. The distinct result type cannot be passed to ordinary RHF
//! gradient/property APIs, and deliberately has no conversion or `Deref` to RHF.

use qemicore_basis::BasisSet;
use qemicore_common::{
    QError, Result,
    ctx::Ctx,
    schema::error_term::{Budget, ConfidenceBasis},
};
pub use qemicore_ints::relativistic::x2c::{GaussianNuclei, NuclearModel};
use qemicore_ints::relativistic::x2c::{MolecularHamiltonian, point_nuclear_hamiltonian};
use qemicore_mol::Molecule;
use qemicore_tensor::{dense::Matrix, workspace::Reservation};

use crate::{
    ScfSettings,
    driver::{FockBuild, density_from_coefficients, diagonalize, prepare_x2c},
    rhf::RhfResult,
};

mod uhf;
pub use uhf::{Uhf, work_plan_uhf};
mod rohf;
pub use rohf::Rohf;
pub mod gradient;
pub mod ks;
pub mod response;
pub mod stability;

/// Structural X2C-ROHF plan; the two diagonal-block conventions have identical
/// structural bounds and memory admission. No integrals or SCF are evaluated.
///
/// # Errors
/// Requires positive electron count, valid spin occupation and the native
/// 32-original/128-primitive AO domain, without certifying metric conditioning.
pub fn work_plan_rohf(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    settings: Settings,
) -> Result<qemicore_ints::relativistic::x2c::WorkPlan> {
    uhf::work_plan_uhf(ctx, mol, basis, settings)
}

/// Solve native point-nuclear SF-X2C-1e restricted open-shell Hartree–Fock.
///
/// One shared orbital set, ordinary dense/direct Coulomb/exchange and the
/// existing ROHF effective-Fock iteration. Its diagonal-block convention is
/// explicit: effective orbital energies are not ionization energies. Spin
/// purity is an identity of the collinear two-component determinant, not a
/// picture-changed four-component measurement. Fields and rescue are off, no
/// stability analysis runs here ([`stability::rohf`] is a separate opt-in call),
/// and no nonrelativistic reference is exposed.
///
/// # Errors
/// Applies the same controls, positive spin occupation, native basis/metric
/// domain and 64 MiB scratch/1 MiB retained SCF reservations as X2C-UHF.
/// Refuses overlap pruning and propagates cancellation and nonconvergence.
pub fn run_rohf<'ctx>(
    ctx: &'ctx Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    settings: Settings,
    convention: crate::rohf::Convention,
) -> Result<Rohf<'ctx>> {
    run_rohf_with_nuclei(ctx, mol, basis, settings, convention, &NuclearModel::Point)
}

/// Solve X2C-ROHF with an explicit point or finite Gaussian nuclear model.
/// Electronic attraction and nuclear pair energy use the same retained model.
///
/// # Errors
/// Applies [`run_rohf`] and the explicit radius/count domain of [`GaussianNuclei`].
pub fn run_rohf_with_nuclei<'ctx>(
    ctx: &'ctx Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    settings: Settings,
    convention: crate::rohf::Convention,
    nuclei: &NuclearModel,
) -> Result<Rohf<'ctx>> {
    validate_nuclei(ctx, mol, basis, nuclei)?;
    rohf::run(ctx, mol, basis, settings, convention, nuclei)
}

/// Solve native all-electron point-nuclear spin-free X2C-1e UHF.
///
/// Shares the ordinary spin-general HF iteration using the actual X2C core,
/// ordinary dense/direct Coulomb/exchange, separate alpha/beta core guesses and
/// joint-spin DIIS (common history weights for both Fock matrices).
/// No DFT, stability following, field, ECP, spin-orbit or property operators.
/// Convergence does not establish the lowest-energy determinant or spin purity.
///
/// # Errors
/// Requires positive electron count, valid collinear spin occupation, at most
/// 32 original/128 primitive AOs and the same integral/control domain as RHF.
/// Refuses overlap pruning; propagates metric/integral failures, memory limits,
/// cancellation and nonconvergence. Retains 1 MiB plus the native Hamiltonian;
/// temporary SCF scratch reserves 64 MiB and releases on every return.
pub fn run_uhf<'ctx>(
    ctx: &'ctx Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    settings: Settings,
) -> Result<Uhf<'ctx>> {
    run_uhf_with_nuclei(ctx, mol, basis, settings, &NuclearModel::Point)
}

/// Solve X2C-UHF with an explicit point or finite Gaussian nuclear model.
/// The Hamiltonian retains radii in atom order; no nuclear self energy is added.
///
/// # Errors
/// Applies [`run_uhf`] and the explicit radius/count domain of [`GaussianNuclei`].
pub fn run_uhf_with_nuclei<'ctx>(
    ctx: &'ctx Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    settings: Settings,
    nuclei: &NuclearModel,
) -> Result<Uhf<'ctx>> {
    validate_nuclei(ctx, mol, basis, nuclei)?;
    uhf::run(ctx, mol, basis, settings, nuclei)
}

// Validate the finite model before SCF/grid reservations. Point callers keep
// their established validation/admission order and numerical path.
fn validate_nuclei(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    nuclei: &NuclearModel,
) -> Result<()> {
    ctx.check_cancelled()?;
    if let NuclearModel::Gaussian(nuclei) = nuclei {
        qemicore_ints::relativistic::x2c::gaussian_nuclear_work_plan(ctx, mol, basis, nuclei)?;
    }
    Ok(())
}

fn hamiltonian<'ctx>(
    ctx: &'ctx Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    nuclei: &NuclearModel,
) -> Result<MolecularHamiltonian<'ctx>> {
    match nuclei {
        NuclearModel::Point => point_nuclear_hamiltonian(ctx, mol, basis),
        NuclearModel::Gaussian(nuclei) => {
            qemicore_ints::relativistic::x2c::gaussian_nuclear_hamiltonian(ctx, mol, basis, nuclei)
        }
    }
}

/// Plan explicit-model X2C HF/KS storage without evaluating integrals.
/// Restricted occupation is closed shell; unrestricted also covers ROHF.
/// Both nuclear models use the same conservative memory classes.
///
/// # Errors
/// Applies the occupation/settings/basis bounds of [`ks::work_plan`] and
/// validates finite radii against molecule atom order before allocation.
pub fn work_plan_with_nuclei(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    settings: Settings,
    spin: ks::Spin,
    nuclei: &NuclearModel,
) -> Result<qemicore_ints::relativistic::x2c::WorkPlan> {
    validate_nuclei(ctx, mol, basis, nuclei)?;
    ks::work_plan(ctx, mol, basis, settings, spin)
}

/// Maximum original AO count in this bounded SCF reference.
pub const MAX_AOS: usize = 32;
const WORKSPACE_BYTES: u64 = 64 << 20;
const RESULT_BYTES: u64 = 1 << 20;

/// Controls for zero-field, all-electron X2C HF/KS with a core guess and DIIS.
/// Second-order rescue is off and the solve itself never analyses stability;
/// [`stability`] examines a converged HF reference afterwards, on request.
#[derive(Debug, Clone, Copy)]
pub struct Settings {
    /// Stationarity threshold in `[1e-12,1e-6]`, not an energy-error bound.
    pub convergence: f64,
    /// Maximum SCF iterations, `1..=256`.
    pub max_iterations: u32,
    /// Absolute overlap eigenvalue cutoff in `[1e-12,1e-4]`.
    /// Any resulting orbital removal is refused, never silently accepted.
    pub linear_dependency_threshold: f64,
    /// DIIS history length in `2..=16`.
    pub diis_space: usize,
    /// Build ordinary ERIs directly rather than storing the dense array.
    /// Both modes use the same fixed memory admission class.
    pub direct: bool,
}

impl Default for Settings {
    fn default() -> Self {
        let scf = ScfSettings::default();
        Self {
            convergence: scf.convergence,
            max_iterations: scf.max_iterations,
            linear_dependency_threshold: scf.linear_dependency_threshold,
            diis_space: scf.diis_space,
            direct: false,
        }
    }
}

impl Settings {
    /// Validate bounded controls without building a basis.
    ///
    /// # Errors
    /// Refuses nonfinite and out-of-domain values.
    pub fn validate(self) -> Result<()> {
        validate_controls(self)
    }
}

/// Structural plan with actual primitive count and conservative memory.
///
/// # Errors
/// Applies the structural restrictions of [`run_rhf`] and expansion admission.
/// Metric conditioning and SCF convergence are tested only during execution.
/// The ceiling includes fixed workspace, retained output, native X2C storage
/// and an extra workspace class for independent integral allocation checks.
pub fn work_plan(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    settings: Settings,
) -> Result<qemicore_ints::relativistic::x2c::WorkPlan> {
    ctx.check_cancelled()?;
    validate(basis, settings)?;
    let occupied = mol.n_occupied_closed_shell()?;
    if occupied == 0 || occupied > basis.n_functions() {
        return Err(invalid(
            "occupation",
            "requires a positive closed-shell occupation that fits the basis",
        ));
    }
    let mut plan = qemicore_ints::relativistic::x2c::point_nuclear_work_plan(ctx, mol, basis)?;
    plan.memory_bytes += 2 * WORKSPACE_BYTES + RESULT_BYTES;
    Ok(plan)
}

/// Converged X2C-RHF state with its exact one-electron Hamiltonian and lifts.
/// Coefficients/density are in the original two-component AO representation;
/// do not use ordinary property operators on them without picture change.
///
/// ```compile_fail
/// fn ordinary_reference(state: &qemicore_scf::x2c::Rhf<'_>) {
///     let _: &qemicore_scf::rhf::RhfResult = state;
/// }
/// ```
#[derive(Debug)]
pub struct Rhf<'ctx> {
    state: RhfResult,
    /// The recontracted Hamiltonian, primitive transformation and diagnostics.
    pub hamiltonian: MolecularHamiltonian<'ctx>,
    /// Controls actually used. The Hamiltonian records the nuclear model.
    pub settings: Settings,
    _memory: Reservation<'ctx>,
}

impl Rhf<'_> {
    /// Total energy including physical nuclear repulsion, in Hartree.
    #[must_use]
    pub fn energy_total(&self) -> f64 {
        self.state.energy_total
    }
    /// Electronic energy, in Hartree.
    #[must_use]
    pub fn energy_electronic(&self) -> f64 {
        self.state.energy_electronic
    }
    /// Physical nuclear repulsion, in Hartree.
    #[must_use]
    pub fn energy_nuclear(&self) -> f64 {
        self.state.energy_nuclear
    }
    /// Original-AO molecular orbital coefficients, in ascending energy order.
    #[must_use]
    pub fn coefficients(&self) -> &Matrix<f64> {
        &self.state.coefficients
    }
    /// Original-AO two-component density, not a picture-changed charge density.
    #[must_use]
    pub fn density(&self) -> &Matrix<f64> {
        &self.state.density
    }
    /// Converged SCF orbital energies, NOT the primitive Dirac roots.
    #[must_use]
    pub fn orbital_energies(&self) -> &[f64] {
        &self.state.orbital_energies
    }
    /// Number of doubly occupied orbitals.
    #[must_use]
    pub fn n_occupied(&self) -> usize {
        self.state.n_occupied
    }
    /// Completed SCF iterations.
    #[must_use]
    pub fn iterations(&self) -> u32 {
        self.state.iterations
    }
    /// Final stationarity residual.
    #[must_use]
    pub fn residual(&self) -> f64 {
        self.state.residual
    }
    /// Incomplete heuristic numerical budget; not calibrated physical accuracy.
    #[must_use]
    pub fn budget(&self) -> &Budget {
        &self.state.budget
    }
}

/// Solve bounded native all-electron point-nuclear SF-X2C-1e RHF.
///
/// Expands and decouples primitives, recontracts into the supplied AO basis,
/// then uses the existing RHF iteration with ordinary native dense/direct ERIs.
/// No external engine, ECP, finite nucleus, DFT, field or property is requested.
/// The workflow's explicit `X2C-RHF` energy job calls this same implementation;
/// no accuracy contract or additional property is implemented here.
///
/// # Errors
/// Requires positive closed-shell occupation, at most 32 original AOs, settings
/// in the documented ranges and the integral X2C domain (including 128 expanded
/// AOs). No overlap pruning is allowed. Propagates cancellation, nonconvergence,
/// integral/metric failures and memory admission errors. Reserves 64 MiB for
/// SCF workspace, 1 MiB for retained state, plus the molecular X2C reservations.
pub fn run_rhf<'ctx>(
    ctx: &'ctx Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    settings: Settings,
) -> Result<Rhf<'ctx>> {
    run_rhf_with_nuclei(ctx, mol, basis, settings, &NuclearModel::Point)
}

/// Solve X2C-RHF with an explicit point or finite Gaussian nuclear model.
/// Radii are caller supplied, never inferred from an isotope database. Nuclear
/// pair energy uses the same model as V/W and excludes self energies.
///
/// # Errors
/// Applies [`run_rhf`] and the explicit radius/count domain of [`GaussianNuclei`].
pub fn run_rhf_with_nuclei<'ctx>(
    ctx: &'ctx Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    settings: Settings,
    nuclei: &NuclearModel,
) -> Result<Rhf<'ctx>> {
    run_rhf_reference(ctx, mol, basis, settings, nuclei, false)
}

fn run_rhf_reference<'ctx>(
    ctx: &'ctx Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    settings: Settings,
    nuclei: &NuclearModel,
    unscreened: bool,
) -> Result<Rhf<'ctx>> {
    validate_nuclei(ctx, mol, basis, nuclei)?;
    ctx.check_cancelled()?;
    validate(basis, settings)?;
    let n_occ = mol.n_occupied_closed_shell()?;
    if n_occ == 0 || n_occ > basis.n_functions() {
        return Err(invalid(
            "occupation",
            "requires a positive closed-shell occupation that fits the basis",
        ));
    }
    let _scratch = Reservation::new(ctx, WORKSPACE_BYTES)?;
    let memory = Reservation::new(ctx, RESULT_BYTES)?;
    let hamiltonian = hamiltonian(ctx, mol, basis, nuclei)?;
    let stage = ctx.stage("scf/x2c/rhf");
    let scf_settings = scf_settings(settings);
    let prep = if unscreened {
        crate::driver::prepare_x2c_screened(
            stage.ctx(),
            mol,
            basis,
            scf_settings,
            n_occ,
            &hamiltonian,
            qemicore_ints::Screening { threshold: 0. },
        )?
    } else {
        prepare_x2c(stage.ctx(), mol, basis, scf_settings, n_occ, &hamiltonian)?
    };
    let (_, coefficients) = diagonalize(stage.ctx(), &prep.h_core, &prep.x)?;
    let density = density_from_coefficients(&coefficients, n_occ, prep.nbf, 2.0);
    let mut state = crate::rhf::iterate(stage.ctx(), prep, density, n_occ, scf_settings, None)?;
    for term in &mut state.budget.terms {
        term.basis = ConfidenceBasis::Heuristic;
        term.source = Some("SF-X2C-1e RHF stationarity residual scale; basis, correlation, finite-nucleus, spin-orbit and two-electron picture-change errors are not bounded".into());
    }
    ctx.check_cancelled()?;
    Ok(Rhf {
        state,
        hamiltonian,
        settings,
        _memory: memory,
    })
}

fn scf_settings(settings: Settings) -> ScfSettings {
    let mut scf = ScfSettings {
        convergence: settings.convergence,
        max_iterations: settings.max_iterations,
        linear_dependency_threshold: settings.linear_dependency_threshold,
        diis_space: settings.diis_space,
        guess: crate::guess::InitialGuess::Core,
        fock: if settings.direct {
            FockBuild::Direct
        } else {
            FockBuild::Dense
        },
        ..ScfSettings::default()
    };
    scf.second_order.mode = crate::soscf::SecondOrderMode::Off;
    scf.stability.mode = crate::stability::StabilityMode::Off;
    scf
}

fn validate_controls(settings: Settings) -> Result<()> {
    if !(1e-12..=1e-6).contains(&settings.convergence)
        || !(1..=256).contains(&settings.max_iterations)
        || !(1e-12..=1e-4).contains(&settings.linear_dependency_threshold)
        || !(2..=16).contains(&settings.diis_space)
    {
        return Err(invalid(
            "settings",
            "requires convergence in [1e-12,1e-6], 1..=256 iterations, overlap cutoff in [1e-12,1e-4] and 2..=16 DIIS vectors",
        ));
    }
    Ok(())
}

fn validate(basis: &BasisSet, settings: Settings) -> Result<()> {
    settings.validate()?;
    // Bound mutable shell metadata before asking for derived AO sizes.
    if basis.shells.is_empty()
        || basis.shells.len() > MAX_AOS
        || basis.shells.iter().any(|s| s.l > 2)
        || basis.n_functions() > MAX_AOS
    {
        return Err(invalid(
            "basis",
            "requires 1..=32 original AOs in s/p/d shells",
        ));
    }
    Ok(())
}

fn invalid(field: &str, message: &str) -> QError {
    QError::InvalidInput {
        field: format!("scf.x2c.{field}"),
        message: message.into(),
    }
}

#[cfg(test)]
mod tests;
