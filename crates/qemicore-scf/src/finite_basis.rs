//! Real finite-basis Hartree–Fock, independent of atoms and Gaussian storage.
//!
//! Supply covariant overlap/core matrices (for example through
//! `qemicore_tensor::operator::OneBody::matrix`) and a fixed [`TwoElectron`]
//! provider in the same ordered basis. These entry points reuse the molecular
//! RHF/UHF/ROHF iteration loops, including DIIS, Newton rescue and stability.
//! No integral export, atomic guess, geometry, external engine or cache is
//! involved. Provider/basis/Hamiltonian identity remains the caller's duty.
//!
//! This is a dense real matrix solver, not matrix-free or complex SCF, periodic
//! Coulomb, a DFT grid or an electronic ground-state certificate. Returned
//! `energy_constant` stores the supplied constant, which need not be nuclear.
//! Numeric budgets carry a stationarity heuristic, not an energy bound;
//! provider, basis and model errors are explicitly unestimated. Keep these
//! references separate from molecular property/gradient workflows.

use qemicore_common::{
    Result,
    ctx::Ctx,
    schema::error_term::{Budget, ConfidenceBasis},
    units::Energy,
};
use qemicore_mol::Occupation;
use qemicore_tensor::{dense::Matrix, mean_field::TwoElectron, workspace::Reservation};

use crate::{driver, rhf, rohf, soscf::SecondOrderSettings, stability::StabilitySettings, uhf};

pub mod complex;
pub mod contributed;
pub(crate) mod provider;
mod result;
mod validate;
pub use result::{RhfResult, RohfResult, UhfResult};

/// Borrowed, immutable numerical Hamiltonian in one ordered finite basis.
/// The interaction must have the real spin-independent Coulomb/exchange
/// symmetries expected by Hartree–Fock. No constructor can certify that the
/// supplied matrices/provider share a physical Hamiltonian or basis identity.
#[derive(Clone, Copy)]
pub struct Hamiltonian<'a> {
    /// Positive-semidefinite covariant overlap; null directions may be pruned.
    pub overlap: &'a Matrix<f64>,
    /// Symmetric covariant one-electron Hamiltonian, in Hartree.
    pub core: &'a Matrix<f64>,
    /// Fixed two-electron interaction in exactly the same basis/order.
    pub interaction: &'a dyn TwoElectron<Value = f64>,
    /// Density-independent contribution to the total energy.
    pub constant: Energy,
}

/// Controls that actually apply to a supplied finite-basis Hamiltonian.
/// Molecular fields, atomic guesses, integral generation and exports are not
/// accepted as silently ignored settings. Defaults track the native driver.
#[derive(Debug, Clone, Copy)]
pub struct Settings {
    /// SCF commutator-norm threshold, not an energy-error target.
    pub convergence: f64,
    /// Maximum outer iterations.
    pub max_iterations: u32,
    /// Overlap eigenvalue cutoff; retained space must fit all occupations.
    pub linear_dependency_threshold: f64,
    /// DIIS history depth; zero or one disables extrapolation.
    pub diis_space: usize,
    /// Nonnegative virtual-orbital level shift.
    pub level_shift: Energy,
    /// Newton/trust-region controls; maximum trust radius at most pi/2.
    pub second_order: SecondOrderSettings,
    /// Real-reference Hartree–Fock stability controls; follow step at most pi/2.
    pub stability: StabilitySettings,
    /// Extra transient provider allowance beyond its separate eight-matrix
    /// workspace. It cannot enlarge or spend the solver's region. Provider-owned
    /// input storage remains additional.
    pub provider_workspace_bytes: u64,
}

impl Default for Settings {
    fn default() -> Self {
        let native = driver::ScfSettings::default();
        Self {
            convergence: native.convergence,
            max_iterations: native.max_iterations,
            linear_dependency_threshold: native.linear_dependency_threshold,
            diis_space: native.diis_space,
            level_shift: Energy::hartree(native.level_shift),
            second_order: native.second_order,
            stability: native.stability,
            provider_workspace_bytes: 0,
        }
    }
}

impl Settings {
    fn native(self) -> driver::ScfSettings {
        driver::ScfSettings {
            convergence: self.convergence,
            max_iterations: self.max_iterations,
            linear_dependency_threshold: self.linear_dependency_threshold,
            diis_space: self.diis_space,
            level_shift: self.level_shift.as_hartree(),
            second_order: self.second_order,
            stability: self.stability,
            guess: crate::guess::InitialGuess::Core,
            ..Default::default()
        }
    }
}

/// Conservative iteration/construction workspace in fixed MiB classes.
/// The solver region covers matrices, DIIS, Newton and Davidson storage. A
/// separate provider region covers eight n^2 f64 matrices, 4096 metadata bytes
/// and the explicit provider allowance. Each is rounded up to a MiB class and
/// their sum is charged once to the parent. Distinct child budgets prevent
/// callbacks from using live solver-buffer capacity. All contraction variants
/// and orbital hints are forwarded unchanged, with one shared provider budget.
/// Outputs become caller-owned/admission-only on return; inputs/provider-owned
/// storage remain additional. This is not a measured performance cost estimate.
///
/// # Errors
/// Refuses empty dimensions and checked-size overflow.
pub fn workspace_bytes(functions: usize, settings: Settings) -> Result<u64> {
    let [solver, provider] = regions(functions, settings)?;
    solver
        .checked_add(provider)
        .filter(|&v| isize::try_from(v).is_ok())
        .ok_or_else(|| validate::invalid("finite-basis workspace size overflow"))
}

fn regions(functions: usize, settings: Settings) -> Result<[u64; 2]> {
    let matrix = qemicore_tensor::operator::matrix_bytes::<f64>(functions)?;
    let history = u64::try_from(settings.diis_space)
        .map_err(|_| validate::invalid("DIIS history size overflow"))?;
    let count = history
        .checked_mul(8)
        .and_then(|v| v.checked_add(256))
        .ok_or_else(|| validate::invalid("DIIS workspace size overflow"))?;
    // The bordered DIIS solve scales with history squared, not AO dimension.
    // Also admit the stall-rate history even for a one-function input with
    // unusually large configured histories.
    let histories = history
        .checked_add(1)
        .and_then(|v| v.checked_mul(v))
        .and_then(|v| v.checked_mul(32))
        .and_then(|v| v.checked_add(32 * u64::from(settings.second_order.projection_window)))
        .ok_or_else(|| validate::invalid("SCF history workspace size overflow"))?;
    let solver = matrix
        .checked_mul(count)
        .and_then(|v| v.checked_add(histories));
    let provider = matrix
        .checked_mul(8)
        .and_then(|v| v.checked_add(4096))
        .and_then(|v| v.checked_add(settings.provider_workspace_bytes));
    Ok([rounded(solver)?, rounded(provider)?])
}

fn rounded(bytes: Option<u64>) -> Result<u64> {
    bytes
        .and_then(|v| v.checked_add((1 << 20) - 1))
        .map(|v| (v >> 20) << 20)
        .filter(|&v| isize::try_from(v).is_ok())
        .ok_or_else(|| validate::invalid("finite-basis workspace size overflow"))
}

/// Solve RHF from a core guess, or a supplied complete retained orbital frame.
/// The supplied frame must be metric-orthonormal; its first `occupied` columns
/// define the guess. No atomic data is consulted and no ERI array is exported.
///
/// # Errors
/// Refuses malformed Hamiltonians/settings/occupations/guesses, insufficient
/// retained overlap rank, nonfinite or inconsistent final references, exhausted
/// memory/iterations and cancellation. Provider failures propagate.
pub fn run_rhf(
    ctx: &Ctx,
    hamiltonian: Hamiltonian<'_>,
    occupied: usize,
    settings: Settings,
    guess: Option<&Matrix<f64>>,
) -> Result<RhfResult> {
    validate::inputs(ctx, hamiltonian, [occupied; 2], settings)?;
    let bytes = workspace_bytes(hamiltonian.overlap.rows(), settings)?;
    let [solver_bytes, provider_bytes] = regions(hamiltonian.overlap.rows(), settings)?;
    let _memory = Reservation::new(ctx, bytes)?;
    let work = ctx
        .child("finite-basis/rhf")
        .with_memory_limit(solver_bytes);
    let provider = provider::Provider::new(&work, hamiltonian.interaction, provider_bytes);
    let hamiltonian = Hamiltonian {
        interaction: &provider,
        ..hamiltonian
    };
    let x = validate::orthogonalizer(&work, hamiltonian.overlap, occupied, settings)?;
    let c = validate::guess(&work, hamiltonian, &x, guess)?;
    let p = driver::density_from_coefficients(&c, occupied, c.rows(), 2.);
    let mut result = rhf::iterate_operators(
        &work,
        operators(hamiltonian, &x),
        p,
        occupied,
        settings.native(),
        None,
    )?;
    validate::output(
        &work,
        hamiltonian.overlap,
        &result.coefficients,
        &result.density,
        occupied,
        2.,
        settings,
    )?;
    honest_budget(&mut result.budget);
    Ok(RhfResult::from_native(result))
}

/// Solve UHF from the core guess or two independent retained orbital frames.
/// Alpha occupation must be at least beta, as required by [`Occupation`].
/// An empty spin channel and different initial alpha/beta frames are supported.
///
/// # Errors
/// As [`run_rhf`], with both spin channels checked.
pub fn run_uhf(
    ctx: &Ctx,
    hamiltonian: Hamiltonian<'_>,
    occupation: Occupation,
    settings: Settings,
    guess: Option<[&Matrix<f64>; 2]>,
) -> Result<UhfResult> {
    validate::inputs(
        ctx,
        hamiltonian,
        [occupation.alpha, occupation.beta],
        settings,
    )?;
    let bytes = workspace_bytes(hamiltonian.overlap.rows(), settings)?;
    let _memory = Reservation::new(ctx, bytes)?;
    let [solver_bytes, provider_bytes] = regions(hamiltonian.overlap.rows(), settings)?;
    let work = ctx
        .child("finite-basis/uhf")
        .with_memory_limit(solver_bytes);
    let provider = provider::Provider::new(&work, hamiltonian.interaction, provider_bytes);
    let hamiltonian = Hamiltonian {
        interaction: &provider,
        ..hamiltonian
    };
    let x = validate::orthogonalizer(&work, hamiltonian.overlap, occupation.alpha, settings)?;
    let a = validate::guess(&work, hamiltonian, &x, guess.map(|g| g[0]))?;
    let b = validate::guess(&work, hamiltonian, &x, guess.map(|g| g[1]))?;
    let densities = [
        driver::density_from_coefficients(&a, occupation.alpha, a.rows(), 1.),
        driver::density_from_coefficients(&b, occupation.beta, b.rows(), 1.),
    ];
    let mut result = uhf::iterate_operators(
        &work,
        operators(hamiltonian, &x),
        densities,
        occupation,
        settings.native(),
        None,
        uhf::DiisMode::Independent,
    )?;
    for channel in [&result.alpha, &result.beta] {
        validate::output(
            &work,
            hamiltonian.overlap,
            &channel.coefficients,
            &channel.density,
            channel.n_occupied,
            1.,
            settings,
        )?;
    }
    honest_budget(&mut result.budget);
    Ok(UhfResult::from_native(result))
}

/// Solve shared-orbital ROHF with the requested effective-Fock convention.
/// A supplied frame is shared by both spin guesses. Effective orbital energies
/// retain their ordinary ROHF convention dependence.
///
/// # Errors
/// As [`run_uhf`]; both spin densities must match the returned shared frame.
pub fn run_rohf(
    ctx: &Ctx,
    hamiltonian: Hamiltonian<'_>,
    occupation: Occupation,
    settings: Settings,
    convention: rohf::Convention,
    guess: Option<&Matrix<f64>>,
) -> Result<RohfResult> {
    validate::inputs(
        ctx,
        hamiltonian,
        [occupation.alpha, occupation.beta],
        settings,
    )?;
    let bytes = workspace_bytes(hamiltonian.overlap.rows(), settings)?;
    let _memory = Reservation::new(ctx, bytes)?;
    let [solver_bytes, provider_bytes] = regions(hamiltonian.overlap.rows(), settings)?;
    let work = ctx
        .child("finite-basis/rohf")
        .with_memory_limit(solver_bytes);
    let provider = provider::Provider::new(&work, hamiltonian.interaction, provider_bytes);
    let hamiltonian = Hamiltonian {
        interaction: &provider,
        ..hamiltonian
    };
    let x = validate::orthogonalizer(&work, hamiltonian.overlap, occupation.alpha, settings)?;
    let c = validate::guess(&work, hamiltonian, &x, guess)?;
    let densities = [
        driver::density_from_coefficients(&c, occupation.alpha, c.rows(), 1.),
        driver::density_from_coefficients(&c, occupation.beta, c.rows(), 1.),
    ];
    let mut result = rohf::iterate_operators(
        &work,
        operators(hamiltonian, &x),
        densities,
        c,
        occupation,
        settings.native(),
        convention,
    )?;
    for (p, occupied) in [
        (&result.density_alpha, occupation.alpha),
        (&result.density_beta, occupation.beta),
    ] {
        validate::output(
            &work,
            hamiltonian.overlap,
            &result.coefficients,
            p,
            occupied,
            1.,
            settings,
        )?;
    }
    honest_budget(&mut result.budget);
    Ok(RohfResult::from_native(result))
}

fn operators<'a>(hamiltonian: Hamiltonian<'a>, x: &'a Matrix<f64>) -> driver::Operators<'a> {
    driver::Operators {
        overlap: hamiltonian.overlap,
        h_core: hamiltonian.core,
        x,
        eri: hamiltonian.interaction,
        fitting: None,
        e_nuclear: hamiltonian.constant.as_hartree(),
        nbf: hamiltonian.overlap.rows(),
    }
}

fn honest_budget(budget: &mut Budget) {
    for term in &mut budget.terms {
        term.basis = ConfidenceBasis::Heuristic;
        term.source =
            Some("finite-basis SCF stationarity residual; not an energy-error bound".into());
    }
    budget.omitted.extend(
        [
            "supplied interaction approximation/screening error",
            "finite-basis and Hamiltonian-model error",
            "SCF root/global-minimum uncertainty",
        ]
        .map(str::to_owned),
    );
}
