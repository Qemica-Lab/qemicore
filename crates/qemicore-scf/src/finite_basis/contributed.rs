//! Supplied finite-basis SCF with an additional energy/Fock contribution.
//!
//! This is the representation-independent consumer of [`FockContribution`],
//! not a grid constructor or a periodic electronic engine. The callback must
//! describe the same ordered basis as the supplied Hamiltonian, and its Fock
//! potential must be the density derivative of its energy. Those identities
//! cannot be certified by matrix validation. Any internal variables must be
//! solved by `evaluate`; the mutable `update` hook is not invoked here.
//! Callbacks must admit their transient storage against the provided context;
//! this quota contract does not sandbox arbitrary unaccounted allocations.
//!
//! Contribution response is not supplied by this interface. Newton rescue and
//! HF stability probes are therefore refused, not silently applied to a
//! different functional. Legacy finite-basis Hartree–Fock defaults are unchanged.

use super::{Hamiltonian, RhfResult, UhfResult, provider::Provider, validate};
use crate::{
    driver, fock::FockContribution, rhf, soscf::SecondOrderMode, stability::StabilityMode, uhf,
};
use qemicore_common::{Result, ctx::Ctx, schema::error_term::Budget};
use qemicore_mol::Occupation;
use qemicore_tensor::{dense::Matrix, operator::matrix_bytes};

pub(crate) mod adapter;

/// Controls for a supplied contribution, without molecular/grid construction.
#[derive(Debug, Clone, Copy)]
pub struct Settings {
    /// Finite-basis SCF controls. Newton and stability modes must both be off.
    pub scf: super::Settings,
    /// Additional transient contribution storage beyond eight matrices and
    /// 4096 bytes, rounded together to a MiB class. Persistent callback-owned
    /// inputs and returned states need their own caller-side accounting.
    pub contribution_workspace_bytes: u64,
}

impl Default for Settings {
    fn default() -> Self {
        let mut scf = super::Settings::default();
        scf.second_order.mode = SecondOrderMode::Off;
        scf.stability.mode = StabilityMode::Off;
        Self {
            scf,
            contribution_workspace_bytes: 0,
        }
    }
}

/// Contribution identity captured once before iteration, not inferred from SCF.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Metadata {
    /// Callback-provided implementation label, not a hash or physical certificate.
    pub name: &'static str,
    /// Fixed fraction of ordinary exact exchange retained by the shared driver.
    pub exact_exchange: f64,
}

/// Numerical restricted/unrestricted state together with its contribution.
/// `scf` reuses the finite-basis state layout; its energy includes the supplied
/// term and is not an assertion that the calculation was Hartree–Fock.
#[derive(Debug, Clone)]
pub struct State<T> {
    /// Converged finite-basis state, never an implicit molecular reference.
    pub scf: T,
    /// Actual callback identity and exchange convention used by this solve.
    pub contribution: Metadata,
}

/// Combined parent-funded solver, interaction-provider and contribution quota.
/// The three MiB-class regions are isolated. Holding a callback context clone
/// after return retains the parent charge until that clone is dropped.
/// Returned states otherwise follow the finite-basis admission-only convention.
///
/// # Errors
/// Refuses unsupported response controls and checked size/byte overflow.
pub fn workspace_bytes(functions: usize, settings: Settings) -> Result<u64> {
    regions(functions, settings)?
        .into_iter()
        .try_fold(0_u64, u64::checked_add)
        .filter(|&bytes| isize::try_from(bytes).is_ok())
        .ok_or_else(|| validate::invalid("contributed SCF workspace size overflow"))
}

fn regions(functions: usize, settings: Settings) -> Result<[u64; 3]> {
    if settings.scf.second_order.mode != SecondOrderMode::Off
        || settings.scf.stability.mode != StabilityMode::Off
    {
        return Err(validate::invalid(
            "supplied contributions require Newton and stability modes off; no contribution response kernel is supplied",
        ));
    }
    let [solver, provider] = super::regions(functions, settings.scf)?;
    let contribution = super::rounded(
        matrix_bytes::<f64>(functions)?
            .checked_mul(8)
            .and_then(|v| v.checked_add(4096))
            .and_then(|v| v.checked_add(settings.contribution_workspace_bytes)),
    )?;
    Ok([solver, provider, contribution])
}

fn resources<'a>(
    ctx: &Ctx,
    h: Hamiltonian<'a>,
    term: &'a dyn FockContribution,
    settings: Settings,
    restricted: bool,
) -> Result<(Ctx, Provider<'a>, adapter::Checked<'a>)> {
    let n = h.overlap.rows();
    let metadata = adapter::metadata(term)?;
    let work = ctx
        .child("finite-basis/contributed")
        .reserve_memory(workspace_bytes(n, settings)?)?;
    let [solver, provider, contribution] = regions(n, settings)?;
    let solver = work.child("solver").reserve_memory(solver)?;
    let provider = Provider::funded(&work, h.interaction, provider)?;
    let term = adapter::Checked::new(
        term,
        work.child("contribution").reserve_memory(contribution)?,
        metadata,
        n,
        restricted,
    );
    Ok((solver, provider, term))
}

/// Solve restricted SCF with spin-summed density and an explicit contribution.
/// Energy-only terms are allowed. Spin-resolved returned potentials must agree
/// entrywise; a restricted solve must never silently discard a beta potential.
/// The exact-exchange fraction must be finite and within `[0,1]`.
///
/// # Errors
/// Applies the finite-basis input/guess/occupation checks and isolated memory
/// admission. Refuses malformed/nonfinite/asymmetric contribution outputs,
/// unsupported response settings, cancellation and failed SCF convergence.
pub fn run_rhf(
    ctx: &Ctx,
    hamiltonian: Hamiltonian<'_>,
    occupied: usize,
    settings: Settings,
    guess: Option<&Matrix<f64>>,
    contribution: &dyn FockContribution,
) -> Result<State<RhfResult>> {
    validate::inputs(ctx, hamiltonian, [occupied; 2], settings.scf)?;
    let (work, provider, term) = resources(ctx, hamiltonian, contribution, settings, true)?;
    let h = Hamiltonian {
        interaction: &provider,
        ..hamiltonian
    };
    let x = validate::orthogonalizer(&work, h.overlap, occupied, settings.scf)?;
    let c = validate::guess(&work, h, &x, guess)?;
    let p = driver::density_from_coefficients(&c, occupied, c.rows(), 2.);
    let mut result = rhf::iterate_operators(
        &work,
        super::operators(h, &x),
        p,
        occupied,
        settings.scf.native(),
        Some(&term),
    )?;
    validate::output(
        &work,
        h.overlap,
        &result.coefficients,
        &result.density,
        occupied,
        2.,
        settings.scf,
    )?;
    honest_budget(&mut result.budget);
    work.check_cancelled()?;
    Ok(State {
        scf: RhfResult::from_native(result),
        contribution: term.metadata(),
    })
}

/// Solve unrestricted SCF with independent alpha/beta density blocks.
/// A restricted callback potential applies to both spins; an unrestricted one
/// supplies them separately. Empty/full channels and retained-rank guesses use
/// the same finite-basis convention as [`super::run_uhf`].
///
/// # Errors
/// As [`run_rhf`], with both spin potentials and output states checked.
pub fn run_uhf(
    ctx: &Ctx,
    hamiltonian: Hamiltonian<'_>,
    occupation: Occupation,
    settings: Settings,
    guess: Option<[&Matrix<f64>; 2]>,
    contribution: &dyn FockContribution,
) -> Result<State<UhfResult>> {
    validate::inputs(
        ctx,
        hamiltonian,
        [occupation.alpha, occupation.beta],
        settings.scf,
    )?;
    let (work, provider, term) = resources(ctx, hamiltonian, contribution, settings, false)?;
    let h = Hamiltonian {
        interaction: &provider,
        ..hamiltonian
    };
    let x = validate::orthogonalizer(&work, h.overlap, occupation.alpha, settings.scf)?;
    let a = validate::guess(&work, h, &x, guess.map(|c| c[0]))?;
    let b = validate::guess(&work, h, &x, guess.map(|c| c[1]))?;
    let densities = [
        driver::density_from_coefficients(&a, occupation.alpha, a.rows(), 1.),
        driver::density_from_coefficients(&b, occupation.beta, b.rows(), 1.),
    ];
    let mut result = uhf::iterate_operators(
        &work,
        super::operators(h, &x),
        densities,
        occupation,
        settings.scf.native(),
        Some(&term),
        uhf::DiisMode::Independent,
    )?;
    for channel in [&result.alpha, &result.beta] {
        validate::output(
            &work,
            h.overlap,
            &channel.coefficients,
            &channel.density,
            channel.n_occupied,
            1.,
            settings.scf,
        )?;
    }
    honest_budget(&mut result.budget);
    work.check_cancelled()?;
    Ok(State {
        scf: UhfResult::from_native(result),
        contribution: term.metadata(),
    })
}

fn honest_budget(budget: &mut Budget) {
    super::honest_budget(budget);
    budget.omitted.extend(
        [
            "supplied contribution approximation/integration error",
            "supplied energy/potential consistency and contribution response",
            "supplied contribution internal-variable convergence",
        ]
        .map(str::to_owned),
    );
}
