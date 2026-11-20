//! Native complex restricted/unrestricted SCF on supplied finite-basis operators.
//! No molecule, Gaussian shell list or periodic engine is constructed. Providers
//! must share one ordered basis and a variational Hamiltonian; matrix validation
//! cannot certify those assertions. Contributed internal variables must be solved
//! by `evaluate`; the mutable update hook is not used. This is stationary SCF,
//! not a stability/ground-state, root-continuity or physical-error certificate.
use crate::{finite_basis::contributed::Metadata, fock::FockContribution};
use qemicore_common::{QError, Result, ctx::Ctx, units::Energy};
use qemicore_tensor::{
    complex::Complex as C, dense::Matrix, hermitian, mean_field::TwoElectron, operator,
};

mod algebra;
mod iteration;

/// Covariant complex Hamiltonian in one fixed ordered basis.
#[derive(Clone, Copy)]
pub struct Hamiltonian<'a> {
    /// Finite exactly Hermitian positive-semidefinite overlap.
    pub overlap: &'a Matrix<C>,
    /// Finite exactly Hermitian one-electron Hamiltonian, in Hartree.
    pub core: &'a Matrix<C>,
    /// Actual complex Coulomb/exchange provider, never realified.
    pub interaction: &'a dyn TwoElectron<Value = C>,
    /// Density-independent energy in Hartree.
    pub constant: Energy,
}

/// Controls implemented by this complex solver, without ignored real-only knobs.
#[derive(Debug, Clone, Copy)]
pub struct Settings {
    /// Frobenius norm of the orthonormal-frame commutator, in Hartree.
    pub convergence: f64,
    /// Maximum physical Fock evaluations.
    pub max_iterations: u32,
    /// Absolute overlap eigenvalue cutoff; retained rank must hold occupations.
    pub linear_dependency_threshold: f64,
    /// Joint spin real/imaginary DIIS history; zero/one disables extrapolation.
    pub diis_space: usize,
    /// Fraction of the previous physical Fock mixed into the trial Fock, [0,1).
    pub damping: f64,
    /// Additional interaction scratch beyond eight complex matrices and overhead.
    pub provider_workspace_bytes: u64,
    /// Additional contribution scratch beyond eight complex matrices and overhead.
    pub contribution_workspace_bytes: u64,
}
impl Default for Settings {
    fn default() -> Self {
        Self {
            convergence: 1e-9,
            max_iterations: 100,
            linear_dependency_threshold: 1e-8,
            diis_space: 8,
            damping: 0.,
            provider_workspace_bytes: 0,
            contribution_workspace_bytes: 0,
        }
    }
}

/// One spin's occupied-first, block-canonical final state.
#[derive(Debug)]
pub struct Channel {
    /// Occupied/virtual blocks are ascending separately, not forced across roots.
    pub orbital_energies: Vec<f64>,
    /// Metric-orthonormal coefficient columns spanning the retained overlap space.
    pub coefficients: Matrix<C>,
    /// One-spin density `C_occ C_occ†`.
    pub density: Matrix<C>,
    /// Physical, unshifted, non-extrapolated converged Fock matrix.
    pub fock: Matrix<C>,
    /// Number of occupied columns.
    pub occupied: usize,
}

/// Lifetime-funded complex state; no conversion to molecular/real references.
#[derive(Debug)]
pub struct State {
    /// Total stationary energy, in Hartree.
    pub energy_total: f64,
    /// Electronic energy including any contribution, in Hartree.
    pub energy_electronic: f64,
    /// Supplied density-independent energy, in Hartree.
    pub energy_constant: f64,
    /// Alpha and beta spin channels.
    pub channels: [Channel; 2],
    /// Physical Fock evaluations performed.
    pub iterations: u32,
    /// Final orthonormal-frame commutator norm; not an energy-error bound.
    pub residual: f64,
    /// Contribution metadata captured once, if supplied.
    pub contribution: Option<Metadata>,
    _storage: Ctx,
}

/// Lifetime output charge, including complete square-space upper bounds.
///
/// # Errors
/// Refuses empty dimensions and byte/address-space overflow.
pub fn output_bytes(n: usize) -> Result<u64> {
    let matrix = operator::matrix_bytes::<C>(n)?;
    rounded(
        matrix
            .checked_mul(8)
            .and_then(|v| v.checked_add((n as u64).checked_mul(16)?))
            .and_then(|v| v.checked_add(4096)),
    )
}

/// Combined output, solver, interaction and callback peak in fixed MiB classes.
/// The callback region is priced even for HF, giving one stable admission quote.
/// Retained provider/callback context clones keep their own parent charges alive.
/// Input matrices and provider-owned persistent storage remain caller-accounted.
///
/// # Errors
/// Refuses empty dimensions and size/address-space overflow.
pub fn workspace_bytes(n: usize, settings: Settings) -> Result<u64> {
    regions(n, settings)?
        .into_iter()
        .try_fold(0_u64, u64::checked_add)
        .filter(|&n| isize::try_from(n).is_ok())
        .ok_or_else(|| invalid("complex SCF workspace overflow"))
}
fn regions(n: usize, s: Settings) -> Result<[u64; 4]> {
    let matrix = operator::matrix_bytes::<C>(n)?;
    let history = s.diis_space as u64;
    let count = history
        .checked_mul(8)
        .and_then(|n| n.checked_add(96))
        .ok_or_else(|| invalid("DIIS workspace overflow"))?;
    let border = history
        .checked_add(1)
        .and_then(|n| n.checked_mul(n))
        .and_then(|n| n.checked_mul(16));
    let eigen = hermitian::eigh_workspace_bytes(n)?;
    let solver = rounded(
        matrix
            .checked_mul(count)
            .and_then(|n| n.checked_add(border?))
            .and_then(|n| n.checked_add(eigen)),
    )?;
    let provider = rounded(
        matrix
            .checked_mul(8)
            .and_then(|n| n.checked_add(4096))
            .and_then(|n| n.checked_add(s.provider_workspace_bytes)),
    )?;
    let callback = rounded(
        matrix
            .checked_mul(8)
            .and_then(|n| n.checked_add(4096))
            .and_then(|n| n.checked_add(s.contribution_workspace_bytes)),
    )?;
    Ok([output_bytes(n)?, solver, provider, callback])
}
fn rounded(bytes: Option<u64>) -> Result<u64> {
    bytes
        .and_then(|n| n.checked_add((1 << 20) - 1))
        .map(|n| (n >> 20) << 20)
        .filter(|&n| isize::try_from(n).is_ok())
        .ok_or_else(|| invalid("complex SCF byte overflow"))
}

/// Solve a restricted state with the same one-spin projector in both channels.
/// Optional guesses span the complete retained metric space, occupied first.
/// Contributions receive a spin-summed density; unequal spin potentials refuse.
///
/// # Errors
/// Refuses malformed controls/matrices/guesses/occupations, inadequate metric rank,
/// invalid provider or callback output, exhausted memory/iterations and cancellation.
pub fn run_rhf(
    ctx: &Ctx,
    h: Hamiltonian<'_>,
    occupied: usize,
    settings: Settings,
    guess: Option<&Matrix<C>>,
    term: Option<&dyn FockContribution<C>>,
) -> Result<State> {
    run(
        ctx,
        h,
        [occupied; 2],
        settings,
        guess.map(|c| [c, c]),
        term,
        true,
    )
}

/// Solve independent alpha/beta orbitals, including an empty spin channel.
/// Alpha occupation must be at least beta. No ROHF/shared-orbital open shell.
///
/// # Errors
/// As [`run_rhf`], with both channels validated independently.
pub fn run_uhf(
    ctx: &Ctx,
    h: Hamiltonian<'_>,
    occupied: [usize; 2],
    settings: Settings,
    guess: Option<[&Matrix<C>; 2]>,
    term: Option<&dyn FockContribution<C>>,
) -> Result<State> {
    run(ctx, h, occupied, settings, guess, term, false)
}

fn run(
    ctx: &Ctx,
    h: Hamiltonian<'_>,
    occupied: [usize; 2],
    s: Settings,
    guess: Option<[&Matrix<C>; 2]>,
    term: Option<&dyn FockContribution<C>>,
    closed: bool,
) -> Result<State> {
    ctx.check_cancelled()?;
    let n = h.overlap.rows();
    if n == 0
        || h.core.rows() != n
        || occupied[0] < occupied[1]
        || occupied[0] > n
        || !h.constant.as_hartree().is_finite()
        || !s.convergence.is_finite()
        || s.convergence <= 0.
        || s.max_iterations == 0
        || !s.linear_dependency_threshold.is_finite()
        || s.linear_dependency_threshold <= 0.
        || !s.damping.is_finite()
        || !(0. ..1.).contains(&s.damping)
    {
        return Err(invalid(
            "invalid complex Hamiltonian, occupation or SCF controls",
        ));
    }
    hermitian::validate(ctx, h.overlap)?;
    hermitian::validate(ctx, h.core)?;
    let metadata = term.map(|t| Metadata {
        name: t.name(),
        exact_exchange: t.exact_exchange(),
    });
    if metadata.is_some_and(|m| {
        m.name.is_empty()
            || !m.exact_exchange.is_finite()
            || !(0. ..=1.).contains(&m.exact_exchange)
    }) {
        return Err(invalid("invalid contribution metadata"));
    }
    ctx.check_cancelled()?;
    ctx.memory().check(workspace_bytes(n, s)?)?;
    let [output, solver, provider, callback] = regions(n, s)?;
    let storage = ctx.child("complex-scf/output").reserve_memory(output)?;
    let work = ctx.child("complex-scf/solver").reserve_memory(solver)?;
    let provider = ctx
        .child("complex-scf/interaction")
        .reserve_memory(provider)?;
    let callback = ctx
        .child("complex-scf/contribution")
        .reserve_memory(callback)?;
    let x = algebra::orthogonalizer(&work, h.overlap, occupied[0], s.linear_dependency_threshold)?;
    let a = algebra::guess(&work, h, &x, guess.map(|c| c[0]))?;
    let b = if closed {
        a.clone()
    } else {
        algebra::guess(&work, h, &x, guess.map(|c| c[1]))?
    };
    iteration::solve(
        iteration::Problem {
            ctx: &work,
            provider: &provider,
            callback: &callback,
            h,
            x: &x,
            occupied,
            settings: s,
            term,
            metadata,
            closed,
        },
        [a, b],
        storage,
    )
}
fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "scf.finite_basis.complex".into(),
        message: message.into(),
    }
}
fn numeric(message: &str) -> QError {
    QError::Numeric {
        operation: "complex finite-basis SCF".into(),
        message: message.into(),
    }
}
