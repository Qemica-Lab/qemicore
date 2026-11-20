//! Selected configuration interaction: a variational wavefunction over the
//! determinants that matter, and second-order perturbation theory for the
//! rest.
//!
//! The Hamiltonian is the one [`crate::casci`] diagonalises, in the same
//! orbitals and the same `(N_α, N_β)` sector, and with every determinant
//! selected this is that calculation. What changes is that the determinant
//! space is grown instead of enumerated, so the dense solver's ceiling of
//! [`crate::casci::MAX_DETERMINANTS`] does not apply.
//!
//! # The variational stage
//!
//! Start from one determinant — the lowest orbitals filled, unless the caller
//! supplies a list — and repeat:
//!
//! 1. diagonalise the Hamiltonian in the current space, for its lowest
//!    state `Ψ = Σ c_i |i⟩` (Davidson, on a stored sparse matrix);
//! 2. add the determinants outside the space that pass the criterion;
//!
//! until a diagonalisation adds none. Two criteria are implemented:
//!
//! - [`Criterion::HeatBath`], the default: `a` is added when
//!   `|H_ai c_i| ≥ ε₁` for at least one selected `i` (Holmes, Tubman and
//!   Umrigar). Double excitations are screened through lists sorted by
//!   `|H_ai|`, which depends only on the four orbitals involved, so only
//!   the excitations that pass are ever generated; every single excitation
//!   is evaluated and tested.
//! - [`Criterion::Perturbative`], the CIPSI ranking (Huron, Malrieu and
//!   Rancurel): `a` is added when its second-order energy contribution
//!   `|⟨a|H|Ψ⟩|² / |E − H_aa|` is at least `ε₁`. This needs the full
//!   coupling of every external determinant at every iteration, the cost of
//!   one perturbative stage each.
//!
//! The spaces are nested, so the variational energy never rises from one
//! iteration to the next, and it is an upper bound to the lowest energy of
//! the sector whenever the starting determinants overlap that state.
//!
//! # The perturbative stage
//!
//! Epstein–Nesbet second order over the determinants `a` left out:
//!
//! ```text
//! E_PT2 = Σ_a ( Σ_i^{(ε₂)} H_ai c_i )² / (E_var − H_aa)
//! ```
//!
//! where the inner sum keeps the terms with `|H_ai c_i| ≥ ε₂`. It is
//! evaluated deterministically and in full. By default every external
//! determinant reached is held in memory at once, up to
//! [`Settings::max_external`], and a calculation that would exceed it is
//! refused, not sampled or truncated. With [`Options::pt2_batch`] the same
//! sum is evaluated in batches of at most that many external determinants,
//! one expansion of the selected space per batch, so its memory is bounded
//! by the setting and not by the size of the external space — and the
//! energy is the same to the bit. With `ε₂ = 0` this is the complete
//! second-order energy of the variational state. [`run`] does not
//! extrapolate `E_var + E_PT2` to `E_PT2 → 0`; [`extrapolate`] fits a
//! ladder of calculations and [`extrapolated`] runs one.
//!
//! With [`Options::pt2_tail`], and only then, the stage is semistochastic
//! (Sharma, Holmes, Jeanmairet, Alavi and Umrigar): the sum is evaluated
//! deterministically at a looser screen and the remainder down to `ε₂` is
//! estimated from seeded samples of the variational wavefunction, with a
//! standard error. See [`Semistochastic`] and [`Tail`].
//!
//! # What is and is not guaranteed
//!
//! Everything is deterministic: determinant lists are sorted, ties are broken
//! by determinant, and every floating-point sum has a fixed order, so the
//! result is bitwise independent of the thread count and of the order in
//! which starting determinants are listed. The one sampled quantity, the
//! tail of a semistochastic second-order energy, is never computed unless
//! asked for; it is a function of its seed as well, and of nothing else —
//! the same seed gives the same bits on any number of threads — and it is
//! reported with that seed, its sample count and its standard error.
//!
//! A selected space is not closed under spin flips, so the state is in
//! general not an eigenfunction of `S²`; `⟨S²⟩` is reported and approaches
//! its exact value as `ε₁ → 0`. With [`Options::spin_closure`] the space is
//! closed instead: whenever a determinant enters — at the start or by
//! selection — every determinant of its spatial configuration enters with
//! it. The projected Hamiltonian then commutes with `S²` and the state
//! found is a spin eigenfunction to the accuracy of the diagonalisation,
//! unless states of different spin are degenerate in the space.
//!
//! The state found is the lowest eigenstate of the selected-space
//! Hamiltonian *that the start overlaps*, with a weight of at least `1e-8`:
//! the eigensolver follows the lowest Ritz vector with that overlap, not the
//! lowest Ritz value. If the ground state of the sector has a spin or
//! spatial symmetry the starting determinants do not contain — a triplet
//! below the singlets, with a closed-shell start — the result is the lowest
//! state of the start's own symmetry. Lower Ritz values the solver happens
//! to meet are reported in [`SciResult::states_below`], but nothing searches
//! for them: a start with open shells of both spins, which overlaps every
//! multiplicity, is how to ask for the lowest state of all.
//!
//! The Hamiltonian is taken as given. Assembling it from three-index
//! factors rather than from the `nbf⁴` array — so that a large basis with a
//! small window never forms a four-index array beyond the active space's —
//! is [`factorized`].
//!
//! No external code or table is incorporated. Holmes, Tubman and Umrigar,
//! J. Chem. Theory Comput. 12, 3674 (2016) is the heat-bath algorithm;
//! Huron, Malrieu and Rancurel, J. Chem. Phys. 58, 5745 (1973) the
//! perturbative selection.

use std::fmt::Write as _;

use qemicore_common::ctx::Ctx;
use qemicore_common::schema::error_term::{Budget, ConfidenceBasis, ErrorTerm, TermKind};
use qemicore_common::{QError, Result};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::linalg;
use qemicore_tensor::workspace::Reservation;

use crate::active::ActiveHamiltonian;
use crate::casci::{self, OneParticleDensity, Sector};

mod closure;
mod external;
mod extrapolate;
pub mod factorized;
mod pt2;
mod slater;
mod sparse;
mod state;
mod strings;

use external::Selected;
use slater::{HeatBath, Integrals};
use sparse::Sparse;

pub use extrapolate::{Extrapolation, Ladder, MAX_RUNGS, extrapolate, extrapolated};
pub use pt2::{MAX_DRAWS, MAX_SAMPLES, Semistochastic, Tail};

/// Largest number of spatial orbitals: a determinant is one 64-bit word, two
/// bits per orbital.
pub const MAX_ORBITALS: usize = 32;

/// Largest selected space [`Settings::max_determinants`] may ask for.
///
/// A row index of the sparse Hamiltonian is 32 bits. The stored matrix will
/// usually have met the memory budget first.
pub const MAX_SELECTED: usize = 1 << 18;

/// Largest dense matrix [`hamiltonian_matrix`] builds.
pub const MAX_DENSE: usize = casci::MAX_DETERMINANTS;

/// Smallest `|E_var − H_aa|`, in Hartree, the perturbative stage divides by.
///
/// An external determinant this close to the variational energy is not a
/// perturbation: its second-order term is unbounded. The stage refuses
/// instead of returning it; a smaller `ε₁` brings such a determinant into
/// the variational space, where it belongs.
pub const MINIMUM_DENOMINATOR: f64 = 1e-8;

/// How a determinant outside the space earns its place in it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Criterion {
    /// `|H_ai c_i| ≥ ε₁` for some selected determinant `i`.
    HeatBath,
    /// `|⟨a|H|Ψ⟩|² / |E − H_aa| ≥ ε₁`.
    Perturbative,
}

/// Settings for a selected-CI calculation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    /// The selection rule.
    pub criterion: Criterion,
    /// `ε₁`, in Hartree: the selection threshold. Zero selects every
    /// connected determinant, which is full CI by a slower road.
    pub epsilon_variational: f64,
    /// `ε₂`, in Hartree: the screen on individual terms `H_ai c_i` of the
    /// perturbative sum, and of the couplings [`Criterion::Perturbative`]
    /// ranks by. Zero keeps every term.
    pub epsilon_perturbative: f64,
    /// Largest selected space. Selection that would pass it is an error.
    pub max_determinants: usize,
    /// Largest number of distinct external determinants held at once by the
    /// perturbative stage. Reaching more is an error.
    pub max_external: usize,
    /// Selection iterations allowed before the space is declared not to
    /// have closed.
    pub max_iterations: u32,
    /// Largest norm of the eigenvector residual `‖HΨ − EΨ‖` in the selected
    /// space, in Hartree.
    pub residual_tolerance: f64,
    /// Products with the Hamiltonian allowed to one diagonalisation.
    pub max_solver_iterations: u32,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            criterion: Criterion::HeatBath,
            epsilon_variational: 1e-4,
            epsilon_perturbative: 1e-8,
            max_determinants: 1 << 16,
            max_external: 1 << 22,
            max_iterations: 40,
            residual_tolerance: 1e-8,
            max_solver_iterations: 400,
        }
    }
}

/// What a calculation may be asked for beyond its [`Settings`]. The default
/// is the calculation [`run`] performs.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Options {
    /// Evaluate the perturbative stage in batches of at most this many
    /// distinct external determinants, so that its memory is bounded by
    /// this number instead of by [`Settings::max_external`], which then does
    /// not limit that stage. Each batch expands the selected space once.
    /// The energy is the unbatched one to the bit. `None` holds every
    /// external determinant at once. The expansions
    /// [`Criterion::Perturbative`] selects by are not batched.
    pub pt2_batch: Option<usize>,
    /// Make the perturbative stage semistochastic: screen its
    /// deterministic sum at the plan's looser `ε_d` and estimate the
    /// remainder down to [`Settings::epsilon_perturbative`] from seeded
    /// samples. `None`, the default, samples nothing. The deterministic
    /// part is batched or not as [`Options::pt2_batch`] says; one sample
    /// may reach at most [`Settings::max_external`] external determinants.
    pub pt2_tail: Option<Semistochastic>,
    /// Close the selected space under spin flips: with every determinant
    /// that starts in the space or is selected into it, add every
    /// determinant of the same spatial occupation — the same doubly and the
    /// same singly occupied orbitals. `⟨S²⟩` of the state is then pure to
    /// the accuracy of the diagonalisation. The space is larger than the
    /// criterion alone would make it, by up to `C(o, o_α)` determinants
    /// for a determinant with `o` open shells, and all of it counts towards
    /// [`Settings::max_determinants`].
    pub spin_closure: bool,
}

#[allow(
    clippy::derivable_impls,
    reason = "each default is written out: the method card pins it to its literal here"
)]
impl Default for Options {
    fn default() -> Self {
        Self {
            pt2_batch: None,
            pt2_tail: None,
            spin_closure: false,
        }
    }
}

/// One selection iteration.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Iteration {
    /// `1` for the starting space, then one per enlargement.
    pub iteration: u32,
    /// Determinants in the space that was diagonalised.
    pub dimension: usize,
    /// Its lowest energy, core energy included.
    pub energy: f64,
    /// Determinants the criterion then added, with those a spin closure
    /// brought along; zero on the last iteration.
    pub added: usize,
    /// Products with the Hamiltonian the diagonalisation took.
    pub solver_iterations: u32,
    /// Its residual norm.
    pub residual_norm: f64,
}

/// What a selected-CI calculation produced.
#[derive(Debug, Clone)]
pub struct SciResult {
    /// Variational energy of the selected space, the supplied core energy
    /// included exactly once. Nuclear repulsion is the caller's to add.
    pub energy_variational: f64,
    /// The Epstein–Nesbet second-order correction; zero when the selected
    /// space is the whole sector. With a sampled tail, the deterministic
    /// part plus the sampled one, and uncertain by [`Tail::standard_error`].
    pub energy_pt2: f64,
    /// `energy_variational + energy_pt2`.
    pub energy_total: f64,
    /// The core energy that was added, as supplied.
    pub core_energy: f64,
    /// Selected determinants, ascending, in the bit convention of
    /// [`crate::casci`]: bit `2p` is orbital `p` with α spin, `2p + 1` with β.
    pub determinants: Vec<u64>,
    /// Their amplitudes in the normalised variational state. The amplitude
    /// of largest magnitude is positive.
    pub coefficients: Vec<f64>,
    /// Determinants in the whole sector.
    pub sector_dimension: u128,
    /// Whether every determinant of the sector was selected.
    pub complete: bool,
    /// Every selection iteration, in order.
    pub history: Vec<Iteration>,
    /// Distinct external determinants the deterministic second-order sum
    /// ran over.
    pub external_determinants: usize,
    /// Smallest `|E_var − H_aa|` among them, or `None` when there were none.
    pub smallest_denominator: Option<f64>,
    /// Batches the deterministic second-order sum was evaluated in: one
    /// unless [`Options::pt2_batch`] divided it, zero when the selected
    /// space is the whole sector.
    pub pt2_batches: usize,
    /// Expansions of the selected space that sum took, those of batches
    /// that proved too large and were divided included.
    pub pt2_passes: usize,
    /// The sampled tail of the second-order energy, with its seed, sample
    /// count and standard error: `None` unless [`Options::pt2_tail`] asked
    /// for one and the selected space left determinants out.
    pub pt2_tail: Option<Tail>,
    /// `⟨S²⟩` of the variational state.
    pub spin_squared: f64,
    /// Its one-particle density by spin.
    pub density: OneParticleDensity,
    /// Occupations of its natural orbitals, between 0 and 2, descending.
    pub natural_occupations: Vec<f64>,
    /// Residual norm of the final diagonalisation.
    pub residual_norm: f64,
    /// Energies, core included, that the final diagonalisation found below
    /// the returned state for vectors the start does not overlap. Each is an
    /// upper bound to a distinct eigenvalue of the selected-space
    /// Hamiltonian, so at least this many of its eigenstates lie lower. Not
    /// a search: empty means none was met, not that none exists.
    pub states_below: Vec<f64>,
    /// Stored off-diagonal Hamiltonian entries, both triangles.
    pub hamiltonian_entries: usize,
    /// Determinants in the space only because [`Options::spin_closure`]
    /// closed it: partners of starting and selected determinants that the
    /// start did not list and the criterion did not select. Zero without
    /// the option.
    pub closure_determinants: usize,
    /// Error budget contribution.
    pub budget: Budget,
}

fn invalid(field: &str, message: String) -> QError {
    QError::InvalidInput {
        field: field.into(),
        message,
    }
}

fn check_options(settings: &Settings, options: &Options) -> Result<()> {
    if options.pt2_batch == Some(0) {
        return Err(invalid(
            "corr.sci.pt2_batch",
            "a batch holds at least one external determinant".into(),
        ));
    }
    if let Some(plan) = &options.pt2_tail {
        pt2::check_plan(plan, settings.epsilon_perturbative)?;
    }
    Ok(())
}

fn check_settings(settings: &Settings) -> Result<()> {
    for (field, value) in [
        ("corr.sci.epsilon_variational", settings.epsilon_variational),
        (
            "corr.sci.epsilon_perturbative",
            settings.epsilon_perturbative,
        ),
    ] {
        if !(value.is_finite() && value >= 0.0) {
            return Err(invalid(
                field,
                format!("a threshold is a finite number, zero or positive; got {value:e}"),
            ));
        }
    }
    if !(settings.residual_tolerance.is_finite() && settings.residual_tolerance > 0.0) {
        return Err(invalid(
            "corr.sci.residual_tolerance",
            format!(
                "must be a positive finite number; got {:e}",
                settings.residual_tolerance
            ),
        ));
    }
    if settings.max_determinants == 0 || settings.max_determinants > MAX_SELECTED {
        return Err(invalid(
            "corr.sci.max_determinants",
            format!(
                "{} determinants requested; between 1 and {MAX_SELECTED} are accepted",
                settings.max_determinants
            ),
        ));
    }
    if settings.max_iterations == 0 || settings.max_solver_iterations == 0 {
        return Err(invalid(
            "corr.sci.max_iterations",
            "at least one selection iteration and one solver iteration are needed".into(),
        ));
    }
    Ok(())
}

fn binomial(n: usize, k: usize) -> u128 {
    let k = k.min(n - k);
    (1..=k).fold(1_u128, |count, i| count * (n - k + i) as u128 / i as u128)
}

/// Shape checks every entry point shares; returns the orbital count.
fn check_sector(h: &ActiveHamiltonian, sector: Sector) -> Result<usize> {
    check_shape(h.one_body.rows(), sector)
}

/// What a reservation of `bytes` charges the budget: nothing below the
/// accounting threshold of [`Reservation`], all of it from there up.
fn charged(bytes: u64) -> u64 {
    if bytes >= qemicore_common::ctx::MemoryBudget::THRESHOLD {
        bytes
    } else {
        0
    }
}

/// Largest storage [`run`] can hold reserved at one time, in bytes, from
/// the shape of the problem and the ceilings of `settings` alone.
///
/// [`run`] admits its storage as it grows, so a calculation is charged for
/// what it selected and not for what it was allowed; this is the bound on
/// that charge, for a plan to price before anything is run. With `D` the
/// smaller of [`Settings::max_determinants`] and the dimension of the
/// sector, and `c` the number of single and double excitations of one
/// determinant, it is the sum of
///
/// - the heat-bath tables, every spin-conserving quadruple of spin orbitals;
/// - the sparse Hamiltonian over `D` determinants with every one of them
///   connected to `min(c, D − 1)` others, both triangles stored at sixteen
///   bytes an entry, plus a diagonal element and a row header each;
/// - the larger of the eigensolver's subspace at `D` — up to 24 basis
///   vectors and their images, with two more of each and one work vector —
///   and the external determinants of one expansion at 64 bytes each: at
///   most `max_determinants − 1` while selecting by heat bath and
///   [`Settings::max_external`] otherwise, and never more than the sector
///   holds outside one determinant or `c · D`.
///
/// The three never coexist with anything else, and the last two not with
/// each other. The string index a matrix build leases — eight bytes a
/// determinant, held only while rows are being added — is covered by the
/// third term: it coexists with neither
/// alternative of it and is smaller than the first. Each term is computed by the function that sizes the
/// corresponding reservation in [`run`], and a term below the mebibyte from
/// which reservations are accounted counts as zero here as it is charged
/// zero there: a calculation that selects its whole ceiling, with every
/// connected pair of determinants coupled, reserves exactly this at its
/// last diagonalisation. The bound is steep — a dense selected-space matrix
/// — and most calculations stay far inside it.
///
/// Not included, because [`run`] does not reserve them: the caller's
/// Hamiltonian, the determinant and amplitude lists (about 40 bytes per
/// selected determinant), and matrices over the orbitals.
///
/// # Errors
/// [`QError::InvalidInput`] for settings [`run`] refuses, no orbitals, a
/// sector that does not fit them, and a byte count beyond 64 bits;
/// [`QError::Unsupported`] above [`MAX_ORBITALS`].
pub fn workspace_bytes(orbitals: usize, sector: Sector, settings: &Settings) -> Result<u64> {
    workspace_bytes_with(orbitals, sector, settings, &Options::default())
}

/// [`workspace_bytes`] for [`run_with`] under `options`: with
/// [`Options::pt2_batch`] the perturbative stage holds at most that many
/// external determinants in place of [`Settings::max_external`], and with
/// [`Options::pt2_tail`] the map of one sample — 160 bytes for each of up
/// to [`Settings::max_external`] external determinants — is a fourth
/// alternative of the third term.
///
/// # Errors
/// As [`workspace_bytes`], and [`QError::InvalidInput`] for options
/// [`run_with`] refuses.
pub fn workspace_bytes_with(
    orbitals: usize,
    sector: Sector,
    settings: &Settings,
    options: &Options,
) -> Result<u64> {
    check_settings(settings)?;
    check_options(settings, options)?;
    let n = check_shape(orbitals, sector)?;
    let overflow = || invalid("corr.sci", "workspace byte count overflow".into());
    let sector_dimension = binomial(n, sector.alpha) * binomial(n, sector.beta);
    let per_determinant = external::connections_bound(n, sector.alpha, sector.beta);
    let selected = (settings.max_determinants as u128).min(sector_dimension);
    let narrow = |bytes: Option<u128>| -> Result<u64> {
        bytes
            .and_then(|bytes| u64::try_from(bytes).ok())
            .ok_or_else(overflow)
    };

    let tables = charged(HeatBath::bytes_bound(n));
    // Entries of both triangles are `selected · min(c, selected − 1)`, an
    // even number: half of it is the lower triangle.
    let lower = selected
        .checked_mul(per_determinant.min(selected - 1))
        .ok_or_else(overflow)?
        / 2;
    let matrix = narrow(sparse::stored_bytes(selected, lower))?;
    let solver = charged(narrow(sparse::subspace_bytes(selected))?);
    // The sector outside the smallest space, and what the largest reaches.
    let reach =
        (sector_dimension - 1).min(per_determinant.checked_mul(selected).ok_or_else(overflow)?);
    let selecting = match settings.criterion {
        Criterion::HeatBath => settings.max_determinants - 1,
        Criterion::Perturbative => settings.max_external,
    };
    let perturbing = options.pt2_batch.unwrap_or(settings.max_external);
    let external =
        charged(external::lease_bytes(selecting.max(perturbing), reach).ok_or_else(overflow)?);
    let sample = if options.pt2_tail.is_some() {
        charged(pt2::sample_bytes(settings.max_external, reach).ok_or_else(overflow)?)
    } else {
        0
    };
    tables
        .checked_add(matrix)
        .and_then(|bytes| bytes.checked_add(solver.max(external).max(sample)))
        .ok_or_else(overflow)
}

/// The orbital count and the sector as every entry point requires them.
fn check_shape(n: usize, sector: Sector) -> Result<usize> {
    if n == 0 {
        return Err(invalid(
            "corr.sci",
            "the Hamiltonian has no orbitals".into(),
        ));
    }
    if n > MAX_ORBITALS {
        return Err(QError::Unsupported {
            what: format!(
                "selected CI over {n} orbitals; a determinant is one 64-bit word and holds at \
                 most {MAX_ORBITALS}"
            ),
            hint: None,
        });
    }
    if sector.alpha > n || sector.beta > n {
        return Err(invalid(
            "corr.sci.sector",
            format!(
                "({}, {}) electrons do not fit {n} orbitals",
                sector.alpha, sector.beta
            ),
        ));
    }
    Ok(n)
}

/// Whether `state` is a determinant of `sector` over `n` orbitals.
fn in_sector(state: u64, n: usize, sector: Sector) -> bool {
    let alpha_mask = 0x5555_5555_5555_5555_u64;
    (n == 32 || state >> (2 * n) == 0)
        && (state & alpha_mask).count_ones() as usize == sector.alpha
        && (state & !alpha_mask).count_ones() as usize == sector.beta
}

/// The determinant with the lowest-index orbitals of each spin filled.
fn aufbau(sector: Sector) -> u64 {
    let mut state = 0_u64;
    for p in 0..sector.alpha {
        state |= 1 << (2 * p);
    }
    for p in 0..sector.beta {
        state |= 1 << (2 * p + 1);
    }
    state
}

/// The dense Hamiltonian matrix over a list of determinants, by the
/// Slater–Condon rules.
///
/// `matrix[i, j] = ⟨determinants[i]|H|determinants[j]⟩`, without the core
/// energy. The list may be any determinants of one sector, in any order.
/// Each element is evaluated once, with the later determinant as the bra,
/// and written to both triangles, so the matrix is symmetric to the bit.
///
/// # Errors
/// [`QError::InvalidInput`] for a Hamiltonian [`crate::casci::run`] would
/// refuse, a determinant outside the sector or a repeated one;
/// [`QError::Unsupported`] above [`MAX_ORBITALS`] orbitals or [`MAX_DENSE`]
/// determinants; memory admission and cancellation.
pub fn hamiltonian_matrix(
    ctx: &Ctx,
    h: &ActiveHamiltonian,
    sector: Sector,
    determinants: &[u64],
) -> Result<Matrix<f64>> {
    ctx.check_cancelled()?;
    let n = check_sector(h, sector)?;
    casci::validate(ctx, h)?;
    let d = determinants.len();
    if d > MAX_DENSE {
        return Err(QError::Unsupported {
            what: format!("a dense matrix over {d} determinants; at most {MAX_DENSE}"),
            hint: None,
        });
    }
    let mut seen = determinants.to_vec();
    seen.sort_unstable();
    if determinants
        .iter()
        .any(|&state| !in_sector(state, n, sector))
        || seen.windows(2).any(|pair| pair[0] == pair[1])
    {
        return Err(invalid(
            "corr.sci.determinants",
            "a determinant is outside the declared sector or listed twice".into(),
        ));
    }
    let integrals = Integrals::new(h);
    let mut matrix = Matrix::zeros_budgeted(ctx, d, d)?;
    for (j, &ket) in determinants.iter().enumerate() {
        ctx.check_cancelled()?;
        for (i, &bra) in determinants.iter().enumerate().skip(j) {
            let value = integrals.element(bra, ket);
            matrix.set(i, j, value);
            matrix.set(j, i, value);
        }
    }
    Ok(matrix)
}

/// `⟨Ψ|S²|Ψ⟩` of a wavefunction given as determinants and amplitudes.
///
/// The determinants need not be a complete sector; one that is missing has
/// amplitude zero. The amplitudes are used as given, without normalisation.
///
/// # Errors
/// [`QError::InvalidInput`] when the two lists differ in length, the
/// determinants are not strictly ascending or do not share one `(N_α, N_β)`
/// over `orbitals`, or an amplitude is not finite; [`QError::Unsupported`]
/// above [`MAX_ORBITALS`]; cancellation.
pub fn spin_squared(
    ctx: &Ctx,
    orbitals: usize,
    determinants: &[u64],
    coefficients: &[f64],
) -> Result<f64> {
    check_wavefunction(orbitals, determinants, coefficients)?;
    state::spin_squared(ctx, orbitals, determinants, coefficients)
}

/// What every expectation value of a listed wavefunction requires of it.
fn check_wavefunction(orbitals: usize, determinants: &[u64], coefficients: &[f64]) -> Result<()> {
    if orbitals > MAX_ORBITALS {
        return Err(QError::Unsupported {
            what: format!("{orbitals} orbitals; a determinant holds at most {MAX_ORBITALS}"),
            hint: None,
        });
    }
    let alpha_mask = 0x5555_5555_5555_5555_u64;
    let sector = determinants
        .first()
        .map_or(Sector { alpha: 0, beta: 0 }, |&state| Sector {
            alpha: (state & alpha_mask).count_ones() as usize,
            beta: (state & !alpha_mask).count_ones() as usize,
        });
    if determinants.len() != coefficients.len()
        || !determinants.windows(2).all(|pair| pair[0] < pair[1])
        || determinants
            .iter()
            .any(|&state| !in_sector(state, orbitals, sector))
        || coefficients.iter().any(|value| !value.is_finite())
    {
        return Err(invalid(
            "corr.sci.determinants",
            "determinants must be ascending, of one sector, with one finite amplitude each".into(),
        ));
    }
    Ok(())
}

/// The one-particle density by spin of a wavefunction given as determinants
/// and amplitudes, `D[p,q] = ⟨Ψ|a†_qσ a_pσ|Ψ⟩`, in the convention of
/// [`crate::casci::one_particle_density`].
///
/// As [`spin_squared`], the determinants need not be a complete sector and
/// the amplitudes are used as given. For the state [`run`] returns this is
/// [`SciResult::density`].
///
/// # Errors
/// As [`spin_squared`].
pub fn one_particle_density(
    ctx: &Ctx,
    orbitals: usize,
    determinants: &[u64],
    coefficients: &[f64],
) -> Result<OneParticleDensity> {
    check_wavefunction(orbitals, determinants, coefficients)?;
    state::density(ctx, orbitals, determinants, coefficients)
}

/// The spin-summed two-particle density of a wavefunction given as
/// determinants and amplitudes: flat `m⁴`, indexed
/// `((t·m + u)·m + v)·m + w`, with
/// `Γ[t,u,v,w] = Σ_στ ⟨Ψ|a†_tσ a†_vτ a_wτ a_uσ|Ψ⟩` — the tensor and the
/// convention of [`crate::casscf::two_particle_density`], to which this is
/// equal when the list is a whole sector.
///
/// With the spin-summed one-particle density `D` of
/// [`one_particle_density`], `Σ h_tu D_tu + ½ Σ (tu|vw) Γ_tuvw` is the
/// expectation value of the Hamiltonian in the listed state: for the state
/// [`run`] or [`diagonalise_space`] returns, its variational energy without
/// the core energy. These two densities are what an orbital optimisation
/// on a selected wavefunction reads; `E_PT2` has no part in them.
///
/// The determinants need not be a complete sector — one that is missing has
/// amplitude zero — and the amplitudes are used as given, without
/// normalisation. The cost is `D · N² · m²` ladder applications for `D`
/// determinants of `N` electrons, each followed by a search of the list,
/// on one thread; the result does not depend on the thread count.
///
/// # Errors
/// As [`spin_squared`]; [`QError::Numeric`] if the density is not finite.
pub fn two_particle_density(
    ctx: &Ctx,
    orbitals: usize,
    determinants: &[u64],
    coefficients: &[f64],
) -> Result<Vec<f64>> {
    check_wavefunction(orbitals, determinants, coefficients)?;
    state::two_particle_density(ctx, orbitals, determinants, coefficients)
}

/// The starting determinants, validated, ascending and without repeats.
fn starting_space(n: usize, sector: Sector, start: &[u64], limit: usize) -> Result<Vec<u64>> {
    if start.is_empty() {
        return Ok(vec![aufbau(sector)]);
    }
    if let Some(&bad) = start.iter().find(|&&state| !in_sector(state, n, sector)) {
        return Err(invalid(
            "corr.sci.start",
            format!(
                "starting determinant {bad:#b} is not in the ({}, {}) sector of {n} orbitals",
                sector.alpha, sector.beta
            ),
        ));
    }
    let mut states = start.to_vec();
    states.sort_unstable();
    states.dedup();
    if states.len() > limit {
        return Err(invalid(
            "corr.sci.start",
            format!(
                "{} starting determinants exceed corr.sci.max_determinants = {limit}",
                states.len()
            ),
        ));
    }
    Ok(states)
}

/// The history as it is written into an error message.
fn render(history: &[Iteration]) -> String {
    let mut out = String::from(" iteration, dimension, energy, added:");
    for step in history {
        // Writing to a String cannot fail.
        let _ = write!(
            out,
            " [{} {} {:.12} {}]",
            step.iteration, step.dimension, step.energy, step.added
        );
    }
    out
}

/// Selected CI for the lowest state of `sector` in the orbitals of `h`
/// that the starting determinants overlap.
///
/// `start` lists the determinants the space begins with, in any order; empty
/// means the single determinant with the lowest-index orbitals of each spin
/// filled — the Hartree–Fock determinant when the orbitals are canonical and
/// ordered by energy, and merely a determinant otherwise. The first
/// diagonalisation is started from the starting determinant of lowest
/// energy and every later one from the state before it, so "the state the
/// start overlaps" is the one that determinant has weight in.
///
/// # Errors
/// Returns [`QError::InvalidInput`] for a Hamiltonian
/// [`crate::casci::run`] would refuse (shape, finiteness, symmetry), an
/// impossible sector, a starting determinant outside the sector, and
/// settings out of range; [`QError::Unsupported`] above [`MAX_ORBITALS`],
/// when selection would pass [`Settings::max_determinants`], and when the
/// perturbative stage reaches more than [`Settings::max_external`]
/// determinants; [`QError::MemoryExceeded`] when the sparse Hamiltonian, the
/// solver's subspace or the external determinants do not fit the budget;
/// [`QError::Numeric`] when the space has not closed after
/// `max_iterations` — the message carries the history — when a
/// diagonalisation does not converge, and when an external determinant lies
/// within [`MINIMUM_DENOMINATOR`] of the variational energy; and
/// [`QError::Cancelled`] on cancellation.
pub fn run(
    ctx: &Ctx,
    h: &ActiveHamiltonian,
    sector: Sector,
    start: &[u64],
    settings: &Settings,
) -> Result<SciResult> {
    run_with(ctx, h, sector, start, settings, &Options::default())
}

/// [`run`] with [`Options`]: the same calculation, with the choices `run`
/// makes by default open to the caller.
///
/// # Errors
/// As [`run`].
pub fn run_with(
    ctx: &Ctx,
    h: &ActiveHamiltonian,
    sector: Sector,
    start: &[u64],
    settings: &Settings,
    options: &Options,
) -> Result<SciResult> {
    stages(ctx, h, sector, start, settings, options, true)
}

/// The variational stage of [`run_with`] alone: the selected space and its
/// lowest state, with the perturbative stage left out and reported as zero.
///
/// What an orbital optimisation on a selected wavefunction re-selects with
/// ([`crate::casscf::run_selected`]): the determinants, the amplitudes and
/// the variational energy are those of [`run_with`] to the bit, and nothing
/// of [`SciResult`] that describes the second-order energy means anything.
///
/// # Errors
/// As [`run_with`], without those of its perturbative stage.
pub(crate) fn select(
    ctx: &Ctx,
    h: &ActiveHamiltonian,
    sector: Sector,
    start: &[u64],
    settings: &Settings,
    options: &Options,
) -> Result<SciResult> {
    stages(ctx, h, sector, start, settings, options, false)
}

/// [`run_with`]: the variational stage, then — when `perturb` — the
/// perturbative one.
#[allow(
    clippy::too_many_lines,
    reason = "the selection loop and the stages after it share the growing space and read in order"
)]
fn stages(
    ctx: &Ctx,
    h: &ActiveHamiltonian,
    sector: Sector,
    start: &[u64],
    settings: &Settings,
    options: &Options,
    perturb: bool,
) -> Result<SciResult> {
    let ctx = ctx.child("corr/sci");
    ctx.check_cancelled()?;
    check_settings(settings)?;
    check_options(settings, options)?;
    let n = check_sector(h, sector)?;
    casci::validate(&ctx, h)?;
    let sector_dimension = binomial(n, sector.alpha) * binomial(n, sector.beta);
    let per_determinant = external::connections_bound(n, sector.alpha, sector.beta);

    let _tables = Reservation::new(&ctx, HeatBath::bytes_bound(n))?;
    let integrals = Integrals::new(h);
    let bath = HeatBath::new(&ctx, &integrals)?;

    let mut states = starting_space(n, sector, start, settings.max_determinants)?;
    let mut closure_determinants = 0;
    if options.spin_closure {
        let listed = states.len();
        states = closure::closed(&states, settings.max_determinants).ok_or_else(|| {
            invalid(
                "corr.sci.start",
                format!(
                    "the starting determinants closed under spin flips exceed \
                     corr.sci.max_determinants = {}",
                    settings.max_determinants
                ),
            )
        })?;
        closure_determinants += states.len() - listed;
    }
    let mut sorted = states.clone();
    let mut matrix = Sparse::new(&ctx);
    matrix.extend(&integrals, &states)?;
    // The first guess: the starting determinant of lowest energy, the
    // earliest of equals.
    let mut coefficients = vec![0.0; states.len()];
    let mut lowest = 0;
    for (i, value) in matrix.diagonal.iter().enumerate() {
        if *value < matrix.diagonal[lowest] {
            lowest = i;
        }
    }
    coefficients[lowest] = 1.0;

    let mut history: Vec<Iteration> = Vec::new();
    let mut iteration = 0_u32;
    let (active_energy, residual_norm, below) = loop {
        ctx.check_cancelled()?;
        iteration += 1;
        let pair = sparse::lowest(
            &ctx,
            &matrix,
            &coefficients,
            settings.residual_tolerance,
            settings.max_solver_iterations,
        )?;
        coefficients = pair.vector;
        let outside = sector_dimension - states.len() as u128;
        let selected = Selected {
            states: &states,
            sorted: &sorted,
            coefficients: &coefficients,
        };
        let room = settings.max_determinants - states.len();
        let additions: Vec<u64> = if outside == 0 {
            Vec::new()
        } else {
            match settings.criterion {
                Criterion::HeatBath => external::couplings(
                    &ctx,
                    &integrals,
                    &bath,
                    &selected,
                    settings.epsilon_variational,
                    room,
                    "corr.sci.max_determinants",
                    outside.min(per_determinant * states.len() as u128),
                )?
                .into_iter()
                .map(|(state, _)| state)
                .collect(),
                Criterion::Perturbative => external::couplings(
                    &ctx,
                    &integrals,
                    &bath,
                    &selected,
                    settings.epsilon_perturbative,
                    settings.max_external,
                    "corr.sci.max_external",
                    outside.min(per_determinant * states.len() as u128),
                )?
                .into_iter()
                .filter(|&(state, coupling)| {
                    let gap = (pair.value - integrals.diagonal(state)).abs();
                    coupling != 0.0 && coupling * coupling >= settings.epsilon_variational * gap
                })
                .map(|(state, _)| state)
                .collect(),
            }
        };
        // The space is closed, so no partner of an addition is in it.
        let additions = if options.spin_closure && !additions.is_empty() {
            let selected = additions.len();
            let closed = closure::closed(&additions, room).ok_or_else(|| QError::Unsupported {
                what: format!(
                    "a selected space closed under spin flips of more than {} determinants, \
                     the value of corr.sci.max_determinants",
                    settings.max_determinants
                ),
                hint: Some("raise the selection threshold or the ceiling".into()),
            })?;
            closure_determinants += closed.len() - selected;
            closed
        } else {
            additions
        };
        let energy = pair.value + h.core_energy;
        history.push(Iteration {
            iteration,
            dimension: states.len(),
            energy,
            added: additions.len(),
            solver_iterations: pair.iterations,
            residual_norm: pair.residual_norm,
        });
        ctx.progress(Some(u64::from(iteration)), Some(energy), None);
        if additions.is_empty() {
            break (pair.value, pair.residual_norm, pair.below);
        }
        if additions.len() > room {
            return Err(QError::Unsupported {
                what: format!(
                    "a selected space of {} determinants; corr.sci.max_determinants is {}",
                    states.len() + additions.len(),
                    settings.max_determinants
                ),
                hint: Some("raise the selection threshold or the ceiling".into()),
            });
        }
        if iteration == settings.max_iterations {
            return Err(QError::Numeric {
                operation: "sci".into(),
                message: format!(
                    "the selected space was still growing after {} iterations at {};{}",
                    settings.max_iterations,
                    ctx.scope(),
                    render(&history)
                ),
            });
        }
        // `additions` is ascending and disjoint from the space.
        states.extend_from_slice(&additions);
        sorted.extend_from_slice(&additions);
        sorted.sort_unstable();
        matrix.extend(&integrals, &states)?;
        coefficients.resize(states.len(), 0.0);
    };

    // The perturbative stage over what was left out.
    let outside = sector_dimension - states.len() as u128;
    let mut energy_pt2 = 0.0;
    let mut smallest_denominator = None;
    let mut external_determinants = 0;
    let (mut pt2_batches, mut pt2_passes) = (0, 0);
    let mut pt2_tail = None;
    if outside > 0 && perturb {
        let stage = pt2::Stage {
            ctx: &ctx,
            integrals: &integrals,
            bath: &bath,
            selected: Selected {
                states: &states,
                sorted: &sorted,
                coefficients: &coefficients,
            },
            energy: active_energy,
            bound: outside.min(per_determinant * states.len() as u128),
            orbitals: n,
        };
        // The whole sum at ε₂ — or, with a tail to sample, at its ε_d.
        let screen = options
            .pt2_tail
            .map_or(settings.epsilon_perturbative, |plan| {
                plan.epsilon_deterministic
            });
        let sum = pt2::deterministic(&stage, screen, settings.max_external, options.pt2_batch)?;
        energy_pt2 = sum.energy;
        if let Some(plan) = &options.pt2_tail {
            let mut tail = pt2::tail(
                &stage,
                settings.epsilon_perturbative,
                plan,
                settings.max_external,
            )?;
            tail.deterministic = sum.energy;
            energy_pt2 = tail.deterministic + tail.correction;
            pt2_tail = Some(tail);
        }
        external_determinants = sum.external;
        smallest_denominator = sum.smallest;
        (pt2_batches, pt2_passes) = (sum.batches, sum.passes);
    }
    let hamiltonian_entries = matrix.entries();
    drop(matrix);

    let Finished {
        determinants,
        amplitudes,
        spin_squared,
        density,
        natural_occupations,
    } = finish(&ctx, n, &states, &coefficients)?;

    let energy_variational = active_energy + h.core_energy;
    let energy_total = energy_variational + energy_pt2;
    if !(energy_total.is_finite() && spin_squared.is_finite()) {
        return Err(QError::Numeric {
            operation: "sci".into(),
            message: "a selected-CI energy is not finite".into(),
        });
    }
    let complete = outside == 0;
    let mut budget = Budget::new();
    budget.push(ErrorTerm {
        kind: TermKind::Method,
        minus: energy_pt2.abs(),
        plus: energy_pt2.abs(),
        basis: ConfidenceBasis::Heuristic,
        coverage: None,
        calibration: None,
        source: Some(if complete {
            "every determinant of the sector is selected: exact in these orbitals".into()
        } else {
            "selected CI: the magnitude of the second-order correction stands for the error \
             of E_var + E_PT2 against full CI in these orbitals, uncalibrated"
                .into()
        }),
    });
    if let Some(tail) = &pt2_tail {
        budget.push(ErrorTerm {
            kind: TermKind::Numeric,
            minus: tail.standard_error,
            plus: tail.standard_error,
            basis: ConfidenceBasis::Heuristic,
            coverage: None,
            calibration: None,
            source: Some(format!(
                "semistochastic second-order energy: one standard error of the sampled tail \
                 over {} samples of {} determinants, seed {}",
                tail.samples, tail.draws, tail.seed
            )),
        });
    }
    Ok(SciResult {
        energy_variational,
        energy_pt2,
        energy_total,
        core_energy: h.core_energy,
        determinants,
        coefficients: amplitudes,
        sector_dimension,
        complete,
        history,
        external_determinants,
        smallest_denominator,
        pt2_batches,
        pt2_passes,
        pt2_tail,
        spin_squared,
        density,
        natural_occupations,
        residual_norm,
        states_below: below.iter().map(|value| value + h.core_energy).collect(),
        hamiltonian_entries,
        closure_determinants,
        budget,
    })
}

/// A variational state as every entry point returns it.
struct Finished {
    determinants: Vec<u64>,
    amplitudes: Vec<f64>,
    spin_squared: f64,
    density: OneParticleDensity,
    natural_occupations: Vec<f64>,
}

/// The state over `states` with amplitudes `coefficients`, ascending, its
/// largest amplitude positive, with `⟨S²⟩`, the density and the natural
/// occupations.
fn finish(ctx: &Ctx, n: usize, states: &[u64], coefficients: &[f64]) -> Result<Finished> {
    let mut order: Vec<usize> = (0..states.len()).collect();
    order.sort_unstable_by_key(|&i| states[i]);
    let determinants: Vec<u64> = order.iter().map(|&i| states[i]).collect();
    let mut amplitudes: Vec<f64> = order.iter().map(|&i| coefficients[i]).collect();
    let mut pivot = 0;
    for (i, value) in amplitudes.iter().enumerate() {
        if value.abs() > amplitudes[pivot].abs() {
            pivot = i;
        }
    }
    if amplitudes[pivot] < 0.0 {
        for value in &mut amplitudes {
            *value = -*value;
        }
    }

    let spin_squared = state::spin_squared(ctx, n, &determinants, &amplitudes)?;
    let density = state::density(ctx, n, &determinants, &amplitudes)?;
    let mut summed = Matrix::square(n);
    for p in 0..n {
        for q in 0..n {
            let value = 0.5 * (density.alpha.get(p, q) + density.beta.get(p, q))
                + 0.5 * (density.alpha.get(q, p) + density.beta.get(q, p));
            summed.set(p, q, value);
        }
    }
    let natural_occupations: Vec<f64> = linalg::eigh(ctx, &summed)?.0.into_iter().rev().collect();
    Ok(Finished {
        determinants,
        amplitudes,
        spin_squared,
        density,
        natural_occupations,
    })
}

/// Settings for [`diagonalise_space`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpaceSettings {
    /// Largest space accepted; a longer list is refused, not truncated.
    pub max_determinants: usize,
    /// Largest norm of the eigenvector residual `‖HΨ − EΨ‖`, in Hartree.
    pub residual_tolerance: f64,
    /// Products with the Hamiltonian allowed to the diagonalisation.
    pub max_solver_iterations: u32,
}

impl Default for SpaceSettings {
    fn default() -> Self {
        let settings = Settings::default();
        Self {
            max_determinants: settings.max_determinants,
            residual_tolerance: settings.residual_tolerance,
            max_solver_iterations: settings.max_solver_iterations,
        }
    }
}

/// The lowest state of the Hamiltonian in a fixed space of determinants.
#[derive(Debug, Clone)]
pub struct SpaceResult {
    /// Its energy, the supplied core energy included once: the lowest
    /// eigenvalue of the Hamiltonian projected on the space that the start
    /// overlaps, and so an upper bound to the lowest energy of the sector.
    pub energy: f64,
    /// The core energy that was added, as supplied.
    pub core_energy: f64,
    /// The space, ascending and without repeats, in the bit convention of
    /// [`crate::casci`].
    pub determinants: Vec<u64>,
    /// The amplitudes, normalised, the largest of them positive.
    pub coefficients: Vec<f64>,
    /// Determinants in the whole sector.
    pub sector_dimension: u128,
    /// `⟨S²⟩` of the state.
    pub spin_squared: f64,
    /// Its one-particle density by spin.
    pub density: OneParticleDensity,
    /// Occupations of its natural orbitals, between 0 and 2, descending.
    pub natural_occupations: Vec<f64>,
    /// Residual norm of the diagonalisation.
    pub residual_norm: f64,
    /// Products with the Hamiltonian it took.
    pub solver_iterations: u32,
    /// Energies, core included, found below the returned state for vectors
    /// the start does not overlap, as [`SciResult::states_below`].
    pub states_below: Vec<f64>,
    /// Stored off-diagonal Hamiltonian entries, both triangles.
    pub hamiltonian_entries: usize,
}

/// Diagonalise the Hamiltonian in exactly the determinants given: no
/// selection and no perturbative stage.
///
/// This is the variational stage of [`run`] stopped after its first
/// diagonalisation, on a space the caller chose — the step a sample-based
/// method needs once its samples have fixed the determinants. The matrix,
/// the eigensolver and the guess (the determinant of lowest diagonal
/// element, the earliest of equals) are those of [`run`], so the energy is
/// the one [`run`] reports for the same start when its criterion adds
/// nothing.
///
/// # Errors
/// [`QError::InvalidInput`] for a Hamiltonian [`crate::casci::run`] would
/// refuse, an empty list, a determinant outside the sector, more than
/// [`SpaceSettings::max_determinants`] distinct determinants or settings
/// out of range; [`QError::Unsupported`] above [`MAX_ORBITALS`];
/// [`QError::Numeric`] when the eigensolver does not converge; memory
/// admission and cancellation.
pub fn diagonalise_space(
    ctx: &Ctx,
    h: &ActiveHamiltonian,
    sector: Sector,
    determinants: &[u64],
    settings: &SpaceSettings,
) -> Result<SpaceResult> {
    let ctx = ctx.child("corr/sci/space");
    ctx.check_cancelled()?;
    check_settings(&Settings {
        max_determinants: settings.max_determinants,
        residual_tolerance: settings.residual_tolerance,
        max_solver_iterations: settings.max_solver_iterations,
        ..Settings::default()
    })?;
    if determinants.is_empty() {
        return Err(invalid(
            "corr.sci.determinants",
            "a space of no determinants has no state".into(),
        ));
    }
    let n = check_sector(h, sector)?;
    casci::validate(&ctx, h)?;
    let sector_dimension = binomial(n, sector.alpha) * binomial(n, sector.beta);
    let states = starting_space(n, sector, determinants, settings.max_determinants)?;
    let integrals = Integrals::new(h);
    let mut matrix = Sparse::new(&ctx);
    matrix.extend(&integrals, &states)?;
    let mut guess = vec![0.0; states.len()];
    let mut lowest = 0;
    for (i, value) in matrix.diagonal.iter().enumerate() {
        if *value < matrix.diagonal[lowest] {
            lowest = i;
        }
    }
    guess[lowest] = 1.0;
    let pair = sparse::lowest(
        &ctx,
        &matrix,
        &guess,
        settings.residual_tolerance,
        settings.max_solver_iterations,
    )?;
    let hamiltonian_entries = matrix.entries();
    drop(matrix);
    let Finished {
        determinants,
        amplitudes,
        spin_squared,
        density,
        natural_occupations,
    } = finish(&ctx, n, &states, &pair.vector)?;
    let energy = pair.value + h.core_energy;
    if !(energy.is_finite() && spin_squared.is_finite()) {
        return Err(QError::Numeric {
            operation: "sci/space".into(),
            message: "the energy of the space is not finite".into(),
        });
    }
    Ok(SpaceResult {
        energy,
        core_energy: h.core_energy,
        determinants,
        coefficients: amplitudes,
        sector_dimension,
        spin_squared,
        density,
        natural_occupations,
        residual_norm: pair.residual_norm,
        solver_iterations: pair.iterations,
        states_below: pair
            .below
            .iter()
            .map(|value| value + h.core_energy)
            .collect(),
        hamiltonian_entries,
    })
}
