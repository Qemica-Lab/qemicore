//! Sample-based quantum diagonalisation: the ground energy of a molecular
//! Hamiltonian in the space of determinants that measurements of a state
//! return.
//!
//! # The method
//!
//! A state prepared on the quantum computer is measured in the
//! computational basis. Under the Jordan–Wigner mapping of this workspace
//! every outcome is a determinant: bit `2p` is spatial orbital `p` with α
//! spin, bit `2p + 1` with β spin, which is also the bit convention of
//! `qemicore_corr::casci`. The Hamiltonian is then diagonalised classically
//! in a space built from those determinants (Kanno et al. 2023; Robledo-Moreno
//! et al. 2025):
//!
//! 1. **Postselection.** In the first round, outcomes with the wrong number
//!    of α or β electrons are discarded.
//! 2. **Configuration recovery.** In every later round, an outcome with the
//!    wrong count in a spin is repaired instead: with `n_pσ` the average
//!    occupation of spin orbital `pσ` in the previous round's states and
//!    `h_σ = N_σ / n` the filling, surplus electrons are removed from
//!    occupied orbitals drawn with weight `w(1 − n_pσ; 1 − h_σ)` and missing
//!    ones added to empty orbitals drawn with weight `w(n_pσ; h_σ)`, without
//!    replacement, where
//!
//!    ```text
//!    w(y; h) = δ·y/h                      for y < h
//!            = δ + (1 − δ)(y − h)/(1 − h)  otherwise,   δ = 0.01.
//!    ```
//!
//!    An orbital whose average occupation contradicts the outcome's bit is
//!    the likely site of the error. Outcomes that already have the right
//!    counts are kept as they are. Distinct outcomes that recover to the
//!    same determinant pool their counts.
//! 3. **Subsampling.** Each of `batches` batches draws up to
//!    `samples_per_batch` distinct determinants without replacement, with
//!    probability proportional to their counts (the exponential keys of
//!    Efraimidis and Spirakis); when fewer are distinct, every batch holds
//!    them all.
//! 4. **The space.** A batch's distinct α strings `A` and β strings `B` give
//!    the product space `A × B` — every pairing, not only the pairs that were
//!    measured — so the space is closed under the exchange of the two spin
//!    strings of any pair. With spin symmetrisation (`N_α = N_β` only) both
//!    are replaced by `A ∪ B`, which closes it under the spin flip as well
//!    and keeps a singlet's spin partners in the space. The Hamiltonian is
//!    diagonalised there by `qemicore_corr::sci::diagonalise_space`.
//!
//! The occupations every later round recovers with are the spin-resolved
//! diagonals of the one-particle density, averaged over the batches of the
//! round.
//!
//! # What the energy is
//!
//! Each batch's energy is the lowest eigenvalue (that its guess overlaps) of
//! the Hamiltonian projected on a set of determinants, and so a variational
//! upper bound to the lowest energy of the sector. The reported energy is
//! the lowest over every batch of every round. Nothing bounds it from
//! above: how far it lies from the ground energy depends on how much of the
//! ground state's weight the sampled space holds, which the samples
//! themselves do not tell. The result is labelled heuristic and states no
//! error; when the sampled space is the whole sector it is full CI.
//!
//! # Determinism
//!
//! Every random draw comes from a stream derived from the seed, the round
//! and the outcome or batch it serves, and every list is sorted before it
//! is used, so the result does not depend on the order of the counts or on
//! the thread count.
//!
//! # Beyond the published loop
//!
//! Three additions are opt-in and leave [`run`] bit for bit what it was:
//!
//! - [`Selection::Determinants`] ([`run_with`]) diagonalises in exactly the
//!   determinants a batch drew — with their spin-flipped partners under spin
//!   symmetrisation — instead of in the product of their strings;
//! - [`sample_time_evolution`] draws the samples from `exp(−i k Δt H)` of a
//!   reference, `k = 0 … d − 1`, evolved in the particle-number sector by
//!   [`crate::sector`]: the sampler of sample-based Krylov diagonalisation;
//! - [`import_counts`] reads counts produced elsewhere from a documented
//!   JSON format.
//!
//! [`diagnose`] says what a set of samples was worth: how many distinct
//! determinants it holds and how fast new ones were still arriving, the
//! energy against the dimension of the space, the energy a classical
//! selection reaches at the same dimension, the weight of a reference state
//! the samples cover, and whether the distribution was produced classically.
//!
//! No external code is incorporated: the recovery weights are written from
//! the description of Robledo-Moreno et al.; qiskit-addon-sqd was consulted
//! only as a cross-check of the product-space energy on fixed samples.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_corr::active::ActiveHamiltonian;
use qemicore_corr::casci::Sector;
use qemicore_corr::sci::{self, SpaceResult, SpaceSettings};
use qemicore_sim::rng::SplitMix64;

use crate::measure::{self, derive_seed};
use crate::solver::{Assurance, Cost, Overlap, Solution};

mod diagnostics;
mod import;
mod time_evolution;

pub use diagnostics::{
    Classical, ClassicalComparison, Coverage, DiagnosticOptions, Diagnostics, Discovery, Origin,
    Reference, Rung, diagnose,
};
pub use import::{BitOrder, COUNTS_SCHEMA, Imported, SpinOrbitals, import_counts};
pub use time_evolution::{
    DEFAULT_KRYLOV_DIMENSION, KrylovOptions, KrylovSamples, KrylovState, MAX_KRYLOV_DIMENSION,
    Start, sample_time_evolution,
};

/// Largest number of spatial orbitals: a determinant is one 64-bit word.
pub const MAX_ORBITALS: usize = sci::MAX_ORBITALS;

/// Largest number of batches one round may hold.
pub const MAX_BATCHES: usize = 64;

/// Largest number of rounds.
pub const MAX_ITERATIONS: usize = 32;

/// `δ` of the recovery weight: the weight an orbital keeps whose average
/// occupation agrees with the outcome's bit.
pub const RECOVERY_FLOOR: f64 = 0.01;

/// Distinct determinants per batch by default.
pub const DEFAULT_SAMPLES_PER_BATCH: usize = 300;

/// Batches per round by default.
pub const DEFAULT_BATCHES: usize = 5;

/// Rounds by default: one of postselection and two of recovery.
pub const DEFAULT_ITERATIONS: usize = 3;

/// Stream tags of [`derive_seed`], one per kind of draw.
const RECOVERY_STREAM: u64 = 0x5344_5152;
const BATCH_STREAM: u64 = 0x5344_5142;

/// Settings of a sample-based diagonalisation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Options {
    /// Distinct determinants each batch draws.
    pub samples_per_batch: usize,
    /// Batches per round.
    pub batches: usize,
    /// Rounds: the first postselects, every later one recovers.
    pub iterations: usize,
    /// Use `A ∪ B` for both spins; only for `N_α = N_β`.
    pub spin_symmetrise: bool,
    /// Seed of every draw.
    pub seed: u64,
    /// The ceiling and the eigensolver of each batch's space.
    pub space: SpaceSettings,
}

impl Options {
    /// The defaults, with spin symmetrisation as `sector` allows it.
    #[must_use]
    pub fn new(sector: Sector) -> Self {
        Self {
            samples_per_batch: DEFAULT_SAMPLES_PER_BATCH,
            batches: DEFAULT_BATCHES,
            iterations: DEFAULT_ITERATIONS,
            spin_symmetrise: sector.alpha == sector.beta,
            seed: 0,
            space: SpaceSettings::default(),
        }
    }
}

/// Which determinants a batch's space holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Selection {
    /// The product `A × B` of the distinct α strings and β strings the batch
    /// drew — every pairing, measured or not: the space of Robledo-Moreno
    /// et al., and what [`run`] uses.
    #[default]
    Product,
    /// Exactly the determinants the batch drew; with spin symmetrisation,
    /// those and the determinant with the two spin strings exchanged for
    /// each. The space of Kanno et al., smaller than the product by up to
    /// the number of determinants drawn.
    Determinants,
}

/// One batch of one round.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Batch {
    /// Distinct determinants the batch drew.
    pub drawn: usize,
    /// α strings of its space.
    pub alpha_strings: usize,
    /// β strings of its space.
    pub beta_strings: usize,
    /// Determinants of its space: the product of the two under
    /// [`Selection::Product`].
    pub dimension: usize,
    /// Its energy, core energy included.
    pub energy: f64,
    /// `⟨S²⟩` of its state.
    pub spin_squared: f64,
    /// Residual norm of its diagonalisation.
    pub residual_norm: f64,
}

/// One round.
#[derive(Debug, Clone, PartialEq)]
pub struct Round {
    /// `1` for the postselection round, then one per recovery.
    pub iteration: usize,
    /// Whether outcomes with the wrong counts were repaired (every round
    /// after the first) or discarded.
    pub recovered: bool,
    /// Shots whose outcome had the right counts as measured.
    pub valid_shots: u64,
    /// Shots repaired by recovery; zero in the first round.
    pub recovered_shots: u64,
    /// Distinct determinants the batches drew from.
    pub distinct: usize,
    /// The batches, in order.
    pub batches: Vec<Batch>,
    /// The lowest batch energy of the round.
    pub energy: f64,
    /// The α occupations `n_pα`, averaged over the batches.
    pub alpha_occupations: Vec<f64>,
    /// The β occupations `n_pβ`, averaged over the batches.
    pub beta_occupations: Vec<f64>,
}

/// What a sample-based diagonalisation produced.
#[derive(Debug, Clone)]
pub struct Output {
    /// The common result: the lowest batch energy over every round.
    pub solution: Solution,
    /// Every round, in order.
    pub rounds: Vec<Round>,
    /// The round and the batch (from 1 and from 0) the energy comes from.
    pub best_round: usize,
    /// See [`Self::best_round`].
    pub best_batch: usize,
    /// The state of lowest energy: its space, amplitudes, spin and density.
    pub state: SpaceResult,
    /// Shots in the counts.
    pub shots: u64,
    /// Distinct outcomes in the counts.
    pub distinct_outcomes: usize,
    /// Determinants of the whole sector.
    pub sector_dimension: u128,
}

fn invalid(field: &str, message: String) -> QError {
    QError::InvalidInput {
        field: field.into(),
        message,
    }
}

fn check(
    h: &ActiveHamiltonian,
    sector: Sector,
    counts: &[(u64, u64)],
    options: &Options,
) -> Result<usize> {
    let n = h.one_body.rows();
    if n == 0 || n > MAX_ORBITALS {
        return Err(QError::Unsupported {
            what: format!("sample-based diagonalisation over {n} orbitals"),
            hint: Some(format!(
                "between 1 and {MAX_ORBITALS} orbitals: a determinant is one 64-bit word"
            )),
        });
    }
    if sector.alpha > n || sector.beta > n {
        return Err(invalid(
            "estim.sample_diagonalisation.sector",
            format!(
                "({}, {}) electrons do not fit {n} orbitals",
                sector.alpha, sector.beta
            ),
        ));
    }
    if options.spin_symmetrise && sector.alpha != sector.beta {
        return Err(invalid(
            "estim.sample_diagonalisation.spin_symmetrise",
            format!(
                "spin symmetrisation uses the same strings for both spins and needs N_α = N_β; \
                 the sector is ({}, {})",
                sector.alpha, sector.beta
            ),
        ));
    }
    for (field, value, limit) in [
        ("samples_per_batch", options.samples_per_batch, usize::MAX),
        ("batches", options.batches, MAX_BATCHES),
        ("iterations", options.iterations, MAX_ITERATIONS),
    ] {
        if value == 0 || value > limit {
            return Err(invalid(
                &format!("estim.sample_diagonalisation.{field}"),
                format!("{value} is not between 1 and {limit}"),
            ));
        }
    }
    if counts.is_empty() {
        return Err(invalid(
            "estim.sample_diagonalisation.counts",
            "there are no samples to build a space from".into(),
        ));
    }
    let width = 2 * n;
    let mut shots: u64 = 0;
    for &(outcome, count) in counts {
        if width < 64 && outcome >> width != 0 {
            return Err(invalid(
                "estim.sample_diagonalisation.counts",
                format!("outcome {outcome:#b} does not fit the {width} qubits of {n} orbitals"),
            ));
        }
        if count == 0 {
            return Err(invalid(
                "estim.sample_diagonalisation.counts",
                format!("outcome {outcome:#b} has a count of zero"),
            ));
        }
        shots = shots.checked_add(count).ok_or_else(|| {
            invalid(
                "estim.sample_diagonalisation.counts",
                "the shot count overflows 64 bits".into(),
            )
        })?;
    }
    measure::check_shots(usize::try_from(shots).unwrap_or(usize::MAX))?;
    Ok(n)
}

/// The α string of a determinant: its even bits, packed.
fn alpha_string(state: u64) -> u64 {
    let mut out = 0;
    for p in 0..32 {
        out |= ((state >> (2 * p)) & 1) << p;
    }
    out
}

/// The β string of a determinant: its odd bits, packed.
fn beta_string(state: u64) -> u64 {
    alpha_string(state >> 1)
}

/// The determinant of an α and a β string.
fn determinant(alpha: u64, beta: u64) -> u64 {
    let mut out = 0;
    for p in 0..32 {
        out |= ((alpha >> p) & 1) << (2 * p);
        out |= ((beta >> p) & 1) << (2 * p + 1);
    }
    out
}

/// `w(y; h)`.
fn weight(y: f64, filling: f64) -> f64 {
    if y < filling {
        RECOVERY_FLOOR * y / filling
    } else {
        RECOVERY_FLOOR + (1.0 - RECOVERY_FLOOR) * (y - filling) / (1.0 - filling)
    }
}

/// Draw `k` distinct indices from `candidates` with weights `weights`,
/// without replacement; uniformly when every weight left is zero.
fn draw(rng: &mut SplitMix64, candidates: &[usize], weights: &[f64], k: usize) -> Vec<usize> {
    let mut pool: Vec<(usize, f64)> = candidates
        .iter()
        .copied()
        .zip(weights.iter().copied())
        .collect();
    let mut chosen = Vec::with_capacity(k);
    for _ in 0..k {
        let total: f64 = pool.iter().map(|&(_, w)| w).sum();
        let pick = if total > 0.0 {
            let target = rng.next_f64() * total;
            let mut running = 0.0;
            let mut at = pool.len() - 1;
            for (i, &(_, w)) in pool.iter().enumerate() {
                running += w;
                if target < running {
                    at = i;
                    break;
                }
            }
            at
        } else {
            usize::try_from(measure::uniform_below(rng, pool.len() as u64)).unwrap_or(0)
        };
        chosen.push(pool.remove(pick).0);
    }
    chosen
}

/// One spin string brought to `target` electrons over `n` orbitals.
fn recover_string(
    rng: &mut SplitMix64,
    string: u64,
    n: usize,
    target: usize,
    occupations: &[f64],
) -> u64 {
    let have = string.count_ones() as usize;
    if have == target {
        return string;
    }
    let filling = target as f64 / n as f64;
    if target == 0 {
        return 0;
    }
    if target == n {
        return if n == 64 { u64::MAX } else { (1 << n) - 1 };
    }
    let mut out = string;
    if have > target {
        let occupied: Vec<usize> = (0..n).filter(|&p| string >> p & 1 == 1).collect();
        let weights: Vec<f64> = occupied
            .iter()
            .map(|&p| weight(1.0 - occupations[p], 1.0 - filling))
            .collect();
        for p in draw(rng, &occupied, &weights, have - target) {
            out &= !(1 << p);
        }
    } else {
        let empty: Vec<usize> = (0..n).filter(|&p| string >> p & 1 == 0).collect();
        let weights: Vec<f64> = empty
            .iter()
            .map(|&p| weight(occupations[p], filling))
            .collect();
        for p in draw(rng, &empty, &weights, target - have) {
            out |= 1 << p;
        }
    }
    out
}

/// Whether a determinant has the sector's counts.
fn in_sector(state: u64, sector: Sector) -> bool {
    alpha_string(state).count_ones() as usize == sector.alpha
        && beta_string(state).count_ones() as usize == sector.beta
}

/// The distinct determinants a round draws from, ascending, with counts;
/// and the shots that were valid as measured and that were recovered.
fn round_pool(
    counts: &[(u64, u64)],
    n: usize,
    sector: Sector,
    occupations: Option<(&[f64], &[f64])>,
    seed: u64,
    iteration: usize,
) -> (Vec<(u64, u64)>, u64, u64) {
    let mut pooled: Vec<(u64, u64)> = Vec::with_capacity(counts.len());
    let (mut valid, mut recovered) = (0_u64, 0_u64);
    for &(outcome, count) in counts {
        if in_sector(outcome, sector) {
            valid += count;
            pooled.push((outcome, count));
        } else if let Some((alpha, beta)) = occupations {
            let mut rng = SplitMix64::new(derive_seed(
                seed,
                RECOVERY_STREAM ^ iteration as u64,
                outcome,
            ));
            let a = recover_string(&mut rng, alpha_string(outcome), n, sector.alpha, alpha);
            let b = recover_string(&mut rng, beta_string(outcome), n, sector.beta, beta);
            recovered += count;
            pooled.push((determinant(a, b), count));
        }
    }
    pooled.sort_unstable();
    let mut merged: Vec<(u64, u64)> = Vec::with_capacity(pooled.len());
    for (state, count) in pooled {
        match merged.last_mut() {
            Some((last, total)) if *last == state => *total += count,
            _ => merged.push((state, count)),
        }
    }
    (merged, valid, recovered)
}

/// Up to `k` distinct entries of `pool`, drawn without replacement with
/// probability proportional to their counts, ascending.
fn subsample(pool: &[(u64, u64)], k: usize, seed: u64) -> Vec<u64> {
    if k >= pool.len() {
        return pool.iter().map(|&(state, _)| state).collect();
    }
    // Efraimidis–Spirakis: the k largest of u^(1/w), compared as ln(u)/w.
    let mut keyed: Vec<(f64, u64)> = pool
        .iter()
        .map(|&(state, count)| {
            let mut rng = SplitMix64::new(derive_seed(seed, BATCH_STREAM, state));
            let u = 1.0 - rng.next_f64();
            (u.ln() / count as f64, state)
        })
        .collect();
    keyed.sort_unstable_by(|x, y| y.0.total_cmp(&x.0).then(x.1.cmp(&y.1)));
    let mut out: Vec<u64> = keyed.into_iter().take(k).map(|(_, state)| state).collect();
    out.sort_unstable();
    out
}

/// The product space of a batch's determinants.
fn space(drawn: &[u64], symmetrise: bool) -> (Vec<u64>, usize, usize) {
    let mut alpha: Vec<u64> = drawn.iter().map(|&s| alpha_string(s)).collect();
    let mut beta: Vec<u64> = drawn.iter().map(|&s| beta_string(s)).collect();
    if symmetrise {
        alpha.extend_from_slice(&beta);
        beta.clone_from(&alpha);
    }
    for strings in [&mut alpha, &mut beta] {
        strings.sort_unstable();
        strings.dedup();
    }
    let mut out = Vec::with_capacity(alpha.len() * beta.len());
    for &a in &alpha {
        for &b in &beta {
            out.push(determinant(a, b));
        }
    }
    out.sort_unstable();
    (out, alpha.len(), beta.len())
}

/// The space of a batch's determinants themselves: with `symmetrise`, each
/// with its spin strings exchanged as well. The α and β strings counted are
/// the distinct ones among them.
fn individual(drawn: &[u64], symmetrise: bool) -> (Vec<u64>, usize, usize) {
    let mut out = drawn.to_vec();
    if symmetrise {
        out.extend(
            drawn
                .iter()
                .map(|&s| determinant(beta_string(s), alpha_string(s))),
        );
    }
    out.sort_unstable();
    out.dedup();
    let distinct = |string: fn(u64) -> u64| {
        let mut strings: Vec<u64> = out.iter().map(|&s| string(s)).collect();
        strings.sort_unstable();
        strings.dedup();
        strings.len()
    };
    let (alpha, beta) = (distinct(alpha_string), distinct(beta_string));
    (out, alpha, beta)
}

/// The space `selection` builds from a batch's determinants, ascending,
/// with its distinct α and β strings.
fn selected_space(
    drawn: &[u64],
    symmetrise: bool,
    selection: Selection,
) -> (Vec<u64>, usize, usize) {
    match selection {
        Selection::Product => space(drawn, symmetrise),
        Selection::Determinants => individual(drawn, symmetrise),
    }
}

/// The counts ascending by outcome, refused when an outcome repeats, and
/// their total.
fn sorted_counts(counts: &[(u64, u64)]) -> Result<(Vec<(u64, u64)>, u64)> {
    let mut sorted = counts.to_vec();
    sorted.sort_unstable();
    for pair in sorted.windows(2) {
        if pair[0].0 == pair[1].0 {
            return Err(invalid(
                "estim.sample_diagonalisation.counts",
                format!("outcome {:#b} is listed twice", pair[0].0),
            ));
        }
    }
    let shots: u64 = sorted.iter().map(|&(_, count)| count).sum();
    Ok((sorted, shots))
}

/// Batch `b` of round `iteration`: its draw from `pool`, its space and the
/// lowest state there.
fn batch(
    ctx: &Ctx,
    h: &ActiveHamiltonian,
    sector: Sector,
    pool: &[(u64, u64)],
    options: &Options,
    selection: Selection,
    iteration: usize,
    b: usize,
) -> Result<(Batch, SpaceResult)> {
    let seed = derive_seed(options.seed, iteration as u64, b as u64);
    let drawn = subsample(pool, options.samples_per_batch, seed);
    let (determinants, alpha_strings, beta_strings) =
        selected_space(&drawn, options.spin_symmetrise, selection);
    if determinants.len() > options.space.max_determinants {
        return Err(QError::Unsupported {
            what: match selection {
                Selection::Product => format!(
                    "a batch space of {alpha_strings} × {beta_strings} = {} determinants; the \
                     ceiling is {}",
                    determinants.len(),
                    options.space.max_determinants
                ),
                Selection::Determinants => format!(
                    "a batch space of {} determinants; the ceiling is {}",
                    determinants.len(),
                    options.space.max_determinants
                ),
            },
            hint: Some("draw fewer samples per batch, or raise the ceiling".into()),
        });
    }
    let found = sci::diagonalise_space(ctx, h, sector, &determinants, &options.space)?;
    let summary = Batch {
        drawn: drawn.len(),
        alpha_strings,
        beta_strings,
        dimension: determinants.len(),
        energy: found.energy,
        spin_squared: found.spin_squared,
        residual_norm: found.residual_norm,
    };
    Ok((summary, found))
}

/// The refusal of a first round in which no outcome lies in the `sector`.
fn no_outcome_in_sector(sector: Sector) -> QError {
    invalid(
        "estim.sample_diagonalisation.counts",
        format!(
            "no outcome has {} α and {} β electrons, so the first round has nothing to \
             postselect and no occupations to recover the others with",
            sector.alpha, sector.beta
        ),
    )
}

/// The ground energy of `h` in the `sector` from measured outcomes.
///
/// `counts` holds each distinct outcome as a basis-state index over the
/// `2n` qubits of the Jordan–Wigner register (qubit `j` is bit `j`), with
/// the number of shots that returned it.
///
/// # Errors
/// [`QError::InvalidInput`] for an empty or malformed set of counts,
/// options out of range, spin symmetrisation on an open-shell sector, or a
/// first round in which no outcome has the sector's counts;
/// [`QError::Unsupported`] above [`MAX_ORBITALS`]; and every refusal of
/// `qemicore_corr::sci::diagonalise_space` — a batch's space above
/// [`SpaceSettings::max_determinants`] among them.
pub fn run(
    ctx: &Ctx,
    h: &ActiveHamiltonian,
    sector: Sector,
    counts: &[(u64, u64)],
    options: &Options,
) -> Result<Output> {
    run_with(ctx, h, sector, counts, options, Selection::Product)
}

/// [`run`] with the space of each batch chosen by `selection`:
/// [`Selection::Product`] is [`run`] itself, bit for bit, and
/// [`Selection::Determinants`] diagonalises in the determinants drawn. With
/// the latter [`Batch::dimension`] is the number of determinants in the
/// space and [`Batch::alpha_strings`] and [`Batch::beta_strings`] the
/// distinct strings among them, no longer its factors.
///
/// # Errors
/// As [`run`].
pub fn run_with(
    ctx: &Ctx,
    h: &ActiveHamiltonian,
    sector: Sector,
    counts: &[(u64, u64)],
    options: &Options,
    selection: Selection,
) -> Result<Output> {
    let ctx = ctx.child("estim/sample_diagonalisation");
    ctx.check_cancelled()?;
    let n = check(h, sector, counts, options)?;
    let (sorted, shots) = sorted_counts(counts)?;

    let mut rounds: Vec<Round> = Vec::with_capacity(options.iterations);
    let mut occupations: Option<(Vec<f64>, Vec<f64>)> = None;
    let mut best: Option<(f64, usize, usize, SpaceResult)> = None;
    let mut sector_dimension = 0;
    for iteration in 1..=options.iterations {
        ctx.check_cancelled()?;
        let (pool, valid_shots, recovered_shots) = round_pool(
            &sorted,
            n,
            sector,
            occupations
                .as_ref()
                .map(|(a, b)| (a.as_slice(), b.as_slice())),
            options.seed,
            iteration,
        );
        if pool.is_empty() {
            return Err(no_outcome_in_sector(sector));
        }
        let mut batches = Vec::with_capacity(options.batches);
        let mut alpha_sum = vec![0.0; n];
        let mut beta_sum = vec![0.0; n];
        let mut round_energy = f64::INFINITY;
        for b in 0..options.batches {
            let (summary, found) = batch(&ctx, h, sector, &pool, options, selection, iteration, b)?;
            sector_dimension = found.sector_dimension;
            for p in 0..n {
                alpha_sum[p] += found.density.alpha.get(p, p);
                beta_sum[p] += found.density.beta.get(p, p);
            }
            batches.push(summary);
            round_energy = round_energy.min(found.energy);
            let better = best
                .as_ref()
                .is_none_or(|(energy, ..)| found.energy < *energy);
            if better {
                best = Some((found.energy, iteration, b, found));
            }
            ctx.progress(Some(iteration as u64), Some(round_energy), None);
        }
        let scale = 1.0 / options.batches as f64;
        let alpha_occupations: Vec<f64> = alpha_sum.iter().map(|v| v * scale).collect();
        let beta_occupations: Vec<f64> = beta_sum.iter().map(|v| v * scale).collect();
        rounds.push(Round {
            iteration,
            recovered: occupations.is_some(),
            valid_shots,
            recovered_shots,
            distinct: pool.len(),
            batches,
            energy: round_energy,
            alpha_occupations: alpha_occupations.clone(),
            beta_occupations: beta_occupations.clone(),
        });
        occupations = Some((alpha_occupations, beta_occupations));
    }
    let Some((energy, best_round, best_batch, state)) = best else {
        return Err(QError::Internal {
            location: "estim::sample_diagonalisation".into(),
            message: "a run with at least one batch produced no state".into(),
        });
    };
    let mut cost = Cost::default();
    cost.record(0, 0.0, shots);
    Ok(Output {
        solution: Solution {
            method: "sample_based_diagonalisation",
            energy,
            error: None,
            failure_probability: None,
            assurance: Assurance::Heuristic,
            cost,
            overlap: Overlap::Nonzero,
            trotter: None,
            classical: None,
        },
        rounds,
        best_round,
        best_batch,
        state,
        shots,
        distinct_outcomes: sorted.len(),
        sector_dimension,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spin_strings_interleave_and_separate() {
        let state = 0b10_01_11_00_u64; // α of orbitals 1, 2; β of 1, 3
        assert_eq!(alpha_string(state), 0b0110);
        assert_eq!(beta_string(state), 0b1010);
        assert_eq!(determinant(0b0110, 0b1010), state);
    }

    #[test]
    fn the_recovery_weight_is_continuous_and_reaches_one() {
        for h in [0.2, 0.5, 0.8] {
            assert!((weight(h, h) - RECOVERY_FLOOR).abs() < 1e-15);
            assert!((weight(h - 1e-12, h) - RECOVERY_FLOOR).abs() < 1e-9);
            assert!((weight(1.0, h) - 1.0).abs() < 1e-15);
            assert!(weight(0.0, h).abs() < f64::MIN_POSITIVE);
        }
    }

    #[test]
    fn recovery_restores_the_count_and_follows_the_occupations() {
        // Orbital 3 is empty on average: a surplus electron there goes first.
        let occupations = [1.0, 1.0, 0.0, 0.0];
        let mut moved = 0;
        for seed in 0..200 {
            let mut rng = SplitMix64::new(seed);
            let out = recover_string(&mut rng, 0b1011, 4, 2, &occupations);
            assert_eq!(out.count_ones(), 2);
            moved += usize::from(out == 0b0011);
        }
        assert!(moved > 190, "{moved}");
        // A missing electron goes to the occupied-on-average orbital 1.
        let mut rng = SplitMix64::new(3);
        assert_eq!(recover_string(&mut rng, 0b0001, 4, 2, &occupations), 0b0011);
    }

    #[test]
    fn subsampling_is_distinct_and_takes_everything_when_short() {
        let pool: Vec<(u64, u64)> = (0..20).map(|s| (s, 1 + s % 3)).collect();
        let all = subsample(&pool, 50, 1);
        assert_eq!(all.len(), 20);
        let some = subsample(&pool, 7, 1);
        assert_eq!(some.len(), 7);
        assert!(some.windows(2).all(|w| w[0] < w[1]));
        assert_eq!(some, subsample(&pool, 7, 1));
    }
}
