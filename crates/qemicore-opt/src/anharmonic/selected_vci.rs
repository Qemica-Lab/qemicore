//! Selected vibrational configuration interaction: heat-bath selection, a
//! sparse Hamiltonian, Davidson diagonalisation and an Epstein–Nesbet
//! second-order correction per state.
//!
//! # Why
//!
//! [`super::vci`] builds every configuration under a total-quanta limit and
//! diagonalises densely, and refuses above 4096 configurations. Almost all of
//! those configurations carry negligible weight in the states anyone wants:
//! Fetherolf and Berkelbach's vibrational heat-bath CI keeps only those a
//! large Hamiltonian element reaches from a large coefficient, and Tran and
//! Berkelbach report 0.1–2 cm⁻¹ agreement with converged references at
//! 10⁵–10⁶ configurations. This module is that method on the Watson
//! Hamiltonian of [`super::watson`].
//!
//! # The method
//!
//! 1. **Seeds.** The configurations of lowest harmonic energy, enough for the
//!    requested states, plus any target configurations.
//! 2. **Diagonalise** the Hamiltonian in the current space: densely up to
//!    [`DENSE_LIMIT`] configurations, by a Davidson iteration with the
//!    diagonal preconditioner above it, for the lowest roots.
//! 3. **Select.** A configuration `m` outside the space joins it when
//!    `|H_mn c_n| > ε₁` for some `n` inside and some requested root (Eq. 14 of
//!    Tran and Berkelbach). Elements are exact sums over every monomial, so
//!    the criterion is the full one rather than their term-wise relaxation.
//!    Repeat from 2 until no configuration is added.
//! 4. **Correct.** For each root `v`,
//!    `ΔE_v = Σ_{m ∉ V} (Σ_{n ∈ V} H_mn c_nv)² / (E_v − H_mm)`, the
//!    Epstein–Nesbet second-order energy, keeping contributions with
//!    `|H_mn c_nv| > ε₂` (their Eq. 18). The variational energy is an upper
//!    bound in the truncated one-mode basis; `ΔE_v` is the estimate of what the
//!    selection left out, and is reported as each state's error.
//!
//! The one-mode basis is the harmonic-oscillator functions — the default
//! Tran and Berkelbach recommend, because VSCF modals gain little at large
//! spaces and cost a dense Hamiltonian build. Configurations respect the
//! Hamiltonian's retained levels per mode and, optionally, a total-quanta and
//! excited-mode limit; with those equal to [`super::vci`]'s and `ε₁ → 0` the
//! space is the dense one and the energies agree to round-off.
//!
//! # Symmetry blocks without symmetry labels
//!
//! Nothing upstream labels modes by irreducible representation. An Abelian
//! point group shows up in the force field instead: a monomial survives only
//! if it is totally symmetric, so every mode `m` of an irreducible
//! representation with character `−1` under some operation appears an even
//! number of times in every non-zero monomial. Any set of modes with that
//! property — a solution `s ∈ GF(2)^M` of `Σ_{m ∈ term} p_m s_m ≡ 0 (mod 2)`
//! for every monomial — defines a conserved parity `Σ_m s_m n_m mod 2` of a
//! configuration. On request ([`Settings::symmetry_tolerance`]) the
//! solutions are found by elimination over GF(2), monomials below the
//! tolerance (finite-difference noise on constants that symmetry makes zero)
//! are dropped and reported, and each parity block is selected and
//! diagonalised separately, as ViBra's symmetry-adapted VCI does with labels.
//! Without the request there is one block.
//!
//! # What is not here
//!
//! Semistochastic PT2, the sorted-list traversal that makes selection cost
//! independent of the number of terms, and VSCF modals.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap};

use qemicore_common::Result;
use qemicore_common::ctx::Ctx;
use qemicore_common::units::{KM_MOL_PER_AU_IR, WAVENUMBERS_PER_HARTREE};
use qemicore_tensor::dense::Matrix;

use super::dipole::DipoleSurface;
use super::sparse::{self, Config, Potential, Term};
use super::watson::Hamiltonian;
use super::{OmittedTerm, eigh_scaled, ho, invalid, numeric};

/// Default selection threshold `ε₁`, cm⁻¹ (Tran and Berkelbach, Table I).
pub const DEFAULT_SELECTION_THRESHOLD: f64 = 2.0;

/// Default perturber threshold `ε₂`, cm⁻¹ (Tran and Berkelbach, Table I).
pub const DEFAULT_PT2_THRESHOLD: f64 = 0.1;

/// Default ceiling on the variational space.
pub const DEFAULT_MAX_CONFIGURATIONS: usize = 1_000_000;

/// Largest space diagonalised densely.
pub const DENSE_LIMIT: usize = 1500;

/// Default Davidson residual norm, cm⁻¹.
pub const DEFAULT_RESIDUAL_TOLERANCE: f64 = 1e-5;

/// How many of the lowest configurations are examined when looking for the
/// seeds of each symmetry block.
const SEED_SEARCH: usize = 200_000;

/// How many configurations each state's assignment lists.
pub const REPORTED_CONTRIBUTIONS: usize = 4;

/// Controls for [`run`].
#[derive(Debug, Clone, PartialEq)]
pub struct Settings {
    /// How many of the lowest states to report.
    pub states: usize,
    /// `ε₁`, cm⁻¹.
    pub selection_threshold: f64,
    /// `ε₂`, cm⁻¹; at most `ε₁`.
    pub pt2_threshold: f64,
    /// Largest number of select–diagonalise cycles.
    pub max_iterations: usize,
    /// Largest variational space; selection stops there and the result says
    /// it did not converge.
    pub max_configurations: usize,
    /// Largest `Σ n_m` of a configuration.
    pub max_total_quanta: usize,
    /// Largest number of excited modes in a configuration.
    pub max_excited_modes: usize,
    /// Block by force-field parity, dropping monomials with
    /// `|coefficient|` at or below this, cm⁻¹. Off by default.
    pub symmetry_tolerance: Option<f64>,
    /// Davidson residual-norm convergence, cm⁻¹.
    pub residual_tolerance: f64,
    /// Configurations whose states must be found: each seeds the space, and
    /// enough roots are computed to reach the state it leads.
    pub targets: Vec<Vec<usize>>,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            states: 8,
            selection_threshold: DEFAULT_SELECTION_THRESHOLD,
            pt2_threshold: DEFAULT_PT2_THRESHOLD,
            max_iterations: 50,
            max_configurations: DEFAULT_MAX_CONFIGURATIONS,
            max_total_quanta: usize::MAX,
            max_excited_modes: usize::MAX,
            symmetry_tolerance: None,
            residual_tolerance: DEFAULT_RESIDUAL_TOLERANCE,
            targets: Vec::new(),
        }
    }
}

/// One configuration's share of a state.
#[derive(Debug, Clone, PartialEq)]
pub struct Contribution {
    /// Quanta per mode.
    pub occupation: Vec<usize>,
    /// Squared coefficient.
    pub weight: f64,
}

/// One eigenstate.
#[derive(Debug, Clone, PartialEq)]
pub struct State {
    /// Variational energy, cm⁻¹, including the zero-point energy.
    pub energy: f64,
    /// Variational energy above the lowest state, cm⁻¹.
    pub excitation: f64,
    /// Epstein–Nesbet second-order correction, cm⁻¹: the estimate of the
    /// selection error of [`Self::energy`].
    pub pt2: f64,
    /// `(E + ΔE)` above the lowest state's `(E + ΔE)`, cm⁻¹.
    pub corrected_excitation: f64,
    /// The largest configurations, by descending weight.
    pub contributions: Vec<Contribution>,
    /// The parity block, as a bit per conserved parity.
    pub block: u64,
}

impl State {
    /// The largest configuration.
    ///
    /// # Panics
    /// Never for a state produced by [`run`].
    #[must_use]
    pub fn leading(&self) -> &Contribution {
        &self.contributions[0]
    }
}

/// One select–diagonalise cycle of one block.
#[derive(Debug, Clone, PartialEq)]
pub struct Iteration {
    /// The block.
    pub block: u64,
    /// Space size diagonalised.
    pub configurations: usize,
    /// The block's lowest energies, cm⁻¹.
    pub energies: Vec<f64>,
}

/// A selected-VCI calculation.
#[derive(Debug, Clone, PartialEq)]
pub struct SelectedVci {
    /// The lowest states, and the state leading each target, ascending.
    pub states: Vec<State>,
    /// Total size of the variational spaces.
    pub configurations: usize,
    /// Number of parity blocks diagonalised.
    pub blocks: usize,
    /// Number of independent conserved parities found (0 without the
    /// request).
    pub parities: usize,
    /// Every cycle, in order.
    pub iterations: Vec<Iteration>,
    /// Whether every block stopped because selection added nothing.
    pub converged: bool,
    /// Monomials dropped as symmetry-forbidden noise.
    pub screened_terms: usize,
    /// Largest `|coefficient|` among them, cm⁻¹.
    pub largest_screened: f64,
    /// What the Hamiltonian does not contain.
    pub omitted: Vec<OmittedTerm>,
    /// The state vectors, for transition moments: per state, its block's
    /// configurations and coefficients.
    vectors: Vec<BTreeMap<Config, f64>>,
}

impl SelectedVci {
    /// `⟨i|μ|j⟩` for two states of this calculation, with the dipole operator
    /// applied exactly in the harmonic-oscillator basis, e·bohr.
    ///
    /// # Errors
    /// [`qemicore_common::QError::InvalidInput`] for an index out of range or
    /// a dipole over the wrong number of modes.
    pub fn transition_moment(
        &self,
        dipole: &DipoleSurface,
        from: usize,
        to: usize,
    ) -> Result<[f64; 3]> {
        if from >= self.vectors.len() || to >= self.vectors.len() {
            return Err(invalid("selected_vci.state", "state index out of range"));
        }
        let modes = self.vectors[from].keys().next().map_or(0, Vec::len);
        if dipole.modes() != modes {
            return Err(invalid(
                "selected_vci.dipole",
                "the dipole surface has another number of modes",
            ));
        }
        let operator = super::intensity::dipole_terms(dipole);
        Ok(std::array::from_fn(|a| {
            let terms: Vec<Term> = operator[a].iter().flatten().cloned().collect();
            let applied = sparse::apply_vector(&terms, &self.vectors[to]);
            sparse::dot(&self.vectors[from], &applied)
        }))
    }

    /// Integrated IR absorption from the lowest state to each state, km/mol:
    /// `2 K ΔE |⟨0|μ|v⟩|²` with the variational `ΔE` (zero for the lowest
    /// state itself).
    ///
    /// # Errors
    /// As [`Self::transition_moment`].
    pub fn intensities(&self, dipole: &DipoleSurface) -> Result<Vec<f64>> {
        let mut out = Vec::with_capacity(self.states.len());
        for (index, state) in self.states.iter().enumerate() {
            if index == 0 {
                out.push(0.0);
                continue;
            }
            let moment = self.transition_moment(dipole, 0, index)?;
            let squared: f64 = moment.iter().map(|v| v * v).sum();
            out.push(
                2.0 * KM_MOL_PER_AU_IR * (state.excitation / WAVENUMBERS_PER_HARTREE) * squared,
            );
        }
        Ok(out)
    }

    /// Indices of the states whose largest weight is on `occupation`.
    #[must_use]
    pub fn led_by(&self, occupation: &[usize]) -> Vec<usize> {
        self.states
            .iter()
            .enumerate()
            .filter(|(_, s)| s.leading().occupation == occupation)
            .map(|(i, _)| i)
            .collect()
    }

    /// The state with the largest weight on `occupation`, and that weight.
    #[must_use]
    pub fn best_overlap(&self, occupation: &[usize]) -> Option<(usize, f64)> {
        let key: Config = sparse::config(occupation).ok()?;
        self.vectors
            .iter()
            .enumerate()
            .map(|(i, v)| (i, v.get(&key).map_or(0.0, |c| c * c)))
            .max_by(|a, b| a.1.total_cmp(&b.1).then(b.0.cmp(&a.0)))
    }
}

/// Selected VCI on `hamiltonian` in its harmonic-oscillator basis.
///
/// # Errors
/// - [`qemicore_common::QError::InvalidInput`] for zero states, thresholds
///   that are not positive and finite or `ε₂ > ε₁`, a target of the wrong
///   length or outside the truncation, zero iterations or a zero
///   configuration ceiling.
/// - [`qemicore_common::QError::Numeric`] for a Davidson iteration that does
///   not converge, or a perturber degenerate with its state.
/// - [`qemicore_common::QError::Cancelled`] from the context, and the
///   eigensolver's failures.
#[allow(
    clippy::too_many_lines,
    reason = "seeding, the per-block loop and the merge of blocks share their bookkeeping"
)]
pub fn run(ctx: &Ctx, hamiltonian: &Hamiltonian, settings: &Settings) -> Result<SelectedVci> {
    ctx.check_cancelled()?;
    validate(hamiltonian, settings)?;
    let stage = ctx.stage("selected_vci");
    let ctx = &*stage;
    let modes = hamiltonian.modes();
    let mut potential = Potential::from_monomials(hamiltonian.harmonic(), hamiltonian.terms());
    let (mut screened_terms, mut largest_screened) = (0, 0.0_f64);
    let gradings = if let Some(tolerance) = settings.symmetry_tolerance {
        for list in [&mut potential.cubic, &mut potential.quartic] {
            list.retain(|t| {
                if t.coefficient.abs() <= tolerance {
                    screened_terms += 1;
                    largest_screened = largest_screened.max(t.coefficient.abs());
                    false
                } else {
                    true
                }
            });
        }
        parities(modes, potential.cubic.iter().chain(&potential.quartic))
    } else {
        Vec::new()
    };
    let space = Truncation {
        levels: hamiltonian.levels().to_vec(),
        max_total: settings.max_total_quanta,
        max_excited: settings.max_excited_modes,
    };
    let operator: Vec<Term> = potential
        .cubic
        .iter()
        .chain(&potential.quartic)
        .cloned()
        .collect();
    let label = |c: &[u8]| -> u64 {
        let mut bits = 0_u64;
        for (index, g) in gradings.iter().enumerate() {
            let mut parity = 0_u32;
            for (m, n) in c.iter().enumerate() {
                if g >> m & 1 == 1 {
                    parity += u32::from(*n);
                }
            }
            if parity % 2 == 1 {
                bits |= 1 << index;
            }
        }
        bits
    };
    let targets: Vec<Config> = settings
        .targets
        .iter()
        .map(|t| sparse::config(t))
        .collect::<Result<_>>()?;
    // Seeds: the lowest configurations by harmonic energy, grouped by block.
    let lowest = lowest_configurations(
        &potential,
        &space,
        SEED_SEARCH.min(settings.max_configurations),
        settings.states * 2 + 8,
        &label,
    );
    let mut blocks: BTreeMap<u64, Vec<Config>> = BTreeMap::new();
    for c in lowest.iter().take(2 * settings.states) {
        blocks.entry(label(c)).or_default();
    }
    for t in &targets {
        blocks.entry(label(t)).or_default();
    }
    for c in &lowest {
        if let Some(seeds) = blocks.get_mut(&label(c))
            && seeds.len() < settings.states + 4
        {
            seeds.push(c.clone());
        }
    }
    for t in &targets {
        let seeds = blocks.entry(label(t)).or_default();
        if !seeds.contains(t) {
            seeds.push(t.clone());
        }
    }

    let mut iterations = Vec::new();
    let mut converged = true;
    let mut found: Vec<Found> = Vec::new();
    let mut total = 0;
    for (block, seeds) in &blocks {
        let block_targets: Vec<&Config> = targets.iter().filter(|t| label(t) == *block).collect();
        let outcome = solve_block(
            ctx,
            &potential,
            &operator,
            &space,
            settings,
            seeds,
            &block_targets,
            *block,
            &mut iterations,
        )?;
        converged &= outcome.converged;
        total += outcome.space.len();
        for (root, (energy, pt2)) in outcome.energies.iter().zip(&outcome.pt2).enumerate() {
            let coefficients: Vec<f64> = outcome.vectors.iter().map(|v| v[root]).collect();
            let vector: BTreeMap<Config, f64> = outcome
                .space
                .iter()
                .cloned()
                .zip(coefficients.iter().copied())
                .collect();
            found.push(Found {
                energy: *energy,
                pt2: *pt2,
                contributions: contributions(&outcome.space, &coefficients),
                block: *block,
                vector,
            });
        }
    }
    found.sort_by(|a, b| a.energy.total_cmp(&b.energy).then(a.block.cmp(&b.block)));
    // The lowest states, and for each target the state of largest weight on
    // it wherever it lies.
    let mut keep: BTreeSet<usize> = (0..settings.states.min(found.len())).collect();
    for target in &targets {
        let best = found
            .iter()
            .enumerate()
            .map(|(i, f)| (i, f.vector.get(target).map_or(0.0, |c| c * c)))
            .max_by(|a, b| a.1.total_cmp(&b.1).then(b.0.cmp(&a.0)));
        if let Some((index, _)) = best {
            keep.insert(index);
        }
    }
    let mut position = 0;
    found.retain(|_| {
        let kept = keep.contains(&position);
        position += 1;
        kept
    });
    let (ground, ground_pt2) = found.first().map_or((0.0, 0.0), |f| (f.energy, f.pt2));
    let mut vectors = Vec::with_capacity(found.len());
    let states = found
        .into_iter()
        .map(|f| {
            vectors.push(f.vector);
            State {
                energy: f.energy,
                excitation: f.energy - ground,
                pt2: f.pt2,
                corrected_excitation: (f.energy + f.pt2) - (ground + ground_pt2),
                contributions: f.contributions,
                block: f.block,
            }
        })
        .collect();
    Ok(SelectedVci {
        states,
        configurations: total,
        blocks: blocks.len(),
        parities: gradings.len(),
        iterations,
        converged,
        screened_terms,
        largest_screened,
        omitted: hamiltonian.omitted().to_vec(),
        vectors,
    })
}

/// One root of one block, before the blocks are merged.
struct Found {
    energy: f64,
    pt2: f64,
    contributions: Vec<Contribution>,
    block: u64,
    vector: BTreeMap<Config, f64>,
}

fn validate(hamiltonian: &Hamiltonian, settings: &Settings) -> Result<()> {
    if settings.states == 0 || settings.max_iterations == 0 || settings.max_configurations == 0 {
        return Err(invalid(
            "selected_vci.settings",
            "expected at least one state, one iteration and one configuration",
        ));
    }
    let positive = |v: f64| v.is_finite() && v > 0.0;
    if !positive(settings.selection_threshold)
        || !positive(settings.pt2_threshold)
        || settings.pt2_threshold > settings.selection_threshold
        || !positive(settings.residual_tolerance)
    {
        return Err(invalid(
            "selected_vci.thresholds",
            "expected positive finite thresholds with ε₂ ≤ ε₁ and a positive residual tolerance",
        ));
    }
    if settings
        .symmetry_tolerance
        .is_some_and(|t| !t.is_finite() || t < 0.0)
    {
        return Err(invalid(
            "selected_vci.symmetry_tolerance",
            "expected a non-negative finite tolerance",
        ));
    }
    let space = Truncation {
        levels: hamiltonian.levels().to_vec(),
        max_total: settings.max_total_quanta,
        max_excited: settings.max_excited_modes,
    };
    for target in &settings.targets {
        if target.len() != hamiltonian.modes()
            || !sparse::config(target).is_ok_and(|c| space.admits(&c))
        {
            return Err(invalid(
                "selected_vci.targets",
                format!("target {target:?} has the wrong length or lies outside the truncation"),
            ));
        }
    }
    Ok(())
}

/// The one-mode and global truncation of configurations.
struct Truncation {
    levels: Vec<usize>,
    max_total: usize,
    max_excited: usize,
}

impl Truncation {
    fn admits(&self, c: &[u8]) -> bool {
        let mut total = 0_usize;
        let mut excited = 0_usize;
        for (n, d) in c.iter().zip(&self.levels) {
            let n = usize::from(*n);
            if n >= *d {
                return false;
            }
            total += n;
            excited += usize::from(n > 0);
        }
        total <= self.max_total && excited <= self.max_excited
    }
}

/// The independent conserved parities of a list of monomials, as bit masks
/// over modes: a basis of the GF(2) null space of the power-parity matrix.
fn parities<'a>(modes: usize, terms: impl Iterator<Item = &'a Term>) -> Vec<u64> {
    // Row-reduce the constraint rows (power parity of each monomial).
    let mut rows: Vec<u64> = Vec::new();
    for term in terms {
        let mut row = 0_u64;
        for (mode, power) in &term.powers {
            if power % 2 == 1 {
                row ^= 1 << mode;
            }
        }
        if row != 0 {
            rows.push(row);
        }
    }
    // Reduced row echelon form over GF(2).
    let mut pivots: Vec<(usize, u64)> = Vec::new();
    for mut row in rows {
        for (column, pivot) in &pivots {
            if row >> column & 1 == 1 {
                row ^= pivot;
            }
        }
        if row == 0 {
            continue;
        }
        let column = row.trailing_zeros() as usize;
        for (_, other) in &mut pivots {
            if *other >> column & 1 == 1 {
                *other ^= row;
            }
        }
        pivots.push((column, row));
    }
    let pivot_columns: BTreeSet<usize> = pivots.iter().map(|(c, _)| *c).collect();
    let mut basis = Vec::new();
    for free in (0..modes).filter(|c| !pivot_columns.contains(c)) {
        let mut vector = 1_u64 << free;
        for (column, row) in &pivots {
            if row >> free & 1 == 1 {
                vector |= 1 << column;
            }
        }
        basis.push(vector);
    }
    basis
}

/// Entry of the energy-ordered search.
#[derive(PartialEq)]
struct Queued(f64, Config);
impl Eq for Queued {}
impl PartialOrd for Queued {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Queued {
    fn cmp(&self, other: &Self) -> Ordering {
        // A min-heap on energy, ties by configuration.
        other
            .0
            .total_cmp(&self.0)
            .then_with(|| other.1.cmp(&self.1))
    }
}

/// Configurations admitted by the truncation in ascending harmonic energy:
/// at most `limit` of them, stopping early once `per_block` have been seen in
/// every block met so far and the list is at least `per_block` long.
fn lowest_configurations(
    potential: &Potential,
    space: &Truncation,
    limit: usize,
    per_block: usize,
    label: &dyn Fn(&[u8]) -> u64,
) -> Vec<Config> {
    let modes = potential.modes();
    let mut heap = BinaryHeap::new();
    let mut seen: BTreeSet<Config> = BTreeSet::new();
    let start = vec![0_u8; modes];
    heap.push(Queued(potential.harmonic_energy(&start), start.clone()));
    seen.insert(start);
    let mut out = Vec::new();
    let mut counts: BTreeMap<u64, usize> = BTreeMap::new();
    while let Some(Queued(_, c)) = heap.pop() {
        *counts.entry(label(&c)).or_insert(0) += 1;
        out.push(c.clone());
        if out.len() >= limit
            || (out.len() >= 4 * per_block && counts.values().all(|n| *n >= per_block))
        {
            break;
        }
        for m in 0..modes {
            let mut next = c.clone();
            if usize::from(next[m]) >= sparse::MAX_QUANTA_PER_MODE {
                continue;
            }
            next[m] += 1;
            if space.admits(&next) && seen.insert(next.clone()) {
                heap.push(Queued(potential.harmonic_energy(&next), next));
            }
        }
    }
    out
}

/// `H|n⟩` restricted to admitted configurations, harmonic part included.
fn row(
    potential: &Potential,
    operator: &[Term],
    space: &Truncation,
    n: &[u8],
) -> BTreeMap<Config, f64> {
    let mut out: BTreeMap<Config, f64> = BTreeMap::new();
    sparse::apply(operator, n, &mut |bra, element| {
        if space.admits(bra) {
            *out.entry(bra.to_vec()).or_insert(0.0) += element;
        }
    });
    *out.entry(n.to_vec()).or_insert(0.0) += potential.harmonic_energy(n);
    out
}

struct BlockOutcome {
    space: Vec<Config>,
    energies: Vec<f64>,
    pt2: Vec<f64>,
    /// Per configuration, the coefficient in each root.
    vectors: Vec<Vec<f64>>,
    converged: bool,
}

#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "a private stage of run that shares its prepared operator and bookkeeping"
)]
fn solve_block(
    ctx: &Ctx,
    potential: &Potential,
    operator: &[Term],
    truncation: &Truncation,
    settings: &Settings,
    seeds: &[Config],
    targets: &[&Config],
    block: u64,
    iterations: &mut Vec<Iteration>,
) -> Result<BlockOutcome> {
    let mut space: Vec<Config> = seeds.to_vec();
    space.sort();
    space.dedup();
    let mut index: BTreeMap<Config, usize> = space
        .iter()
        .cloned()
        .enumerate()
        .map(|(i, c)| (c, i))
        .collect();
    let mut rows: Vec<BTreeMap<Config, f64>> = space
        .iter()
        .map(|c| row(potential, operator, truncation, c))
        .collect();
    let mut previous: Option<Vec<Vec<f64>>> = None;
    let mut converged = false;
    let (mut energies, mut vectors);
    let mut cycle = 0;
    loop {
        ctx.check_cancelled()?;
        cycle += 1;
        let roots = roots_needed(settings, &space, &rows, targets);
        let (e, v) = diagonalise(
            ctx,
            &space,
            &index,
            &rows,
            roots,
            settings,
            previous.as_ref(),
        )?;
        energies = e;
        vectors = v;
        iterations.push(Iteration {
            block,
            configurations: space.len(),
            energies: energies.clone(),
        });
        if cycle >= settings.max_iterations || space.len() >= settings.max_configurations {
            break;
        }
        // Heat-bath selection.
        let mut added: BTreeSet<Config> = BTreeSet::new();
        for (n, h) in rows.iter().enumerate() {
            let largest = vectors[n].iter().fold(0.0_f64, |a, c| a.max(c.abs()));
            if largest == 0.0 {
                continue;
            }
            for (m, element) in h {
                if (element * largest).abs() > settings.selection_threshold
                    && !index.contains_key(m)
                {
                    added.insert(m.clone());
                }
            }
        }
        if added.is_empty() {
            converged = true;
            break;
        }
        let room = settings.max_configurations - space.len();
        for c in added.into_iter().take(room) {
            index.insert(c.clone(), space.len());
            rows.push(row(potential, operator, truncation, &c));
            space.push(c);
        }
        // Old vectors padded with zeros seed the next Davidson run.
        let mut seed = vectors.clone();
        seed.resize(space.len(), vec![0.0; energies.len()]);
        previous = Some(seed);
    }
    // Epstein–Nesbet PT2 per root.
    let roots = energies.len();
    let mut numerators: BTreeMap<Config, Vec<f64>> = BTreeMap::new();
    for (n, h) in rows.iter().enumerate() {
        for (m, element) in h {
            if index.contains_key(m) {
                continue;
            }
            for (root, coefficient) in vectors[n].iter().enumerate() {
                let contribution = element * coefficient;
                if contribution.abs() > settings.pt2_threshold {
                    numerators
                        .entry(m.clone())
                        .or_insert_with(|| vec![0.0; roots])[root] += contribution;
                }
            }
        }
    }
    let mut pt2 = vec![0.0; roots];
    for (m, values) in &numerators {
        let diagonal = potential.diagonal(m);
        for root in 0..roots {
            if values[root] == 0.0 {
                continue;
            }
            let gap = energies[root] - diagonal;
            if gap == 0.0 {
                return Err(numeric(
                    "selected VCI perturbation",
                    format!("perturber {m:?} is degenerate with root {root}"),
                ));
            }
            pt2[root] += values[root] * values[root] / gap;
        }
    }
    Ok(BlockOutcome {
        space,
        energies,
        pt2,
        vectors,
        converged,
    })
}

/// Requested states, or more when a target configuration's diagonal lies
/// above that many others in the space.
fn roots_needed(
    settings: &Settings,
    space: &[Config],
    rows: &[BTreeMap<Config, f64>],
    targets: &[&Config],
) -> usize {
    let mut roots = settings.states;
    if !targets.is_empty() {
        let diagonal = |i: usize| rows[i].get(&space[i]).copied().unwrap_or(0.0);
        let highest = targets
            .iter()
            .filter_map(|t| space.iter().position(|c| c == *t))
            .map(diagonal)
            .fold(f64::NEG_INFINITY, f64::max);
        let below = (0..space.len()).filter(|i| diagonal(*i) <= highest).count();
        roots = roots.max(below + 2);
    }
    roots.min(space.len())
}

/// Lowest `roots` eigenpairs of the space's Hamiltonian; vectors returned per
/// configuration.
fn diagonalise(
    ctx: &Ctx,
    space: &[Config],
    index: &BTreeMap<Config, usize>,
    rows: &[BTreeMap<Config, f64>],
    roots: usize,
    settings: &Settings,
    guess: Option<&Vec<Vec<f64>>>,
) -> Result<(Vec<f64>, Vec<Vec<f64>>)> {
    let n = space.len();
    let sparse_rows: Vec<Vec<(usize, f64)>> = rows
        .iter()
        .map(|h| {
            h.iter()
                .filter_map(|(c, v)| index.get(c).map(|j| (*j, *v)))
                .collect()
        })
        .collect();
    if n <= DENSE_LIMIT {
        let mut matrix = Matrix::zeros(n, n);
        for (i, r) in sparse_rows.iter().enumerate() {
            for (j, v) in r {
                matrix.set(*j, i, *v);
            }
        }
        ho::symmetrize(&mut matrix);
        let (values, vectors) = eigh_scaled(ctx, &matrix)?;
        let energies = values[..roots].to_vec();
        let out = (0..n)
            .map(|i| (0..roots).map(|r| vectors.get(i, r)).collect())
            .collect();
        return Ok((energies, out));
    }
    davidson(ctx, &sparse_rows, roots, settings.residual_tolerance, guess)
}

/// `y = H x` for the sparse rows (row `i` lists `(j, H_ji)`; `H` symmetric up
/// to round-off, so the columns are symmetrised by averaging both orders).
fn multiply(rows: &[Vec<(usize, f64)>], x: &[f64]) -> Vec<f64> {
    let mut y = vec![0.0; x.len()];
    for (i, r) in rows.iter().enumerate() {
        for (j, v) in r {
            y[*j] += 0.5 * v * x[i];
            y[i] += 0.5 * v * x[*j];
        }
    }
    y
}

/// Block Davidson for the lowest `roots` eigenpairs.
#[allow(
    clippy::too_many_lines,
    clippy::needless_range_loop,
    reason = "the subspace build, Ritz extraction, restart and expansion read best as one indexed loop"
)]
fn davidson(
    ctx: &Ctx,
    rows: &[Vec<(usize, f64)>],
    roots: usize,
    tolerance: f64,
    guess: Option<&Vec<Vec<f64>>>,
) -> Result<(Vec<f64>, Vec<Vec<f64>>)> {
    let n = rows.len();
    let diagonal: Vec<f64> = rows
        .iter()
        .enumerate()
        .map(|(i, r)| r.iter().find(|(j, _)| *j == i).map_or(0.0, |(_, v)| *v))
        .collect();
    let max_basis = (8 * roots + 40).min(n);
    let mut basis: Vec<Vec<f64>> = Vec::new();
    // Normalised before orthogonalisation, so the acceptance test is
    // relative: a correction dominated by directions already in the basis
    // still contributes its new part.
    let add = |basis: &mut Vec<Vec<f64>>, mut v: Vec<f64>| -> bool {
        let start = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        if !start.is_finite() || start == 0.0 {
            return false;
        }
        for x in &mut v {
            *x /= start;
        }
        for _ in 0..2 {
            for b in basis.iter() {
                let overlap: f64 = b.iter().zip(&v).map(|(x, y)| x * y).sum();
                for (vi, bi) in v.iter_mut().zip(b) {
                    *vi -= overlap * bi;
                }
            }
        }
        let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        if norm < 1e-12 {
            return false;
        }
        for x in &mut v {
            *x /= norm;
        }
        basis.push(v);
        true
    };
    if let Some(guess) = guess {
        for r in 0..roots.min(guess.first().map_or(0, Vec::len)) {
            let v: Vec<f64> = guess.iter().map(|row| row[r]).collect();
            add(&mut basis, v);
        }
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|a, b| diagonal[*a].total_cmp(&diagonal[*b]).then(a.cmp(b)));
    for i in order {
        if basis.len() >= (roots + roots.min(8)).min(n) {
            break;
        }
        let mut v = vec![0.0; n];
        v[i] = 1.0;
        add(&mut basis, v);
    }
    let mut products: Vec<Vec<f64>> = basis.iter().map(|b| multiply(rows, b)).collect();
    for _ in 0..500 {
        ctx.check_cancelled()?;
        let k = basis.len();
        let mut subspace = Matrix::zeros(k, k);
        for a in 0..k {
            for b in a..k {
                let value: f64 = basis[a].iter().zip(&products[b]).map(|(x, y)| x * y).sum();
                subspace.set(a, b, value);
                subspace.set(b, a, value);
            }
        }
        let (theta, y) = eigh_scaled(ctx, &subspace)?;
        let mut ritz = Vec::with_capacity(roots);
        let mut residuals = Vec::with_capacity(roots);
        let mut done = true;
        for r in 0..roots {
            let mut x = vec![0.0; n];
            let mut ax = vec![0.0; n];
            for a in 0..k {
                let c = y.get(a, r);
                for i in 0..n {
                    x[i] += c * basis[a][i];
                    ax[i] += c * products[a][i];
                }
            }
            let residual: Vec<f64> = ax.iter().zip(&x).map(|(a, b)| a - theta[r] * b).collect();
            let norm = residual.iter().map(|v| v * v).sum::<f64>().sqrt();
            if norm > tolerance {
                done = false;
            }
            ritz.push(x);
            residuals.push((norm, residual));
        }
        if done {
            let vectors = (0..n)
                .map(|i| ritz.iter().map(|x| x[i]).collect())
                .collect();
            return Ok((theta[..roots].to_vec(), vectors));
        }
        if k + roots > max_basis {
            basis.clear();
            for x in &ritz {
                add(&mut basis, x.clone());
            }
            products = basis.iter().map(|b| multiply(rows, b)).collect();
            continue;
        }
        let mut grew = false;
        for (r, (norm, residual)) in residuals.into_iter().enumerate() {
            if norm <= tolerance {
                continue;
            }
            let t: Vec<f64> = residual
                .iter()
                .zip(&diagonal)
                .map(|(v, d)| {
                    let denominator = theta[r] - d;
                    if denominator.abs() < 1e-8 {
                        v / 1e-8_f64.copysign(denominator)
                    } else {
                        v / denominator
                    }
                })
                .collect();
            if add(&mut basis, t) {
                let newest = multiply(rows, &basis[basis.len() - 1]);
                products.push(newest);
                grew = true;
            }
        }
        if !grew {
            break;
        }
    }
    Err(numeric(
        "selected VCI Davidson",
        format!("the lowest {roots} roots did not converge to a residual of {tolerance:e} cm⁻¹"),
    ))
}

/// The largest configurations of one vector.
fn contributions(space: &[Config], coefficients: &[f64]) -> Vec<Contribution> {
    let mut order: Vec<usize> = (0..coefficients.len()).collect();
    order.sort_by(|a, b| {
        let (wa, wb) = (coefficients[*a].powi(2), coefficients[*b].powi(2));
        wb.total_cmp(&wa).then(space[*a].cmp(&space[*b]))
    });
    order
        .into_iter()
        .take(REPORTED_CONTRIBUTIONS)
        .map(|i| Contribution {
            occupation: sparse::quanta(&space[i]),
            weight: coefficients[i].powi(2),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::anharmonic::force_field::QuarticForceField;
    use crate::anharmonic::{vci, watson};

    fn field() -> QuarticForceField {
        QuarticForceField::new(
            &[1600.0, 3650.0, 3750.0],
            &[
                ([0, 0, 0], -60.0),
                ([0, 0, 1], 90.0),
                ([0, 1, 1], -150.0),
                ([0, 2, 2], -140.0),
                ([1, 1, 1], -300.0),
                ([1, 2, 2], -290.0),
            ],
            &[
                ([0, 0, 0, 0], 20.0),
                ([1, 1, 1, 1], 140.0),
                ([2, 2, 2, 2], 130.0),
                ([1, 1, 2, 2], 135.0),
                ([0, 0, 1, 1], -30.0),
            ],
        )
        .unwrap()
    }

    /// With a vanishing threshold the selected space is the dense space and
    /// the energies are the dense VCI's.
    #[test]
    fn a_vanishing_threshold_reproduces_dense_vci() {
        let ctx = Ctx::new();
        let h = watson::from_force_field(&field(), &[8, 6, 6]).unwrap();
        let dense = vci::run(
            &ctx,
            &h,
            None,
            &vci::Settings {
                max_total_quanta: 5,
                states: 6,
                convergence_levels: 1,
                ..vci::Settings::default()
            },
        )
        .unwrap();
        let selected = run(
            &ctx,
            &h,
            &Settings {
                states: 6,
                selection_threshold: 1e-12,
                pt2_threshold: 1e-12,
                max_total_quanta: 5,
                ..Settings::default()
            },
        )
        .unwrap();
        assert!(selected.converged);
        for (a, b) in dense.states.iter().zip(&selected.states) {
            assert!(
                (a.energy - b.energy).abs() < 1e-7,
                "{} {}",
                a.energy,
                b.energy
            );
        }
        assert!(selected.states.iter().all(|s| s.pt2.abs() < 1e-9));
    }

    /// The parities of a water-like force field (mode 2 antisymmetric) are
    /// the single grading {2}, and blocking finds the same levels.
    #[test]
    fn force_field_parities_block_without_changing_levels() {
        let ctx = Ctx::new();
        let h = watson::from_force_field(&field(), &[8, 6, 6]).unwrap();
        let potential = Potential::from_monomials(h.harmonic(), h.terms());
        let found = parities(3, potential.cubic.iter().chain(&potential.quartic));
        assert_eq!(found, vec![0b100]);
        let common = Settings {
            states: 6,
            selection_threshold: 1e-12,
            pt2_threshold: 1e-12,
            max_total_quanta: 5,
            ..Settings::default()
        };
        let plain = run(&ctx, &h, &common).unwrap();
        let blocked = run(
            &ctx,
            &h,
            &Settings {
                symmetry_tolerance: Some(1e-9),
                ..common
            },
        )
        .unwrap();
        assert_eq!(blocked.parities, 1);
        assert_eq!(blocked.blocks, 2);
        for (a, b) in plain.states.iter().zip(&blocked.states) {
            assert!((a.energy - b.energy).abs() < 1e-7);
        }
    }

    #[test]
    fn davidson_agrees_with_dense_diagonalisation() {
        let ctx = Ctx::new();
        // A diagonally dominant symmetric band matrix.
        let n = 60;
        let rows: Vec<Vec<(usize, f64)>> = (0..n)
            .map(|i| {
                let mut r = vec![(i, 100.0 * i as f64 + 10.0)];
                if i + 1 < n {
                    r.push((i + 1, 7.0));
                }
                if i > 0 {
                    r.push((i - 1, 7.0));
                }
                if i + 3 < n {
                    r.push((i + 3, -2.0));
                }
                if i >= 3 {
                    r.push((i - 3, -2.0));
                }
                r
            })
            .collect();
        let mut dense = Matrix::zeros(n, n);
        for (i, r) in rows.iter().enumerate() {
            for (j, v) in r {
                dense.set(*j, i, *v);
            }
        }
        let (exact, _) = eigh_scaled(&ctx, &dense).unwrap();
        let (found, _) = davidson(&ctx, &rows, 4, 1e-8, None).unwrap();
        for r in 0..4 {
            assert!((exact[r] - found[r]).abs() < 1e-9);
        }
    }
}
