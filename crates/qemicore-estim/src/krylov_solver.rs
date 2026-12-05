//! A quantum impurity and active-space solver behind the solver seam of
//! `qemicore_wannier::solver`: quantum
//! Krylov diagonalisation of the Jordan–Wigner Hamiltonian on the statevector
//! simulator, for the ground state, the lowest states of a sector, the
//! one-body density matrix, double occupancies and the Green's function.
//!
//! # The method
//!
//! The integrals of the [`Problem`] are mapped to qubits by
//! [`qemicore_ops::jordan_wigner::hamiltonian`] — spin orbital `2p + σ` is
//! qubit `2p + σ`, as everywhere in this crate — and every quantity is
//! obtained from real-time Krylov spaces `{U^k |ψ_m⟩}` with
//! `U = e^{−iHτ}` (the [`crate::krylov`] basis, with several references for
//! excited states): the overlap and Hamiltonian matrices of the space are
//! formed and the thresholded generalised eigenproblem of
//! [`crate::subspace::solve`] is solved for the Ritz pairs.
//!
//! - **References.** For a sector `(N↑, N↓)` the references are Slater
//!   determinants in the eigenbasis of the one-body matrix `h`: the aufbau
//!   determinant for a ground state, and for the `k` lowest states of a sector
//!   the `k + 1` determinants of lowest orbital-energy sum, so that open-shell
//!   determinants put the triplet's `S_z = 0` member in the space. Each is
//!   prepared directly as a statevector; the Givens network that prepares it
//!   on a device is not built here.
//! - **Ground state.** Grand-canonically every sector with
//!   `N↑ − N↓ ∈ {0, 1}` is searched, as exact diagonalisation searches them,
//!   and sectors whose lowest Ritz value lies within the degeneracy tolerance
//!   of the lowest are averaged with equal weight. The Ritz vector
//!   `|Ψ⟩ = Σ_j c_j U^{k_j}|ψ_{m_j}⟩` is assembled on the simulator.
//! - **Density matrix and double occupancy** are expectation values on `|Ψ⟩`.
//!   On a device they are the transition elements
//!   `Σ_jk c̄_j c_k ⟨U^{k_j}ψ|P|U^{k_k}ψ⟩`, Hadamard tests of the words
//!   `(U†)^j P U^k` of [`crate::hadamard_test`]; here they are read off the
//!   simulated state.
//! - **Green's function.** For each spin, the particle part from
//!   `|χ⟩ = d†_σ|Ψ⟩` and the hole part from `d_σ|Ψ⟩` each span one more Krylov
//!   space in the neighbouring sector, and with its Ritz pairs `(E_i, c_i)`
//!   the resolvent projected on it is the pole sum
//!
//!   ```text
//!   ⟨χ|(z − H)⁻¹|χ⟩ ≈ ⟨χ|χ⟩ Σ_i |c_i† S e₀|² / (z − E_i),
//!   ```
//!
//!   evaluated at `z = iω_n + E₀` (particle) or `−z + E₀` (hole) — the Lehmann
//!   sum of the Ritz poles, exact when the space holds the cyclic subspace of
//!   `χ`. The residues add up to the part of `χ` the kept space holds; the
//!   zeroth-moment defect `|Σ_parts ⟨χ|χ⟩ Σ_i r_i − 1|` is reported. On a
//!   device the elements are Hadamard tests with a ladder operator — two
//!   Pauli strings — on each side of a power of `U`; this is research, and
//!   the circuits are counted, not built.
//!
//! # Error budget
//!
//! This is **exact-statevector mode**: every matrix element is the exact
//! expectation value of the simulated state, so there is no shot noise, and
//! the circuits a device would run are counted ([`Cost`]) but not sampled.
//! What remains is stated in [`Solution::errors`]:
//!
//! - `solver.residual` (bound): the largest `‖HΨ − EΨ‖` of the states
//!   returned — the Weinstein distance to an eigenvalue, which on a device is
//!   the energy variance;
//! - `krylov.convergence` (heuristic): how much the last direction kept
//!   lowered the ground state's Ritz value, and the directions the overlap
//!   threshold dropped;
//! - `krylov.trotter` (bound, product formula only): the measured distance
//!   of the step to `e^{−iHτ}` — a statement about the basis, not an additive
//!   error, since every Ritz value is a Rayleigh quotient of `H` itself — and
//!   the weight the formula leaks out of the sector;
//! - `green.krylov` (measured): the zeroth-moment defect;
//! - `sampling.shots` and `krylov.reference` (heuristic, no number): that no
//!   shot was sampled, and that a state orthogonal to every reference is not
//!   found.
//!
//! The exact evolution is an **oracle** ([`crate::exact`]): it diagonalises
//! the `2^q`-dimensional Hamiltonian classically and is what makes the
//! comparison with exact diagonalisation a test of the algorithm apart from
//! its product formula. [`Evolution::Trotter`] runs the product formula of
//! `qemicore_qir::trotter` gate by gate instead.
//!
//! # What is not here
//!
//! - No finite temperature: thermal-state preparation is not implemented, and
//!   [`Solver::admits`] refuses it by name — the registry then falls back to
//!   the classical default, which does it by a Lehmann sum.
//! - No shot sampling, and no circuit for the reference determinants, the
//!   Ritz-vector observables or the Green's-function elements.
//! - No more than [`MAX_QUBITS`] qubits (the exact oracle's ceiling), and the
//!   default budget is [`DEFAULT_QUBITS`].
//! - A degeneracy inside one sector is not resolved beyond what the
//!   references span.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_corr::casci::Sector;
use qemicore_ops::complex::inner;
use qemicore_ops::jordan_wigner;
use qemicore_ops::{Complex, PauliString, PauliSum};
use qemicore_qir::circuit::Circuit;
use qemicore_qir::trotter::{Options as TrotterOptions, ProductFormula};
use qemicore_qir::unitary;
use qemicore_sim::statevector::{self, Statevector};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::linalg;
use qemicore_tensor::workspace::Reservation;
use qemicore_wannier::model::{Basis, ErrorTerm};
use qemicore_wannier::solver::{
    Green, Identity, Particles, Problem, Solution, Solver, SolverKind, State, Temperature,
};

use crate::exact::{MAX_EXACT_QUBITS, Spectrum};
use crate::hadamard_test::Evolution;
use crate::solver::{Cost, TrotterTerm};
use crate::subspace;

/// Most qubits: the ceiling of the exact-evolution oracle.
pub const MAX_QUBITS: usize = MAX_EXACT_QUBITS;

/// The default qubit budget: an impurity and three bath levels.
pub const DEFAULT_QUBITS: usize = 8;

/// The time step of a space in a sector is this fraction of `2π` over the
/// width of Gershgorin's interval for the sector's block of `H`: the
/// eigenphases `Eτ` of the sector then fill most of the circle — which keeps
/// the Krylov vectors as far from dependent as the spectrum allows — and two
/// eigenvalues never alias.
pub const TIME_FRACTION: f64 = 0.9;

/// Krylov vectors per state of the sector, unless the settings cap them:
/// a real-time basis of exactly the cyclic subspace's dimension is close to
/// dependent wherever two eigenphases are close, and sampling the time axis
/// twice as often keeps the small directions above the threshold.
pub const OVERSAMPLING: usize = 2;

/// The identity the solver reports.
pub const IDENTITY: Identity = Identity {
    name: "quantum Krylov",
    module: "qemicore_estim::krylov_solver",
    kind: SolverKind::QuantumSimulated,
};

/// Settings of the solver.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    /// The qubit budget: problems of more spin orbitals are refused before
    /// any work. At most [`MAX_QUBITS`].
    pub max_qubits: usize,
    /// How `e^{−iHτ}` is realised: the exact oracle or a product formula.
    pub evolution: Evolution,
    /// Most Krylov vectors of one space; `None` takes [`OVERSAMPLING`] times
    /// the sector's dimension — in exact arithmetic the sector's dimension is
    /// enough for the whole cyclic subspace. Capped at
    /// [`subspace::MAX_DIMENSION`].
    pub dimension: Option<usize>,
    /// Relative threshold on the overlap eigenvalues.
    pub threshold: f64,
    /// Sectors whose lowest energy is within this of the lowest, relative to
    /// `max(1, |E|)`, are averaged with it.
    pub degeneracy_tolerance: f64,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            max_qubits: DEFAULT_QUBITS,
            evolution: Evolution::Exact,
            dimension: None,
            threshold: subspace::DEFAULT_THRESHOLD,
            degeneracy_tolerance: 1e-8,
        }
    }
}

impl Settings {
    fn validate(&self) -> Result<()> {
        let trotter_ok = match self.evolution {
            Evolution::Exact => true,
            Evolution::Trotter { order, steps } => order >= 1 && steps >= 1,
        };
        if self.max_qubits == 0
            || self.max_qubits > MAX_QUBITS
            || self.dimension == Some(0)
            || !(0.0..1.0).contains(&self.threshold)
            || !(self.degeneracy_tolerance.is_finite() && self.degeneracy_tolerance >= 0.0)
            || !trotter_ok
        {
            return Err(invalid(format!(
                "the qubit budget must lie in 1..={MAX_QUBITS}, a Krylov dimension be at least \
                 one, the threshold lie in [0, 1), the degeneracy tolerance be finite and not \
                 negative, and a product formula have an order and steps"
            )));
        }
        Ok(())
    }
}

/// Quantum Krylov diagonalisation behind [`Solver`].
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct QuantumKrylov(pub Settings);

impl Solver for QuantumKrylov {
    fn identity(&self) -> Identity {
        IDENTITY
    }

    fn admits(&self, problem: &Problem) -> Result<()> {
        admit(problem, &self.0)
    }

    fn solve(&self, ctx: &Ctx, problem: &Problem) -> Result<Solution> {
        run(ctx, problem, self.0)
    }
}

fn invalid(message: String) -> QError {
    QError::InvalidInput {
        field: "estim.krylov_solver".into(),
        message,
    }
}

fn numeric(message: String) -> QError {
    QError::Numeric {
        operation: "estim/krylov_solver".into(),
        message,
    }
}

/// Refuse by name what the solver does not do, before any work.
fn admit(problem: &Problem, settings: &Settings) -> Result<()> {
    problem.validate()?;
    settings.validate()?;
    if let Temperature::Finite { beta } = problem.temperature {
        return Err(QError::Unsupported {
            what: format!(
                "quantum Krylov at a finite temperature (beta = {beta}): thermal-state \
                 preparation is not implemented"
            ),
            hint: Some(
                "the classical default solves it by a Lehmann sum over thermal states \
                 (qemicore_wannier::active_ed::thermal)"
                    .into(),
            ),
        });
    }
    let qubits = 2 * problem.orbitals();
    if qubits > settings.max_qubits {
        return Err(QError::Unsupported {
            what: format!(
                "{} orbitals on the statevector simulator: {qubits} qubits against a budget of {}",
                problem.orbitals(),
                settings.max_qubits
            ),
            hint: Some(format!(
                "the exact-evolution oracle stops at {MAX_QUBITS} qubits; use a smaller active \
                 space or bath"
            )),
        });
    }
    if matches!(problem.particles, Particles::GrandCanonical) && problem.request.states > 1 {
        return Err(QError::Unsupported {
            what: format!(
                "{} states of a grand-canonical problem: excited states are returned for a fixed \
                 sector only",
                problem.request.states
            ),
            hint: Some("name the sector".into()),
        });
    }
    Ok(())
}

/// `C(n, k)`.
fn binomial(n: usize, k: usize) -> usize {
    if k > n {
        return 0;
    }
    let k = k.min(n - k);
    (1..=k).fold(1, |count, i| count * (n - k + i) / i)
}

fn sector_dimension(orbitals: usize, sector: Sector) -> usize {
    binomial(orbitals, sector.alpha) * binomial(orbitals, sector.beta)
}

/// `a†_j` (`create`) or `a_j` on a statevector, with the Jordan–Wigner sign
/// of the occupied spin orbitals below `j`.
fn ladder(state: &[Complex], j: usize, create: bool) -> Vec<Complex> {
    let bit = 1_usize << j;
    let mut out = vec![Complex::ZERO; state.len()];
    for (index, amplitude) in state.iter().enumerate() {
        if (index & bit != 0) == create || (amplitude.re == 0.0 && amplitude.im == 0.0) {
            continue;
        }
        let sign = if (index & (bit - 1)).count_ones().is_multiple_of(2) {
            1.0
        } else {
            -1.0
        };
        out[index ^ bit] += amplitude.scale(sign);
    }
    out
}

fn norm(state: &[Complex]) -> f64 {
    inner(state, state).re.max(0.0).sqrt()
}

/// How `U = e^{−iHτ}` is applied.
enum Propagator<'a> {
    /// The exact oracle.
    Exact(&'a Spectrum),
    /// The product formula, lowered once per time step and simulated gate by
    /// gate.
    Formula {
        qubits: usize,
        options: TrotterOptions,
        /// The lowered step of each time step met, by the bits of the time.
        steps: Vec<(u64, Circuit)>,
    },
}

/// The Hamiltonian, its propagator and what is accounted.
struct Machine<'a> {
    hamiltonian: &'a PauliSum,
    spectrum: &'a Spectrum,
    propagator: Propagator<'a>,
    orbitals: usize,
    strings: u64,
    threshold: f64,
    cap: usize,
    cost: Cost,
    /// The worst product-formula term over the steps lowered.
    trotter: Option<TrotterTerm>,
}

/// The Ritz pairs of one Krylov space.
struct Ritz {
    energies: Vec<f64>,
    /// Normalised Ritz vectors, in the order of the energies.
    vectors: Vec<Vec<Complex>>,
    /// `|⟨v_i|φ₀⟩|²` for the first reference `φ₀`.
    residues: Vec<f64>,
    dimension: usize,
    dropped: usize,
    /// How much the last direction kept lowered the lowest Ritz value.
    last_step: f64,
}

/// Gershgorin's interval for the spectrum of `hamiltonian` restricted to
/// `sector`: every row of the sector's block, from the Pauli strings applied
/// to its basis states. A classical bound, `O(strings)` per row.
fn gershgorin(hamiltonian: &PauliSum, orbitals: usize, sector: Sector) -> (f64, f64) {
    let (mut low, mut high) = (f64::INFINITY, f64::NEG_INFINITY);
    let mut row: Vec<Complex> = vec![Complex::ZERO; 1 << (2 * orbitals)];
    for index in 0..row.len() {
        let alpha = (0..orbitals).filter(|p| index >> (2 * p) & 1 == 1).count();
        let beta = (0..orbitals)
            .filter(|p| index >> (2 * p + 1) & 1 == 1)
            .count();
        if alpha != sector.alpha || beta != sector.beta {
            continue;
        }
        let mut touched = Vec::new();
        for (string, c) in hamiltonian.terms() {
            let (phase, target) = string.apply_basis(index as u64);
            #[allow(
                clippy::cast_possible_truncation,
                reason = "a basis index of at most MAX_QUBITS bits"
            )]
            let target = target as usize;
            row[target] += *c * phase;
            touched.push(target);
        }
        let centre = row[index].re;
        let mut radius = 0.0;
        touched.sort_unstable();
        touched.dedup();
        for &target in &touched {
            if target != index {
                radius += row[target].abs();
            }
            row[target] = Complex::ZERO;
        }
        low = low.min(centre - radius);
        high = high.max(centre + radius);
    }
    (low, high)
}

impl Machine<'_> {
    /// The time step for a space in `sector`: [`TIME_FRACTION`] of `2π` over
    /// the width of Gershgorin's interval, so that the eigenphases of the
    /// sector fill most of the circle without aliasing.
    fn time_step(&self, sector: Sector) -> f64 {
        let (low, high) = gershgorin(self.hamiltonian, self.orbitals, sector);
        let width = high - low;
        if width.is_finite() && width > 0.0 {
            TIME_FRACTION * 2.0 * std::f64::consts::PI / width
        } else {
            1.0
        }
    }

    /// `U = e^{−iH·time}` applied to `state`.
    fn evolve(&mut self, ctx: &Ctx, state: &[Complex], time: f64) -> Result<Vec<Complex>> {
        let (qubits, options, steps) = match &mut self.propagator {
            Propagator::Exact(spectrum) => return spectrum.evolve(state, time),
            Propagator::Formula {
                qubits,
                options,
                steps,
            } => (*qubits, *options, steps),
        };
        let key = time.to_bits();
        let slot = if let Some(slot) = steps.iter().position(|(bits, _)| *bits == key) {
            slot
        } else {
            let formula = ProductFormula::new(self.hamiltonian, time, options)?;
            let step = formula.lower(ctx, false)?;
            if qubits <= unitary::MAX_MATRIX_QUBITS {
                let matrix = unitary::matrix(ctx, &step)?;
                let term = TrotterTerm::new(
                    self.spectrum.distance_to_evolution(ctx, &matrix, time)?,
                    time,
                );
                if self
                    .trotter
                    .is_none_or(|worst| term.unitary_distance > worst.unitary_distance)
                {
                    self.trotter = Some(term);
                }
            }
            steps.push((key, step));
            steps.len() - 1
        };
        let start = Statevector::from_amplitudes(qubits, state.to_vec())?;
        let simulation = statevector::Options {
            seed: Some(0),
            parallel_threshold_qubits: usize::MAX,
            ..statevector::Options::default()
        };
        Ok(
            statevector::evolve(ctx, start, &steps[slot].1, &simulation)?
                .state
                .amplitudes()
                .to_vec(),
        )
    }

    /// The Krylov space `{U^k ψ_m}`, `k < powers`, in `sector`, and its Ritz
    /// pairs.
    fn krylov(
        &mut self,
        ctx: &Ctx,
        sector: Sector,
        references: &[Vec<Complex>],
        powers: usize,
    ) -> Result<Ritz> {
        let time = self.time_step(sector);
        let mut basis: Vec<Vec<Complex>> = Vec::with_capacity(references.len() * powers);
        let mut depths = Vec::with_capacity(references.len() * powers);
        for reference in references {
            let mut current = reference.clone();
            for k in 0..powers {
                ctx.check_cancelled()?;
                if k > 0 {
                    current = self.evolve(ctx, &current, time)?;
                }
                basis.push(current.clone());
                depths.push(k as u64);
            }
        }
        let applied: Vec<Vec<Complex>> = basis
            .iter()
            .map(|v| self.hamiltonian.apply(v))
            .collect::<Result<_>>()?;
        let d = basis.len();
        let mut s = Matrix::zeros(d, d);
        let mut h = Matrix::zeros(d, d);
        for i in 0..d {
            for j in 0..d {
                s.set(i, j, inner(&basis[i], &basis[j]));
                h.set(i, j, inner(&basis[i], &applied[j]));
            }
        }
        // The circuits a device would run: by the Toeplitz structure for one
        // reference under the exact evolution, pair by pair otherwise.
        if matches!(self.propagator, Propagator::Exact(_)) && references.len() == 1 {
            for m in 0..powers as u64 {
                for _ in 0..=self.strings {
                    self.record(m, time);
                }
            }
        } else {
            for i in 0..d {
                for j in i..d {
                    for _ in 0..=self.strings {
                        self.record(depths[i] + depths[j], time);
                    }
                }
            }
        }
        let solved = subspace::solve(ctx, &h, &s, self.threshold)?;
        let mut vectors = Vec::with_capacity(solved.energies.len());
        let mut residues = Vec::with_capacity(solved.energies.len());
        for column in 0..solved.energies.len() {
            let mut state = vec![Complex::ZERO; basis[0].len()];
            let mut overlap = Complex::ZERO;
            for (j, vector) in basis.iter().enumerate() {
                let c = solved.vectors.get(j, column);
                for (x, y) in state.iter_mut().zip(vector) {
                    *x += c * *y;
                }
                overlap += c.conj() * s.get(j, 0);
            }
            let size = norm(&state);
            if !(size.is_finite() && size > 0.0) {
                return Err(numeric("a Ritz vector vanished".into()));
            }
            for x in &mut state {
                *x = x.scale(1.0 / size);
            }
            vectors.push(state);
            residues.push(overlap.norm_sqr());
        }
        let rung = |kept: usize| {
            solved
                .ladder
                .iter()
                .find(|r| r.kept == kept)
                .map(|r| r.energy)
        };
        let last_step = match (rung(solved.kept), rung(solved.kept.saturating_sub(1))) {
            (Some(at), Some(before)) => before - at,
            _ => 0.0,
        };
        Ok(Ritz {
            energies: solved.energies.clone(),
            vectors,
            residues,
            dimension: d,
            dropped: solved.dropped.len(),
            last_step,
        })
    }

    /// Account the two quadratures of one Hadamard test of `depth` powers
    /// of a step of `time`.
    fn record(&mut self, depth: u64, time: f64) {
        let total = depth as f64 * time.abs();
        self.cost.record(depth, total, 0);
        self.cost.record(depth, total, 0);
    }

    /// Krylov vectors for a space in a sector of `dimension` states.
    fn powers(&self, dimension: usize, references: usize) -> usize {
        let total = self.cap.min(OVERSAMPLING * dimension.max(1));
        let per = total.div_ceil(references.max(1));
        per.min(subspace::MAX_DIMENSION / references.max(1)).max(1)
    }
}

/// Slater determinants in the eigenbasis of `orbitals` (column `i` of an
/// `n × n` matrix, energies ascending) with `sector`'s particles: the
/// `count` of lowest orbital-energy sum, ties in a fixed order, as
/// statevectors over `2n` qubits.
fn references(
    energies: &[f64],
    orbitals: &Matrix<f64>,
    sector: Sector,
    count: usize,
) -> Vec<Vec<Complex>> {
    let n = energies.len();
    let subsets = |k: usize| -> Vec<u64> {
        (0..1_u64 << n)
            .filter(|m| m.count_ones() as usize == k)
            .collect()
    };
    let sum = |mask: u64| -> f64 {
        (0..n)
            .filter(|&i| mask >> i & 1 == 1)
            .fold(0.0, |acc, i| acc + energies[i])
    };
    let mut pairs: Vec<(f64, u64, u64)> = Vec::new();
    for &a in &subsets(sector.alpha) {
        for &b in &subsets(sector.beta) {
            pairs.push((sum(a) + sum(b), a, b));
        }
    }
    pairs.sort_by(|x, y| {
        x.0.total_cmp(&y.0)
            .then_with(|| x.1.cmp(&y.1))
            .then_with(|| x.2.cmp(&y.2))
    });
    let mut out = Vec::new();
    for &(_, a, b) in pairs.iter().take(count) {
        let mut state = vec![Complex::ZERO; 1 << (2 * n)];
        state[0] = Complex::ONE;
        for (spin, mask) in [(0, a), (1, b)] {
            for i in (0..n).filter(|&i| mask >> i & 1 == 1) {
                let mut next = vec![Complex::ZERO; state.len()];
                for p in 0..n {
                    let c = orbitals.get(p, i);
                    if c == 0.0 {
                        continue;
                    }
                    for (x, y) in next.iter_mut().zip(ladder(&state, 2 * p + spin, true)) {
                        *x += y.scale(c);
                    }
                }
                state = next;
            }
        }
        let size = norm(&state);
        for x in &mut state {
            *x = x.scale(1.0 / size);
        }
        out.push(state);
    }
    out
}

/// `⟨S²⟩ = ⟨S₋S₊⟩ + ⟨S_z²⟩ + ⟨S_z⟩` of a statevector over `n` orbitals.
fn spin_squared(state: &[Complex], n: usize) -> f64 {
    let mut raised = vec![Complex::ZERO; state.len()];
    for p in 0..n {
        let lowered = ladder(&ladder(state, 2 * p + 1, false), 2 * p, true);
        for (x, y) in raised.iter_mut().zip(lowered) {
            *x += y;
        }
    }
    let (mut sz, mut sz2) = (0.0, 0.0);
    for (index, amplitude) in state.iter().enumerate() {
        let mut m = 0.0;
        for p in 0..n {
            m += 0.5 * (((index >> (2 * p)) & 1) as f64 - ((index >> (2 * p + 1)) & 1) as f64);
        }
        sz += amplitude.norm_sqr() * m;
        sz2 += amplitude.norm_sqr() * m * m;
    }
    inner(&raised, &raised).re + sz2 + sz
}

/// The weight of a statevector outside `sector`.
fn leakage(state: &[Complex], n: usize, sector: Sector) -> f64 {
    let mut out = 0.0;
    for (index, amplitude) in state.iter().enumerate() {
        let alpha = (0..n).filter(|p| index >> (2 * p) & 1 == 1).count();
        let beta = (0..n).filter(|p| index >> (2 * p + 1) & 1 == 1).count();
        if alpha != sector.alpha || beta != sector.beta {
            out += amplitude.norm_sqr();
        }
    }
    out
}

/// A state found, with its sector and vector.
struct Found {
    sector: Sector,
    energy: f64,
    vector: Vec<Complex>,
}

/// Solve `problem` by quantum Krylov diagonalisation (see the module docs).
///
/// # Errors
/// [`QError::InvalidInput`] for a malformed problem or settings;
/// [`QError::Unsupported`] for a finite temperature, more qubits than the
/// budget and excited states of a grand-canonical problem; the refusals of
/// [`crate::subspace::solve`] and of the oracle; [`QError::Numeric`] for a
/// Green's function that is not finite; [`QError::MemoryExceeded`];
/// [`QError::Cancelled`].
#[allow(
    clippy::too_many_lines,
    reason = "one recipe: map, search the sectors, read the observables, the Green's function, \
              the terms"
)]
pub fn run(ctx: &Ctx, problem: &Problem, settings: Settings) -> Result<Solution> {
    let ctx = ctx.child("estim/krylov_solver");
    ctx.check_cancelled()?;
    admit(problem, &settings)?;
    let n = problem.orbitals();
    let qubits = 2 * n;
    let dim = 1_usize << qubits;
    let request = &problem.request;
    let h = &problem.hamiltonian;
    let hamiltonian = jordan_wigner::hamiltonian(&h.one_body, &h.two_body)?;
    // The Krylov vectors and their images under H, at most two spaces' worth.
    let _workspace = Reservation::new(
        &ctx,
        4 * (subspace::MAX_DIMENSION as u64) * (dim as u64) * 16,
    )?;
    let spectrum = Spectrum::new(&ctx, &hamiltonian)?;
    let strings = hamiltonian
        .terms()
        .filter(|(string, _)| **string != PauliString::IDENTITY)
        .count() as u64;
    let propagator = match settings.evolution {
        Evolution::Exact => Propagator::Exact(&spectrum),
        Evolution::Trotter { order, steps } => Propagator::Formula {
            qubits,
            options: TrotterOptions { order, steps },
            steps: Vec::new(),
        },
    };
    let mut machine = Machine {
        hamiltonian: &hamiltonian,
        spectrum: &spectrum,
        propagator,
        orbitals: n,
        strings,
        threshold: settings.threshold,
        cap: settings
            .dimension
            .unwrap_or(subspace::MAX_DIMENSION)
            .min(subspace::MAX_DIMENSION),
        cost: Cost::default(),
        trotter: None,
    };
    let (orbital_energies, orbitals) = linalg::eigh(&ctx, &h.one_body)?;

    // The sectors searched and the states found.
    let candidates: Vec<Sector> = match problem.particles {
        Particles::Sector(sector) => vec![sector],
        Particles::GrandCanonical => (0..=2 * n)
            .map(|electrons| Sector {
                alpha: electrons.div_ceil(2),
                beta: electrons / 2,
            })
            .collect(),
    };
    let wanted = request.states;
    let mut lowest_per_sector: Vec<Found> = Vec::new();
    let mut excited: Vec<Found> = Vec::new();
    let mut ground_shift = (0.0_f64, 0_usize);
    let mut largest = 0;
    for &sector in &candidates {
        let size = sector_dimension(n, sector);
        let count = if wanted > 1 {
            (wanted + 1).min(size)
        } else {
            1
        };
        let refs = references(&orbital_energies, &orbitals, sector, count);
        let powers = machine.powers(size, refs.len());
        let ritz = machine.krylov(&ctx, sector, &refs, powers)?;
        largest = largest.max(ritz.dimension);
        let Some(&energy) = ritz.energies.first() else {
            return Err(numeric("a Krylov space returned no Ritz value".into()));
        };
        let previous = lowest_per_sector
            .iter()
            .fold(f64::INFINITY, |m, f| m.min(f.energy));
        if energy < previous {
            ground_shift = (ritz.last_step, ritz.dropped);
        }
        if let Particles::Sector(_) = problem.particles {
            for (k, vector) in ritz.vectors.iter().enumerate().take(wanted) {
                excited.push(Found {
                    sector,
                    energy: ritz.energies[k],
                    vector: vector.clone(),
                });
            }
        }
        lowest_per_sector.push(Found {
            sector,
            energy,
            vector: ritz.vectors[0].clone(),
        });
    }
    let energy = lowest_per_sector
        .iter()
        .fold(f64::INFINITY, |m, f| m.min(f.energy));
    let window = settings.degeneracy_tolerance * energy.abs().max(1.0);
    let grounds: Vec<&Found> = lowest_per_sector
        .iter()
        .filter(|f| f.energy - energy <= window)
        .collect();
    let share = 1.0 / grounds.len() as f64;

    // The states returned and the eigen-residual of each.
    let returned: Vec<&Found> = if excited.is_empty() {
        vec![grounds[0]]
    } else {
        excited.iter().collect()
    };
    let mut residual = 0.0_f64;
    let mut leaked = 0.0_f64;
    let mut states = Vec::with_capacity(returned.len());
    for found in returned.iter().chain(grounds.iter()) {
        let applied = hamiltonian.apply(&found.vector)?;
        let mut size = 0.0_f64;
        for (x, y) in applied.iter().zip(&found.vector) {
            size = size.hypot((*x - y.scale(found.energy)).abs());
        }
        residual = residual.max(size);
        leaked = leaked.max(leakage(&found.vector, n, found.sector));
    }
    for found in &returned {
        states.push(State {
            energy: found.energy,
            sector: found.sector,
            spin_squared: spin_squared(&found.vector, n),
        });
    }
    let mut degeneracy = 0;
    for ground in &grounds {
        let s2 = spin_squared(&ground.vector, n);
        let twice = ((1.0 + 4.0 * s2.max(0.0)).sqrt() - 1.0).round();
        degeneracy += if (s2 - 0.25 * twice * (twice + 2.0)).abs() <= 1e-6 {
            #[allow(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "a rounded non-negative spin no larger than the orbital count"
            )]
            let members = twice as usize + 1;
            members
        } else {
            1
        };
    }

    // The one-body density matrix and double occupancies of the ground
    // manifold.
    let mut imaginary = 0.0_f64;
    let one_rdm = if request.one_rdm {
        let mut columns = vec![0.0; n * n];
        for ground in &grounds {
            // ⟨Ψ|a†_pσ a_qσ|Ψ⟩ = ⟨a_pσ Ψ|a_qσ Ψ⟩.
            let removed: Vec<Vec<Complex>> = (0..2 * n)
                .map(|j| ladder(&ground.vector, j, false))
                .collect();
            for q in 0..n {
                for p in 0..n {
                    for sigma in 0..2 {
                        let value = inner(&removed[2 * p + sigma], &removed[2 * q + sigma]);
                        imaginary = imaginary.max(value.im.abs());
                        columns[q * n + p] += share * value.re;
                    }
                }
            }
        }
        Some(Matrix::from_col_major(n, n, columns)?)
    } else {
        None
    };
    let mut double_occupancy = Vec::with_capacity(request.double_occupancy.len());
    for &p in &request.double_occupancy {
        let mut acc = 0.0;
        for ground in &grounds {
            let mut pairs = 0.0;
            for (index, amplitude) in ground.vector.iter().enumerate() {
                if (index >> (2 * p)) & 3 == 3 {
                    pairs += amplitude.norm_sqr();
                }
            }
            acc += share * pairs;
        }
        double_occupancy.push(acc);
    }

    // The Green's function from one Krylov space per ground state, spin and
    // part.
    let mut green_defect = 0.0_f64;
    let green = match &request.green {
        Some(wanted) => {
            let points = wanted.axis.points()?;
            let mut values = vec![Complex::ZERO; points.len()];
            let mut levels = 0;
            for ground in &grounds {
                for sigma in 0..2 {
                    let mut total = 0.0;
                    for (create, sign) in [(true, 1.0), (false, -1.0)] {
                        let start = ladder(&ground.vector, 2 * wanted.orbital + sigma, create);
                        let weight = inner(&start, &start).re;
                        if weight <= 1e-28 {
                            continue;
                        }
                        let size = weight.sqrt();
                        let reference: Vec<Complex> =
                            start.iter().map(|x| x.scale(1.0 / size)).collect();
                        let mut target = ground.sector;
                        let count = if sigma == 0 {
                            &mut target.alpha
                        } else {
                            &mut target.beta
                        };
                        *count = if create { *count + 1 } else { *count - 1 };
                        let space = sector_dimension(n, target);
                        let powers = machine.powers(space, 1);
                        let ritz = machine.krylov(&ctx, target, &[reference], powers)?;
                        levels = levels.max(ritz.energies.len());
                        largest = largest.max(ritz.dimension);
                        for (pole, residue) in ritz.energies.iter().zip(&ritz.residues) {
                            total += weight * residue;
                            let shifted = Complex::real(sign * (pole - ground.energy));
                            let scale = 0.5 * share * weight * residue;
                            for (value, z) in values.iter_mut().zip(&points) {
                                let d = *z - shifted;
                                let norm = d.norm_sqr();
                                *value += Complex::new(d.re / norm, -d.im / norm).scale(scale);
                            }
                        }
                    }
                    green_defect = green_defect.max((total - 1.0).abs());
                }
            }
            if values
                .iter()
                .any(|v| !(v.re.is_finite() && v.im.is_finite()))
            {
                return Err(numeric("the Green's function is not finite".into()));
            }
            Some(Green {
                orbital: wanted.orbital,
                points,
                values,
                exact: false,
                levels,
                norm_defect: green_defect,
            })
        }
        None => None,
    };

    let cost = machine.cost;
    let trotter = machine.trotter;
    let mut errors = vec![
        ErrorTerm {
            name: "solver.residual",
            value: Some(residual),
            unit: "energy",
            basis: Basis::Bound,
            detail: format!(
                "largest |H psi - E psi| over the {} Ritz vector(s) returned and the ground \
                 manifold, read off the simulated state (on a device, the energy variance): by \
                 the Weinstein bound the distance from each energy to an eigenvalue",
                returned.len()
            ),
        },
        ErrorTerm {
            name: "krylov.convergence",
            value: Some(ground_shift.0.abs()),
            unit: "energy",
            basis: Basis::Heuristic,
            detail: format!(
                "the last direction the ground state's Krylov space kept lowered its lowest \
                 Ritz value by this; the overlap threshold {:e} dropped {} direction(s) as \
                 numerically dependent. An indicator of convergence, not a bound: the residual \
                 term is the bound",
                settings.threshold, ground_shift.1
            ),
        },
        ErrorTerm {
            name: "sampling.shots",
            value: None,
            unit: "energy",
            basis: Basis::Heuristic,
            detail: format!(
                "exact-statevector mode: every matrix element is the exact expectation value of \
                 the simulated state and no shot was sampled; a device would run {} Hadamard-test \
                 circuits of up to {} applications of U for the Krylov matrices alone, and the \
                 shot noise of those is not part of this result",
                cost.circuits, cost.max_depth
            ),
        },
        ErrorTerm {
            name: "krylov.reference",
            value: None,
            unit: "energy",
            basis: Basis::Heuristic,
            detail: "the Krylov space holds only what its reference determinants overlap; a \
                     state orthogonal to every reference, by symmetry or by accident, is not \
                     found, and this is not checked"
                .into(),
        },
    ];
    if let Some(term) = trotter {
        errors.push(ErrorTerm {
            name: "krylov.trotter",
            value: Some(term.unitary_distance),
            unit: "1",
            basis: Basis::Bound,
            detail: format!(
                "the product-formula step is {:.3e} from exp(-iH tau) in Frobenius norm (an \
                 eigenphase bound of {:.3e} in energy): a statement about the Krylov basis, not \
                 an additive error, since every Ritz value is a Rayleigh quotient of H itself; \
                 the largest weight a returned state carries outside its sector is {leaked:.3e}",
                term.unitary_distance, term.energy_bound
            ),
        });
    }
    if green.is_some() {
        errors.push(ErrorTerm {
            name: "green.krylov",
            value: Some(green_defect),
            unit: "1",
            basis: Basis::Measured,
            detail: "the Ritz poles of one Krylov space per ground state, spin and part; the \
                     value is the largest zeroth-moment defect |<d d+> + <d+ d> - 1| over the \
                     spins, the weight of the start vectors the kept spaces miss together with \
                     the ground state's own error"
                .into(),
        });
    }
    if imaginary > 1e-10 {
        return Err(numeric(format!(
            "the one-body density matrix of a real Hamiltonian has an imaginary part of \
             {imaginary:e}"
        )));
    }
    ctx.check_cancelled()?;
    Ok(Solution {
        solver: IDENTITY,
        energy,
        states,
        sectors: grounds.iter().map(|g| g.sector).collect(),
        degeneracy,
        one_rdm,
        double_occupancy,
        green,
        largest_sector: largest,
        errors,
    })
}
