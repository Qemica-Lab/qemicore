//! The solve verb: the ground energy of a Hamiltonian by an
//! early-fault-tolerant algorithm, with the classical default beside it.
//!
//! # The shape of the result
//!
//! A quantum solver sits behind a classical one, and the result is
//! laid out so that the two can be read side by side: the solver's energy,
//! the error it states and what that statement rests on (`bound`, `estimate`
//! or `heuristic`), the deepest circuit *and* the repetitions, the
//! product-formula error as an entry of its own, and — when the register is
//! within the ceiling of `qemicore_estim::exact` — exact diagonalisation:
//! the lowest eigenvalue, the lowest level the initial state has weight on,
//! and that weight, which is the success probability textbook phase
//! estimation would have from the same state.
//!
//! # Assumptions are the caller's
//!
//! The finite-sample statements hold *given* an overlap floor, a gap or a
//! prior that the solver cannot check without the spectrum. A request states
//! them under `assumptions`; a method's missing assumption and an assumption
//! no method reads are both refused; and the result repeats them, marked as
//! not checked. Where exact diagonalisation is beside the result the caller
//! can compare the assumed floor with the weight that is there.
//!
//! # What executes
//!
//! Every method runs on the simulated state: `unitary: exact` is the
//! exact-evolution **oracle** of `qemicore_estim::hadamard_test` — no
//! circuit, for studying a method apart from product-formula error — while
//! `trotter` and `walk` are circuits simulated gate by gate. `sampling:
//! analytic` reads expectation values off the state, the limit of infinitely
//! many repetitions; `guaranteed` draws the number of shots the method's own
//! bound asks for, and `fixed` a number the caller names.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_estim::hadamard_test::{Engine, Evolution, Quadrature, Readout, Unitary, Word};
use qemicore_estim::sample_diagonalisation as sample_diagnostics;
use qemicore_estim::solver::{self, Assurance, Overlap, Solution, System};
use qemicore_estim::subspace::{self, Solved};
use qemicore_estim::{
    exact, gaussian_filter, grouping, krylov, measure, odmd, pauli_estimation, qcels,
    robust_phase_estimation, sample_diagonalisation, statistical_phase_estimation,
    subspace_expansion,
};
use qemicore_ops::Complex;
use qemicore_sim::statevector::Statevector;
use serde::{Deserialize, Serialize};

use super::compile::{ExportsDoc, exported};
use super::estimate::{Allocation, Commutation};
use super::prepare::{self, StateDoc};
use super::{
    CircuitFormat, LoadedOperator, OperatorSource, OperatorSummary, SystemState, default_order,
    default_steps, invalid, load_operator, resolve_operator,
};

// ───────────────────────────── the request ─────────────────────────────

/// The basis of a Krylov subspace.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KrylovBasis {
    /// `U^k|ψ⟩` for `U = e^{-iH·step}`, exactly or by a product formula.
    #[default]
    RealTime,
    /// `T_k(H/λ)|ψ⟩` from the moments of the qubitization walk.
    Chebyshev,
}

/// Which excitation operators a subspace expansion's pool holds besides the
/// identity and the single excitations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PoolSpec {
    /// Keep only excitations that conserve `S_z`.
    pub spin_conserving: bool,
    /// Add the number operators `a†_p a_p`.
    pub diagonal: bool,
    /// Add the double excitations.
    pub doubles: bool,
}

impl Default for PoolSpec {
    fn default() -> Self {
        let pool = subspace_expansion::Pool::default();
        Self {
            spin_conserving: pool.spin_conserving,
            diagonal: pool.diagonal,
            doubles: pool.doubles,
        }
    }
}

const fn default_threshold() -> f64 {
    subspace::DEFAULT_THRESHOLD
}

const fn default_samples_per_batch() -> usize {
    sample_diagonalisation::DEFAULT_SAMPLES_PER_BATCH
}

const fn default_batches() -> usize {
    sample_diagonalisation::DEFAULT_BATCHES
}

const fn default_iterations() -> usize {
    sample_diagonalisation::DEFAULT_ITERATIONS
}

fn default_max_determinants() -> usize {
    qemicore_corr::sci::SpaceSettings::default().max_determinants
}

/// One measured outcome of a sample-based diagonalisation, and how often it
/// was seen.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CountSpec {
    /// One `0` or `1` per qubit of the Hamiltonian: character `j` is qubit
    /// `j`, the convention of `initial_state.basis`.
    pub bits: String,
    /// Shots that returned it; at least one.
    pub count: u64,
}

/// Which determinants a batch's space holds
/// (`qemicore_estim::sample_diagonalisation::Selection`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SelectionSpec {
    /// The product of the distinct α and β strings a batch drew: the
    /// default, and the space every result had before the member existed.
    Product,
    /// Exactly the determinants a batch drew (and their spin partners under
    /// spin symmetrisation).
    Determinants,
}

impl SelectionSpec {
    const fn name(self) -> &'static str {
        match self {
            Self::Product => "product",
            Self::Determinants => "determinants",
        }
    }

    const fn library(self) -> sample_diagonalisation::Selection {
        match self {
            Self::Product => sample_diagonalisation::Selection::Product,
            Self::Determinants => sample_diagonalisation::Selection::Determinants,
        }
    }
}

/// Where the samples of a sample-based diagonalisation come from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SamplerSpec {
    /// Drawn from the initial state held here: `sampling: {fixed: N}`.
    State,
    /// The request's own `counts`.
    Counts,
    /// Drawn from `exp(−i k Δt H)` of the initial basis state, `k = 0 … d −
    /// 1`, evolved exactly in the particle-number sector: the `time_evolution`
    /// block. A classical simulation: no product-formula error, no noise.
    TimeEvolution,
    /// Read from a `qemicore.sqd-counts/1` document: `counts_file`.
    Imported,
}

impl SamplerSpec {
    const fn name(self) -> &'static str {
        match self {
            Self::State => "state",
            Self::Counts => "counts",
            Self::TimeEvolution => "time_evolution",
            Self::Imported => "imported",
        }
    }

    /// What the diagnostics are told of the samples' origin.
    const fn origin(self) -> sample_diagonalisation::Origin {
        match self {
            Self::State => sample_diagonalisation::Origin::ClassicalState,
            Self::TimeEvolution => sample_diagonalisation::Origin::SimulatedEvolution,
            Self::Counts | Self::Imported => sample_diagonalisation::Origin::Imported,
        }
    }
}

/// The Krylov states a time-evolution sampler draws from. Every member is
/// optional; the defaults are written back, except `time_step`, whose
/// absence means `π` over the width of the spectral enclosure.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TimeEvolutionSpec {
    /// Krylov states `d`: the reference and `d − 1` evolved ones. Default 8.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub krylov_dimension: Option<usize>,
    /// `Δt`, in inverse Hartree. Absent: `π / (E_upper − E_lower)` of the
    /// interval the sector's spectrum is enclosed in.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub time_step: Option<f64>,
    /// Shots drawn from each state. Default 1000.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shots_per_state: Option<usize>,
    /// Bound on the truncation error of every evolved state. Default 1e-10.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tolerance: Option<f64>,
}

/// Counts produced elsewhere, as the text of a `qemicore.sqd-counts/1`
/// document (`qemicore_estim::sample_diagonalisation::import_counts` states
/// the format). The text enters the request's identity by its digest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CountsFile {
    /// The document.
    pub text: String,
}

/// The state the samples are measured against in the diagnostics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DiagnosticReference {
    /// No reference: no coverage figures.
    #[default]
    None,
    /// The sector's exact ground state, by `qemicore_corr::casci`; refused
    /// above that solver's ceiling.
    Casci,
}

const fn enabled_by_default() -> bool {
    true
}

/// What the samples were worth
/// (`qemicore_estim::sample_diagonalisation::diagnose`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DiagnosticsSpec {
    /// Whether to compute them. A block with `enabled: false` is the
    /// request without the block.
    #[serde(default = "enabled_by_default")]
    pub enabled: bool,
    /// Whether to run heat-bath selected CI at the dimension of the best
    /// batch beside the sampled energy.
    #[serde(default = "enabled_by_default")]
    pub classical_comparison: bool,
    /// The state the coverage figures are measured against.
    #[serde(default)]
    pub reference: DiagnosticReference,
}

/// What is said of the time-evolution sampler wherever it is listed.
const TIME_EVOLUTION_STATEMENT: &str = "the states are evolved exactly in the \
    particle-number sector by this program: a classical simulation of the sampler of \
    sample-based Krylov diagonalisation, which models neither the product-formula (Trotter) \
    error nor the noise a device would add. The diagnostics say so of every result built on \
    it. No statevector is held, so the path is bounded by the sector simulator's memory \
    admission and not by the statevector register limit";

/// What was measured of sampling against a classical selection, as the
/// capabilities document states it.
const SAMPLING_FINDING: &str = "in the method's own tests, on water CAS(4,4) at 2000 shots a \
    state, the Krylov sampler's error fell from 7.4e-3 Eh (the reference alone) to 1.1e-5 Eh \
    with 4 states and to the full-CI energy with 8; through a solve request at 400 shots a \
    state it was 3.0e-3 Eh with 4 states and 1.1e-5 Eh with 8. Classical heat-bath selected \
    CI at equal dimension was lower than the sampled subspace at 50, 500 and 5000 shots";

const fn default_failure() -> f64 {
    statistical_phase_estimation::Options::new(0.0, 0.0).failure_probability
}

const fn default_points() -> usize {
    qcels::DEFAULT_POINTS
}

const fn default_embedding() -> f64 {
    odmd::DEFAULT_EMBEDDING
}

/// Which part of the Hadamard-test signal an observable dynamic mode
/// decomposition measures.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SignalPart {
    /// Both quadratures: two circuits per time step.
    #[default]
    Complex,
    /// The real quadrature alone, of the shifted signal: one circuit per
    /// time step.
    Real,
}

impl SignalPart {
    const fn name(self) -> &'static str {
        match self {
            Self::Complex => "complex",
            Self::Real => "real",
        }
    }
}

/// The algorithm.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Method {
    /// Quantum Krylov subspace diagonalisation, `qemicore_estim::krylov`.
    Krylov {
        /// The basis; it fixes which unitaries are admissible.
        #[serde(default)]
        basis: KrylovBasis,
        /// Number of basis vectors.
        dimension: usize,
        /// Evolution time of one application of the unitary: required for
        /// the real-time basis, refused for the Chebyshev one.
        #[serde(default)]
        step: Option<f64>,
        /// Relative threshold on the eigenvalues of the overlap matrix.
        #[serde(default = "default_threshold")]
        threshold: f64,
    },
    /// The filtered spectral distribution of the state,
    /// `qemicore_estim::statistical_phase_estimation`. Reads the overlap
    /// floor.
    StatisticalPhaseEstimation {
        /// Target precision of the energy.
        precision: f64,
        /// Probability with which the stated precision may fail.
        #[serde(default = "default_failure")]
        failure_probability: f64,
    },
    /// The zero of the Gaussian-filtered spectral derivative,
    /// `qemicore_estim::gaussian_filter`. Reads the overlap floor, the gap
    /// and the prior.
    GaussianFilter {
        /// Target precision of the energy.
        precision: f64,
        /// Filter width; `null` takes the widest the bias budget allows.
        #[serde(default)]
        width: Option<f64>,
        /// Probability with which the stated precision may fail.
        #[serde(default = "default_failure")]
        failure_probability: f64,
    },
    /// Single-ancilla phase estimation for a state dominated by one level,
    /// `qemicore_estim::robust_phase_estimation`. Reads the overlap floor.
    RobustPhaseEstimation {
        /// Target precision of the energy.
        precision: f64,
        /// Probability with which the stated precision may fail.
        #[serde(default = "default_failure")]
        failure_probability: f64,
    },
    /// A least-squares fit of one complex exponential to the time signal of
    /// a state dominated by one level, `qemicore_estim::qcels`. Reads the
    /// overlap floor.
    #[serde(alias = "quantum_complex_exponential_least_squares")]
    Qcels {
        /// Target precision of the energy.
        precision: f64,
        /// Data points per level of the schedule.
        #[serde(default = "default_points")]
        points: usize,
        /// The depth constant `δ = T_max · precision`; `null` takes the
        /// smallest the published proof allows at the overlap floor, and a
        /// smaller one is run and labelled heuristic.
        #[serde(default)]
        depth_constant: Option<f64>,
    },
    /// The ground energy from a linear model of time-delayed samples of the
    /// time signal, `qemicore_estim::odmd`. Reads no assumption.
    #[serde(alias = "observable_dynamic_mode_decomposition")]
    Odmd {
        /// Columns of the data matrices.
        snapshots: usize,
        /// Ratio of time delays to snapshots.
        #[serde(default = "default_embedding")]
        embedding: f64,
        /// The time step; `null` takes the estimator's fraction of the
        /// limit the spectral bound allows.
        #[serde(default)]
        time_step: Option<f64>,
        /// Relative singular-value threshold; `null` takes the estimator's
        /// default for the exact signal and its noise rule for a sampled
        /// one.
        #[serde(default)]
        threshold: Option<f64>,
        /// The complex signal or its real part.
        #[serde(default)]
        signal: SignalPart,
    },
    /// Ground and excited states from an excitation manifold on the state,
    /// `qemicore_estim::subspace_expansion`. Applies no unitary.
    SubspaceExpansion {
        /// The excitation pool.
        #[serde(default)]
        pool: PoolSpec,
        /// Relative threshold on the eigenvalues of the overlap matrix.
        #[serde(default = "default_threshold")]
        threshold: f64,
        /// How the Pauli strings of the matrix elements are grouped, when
        /// they are sampled.
        #[serde(default)]
        commutation: Commutation,
        /// How the shots are divided among the groups.
        #[serde(default)]
        allocation: Allocation,
    },
    /// The Hamiltonian diagonalised in the determinants that
    /// computational-basis samples return,
    /// `qemicore_estim::sample_diagonalisation`. Applies no unitary; needs an
    /// FCIDUMP.
    #[serde(alias = "sqd")]
    SampleBasedDiagonalisation {
        /// Distinct determinants each batch draws.
        #[serde(default = "default_samples_per_batch")]
        samples_per_batch: usize,
        /// Batches per round.
        #[serde(default = "default_batches")]
        batches: usize,
        /// Rounds: the first postselects, every later one recovers.
        #[serde(default = "default_iterations")]
        iterations: usize,
        /// The union of the α and β strings for both spins. Resolved to
        /// whether the dump's sector has `N_α = N_β`.
        #[serde(default)]
        spin_symmetrise: Option<bool>,
        /// Outcomes measured elsewhere — on hardware, or by `simulate`. Left
        /// out, `sampling: {fixed: N}` draws them from the initial state.
        #[serde(default)]
        counts: Option<Vec<CountSpec>>,
        /// Largest space one batch may diagonalise.
        #[serde(default = "default_max_determinants")]
        max_determinants: usize,
        /// Which determinants a batch's space holds: `product` (the
        /// default) or `determinants`. The default spelled out is absence,
        /// so a request without the member is the request it was.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        selection: Option<SelectionSpec>,
        /// Where the samples come from. Left out, it is read from what the
        /// request gives: `counts`, `counts_file`, a `time_evolution`
        /// block, or `sampling: {fixed: N}` of the initial state. Written
        /// back for `time_evolution` and `imported` only.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        sampler: Option<SamplerSpec>,
        /// The Krylov states of the time-evolution sampler.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        time_evolution: Option<TimeEvolutionSpec>,
        /// Counts produced elsewhere, in the `qemicore.sqd-counts/1` format.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        counts_file: Option<CountsFile>,
        /// What the samples were worth, computed beside the energy.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        diagnostics: Option<DiagnosticsSpec>,
    },
}

/// The sampler of a sample-based diagonalisation: the one the request
/// names, or the one its inputs imply.
fn sampler_of(
    sampler: Option<SamplerSpec>,
    counts: bool,
    counts_file: bool,
    time_evolution: bool,
) -> SamplerSpec {
    sampler.unwrap_or(if counts {
        SamplerSpec::Counts
    } else if counts_file {
        SamplerSpec::Imported
    } else if time_evolution {
        SamplerSpec::TimeEvolution
    } else {
        SamplerSpec::State
    })
}

impl Method {
    /// The sampler of a sample-based diagonalisation; `None` for every
    /// other method.
    fn sampler(&self) -> Option<SamplerSpec> {
        match self {
            Self::SampleBasedDiagonalisation {
                sampler,
                counts,
                counts_file,
                time_evolution,
                ..
            } => Some(sampler_of(
                *sampler,
                counts.is_some(),
                counts_file.is_some(),
                time_evolution.is_some(),
            )),
            _ => None,
        }
    }
}

impl Method {
    const fn name(&self) -> &'static str {
        match self {
            Self::Krylov { .. } => "krylov",
            Self::StatisticalPhaseEstimation { .. } => "statistical_phase_estimation",
            Self::GaussianFilter { .. } => "gaussian_filter",
            Self::RobustPhaseEstimation { .. } => "robust_phase_estimation",
            Self::Qcels { .. } => "qcels",
            Self::Odmd { .. } => "odmd",
            Self::SubspaceExpansion { .. } => "subspace_expansion",
            Self::SampleBasedDiagonalisation { .. } => "sample_based_diagonalisation",
        }
    }
}

/// How the base unitary of a method is realised.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum SolveUnitary {
    /// `e^{-iHτ}` by exact diagonalisation: an oracle, not a circuit.
    Exact {},
    /// The product formula of `qemicore_qir::trotter` for `e^{-iHτ}`.
    Trotter {
        /// Order of the formula; the default of `qemicore_qir::trotter`.
        #[serde(default = "default_order")]
        order: u32,
        /// Steps one application is divided into.
        #[serde(default = "default_steps")]
        steps: u32,
    },
    /// The qubitization walk operator; the Chebyshev Krylov basis only.
    Walk {},
}

impl SolveUnitary {
    const fn name(self) -> &'static str {
        match self {
            Self::Exact {} => "exact",
            Self::Trotter { .. } => "trotter",
            Self::Walk {} => "walk",
        }
    }
}

/// How many repetitions a method spends.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Sampling {
    /// Exact expectation values: the limit of infinitely many repetitions.
    #[default]
    Analytic,
    /// The count the method's own bound asks for at its failure probability.
    Guaranteed,
    /// A fixed count; a guarantee holds only when it is at least the bound's.
    Fixed(usize),
}

/// What the caller knows about where the ground energy is.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PriorSpec {
    /// A coarse estimate of the ground energy.
    pub energy: f64,
    /// How far the ground energy may lie from it.
    pub radius: f64,
}

/// What the caller asserts about the initial state and the spectrum. None of
/// it is checked.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Assumptions {
    /// A lower bound on the weight of the target level in the initial state.
    pub overlap: Option<f64>,
    /// A lower bound on the distance from the ground level to any other
    /// level the state has weight on.
    pub gap: Option<f64>,
    /// A coarse estimate of the ground energy.
    pub prior: Option<PriorSpec>,
}

/// The solve verb.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Solve {
    /// The Hamiltonian: an FCIDUMP, mapped by Jordan–Wigner, or operator
    /// text.
    pub hamiltonian: OperatorSource,
    /// The state the method starts from: a state specification (for an
    /// FCIDUMP), a basis state, or real amplitudes.
    pub initial_state: SystemState,
    /// The algorithm.
    pub method: Method,
    /// How its base unitary is realised. Resolved to `exact` for the methods
    /// that evolve in time and to `walk` for the Chebyshev basis; refused
    /// for a subspace expansion, which applies none.
    #[serde(default)]
    pub unitary: Option<SolveUnitary>,
    /// Analytic, guaranteed or fixed sampling.
    #[serde(default)]
    pub sampling: Sampling,
    /// Seed of the outcome streams.
    #[serde(default)]
    pub seed: u64,
    /// The caller's assumptions, repeated on the result.
    #[serde(default)]
    pub assumptions: Assumptions,
    /// The formats to write the method's circuit in: the Hadamard test of
    /// one application of its base unitary. Resolved to sorted order without
    /// repeats; refused for the `exact` unitary, which is an oracle and has
    /// no circuit, and for a method that applies no unitary. Left out of a
    /// request that asks for none.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub export: Vec<CircuitFormat>,
    /// The QIR version of a `qir` export, as on the compile verb: `1` or
    /// `2`, resolved to `1` when `qir` is exported and refused when it is
    /// not.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub qir_version: Option<u8>,
}

// ───────────────────────────── resolution ─────────────────────────────

/// Which of the three assumptions a method reads.
const fn reads(method: &Method) -> [bool; 3] {
    match method {
        Method::Krylov { .. }
        | Method::Odmd { .. }
        | Method::SubspaceExpansion { .. }
        | Method::SampleBasedDiagonalisation { .. } => [false, false, false],
        Method::StatisticalPhaseEstimation { .. }
        | Method::RobustPhaseEstimation { .. }
        | Method::Qcels { .. } => [true, false, false],
        Method::GaussianFilter { .. } => [true, true, true],
    }
}

fn resolve_assumptions(method: &Method, assumptions: &Assumptions) -> Result<()> {
    let given = [
        ("overlap", assumptions.overlap.is_some()),
        ("gap", assumptions.gap.is_some()),
        ("prior", assumptions.prior.is_some()),
    ];
    for ((name, given), read) in given.into_iter().zip(reads(method)) {
        if read && !given {
            return Err(invalid(
                &format!("solve.assumptions.{name}"),
                format!(
                    "the method `{}` states its error given this assumption, and the request \
                     does not make it",
                    method.name()
                ),
            ));
        }
        if given && !read {
            return Err(invalid(
                &format!("solve.assumptions.{name}"),
                format!(
                    "the method `{}` does not read this assumption; an assumption that changes \
                     nothing is left out",
                    method.name()
                ),
            ));
        }
    }
    Ok(())
}

/// [`resolve_assumptions`], for the tests that hold the capability block to it.
#[cfg(test)]
pub(super) fn resolve_assumptions_for_test(
    method: &Method,
    assumptions: &Assumptions,
) -> Result<()> {
    resolve_assumptions(method, assumptions)
}

fn resolve_unitary(method: &Method, unitary: &mut Option<SolveUnitary>) -> Result<()> {
    let refuse = |message: String| Err(invalid("solve.unitary", message));
    match method {
        Method::SubspaceExpansion { .. } => {
            if unitary.is_some() {
                return refuse(
                    "a subspace expansion measures Pauli expectation values on the state and \
                     applies no unitary; leave `unitary` out"
                        .into(),
                );
            }
        }
        Method::SampleBasedDiagonalisation { .. } => {
            if unitary.is_some() {
                return refuse(
                    "a sample-based diagonalisation measures the state in the computational \
                     basis and applies no unitary; leave `unitary` out"
                        .into(),
                );
            }
        }
        Method::Krylov {
            basis: KrylovBasis::Chebyshev,
            step,
            ..
        } => {
            if !matches!(
                unitary.get_or_insert(SolveUnitary::Walk {}),
                SolveUnitary::Walk {}
            ) {
                return refuse(
                    "the Chebyshev basis is built from the moments of the qubitization walk; \
                     its unitary is `walk`"
                        .into(),
                );
            }
            if step.is_some() {
                return Err(invalid(
                    "solve.method.step",
                    "a walk operator has no evolution time; `step` belongs to the real-time \
                     basis",
                ));
            }
        }
        Method::Krylov {
            basis: KrylovBasis::RealTime,
            step,
            ..
        } => {
            if matches!(
                unitary.get_or_insert(SolveUnitary::Exact {}),
                SolveUnitary::Walk {}
            ) {
                return refuse(
                    "the real-time basis is built from powers of an evolution; its unitary is \
                     `exact` or `trotter`, and `walk` belongs to `basis: chebyshev`"
                        .into(),
                );
            }
            if step.is_none() {
                return Err(invalid(
                    "solve.method.step",
                    "the real-time basis needs the evolution time of one application; give \
                     `step`",
                ));
            }
        }
        Method::StatisticalPhaseEstimation { .. }
        | Method::GaussianFilter { .. }
        | Method::RobustPhaseEstimation { .. }
        | Method::Qcels { .. }
        | Method::Odmd { .. } => {
            if matches!(
                unitary.get_or_insert(SolveUnitary::Exact {}),
                SolveUnitary::Walk {}
            ) {
                return refuse(format!(
                    "the method `{}` reads a time signal at an evolution time it chooses \
                     itself; its unitary is `exact` or `trotter`",
                    method.name()
                ));
            }
        }
    }
    Ok(())
}

/// The `export` and `qir_version` of a request whose unitary is resolved: a
/// circuit is written only where the method runs one.
fn resolve_export(solve: &mut Solve) -> Result<()> {
    solve.export.sort_unstable();
    solve.export.dedup();
    super::resolve_qir_version(
        &mut solve.qir_version,
        solve.export.contains(&CircuitFormat::Qir),
        "solve.qir_version",
    )?;
    if solve.export.is_empty() {
        return Ok(());
    }
    match solve.unitary {
        Some(SolveUnitary::Trotter { .. } | SolveUnitary::Walk {}) => Ok(()),
        Some(SolveUnitary::Exact {}) => Err(invalid(
            "solve.export",
            format!(
                "the `exact` unitary applies e^(-iHt) by diagonalisation: an oracle with no \
                 circuit to write. Ask for `unitary: {{kind: trotter}}` to run the method `{}` \
                 on a product formula and export its circuit",
                solve.method.name()
            ),
        )),
        None => Err(invalid(
            "solve.export",
            format!(
                "the method `{}` applies no unitary: its circuits are the preparation of the \
                 state followed by measurements, which the prepare verb (`circuit`, `export`) \
                 and the measurement-programs verb write",
                solve.method.name()
            ),
        )),
    }
}

/// The `counts` of a request: each a string of 0 and 1 seen at least
/// once, sorted, none twice.
fn resolve_counts(counts: &mut [CountSpec]) -> Result<()> {
    if counts.is_empty() {
        return Err(invalid(
            "solve.method.counts",
            "no outcomes were given; leave `counts` out to draw them from the state",
        ));
    }
    for (k, entry) in counts.iter().enumerate() {
        if entry.count == 0 || !entry.bits.bytes().all(|b| b == b'0' || b == b'1') {
            return Err(invalid(
                &format!("solve.method.counts[{k}]"),
                format!(
                    "{:?} × {} is not a string of 0 and 1 seen at least once",
                    entry.bits, entry.count
                ),
            ));
        }
    }
    counts.sort_by(|a, b| a.bits.cmp(&b.bits));
    for pair in counts.windows(2) {
        if pair[0].bits == pair[1].bits {
            return Err(invalid(
                "solve.method.counts",
                format!(
                    "outcome {:?} is listed twice; give its total once",
                    pair[0].bits
                ),
            ));
        }
    }
    Ok(())
}

/// The `time_evolution` block with its defaults written in and its ranges
/// checked; `time_step` stays absent when it was not given.
fn resolve_time_evolution(block: Option<TimeEvolutionSpec>) -> Result<TimeEvolutionSpec> {
    let given = block.unwrap_or_default();
    let defaults = sample_diagonalisation::KrylovOptions::default();
    let dimension = given.krylov_dimension.unwrap_or(defaults.dimension);
    if dimension == 0 || dimension > sample_diagonalisation::MAX_KRYLOV_DIMENSION {
        return Err(invalid(
            "solve.method.time_evolution.krylov_dimension",
            format!(
                "{dimension} is not between 1 and {}",
                sample_diagonalisation::MAX_KRYLOV_DIMENSION
            ),
        ));
    }
    let shots = given.shots_per_state.unwrap_or(defaults.shots_per_state);
    if shots == 0 {
        return Err(invalid(
            "solve.method.time_evolution.shots_per_state",
            "a state that is not sampled adds nothing; give at least one shot per state",
        ));
    }
    if let Some(step) = given.time_step
        && !(step.is_finite() && step > 0.0)
    {
        return Err(invalid(
            "solve.method.time_evolution.time_step",
            format!(
                "{step} is not a positive finite time; leave it out for π over the width of \
                 the spectral enclosure"
            ),
        ));
    }
    let tolerance = given.tolerance.unwrap_or(defaults.tolerance);
    if !(tolerance.is_finite() && tolerance > 0.0 && tolerance <= 1.0) {
        return Err(invalid(
            "solve.method.time_evolution.tolerance",
            format!("{tolerance} is not between 0 (excluded) and 1"),
        ));
    }
    Ok(TimeEvolutionSpec {
        krylov_dimension: Some(dimension),
        time_step: given.time_step,
        shots_per_state: Some(shots),
        tolerance: Some(tolerance),
    })
}

/// The sampling rules of a sample-based diagonalisation: one source of
/// samples, the one the request names or its inputs imply, with its counts
/// read onto the register and its defaults written in.
#[allow(
    clippy::too_many_lines,
    reason = "one refusal per member and sampler, in the order the method is read"
)]
fn resolve_samples(solve: &mut Solve) -> Result<()> {
    let sampling = solve.sampling;
    let basis_state = matches!(solve.initial_state, SystemState::Basis(_));
    let Method::SampleBasedDiagonalisation {
        counts,
        samples_per_batch,
        batches,
        iterations,
        max_determinants,
        selection,
        sampler,
        time_evolution,
        counts_file,
        diagnostics,
        ..
    } = &mut solve.method
    else {
        return Ok(());
    };
    for (field, value, limit) in [
        ("samples_per_batch", *samples_per_batch, usize::MAX),
        ("batches", *batches, sample_diagonalisation::MAX_BATCHES),
        (
            "iterations",
            *iterations,
            sample_diagonalisation::MAX_ITERATIONS,
        ),
        (
            "max_determinants",
            *max_determinants,
            qemicore_corr::sci::MAX_SELECTED,
        ),
    ] {
        if value == 0 || value > limit {
            return Err(invalid(
                &format!("solve.method.{field}"),
                format!("{value} is not between 1 and {limit}"),
            ));
        }
    }
    // The default selection spelled out is absence, and so is a
    // diagnostics block that asks for nothing: one request, one identity.
    if *selection == Some(SelectionSpec::Product) {
        *selection = None;
    }
    if (*diagnostics).is_some_and(|block| !block.enabled) {
        *diagnostics = None;
    }
    let chosen = sampler_of(
        *sampler,
        counts.is_some(),
        counts_file.is_some(),
        time_evolution.is_some(),
    );
    // Every input of another sampler is refused by its own name.
    for (field, given, owner) in [
        ("counts", counts.is_some(), SamplerSpec::Counts),
        ("counts_file", counts_file.is_some(), SamplerSpec::Imported),
        (
            "time_evolution",
            time_evolution.is_some(),
            SamplerSpec::TimeEvolution,
        ),
    ] {
        if given && owner != chosen {
            return Err(invalid(
                &format!("solve.method.{field}"),
                format!(
                    "`{field}` is the input of the {} sampler and the request's samples come \
                     from the {} sampler: one source of samples a request. Drop it, or \
                     `sampler` and the other input",
                    owner.name(),
                    chosen.name()
                ),
            ));
        }
    }
    let samples_given = |what: &str| {
        invalid(
            "solve.sampling",
            format!("{what} are the samples; leave `sampling` out"),
        )
    };
    match chosen {
        SamplerSpec::Counts => {
            let Some(counts) = counts.as_mut() else {
                return Err(invalid(
                    "solve.method.counts",
                    "the counts sampler reads the request's `counts`, and there are none",
                ));
            };
            if sampling != Sampling::Analytic {
                return Err(invalid(
                    "solve.sampling",
                    "the counts are the samples; leave `sampling` out when `counts` is given",
                ));
            }
            resolve_counts(counts)?;
            *sampler = None;
        }
        SamplerSpec::State => {
            if !matches!(sampling, Sampling::Fixed(_)) {
                return Err(invalid(
                    "solve.sampling",
                    "a sample-based diagonalisation needs samples: draw them from the initial \
                     state with `sampling: {fixed: N}`, give the measured `counts` or a \
                     `counts_file`, or name the `time_evolution` sampler",
                ));
            }
            *sampler = None;
        }
        SamplerSpec::TimeEvolution => {
            if sampling != Sampling::Analytic {
                return Err(samples_given(
                    "the shots of `time_evolution.shots_per_state`",
                ));
            }
            if !basis_state {
                return Err(invalid(
                    "solve.initial_state",
                    "the time-evolution sampler starts from one determinant and holds no \
                     statevector: give the reference as `initial_state: {basis: ...}`",
                ));
            }
            *time_evolution = Some(resolve_time_evolution(*time_evolution)?);
            *sampler = Some(SamplerSpec::TimeEvolution);
        }
        SamplerSpec::Imported => {
            if counts_file.is_none() {
                return Err(invalid(
                    "solve.method.counts_file",
                    "the imported sampler reads a qemicore.sqd-counts/1 document, and the \
                     request holds none: give `counts_file: {text: ...}`",
                ));
            }
            if sampling != Sampling::Analytic {
                return Err(samples_given("the imported counts"));
            }
            *sampler = Some(SamplerSpec::Imported);
        }
    }
    Ok(())
}

pub(super) fn resolve_solve(solve: &mut Solve) -> Result<()> {
    if matches!(solve.method, Method::SampleBasedDiagonalisation { .. }) {
        prepare::resolve_fermion(
            &mut solve.hamiltonian,
            "solve.hamiltonian",
            "a sample-based diagonalisation",
        )?;
        resolve_samples(solve)?;
    }
    if let SystemState::Prepared(spec) = &mut solve.initial_state {
        prepare::resolve_fermion(
            &mut solve.hamiltonian,
            "solve.hamiltonian",
            "a state specification",
        )?;
        prepare::resolve_state_spec(spec, "solve.initial_state.prepared")?;
    } else {
        resolve_operator(&mut solve.hamiltonian, "solve.hamiltonian")?;
    }
    resolve_unitary(&solve.method, &mut solve.unitary)?;
    resolve_export(solve)?;
    if solve.sampling == Sampling::Guaranteed
        && matches!(
            solve.method,
            Method::Krylov { .. } | Method::SubspaceExpansion { .. }
        )
    {
        return Err(invalid(
            "solve.sampling",
            format!(
                "the method `{}` states no finite-sample guarantee, so there is no guaranteed \
                 count to draw; ask for `analytic` or `fixed`",
                solve.method.name()
            ),
        ));
    }
    // The published sample conditions of these two carry unspecified
    // constants, so no count follows from them. Refused here, in the words
    // of the estimators, which refuse it again themselves: a guaranteed
    // request is never run at some other count.
    if solve.sampling == Sampling::Guaranteed
        && matches!(solve.method, Method::Qcels { .. } | Method::Odmd { .. })
    {
        return Err(QError::Unsupported {
            what: format!(
                "`sampling: guaranteed` for the method `{}`",
                solve.method.name()
            ),
            hint: Some(
                "its published sample condition has unspecified constants, so no shot count \
                 with a guarantee can be derived; ask for `analytic`, or for `fixed` and read \
                 the result as a heuristic"
                    .into(),
            ),
        });
    }
    resolve_assumptions(&solve.method, &solve.assumptions)
}

// ───────────────────────────── the result ─────────────────────────────

/// Circuit depth and repetitions, accounted together.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct CostDoc {
    /// Controlled applications of the base unitary in the deepest circuit.
    pub max_depth: u64,
    /// Evolution time of the deepest circuit; zero for a walk operator.
    pub max_evolution_time: f64,
    /// Distinct circuits.
    pub circuits: u64,
    /// Shots over all circuits: state preparations. Zero with analytic
    /// sampling.
    pub repetitions: u64,
    /// Controlled applications summed over shots.
    pub total_depth: f64,
    /// Evolution time summed over shots.
    pub total_evolution_time: f64,
}

/// The overlap assumption a solver's statement needs.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct OverlapAssumptionDoc {
    /// `at_least` or `nonzero`.
    pub kind: &'static str,
    /// The floor, for `at_least`.
    pub value: Option<f64>,
}

/// The product-formula error of the base unitary, measured on its circuit.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct TrotterDoc {
    /// `‖S − e^{-iHτ}‖_F` for the lowered step.
    pub unitary_distance: f64,
    /// That distance as an energy; `null` when it is unbounded. For a Krylov
    /// basis it describes the basis and is not an additive error.
    pub energy_bound: f64,
}

/// `qemicore_estim::solver::Solution`, field for field.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SolutionDoc {
    /// The algorithm that produced it.
    pub method: &'static str,
    /// The energy estimate.
    pub energy: f64,
    /// The error the method states, product-formula error excluded; `null`
    /// when it states none.
    pub error: Option<f64>,
    /// The probability with which that error may fail.
    pub failure_probability: Option<f64>,
    /// `bound`, `estimate` or `heuristic`: what the error rests on.
    pub assurance: &'static str,
    /// Depth and repetitions.
    pub cost: CostDoc,
    /// The overlap assumption the statement needs.
    pub overlap: OverlapAssumptionDoc,
    /// The product-formula error, as an entry of its own.
    pub trotter: Option<TrotterDoc>,
}

/// The caller's assumptions, repeated.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct AssumptionsDoc {
    /// The assumed lower bound on the weight of the target level.
    pub overlap: Option<f64>,
    /// The assumed lower bound on the gap.
    pub gap: Option<f64>,
    /// The assumed prior.
    pub prior: Option<PriorSpec>,
    /// Always `false`: the solver cannot check them without the spectrum.
    pub checked: bool,
    /// Who made them.
    pub note: &'static str,
}

/// Exact diagonalisation: the classical default.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct ClassicalDoc {
    /// Dimension of the matrix that was diagonalised.
    pub dimension: usize,
    /// The lowest eigenvalue of the whole matrix.
    pub lowest_eigenvalue: f64,
    /// The lowest eigenvalue the initial state has weight on: what every
    /// overlap-based estimator converges to.
    pub ground_energy: f64,
    /// The state's weight on that level: the success probability of
    /// textbook phase estimation from the same state.
    pub overlap: f64,
}

/// The lowest Ritz value at one truncation rank.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct RungDoc {
    /// Overlap eigenvalues kept, largest first.
    pub kept: usize,
    /// The smallest of them.
    pub smallest_kept: f64,
    /// The lowest eigenvalue of the projected problem.
    pub energy: f64,
}

/// What the threshold on the overlap matrix did, written out.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct RegularisationDoc {
    /// Every eigenvalue of the overlap matrix, ascending.
    pub overlap_eigenvalues: Vec<f64>,
    /// Number of eigenvalues kept.
    pub kept: usize,
    /// The eigenvalues discarded, ascending.
    pub dropped: Vec<f64>,
    /// The absolute cut.
    pub cut: f64,
    /// `λ_max/λ_min` of the whole overlap matrix; `null` when unbounded.
    pub condition: f64,
    /// `λ_max/λ_min` over the kept eigenvalues.
    pub kept_condition: f64,
    /// The lowest Ritz value at every truncation rank.
    pub ladder: Vec<RungDoc>,
    /// Lowest energy at the chosen rank minus the lowest energy with every
    /// positive eigenvalue kept.
    pub regularisation_shift: f64,
}

/// One operator of a subspace expansion's pool.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ExcitationDoc {
    /// Spin orbitals created, ascending; empty for the identity.
    pub creators: Vec<usize>,
    /// Spin orbitals annihilated, ascending.
    pub annihilators: Vec<usize>,
}

/// What each method reports beyond the common shape.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(tag = "method", rename_all = "snake_case")]
pub enum DetailDoc {
    /// A Krylov run.
    Krylov {
        /// Every Ritz value at the chosen threshold, ascending.
        energies: Vec<f64>,
        /// Whether the Hamiltonian matrix was filled by the Toeplitz
        /// structure or measured pair by pair.
        toeplitz_hamiltonian: bool,
        /// First-order bound on the standard deviation of the lowest Ritz
        /// value from shot noise; `null` with analytic sampling.
        sampling_error: Option<f64>,
        /// The thresholded solve.
        regularisation: RegularisationDoc,
    },
    /// A statistical phase estimation.
    StatisticalPhaseEstimation {
        /// Evolution time of one application.
        tau: f64,
        /// Phase resolution.
        resolution: f64,
        /// Width of the mollifier.
        width: f64,
        /// Largest harmonic: the deepest circuit applies the unitary this
        /// many times.
        harmonics: u64,
        /// Bound on the filter's own error away from the jumps.
        filter_error: f64,
        /// Points of the search grid.
        grid_points: u64,
        /// Samples the Hoeffding bound asks for.
        guaranteed_samples: u64,
        /// Evolution time summed over all shots, in expectation, when that
        /// many samples are drawn: the design's cost, whatever was drawn.
        guaranteed_total_evolution_time: f64,
        /// Samples drawn; zero with analytic sampling.
        samples: u64,
        /// The bracket: under the guarantee the ground level lies in
        /// `(interval[0], interval[1]]`.
        interval: [f64; 2],
    },
    /// A Gaussian-filtered estimate.
    GaussianFilter {
        /// Evolution time of one application.
        tau: f64,
        /// Filter width.
        width: f64,
        /// Largest harmonic.
        harmonics: u64,
        /// Grid spacing.
        spacing: f64,
        /// Points of the search grid.
        grid_points: u64,
        /// Energy error from the levels a gap away.
        bias: f64,
        /// Energy error from aliasing and truncation of the filter.
        filter_error: f64,
        /// Energy error allowed to statistics.
        statistical_error: f64,
        /// Samples the Hoeffding bound asks for.
        guaranteed_samples: u64,
        /// Evolution time summed over all shots, in expectation, when that
        /// many samples are drawn: the design's cost, whatever was drawn.
        guaranteed_total_evolution_time: f64,
        /// Samples drawn; zero with analytic sampling.
        samples: u64,
    },
    /// A robust phase estimation.
    RobustPhaseEstimation {
        /// Evolution time of one application.
        tau: f64,
        /// Tolerance on each measured quadrature.
        tolerance: f64,
        /// Shots per quadrature per generation the Hoeffding bound asks for.
        guaranteed_shots: u64,
        /// Evolution time summed over all shots when that many are drawn:
        /// the design's cost, whatever was drawn.
        guaranteed_total_evolution_time: f64,
        /// The precision the generations deliver.
        precision: f64,
        /// The energy estimate after each generation.
        generations: Vec<f64>,
    },
    /// A complex exponential least-squares fit.
    Qcels {
        /// Evolution time of one application of the base unitary.
        tau: f64,
        /// The depth constant the schedule was built with.
        depth_constant: f64,
        /// The smallest depth constant the published proof allows at the
        /// overlap floor, for an exact signal.
        proven_depth_constant: f64,
        /// Whether the depth constant is at least the proven one.
        proven: bool,
        /// Data points per level.
        points: usize,
        /// Time step of the last level.
        last_time_step: f64,
        /// The nominal maximal runtime `depth_constant / precision`.
        nominal_max_evolution_time: f64,
        /// Estimated ratio of shot noise to the target precision (a
        /// heuristic, not a bound); `null` with analytic sampling.
        shot_noise_ratio: Option<f64>,
        /// Shots per quadrature per data point; zero with analytic sampling.
        shots: u64,
        /// Complex signal values read.
        evaluations: u64,
        /// Root-mean-square misfit of the last level's fit.
        residual: f64,
        /// Every level of the schedule, first to last.
        levels: Vec<QcelsLevelDoc>,
    },
    /// An observable dynamic mode decomposition.
    Odmd {
        /// `complex` or `real`: the part of the signal that was measured.
        signal: &'static str,
        /// The time step.
        time_step: f64,
        /// The limit the spectral bound puts on the time step.
        time_step_limit: f64,
        /// The time step below which the convergence condition holds for
        /// every spectrum.
        unconditional_time_step: f64,
        /// The constant the Hamiltonian was shifted by.
        shift: f64,
        /// Half-width of the window of admissible eigenphases.
        window: f64,
        /// Columns of the data matrices.
        snapshots: usize,
        /// Rows of the data matrices: the time delays.
        delays: usize,
        /// The relative singular-value threshold used.
        threshold: f64,
        /// The noise level the threshold rule assumed; `null` for the exact
        /// signal or an explicit threshold.
        noise_level: Option<f64>,
        /// Whether that noise level is inside the range the published rule
        /// was observed for.
        rule_in_range: bool,
        /// Singular values kept.
        rank: usize,
        /// Singular values of the data matrix above rounding, largest first.
        singular_values: Vec<f64>,
        /// Relative residual of the linear model.
        residual: f64,
        /// Modulus of the chosen eigenvalue; one for an eigenphase.
        modulus: f64,
        /// Every eigenvalue of the projected system matrix.
        modes: Vec<OdmdModeDoc>,
        /// The estimate at smaller sizes of the same data, the full one last.
        trace: Vec<OdmdTraceDoc>,
        /// Difference between the last two estimates of the trace: a
        /// heuristic convergence indicator, not an error bar.
        drift: Option<f64>,
        /// Shots per circuit; zero with analytic sampling.
        shots: u64,
        /// Signal values read.
        evaluations: u64,
    },
    /// A subspace expansion.
    SubspaceExpansion {
        /// Every Ritz value at the chosen threshold, ascending: the ground
        /// state and the excited states the pool reaches.
        energies: Vec<f64>,
        /// `energies[k] − energies[0]`.
        excitation_energies: Vec<f64>,
        /// The pool, identity first.
        pool: Vec<ExcitationDoc>,
        /// First-order bounds on the standard deviation of each Ritz value
        /// from shot noise; `null` with analytic sampling.
        sampling_errors: Option<Vec<f64>>,
        /// The thresholded solve.
        regularisation: RegularisationDoc,
    },
    /// A sample-based diagonalisation.
    SampleBasedDiagonalisation {
        /// Whether the outcomes were drawn from the initial state here
        /// (`state`), given by the request (`counts`), drawn from
        /// time-evolved states simulated here (`time_evolution`) or read
        /// from a counts document (`imported`).
        source: &'static str,
        /// Shots, and the distinct outcomes among them.
        shots: u64,
        /// See `shots`.
        distinct_outcomes: usize,
        /// Whether both spins used the union of the α and β strings.
        spin_symmetrise: bool,
        /// Determinants of the sector.
        sector_dimension: u64,
        /// Every round, in order.
        rounds: Vec<SqdRoundDoc>,
        /// The round (from 1) and the batch (from 0) the energy comes from.
        best_round: usize,
        /// See `best_round`.
        best_batch: usize,
        /// Determinants of the space the energy comes from.
        dimension: usize,
        /// `⟨S²⟩` of its state.
        spin_squared: f64,
        /// Occupations of its natural orbitals, descending.
        natural_occupations: Vec<f64>,
        /// Its heaviest determinants, at most 16, by descending weight.
        leading: Vec<SqdTermDoc>,
        /// What the energy is.
        note: &'static str,
        /// `determinants` when each batch was diagonalised in exactly the
        /// determinants it drew; absent for the product space.
        #[serde(skip_serializing_if = "Option::is_none")]
        selection: Option<&'static str>,
        /// The Krylov states the samples were drawn from, for the
        /// time-evolution sampler.
        #[serde(skip_serializing_if = "Option::is_none")]
        time_evolution: Option<SqdTimeEvolutionDoc>,
        /// What the counts document declared, for imported counts.
        #[serde(skip_serializing_if = "Option::is_none")]
        imported: Option<SqdImportedDoc>,
        /// What the samples were worth, when the request asked.
        #[serde(skip_serializing_if = "Option::is_none")]
        diagnostics: Option<Box<SqdDiagnosticsDoc>>,
    },
}

/// The time-evolution sampler of a sample-based diagonalisation.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SqdTimeEvolutionDoc {
    /// The time step used, in inverse Hartree.
    pub time_step: f64,
    /// Whether the request named it; otherwise it is `π` over the width of
    /// `spectral_enclosure`.
    pub time_step_given: bool,
    /// The interval the sector's spectrum was enclosed in.
    pub spectral_enclosure: [f64; 2],
    /// Shots drawn from each state.
    pub shots_per_state: usize,
    /// The bound asked of every evolved state's truncation error.
    pub tolerance: f64,
    /// Determinants of the sector the states were evolved in.
    pub sector_dimension: usize,
    /// Every Krylov state, in order.
    pub states: Vec<SqdKrylovStateDoc>,
    /// What this sampler is and is not.
    pub statement: &'static str,
}

/// One sampled Krylov state.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct SqdKrylovStateDoc {
    /// `k`.
    pub power: usize,
    /// `k Δt`.
    pub time: f64,
    /// Shots drawn from it.
    pub shots: u64,
    /// Distinct determinants among them.
    pub distinct: usize,
    /// Of those, the ones no earlier state returned.
    pub new_distinct: usize,
    /// `|⟨ψ_0|ψ_k⟩|²`.
    pub survival: f64,
    /// Chebyshev terms of the step that produced it; zero for `k = 0`.
    pub terms: usize,
    /// The truncation bound of that step.
    pub truncation_bound: f64,
    /// `⟨ψ_k|ψ_k⟩ − 1`.
    pub norm_error: f64,
}

/// What an imported counts document declared.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct SqdImportedDoc {
    /// Width of its register.
    pub qubits: usize,
    /// `qubit_0_last` or `qubit_0_first`.
    pub bit_order: &'static str,
    /// `interleaved` or `alpha_then_beta`: the layout the outcomes were
    /// converted from.
    pub spin_orbitals: &'static str,
    /// Its `source` text, carried and not interpreted.
    pub source: Option<String>,
}

/// One point of the discovery curve.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct SqdDiscoveryDoc {
    /// Shots, of those with the sector's electron counts.
    pub shots: u64,
    /// Expected distinct determinants in that many shots.
    pub expected_distinct: f64,
    /// Expected new determinants in one more shot.
    pub new_per_shot: f64,
}

/// One rung of the energy ladder.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct SqdRungDoc {
    /// Most frequent determinants taken.
    pub determinants: usize,
    /// Determinants of the space built from them.
    pub dimension: usize,
    /// Its lowest energy.
    pub energy: f64,
}

/// The classical selection at the dimension of the best batch.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SqdClassicalDoc {
    /// `compared`, `not_requested` or `refused`.
    pub status: &'static str,
    /// Determinants of the classical space.
    pub dimension: Option<usize>,
    /// Its lowest energy.
    pub energy: Option<f64>,
    /// The heat-bath threshold that produced the selection, in Hartree.
    pub epsilon: Option<f64>,
    /// Determinants the selection held before it was truncated.
    pub selected: Option<usize>,
    /// Whether the selection is the whole sector.
    pub complete: Option<bool>,
    /// Determinants of the best batch.
    pub sampled_dimension: Option<usize>,
    /// The energy of the best batch.
    pub sampled_energy: Option<f64>,
    /// `sampled_energy − energy`: positive when the classical selection is
    /// lower.
    pub difference: Option<f64>,
    /// Why the selection refused, when it did.
    pub reason: Option<String>,
}

/// How much of a reference state the samples hold.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct SqdCoverageDoc {
    /// The reference: `casci`.
    pub state: &'static str,
    /// Weight of the reference on the distinct sampled determinants.
    pub sampled_weight: f64,
    /// Weight of the reference on the space of the best batch.
    pub space_weight: f64,
    /// Total-variation distance between the sample's distribution and the
    /// reference's.
    pub total_variation: f64,
}

/// What the samples of a sample-based diagonalisation were worth:
/// `qemicore_estim::sample_diagonalisation::Diagnostics`, member for
/// member.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SqdDiagnosticsDoc {
    /// Shots in the counts.
    pub shots: u64,
    /// Shots whose outcome has the sector's electron counts.
    pub valid_shots: u64,
    /// Distinct outcomes.
    pub distinct_outcomes: usize,
    /// Distinct outcomes with the sector's electron counts.
    pub distinct_valid: usize,
    /// Determinants in the sector.
    pub sector_dimension: u64,
    /// `distinct_valid / sector_dimension`.
    pub sector_fraction: f64,
    /// Valid determinants seen exactly once.
    pub singletons: usize,
    /// The Good–Turing estimate of the probability that one more shot
    /// returns a determinant not yet seen.
    pub unseen_probability: f64,
    /// The discovery curve.
    pub discovery: Vec<SqdDiscoveryDoc>,
    /// Energy against dimension.
    pub ladder: Vec<SqdRungDoc>,
    /// The classical selection at equal dimension.
    pub classical: SqdClassicalDoc,
    /// Coverage of the reference, when one was asked for.
    pub reference: Option<SqdCoverageDoc>,
    /// Where the counts came from: `classical_state`, `simulated_evolution`
    /// or `imported`.
    pub origin: &'static str,
    /// Whether the distribution was produced classically; `null` when the
    /// counts were supplied and this program cannot tell.
    pub classically_produced: Option<bool>,
    /// The same in a sentence, with the classical comparison.
    pub statement: String,
}

/// One level of a QCELS schedule.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct QcelsLevelDoc {
    /// Time step of the level.
    pub time_step: f64,
    /// The interval of energies searched.
    pub interval: [f64; 2],
    /// The energy estimate after the level.
    pub energy: f64,
    /// Modulus of the fitted amplitude: an estimate of the level's weight.
    pub amplitude: f64,
    /// Root-mean-square misfit of the level's fit.
    pub residual: f64,
}

/// One eigenvalue of an ODMD system matrix.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct OdmdModeDoc {
    /// The energy its phase stands for.
    pub energy: f64,
    /// Its modulus.
    pub modulus: f64,
    /// Whether its phase lies in the window of admissible eigenphases.
    pub admissible: bool,
}

/// The ODMD estimate at one smaller size of the same data.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct OdmdTraceDoc {
    /// Columns of the data matrices.
    pub snapshots: usize,
    /// Rows of the data matrices.
    pub delays: usize,
    /// Singular values kept; zero when the decomposition failed.
    pub rank: usize,
    /// The estimate; `null` when no eigenvalue was admissible.
    pub energy: Option<f64>,
}

/// One round of a sample-based diagonalisation.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SqdRoundDoc {
    /// `1` for the postselection round, then one per recovery.
    pub iteration: usize,
    /// Whether outcomes with the wrong electron counts were repaired.
    pub recovered: bool,
    /// Shots whose outcome had the right counts as measured.
    pub valid_shots: u64,
    /// Shots repaired by recovery.
    pub recovered_shots: u64,
    /// Distinct determinants the batches drew from.
    pub distinct: usize,
    /// The lowest batch energy of the round.
    pub energy: f64,
    /// Each batch: energy, space and spin.
    pub batches: Vec<SqdBatchDoc>,
    /// The α occupations, averaged over the batches.
    pub alpha_occupations: Vec<f64>,
    /// The β occupations, averaged over the batches.
    pub beta_occupations: Vec<f64>,
}

/// One batch of a round.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct SqdBatchDoc {
    /// Distinct determinants it drew.
    pub drawn: usize,
    /// α strings of its space.
    pub alpha_strings: usize,
    /// β strings of its space.
    pub beta_strings: usize,
    /// Determinants of its space.
    pub dimension: usize,
    /// Its energy.
    pub energy: f64,
    /// `⟨S²⟩` of its state.
    pub spin_squared: f64,
    /// Residual norm of its diagonalisation.
    pub residual_norm: f64,
}

/// A determinant of the state and its amplitude.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SqdTermDoc {
    /// Character `j` is qubit `j`.
    pub bits: String,
    /// Its amplitude.
    pub coefficient: f64,
}

/// The circuit a method's quantum computer would run, at its shallowest:
/// the Hadamard test of one application of the base unitary.
///
/// Every circuit of a time-signal or Krylov method is this one with the
/// block of the controlled unitary repeated — `solution.cost.max_depth`
/// times in the deepest — and, for the imaginary part, `S†` on the ancilla
/// before its closing `H`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SolveCircuitDoc {
    /// `hadamard_test`.
    pub kind: &'static str,
    /// The part of `⟨ψ|U|ψ⟩` the circuit reads: `real`.
    pub quadrature: &'static str,
    /// Controlled applications of the base unitary in the circuit: one.
    pub power: u64,
    /// The base unitary: `trotter` or `walk`.
    pub unitary: &'static str,
    /// Evolution time of the one application, as the method chose it;
    /// `null` for the walk operator.
    pub evolution_time: Option<f64>,
    /// Width of the circuit: the system, the registers of the unitary and
    /// the ancilla.
    pub qubits: usize,
    /// Classical bits: one, the ancilla's outcome (`0` reads `+1`).
    pub clbits: usize,
    /// The system register is qubits `0 .. system_qubits`.
    pub system_qubits: usize,
    /// The ancilla that controls the unitary and is measured.
    pub ancilla: usize,
    /// Whether the circuit prepares the initial state on the system
    /// register: `false`. It is to be run after a preparation of that state
    /// (the prepare verb writes one for a state specification).
    pub prepares_initial_state: bool,
    /// Instructions of the circuit, not optimized.
    pub instructions: usize,
    /// The circuit as text.
    pub exports: ExportsDoc,
}

/// What a solve produced.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SolveData {
    /// What the Hamiltonian source held.
    pub hamiltonian: OperatorSummary,
    /// `prepared`, `basis` or `amplitudes`.
    pub initial_state: &'static str,
    /// The state, as the prepare verb reports it, for a state specification.
    pub state: Option<Box<StateDoc>>,
    /// Width of the register.
    pub qubits: usize,
    /// The coefficient of the identity: the centre of the interval
    /// `[center − radius, center + radius]` that holds the spectrum.
    pub center: f64,
    /// `Σ|c|` over the other strings.
    pub radius: f64,
    /// `⟨ψ|H|ψ⟩` of the initial state.
    pub mean_energy: f64,
    /// How the base unitary was realised: `exact` (an oracle), `trotter` or
    /// `walk`; `null` for a method that applies none.
    pub unitary: Option<&'static str>,
    /// The seed of the outcome streams.
    pub seed: u64,
    /// The solver's result.
    pub solution: SolutionDoc,
    /// The caller's assumptions, repeated and not checked.
    pub assumptions: AssumptionsDoc,
    /// Exact diagonalisation beside it; `null` above the ceiling of
    /// `qemicore_estim::exact`.
    pub classical: Option<ClassicalDoc>,
    /// What the method reports beyond the common shape.
    pub detail: DetailDoc,
    /// The method's circuit, when the request asked for an export; left out
    /// otherwise.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub circuit: Option<SolveCircuitDoc>,
}

// ───────────────────────────── execution ─────────────────────────────

const fn assurance_name(assurance: Assurance) -> &'static str {
    match assurance {
        Assurance::Bound => "bound",
        Assurance::Estimate => "estimate",
        Assurance::Heuristic => "heuristic",
    }
}

fn solution_doc(solution: &Solution) -> SolutionDoc {
    SolutionDoc {
        method: solution.method,
        energy: solution.energy,
        error: solution.error,
        failure_probability: solution.failure_probability,
        assurance: assurance_name(solution.assurance),
        cost: CostDoc {
            max_depth: solution.cost.max_depth,
            max_evolution_time: solution.cost.max_evolution_time,
            circuits: solution.cost.circuits,
            repetitions: solution.cost.repetitions,
            total_depth: solution.cost.total_depth,
            total_evolution_time: solution.cost.total_evolution_time,
        },
        overlap: match solution.overlap {
            Overlap::AtLeast(value) => OverlapAssumptionDoc {
                kind: "at_least",
                value: Some(value),
            },
            Overlap::Nonzero => OverlapAssumptionDoc {
                kind: "nonzero",
                value: None,
            },
        },
        trotter: solution.trotter.map(|term| TrotterDoc {
            unitary_distance: term.unitary_distance,
            energy_bound: term.energy_bound,
        }),
    }
}

fn regularisation_doc(solved: &Solved) -> RegularisationDoc {
    RegularisationDoc {
        overlap_eigenvalues: solved.overlap_eigenvalues.clone(),
        kept: solved.kept,
        dropped: solved.dropped.clone(),
        cut: solved.cut,
        condition: solved.condition,
        kept_condition: solved.kept_condition,
        ladder: solved
            .ladder
            .iter()
            .map(|rung| RungDoc {
                kept: rung.kept,
                smallest_kept: rung.smallest_kept,
                energy: rung.energy,
            })
            .collect(),
        regularisation_shift: solved.regularisation_shift,
    }
}

/// The initial state of a request on a Hamiltonian that is already loaded.
fn initial_state(ctx: &Ctx, state: &SystemState, qubits: usize) -> Result<Statevector> {
    match state {
        SystemState::Basis(bits) => {
            if bits.len() != qubits || !bits.bytes().all(|b| b == b'0' || b == b'1') {
                return Err(invalid(
                    "solve.initial_state.basis",
                    format!("{bits:?} is not one 0 or 1 for each of the {qubits} qubits"),
                ));
            }
            let index = bits
                .bytes()
                .enumerate()
                .filter(|&(_, b)| b == b'1')
                .fold(0_usize, |acc, (j, _)| acc | (1 << j));
            Statevector::basis(ctx, qubits, index)
        }
        SystemState::Amplitudes(amplitudes) => {
            if amplitudes.len() != 1_usize << qubits {
                return Err(invalid(
                    "solve.initial_state.amplitudes",
                    format!(
                        "{} amplitudes do not describe a state of the {qubits} qubits of the \
                         Hamiltonian",
                        amplitudes.len()
                    ),
                ));
            }
            Statevector::from_amplitudes(
                qubits,
                amplitudes.iter().map(|&a| Complex::real(a)).collect(),
            )
        }
        SystemState::Prepared(_) => Err(QError::Internal {
            location: "quantum::solve".into(),
            message: "a state specification reached the reader of plain states".into(),
        }),
    }
}

fn check_register(qubits: usize) -> Result<()> {
    if qubits > measure::MAX_QUBITS {
        return Err(QError::Unsupported {
            what: format!("an early-fault-tolerant solve on {qubits} qubits"),
            hint: Some(format!(
                "qemicore_estim::measure::MAX_QUBITS is {}: every method runs on the simulated \
                 state",
                measure::MAX_QUBITS
            )),
        });
    }
    Ok(())
}

/// The Hamiltonian, the initial state, and the state's document where it
/// came from a specification.
fn load(
    ctx: &Ctx,
    request: &Solve,
) -> Result<(LoadedOperator, Statevector, Option<Box<StateDoc>>)> {
    if let SystemState::Prepared(spec) = &request.initial_state {
        let fermion = prepare::load_fermion(ctx, &request.hamiltonian)?;
        check_register(fermion.doc.qubits)?;
        let operator = prepare::qubit_operator(&fermion)?;
        let built = prepare::build_state(ctx, &fermion, spec, None)?;
        let state = built.statevector(ctx)?;
        return Ok((operator, state, Some(Box::new(built.doc))));
    }
    let operator = load_operator(ctx, &request.hamiltonian)?;
    let qubits = operator.sum.qubits();
    check_register(qubits)?;
    let state = initial_state(ctx, &request.initial_state, qubits)?;
    Ok((operator, state, None))
}

fn internal(message: &str) -> QError {
    QError::Internal {
        location: "quantum::solve".into(),
        message: message.into(),
    }
}

/// The evolution of a method that chooses its own time.
fn evolution(unitary: Option<SolveUnitary>) -> Result<Evolution> {
    match unitary {
        Some(SolveUnitary::Exact {}) => Ok(Evolution::Exact),
        Some(SolveUnitary::Trotter { order, steps }) => Ok(Evolution::Trotter { order, steps }),
        Some(SolveUnitary::Walk {}) | None => Err(internal(
            "a time-signal method was dispatched without a resolved evolution",
        )),
    }
}

const fn guaranteed(sampling: Sampling) -> solver::Sampling {
    match sampling {
        Sampling::Analytic => solver::Sampling::Analytic,
        Sampling::Guaranteed => solver::Sampling::Guaranteed,
        Sampling::Fixed(shots) => solver::Sampling::Fixed(shots),
    }
}

fn assumed(value: Option<f64>, name: &str) -> Result<f64> {
    value.ok_or_else(|| internal(&format!("the assumption `{name}` was not resolved")))
}

fn run_krylov(ctx: &Ctx, system: &System, request: &Solve) -> Result<(Solution, DetailDoc)> {
    let Method::Krylov {
        dimension,
        step,
        threshold,
        ..
    } = &request.method
    else {
        return Err(internal(
            "a method that is not Krylov reached the Krylov run",
        ));
    };
    let unitary = match (request.unitary, step) {
        (Some(SolveUnitary::Walk {}), _) => Unitary::Walk,
        (Some(SolveUnitary::Exact {}), Some(time)) => Unitary::Exact { time: *time },
        (Some(SolveUnitary::Trotter { order, steps }), Some(time)) => Unitary::Trotter {
            time: *time,
            order,
            steps,
        },
        _ => {
            return Err(internal(
                "a Krylov basis was dispatched without its unitary",
            ));
        }
    };
    let readout = match request.sampling {
        Sampling::Analytic => Readout::Analytic,
        Sampling::Fixed(shots) => Readout::Sampled { shots },
        Sampling::Guaranteed => {
            return Err(internal("guaranteed sampling reached a Krylov run"));
        }
    };
    let out = krylov::run(
        ctx,
        system,
        &krylov::Options {
            unitary,
            dimension: *dimension,
            readout,
            threshold: *threshold,
            seed: Some(request.seed),
        },
    )?;
    let detail = DetailDoc::Krylov {
        energies: out.energies,
        toeplitz_hamiltonian: out.toeplitz_hamiltonian,
        sampling_error: out.sampling_error,
        regularisation: regularisation_doc(&out.solved),
    };
    Ok((out.solution, detail))
}

fn run_expansion(ctx: &Ctx, system: &System, request: &Solve) -> Result<(Solution, DetailDoc)> {
    let Method::SubspaceExpansion {
        pool,
        threshold,
        commutation,
        allocation,
    } = &request.method
    else {
        return Err(internal(
            "a method that is not a subspace expansion reached the expansion",
        ));
    };
    let readout = match request.sampling {
        Sampling::Analytic => subspace_expansion::Readout::Exact,
        Sampling::Fixed(shots) => subspace_expansion::Readout::Sampled(pauli_estimation::Options {
            shots,
            allocation: allocation.into(),
            seed: Some(request.seed),
            grouping: grouping::Options {
                commutation: (*commutation).into(),
            },
        }),
        Sampling::Guaranteed => {
            return Err(internal("guaranteed sampling reached a subspace expansion"));
        }
    };
    let out = subspace_expansion::run(
        ctx,
        system,
        &subspace_expansion::Options {
            pool: subspace_expansion::Pool {
                spin_conserving: pool.spin_conserving,
                diagonal: pool.diagonal,
                doubles: pool.doubles,
            },
            readout,
            threshold: *threshold,
        },
    )?;
    let detail = DetailDoc::SubspaceExpansion {
        energies: out.energies,
        excitation_energies: out.excitation_energies,
        pool: out
            .pool
            .into_iter()
            .map(|excitation| ExcitationDoc {
                creators: excitation.creators,
                annihilators: excitation.annihilators,
            })
            .collect(),
        sampling_errors: out.sampling_errors,
        regularisation: regularisation_doc(&out.solved),
    };
    Ok((out.solution, detail))
}

fn bits_of(state: u64, qubits: usize) -> String {
    (0..qubits)
        .map(|j| if state >> j & 1 == 1 { '1' } else { '0' })
        .collect()
}

/// The outcomes of a sample-based diagonalisation: the request's, or drawn
/// from the initial state.
fn sample_counts(
    ctx: &Ctx,
    state: Option<&Statevector>,
    qubits: usize,
    request: &Solve,
    counts: Option<&Vec<CountSpec>>,
) -> Result<(Vec<(u64, u64)>, &'static str)> {
    if let Some(counts) = counts {
        let mut out = Vec::with_capacity(counts.len());
        for (k, entry) in counts.iter().enumerate() {
            if entry.bits.len() != qubits {
                return Err(invalid(
                    &format!("solve.method.counts[{k}]"),
                    format!(
                        "{:?} has {} characters; the Hamiltonian has {qubits} qubits",
                        entry.bits,
                        entry.bits.len()
                    ),
                ));
            }
            let state = entry
                .bits
                .bytes()
                .enumerate()
                .filter(|&(_, b)| b == b'1')
                .fold(0_u64, |acc, (j, _)| acc | (1 << j));
            out.push((state, entry.count));
        }
        return Ok((out, "counts"));
    }
    let Sampling::Fixed(shots) = request.sampling else {
        return Err(internal(
            "a sample-based diagonalisation without counts reached the run unsampled",
        ));
    };
    measure::check_shots(shots)?;
    let state = state.ok_or_else(|| {
        internal("a sample-based diagonalisation drew shots without holding the state")
    })?;
    let drawn = state.sample(
        ctx,
        shots,
        measure::derive_seed(request.seed, 0x5344_5153, 0),
    )?;
    let out = measure::histogram(drawn)
        .into_iter()
        .map(|(outcome, count)| (outcome as u64, count))
        .collect();
    Ok((out, "state"))
}

/// The rounds of a sample-based diagonalisation, as the result holds them.
fn rounds_doc(rounds: &[sample_diagonalisation::Round]) -> Vec<SqdRoundDoc> {
    rounds
        .iter()
        .map(|round| SqdRoundDoc {
            iteration: round.iteration,
            recovered: round.recovered,
            valid_shots: round.valid_shots,
            recovered_shots: round.recovered_shots,
            distinct: round.distinct,
            energy: round.energy,
            batches: round
                .batches
                .iter()
                .map(|batch| SqdBatchDoc {
                    drawn: batch.drawn,
                    alpha_strings: batch.alpha_strings,
                    beta_strings: batch.beta_strings,
                    dimension: batch.dimension,
                    energy: batch.energy,
                    spin_squared: batch.spin_squared,
                    residual_norm: batch.residual_norm,
                })
                .collect(),
            alpha_occupations: round.alpha_occupations.clone(),
            beta_occupations: round.beta_occupations.clone(),
        })
        .collect()
}

/// A library refusal under the request's own field: the counts document's
/// and the Krylov sampler's fields are the request members that hold them.
fn renamed(error: QError) -> QError {
    const TABLE: [(&str, &str); 3] = [
        (
            "estim.sample_diagonalisation.import.",
            "quantum.solve.method.counts_file.",
        ),
        (
            "estim.sample_diagonalisation.krylov.dimension",
            "quantum.solve.method.time_evolution.krylov_dimension",
        ),
        (
            "estim.sample_diagonalisation.krylov.",
            "quantum.solve.method.time_evolution.",
        ),
    ];
    match error {
        QError::InvalidInput { field, message } => {
            let field = TABLE
                .iter()
                .find_map(|(from, to)| field.strip_prefix(from).map(|rest| format!("{to}{rest}")))
                .unwrap_or(field);
            QError::InvalidInput { field, message }
        }
        other => other,
    }
}

/// The diagnostics of a run, as the result holds them.
fn diagnostics_doc(
    found: &sample_diagnostics::Diagnostics,
    reference: DiagnosticReference,
) -> SqdDiagnosticsDoc {
    use sample_diagnostics::{Classical, Origin};
    let none = SqdClassicalDoc {
        status: "not_requested",
        dimension: None,
        energy: None,
        epsilon: None,
        selected: None,
        complete: None,
        sampled_dimension: None,
        sampled_energy: None,
        difference: None,
        reason: None,
    };
    SqdDiagnosticsDoc {
        shots: found.shots,
        valid_shots: found.valid_shots,
        distinct_outcomes: found.distinct_outcomes,
        distinct_valid: found.distinct_valid,
        sector_dimension: u64::try_from(found.sector_dimension).unwrap_or(u64::MAX),
        sector_fraction: found.sector_fraction,
        singletons: found.singletons,
        unseen_probability: found.unseen_probability,
        discovery: found
            .discovery
            .iter()
            .map(|point| SqdDiscoveryDoc {
                shots: point.shots,
                expected_distinct: point.expected_distinct,
                new_per_shot: point.new_per_shot,
            })
            .collect(),
        ladder: found
            .ladder
            .iter()
            .map(|rung| SqdRungDoc {
                determinants: rung.determinants,
                dimension: rung.dimension,
                energy: rung.energy,
            })
            .collect(),
        classical: match &found.classical {
            Classical::NotRequested => none,
            Classical::Refused(reason) => SqdClassicalDoc {
                status: "refused",
                reason: Some(reason.clone()),
                ..none
            },
            Classical::Compared(compared) => SqdClassicalDoc {
                status: "compared",
                dimension: Some(compared.dimension),
                energy: Some(compared.energy),
                epsilon: Some(compared.epsilon),
                selected: Some(compared.selected),
                complete: Some(compared.complete),
                sampled_dimension: Some(compared.sampled_dimension),
                sampled_energy: Some(compared.sampled_energy),
                difference: Some(compared.difference),
                reason: None,
            },
        },
        reference: found.reference.map(|coverage| SqdCoverageDoc {
            state: match reference {
                DiagnosticReference::Casci => "casci",
                DiagnosticReference::None => "none",
            },
            sampled_weight: coverage.sampled_weight,
            space_weight: coverage.space_weight,
            total_variation: coverage.total_variation,
        }),
        origin: match found.origin {
            Origin::ClassicalState => "classical_state",
            Origin::SimulatedEvolution => "simulated_evolution",
            Origin::Imported => "imported",
        },
        classically_produced: found.classically_produced,
        statement: found.statement.clone(),
    }
}

/// The determinant a basis state names: character `j` is qubit `j`.
fn basis_word(request: &Solve, qubits: usize) -> Result<u64> {
    let SystemState::Basis(bits) = &request.initial_state else {
        return Err(internal(
            "a time-evolution sampler reached the run without a basis state",
        ));
    };
    if bits.len() != qubits || !bits.bytes().all(|b| b == b'0' || b == b'1') {
        return Err(invalid(
            "solve.initial_state.basis",
            format!("{bits:?} is not one 0 or 1 for each of the {qubits} qubits"),
        ));
    }
    Ok(bits
        .bytes()
        .enumerate()
        .filter(|&(_, b)| b == b'1')
        .fold(0_u64, |acc, (j, _)| acc | (1 << j)))
}

#[allow(clippy::too_many_lines)]
fn run_sample_diagonalisation(
    ctx: &Ctx,
    state: Option<&Statevector>,
    qubits: usize,
    fermion: &prepare::Fermion,
    request: &Solve,
) -> Result<(Solution, DetailDoc)> {
    let Method::SampleBasedDiagonalisation {
        samples_per_batch,
        batches,
        iterations,
        spin_symmetrise,
        counts,
        max_determinants,
        selection,
        time_evolution,
        counts_file,
        diagnostics,
        ..
    } = &request.method
    else {
        return Err(internal(
            "a method that is not a sample-based diagonalisation reached it",
        ));
    };
    let sampler = request
        .method
        .sampler()
        .ok_or_else(|| internal("a sample-based diagonalisation has no sampler"))?;
    let held = &fermion.system;
    let sector = qemicore_corr::casci::Sector {
        alpha: held.alpha,
        beta: held.beta,
    };
    let h = qemicore_corr::active::ActiveHamiltonian {
        one_body: held.one_body.clone(),
        two_body: held.two_body.clone(),
        core_energy: held.core_energy,
    };
    let mut krylov = None;
    let mut imported = None;
    let (outcomes, source) = match sampler {
        SamplerSpec::TimeEvolution => {
            let block = time_evolution.unwrap_or_default();
            let defaults = sample_diagonalisation::KrylovOptions::default();
            let options = sample_diagonalisation::KrylovOptions {
                dimension: block.krylov_dimension.unwrap_or(defaults.dimension),
                time_step: block.time_step,
                shots_per_state: block.shots_per_state.unwrap_or(defaults.shots_per_state),
                seed: request.seed,
                tolerance: block.tolerance.unwrap_or(defaults.tolerance),
            };
            let samples = sample_diagonalisation::sample_time_evolution(
                ctx,
                &h,
                sector,
                sample_diagonalisation::Start::Determinant(basis_word(request, qubits)?),
                &options,
            )
            .map_err(renamed)?;
            let outcomes = samples.counts.clone();
            krylov = Some(SqdTimeEvolutionDoc {
                time_step: samples.time_step,
                time_step_given: block.time_step.is_some(),
                spectral_enclosure: [samples.bounds.0, samples.bounds.1],
                shots_per_state: options.shots_per_state,
                tolerance: options.tolerance,
                sector_dimension: samples.sector_dimension,
                states: samples
                    .states
                    .iter()
                    .map(|state| SqdKrylovStateDoc {
                        power: state.power,
                        time: state.time,
                        shots: state.shots,
                        distinct: state.distinct,
                        new_distinct: state.new_distinct,
                        survival: state.survival,
                        terms: state.terms,
                        truncation_bound: state.truncation_bound,
                        norm_error: state.norm_error,
                    })
                    .collect(),
                statement: TIME_EVOLUTION_STATEMENT,
            });
            (outcomes, sampler.name())
        }
        SamplerSpec::Imported => {
            let file = counts_file.as_ref().ok_or_else(|| {
                internal("an imported sampler reached the run without its document")
            })?;
            let read = sample_diagonalisation::import_counts(&file.text, held.one_body.rows())
                .map_err(renamed)?;
            let outcomes = read.counts.clone();
            imported = Some(SqdImportedDoc {
                qubits: read.qubits,
                bit_order: match read.bit_order {
                    sample_diagonalisation::BitOrder::QubitZeroLast => "qubit_0_last",
                    sample_diagonalisation::BitOrder::QubitZeroFirst => "qubit_0_first",
                },
                spin_orbitals: match read.spin_orbitals {
                    sample_diagonalisation::SpinOrbitals::Interleaved => "interleaved",
                    sample_diagonalisation::SpinOrbitals::AlphaThenBeta => "alpha_then_beta",
                },
                source: read.source,
            });
            (outcomes, sampler.name())
        }
        SamplerSpec::State | SamplerSpec::Counts => {
            sample_counts(ctx, state, qubits, request, counts.as_ref())?
        }
    };
    let symmetrise = spin_symmetrise.unwrap_or(sector.alpha == sector.beta);
    let options = sample_diagonalisation::Options {
        samples_per_batch: *samples_per_batch,
        batches: *batches,
        iterations: *iterations,
        spin_symmetrise: symmetrise,
        seed: request.seed,
        space: qemicore_corr::sci::SpaceSettings {
            max_determinants: *max_determinants,
            ..qemicore_corr::sci::SpaceSettings::default()
        },
    };
    // `run_with` at the product selection is `run`, bit for bit.
    let chosen = selection.unwrap_or(SelectionSpec::Product);
    let out =
        sample_diagonalisation::run_with(ctx, &h, sector, &outcomes, &options, chosen.library())?;
    let diagnostics = match diagnostics {
        Some(block) if block.enabled => {
            // The reference the coverage is measured against: the sector's
            // exact ground state, when asked for.
            let exact = match block.reference {
                DiagnosticReference::None => None,
                DiagnosticReference::Casci => Some(qemicore_corr::casci::run(ctx, &h, sector)?),
            };
            let found = sample_diagnostics::diagnose(
                ctx,
                &h,
                sector,
                &outcomes,
                &out,
                &options,
                &sample_diagnostics::DiagnosticOptions {
                    origin: sampler.origin(),
                    selection: chosen.library(),
                    classical: block.classical_comparison,
                    reference: exact.as_ref().map(|state| sample_diagnostics::Reference {
                        determinants: &state.determinants,
                        coefficients: &state.coefficients,
                    }),
                },
            )?;
            Some(Box::new(diagnostics_doc(&found, block.reference)))
        }
        _ => None,
    };
    let mut order: Vec<usize> = (0..out.state.determinants.len()).collect();
    order.sort_by(|&a, &b| {
        out.state.coefficients[b]
            .abs()
            .total_cmp(&out.state.coefficients[a].abs())
            .then(out.state.determinants[a].cmp(&out.state.determinants[b]))
    });
    let leading = order
        .into_iter()
        .take(16)
        .map(|i| SqdTermDoc {
            bits: bits_of(out.state.determinants[i], qubits),
            coefficient: out.state.coefficients[i],
        })
        .collect();
    let detail = DetailDoc::SampleBasedDiagonalisation {
        source,
        shots: out.shots,
        distinct_outcomes: out.distinct_outcomes,
        spin_symmetrise: symmetrise,
        sector_dimension: u64::try_from(out.sector_dimension).unwrap_or(u64::MAX),
        rounds: rounds_doc(&out.rounds),
        best_round: out.best_round,
        best_batch: out.best_batch,
        dimension: out.state.determinants.len(),
        spin_squared: out.state.spin_squared,
        natural_occupations: out.state.natural_occupations.clone(),
        leading,
        note: "the lowest eigenvalue of the Hamiltonian in a space of determinants: a \
               variational upper bound to the sector's ground energy, with no error stated; \
               full CI when the space is the whole sector",
        selection: (chosen == SelectionSpec::Determinants).then_some(chosen.name()),
        time_evolution: krylov,
        imported,
        diagnostics,
    };
    Ok((out.solution, detail))
}

fn run_filter(ctx: &Ctx, system: &System, request: &Solve) -> Result<(Solution, DetailDoc)> {
    let Method::GaussianFilter {
        precision,
        width,
        failure_probability,
    } = &request.method
    else {
        return Err(internal(
            "a method that is not the Gaussian filter reached the filter",
        ));
    };
    let assumptions = &request.assumptions;
    let prior = assumptions
        .prior
        .ok_or_else(|| internal("the assumption `prior` was not resolved"))?;
    let out = gaussian_filter::run(
        ctx,
        system,
        &gaussian_filter::Options {
            precision: *precision,
            overlap: assumed(assumptions.overlap, "overlap")?,
            gap: assumed(assumptions.gap, "gap")?,
            prior: gaussian_filter::Prior {
                energy: prior.energy,
                radius: prior.radius,
            },
            width: *width,
            failure_probability: *failure_probability,
            evolution: evolution(request.unitary)?,
            sampling: guaranteed(request.sampling),
            seed: Some(request.seed),
        },
    )?;
    let detail = DetailDoc::GaussianFilter {
        tau: out.design.tau,
        width: out.design.width,
        harmonics: out.design.harmonics,
        spacing: out.design.spacing,
        grid_points: out.design.grid_points,
        bias: out.design.bias,
        filter_error: out.design.filter_error,
        statistical_error: out.design.statistical_error,
        guaranteed_samples: out.design.samples,
        guaranteed_total_evolution_time: out.design.expected_total_evolution_time,
        samples: out.samples,
    };
    Ok((out.solution, detail))
}

fn run_qcels(ctx: &Ctx, system: &System, request: &Solve) -> Result<(Solution, DetailDoc)> {
    let Method::Qcels {
        precision,
        points,
        depth_constant,
    } = &request.method
    else {
        return Err(internal("a method that is not QCELS reached QCELS"));
    };
    // The sampling is handed on as asked: a guaranteed request the door let
    // through would meet the estimator's own refusal, never another count.
    let out = qcels::run(
        ctx,
        system,
        &qcels::Options {
            precision: *precision,
            overlap: assumed(request.assumptions.overlap, "overlap")?,
            points: *points,
            depth_constant: *depth_constant,
            evolution: evolution(request.unitary)?,
            sampling: guaranteed(request.sampling),
            seed: Some(request.seed),
        },
    )?;
    let detail = DetailDoc::Qcels {
        tau: out.design.tau,
        depth_constant: out.design.depth_constant,
        proven_depth_constant: out.design.proven_depth_constant,
        proven: out.design.proven,
        points: out.design.points,
        last_time_step: out.design.last_time_step,
        nominal_max_evolution_time: out.design.nominal_max_evolution_time,
        shot_noise_ratio: out.design.shot_noise_ratio,
        shots: out.shots,
        evaluations: out.evaluations,
        residual: out.residual,
        levels: out
            .levels
            .iter()
            .map(|level| QcelsLevelDoc {
                time_step: level.time_step,
                interval: [level.interval.0, level.interval.1],
                energy: level.energy,
                amplitude: level.amplitude,
                residual: level.residual,
            })
            .collect(),
    };
    Ok((out.solution, detail))
}

fn run_odmd(ctx: &Ctx, system: &System, request: &Solve) -> Result<(Solution, DetailDoc)> {
    let Method::Odmd {
        snapshots,
        embedding,
        time_step,
        threshold,
        signal,
    } = &request.method
    else {
        return Err(internal("a method that is not ODMD reached ODMD"));
    };
    let out = odmd::run(
        ctx,
        system,
        &odmd::Options {
            snapshots: *snapshots,
            embedding: *embedding,
            time_step: *time_step,
            threshold: *threshold,
            signal: match signal {
                SignalPart::Complex => odmd::Signal::Complex,
                SignalPart::Real => odmd::Signal::Real,
            },
            evolution: evolution(request.unitary)?,
            sampling: guaranteed(request.sampling),
            seed: Some(request.seed),
        },
    )?;
    let detail = DetailDoc::Odmd {
        signal: signal.name(),
        time_step: out.design.time_step,
        time_step_limit: out.design.time_step_limit,
        unconditional_time_step: out.design.unconditional_time_step,
        shift: out.design.shift,
        window: out.design.window,
        snapshots: out.design.snapshots,
        delays: out.design.delays,
        threshold: out.design.threshold,
        noise_level: out.design.noise_level,
        rule_in_range: out.design.rule_in_range,
        rank: out.decomposition.rank,
        singular_values: out.decomposition.singular_values,
        residual: out.decomposition.residual,
        modulus: out.decomposition.modulus,
        modes: out
            .decomposition
            .modes
            .iter()
            .map(|mode| OdmdModeDoc {
                energy: mode.energy,
                modulus: mode.modulus,
                admissible: mode.admissible,
            })
            .collect(),
        trace: out
            .trace
            .iter()
            .map(|point| OdmdTraceDoc {
                snapshots: point.snapshots,
                delays: point.delays,
                rank: point.rank,
                energy: point.energy,
            })
            .collect(),
        drift: out.drift,
        shots: out.shots,
        evaluations: out.evaluations,
    };
    Ok((out.solution, detail))
}

/// The methods that read a time signal at a time they choose.
fn run_signal(ctx: &Ctx, system: &System, request: &Solve) -> Result<(Solution, DetailDoc)> {
    match &request.method {
        Method::Qcels { .. } => return run_qcels(ctx, system, request),
        // Reads no overlap, so it never reaches the lookup below.
        Method::Odmd { .. } => return run_odmd(ctx, system, request),
        _ => {}
    }
    let seed = Some(request.seed);
    let evolution = evolution(request.unitary)?;
    let sampling = guaranteed(request.sampling);
    let overlap = assumed(request.assumptions.overlap, "overlap")?;
    match &request.method {
        Method::StatisticalPhaseEstimation {
            precision,
            failure_probability,
        } => {
            let out = statistical_phase_estimation::run(
                ctx,
                system,
                &statistical_phase_estimation::Options {
                    precision: *precision,
                    overlap,
                    failure_probability: *failure_probability,
                    evolution,
                    sampling,
                    seed,
                },
            )?;
            let detail = DetailDoc::StatisticalPhaseEstimation {
                tau: out.design.tau,
                resolution: out.design.resolution,
                width: out.design.width,
                harmonics: out.design.harmonics,
                filter_error: out.design.filter_error,
                grid_points: out.design.grid_points,
                guaranteed_samples: out.design.samples,
                guaranteed_total_evolution_time: out.design.expected_total_evolution_time,
                samples: out.samples,
                interval: [out.interval.0, out.interval.1],
            };
            Ok((out.solution, detail))
        }
        Method::GaussianFilter { .. } => run_filter(ctx, system, request),
        Method::RobustPhaseEstimation {
            precision,
            failure_probability,
        } => {
            let out = robust_phase_estimation::run(
                ctx,
                system,
                &robust_phase_estimation::Options {
                    precision: *precision,
                    overlap,
                    failure_probability: *failure_probability,
                    evolution,
                    sampling,
                    seed,
                },
            )?;
            let detail = DetailDoc::RobustPhaseEstimation {
                tau: out.design.tau,
                tolerance: out.design.tolerance,
                guaranteed_shots: out.design.shots,
                guaranteed_total_evolution_time: out.design.total_evolution_time,
                precision: out.design.precision,
                generations: out.generations,
            };
            Ok((out.solution, detail))
        }
        Method::Qcels { .. } => run_qcels(ctx, system, request),
        Method::Odmd { .. } => run_odmd(ctx, system, request),
        Method::Krylov { .. }
        | Method::SubspaceExpansion { .. }
        | Method::SampleBasedDiagonalisation { .. } => Err(internal(
            "a subspace method reached the time-signal methods",
        )),
    }
}

/// Run the method of a resolved request on `system`.
fn dispatch(
    ctx: &Ctx,
    system: &System,
    fermion: Option<&prepare::Fermion>,
    request: &Solve,
) -> Result<(Solution, DetailDoc)> {
    match &request.method {
        Method::Krylov { .. } => run_krylov(ctx, system, request),
        Method::SubspaceExpansion { .. } => run_expansion(ctx, system, request),
        Method::SampleBasedDiagonalisation { .. } => {
            let fermion = fermion.ok_or_else(|| {
                internal("a sample-based diagonalisation reached the run without its dump")
            })?;
            run_sample_diagonalisation(ctx, Some(system.state()), system.qubits(), fermion, request)
        }
        Method::StatisticalPhaseEstimation { .. }
        | Method::GaussianFilter { .. }
        | Method::RobustPhaseEstimation { .. }
        | Method::Qcels { .. }
        | Method::Odmd { .. } => run_signal(ctx, system, request),
    }
}

/// A sample-based diagonalisation whose sampler holds no statevector —
/// supplied or imported counts, or the time-evolution sampler, which evolves
/// in the particle-number sector — on a register above the statevector
/// ceiling: run on the dump alone. The initial state must be a basis state,
/// whose mean energy is read off the diagonal Pauli strings; no state is
/// held and there is no classical default.
fn solve_from_counts(ctx: &Ctx, request: &Solve, fermion: &prepare::Fermion) -> Result<SolveData> {
    let operator = prepare::qubit_operator(fermion)?;
    let qubits = operator.sum.qubits();
    let SystemState::Basis(bits) = &request.initial_state else {
        return Err(invalid(
            "solve.initial_state",
            format!(
                "above {} qubits the state is not held, so a sample-based diagonalisation of \
                 supplied counts or of time-evolved states takes its initial state as a basis \
                 state",
                measure::MAX_QUBITS
            ),
        ));
    };
    if bits.len() != qubits || !bits.bytes().all(|b| b == b'0' || b == b'1') {
        return Err(invalid(
            "solve.initial_state.basis",
            format!("{bits:?} is not one 0 or 1 for each of the {qubits} qubits"),
        ));
    }
    let index = bits
        .bytes()
        .enumerate()
        .filter(|&(_, b)| b == b'1')
        .fold(0_u64, |acc, (j, _)| acc | (1 << j));
    let (mut center, mut radius, mut mean_energy) = (0.0, 0.0, 0.0);
    for (string, coefficient) in qemicore_qir::pauli_rotation::real_terms(&operator.sum)? {
        if string == qemicore_ops::PauliString::IDENTITY {
            center = coefficient;
        } else {
            radius += coefficient.abs();
        }
        if string.x == 0 {
            let parity = (string.z & index).count_ones() % 2;
            mean_energy += if parity == 0 {
                coefficient
            } else {
                -coefficient
            };
        }
    }
    let (solution, detail) = run_sample_diagonalisation(ctx, None, qubits, fermion, request)?;
    Ok(SolveData {
        hamiltonian: operator.summary,
        initial_state: "basis",
        state: None,
        qubits,
        center,
        radius,
        mean_energy,
        unitary: None,
        seed: request.seed,
        solution: solution_doc(&solution),
        assumptions: AssumptionsDoc {
            overlap: None,
            gap: None,
            prior: None,
            checked: false,
            note: "a sample-based diagonalisation reads no assumption",
        },
        classical: None,
        detail,
        circuit: None,
    })
}

/// Run a resolved solve request.
/// The base unitary a circuit-mode method ran: the request's realisation at
/// the evolution time the method used.
fn base_unitary(request: &Solve, detail: &DetailDoc) -> Result<Unitary> {
    let (order, steps) = match request.unitary {
        Some(SolveUnitary::Walk {}) => return Ok(Unitary::Walk),
        Some(SolveUnitary::Trotter { order, steps }) => (order, steps),
        Some(SolveUnitary::Exact {}) | None => {
            return Err(internal(
                "a circuit export reached a method without a circuit",
            ));
        }
    };
    let time = match (&request.method, detail) {
        (
            Method::Krylov {
                step: Some(step), ..
            },
            _,
        ) => *step,
        (
            _,
            DetailDoc::StatisticalPhaseEstimation { tau, .. }
            | DetailDoc::GaussianFilter { tau, .. }
            | DetailDoc::RobustPhaseEstimation { tau, .. }
            | DetailDoc::Qcels { tau, .. },
        ) => *tau,
        (_, DetailDoc::Odmd { time_step, .. }) => *time_step,
        _ => {
            return Err(internal(
                "a circuit export found no evolution time on the method's result",
            ));
        }
    };
    Ok(Unitary::Trotter { time, order, steps })
}

/// The Hadamard test of one application of the method's base unitary, in
/// the formats the request names.
fn circuit_doc(
    ctx: &Ctx,
    system: &System,
    request: &Solve,
    detail: &DetailDoc,
) -> Result<SolveCircuitDoc> {
    let unitary = base_unitary(request, detail)?;
    let engine = Engine::new(ctx, system, unitary)?;
    let circuit = engine.circuit(&Word::power(1), Quadrature::Real)?;
    let ancilla = engine
        .ancilla()
        .ok_or_else(|| internal("a circuit-mode engine has no ancilla"))?;
    let exports = exported(
        ctx,
        &circuit,
        &request.export,
        super::qir_version(request.qir_version),
        "lowered",
    )?;
    Ok(SolveCircuitDoc {
        kind: "hadamard_test",
        quadrature: "real",
        power: 1,
        unitary: match unitary {
            Unitary::Walk => "walk",
            _ => "trotter",
        },
        evolution_time: match unitary {
            Unitary::Walk => None,
            other => Some(other.time()),
        },
        qubits: circuit.qubits(),
        clbits: circuit.clbits(),
        system_qubits: system.qubits(),
        ancilla,
        prepares_initial_state: false,
        instructions: circuit.len(),
        exports,
    })
}

/// Run a resolved solve.
///
/// The second value is the refusal of an export that was asked for: the data
/// is whole, and the format that could not hold the circuit says why.
pub(super) fn solve(ctx: &Ctx, request: &Solve) -> Result<(SolveData, Option<QError>)> {
    ctx.check_cancelled()?;
    if request
        .method
        .sampler()
        .is_some_and(|sampler| sampler != SamplerSpec::State)
    {
        let fermion = prepare::load_fermion(ctx, &request.hamiltonian)?;
        if fermion.doc.qubits > measure::MAX_QUBITS {
            return solve_from_counts(ctx, request, &fermion).map(|data| (data, None));
        }
    }
    let (operator, state, state_doc) = load(ctx, request)?;
    let qubits = operator.sum.qubits();
    // The spectrum is the classical default and the exact-evolution oracle;
    // above its ceiling a system is built without one, and a request for the
    // oracle is refused by the module that would have applied it.
    // Above it, a request for the oracle is given the spectrum of the
    // particle-number sector its state lies in, when there is one to hold
    // (2026-12-03: such a request was refused, so no result that existed
    // moves); every other request above the ceiling is built as it was,
    // without a spectrum and without its cost.
    let system = if qubits <= exact::MAX_EXACT_QUBITS {
        System::with_spectrum(ctx, &operator.sum, &state)?
    } else if matches!(request.unitary, Some(SolveUnitary::Exact {})) {
        System::with_sector_spectrum(ctx, &operator.sum, &state)?
    } else {
        System::new(&operator.sum, &state)?
    };
    let mean_energy = system.mean_energy(ctx)?;
    let fermion = if matches!(request.method, Method::SampleBasedDiagonalisation { .. }) {
        Some(prepare::load_fermion(ctx, &request.hamiltonian)?)
    } else {
        None
    };
    let (mut solution, detail) = dispatch(ctx, &system, fermion.as_ref(), request)?;
    if fermion.is_some() {
        // The estimator works on the dump, not on the system: the classical
        // default is read here, as the other methods read it in theirs.
        solution.classical = system.classical()?;
    }
    let circuit = if request.export.is_empty() {
        None
    } else {
        Some(circuit_doc(ctx, &system, request, &detail)?)
    };
    let failure = circuit
        .as_ref()
        .and_then(|doc| doc.exports.qir_refusal.clone());
    let data = SolveData {
        hamiltonian: operator.summary,
        initial_state: match request.initial_state {
            SystemState::Basis(_) => "basis",
            SystemState::Amplitudes(_) => "amplitudes",
            SystemState::Prepared(_) => "prepared",
        },
        state: state_doc,
        qubits,
        center: system.center(),
        radius: system.radius(),
        mean_energy,
        unitary: request.unitary.map(SolveUnitary::name),
        seed: request.seed,
        solution: solution_doc(&solution),
        assumptions: AssumptionsDoc {
            overlap: request.assumptions.overlap,
            gap: request.assumptions.gap,
            prior: request.assumptions.prior,
            checked: false,
            note: "supplied by the request and not checked: the statement of the error holds \
                   given them. Where `classical` is present its `overlap` is the weight that is \
                   actually there",
        },
        classical: solution.classical.map(|classical| ClassicalDoc {
            dimension: classical.dimension,
            lowest_eigenvalue: classical.lowest_eigenvalue,
            ground_energy: classical.ground_energy,
            overlap: classical.overlap,
        }),
        detail,
        circuit,
    };
    Ok((data, failure))
}

/// The capability entries of the two methods that fit the time signal.
fn fitted_signal_capabilities() -> (serde_json::Value, serde_json::Value) {
    let qcels = serde_json::json!({
                       "parameters": ["precision", "points", "depth_constant"],
                       "aliases": ["quantum_complex_exponential_least_squares"],
                       "unitary": ["exact", "trotter"],
                       "default_points": qcels::DEFAULT_POINTS,
                       "max_points": qcels::MAX_POINTS,
                       "min_overlap": qcels::MIN_OVERLAP,
                       "depth_constant_range": [qcels::MIN_DEPTH_CONSTANT,
                                                qcels::MAX_DEPTH_CONSTANT],
                       "sampling": ["analytic", "fixed"],
                       "assumptions": ["overlap"],
                       "assurance": "bound for the exact signal of exact evolution at or above \
                                     the proven depth constant; estimate with a product \
                                     formula; heuristic, with no error stated, for a sampled \
                                     signal or a smaller depth constant. The proven depth \
                                     constant is below robust phase estimation's only above \
                                     an overlap of about 0.97"});
    let odmd = serde_json::json!({
                       "parameters": ["snapshots", "embedding", "time_step", "threshold",
                                      "signal"],
                       "aliases": ["observable_dynamic_mode_decomposition"],
                       "unitary": ["exact", "trotter"],
                       "signal": ["complex", "real"],
                       "default_embedding": odmd::DEFAULT_EMBEDDING,
                       "max_snapshots": odmd::MAX_SNAPSHOTS,
                       "default_time_step_fraction": odmd::STEP_FRACTION,
                       "default_threshold": odmd::DEFAULT_THRESHOLD,
                       "sampling": ["analytic", "fixed"],
                       "assumptions": [],
                       "assurance": "heuristic: no error is stated; the residual, the kept \
                                     rank, the trace and its drift are diagnostics"});
    (qcels, odmd)
}

/// What the solve verb offers, for the capability document.
#[allow(
    clippy::too_many_lines,
    reason = "one document, written out member by member from the constants it states"
)]
pub(super) fn capabilities() -> serde_json::Value {
    use qemicore_estim::hadamard_test;
    let (qcels, odmd) = fitted_signal_capabilities();
    let mut document = serde_json::json!({
        "hamiltonian_formats": ["fcidump", "openfermion_qubit", "qiskit_labels",
                                "openfermion_fermion"],
        "initial_state": {"prepared": "a state specification, for an FCIDUMP; see `states`",
                          "basis": "one 0 or 1 per qubit",
                          "amplitudes": "real, normalised, 2^qubits of them"},
        "max_qubits": measure::MAX_QUBITS,
        "methods": {
            "krylov": {"parameters": ["basis", "dimension", "step", "threshold"],
                       "basis": {"real_time": ["exact", "trotter"], "chebyshev": ["walk"]},
                       "max_dimension": krylov::MAX_DIMENSION,
                       "default_threshold": default_threshold(),
                       "sampling": ["analytic", "fixed"],
                       "assumptions": [],
                       "assurance": "heuristic with analytic matrices, estimate with sampled \
                                     ones: nothing bounds a Ritz value from the true energy"},
            "statistical_phase_estimation": {
                       "parameters": ["precision", "failure_probability"],
                       "unitary": ["exact", "trotter"],
                       "default_failure_probability": default_failure(),
                       "sampling": ["analytic", "guaranteed", "fixed"],
                       "assumptions": ["overlap"]},
            "gaussian_filter": {
                       "parameters": ["precision", "width", "failure_probability"],
                       "unitary": ["exact", "trotter"],
                       "default_failure_probability": default_failure(),
                       "sampling": ["analytic", "guaranteed", "fixed"],
                       "assumptions": ["overlap", "gap", "prior"]},
            "robust_phase_estimation": {
                       "parameters": ["precision", "failure_probability"],
                       "unitary": ["exact", "trotter"],
                       "default_failure_probability": default_failure(),
                       "min_overlap": robust_phase_estimation::MIN_OVERLAP,
                       "sampling": ["analytic", "guaranteed", "fixed"],
                       "assumptions": ["overlap"]},
            "subspace_expansion": {
                       "parameters": ["pool", "threshold", "commutation", "allocation"],
                       "pool": ["spin_conserving", "diagonal", "doubles"],
                       "unitary": [],
                       "max_operators": subspace_expansion::MAX_OPERATORS,
                       "max_qubits": subspace_expansion::MAX_QUBITS,
                       "default_threshold": default_threshold(),
                       "sampling": ["analytic", "fixed"],
                       "assumptions": [],
                       "reports": "ground and excited states of the subspace"},
            "sample_based_diagonalisation": {
                       "parameters": ["samples_per_batch", "batches", "iterations",
                                      "spin_symmetrise", "counts", "max_determinants",
                                      "selection", "sampler", "time_evolution", "counts_file",
                                      "diagnostics"],
                       "aliases": ["sqd"],
                       "selection": {
                           "values": ["product", "determinants"],
                           "default": "product",
                           "product": "the product of the distinct alpha and beta strings a batch drew (Robledo-Moreno et al.)",
                           "determinants": "exactly the determinants a batch drew, with their spin partners under spin symmetrisation (Kanno et al.)",
                           "identity": "the default spelled out is absence: a request without the member is the request it was"},
                       "sampler": {
                           "values": ["state", "counts", "time_evolution", "imported"],
                           "state": "sampling: {fixed: N} shots of the initial state held here",
                           "counts": "the request's own counts: [{bits, count}]",
                           "time_evolution": "the time_evolution block: exp(-i k dt H) of the initial basis state, k = 0 .. d-1, sampled and pooled (sample-based Krylov diagonalisation)",
                           "imported": "counts_file: {text}, a qemicore.sqd-counts/1 document",
                           "inferred": "left out, it is read from which input the request gives; two inputs are refused by field",
                           "written_back": "for time_evolution and imported only"},
                       "time_evolution": {
                           "krylov_dimension": {"default": sample_diagonalisation::DEFAULT_KRYLOV_DIMENSION, "max": sample_diagonalisation::MAX_KRYLOV_DIMENSION},
                           "time_step": "absent: pi over the width of the interval the sector's spectrum is enclosed in (shorter than the step of the published convergence theorem, never longer)",
                           "shots_per_state": {"default": sample_diagonalisation::KrylovOptions::default().shots_per_state},
                           "tolerance": {"default": sample_diagonalisation::KrylovOptions::default().tolerance},
                           "initial_state": "a basis state: the reference determinant",
                           "statement": TIME_EVOLUTION_STATEMENT,
                           "register": "bounded by the sector simulator's memory admission; runs on the dump alone above the statevector ceiling"},
                       "counts_file": {
                           "schema": sample_diagonalisation::COUNTS_SCHEMA,
                           "fields": ["schema", "qubits", "bit_order", "spin_orbitals", "source", "counts"],
                           "bit_order": ["qubit_0_last", "qubit_0_first"],
                           "spin_orbitals": ["interleaved", "alpha_then_beta"],
                           "identity": "the document enters the request's identity by its digest",
                           "not_checked": "that the counts belong to the Hamiltonian or its orbitals"},
                       "diagnostics": {
                           "members": {"enabled": true, "classical_comparison": true, "reference": ["none", "casci"]},
                           "reports": "detail.diagnostics: unique configurations and the fraction of the sector, the discovery curve and the Good-Turing unseen probability, energy against dimension, heat-bath selected CI at the dimension of the best batch, coverage of the reference, the origin of the samples and a statement ready to print",
                           "origin": {"state": "classical_state", "time_evolution": "simulated_evolution", "counts": "imported", "imported": "imported"},
                           "identity": "a block with enabled: false is the request without the block"},
                       "measured": SAMPLING_FINDING,
                       "hamiltonian_formats": ["fcidump"],
                       "unitary": [],
                       "default_samples_per_batch": sample_diagonalisation::DEFAULT_SAMPLES_PER_BATCH,
                       "default_batches": sample_diagonalisation::DEFAULT_BATCHES,
                       "default_iterations": sample_diagonalisation::DEFAULT_ITERATIONS,
                       "max_batches": sample_diagonalisation::MAX_BATCHES,
                       "max_iterations": sample_diagonalisation::MAX_ITERATIONS,
                       "default_max_determinants": default_max_determinants(),
                       "max_orbitals": sample_diagonalisation::MAX_ORBITALS,
                       "sampling": ["fixed", "counts", "time_evolution", "imported"],
                       "assumptions": [],
                       "assurance": "heuristic: a variational upper bound, no error stated"},
        },
        "unitary": {"exact": {"what": "exact evolution by diagonalisation: an oracle, not a \
                                       circuit",
                              "max_qubits": exact::MAX_EXACT_QUBITS,
                              "sector": {"what": "above max_qubits, the block of the \
                                                  particle-number sector the initial state \
                                                  lies in (set qubits of even and of odd \
                                                  index: N_alpha and N_beta of a \
                                                  Jordan-Wigner dump), when the Hamiltonian \
                                                  conserves it; refused otherwise",
                                         "max_states": exact::MAX_SECTOR_DIMENSION,
                                         "classical": "the classical default of such a \
                                                       result is the sector's: its \
                                                       dimension, and the sector's lowest \
                                                       eigenvalue, not the operator's"}},
                    "trotter": {"parameters": ["order", "steps"],
                                "default_order": default_order(),
                                "default_steps": default_steps(),
                                "error": "measured against exact evolution where the spectrum \
                                          is held, and reported as an entry of its own"},
                    "walk": {"what": "the qubitization walk operator"},
                    "max_depth": hadamard_test::MAX_DEPTH},
        "sampling": {"analytic": "expectation values read off the state",
                     "guaranteed": "the count the method's bound asks for",
                     "fixed": "a count the caller names",
                     "default": "analytic",
                     "max_shots": measure::MAX_SHOTS},
        "assumptions": {"fields": ["overlap", "gap", "prior"],
                        "checked": false,
                        "echoed_on_the_result": true,
                        "a_missing_or_an_unread_one": "refused"},
        "classical_default": {"what": "exact diagonalisation beside every result",
                              "max_qubits": exact::MAX_EXACT_QUBITS},
        "export": {"formats": ["qasm3", "qir"],
                   "what": "the Hadamard test of one application of the method's base unitary \
                            at the evolution time the method chose, real quadrature, with the \
                            ancilla measured: data.circuit",
                   "unitary": ["trotter", "walk"],
                   "refused": "the exact unitary (an oracle) and the methods that apply no \
                               unitary",
                   "prepares_initial_state": false,
                   "deeper_circuits": "repeat the controlled block; solution.cost.max_depth \
                                       times in the deepest",
                   "qir_version": [1, 2]},
        "executes_on": "the simulated statevector; no hardware backend",
    });
    document["methods"]["qcels"] = qcels;
    document["methods"]["odmd"] = odmd;
    document
}
