//! Quantum documents: compile a circuit, simulate one, convert between
//! formats, prepare an initial state, estimate its properties, solve for its
//! energy, cost a materials model, embed a lattice model, read a hardware
//! result back.
//!
//! The quantum crates below this one — `qemicore_qir`, `qemicore_sim`,
//! `qemicore_interop`, `qemicore_stateprep`, `qemicore_estim` — are libraries
//! of typed values. This module is the one door a *document* reaches them
//! through: a self-contained JSON request in, a JSON result out, the shape
//! [`crate::model_document`] already uses for a job that is not a `JobSpec`.
//! Ten verbs:
//!
//! - **compile** ([`Compile`]) — a Hamiltonian and a construction become a
//!   logical circuit, with its registers, its structural counts, its gate
//!   counts before and after optimization, and the circuit as text on request;
//! - **simulate** ([`Simulate`]) — a circuit as text is executed on one of the
//!   native simulators, with the classical bits, sampled counts, expectation
//!   values and whatever the backend has to report about itself;
//! - **convert** ([`Convert`]) — one text format is read and another written:
//!   circuits, operators, other programs' decks (as the neutral foreign job
//!   or translated into a native `JobSpec` with a report of what the
//!   translation did), their logs, and the output files of plane-wave and
//!   Wannier programs as records;
//! - **prepare** ([`Prepare`]) — a fermionic Hamiltonian and a state
//!   specification ([`StateSpec`]) become an initial state: its classical
//!   energy, what truncation cost, its overlap with the ground state with
//!   every figure labelled, and its preparation circuit on request;
//! - **estimate** ([`Estimate`]) — the reduced density matrices, particle
//!   number, spin and energy of such a state, exactly or from simulated
//!   shots with a standard error on every figure, and what a precision
//!   target costs in state preparations;
//! - **solve** ([`Solve`]) — the ground energy by an early-fault-tolerant
//!   algorithm, in the solver shape: the estimate, what its
//!   error statement rests on, depth and repetitions, the caller's
//!   assumptions echoed, and exact diagonalisation beside it;
//! - **cost** ([`Cost`]) — a published fault-tolerant cost model of a
//!   materials Hamiltonian from its parameters alone: the Hubbard model,
//!   plane-wave first quantization, Bloch orbitals. The logical cost, what
//!   the model's module says about its source's tables, and the physical
//!   estimate a resource job would make from the same logical cost;
//! - **embed** ([`Embed`]) — a Hubbard-class lattice model embedded by DMET
//!   or DMFT: energies per site, double occupancy, the quasiparticle weight,
//!   the history and the method's error terms, and on request the quantum
//!   region as an FCIDUMP for the verbs above;
//! - **import_results** ([`ImportResults`]) — a hardware-result document read
//!   back against the program it answers, matched by the hash of the
//!   program's text: the measured expectation values of observables diagonal
//!   in the program's measured basis, each with its standard error, the
//!   counts corrected for readout error on request; or one Hamiltonian's
//!   `⟨H⟩` combined over the results of its grouped measurement programs;
//! - **measurement_programs** ([`MeasurementPrograms`]) — the programs a
//!   grouped Pauli estimate of `⟨H⟩` needs, one per measurement setting,
//!   and the calibration programs a readout mitigation reads, each with the
//!   hash a hardware result is matched by.
//!
//! A state specification means the same state wherever it appears: the
//! estimate and solve verbs, and the compile verb's initial state, resolve
//! it through the prepare verb's own code.
//!
//! No method is defined here. Every construction, pass, simulator and reader
//! is a method module of its own crate with its own card; this module chooses
//! among them, hands them the request's values unchanged, and writes down what
//! they returned. A ceiling a request runs into is the ceiling of the module
//! that enforces it, in that module's words.
//!
//! # Identity
//!
//! A request is resolved before anything runs: every default is written into
//! it ([`resolve`]), so a default spelled out and a default left out are one
//! request. The identity is the resolved request with each embedded source
//! text replaced by its BLAKE3 digest and length, and the content hash of the
//! identity is the result's id. The seed is part of it; where a result file
//! lands is not, because no path is ever part of a request.
//!
//! # Determinism
//!
//! A result holds no timestamp, no wall time, no path and no host name: the
//! same request gives the same bytes on every run and at every thread count,
//! which is what the simulators underneath promise and what the tests of this
//! module hold them to.
//!
//! # Failures
//!
//! Text that is not a request — malformed JSON, an unknown field, a verb or a
//! construction that does not exist, a combination of fields that names no
//! calculation — is refused before an identity exists, as an error. After
//! that, a refusal is a result: `status` is `fail`, the error is carried whole
//! and the id is the one a successful run would have had. Two refusals keep
//! their `data` beside the error, because the data is what the caller needs to
//! act on it: a deck with keywords that were not understood
//! ([`Convert::accept_unmapped`]), and a part of the result that was asked
//! for by name and refused by the module that makes it — a circuit that could
//! not be written in a format, or a force cost with no constant to state.
//!
//! # Conventions
//!
//! Qubit `j` is bit `j` of a basis-state index, least significant first, in
//! every crate below. Wherever this module writes a register as a string of
//! `0` and `1`, character `k` is the `k`-th qubit or bit named — so a string
//! over qubits in ascending order reads least significant bit first — and
//! where the register is at most 64 wide the same value is also given as the
//! integer `Σ_k bit_k·2^k`.

use qemicore_common::ctx::Ctx;
use qemicore_common::hash::content_hash;
use qemicore_common::{QError, Result};
use qemicore_interop::operator_text;
use qemicore_ops::{Complex, PauliString, PauliSum, jordan_wigner};
use qemicore_qir::Circuit;
use qemicore_tensor::dense::Matrix;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

mod combine;
mod compile;
mod convert;
mod cost;
mod embed;
mod energy_readout;
mod estimate;
mod import;
mod materials;
mod prepare;
mod simulate;
mod solve;
pub mod store;

#[cfg(test)]
mod state_tests;
#[cfg(test)]
mod tests;

pub use combine::{
    CombinedData, ErrorTermDoc, EstimateDoc, GroupDoc, MeasurementProgramDoc, MeasurementPrograms,
    MeasurementProgramsData,
};
pub use compile::{
    CompileData, ExportsDoc, GateCountsDoc, LogicalDoc, OptimizationDoc, PreparationDoc,
    ReadoutDoc, RegisterDoc, StructureDoc,
};
pub use convert::{
    ConvertData, EntryDoc, ForeignJobDoc, LogDoc, RECORD_BYTES_PER_SOURCE_BYTE, TranslationDoc,
};
pub use cost::{
    ArithmeticSpec, BlochRepresentation, CONSTRUCTION_NOTE, CONSTRUCTION_TABLE_CHECK, Cost,
    CostCircuitDoc, CostData, CostModel, CostPhysicalDoc, DifferenceSetSpec, HouseCostDoc,
    HubbardScheme, InterpolationSpec, LogicalCostDoc, PhysicalSpec, RegistersSpec, SpeciesSpec,
    TableCheckDoc, UNVERIFIED_MARKER,
};
pub use embed::{
    BoundarySpec, DmetFit, DmetSolver, Embed, EmbedData, EmbedMethod, EmbedModel, EmbedTermDoc,
    RegionDoc,
};
pub use estimate::{
    AccountDoc, Allocation, Basis, ChecksDoc, Commutation, CountBasisDoc, DerivativeSpec,
    DroppedDoc, Estimate, EstimateData, Estimator, ExactRdmDoc, ForceComponentDoc, ForceCost,
    ForceCostDoc, ForceEstimator, ForceReportDoc, OneRdmDoc, Properties, PropertiesDoc,
    PropertyAccountDoc, PropertyCountDoc, PropertyDoc, PropertySectorDoc, PropertyTarget,
    SamplingDoc, ScalarDoc, Target, TwoChecksDoc, TwoRdmDoc,
};
pub use import::{
    BackendDoc, CalibrationDoc, ImportData, ImportOutput, ImportResults, ImportedDoc, MeasuredDoc,
    MitigatedDoc, MitigationDoc, MitigationName, ProgramDoc, RateDoc, ResultSource, StringDoc,
};
pub use prepare::{
    CANONICAL_TOLERANCE, CiSource, CutDoc, DescriptorsDoc, DeterminantDoc, DeterminantRef,
    DeterminantTerm, EntropiesDoc, ExactDoc, FermionDoc, FigureDoc, FockDoc, OverlapDoc,
    OverlapSpec, PreparationCircuitDoc, PreparationGatesDoc, Prepare, PrepareData, ReferenceDoc,
    RepetitionsDoc, SourceDoc, StateDoc, StateSpec, SweepDoc,
};
pub use simulate::{
    CountDoc, ExpectationDoc, ResourceTraceDoc, SamplesDoc, SimulateData, TruncationDoc,
};
pub use solve::{
    Assumptions, AssumptionsDoc, ClassicalDoc, CostDoc, CountSpec, DetailDoc, ExcitationDoc,
    KrylovBasis, Method, OverlapAssumptionDoc, PoolSpec, PriorSpec, RegularisationDoc, RungDoc,
    Sampling, SolutionDoc, Solve, SolveData, SolveUnitary, SqdBatchDoc, SqdRoundDoc, SqdTermDoc,
    TrotterDoc,
};

/// The request schema this module reads.
pub const REQUEST_SCHEMA: &str = "qemicore.quantum-request/1";
/// The result schema this module writes.
pub const RESULT_SCHEMA: &str = "qemicore.quantum-result/1";

/// Largest request document, in bytes, checked before it is parsed.
///
/// Twice the largest source a reader takes
/// ([`qemicore_interop::text::MAX_SOURCE_BYTES`]): one source at its ceiling,
/// with room for what JSON string escaping adds to it.
pub const MAX_REQUEST_BYTES: usize = 2 * qemicore_interop::text::MAX_SOURCE_BYTES;

/// Most shots one simulation samples.
///
/// The one ceiling this module sets for itself: the counts of a result are a
/// document, and a document needs a bound that the simulators, which return
/// samples as arrays, do not.
pub const MAX_SHOTS: usize = 1 << 20;

/// Most qubits whose full state the tensor-network backend writes into a
/// result: `2^16` amplitudes. A document needs a bound the backend, whose
/// own ceiling is a rank of 30, does not set.
pub const MAX_TENSORNET_STATE_QUBITS: usize = 16;

/// Most basis-state amplitudes one tensor-network request asks for.
pub const MAX_TENSORNET_AMPLITUDES: usize = 4096;

/// Constant mixed into the seed of the sampling stream.
///
/// A simulation draws its mid-circuit measurements from the stream seeded
/// with the request's seed. Shots are drawn from a second stream, seeded with
/// the first output of `SplitMix64` started at `seed XOR` this constant, so
/// that a shot never reuses the draw a measurement consumed.
pub const SAMPLE_STREAM: u64 = 0x5348_4F54_5354_524D;

// ───────────────────────────── the request ─────────────────────────────

/// A quantum request: the schema it is written in and the task it names.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    /// Must be [`REQUEST_SCHEMA`].
    pub schema: String,
    /// What to do.
    pub task: Task,
}

/// The verbs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "verb", rename_all = "snake_case")]
pub enum Task {
    /// Build a circuit from a Hamiltonian and a construction.
    Compile(Compile),
    /// Execute a circuit.
    Simulate(Simulate),
    /// Read one text format and write another.
    Convert(Convert),
    /// Build an initial state from a fermionic Hamiltonian.
    Prepare(Prepare),
    /// Estimate the reduced density matrices and properties of a state.
    Estimate(Box<Estimate>),
    /// Estimate the ground energy with an early-fault-tolerant algorithm.
    Solve(Box<Solve>),
    /// Cost a published model of a materials Hamiltonian.
    Cost(Box<Cost>),
    /// Embed a lattice model and hand its quantum region on.
    Embed(Box<Embed>),
    /// Read a hardware-result document back against the program it answers.
    ImportResults(Box<ImportResults>),
    /// Write the measurement and calibration programs of a grouped estimate.
    MeasurementPrograms(Box<MeasurementPrograms>),
}

/// A circuit text format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CircuitFormat {
    /// `OpenQASM` 3, the subset `qemicore_interop::qasm3` reads and writes.
    Qasm3,
    /// QIR base profile as textual LLVM IR, `qemicore_interop::qir_llvm`.
    Qir,
}

/// An operator text format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OperatorFormat {
    /// An FCIDUMP integral file, mapped to qubits by Jordan–Wigner.
    Fcidump,
    /// `0.5 [X0 Y1 Z3] +` — a qubit operator, qubits named by index.
    OpenfermionQubit,
    /// `0.5 * XIZY` — a qubit operator, qubit 0 rightmost.
    QiskitLabels,
    /// `1.0 [0^ 1] +` — a fermion operator, mapped by Jordan–Wigner.
    OpenfermionFermion,
}

impl OperatorFormat {
    /// The dialect of `qemicore_interop::operator_text`, for the three
    /// formats that are one.
    const fn dialect(self) -> Option<operator_text::Dialect> {
        match self {
            Self::Fcidump => None,
            Self::OpenfermionQubit => Some(operator_text::Dialect::OpenFermionQubit),
            Self::QiskitLabels => Some(operator_text::Dialect::QiskitLabels),
            Self::OpenfermionFermion => Some(operator_text::Dialect::OpenFermionFermion),
        }
    }
}

/// An operator given as text.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OperatorSource {
    /// Which text this is; never guessed from the text.
    pub format: OperatorFormat,
    /// The text itself.
    pub text: String,
    /// Width of the register, required for the three operator-text formats —
    /// none of them says how wide its register is — and refused for an
    /// FCIDUMP, whose `NORB` fixes it at `2·NORB`.
    #[serde(default)]
    pub qubits: Option<usize>,
    /// For an FCIDUMP only: whether the core energy is added to the operator
    /// as an identity term. Resolved to `true` when left out, so the
    /// operator's eigenvalues are total energies.
    #[serde(default)]
    pub core_energy: Option<bool>,
}

/// A circuit given as text.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CircuitSource {
    /// Which text this is.
    pub format: CircuitFormat,
    /// The text itself.
    pub text: String,
}

fn default_true() -> bool {
    true
}

fn default_order() -> u32 {
    qemicore_qir::trotter::Options::default().order
}

fn default_steps() -> u32 {
    qemicore_qir::trotter::Options::default().steps
}

fn default_bits() -> usize {
    qemicore_qir::qpe::Options::default().bits
}

/// A Trotter–Suzuki product formula for `exp(-i·H·time)`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Trotter {
    /// The evolution time.
    pub time: f64,
    /// Order of the formula; the default of `qemicore_qir::trotter`.
    #[serde(default = "default_order")]
    pub order: u32,
    /// Number of steps; the default of `qemicore_qir::trotter`.
    #[serde(default = "default_steps")]
    pub steps: u32,
    /// The operator-norm error the emitted steps must guarantee against
    /// `exp(-i·H·time)`, in `(0, 2)`. Checked against the commutator bound
    /// of `qemicore_resource::dynamics` (orders 1 and 2): too few steps are
    /// refused with the bound's count. Absent, the bound and the error it
    /// implies at the emitted steps are reported, not enforced.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<f64>,
}

/// The unitary a phase estimation is over.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Unitary {
    /// The qubitization walk operator of the Hamiltonian.
    Walk {},
    /// A product formula for its evolution.
    Trotter(Trotter),
}

/// What to build.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Construction {
    /// A product formula for `exp(-i·H·time)`.
    Trotter(Trotter),
    /// The LCU block encoding `PREPARE†·SELECT·PREPARE` of `H`.
    BlockEncoding {},
    /// The qubitization walk operator of `H`.
    Walk {},
    /// Textbook phase estimation over a unitary built from `H`.
    Qpe {
        /// Size of the phase register; the default of `qemicore_qir::qpe`.
        #[serde(default = "default_bits")]
        bits: usize,
        /// Whether the circuit ends by measuring the phase register.
        #[serde(default = "default_true")]
        measure: bool,
        /// The unitary whose eigenphase is estimated.
        over: Unitary,
    },
    /// The preparation of a real-amplitude state; takes no Hamiltonian.
    StatePrep {
        /// The amplitudes, index bit `j` on qubit `j`; already normalised.
        amplitudes: Vec<f64>,
    },
}

impl Construction {
    /// The name the result and the capability document spell it by.
    const fn name(&self) -> &'static str {
        match self {
            Self::Trotter(_) => "trotter",
            Self::BlockEncoding {} => "block_encoding",
            Self::Walk {} => "walk",
            Self::Qpe {
                over: Unitary::Walk {},
                ..
            } => "qpe over walk",
            Self::Qpe {
                over: Unitary::Trotter(_),
                ..
            } => "qpe over trotter",
            Self::StatePrep { .. } => "state_prep",
        }
    }

    /// Whether the circuit holds a walk operator, and with it a selection
    /// register whose state the walk's invariant planes are built on.
    const fn has_walk(&self) -> bool {
        matches!(
            self,
            Self::Walk {}
                | Self::Qpe {
                    over: Unitary::Walk {},
                    ..
                }
        )
    }
}

/// The state the system register is put in before the construction.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SystemState {
    /// A computational basis state: one `0` or `1` per system qubit,
    /// character `j` for qubit `j`. Emitted as `X` gates.
    Basis(String),
    /// Real amplitudes on the system register, index bit `j` on qubit `j`,
    /// already normalised. Emitted by `qemicore_qir::state_prep`.
    Amplitudes(Vec<f64>),
    /// A state specification of the prepare verb, resolved against the
    /// Hamiltonian, which must then be an FCIDUMP. Emitted by the
    /// preparation circuit of `qemicore_stateprep`, whose ancillas become a
    /// register of their own behind the construction's.
    Prepared(StateSpec),
}

/// The state the selection register is put in before the construction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SelectionState {
    /// Left in `|0…0⟩`.
    Zero,
    /// `PREPARE|0⟩`, the state a qubitization walk's invariant planes contain.
    Prepare,
}

/// A state preparation written in front of the construction.
///
/// A circuit starts from `|0…0⟩` on every simulator and in every exported
/// file, so an initial state is part of the circuit or it is nowhere.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InitialState {
    /// The state of the system register.
    pub system: SystemState,
    /// The state of the selection register. Resolved to `prepare` for a
    /// construction that holds a walk operator and to `zero` for any other;
    /// `prepare` is refused where there is no walk.
    #[serde(default)]
    pub selection: Option<SelectionState>,
}

/// How the compiled circuit is optimized.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Optimize {
    /// Whether the standard pipeline of `qemicore_qir::optimize` runs.
    pub enabled: bool,
    /// How close a rotation angle must be to zero or to a named angle.
    pub angle_tolerance: f64,
    /// Most rounds of the pipeline.
    pub max_rounds: u32,
    /// Whether runs of one-qubit gates are resynthesised.
    pub resynthesize: bool,
}

impl Default for Optimize {
    fn default() -> Self {
        let options = qemicore_qir::optimize::Options::default();
        Self {
            enabled: true,
            angle_tolerance: options.angle_tolerance,
            max_rounds: options.max_rounds,
            resynthesize: options.resynthesize,
        }
    }
}

/// The compile verb.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Compile {
    /// The Hamiltonian; required by every construction but `state_prep`,
    /// which refuses one.
    #[serde(default)]
    pub hamiltonian: Option<OperatorSource>,
    /// What to build from it.
    pub construction: Construction,
    /// A state preparation to write in front of the construction.
    #[serde(default)]
    pub initial_state: Option<InitialState>,
    /// How to optimize the lowered circuit.
    #[serde(default)]
    pub optimize: Optimize,
    /// The formats to write the final circuit in; resolved to sorted order
    /// without repeats.
    #[serde(default)]
    pub export: Vec<CircuitFormat>,
    /// The QIR version of a `qir` export: `1` (typed pointers) or `2`
    /// (opaque pointers). Resolved to `1` when `qir` is exported, refused
    /// when it is not, and left out of a request that exports no QIR.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub qir_version: Option<u8>,
    /// Synthesis of the final circuit's off-grid rotations for its logical
    /// resource trace (`qemicore_sim::logical::lower_synthesising_traced`):
    /// each rotation further than the tolerance from a multiple of `π/4` is
    /// replaced by the fewest-`T` Clifford+`T` word within `epsilon`, and the
    /// trace counts the words. Absent, such a rotation leaves the circuit
    /// without a trace, refused by name; absent from the identity of every
    /// request that does not ask for it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub synthesis: Option<SynthesisOptions>,
    /// Run the product formula of a `trotter` construction at the step count
    /// its commutator bound licenses and measure the error it reaches against
    /// the exact evolution (`qemicore_resource::trotter_check::run`), from
    /// `|0…0⟩` or the system register's basis or amplitude state. Read by a
    /// `trotter` construction only; absent from the identity unless true.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub verify_trotter: bool,
}

/// Which simulator executes a circuit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Backend {
    /// Chosen from the circuit alone, by the rule [`SimulateData::reason`]
    /// states: stabilizer when every gate is a named Clifford gate, otherwise
    /// statevector when the register is within its ceiling, otherwise refused.
    #[default]
    Auto,
    /// All `2^n` amplitudes.
    Statevector,
    /// The Aaronson–Gottesman tableau; Clifford circuits only.
    Stabilizer,
    /// A matrix-product state, truncated to [`MpsOptions`] with the loss reported.
    Mps,
    /// Validated as a fault-tolerant program, executed without noise, with
    /// its logical resources reported.
    Logical,
    /// Exact contraction of the circuit as a tensor network, for the
    /// amplitudes, state and expectation values [`TensornetOptions`] and the
    /// observables ask for, with the cost of the contraction reported. Never
    /// chosen by `auto`.
    Tensornet,
}

/// What the tensor-network backend contracts the circuit for, and how far
/// an intermediate tensor may grow.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TensornetOptions {
    /// Largest rank an intermediate tensor may reach, `1..=30`. Resolved to
    /// the backend's ceiling when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_rank: Option<usize>,
    /// Basis states whose amplitudes `⟨x|U|0⟩` are wanted, each a string of
    /// `0` and `1` whose character `k` is qubit `k`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub amplitudes: Vec<String>,
    /// Whether to contract with the outputs open and return every amplitude,
    /// for at most [`MAX_TENSORNET_STATE_QUBITS`] qubits.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub state: bool,
}

/// How the logical backend synthesises a rotation that is not a multiple of
/// `π/4` into a Clifford+`T` word.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SynthesisOptions {
    /// Largest operator-norm error, up to a global phase, of one word.
    pub epsilon: f64,
    /// Deepest `T` count searched; resolved to the search's default when
    /// absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_t_count: Option<usize>,
}

/// How the matrix-product backend truncates.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct MpsOptions {
    /// Largest bond dimension kept.
    pub max_bond: usize,
    /// Fraction of a block's squared norm one truncation may discard.
    pub cutoff: f64,
}

impl Default for MpsOptions {
    fn default() -> Self {
        let options = qemicore_sim::mps::Options::default();
        Self {
            max_bond: options.max_bond,
            cutoff: options.cutoff,
        }
    }
}

/// An operator whose expectation value a simulation reports.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Observable {
    /// A label carried into the result.
    pub name: String,
    /// The operator. One declared on fewer qubits than the circuit acts on
    /// the first of them and is the identity on the rest.
    pub operator: OperatorSource,
}

/// The simulate verb.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Simulate {
    /// The circuit to execute, from `|0…0⟩`.
    pub circuit: CircuitSource,
    /// The simulator.
    #[serde(default)]
    pub backend: Backend,
    /// Seed of the measurement stream, and through [`SAMPLE_STREAM`] of the
    /// sampling stream.
    #[serde(default)]
    pub seed: u64,
    /// Number of times the final state is sampled; zero samples nothing.
    #[serde(default)]
    pub shots: usize,
    /// The qubits a shot reads, in the order the result spells them; `null`
    /// is every qubit in ascending order. Refused without shots.
    #[serde(default)]
    pub sample_qubits: Option<Vec<usize>>,
    /// Truncation of the matrix-product backend. Resolved to that backend's
    /// defaults when it is chosen, and refused for any other backend.
    #[serde(default)]
    pub mps: Option<MpsOptions>,
    /// Operators to take the expectation value of in the final state.
    #[serde(default)]
    pub observables: Vec<Observable>,
    /// What the tensor-network backend contracts for. Required by that
    /// backend, refused by every other. Absent from the identity of every
    /// other request.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tensornet: Option<TensornetOptions>,
    /// Synthesis of off-grid rotations on the logical backend; refused by
    /// every other. Absent, such a rotation is refused by name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub synthesis: Option<SynthesisOptions>,
    /// Worker processes (`host:port`, a power of two of them) the register
    /// is sharded over by its top qubits (`qemicore_dist::statevector`),
    /// with the session token of `QEMICORE_DIST_TOKEN` as an RHF job's
    /// `engine.workers`. Read by `backend: statevector` without shots. The
    /// result is the in-process one to the bit, so the list is not part of
    /// the identity; who held what is recorded in the result's
    /// `distributed`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub workers: Vec<String>,
    /// How a sharded register is run (`qemicore_dist::ShardOptions`):
    /// exchanges relayed by the coordinator or sent worker to worker,
    /// remapping of sharded qubits, shard checkpoints. Read with `workers`
    /// only; none of it changes a bit of the result, so none of it is in the
    /// identity.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sharding: Option<ShardingOptions>,
}

/// How mixing steps on a sharded qubit travel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ShardExchange {
    /// Through the coordinator, one pair of shards at a time (the default).
    #[default]
    Relay,
    /// Over token-checked TCP links between the workers, every pair at once.
    Peer,
}

/// The options of a sharded simulation (`simulate.sharding`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ShardingOptions {
    /// `relay` (the default) or `peer`.
    #[serde(default)]
    pub exchange: ShardExchange,
    /// Remap a sharded qubit to a local position when another mixing step on
    /// it follows within this many instructions; absent, never.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub remap: Option<usize>,
    /// Checkpoint the shards every this many instructions, so a lost worker
    /// resumes from the last checkpoint; absent, never (a lost worker
    /// restarts the circuit).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checkpoint_every: Option<usize>,
}

impl ShardingOptions {
    /// The library's options.
    #[must_use]
    pub fn shard(self) -> qemicore_dist::ShardOptions {
        qemicore_dist::ShardOptions {
            exchange: match self.exchange {
                ShardExchange::Relay => qemicore_dist::Exchange::Relay,
                ShardExchange::Peer => qemicore_dist::Exchange::Peer,
            },
            remap: self.remap,
            checkpoint_every: self.checkpoint_every,
        }
    }
}

/// A format the convert verb reads or writes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Format {
    /// `OpenQASM` 3.
    Qasm3,
    /// QIR base profile.
    Qir,
    /// An FCIDUMP integral file (read only).
    Fcidump,
    /// `OpenFermion` qubit-operator text.
    OpenfermionQubit,
    /// Qiskit Pauli-label text.
    QiskitLabels,
    /// `OpenFermion` fermion-operator text (read only).
    OpenfermionFermion,
    /// A Gaussian input deck (read only).
    GaussianInput,
    /// An ORCA input deck (read only).
    OrcaInput,
    /// A `PySCF` script (read only).
    PyscfInput,
    /// A Gaussian log (read only).
    GaussianLog,
    /// An ORCA output (read only).
    OrcaLog,
    /// The neutral job structure a deck is read into (write only).
    ForeignJob,
    /// The structured record a log is read into (write only).
    LogRecord,
    /// A native job definition a deck is translated into (write only).
    Jobspec,
    /// A VASP `vasprun.xml` (read only).
    Vasprun,
    /// A VASP `OUTCAR` (read only).
    Outcar,
    /// A VASP `CHGCAR` (read only).
    Chgcar,
    /// A Quantum ESPRESSO `data-file-schema.xml` (read only).
    QeXml,
    /// A Wannier90 master input, `seedname.win` (read only).
    Wannier90Win,
    /// A Wannier90 `seedname.eig` (read only).
    Wannier90Eig,
    /// A Wannier90 `seedname.mmn` (read only).
    Wannier90Mmn,
    /// A Wannier90 `seedname.amn` (read only).
    Wannier90Amn,
    /// A Wannier90 `seedname_hr.dat`: read into a record, and written from
    /// a tight-binding model.
    Wannier90Hr,
    /// A downfolded model as JSON, `qemicore.tight-binding/1`: what a
    /// downfold job writes with `--model` (read only).
    TightBinding,
    /// The record a plane-wave or Wannier file is read into (write only).
    Record,
}

impl Format {
    /// The operator format, for the four formats that hold an operator.
    const fn operator(self) -> Option<OperatorFormat> {
        match self {
            Self::Fcidump => Some(OperatorFormat::Fcidump),
            Self::OpenfermionQubit => Some(OperatorFormat::OpenfermionQubit),
            Self::QiskitLabels => Some(OperatorFormat::QiskitLabels),
            Self::OpenfermionFermion => Some(OperatorFormat::OpenfermionFermion),
            _ => None,
        }
    }

    const fn is_deck(self) -> bool {
        matches!(
            self,
            Self::GaussianInput | Self::OrcaInput | Self::PyscfInput
        )
    }

    /// Whether the format is an output file of a plane-wave or Wannier
    /// program, read into a record.
    const fn is_materials(self) -> bool {
        matches!(
            self,
            Self::Vasprun
                | Self::Outcar
                | Self::Chgcar
                | Self::QeXml
                | Self::Wannier90Win
                | Self::Wannier90Eig
                | Self::Wannier90Mmn
                | Self::Wannier90Amn
                | Self::Wannier90Hr
        )
    }

    /// The target a source is written as when the request names none: the
    /// one target of a source that has one, and the neutral foreign job for
    /// a deck, which is what a deck converted to before a translation into a
    /// `JobSpec` existed. `None` where the request has to choose.
    fn default_target(self) -> Option<Self> {
        match self.targets() {
            [only] => Some(*only),
            _ if self.is_deck() => Some(Self::ForeignJob),
            _ => None,
        }
    }

    /// The formats a source of this format can be written as.
    fn targets(self) -> &'static [Self] {
        match self {
            Self::Qasm3 => &[Self::Qir],
            Self::Qir => &[Self::Qasm3],
            Self::Fcidump | Self::OpenfermionFermion => {
                &[Self::OpenfermionQubit, Self::QiskitLabels]
            }
            Self::OpenfermionQubit => &[Self::QiskitLabels],
            Self::QiskitLabels => &[Self::OpenfermionQubit],
            Self::GaussianInput | Self::OrcaInput | Self::PyscfInput => {
                &[Self::ForeignJob, Self::Jobspec]
            }
            Self::GaussianLog | Self::OrcaLog => &[Self::LogRecord],
            Self::Vasprun
            | Self::Outcar
            | Self::Chgcar
            | Self::QeXml
            | Self::Wannier90Win
            | Self::Wannier90Eig
            | Self::Wannier90Mmn
            | Self::Wannier90Amn
            | Self::Wannier90Hr => &[Self::Record],
            Self::TightBinding => &[Self::Wannier90Hr],
            Self::ForeignJob | Self::LogRecord | Self::Jobspec | Self::Record => &[],
        }
    }

    /// The format's name, as the request spells it.
    fn name(self) -> String {
        serde_json::to_value(self)
            .ok()
            .and_then(|v| v.as_str().map(str::to_owned))
            .unwrap_or_default()
    }
}

/// The convert verb.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Convert {
    /// The format of [`Convert::text`]; never guessed from the text.
    pub from: Format,
    /// The format to write. Resolved to the one target of a source that has
    /// one — a deck, a log, a circuit — and required where there are two.
    #[serde(default)]
    pub to: Option<Format>,
    /// The source text.
    pub text: String,
    /// Width of the register, for an operator-text source; see
    /// [`OperatorSource::qubits`].
    #[serde(default)]
    pub qubits: Option<usize>,
    /// For an FCIDUMP source; see [`OperatorSource::core_energy`].
    #[serde(default)]
    pub core_energy: Option<bool>,
    /// For a deck: accept a translation that left keywords unmapped. Without
    /// it a deck with a non-empty `unmapped` list is a failure that carries
    /// the translation and the list. Refused for any other source.
    ///
    /// It has no effect on a `jobspec` target: there every keyword the
    /// reader left unmapped is classified by the translator as ignored or
    /// blocking, and a blocking keyword is never accepted.
    #[serde(default)]
    pub accept_unmapped: bool,
    /// The QIR version written by a conversion to `qir`: `1` or `2`.
    /// Resolved to `1` for that target, refused for any other, and left out
    /// of a request that writes no QIR.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub qir_version: Option<u8>,
}

// ───────────────────────────── the result ─────────────────────────────

/// Whether a result holds what was asked for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Status {
    /// Everything asked for was produced.
    Ok,
    /// The request was refused or failed; see [`Response::error`].
    Fail,
}

/// What a verb produced.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(tag = "verb", rename_all = "snake_case")]
pub enum Data {
    /// From a compile.
    Compile(Box<CompileData>),
    /// From a simulation.
    Simulate(Box<SimulateData>),
    /// From a conversion.
    Convert(Box<ConvertData>),
    /// From a state preparation.
    Prepare(Box<PrepareData>),
    /// From an estimation.
    Estimate(Box<EstimateData>),
    /// From a solver.
    Solve(Box<SolveData>),
    /// From a cost model.
    Cost(Box<CostData>),
    /// From an embedding.
    Embed(Box<EmbedData>),
    /// From an imported hardware result.
    ImportResults(Box<ImportOutput>),
    /// From measurement_programs.
    MeasurementPrograms(Box<MeasurementProgramsData>),
}

/// A quantum result.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Response {
    /// [`RESULT_SCHEMA`].
    pub schema: &'static str,
    /// The version of the engine that produced it.
    pub version: &'static str,
    /// The content hash of [`Response::identity`]: the request's id.
    pub content_hash: String,
    /// Whether everything asked for was produced.
    pub status: Status,
    /// The resolved request, each source text replaced by its digest.
    pub identity: Value,
    /// What was produced; present on success, and beside the error for the
    /// refusals the module documentation names.
    pub data: Option<Data>,
    /// The stable code of [`Response::error`].
    pub error_code: Option<&'static str>,
    /// Why the request failed.
    pub error: Option<QError>,
    /// Every decision a provider the request named took (the prepare verb's
    /// `overlap.provider`), in order. Absent, key and all, when none did.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub decisions: Vec<qemicore_common::provenance::record::DecisionRecord>,
    /// Who held a sharded simulation's register (`simulate.workers`): run
    /// metadata outside the identity and the data, which are the in-process
    /// run's. Absent, key and all, from every other result.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub distributed: Option<simulate::ShardedDoc>,
}

impl Response {
    /// The process exit code this result stands for: zero, or the error's.
    #[must_use]
    pub fn exit_code(&self) -> i32 {
        self.error.as_ref().map_or(0, QError::exit_code)
    }
}

/// A serialized result and the process exit code it stands for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Execution {
    /// The result document, as JSON.
    pub document: String,
    /// Zero for a result with `status: ok`; otherwise the error's exit code.
    pub exit_code: i32,
}

// ───────────────────────────── resolution ─────────────────────────────

fn invalid(field: &str, message: impl Into<String>) -> QError {
    QError::InvalidInput {
        field: format!("quantum.{field}"),
        message: message.into(),
    }
}

fn resolve_operator(source: &mut OperatorSource, field: &str) -> Result<()> {
    if source.format == OperatorFormat::Fcidump {
        if source.qubits.is_some() {
            return Err(invalid(
                field,
                "an FCIDUMP fixes its own register at 2·NORB qubits; `qubits` is for the \
                 operator-text formats",
            ));
        }
        source.core_energy.get_or_insert(true);
    } else {
        if source.qubits.is_none() {
            return Err(invalid(
                field,
                "an operator text does not say how wide its register is; give `qubits`",
            ));
        }
        if source.core_energy.is_some() {
            return Err(invalid(
                field,
                "`core_energy` is read for an FCIDUMP only; an operator text holds its own \
                 identity term",
            ));
        }
    }
    Ok(())
}

/// Resolve the `qir_version` of a request that does, or does not, write QIR.
fn resolve_qir_version(version: &mut Option<u8>, writes_qir: bool, field: &str) -> Result<()> {
    match (*version, writes_qir) {
        (None, false) | (Some(1 | 2), true) => Ok(()),
        (None, true) => {
            *version = Some(1);
            Ok(())
        }
        (Some(other), true) => Err(invalid(
            field,
            format!(
                "QIR version {other} is not written; the versions are 1 (typed pointers) and 2 \
                 (opaque pointers)"
            ),
        )),
        (Some(_), false) => Err(invalid(
            field,
            "`qir_version` chooses the spelling of a QIR export, and the request asks for none",
        )),
    }
}

/// The writer's version of a resolved `qir_version`.
const fn qir_version(version: Option<u8>) -> qemicore_interop::qir_llvm::Version {
    match version {
        Some(2) => qemicore_interop::qir_llvm::Version::V2,
        _ => qemicore_interop::qir_llvm::Version::V1,
    }
}

/// `compile.verify_trotter`: a product formula of order 1 or 2, from a
/// state the check can start from.
fn resolve_verify_trotter(compile: &Compile) -> Result<()> {
    if !compile.verify_trotter {
        return Ok(());
    }
    match compile.construction {
        Construction::Trotter(formula) if matches!(formula.order, 1 | 2) => {}
        Construction::Trotter(formula) => {
            return Err(invalid(
                "compile.verify_trotter",
                format!(
                    "the check runs the step count of the commutator bound, which is held \
                         for orders 1 and 2; order {} has none",
                    formula.order
                ),
            ));
        }
        _ => {
            return Err(invalid(
                "compile.verify_trotter",
                format!(
                    "the check runs a product formula against the exact evolution; the \
                         construction `{}` is not one (a phase estimation over a formula \
                         applies it many times and is not checked)",
                    compile.construction.name()
                ),
            ));
        }
    }
    if compile
        .initial_state
        .as_ref()
        .is_some_and(|state| matches!(state.system, SystemState::Prepared(_)))
    {
        return Err(invalid(
            "compile.verify_trotter",
            "the check starts from |0…0⟩ or the system register's basis or amplitude \
                 state; a prepared state's circuit has ancillas the check does not run",
        ));
    }
    Ok(())
}

fn resolve_compile(compile: &mut Compile) -> Result<()> {
    let is_state_prep = matches!(compile.construction, Construction::StatePrep { .. });
    resolve_verify_trotter(compile)?;
    match (&mut compile.hamiltonian, is_state_prep) {
        (Some(_), true) => {
            return Err(invalid(
                "compile.hamiltonian",
                "a state preparation is built from its amplitudes and takes no Hamiltonian",
            ));
        }
        (None, false) => {
            return Err(invalid(
                "compile.hamiltonian",
                format!(
                    "the construction `{}` needs a Hamiltonian",
                    compile.construction.name()
                ),
            ));
        }
        (Some(source), false) => resolve_operator(source, "compile.hamiltonian")?,
        (None, true) => {}
    }
    if let Some(state) = &mut compile.initial_state {
        if is_state_prep {
            return Err(invalid(
                "compile.initial_state",
                "a state preparation is itself the preparation; it takes no initial state",
            ));
        }
        if let SystemState::Prepared(spec) = &mut state.system {
            let fcidump = compile
                .hamiltonian
                .as_ref()
                .is_some_and(|source| source.format == OperatorFormat::Fcidump);
            if !fcidump {
                return Err(invalid(
                    "compile.initial_state.system.prepared",
                    "a state specification needs orbitals, electrons and a spin sector, which \
                     an FCIDUMP states and an operator text does not; give the Hamiltonian as \
                     `format: fcidump`, or the state as `basis` or `amplitudes`",
                ));
            }
            prepare::resolve_state_spec(spec, "compile.initial_state.system.prepared")?;
            if spec.reordered() {
                return Err(invalid(
                    "compile.initial_state.system.prepared.ordering",
                    "the preparation circuit of a matrix-product state writes the register of \
                     its site order, and the construction acts on the register of the dump's \
                     orbital order; leave `ordering` out for a state that goes in front of a \
                     construction",
                ));
            }
        }
        let has_walk = compile.construction.has_walk();
        let selection = state.selection.get_or_insert(if has_walk {
            SelectionState::Prepare
        } else {
            SelectionState::Zero
        });
        if *selection == SelectionState::Prepare && !has_walk {
            return Err(invalid(
                "compile.initial_state.selection",
                format!(
                    "`prepare` puts the selection register of a walk operator in PREPARE|0>; \
                     the construction `{}` holds no walk",
                    compile.construction.name()
                ),
            ));
        }
    }
    if let Some(synthesis) = compile.synthesis.as_mut() {
        synthesis_options(synthesis).check()?;
    }
    compile.export.sort_unstable();
    compile.export.dedup();
    resolve_qir_version(
        &mut compile.qir_version,
        compile.export.contains(&CircuitFormat::Qir),
        "compile.qir_version",
    )
}

fn resolve_simulate(simulate: &mut Simulate) -> Result<()> {
    if simulate.shots > MAX_SHOTS {
        return Err(invalid(
            "simulate.shots",
            format!(
                "{} shots is above the {MAX_SHOTS} one result holds",
                simulate.shots
            ),
        ));
    }
    if simulate.shots == 0 && simulate.sample_qubits.is_some() {
        return Err(invalid(
            "simulate.sample_qubits",
            "qubits to sample were named and no shots were asked for",
        ));
    }
    if simulate.backend == Backend::Mps {
        simulate.mps.get_or_insert_with(MpsOptions::default);
    } else if simulate.mps.is_some() {
        return Err(invalid(
            "simulate.mps",
            "the truncation options are read by the mps backend only; ask for `backend: mps` \
             or leave them out",
        ));
    }
    resolve_tensornet(simulate)?;
    match (simulate.backend, simulate.synthesis.as_mut()) {
        (Backend::Logical, Some(synthesis)) => {
            synthesis_options(synthesis).check()?;
        }
        (_, Some(_)) => {
            return Err(invalid(
                "simulate.synthesis",
                "rotation synthesis is read by the logical backend only; ask for \
                 `backend: logical` or leave it out",
            ));
        }
        (_, None) => {}
    }
    for observable in &mut simulate.observables {
        resolve_operator(&mut observable.operator, "simulate.observables")?;
    }
    if !simulate.workers.is_empty() {
        if simulate.backend != Backend::Statevector {
            return Err(invalid(
                "simulate.workers",
                "workers shard the statevector backend's register; ask for `backend: \
                 statevector` (auto may choose another simulator)",
            ));
        }
        if simulate.shots > 0 {
            return Err(invalid(
                "simulate.workers",
                "sampling a sharded register is not in qemicore_dist::statevector; run the \
                 shots without workers, or read the observables",
            ));
        }
        crate::distributed::check_statevector_workers(&simulate.workers, "simulate.workers")?;
    }
    if let Some(sharding) = simulate.sharding {
        if simulate.workers.is_empty() {
            return Err(invalid(
                "simulate.sharding",
                "how a register sharded over workers is run, and the request names none \
                 (simulate.workers); a setting accepted and discarded is not offered",
            ));
        }
        for (field, value) in [
            ("simulate.sharding.remap", sharding.remap),
            (
                "simulate.sharding.checkpoint_every",
                sharding.checkpoint_every,
            ),
        ] {
            if value == Some(0) {
                return Err(invalid(
                    field,
                    "a window or interval of at least one instruction; leave it out for never",
                ));
            }
        }
    }
    Ok(())
}

/// The search options a synthesis request names, its depth resolved to the
/// search's default and written back.
fn synthesis_options(synthesis: &mut SynthesisOptions) -> qemicore_sim::synthesis::Options {
    qemicore_sim::synthesis::Options {
        epsilon: synthesis.epsilon,
        max_t_count: *synthesis
            .max_t_count
            .get_or_insert(qemicore_sim::synthesis::DEFAULT_MAX_T_COUNT),
    }
}

/// The tensor-network options: required by that backend, written out with
/// its rank ceiling, and refused by every other; shots refused with it, since
/// a contraction holds no state to sample.
fn resolve_tensornet(simulate: &mut Simulate) -> Result<()> {
    use qemicore_sim::tensornet;
    if simulate.backend != Backend::Tensornet {
        if simulate.tensornet.is_some() {
            return Err(invalid(
                "simulate.tensornet",
                "the contraction options are read by the tensornet backend only; ask for \
                 `backend: tensornet` or leave them out",
            ));
        }
        return Ok(());
    }
    let Some(options) = simulate.tensornet.as_mut() else {
        return Err(invalid(
            "simulate.tensornet",
            "the tensornet backend contracts the circuit for what it is asked: name \
             amplitudes, state = true, or observables, with tensornet = {...}",
        ));
    };
    let rank = *options.max_rank.get_or_insert(tensornet::MAX_RANK);
    if !(1..=tensornet::MAX_RANK).contains(&rank) {
        return Err(invalid(
            "simulate.tensornet.max_rank",
            format!(
                "a largest intermediate rank between 1 and {}; got {rank}",
                tensornet::MAX_RANK
            ),
        ));
    }
    if options.amplitudes.len() > MAX_TENSORNET_AMPLITUDES {
        return Err(invalid(
            "simulate.tensornet.amplitudes",
            format!(
                "{} basis states is above the {MAX_TENSORNET_AMPLITUDES} one request asks for",
                options.amplitudes.len()
            ),
        ));
    }
    if let Some(bad) = options
        .amplitudes
        .iter()
        .find(|bits| bits.is_empty() || bits.chars().any(|c| c != '0' && c != '1'))
    {
        return Err(invalid(
            "simulate.tensornet.amplitudes",
            format!(
                "{bad:?} is not a basis state: a string of 0 and 1, character k the value of \
                 qubit k"
            ),
        ));
    }
    if options.amplitudes.is_empty() && !options.state && simulate.observables.is_empty() {
        return Err(invalid(
            "simulate.tensornet",
            "nothing to contract for: name amplitudes, state = true, or observables",
        ));
    }
    if simulate.shots > 0 {
        return Err(invalid(
            "simulate.shots",
            "a tensor-network contraction holds no final state to sample; ask for the \
             amplitudes or the state instead, or use the statevector backend for shots",
        ));
    }
    Ok(())
}

fn resolve_convert(convert: &mut Convert) -> Result<()> {
    let targets = convert.from.targets();
    let to = match (convert.to, targets) {
        (Some(to), _) if targets.contains(&to) => to,
        (Some(to), _) => {
            return Err(QError::Unsupported {
                what: format!("a conversion from {} to {}", convert.from.name(), to.name()),
                hint: Some(if targets.is_empty() {
                    format!("{} is written, never read", convert.from.name())
                } else {
                    format!(
                        "{} converts to: {}",
                        convert.from.name(),
                        targets
                            .iter()
                            .map(|t| t.name())
                            .collect::<Vec<_>>()
                            .join(", ")
                    )
                }),
            });
        }
        (None, []) => {
            return Err(QError::Unsupported {
                what: format!("a conversion from {}", convert.from.name()),
                hint: Some(format!("{} is written, never read", convert.from.name())),
            });
        }
        (None, _) if convert.from.default_target().is_some() => {
            convert.from.default_target().unwrap_or(Format::ForeignJob)
        }
        (None, _) => {
            return Err(invalid(
                "convert.to",
                format!(
                    "{} converts to more than one format; name one of: {}",
                    convert.from.name(),
                    targets
                        .iter()
                        .map(|t| t.name())
                        .collect::<Vec<_>>()
                        .join(", ")
                ),
            ));
        }
    };
    convert.to = Some(to);
    if let Some(format) = convert.from.operator() {
        let mut source = OperatorSource {
            format,
            text: String::new(),
            qubits: convert.qubits,
            core_energy: convert.core_energy,
        };
        resolve_operator(&mut source, "convert")?;
        convert.core_energy = source.core_energy;
    } else if convert.qubits.is_some() || convert.core_energy.is_some() {
        return Err(invalid(
            "convert",
            format!(
                "`qubits` and `core_energy` describe an operator source; {} is not one",
                convert.from.name()
            ),
        ));
    }
    if convert.accept_unmapped && !convert.from.is_deck() {
        return Err(invalid(
            "convert.accept_unmapped",
            format!(
                "only a deck has keywords that can go unmapped; {} is not one",
                convert.from.name()
            ),
        ));
    }
    resolve_qir_version(
        &mut convert.qir_version,
        to == Format::Qir,
        "convert.qir_version",
    )
}

/// Resolve a request: check that it names one calculation and write every
/// default into it.
///
/// The value returned is what is hashed and what runs. Resolving a resolved
/// request returns it unchanged.
///
/// # Errors
/// [`QError::InvalidInput`] for a schema other than [`REQUEST_SCHEMA`] or a
/// combination of fields that names no calculation — a construction without
/// its Hamiltonian, truncation options for a backend that does not truncate,
/// an operator text with no register width. [`QError::Unsupported`] for a
/// conversion between two formats that is not offered, naming those that are.
pub fn resolve(request: &Request) -> Result<Request> {
    if request.schema != REQUEST_SCHEMA {
        return Err(invalid(
            "schema",
            format!(
                "the schema is {:?}; this build reads {REQUEST_SCHEMA:?}",
                request.schema
            ),
        ));
    }
    let mut resolved = request.clone();
    match &mut resolved.task {
        Task::Compile(compile) => resolve_compile(compile)?,
        Task::Simulate(simulate) => resolve_simulate(simulate)?,
        Task::Convert(convert) => resolve_convert(convert)?,
        Task::Prepare(task) => prepare::resolve_prepare(task)?,
        Task::Estimate(task) => estimate::resolve_estimate(task)?,
        Task::Solve(task) => solve::resolve_solve(task)?,
        Task::Cost(task) => cost::resolve_cost(task)?,
        Task::Embed(task) => embed::resolve_embed(task)?,
        Task::ImportResults(task) => import::resolve_import(task)?,
        Task::MeasurementPrograms(task) => combine::resolve_programs(task)?,
    }
    Ok(resolved)
}

/// Replace every source text of a serialized request by its digest.
///
/// Every embedded source sits under a key named `text`, by the convention of
/// the request types above, so this is one walk and not one case per type.
fn digest_texts(value: &mut Value) {
    match value {
        Value::Object(map) => {
            for (key, entry) in map.iter_mut() {
                if key == "text"
                    && let Value::String(text) = entry
                {
                    *entry = json!({
                        "blake3": blake3::hash(text.as_bytes()).to_hex().to_string(),
                        "bytes": text.len(),
                    });
                } else {
                    digest_texts(entry);
                }
            }
        }
        Value::Array(items) => items.iter_mut().for_each(digest_texts),
        _ => {}
    }
}

/// The identity of a resolved request and its content hash.
fn identify(resolved: &Request) -> Result<(Value, String)> {
    let mut task = serde_json::to_value(&resolved.task).map_err(|e| QError::Internal {
        location: "quantum::identify".into(),
        message: e.to_string(),
    })?;
    // Who holds a sharded register, and how it is run, changes no bit of a
    // simulation.
    if let (Task::Simulate(_), Some(map)) = (&resolved.task, task.as_object_mut()) {
        map.remove("workers");
        map.remove("sharding");
    }
    digest_texts(&mut task);
    let identity = json!({
        "schema": REQUEST_SCHEMA,
        "version": env!("CARGO_PKG_VERSION"),
        "task": task,
    });
    let id = content_hash(&identity, REQUEST_SCHEMA)?.to_hex();
    Ok((identity, id))
}

// ───────────────────────────── shared readers ─────────────────────────────

/// What an operator source turned out to hold.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct OperatorSummary {
    /// The format it was read from.
    pub format: OperatorFormat,
    /// Width of the register.
    pub qubits: usize,
    /// Number of Pauli strings.
    pub terms: usize,
    /// `Σ|c|` over every string, the identity included.
    pub one_norm: f64,
    /// Real part of the identity string's coefficient: the constant every
    /// eigenvalue carries.
    pub identity_coefficient: f64,
    /// How fermion modes became qubits, for a source that has modes.
    pub mapping: Option<&'static str>,
    /// For an FCIDUMP: `NORB`.
    pub orbitals: Option<usize>,
    /// For an FCIDUMP: `NELEC`.
    pub electrons: Option<usize>,
    /// For an FCIDUMP: `MS2`.
    pub ms2: Option<i32>,
    /// For an FCIDUMP: the core energy of the file.
    pub core_energy: Option<f64>,
    /// For an FCIDUMP: whether that energy is in the operator.
    pub core_energy_included: Option<bool>,
}

/// The mapping statement an FCIDUMP is read under.
const FCIDUMP_MAPPING: &str = "jordan_wigner: spin orbital 2p is alpha of spatial orbital p and \
                               2p+1 its beta; spin orbital j is qubit j, bit j of a basis-state \
                               index";
/// The mapping statement a fermion operator text is read under.
const FERMION_MAPPING: &str = "jordan_wigner: mode p is qubit p, bit p of a basis-state index";

/// An operator read from a resolved source.
struct LoadedOperator {
    sum: PauliSum,
    summary: OperatorSummary,
}

fn load_operator(ctx: &Ctx, source: &OperatorSource) -> Result<LoadedOperator> {
    load_operator_text(
        ctx,
        source.format,
        &source.text,
        source.qubits,
        source.core_energy,
    )
}

fn blank_summary(format: OperatorFormat) -> OperatorSummary {
    OperatorSummary {
        format,
        qubits: 0,
        terms: 0,
        one_norm: 0.0,
        identity_coefficient: 0.0,
        mapping: None,
        orbitals: None,
        electrons: None,
        ms2: None,
        core_energy: None,
        core_energy_included: None,
    }
}

/// Count what a sum holds into its summary.
fn summarized(sum: PauliSum, mut summary: OperatorSummary) -> LoadedOperator {
    summary.qubits = sum.qubits();
    summary.terms = sum.len();
    summary.one_norm = sum.one_norm();
    summary.identity_coefficient = sum.coefficient(&PauliString::IDENTITY).re;
    LoadedOperator { sum, summary }
}

/// The numbers of a dump's header an operator summary repeats.
struct DumpHeader {
    orbitals: usize,
    electrons: usize,
    ms2: i32,
    core_energy: f64,
    /// Whether the core energy is the operator's identity term.
    included: bool,
}

/// The Jordan–Wigner operator of a dump's integrals.
fn dump_operator(
    one_body: &Matrix<f64>,
    two_body: &[f64],
    header: &DumpHeader,
) -> Result<LoadedOperator> {
    let mut sum = jordan_wigner::hamiltonian(one_body, two_body)?;
    if header.included {
        sum.add(PauliString::IDENTITY, Complex::real(header.core_energy));
    }
    let mut summary = blank_summary(OperatorFormat::Fcidump);
    summary.mapping = Some(FCIDUMP_MAPPING);
    summary.orbitals = Some(header.orbitals);
    summary.electrons = Some(header.electrons);
    summary.ms2 = Some(header.ms2);
    summary.core_energy = Some(header.core_energy);
    summary.core_energy_included = Some(header.included);
    Ok(summarized(sum, summary))
}

/// [`load_operator`] on the parts of a resolved source, for a caller that
/// holds the text under another name.
fn load_operator_text(
    ctx: &Ctx,
    format: OperatorFormat,
    text: &str,
    qubits: Option<usize>,
    core_energy: Option<bool>,
) -> Result<LoadedOperator> {
    let Some(dialect) = format.dialect() else {
        let dump = qemicore_interop::fcidump::run(ctx, text)?;
        let header = DumpHeader {
            orbitals: dump.orbitals,
            electrons: dump.electrons,
            ms2: dump.ms2,
            core_energy: dump.core_energy,
            included: core_energy.unwrap_or(true),
        };
        return dump_operator(&dump.one_body, &dump.two_body, &header);
    };
    let qubits = qubits.ok_or_else(|| QError::Internal {
        location: "quantum::load_operator".into(),
        message: "an operator text reached the reader with no register width".into(),
    })?;
    let mut summary = blank_summary(format);
    if dialect == operator_text::Dialect::OpenFermionFermion {
        summary.mapping = Some(FERMION_MAPPING);
    }
    Ok(summarized(
        operator_text::run(ctx, text, dialect, qubits)?,
        summary,
    ))
}

fn read_circuit(ctx: &Ctx, format: CircuitFormat, text: &str) -> Result<Circuit> {
    match format {
        CircuitFormat::Qasm3 => qemicore_interop::qasm3::run(ctx, text),
        CircuitFormat::Qir => qemicore_interop::qir_llvm::run(ctx, text),
    }
}

// ───────────────────────────── entry points ─────────────────────────────

/// Run a request.
///
/// # Errors
/// What [`resolve`] refuses: a request that names no calculation has no
/// identity to report a failure under. Everything after that — a source that
/// does not parse, a ceiling, a memory refusal, cancellation — is returned as
/// a [`Response`] whose status is `fail`, with the error in it.
pub fn execute(ctx: &Ctx, request: &Request) -> Result<Response> {
    ctx.check_cancelled()?;
    let resolved = resolve(request)?;
    let (identity, content_hash) = identify(&resolved)?;
    let scoped = ctx.child("quantum");
    let mut distributed = None;
    let outcome = match &resolved.task {
        Task::Compile(task) => compile::compile(&scoped.child("compile"), task)
            .map(|(data, error)| (Data::Compile(Box::new(data)), error)),
        Task::Simulate(task) => {
            simulate::simulate(&scoped.child("simulate"), task).map(|(data, sharded)| {
                distributed = sharded;
                (Data::Simulate(Box::new(data)), None)
            })
        }
        Task::Convert(task) => convert::convert(&scoped.child("convert"), task)
            .map(|(data, error)| (Data::Convert(Box::new(data)), error)),
        Task::Prepare(task) => prepare::prepare(&scoped.child("prepare"), task)
            .map(|(data, error)| (Data::Prepare(Box::new(data)), error)),
        Task::Estimate(task) => estimate::estimate(&scoped.child("estimate"), task)
            .map(|(data, error)| (Data::Estimate(Box::new(data)), error)),
        Task::Solve(task) => solve::solve(&scoped.child("solve"), task)
            .map(|(data, error)| (Data::Solve(Box::new(data)), error)),
        Task::Cost(task) => {
            cost::cost(&scoped.child("cost"), task).map(|data| (Data::Cost(Box::new(data)), None))
        }
        Task::Embed(task) => embed::embed(&scoped.child("embed"), task)
            .map(|data| (Data::Embed(Box::new(data)), None)),
        Task::ImportResults(task) => import::run(&scoped.child("import_results"), task)
            .map(|data| (Data::ImportResults(Box::new(data)), None)),
        Task::MeasurementPrograms(task) => {
            combine::measurement_programs(&scoped.child("measurement_programs"), task)
                .map(|data| (Data::MeasurementPrograms(Box::new(data)), None))
        }
    };
    let (data, error) = match outcome {
        Ok((data, error)) => (Some(data), error),
        Err(error) => (None, Some(error)),
    };
    Ok(Response {
        schema: RESULT_SCHEMA,
        version: env!("CARGO_PKG_VERSION"),
        content_hash,
        status: if error.is_some() {
            Status::Fail
        } else {
            Status::Ok
        },
        identity,
        data,
        error_code: error.as_ref().map(QError::code),
        error,
        decisions: crate::providers::take_records(),
        distributed,
    })
}

/// [`execute`] with `providers` installed: the prepare verb's
/// `overlap.provider` is decided by the estimator `providers.overlap` holds
/// under that name. See [`crate::providers`].
///
/// # Errors
/// As [`execute`].
pub fn execute_with(
    ctx: &Ctx,
    request: &Request,
    providers: &crate::providers::Providers,
) -> Result<Response> {
    crate::providers::scoped(providers, || execute(ctx, request))
}

/// Parse a request document.
///
/// # Errors
/// [`QError::InvalidInput`] for a document above [`MAX_REQUEST_BYTES`] or
/// text that is not a request: malformed JSON, an unknown field, an unknown
/// verb, construction, backend or format — each with the line and column the
/// JSON reader stopped at and the names it would have taken.
pub fn parse(text: &str) -> Result<Request> {
    if text.len() > MAX_REQUEST_BYTES {
        return Err(invalid(
            "request",
            format!(
                "the request is {} bytes; documents stop at {MAX_REQUEST_BYTES}",
                text.len()
            ),
        ));
    }
    serde_json::from_str(text).map_err(|e| invalid("request", e.to_string()))
}

/// Run a request document and serialize its result.
///
/// The document is admitted against the memory budget of `ctx` at three times
/// its size — the parsed request, its identity and the sources the readers
/// are handed — before it is parsed.
///
/// # Errors
/// As [`parse`] and [`execute`], and [`QError::MemoryExceeded`] or
/// [`QError::Cancelled`] from the context before an identity exists.
pub fn execute_json(ctx: &Ctx, text: &str) -> Result<Execution> {
    ctx.check_cancelled()?;
    let bytes = u64::try_from(text.len()).unwrap_or(u64::MAX);
    ctx.memory().check(bytes.saturating_mul(3))?;
    let response = execute(ctx, &parse(text)?)?;
    let document = serde_json::to_string(&response).map_err(|e| QError::Internal {
        location: "quantum::execute_json".into(),
        message: e.to_string(),
    })?;
    Ok(Execution {
        document,
        exit_code: response.exit_code(),
    })
}

// ───────────────────────────── capabilities ─────────────────────────────

/// What this module offers, for the capability document.
///
/// Every ceiling is read from the constant of the crate that enforces it.
#[must_use]
pub fn capabilities() -> Value {
    use qemicore_interop::text;
    json!({
        "request_schema": REQUEST_SCHEMA,
        "result_schema": RESULT_SCHEMA,
        "entry_points": {
            "library": "qemicore_workflow::quantum::{execute, execute_json}",
            "cli": {"compile": "qemicore circuit", "simulate": "qemicore simulate",
                    "convert": "qemicore convert", "prepare": "qemicore prepare",
                    "estimate": "qemicore estimate", "solve": "qemicore solve",
                    "cost": "qemicore cost", "embed": "qemicore embed",
                    "import_results": "qemicore import-results",
                    "measurement_programs": "qemicore measurement-programs"},
        },
        "max_request_bytes": MAX_REQUEST_BYTES,
        "max_source_bytes": text::MAX_SOURCE_BYTES,
        "identity": "content hash of the resolved request, every default written in and each \
                     source text replaced by its BLAKE3 digest and length; the seed is part of \
                     it and no path is",
        "deterministic": "no timestamp, wall time or path in a result; identical bytes for one \
                          request at every thread count",
        "verbs": ["compile", "simulate", "convert", "prepare", "estimate", "solve", "cost",
                  "embed", "import_results", "measurement_programs"],
        "compile": compile_capabilities(),
        "simulate": simulate_capabilities(),
        "convert": convert_capabilities(),
        "states": prepare::state_capabilities(),
        "prepare": prepare::capabilities(),
        "estimate": estimate::capabilities(),
        "solve": solve::capabilities(),
        "cost": cost::capabilities(),
        "embed": embed::capabilities(),
        "import_results": import::capabilities(),
        "measurement_programs": combine::programs_capabilities(),
    })
}

fn compile_capabilities() -> Value {
    use qemicore_interop::fcidump;
    use qemicore_qir::{circuit, fourier, optimize, program, state_prep, trotter};
    use qemicore_sim::logical;
    json!({
        "hamiltonian_formats": ["fcidump", "openfermion_qubit", "qiskit_labels",
                                "openfermion_fermion"],
        "fermion_mapping": "jordan_wigner",
        "max_fcidump_orbitals": fcidump::MAX_ORBITALS,
        "max_jordan_wigner_spatial_orbitals": qemicore_ops::pauli::MAX_QUBITS / 2,
        "max_operator_qubits": qemicore_ops::pauli::MAX_QUBITS,
        "constructions": {
            "trotter": {"parameters": ["time", "order", "steps", "error"],
                        "default_order": default_order(), "default_steps": default_steps(),
                        "orders": "1, or an even number",
                        "max_order": trotter::MAX_ORDER,
                        "step_bound": {"library": "qemicore_resource::dynamics::steps_for",
                                       "result": "data.trotter_bound, for trotter and qpe over \
                                                  trotter",
                                       "orders": [1, 2],
                                       "with_error": "steps below the bound's count for the \
                                                      target are refused, naming the count",
                                       "without_error": "the bound's error at the emitted \
                                                         steps is reported, not enforced"},
                        "verify_trotter": {"request": "compile.verify_trotter = true, a trotter \
                                                       construction of order 1 or 2",
                                           "library": "qemicore_resource::trotter_check::run",
                                           "target": "construction.error, else the error the \
                                                      bound implies at the emitted steps",
                                           "state": "|0…0⟩ or the system register's basis or \
                                                     amplitude state",
                                           "max_qubits": qemicore_resource::trotter_check::MAX_QUBITS,
                                           "max_operator_qubits": qemicore_resource::trotter_check::MAX_OPERATOR_QUBITS,
                                           "result": "data.trotter_check: the bound's steps, \
                                                      the state and operator errors reached, \
                                                      within_target and the looseness"}},
            "block_encoding": {"encoding": "LCU, PREPARE^dagger SELECT PREPARE",
                               "normalisation": "the coefficient one-norm, reported as lambda"},
            "walk": {"operator": "qubitization walk of the LCU block encoding",
                     "eigenphases": "+-arccos(E/lambda)"},
            "qpe": {"parameters": ["bits", "measure", "over"],
                    "over": ["walk", "trotter"], "default_bits": default_bits(),
                    "max_bits": fourier::MAX_BITS,
                    "controlled_unitaries": "2^bits - 1, repeated and not shortcut"},
            "state_prep": {"amplitudes": "real, normalised, a power of two of them",
                           "max_qubits": state_prep::MAX_QUBITS,
                           "norm_tolerance": state_prep::NORM_TOLERANCE},
        },
        "initial_state": {"system": ["basis", "amplitudes", "prepared"],
                          "selection": ["zero", "prepare"],
                          "note": "written into the circuit in front of the construction; \
                                   amplitudes are real and go through state_prep",
                          "prepared": "a state specification (see `states`) for an FCIDUMP \
                                       Hamiltonian, lowered by sum_of_slaters or mps_prep; its \
                                       ancillas are a `preparation` register behind the \
                                       construction's; a matrix-product state with an \
                                       `ordering` is refused"},
        "max_circuit_qubits": circuit::MAX_QUBITS,
        "max_gates": program::MAX_GATES,
        "optimize": {"default_enabled": true,
                     "default_angle_tolerance": optimize::Options::default().angle_tolerance,
                     "max_angle_tolerance": optimize::MAX_ANGLE_TOLERANCE,
                     "default_max_rounds": optimize::Options::default().max_rounds,
                     "optimal": false},
        "logical_trace": {"reported_when": "every rotation is a multiple of pi/4 within the \
                                            tolerance, or synthesis is asked for",
                          "angle_tolerance": logical::ANGLE_TOLERANCE,
                          "synthesis": {"request": "synthesis = {epsilon, max_t_count}",
                                        "method": "qemicore_sim::logical::\
                                                   lower_synthesising_traced: each off-grid \
                                                   rotation of the final circuit replaced by \
                                                   the fewest-T Clifford+T word within \
                                                   epsilon, and the trace counted on that \
                                                   lowering",
                                        "min_epsilon": qemicore_sim::synthesis::MIN_EPSILON,
                                        "max_t_count": qemicore_sim::synthesis::MAX_T_COUNT,
                                        "default_max_t_count":
                                            qemicore_sim::synthesis::DEFAULT_MAX_T_COUNT,
                                        "reports": "rotations_synthesised, \
                                                    synthesis_error_bound and every \
                                                    synthesised rotation in logical.trace",
                                        "exports": "the final circuit as compiled, not the \
                                                    synthesised program",
                                        "refusal": "a rotation no word within the search \
                                                    depth brings within epsilon: \
                                                    logical.refusal, by name"}},
        "export": ["qasm3", "qir"],
        "export_failure": "a format that was asked for and cannot hold the circuit fails \
                           the request, with the compiled data kept beside the refusal",
    })
}

fn simulate_capabilities() -> Value {
    use qemicore_sim::{logical, mps, stabilizer, statevector};
    json!({
        "circuit_formats": ["qasm3", "qir"],
        "initial_state": "|0...0>; a preparation is part of the circuit",
        "backends": {
            "statevector": {"max_qubits": statevector::MAX_QUBITS,
                            "bytes_per_amplitude": size_of::<Complex>(), "exact": true},
            "stabilizer": {"max_qubits": stabilizer::MAX_QUBITS,
                           "gates": "named Clifford gates, measurement and reset; a \
                                     rotation is refused at any angle",
                           "exact": true},
            "mps": {"max_qubits": mps::MAX_QUBITS, "max_bond": mps::MAX_BOND,
                    "default_max_bond": mps::DEFAULT_MAX_BOND,
                    "default_cutoff": mps::Options::default().cutoff,
                    "exact": false,
                    "truncation": "reported as discarded weight and an error-norm bound; \
                                   the state is not renormalised"},
            "logical": {"gate_set": "Clifford, T, Toffoli, and rotations by multiples of \
                                     pi/4",
                        "angle_tolerance": logical::ANGLE_TOLERANCE,
                        "executes_on": "statevector when the register fits it, stabilizer \
                                        for a wider Clifford-only program",
                        "reports": "the logical resource trace",
                        "synthesis": {"request": "synthesis = {epsilon, max_t_count}",
                                      "method": "qemicore_sim::synthesis: the fewest-T \
                                                 Clifford+T word within epsilon of each \
                                                 off-grid rotation",
                                      "min_epsilon": qemicore_sim::synthesis::MIN_EPSILON,
                                      "max_t_count": qemicore_sim::synthesis::MAX_T_COUNT,
                                      "default_max_t_count":
                                          qemicore_sim::synthesis::DEFAULT_MAX_T_COUNT,
                                      "reports": "rotations_synthesised, \
                                                  synthesis_error_bound and every \
                                                  synthesised rotation in the trace",
                                      "without_it": "an off-grid rotation is refused by name"}},
            "tensornet": {"request": "backend = tensornet with tensornet = {max_rank, \
                                      amplitudes, state} and/or observables",
                          "max_rank": qemicore_sim::tensornet::MAX_RANK,
                          "max_state_qubits": MAX_TENSORNET_STATE_QUBITS,
                          "max_amplitudes": MAX_TENSORNET_AMPLITUDES,
                          "exact": true,
                          "unitary_only": true,
                          "shots": "refused: a contraction holds no state to sample",
                          "reports": "amplitudes, state, expectation values and the cost: \
                                      tensors, steps, largest rank, multiply-adds, peak bytes",
                          "pricing": "qemicore_sim::tensornet::plan and plan_expectation \
                                      price every contraction the request asks for \
                                      (amplitudes, state, each observable's Pauli strings) \
                                      before any runs; the peak bytes are admitted against \
                                      the memory budget then, and the price is reported as \
                                      tensornet.planned beside the cost the contractions \
                                      reported",
                          "auto": "never chosen"},
        },
        "auto": "stabilizer when every gate is a named Clifford gate; otherwise \
                 statevector when the register is within its ceiling; otherwise refused. \
                 The matrix-product backend is never chosen: its result depends on the \
                 bond cap, so it is asked for by name; nor is the tensor-network one, whose \
                 cost depends on the contraction order. The rule reads the circuit alone, \
                 never the memory available",
        "max_shots": MAX_SHOTS,
        "sampling": "shots sample the final state without disturbing it, from a second \
                     stream derived from the seed; a circuit that ends in measurements has \
                     collapsed by then",
        "observables": {"formats": ["fcidump", "openfermion_qubit", "qiskit_labels",
                                    "openfermion_fermion"],
                        "max_qubits": qemicore_ops::pauli::MAX_QUBITS,
                        "note": "an operator on fewer qubits than the circuit acts on the \
                                 first of them"},
        "workers": {"request": "simulate.workers = [\"host:port\", ...], a power of two, \
                                with backend: statevector and no shots; the session token of \
                                QEMICORE_DIST_TOKEN",
                    "library": "qemicore_dist::statevector::run_with",
                    "sharding": "simulate.sharding = {exchange = \"relay\" | \"peer\", remap = \
                                 <instructions>, checkpoint_every = <instructions>}: \
                                 qemicore_dist::ShardOptions; peer exchange sends amplitudes \
                                 worker to worker, remap brings a sharded qubit local before \
                                 repeated mixing, checkpoints let a lost worker resume",
                    "identity": "not part of it, nor the sharding options: the classical bits \
                                 and expectation values are the in-process run's to the bit",
                    "record": "the result's distributed block: shards, restarts, resumed \
                               passes and traffic, the coordinator's bytes on the wire among it",
                    "refused": "another backend, shots (sampling a sharded register is not \
                                offered), a count that is not a power of two, a repeated \
                                address"},
    })
}

fn convert_capabilities() -> Value {
    use qemicore_interop::fcidump;
    let all = [
        Format::Qasm3,
        Format::Qir,
        Format::Fcidump,
        Format::OpenfermionQubit,
        Format::QiskitLabels,
        Format::OpenfermionFermion,
        Format::GaussianInput,
        Format::OrcaInput,
        Format::PyscfInput,
        Format::GaussianLog,
        Format::OrcaLog,
        Format::Vasprun,
        Format::Outcar,
        Format::Chgcar,
        Format::QeXml,
        Format::Wannier90Win,
        Format::Wannier90Eig,
        Format::Wannier90Mmn,
        Format::Wannier90Amn,
        Format::Wannier90Hr,
        Format::TightBinding,
    ];
    let conversions: Vec<Value> = all
        .iter()
        .map(|from| {
            json!({
                "from": from.name(),
                "to": from.targets().iter().map(|t| t.name()).collect::<Vec<_>>(),
                "default": from.default_target().map(Format::name),
            })
        })
        .collect();
    json!({
        "conversions": conversions,
        "qasm3": {"reads": "the gate set of stdgates.inc with inv @ and ctrl @ where the \
                            result is a gate of the set; several registers; if on one bit",
                  "refuses": ["U", "u2", "u3", "cu", "inexact integer division",
                              "gate definitions, loops and every other construct, by name \
                               and line"]},
        "qir": {"profile": "base profile only; the adaptive profile is not written or read",
                "refuses_on_export": ["a conditioned gate",
                                      "a gate after a measurement or reset",
                                      "sx, sxdg, phase, cy, ccz",
                                      "a classical bit not measured exactly once"],
                "versions": {"1": "typed pointers", "2": "opaque pointers"},
                "default_version": 1,
                "qir_version": "on the compile, prepare and convert verbs; refused on a \
                                request that writes no QIR",
                "validated_against_a_qir_toolchain": false},
        "fcidump": {"reads": "restricted, real, eight-fold symmetric",
                    "refuses": ["UHF=.TRUE.", "complex six-field records",
                                "a missing core-energy record"],
                    "max_orbitals": fcidump::MAX_ORBITALS},
        "operator_text": {"register_width": "given by the caller, never inferred",
                          "fermion_to_qubit": "jordan_wigner, mode p to qubit p",
                          "qubit_to_fermion": false},
        "decks": {"programs": ["gaussian", "orca", "pyscf"],
                  "result": "to foreign_job (the default): the neutral foreign-job structure, \
                             method and basis in the deck's own names. To jobspec: the \
                             translation of qemicore_interop::chem::translate",
                  "jobspec": {"report": ["mapped", "ignored", "defaults", "differences",
                                         "blocking"],
                              "written_when": "the blocking list is empty; otherwise the \
                                               request fails with the translator's refusal and \
                                               the report beside it",
                              "accept_unmapped": "does not accept a blocking keyword",
                              "names": "a method, functional or basis is translated only \
                                        where it names the same thing; a Gaussian B3LYP (VWN \
                                        III) is refused",
                              "checked_against_another_program": false},
                  "unmapped": "a deck with keywords that were not understood fails unless \
                               accept_unmapped is set; the list is in the result either way",
                  "tested_on_real_files": false},
        "logs": {"programs": ["gaussian", "orca"], "tested_on_real_files": false},
        "materials": {"read": ["vasprun", "outcar", "chgcar", "qe_xml", "wannier90_win",
                               "wannier90_eig", "wannier90_mmn", "wannier90_amn",
                               "wannier90_hr"],
                      "result": "a record under data.record: the reader's own structure, \
                                 member for member, in the reader's units",
                      "record_bytes_per_source_byte": RECORD_BYTES_PER_SOURCE_BYTE,
                      "tested_on_files_the_programs_wrote": false},
        "tight_binding": {"schema": qemicore_wannier::interpolate::SCHEMA,
                          "from": "the model a downfold job writes with run --model",
                          "to": "wannier90_hr: H(R) in electronvolts, not divided by the \
                                 degeneracies; reads back through wannier90_hr -> record"},
    })
}
