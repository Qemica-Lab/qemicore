//! The simulate verb: a circuit as text, executed on one native simulator.
//!
//! # What runs, in order
//!
//! The circuit is read, the backend is chosen from the circuit alone
//! ([`choose`]), and the circuit is executed once from `|0…0⟩` with the
//! measurement stream seeded by the request. The final state is then read
//! without being disturbed: expectation values of the observables, and
//! `shots` samples of the qubits named, from a second stream
//! ([`SAMPLE_STREAM`](super::SAMPLE_STREAM)).
//!
//! # What shots are, and are not
//!
//! A shot samples the **final state**. It is not a fresh execution of the
//! circuit: a circuit that measures a qubit has collapsed it once, by the
//! seeded draw, and every shot then reads that same outcome. To see the
//! distribution of a readout register, leave it unmeasured (`measure: false`
//! in a phase estimation) and sample it.
//!
//! # Expectation values
//!
//! `Σ_k c_k ⟨P_k⟩` over the terms of the operator in its canonical order, each
//! `⟨P_k⟩` from the backend that holds the state: the bilinear form of the
//! amplitudes on the statevector backend, `+1`, `−1` or `0` on the stabilizer
//! backend, and the bilinear form of the stored tensors — **not** divided by
//! their norm — on the matrix-product backend, whose result carries the norm
//! beside it.
//!
//! # The tensor-network backend
//!
//! `backend = "tensornet"` holds no final state. The circuit, which must be
//! unitary, is contracted exactly as a network by
//! [`qemicore_sim::tensornet`] for what `tensornet` names — basis-state
//! amplitudes, the whole state — and, for each observable, one contraction
//! per Pauli string, summed as [`qemicore_sim::tensornet::run`] sums them.
//! The cost of every contraction is reported. It is never chosen by `auto`.
//!
//! # A sharded register
//!
//! `workers` (statevector backend, no shots) runs the circuit with its
//! register cut by its top qubits over a power of two of worker processes
//! (`qemicore_dist::statevector::run_with`, run as `sharding` says:
//! exchanges relayed or worker to worker, remapping, checkpoints): every step is the in-process
//! kernel on the same amplitudes and every reduction is folded on the
//! in-process grains in their order, so the classical bits and the
//! expectation values are the unsharded run's to the bit, and the request's
//! identity leaves the list out. Sampling a sharded register is not offered
//! by the library and is refused. Who held what, and what moved, is the
//! result's `distributed` record ([`ShardedDoc`]).
//!
//! # Rotation synthesis
//!
//! On the logical backend, `synthesis = {epsilon, max_t_count}` is
//! `logical::Options::synthesis`: every rotation off the `π/4` grid is
//! replaced by the fewest-`T` Clifford+`T` word within `epsilon`, and the
//! resource trace adds how many were, the bound on the total error, and each
//! one.

use std::collections::BTreeMap;

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_ops::{Complex, PauliString, PauliSum};
use qemicore_qir::Circuit;
use qemicore_qir::circuit::{Gate, Instruction};
use qemicore_sim::logical::{self, FinalState, ResourceTrace};
use qemicore_sim::mps::{self, Mps};
use qemicore_sim::rng::SplitMix64;
use qemicore_sim::stabilizer::{self, SignedPauli, Tableau};
use qemicore_sim::statevector::{self, Statevector};
use qemicore_sim::tensornet;
use serde::Serialize;

use super::{
    Backend, LoadedOperator, MAX_TENSORNET_STATE_QUBITS, OperatorSummary, SAMPLE_STREAM, Simulate,
    invalid, load_operator, read_circuit,
};

/// One distinct outcome of the shots.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct CountDoc {
    /// The outcome: character `k` is the `k`-th sampled qubit.
    pub bits: String,
    /// The same outcome as `Σ_k bit_k·2^k`, when 1 to 64 qubits were sampled.
    pub index: Option<u64>,
    /// How many shots read it.
    pub count: usize,
}

/// The sampled counts.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct SamplesDoc {
    /// Number of shots.
    pub shots: usize,
    /// The qubits each shot read, in the order [`CountDoc::bits`] spells them.
    pub qubits: Vec<usize>,
    /// The distinct outcomes, most frequent first and ties in the order of
    /// their strings.
    pub counts: Vec<CountDoc>,
}

/// The expectation value of one observable.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ExpectationDoc {
    /// The observable's label.
    pub name: String,
    /// What its source held.
    pub operator: OperatorSummary,
    /// Real part of `Σ_k c_k ⟨P_k⟩`.
    pub value: f64,
    /// Imaginary part; zero for a Hermitian operator.
    pub imaginary: f64,
}

/// What truncation cost a matrix-product run.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct TruncationDoc {
    /// The bond cap that was in force.
    pub max_bond: usize,
    /// The cutoff that was in force.
    pub cutoff: f64,
    /// Summed squares of every singular value discarded.
    pub discarded_weight: f64,
    /// `Σ√w`: for a unitary circuit, a bound on the distance between the
    /// stored vector and the exact one.
    pub error_norm_bound: f64,
    /// Decompositions that discarded more than rounding.
    pub truncations: usize,
    /// Largest bond dimension the chain held.
    pub largest_bond: usize,
    /// `⟨φ|φ⟩` of the stored state, which is not renormalised.
    pub norm_squared: f64,
    /// The bound on the infidelity that follows from the two above.
    pub infidelity_bound: f64,
    /// Whether the circuit is unitary, which is when the two bounds are
    /// bounds; for a circuit that measures they are reported and not claimed.
    pub bounds_apply: bool,
}

/// The logical resources of a program, counted on its lowered form.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ResourceTraceDoc {
    /// Logical qubits.
    pub qubits: usize,
    /// `T` and `T†` gates.
    pub t_count: usize,
    /// `Ccx` and `Ccz` gates, not converted into `T` gates.
    pub toffoli_count: usize,
    /// Clifford gates.
    pub clifford_count: usize,
    /// Measurements.
    pub measurement_count: usize,
    /// Resets.
    pub reset_count: usize,
    /// Classically conditioned gates.
    pub conditioned_count: usize,
    /// Depth of the lowered program.
    pub logical_depth: usize,
    /// `T` depth by greedy layering.
    pub t_depth: usize,
    /// Toffoli depth by greedy layering.
    pub toffoli_depth: usize,
    /// Most qubits live at one instruction.
    pub peak_live_qubits: usize,
    /// Rotations rewritten as named gates.
    pub rotations_lowered: usize,
    /// Largest deviation of a rotation angle from the multiple of `π/4` it
    /// was taken as.
    pub largest_angle_snap: f64,
    /// Rotations replaced by a synthesised Clifford+`T` word; present when
    /// synthesis was asked for.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rotations_synthesised: Option<usize>,
    /// The sum of their errors: a bound on the operator-norm distance, up to
    /// a global phase, between the lowered program and the original.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub synthesis_error_bound: Option<f64>,
    /// Every synthesised rotation, in program order.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub synthesised: Option<Vec<SynthesisedRotationDoc>>,
}

/// One rotation the logical backend replaced by a Clifford+`T` word.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SynthesisedRotationDoc {
    /// Position of the rotation among the circuit's instructions.
    pub position: usize,
    /// The rotation, by name.
    pub gate: String,
    /// `T` gates in its word.
    pub t_count: usize,
    /// `min_φ ‖R − e^{iφ}W‖`.
    pub error: f64,
}

/// One amplitude `⟨x|U|0⟩` of a tensor-network contraction.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct AmplitudeDoc {
    /// The basis state: character `k` is qubit `k`.
    pub bits: String,
    /// Real part.
    pub re: f64,
    /// Imaginary part.
    pub im: f64,
}

/// What every contraction of a tensor-network run cost together: extents
/// are maxima, counts and multiply-adds sums.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct ContractionCostDoc {
    /// Tensors in the networks before contraction.
    pub tensors: usize,
    /// Pairwise contractions performed.
    pub steps: usize,
    /// Largest rank any tensor reached.
    pub largest_rank: usize,
    /// Complex multiply-adds, saturating.
    pub multiply_adds: u64,
    /// Peak bytes reserved against the budget.
    pub peak_bytes: u64,
}

impl From<tensornet::Cost> for ContractionCostDoc {
    fn from(cost: tensornet::Cost) -> Self {
        Self {
            tensors: cost.tensors,
            steps: cost.steps,
            largest_rank: cost.largest_rank,
            multiply_adds: cost.multiply_adds,
            peak_bytes: cost.peak_bytes,
        }
    }
}

impl ResourceTraceDoc {
    /// The trace of a lowering that synthesised its off-grid rotations, with
    /// each of them listed.
    pub(crate) fn synthesised(
        trace: ResourceTrace,
        rotations: &[logical::SynthesisedRotation],
    ) -> Self {
        let mut doc: Self = trace.into();
        doc.rotations_synthesised = Some(trace.rotations_synthesised);
        doc.synthesis_error_bound = Some(trace.synthesis_error_bound);
        doc.synthesised = Some(
            rotations
                .iter()
                .map(|rotation| SynthesisedRotationDoc {
                    position: rotation.position,
                    gate: rotation.gate.name().to_owned(),
                    t_count: rotation.t_count,
                    error: rotation.error,
                })
                .collect(),
        );
        doc
    }
}

/// What a tensor-network run computed.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct TensornetDoc {
    /// The rank ceiling that was in force.
    pub max_rank: usize,
    /// The price of every contraction the request asks for — amplitudes,
    /// state and each observable's strings — found by
    /// `qemicore_sim::tensornet::plan` before any of them ran, and admitted
    /// against the memory budget then. Equal to `cost`, which is what the
    /// contractions reported.
    pub planned: ContractionCostDoc,
    /// The requested amplitudes, in request order.
    pub amplitudes: Vec<AmplitudeDoc>,
    /// Every amplitude `[re, im]`, indexed by basis state, when asked for.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub state: Option<Vec<[f64; 2]>>,
    /// The cost of every contraction, observables included.
    pub cost: ContractionCostDoc,
}

impl From<ResourceTrace> for ResourceTraceDoc {
    fn from(trace: ResourceTrace) -> Self {
        Self {
            qubits: trace.qubits,
            t_count: trace.t_count,
            toffoli_count: trace.toffoli_count,
            clifford_count: trace.clifford_count,
            measurement_count: trace.measurement_count,
            reset_count: trace.reset_count,
            conditioned_count: trace.conditioned_count,
            logical_depth: trace.logical_depth,
            t_depth: trace.t_depth,
            toffoli_depth: trace.toffoli_depth,
            peak_live_qubits: trace.peak_live_qubits,
            rotations_lowered: trace.rotations_lowered,
            largest_angle_snap: trace.largest_angle_snap,
            rotations_synthesised: None,
            synthesis_error_bound: None,
            synthesised: None,
        }
    }
}

/// Who held a sharded simulation's register, and what moved
/// (`qemicore_dist::statevector::Output`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ShardedDoc {
    /// The library.
    pub library: &'static str,
    /// The workers as the request named them.
    pub workers: Vec<String>,
    /// Shards of the final, successful pass.
    pub shards: usize,
    /// Whether those shards were on workers (`false`: every worker was lost
    /// and the coordinator simulated alone).
    pub on_workers: bool,
    /// Passes restarted because a worker was lost.
    pub restarts: u32,
    /// Requests carrying runs of local and diagonal steps.
    pub batches: u64,
    /// Mixing steps on a sharded qubit.
    pub exchanges: u64,
    /// Reductions: measurements, norms, Pauli terms.
    pub reductions: u64,
    /// Amplitudes the coordinator received from workers.
    pub amplitudes_in: u64,
    /// Amplitudes the coordinator sent to workers.
    pub amplitudes_out: u64,
    /// How exchanges travelled: `relay` or `peer`.
    pub exchange: &'static str,
    /// Passes of the restarts that resumed from a checkpoint.
    pub resumed: u32,
    /// Amplitudes the workers sent each other over their links.
    pub amplitudes_peer: u64,
    /// Swaps that brought a sharded qubit to a local position.
    pub remaps: u64,
    /// Checkpoints taken.
    pub checkpoints: u64,
    /// Bytes on the coordinator's wire, both ways, heartbeats aside.
    pub coordinator_bytes: u64,
}

/// What a simulation produced.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SimulateData {
    /// The backend that was asked for.
    pub requested: Backend,
    /// The simulator that held the state: `statevector`, `stabilizer` or
    /// `mps`.
    pub backend: &'static str,
    /// Why that one.
    pub reason: String,
    /// Number of qubits of the circuit.
    pub qubits: usize,
    /// Number of classical bits.
    pub clbits: usize,
    /// Number of instructions.
    pub instructions: usize,
    /// The seed of the measurement stream.
    pub seed: u64,
    /// The classical register after the run: character `i` is bit `i`, and a
    /// bit never written reads `0`.
    pub classical_bits: String,
    /// The same register as `Σ_i bit_i·2^i`, when it is 1 to 64 bits wide.
    pub classical_value: Option<u64>,
    /// Measurements executed.
    pub measurements: usize,
    /// Resets executed.
    pub resets: usize,
    /// The sampled counts, when shots were asked for.
    pub samples: Option<SamplesDoc>,
    /// The expectation values, in request order.
    pub expectations: Vec<ExpectationDoc>,
    /// The truncation report of the matrix-product backend.
    pub truncation: Option<TruncationDoc>,
    /// The logical resource trace of the logical backend.
    pub logical: Option<ResourceTraceDoc>,
    /// The contraction of the tensor-network backend.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tensornet: Option<TensornetDoc>,
}

/// The final state, on whichever simulator held it.
enum State {
    Statevector(Statevector),
    Stabilizer(Tableau),
    Mps(Mps),
    /// No state is held: each value is a contraction of the circuit itself.
    Tensornet(Circuit, tensornet::Options),
}

impl State {
    const fn name(&self) -> &'static str {
        match self {
            Self::Statevector(_) => "statevector",
            Self::Stabilizer(_) => "stabilizer",
            Self::Mps(_) => "mps",
            Self::Tensornet(..) => "tensornet",
        }
    }

    fn expectation(&self, ctx: &Ctx, qubits: usize, string: &PauliString) -> Result<f64> {
        match self {
            Self::Statevector(state) => state.expectation(string),
            Self::Stabilizer(tableau) => {
                let pauli = SignedPauli::from_string(qubits, string, false)?;
                Ok(f64::from(tableau.expectation(&pauli)?))
            }
            Self::Mps(state) => state.expectation(ctx, string),
            Self::Tensornet(..) => Err(QError::Internal {
                location: "quantum::simulate".into(),
                message: "a tensor-network expectation is a contraction with its cost, taken \
                          by `tensornet_expectation`"
                    .into(),
            }),
        }
    }
}

/// The first gate of a circuit that is not a named Clifford gate.
fn first_non_clifford(circuit: &Circuit) -> Option<(usize, Gate)> {
    circuit.instructions().iter().enumerate().find_map(
        |(position, instruction)| match instruction {
            Instruction::Gate { gate, .. } if !gate.is_clifford() => Some((position, *gate)),
            _ => None,
        },
    )
}

/// The backend `auto` stands for, and why.
///
/// The rule reads the circuit and nothing else — not the memory budget, not
/// the thread count — so one circuit is always sent to one simulator. A
/// circuit of named Clifford gates goes to the stabilizer tableau, which is
/// exact at any width a circuit may have. Any other goes to the statevector
/// when its register is within that backend's ceiling. What remains is wide
/// and not Clifford: the matrix-product backend could take it, but its answer
/// depends on the bond cap, so it is refused here and offered by name.
fn choose(circuit: &Circuit) -> Result<(Backend, String)> {
    let qubits = circuit.qubits();
    match first_non_clifford(circuit) {
        None => Ok((
            Backend::Stabilizer,
            format!(
                "auto: every gate is a named Clifford gate, so the stabilizer tableau simulates \
                 the {qubits} qubits exactly (its ceiling is {})",
                stabilizer::MAX_QUBITS
            ),
        )),
        Some((position, gate)) if qubits <= statevector::MAX_QUBITS => Ok((
            Backend::Statevector,
            format!(
                "auto: instruction {position} ({}) is not a named Clifford gate, and {qubits} \
                 qubits are within the statevector ceiling of {}",
                gate.name(),
                statevector::MAX_QUBITS
            ),
        )),
        Some((position, gate)) => Err(QError::Unsupported {
            what: format!(
                "an automatic backend for {qubits} qubits with a non-Clifford gate \
                 (instruction {position}, {})",
                gate.name()
            ),
            hint: Some(format!(
                "the statevector backend stops at {} qubits and the stabilizer backend \
                 simulates Clifford gates only; the matrix-product backend is approximate \
                 under a bond cap and is never chosen for you — ask for `backend: mps`",
                statevector::MAX_QUBITS
            )),
        }),
    }
}

/// What one execution returned, in the shape the result wants.
struct Run {
    state: State,
    reason: String,
    clbits: Vec<bool>,
    measurements: usize,
    resets: usize,
    truncation: Option<TruncationDoc>,
    logical: Option<ResourceTraceDoc>,
    tensornet: Option<TensornetDoc>,
}

fn count_instructions(circuit: &Circuit) -> (usize, usize) {
    circuit
        .instructions()
        .iter()
        .fold(
            (0, 0),
            |(measurements, resets), instruction| match instruction {
                Instruction::Measure { .. } => (measurements + 1, resets),
                Instruction::Reset { .. } => (measurements, resets + 1),
                Instruction::Gate { .. } => (measurements, resets),
            },
        )
}

fn execute_mps(ctx: &Ctx, circuit: &Circuit, request: &Simulate, reason: String) -> Result<Run> {
    let asked = request.mps.ok_or_else(|| QError::Internal {
        location: "quantum::simulate".into(),
        message: "the mps backend was dispatched with no resolved options".into(),
    })?;
    let options = mps::Options {
        seed: Some(request.seed),
        max_bond: asked.max_bond,
        cutoff: asked.cutoff,
    };
    let out = mps::run(ctx, circuit, &options)?;
    let norm_squared = out.state.norm_squared(ctx)?;
    let truncation = TruncationDoc {
        max_bond: asked.max_bond,
        cutoff: asked.cutoff,
        discarded_weight: out.truncation.discarded_weight,
        error_norm_bound: out.truncation.error_norm_bound,
        truncations: out.truncation.truncations,
        largest_bond: out.truncation.largest_bond,
        norm_squared,
        infidelity_bound: out.truncation.infidelity_bound(norm_squared),
        bounds_apply: circuit.is_unitary(),
    };
    Ok(Run {
        state: State::Mps(out.state),
        reason,
        clbits: out.clbits,
        measurements: out.measurements,
        resets: out.resets,
        truncation: Some(truncation),
        logical: None,
        tensornet: None,
    })
}

/// The basis state a string of `0` and `1` spells, checked against the
/// register.
fn basis_state(bits: &str, qubits: usize) -> Result<Vec<bool>> {
    if bits.len() != qubits {
        return Err(invalid(
            "simulate.tensornet.amplitudes",
            format!(
                "{bits:?} has {} characters; the circuit has {qubits} qubits",
                bits.len()
            ),
        ));
    }
    Ok(bits.chars().map(|c| c == '1').collect())
}

fn execute_tensornet(
    ctx: &Ctx,
    circuit: &Circuit,
    request: &Simulate,
    observables: &[(&str, &PauliSum)],
    reason: String,
) -> Result<Run> {
    let asked = request.tensornet.as_ref().ok_or_else(|| QError::Internal {
        location: "quantum::simulate".into(),
        message: "the tensornet backend was dispatched with no resolved options".into(),
    })?;
    let qubits = circuit.qubits();
    if asked.state && qubits > MAX_TENSORNET_STATE_QUBITS {
        return Err(invalid(
            "simulate.tensornet.state",
            format!(
                "the state of {qubits} qubits has 2^{qubits} amplitudes, above the \
                 2^{MAX_TENSORNET_STATE_QUBITS} one result holds; ask for amplitudes instead"
            ),
        ));
    }
    let options = tensornet::Options {
        max_rank: asked.max_rank.unwrap_or(tensornet::MAX_RANK),
        ..tensornet::Options::default()
    };
    let basis_states = asked
        .amplitudes
        .iter()
        .map(|bits| basis_state(bits, qubits))
        .collect::<Result<Vec<_>>>()?;
    let contracted = tensornet::Request {
        basis_states,
        state: asked.state,
        observable: None,
    };
    // The whole request priced before anything is contracted: the networks
    // of the amplitudes and the state, and one per Pauli string of every
    // observable, each ordered by the rule the contraction uses. The peak is
    // admitted here, so a request whose last observable would not fit is
    // refused before its first amplitude is paid for.
    let mut planned = tensornet::plan(ctx, circuit, &contracted, &options)?;
    for &(name, observable) in observables {
        if observable.qubits() > qubits {
            return Err(invalid(
                "simulate.observables",
                format!(
                    "the observable {name:?} is declared on {} qubits and the circuit has \
                     {qubits}",
                    observable.qubits()
                ),
            ));
        }
        for (string, _) in observable.terms() {
            planned = planned.combine(tensornet::plan_expectation(ctx, circuit, string, &options)?);
        }
    }
    ctx.memory().check(planned.peak_bytes)?;
    let out = tensornet::run(ctx, circuit, &contracted, &options)?;
    let doc = TensornetDoc {
        max_rank: options.max_rank,
        planned: planned.into(),
        amplitudes: asked
            .amplitudes
            .iter()
            .zip(&out.amplitudes)
            .map(|(bits, z)| AmplitudeDoc {
                bits: bits.clone(),
                re: z.re,
                im: z.im,
            })
            .collect(),
        state: out
            .state
            .map(|state| state.iter().map(|z| [z.re, z.im]).collect()),
        cost: out.cost.into(),
    };
    Ok(Run {
        state: State::Tensornet(circuit.clone(), options),
        reason,
        clbits: vec![false; circuit.clbits()],
        measurements: 0,
        resets: 0,
        truncation: None,
        logical: None,
        tensornet: Some(doc),
    })
}

fn execute(
    ctx: &Ctx,
    circuit: &Circuit,
    request: &Simulate,
    observables: &[(&str, &PauliSum)],
) -> Result<Run> {
    let seed = Some(request.seed);
    let (backend, reason) = match request.backend {
        Backend::Auto => choose(circuit)?,
        asked => (asked, "asked for by name".to_owned()),
    };
    match backend {
        Backend::Statevector => {
            let options = statevector::Options {
                seed,
                ..statevector::Options::default()
            };
            let out = statevector::run(ctx, circuit, &options)?;
            Ok(Run {
                state: State::Statevector(out.state),
                reason,
                clbits: out.clbits,
                measurements: out.measurements,
                resets: out.resets,
                truncation: None,
                logical: None,
                tensornet: None,
            })
        }
        Backend::Stabilizer => {
            let out = stabilizer::run(ctx, circuit, &stabilizer::Options { seed })?;
            let resets = out.records.iter().filter(|record| record.reset).count();
            Ok(Run {
                state: State::Stabilizer(out.tableau),
                reason,
                clbits: out.clbits,
                measurements: out.records.len() - resets,
                resets,
                truncation: None,
                logical: None,
                tensornet: None,
            })
        }
        Backend::Mps => execute_mps(ctx, circuit, request, reason),
        Backend::Tensornet => execute_tensornet(ctx, circuit, request, observables, reason),
        Backend::Logical => {
            let synthesis = request
                .synthesis
                .map(|asked| qemicore_sim::synthesis::Options {
                    epsilon: asked.epsilon,
                    max_t_count: asked
                        .max_t_count
                        .unwrap_or(qemicore_sim::synthesis::DEFAULT_MAX_T_COUNT),
                });
            let options = logical::Options {
                seed,
                synthesis,
                ..logical::Options::default()
            };
            let out = logical::run(ctx, circuit, &options)?;
            let trace = if synthesis.is_some() {
                ResourceTraceDoc::synthesised(out.trace, &out.synthesised)
            } else {
                out.trace.into()
            };
            let (measurements, resets) = count_instructions(&out.program);
            let (state, held) = match out.state {
                FinalState::Statevector(state) => (
                    State::Statevector(state),
                    "the lowered program was executed on the statevector backend, which its \
                     register fits",
                ),
                FinalState::Stabilizer(tableau) => (
                    State::Stabilizer(tableau),
                    "the lowered program is Clifford-only and wider than the statevector \
                     ceiling, so it was executed on the stabilizer backend",
                ),
            };
            Ok(Run {
                state,
                reason: format!("{reason}; {held}"),
                clbits: out.clbits,
                measurements,
                resets,
                truncation: None,
                logical: Some(trace),
                tensornet: None,
            })
        }
        Backend::Auto => Err(QError::Internal {
            location: "quantum::simulate".into(),
            message: "the automatic backend was not resolved to a simulator".into(),
        }),
    }
}

/// A register as a string of `0` and `1`, and as an integer when it has a bit
/// and fits one.
fn spell(bits: impl ExactSizeIterator<Item = bool>) -> (String, Option<u64>) {
    let width = bits.len();
    let mut text = String::with_capacity(width);
    let mut value = 0u64;
    for (k, bit) in bits.enumerate() {
        text.push(if bit { '1' } else { '0' });
        if bit && k < 64 {
            value |= 1 << k;
        }
    }
    (text, (1..=64).contains(&width).then_some(value))
}

fn sample(
    ctx: &Ctx,
    state: &State,
    qubits: &[usize],
    shots: usize,
    seed: u64,
) -> Result<SamplesDoc> {
    // The strings of the distinct outcomes are this module's own allocation:
    // at most one per shot, one byte per sampled qubit.
    let bytes = u64::try_from(shots)
        .ok()
        .and_then(|s| s.checked_mul(u64::try_from(qubits.len()).ok()?))
        .unwrap_or(u64::MAX);
    ctx.memory().check(bytes)?;
    let stream = SplitMix64::new(seed ^ SAMPLE_STREAM).next_u64();
    let mut tally: BTreeMap<String, (Option<u64>, usize)> = BTreeMap::new();
    let mut record = |bits: &mut dyn ExactSizeIterator<Item = bool>| {
        let (text, index) = spell(bits);
        tally.entry(text).or_insert((index, 0)).1 += 1;
    };
    match state {
        State::Statevector(state) => {
            for outcome in state.sample(ctx, shots, stream)? {
                record(&mut qubits.iter().map(|&q| outcome >> q & 1 == 1));
            }
        }
        State::Mps(state) => {
            for outcome in state.sample(ctx, shots, stream)? {
                record(&mut qubits.iter().map(|&q| outcome[q]));
            }
        }
        State::Tensornet(..) => {
            return Err(QError::Internal {
                location: "quantum::simulate".into(),
                message: "shots on the tensornet backend reached the sampler; the resolver \
                          refuses them"
                    .into(),
            });
        }
        State::Stabilizer(tableau) => {
            // Each shot is what measuring the named qubits on a copy reads,
            // all shots drawing from the one stream in order. The sampler
            // works the measurements out once and evaluates them a shot
            // (2026-12-03; a copy a shot was a sweep of the tableau a
            // qubit, 31 s for a thousand shots of a thousand qubits): the
            // same outcomes from the same draws.
            let sampler = tableau.shot_sampler(qubits)?;
            let mut rng = SplitMix64::new(stream);
            let mut outcome = Vec::with_capacity(qubits.len());
            for _ in 0..shots {
                ctx.check_cancelled()?;
                sampler.shot(&mut rng, &mut outcome);
                record(&mut outcome.iter().copied());
            }
        }
    }
    let mut counts: Vec<CountDoc> = tally
        .into_iter()
        .map(|(bits, (index, count))| CountDoc { bits, index, count })
        .collect();
    // Stable, so ties keep the string order the map handed them over in.
    counts.sort_by_key(|entry| std::cmp::Reverse(entry.count));
    Ok(SamplesDoc {
        shots,
        qubits: qubits.to_vec(),
        counts,
    })
}

fn expectation(
    ctx: &Ctx,
    state: &State,
    qubits: usize,
    name: &str,
    operator: LoadedOperator,
    mut cost: Option<&mut tensornet::Cost>,
) -> Result<ExpectationDoc> {
    if operator.sum.qubits() > qubits {
        return Err(invalid(
            "simulate.observables",
            format!(
                "the observable {name:?} is declared on {} qubits and the circuit has {qubits}",
                operator.sum.qubits()
            ),
        ));
    }
    let mut total = Complex::ZERO;
    for (string, coefficient) in operator.sum.terms() {
        ctx.check_cancelled()?;
        let value = match state {
            // One contraction per string, summed as `tensornet::run` sums
            // them, with its cost added to the run's.
            State::Tensornet(circuit, options) => {
                let (value, spent) = tensornet::expectation(ctx, circuit, string, options)?;
                if let Some(cost) = cost.as_deref_mut() {
                    *cost = cost.combine(spent);
                }
                value.re
            }
            _ => state.expectation(ctx, qubits, string)?,
        };
        total += *coefficient * Complex::real(value);
    }
    Ok(ExpectationDoc {
        name: name.to_owned(),
        operator: operator.summary,
        value: total.re,
        imaginary: total.im,
    })
}

/// The qubits a shot reads: those named, checked, or every qubit in order.
fn sampled_qubits(named: Option<&Vec<usize>>, qubits: usize) -> Result<Vec<usize>> {
    let Some(named) = named else {
        return Ok((0..qubits).collect());
    };
    let mut seen = vec![false; qubits];
    for &qubit in named {
        if qubit >= qubits {
            return Err(invalid(
                "simulate.sample_qubits",
                format!("qubit {qubit} is outside a circuit of {qubits} qubits"),
            ));
        }
        if std::mem::replace(&mut seen[qubit], true) {
            return Err(invalid(
                "simulate.sample_qubits",
                format!("qubit {qubit} is named twice"),
            ));
        }
    }
    Ok(named.clone())
}

/// Run a resolved request whose register is sharded over its workers: the
/// statevector backend's data, to the bit, and the record of the shards.
fn sharded(
    ctx: &Ctx,
    circuit: &Circuit,
    request: &Simulate,
    observables: Vec<(&String, LoadedOperator)>,
) -> Result<(SimulateData, ShardedDoc)> {
    let qubits = circuit.qubits();
    for (name, operator) in &observables {
        if operator.sum.qubits() > qubits {
            return Err(invalid(
                "simulate.observables",
                format!(
                    "the observable {name:?} is declared on {} qubits and the circuit has \
                     {qubits}",
                    operator.sum.qubits()
                ),
            ));
        }
    }
    let session = crate::distributed::statevector_session(ctx, &request.workers)?;
    let options = statevector::Options {
        seed: Some(request.seed),
        ..statevector::Options::default()
    };
    let sharding = request.sharding.unwrap_or_default();
    let (mut simulator, out) =
        qemicore_dist::statevector::run_with(ctx, session, circuit, &options, sharding.shard())?;
    let mut expectations = Vec::with_capacity(observables.len());
    for (name, operator) in observables {
        // The sum of `expectation` below, term by term in the same order.
        let mut total = Complex::ZERO;
        for (string, coefficient) in operator.sum.terms() {
            ctx.check_cancelled()?;
            let value = simulator.expectation(ctx, string)?;
            total += *coefficient * Complex::real(value);
        }
        expectations.push(ExpectationDoc {
            name: name.clone(),
            operator: operator.summary,
            value: total.re,
            imaginary: total.im,
        });
    }
    let (classical_bits, classical_value) = spell(out.clbits.iter().copied());
    let data = SimulateData {
        requested: request.backend,
        backend: "statevector",
        reason: "asked for by name".to_owned(),
        qubits,
        clbits: circuit.clbits(),
        instructions: circuit.len(),
        seed: request.seed,
        classical_bits,
        classical_value,
        measurements: out.measurements,
        resets: out.resets,
        samples: None,
        expectations,
        truncation: None,
        logical: None,
        tensornet: None,
    };
    let record = ShardedDoc {
        library: "qemicore_dist::statevector::run_with",
        workers: request.workers.clone(),
        shards: out.shards,
        on_workers: out.on_workers,
        restarts: out.restarts,
        batches: out.traffic.batches,
        exchanges: out.traffic.exchanges,
        reductions: out.traffic.reductions,
        amplitudes_in: out.traffic.amplitudes_in,
        amplitudes_out: out.traffic.amplitudes_out,
        exchange: match sharding.exchange {
            crate::quantum::ShardExchange::Relay => "relay",
            crate::quantum::ShardExchange::Peer => "peer",
        },
        resumed: out.resumed,
        amplitudes_peer: out.traffic.amplitudes_peer,
        remaps: out.traffic.remaps,
        checkpoints: out.traffic.checkpoints,
        coordinator_bytes: out.traffic.coordinator_bytes(),
    };
    Ok((data, record))
}

/// Run a resolved simulate request: its data, and the record of the shards
/// when its register was sharded over workers.
pub(super) fn simulate(
    ctx: &Ctx,
    request: &Simulate,
) -> Result<(SimulateData, Option<ShardedDoc>)> {
    ctx.check_cancelled()?;
    let circuit = read_circuit(ctx, request.circuit.format, &request.circuit.text)?;
    let qubits = circuit.qubits();
    // Everything the request could have wrong is read before the circuit
    // runs: an observable that does not parse should not cost a simulation.
    let sampled = (request.shots > 0)
        .then(|| sampled_qubits(request.sample_qubits.as_ref(), qubits))
        .transpose()?;
    let observables = request
        .observables
        .iter()
        .map(|observable| Ok((&observable.name, load_operator(ctx, &observable.operator)?)))
        .collect::<Result<Vec<_>>>()?;
    if !request.workers.is_empty() {
        return sharded(ctx, &circuit, request, observables)
            .map(|(data, record)| (data, Some(record)));
    }

    let priced: Vec<(&str, &PauliSum)> = observables
        .iter()
        .map(|(name, operator)| (name.as_str(), &operator.sum))
        .collect();
    let mut run = execute(ctx, &circuit, request, &priced)?;
    let mut spent = tensornet::Cost::default();
    let expectations = observables
        .into_iter()
        .map(|(name, operator)| {
            expectation(ctx, &run.state, qubits, name, operator, Some(&mut spent))
        })
        .collect::<Result<Vec<_>>>()?;
    if let Some(doc) = run.tensornet.as_mut() {
        doc.cost = tensornet_cost(doc.cost).combine(spent).into();
    }
    let samples = sampled
        .map(|named| sample(ctx, &run.state, &named, request.shots, request.seed))
        .transpose()?;
    let (classical_bits, classical_value) = spell(run.clbits.iter().copied());
    let data = SimulateData {
        requested: request.backend,
        backend: run.state.name(),
        reason: run.reason,
        qubits,
        clbits: circuit.clbits(),
        instructions: circuit.len(),
        seed: request.seed,
        classical_bits,
        classical_value,
        measurements: run.measurements,
        resets: run.resets,
        samples,
        expectations,
        truncation: run.truncation,
        logical: run.logical,
        tensornet: run.tensornet,
    };
    Ok((data, None))
}

/// The library's cost from its document, to be combined with more.
fn tensornet_cost(doc: ContractionCostDoc) -> tensornet::Cost {
    tensornet::Cost {
        tensors: doc.tensors,
        steps: doc.steps,
        largest_rank: doc.largest_rank,
        multiply_adds: doc.multiply_adds,
        peak_bytes: doc.peak_bytes,
    }
}
