//! Logical-level, noiseless execution of a fault-tolerant program.
//!
//! A fault-tolerant quantum computer does not run arbitrary gates. It runs the
//! Clifford gates, which the code implements cheaply, and a small number of
//! non-Clifford gates — `T` and Toffoli — each of which consumes a distilled
//! magic state and dominates the cost. A *logical program* is a circuit over
//! exactly that gate set. This module does three things with one:
//!
//! 1. **Validates** that the circuit is a logical program, and lowers what
//!    can be lowered exactly: a rotation by a multiple of `π/4` is a product
//!    of `S`, `Z` and at most one `T`, and is rewritten as that. Any other
//!    rotation has to be *synthesised* into a Clifford+`T` word with an
//!    approximation error. That is a decision with a cost, so it is made only
//!    when the caller asks for it with an error bound
//!    ([`Options::synthesis`]); otherwise the rotation is refused by name.
//! 2. **Executes** the lowered program without noise and without encoding:
//!    each logical qubit is one simulated qubit and each logical gate acts
//!    perfectly. This is the level at which an algorithm's logic is checked.
//!    The error-correcting code underneath is simulated separately, as a
//!    noisy memory experiment (`crate::memory`), not beneath a logical
//!    program: lattice surgery and distillation are not simulated.
//! 3. **Reports the logical resources** the program used, counted on the
//!    lowered program: the numbers a resource estimate is built from.
//!
//! # Lowering rotations
//!
//! With `k = round(θ / (π/4))`, a rotation is accepted when
//! `|θ − k·π/4| ≤ angle_tolerance` and is then treated as exactly `k·π/4`;
//! the largest such deviation is reported as
//! [`ResourceTrace::largest_angle_snap`]. `Phase(kπ/4) = T^k` is written with
//! the fewest non-Clifford gates — `I, T, S, S·T, Z, Z·T, S†, T†` for
//! `k mod 8 = 0 … 7` — so it costs one `T` when `k` is odd and none
//! otherwise. `Rz(θ) = e^{−iθ/2}·Phase(θ)`, with the phase added to the
//! program's global phase; `Rx(θ) = H·Rz(θ)·H` and `Ry(θ) = S·Rx(θ)·S†`.
//!
//! A classically conditioned `Rx`, `Ry` or `Rz` is refused: its lowering
//! differs from the rotation by a phase that applies on the conditioned
//! branch only, which a circuit's single global phase cannot carry. A
//! conditioned `Phase` has no such phase and is lowered like any other.
//!
//! # Synthesising other rotations
//!
//! With [`Options::synthesis`] set, a rotation further than the tolerance
//! from every multiple of `π/4` is replaced by the word of
//! [`crate::synthesis`]: the fewest-`T` Clifford+`T` word within the
//! requested operator-norm error `ε` of `Rz(θ)` up to a global phase, found by
//! exhaustive search to a stated depth — or the whole lowering is refused,
//! naming the rotation and the closest error that depth reached. `Rx`, `Ry`
//! and `Phase` are conjugated or rephased into `Rz` as above, and the phase
//! that best aligns the word with the rotation is added to the program's
//! global phase, so the program's amplitudes approximate the original's.
//! Distinct angles are searched once per lowering. Every synthesised
//! rotation is listed with its `T` count and achieved error
//! ([`Lowered::synthesised`]); the trace carries their number and the sum of
//! their errors, which bounds the operator-norm distance between the lowered
//! program and the original (each replacement moves the product of unitaries
//! by at most its own error). A conditioned rotation of any kind, `Phase`
//! included, is refused here: the aligning phase would apply on one branch
//! only.
//!
//! # What is counted, and how
//!
//! Every count is of the lowered program, so a lowered `Ry` contributes its
//! `S†`, two `H` and `S` to the Clifford count.
//!
//! - **T count**: `T` and `T†` gates. Toffolis are counted separately and
//!   **not** converted into `T` gates: the conversion (four or seven `T` per
//!   Toffoli, or a dedicated factory) is a choice of the layer above.
//! - **Toffoli count**: `Ccx` and `Ccz` gates.
//! - **Logical depth**: `Circuit::depth` of the lowered program — the longest
//!   chain of instructions sharing a qubit, a conditioned gate also waiting
//!   for the measurement that wrote its bit.
//! - **T depth** and **Toffoli depth**: by greedy layering. Every qubit and
//!   classical bit carries a layer number, starting at zero; an instruction
//!   takes the largest layer among the qubits it touches and the bit that
//!   conditions it, adds one if it is itself a counted gate, and writes the
//!   result back to its qubits (and, for a measurement, to its bit). The depth
//!   is the largest layer reached. Clifford gates are free but carry the
//!   dependency. This is the depth of the circuit *as written*; no
//!   commutation or resynthesis is attempted.
//! - **Peak live qubits**: a qubit is live from the first instruction that
//!   touches it to the last, and a `Reset` ends one lifetime and begins the
//!   next, so an ancilla that is reset and reused is not counted as live in
//!   between. The peak is taken over instruction positions, in program order,
//!   not over a schedule.
//!
//! # Backends
//!
//! [`Backend::Auto`] runs on the statevector backend when the register fits
//! it and on the stabilizer backend when it does not and the program is
//! Clifford-only; a larger program with a `T` or a Toffoli is refused. The
//! choice depends on the circuit alone, never on the memory available, and
//! both backends read the same measurement stream, so the classical outcomes
//! do not depend on it.

use std::f64::consts::FRAC_PI_4;

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_qir::circuit::{Circuit, Gate, Instruction};

use std::collections::HashMap;

use crate::stabilizer::{self, Tableau};
use crate::statevector::{self, Statevector};
use crate::synthesis::{self, Synthesis};

/// How far, in radians, a rotation angle may be from a multiple of `π/4` and
/// still be taken as that multiple, when the caller does not choose.
pub const ANGLE_TOLERANCE: f64 = 1e-12;

/// Which simulator executes the program.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Backend {
    /// Statevector when the register fits it, otherwise stabilizer for a
    /// Clifford-only program.
    #[default]
    Auto,
    /// The dense statevector backend.
    Statevector,
    /// The stabilizer tableau; refuses a program with a `T` or a Toffoli.
    Stabilizer,
}

/// How a logical run is seeded, validated and executed.
#[derive(Debug, Clone, PartialEq)]
pub struct Options {
    /// Seed of the measurement stream; `None` takes `Ctx::seed`.
    pub seed: Option<u64>,
    /// The simulator to execute on.
    pub backend: Backend,
    /// Largest deviation, in radians, of a rotation angle from a multiple of
    /// `π/4` that is accepted.
    pub angle_tolerance: f64,
    /// Synthesise every other rotation into Clifford+`T` within this bound;
    /// `None` refuses such rotations.
    pub synthesis: Option<synthesis::Options>,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            seed: None,
            backend: Backend::Auto,
            angle_tolerance: ANGLE_TOLERANCE,
            synthesis: None,
        }
    }
}

/// The logical resources of a program, counted on its lowered form.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ResourceTrace {
    /// Size of the quantum register.
    pub qubits: usize,
    /// `T` and `T†` gates. Toffolis are not converted into these.
    pub t_count: usize,
    /// `Ccx` and `Ccz` gates.
    pub toffoli_count: usize,
    /// Clifford gates, including those a lowered rotation introduced.
    pub clifford_count: usize,
    /// `Measure` instructions.
    pub measurement_count: usize,
    /// `Reset` instructions.
    pub reset_count: usize,
    /// Gates conditioned on a classical bit.
    pub conditioned_count: usize,
    /// Longest chain of instructions sharing a qubit or a classical bit.
    pub logical_depth: usize,
    /// Layers of `T`/`T†` under greedy layering of the program as written.
    pub t_depth: usize,
    /// Layers of Toffoli gates under the same layering.
    pub toffoli_depth: usize,
    /// Most qubits live at one instruction position.
    pub peak_live_qubits: usize,
    /// Rotations that were rewritten into named gates.
    pub rotations_lowered: usize,
    /// Largest `|θ − k·π/4|`, in radians, among them.
    pub largest_angle_snap: f64,
    /// Rotations replaced by a synthesised Clifford+`T` word.
    pub rotations_synthesised: usize,
    /// Sum of their errors: a bound on the operator-norm distance, up to a
    /// global phase, between the lowered program and the original.
    pub synthesis_error_bound: f64,
}

/// The final state, on whichever backend held it.
#[derive(Debug, Clone)]
pub enum FinalState {
    /// All amplitudes.
    Statevector(Statevector),
    /// A stabilizer tableau.
    Stabilizer(Tableau),
}

/// What a logical run returns.
#[derive(Debug, Clone)]
pub struct Output {
    /// The lowered program that was executed: named gates only.
    pub program: Circuit,
    /// Its logical resources.
    pub trace: ResourceTrace,
    /// Every rotation that was synthesised, with its `T` count and error, in
    /// program order; empty without [`Options::synthesis`].
    pub synthesised: Vec<SynthesisedRotation>,
    /// The final state.
    pub state: FinalState,
    /// The classical register; a bit never written reads `false`.
    pub clbits: Vec<bool>,
}

/// A circuit lowered to named gates, and what the lowering did.
#[derive(Debug, Clone)]
pub struct Lowered {
    /// The logical program: Clifford gates, `T`, `T†`, `Ccx`, `Ccz`,
    /// measurements and resets.
    pub program: Circuit,
    /// Rotations that were rewritten.
    pub rotations_lowered: usize,
    /// Largest `|θ − k·π/4|`, in radians, among them.
    pub largest_angle_snap: f64,
    /// Every rotation that was synthesised, in program order.
    pub synthesised: Vec<SynthesisedRotation>,
}

/// One rotation replaced by a Clifford+`T` word.
#[derive(Debug, Clone, PartialEq)]
pub struct SynthesisedRotation {
    /// Position of the rotation among the input circuit's instructions.
    pub position: usize,
    /// The rotation.
    pub gate: Gate,
    /// `T` gates in its word.
    pub t_count: usize,
    /// `min_φ ‖R − e^{iφ}W‖` for the rotation `R` and its word `W`.
    pub error: f64,
}

/// The gates of `Phase(k·π/4) = T^k`, in application order, for `k mod 8`.
const fn phase_gates(k: u8) -> &'static [Gate] {
    match k % 8 {
        0 => &[],
        1 => &[Gate::T],
        2 => &[Gate::S],
        3 => &[Gate::S, Gate::T],
        4 => &[Gate::Z],
        5 => &[Gate::Z, Gate::T],
        6 => &[Gate::Sdg],
        _ => &[Gate::Tdg],
    }
}

/// `k` with `|θ − k·π/4| ≤ tolerance` and that deviation, or the deviation
/// from the nearest multiple when it is larger.
fn snap(theta: f64, tolerance: f64) -> std::result::Result<(i64, f64), f64> {
    let multiple = (theta / FRAC_PI_4).round();
    let deviation = (theta - multiple * FRAC_PI_4).abs();
    // The negated comparison also refuses a deviation that is not a number.
    if !(deviation <= tolerance && multiple.abs() < 9.0e15) {
        return Err(deviation);
    }
    #[allow(
        clippy::cast_possible_truncation,
        reason = "the multiple is an integer below 9e15 in magnitude"
    )]
    Ok((multiple as i64, deviation))
}

fn emit(
    program: &mut Circuit,
    condition: Option<usize>,
    gate: Gate,
    operands: &[usize],
) -> Result<()> {
    match condition {
        Some(c) => program.gate_if(c, gate, operands)?,
        None => program.gate(gate, operands)?,
    };
    Ok(())
}

/// The Clifford gates that turn `Rz` into `gate`: `Rx = H·Rz·H`,
/// `Ry = S·H·Rz·H·S†`, in application order before and after.
fn conjugation(gate: Gate) -> (&'static [Gate], &'static [Gate]) {
    match gate {
        Gate::Rx(_) => (&[Gate::H], &[Gate::H]),
        Gate::Ry(_) => (&[Gate::Sdg, Gate::H], &[Gate::H, Gate::S]),
        _ => (&[], &[]),
    }
}

/// Synthesis requests of one lowering, each distinct angle searched once.
struct Synthesiser<'a> {
    ctx: &'a Ctx,
    options: synthesis::Options,
    words: HashMap<u64, Synthesis>,
}

impl Synthesiser<'_> {
    fn word(&mut self, theta: f64) -> Result<&Synthesis> {
        let key = theta.to_bits();
        if !self.words.contains_key(&key) {
            let found = synthesis::run(self.ctx, theta, &self.options)?;
            self.words.insert(key, found);
        }
        self.words.get(&key).ok_or_else(|| QError::Internal {
            location: "qemicore_sim::logical::Synthesiser::word".into(),
            message: "a synthesised word was not kept".into(),
        })
    }
}

/// Rewrite every rotation by a multiple of `π/4` as named gates.
///
/// # Errors
/// [`QError::InvalidInput`] for a tolerance that is negative, not finite or
/// at least `π/8` (above which the nearest multiple is no longer unique);
/// [`QError::Unsupported`], naming the gate, for a rotation further than the
/// tolerance from every multiple of `π/4` and for a classically conditioned
/// `Rx`, `Ry` or `Rz`.
pub fn lower(circuit: &Circuit, angle_tolerance: f64) -> Result<Lowered> {
    lower_inner(circuit, angle_tolerance, None)
}

/// As [`lower`], and replace every other rotation by the Clifford+`T` word
/// [`synthesis::run`] finds within `synthesis.epsilon`.
///
/// # Errors
/// As [`lower`], except that an off-grid rotation is synthesised rather than
/// refused; and as [`synthesis::run`]: [`QError::InvalidInput`] for invalid
/// synthesis options, [`QError::Unsupported`] naming the closest error
/// reached when no word within the search depth meets `epsilon`,
/// [`QError::Cancelled`]. A classically conditioned rotation that would need
/// synthesis — `Phase` included — is refused as [`QError::Unsupported`].
pub fn lower_synthesising(
    ctx: &Ctx,
    circuit: &Circuit,
    angle_tolerance: f64,
    synthesis: &synthesis::Options,
) -> Result<Lowered> {
    synthesis.check()?;
    let synthesiser = Synthesiser {
        ctx,
        options: *synthesis,
        words: HashMap::new(),
    };
    lower_inner(circuit, angle_tolerance, Some(synthesiser))
}

/// As [`lower_synthesising`], and the logical resources of the lowered
/// program beside it: the trace [`resources_synthesising`] counts, from the
/// same lowering, so a caller that writes the program out and reports what it
/// costs synthesises every distinct angle once.
///
/// # Errors
/// As [`lower_synthesising`].
pub fn lower_synthesising_traced(
    ctx: &Ctx,
    circuit: &Circuit,
    angle_tolerance: f64,
    synthesis: &synthesis::Options,
) -> Result<(Lowered, ResourceTrace)> {
    let lowered = lower_synthesising(ctx, circuit, angle_tolerance, synthesis)?;
    let trace = trace_of(&lowered);
    Ok((lowered, trace))
}

fn conditioned_refusal(gate: Gate, why: &str) -> QError {
    QError::Unsupported {
        what: format!(
            "the classically conditioned rotation {} in a logical program",
            gate.name()
        ),
        hint: Some(format!(
            "its {why} differs from the rotation by a phase on the conditioned branch only, \
             which a circuit's global phase cannot carry; write the correction with p, s, t or \
             Pauli gates"
        )),
    }
}

fn lower_inner(
    circuit: &Circuit,
    angle_tolerance: f64,
    mut synthesiser: Option<Synthesiser<'_>>,
) -> Result<Lowered> {
    if !(0.0..FRAC_PI_4 / 2.0).contains(&angle_tolerance) {
        return Err(QError::InvalidInput {
            field: "logical.angle_tolerance".into(),
            message: format!("{angle_tolerance} is not in [0, π/8)"),
        });
    }
    let mut program = Circuit::new(circuit.qubits(), circuit.clbits())?;
    program.add_global_phase(circuit.global_phase())?;
    let (mut rotations_lowered, mut largest_angle_snap) = (0, 0.0_f64);
    let mut synthesised = Vec::new();
    for (position, instruction) in circuit.instructions().iter().enumerate() {
        match instruction {
            Instruction::Measure { qubit, clbit } => {
                program.measure(*qubit, *clbit)?;
            }
            Instruction::Reset { qubit } => {
                program.reset(*qubit)?;
            }
            Instruction::Gate {
                gate,
                qubits,
                condition,
            } => {
                let Some(theta) = gate.angle() else {
                    emit(&mut program, *condition, *gate, qubits)?;
                    continue;
                };
                let (before, after) = conjugation(*gate);
                let (k, deviation) = match snap(theta, angle_tolerance) {
                    Ok(snapped) => snapped,
                    Err(deviation) => {
                        let Some(synthesiser) = synthesiser.as_mut() else {
                            return Err(QError::Unsupported {
                                what: format!(
                                    "the rotation {}({theta}) in a logical program",
                                    gate.name()
                                ),
                                hint: Some(format!(
                                    "its angle is {deviation:e} rad from the nearest multiple \
                                     of π/4 and the tolerance is {angle_tolerance:e}; only \
                                     those multiples are in the Clifford+T gate set, and any \
                                     other angle must be synthesised into it first, at a \
                                     stated approximation error (logical::Options::synthesis)"
                                )),
                            });
                        };
                        if condition.is_some() {
                            return Err(conditioned_refusal(*gate, "synthesised word"));
                        }
                        let word = synthesiser.word(theta)?;
                        for &g in before.iter().chain(&word.gates).chain(after) {
                            program.gate(g, qubits)?;
                        }
                        // Rz(θ) ≈ e^{iφ}·W, and Phase(θ) = e^{iθ/2}·Rz(θ).
                        let phase = if matches!(gate, Gate::Phase(_)) {
                            word.global_phase + theta / 2.0
                        } else {
                            word.global_phase
                        };
                        program.add_global_phase(phase)?;
                        synthesised.push(SynthesisedRotation {
                            position,
                            gate: *gate,
                            t_count: word.t_count,
                            error: word.error,
                        });
                        continue;
                    }
                };
                let carries_phase = !matches!(gate, Gate::Phase(_));
                if carries_phase && condition.is_some() {
                    return Err(conditioned_refusal(*gate, "lowering to Clifford+T"));
                }
                let residue = u8::try_from(k.rem_euclid(8)).map_err(|_| QError::Internal {
                    location: "qemicore_sim::logical::lower".into(),
                    message: "a residue modulo eight does not fit a byte".into(),
                })?;
                for &g in before.iter().chain(phase_gates(residue)).chain(after) {
                    emit(&mut program, *condition, g, qubits)?;
                }
                if carries_phase {
                    // Rz(kπ/4) = e^{−ikπ/8} · Phase(kπ/4); only k mod 16 matters.
                    #[allow(
                        clippy::cast_precision_loss,
                        reason = "a residue modulo sixteen is exact in a double"
                    )]
                    let sixteenth = k.rem_euclid(16) as f64;
                    program.add_global_phase(-sixteenth * FRAC_PI_4 / 2.0)?;
                }
                rotations_lowered += 1;
                largest_angle_snap = largest_angle_snap.max(deviation);
            }
        }
    }
    Ok(Lowered {
        program,
        rotations_lowered,
        largest_angle_snap,
        synthesised,
    })
}

/// Layers of the gates `counted` selects, by the greedy rule in the module
/// documentation.
fn layered_depth(program: &Circuit, counted: impl Fn(Gate) -> bool) -> usize {
    let mut qubit_layer = vec![0usize; program.qubits()];
    let mut clbit_layer = vec![0usize; program.clbits()];
    let mut depth = 0;
    for instruction in program.instructions() {
        let mut layer = instruction
            .qubits()
            .iter()
            .map(|&q| qubit_layer[q])
            .max()
            .unwrap_or(0);
        match instruction {
            Instruction::Gate {
                gate, condition, ..
            } => {
                if let Some(c) = condition {
                    layer = layer.max(clbit_layer[*c]);
                }
                if counted(*gate) {
                    layer += 1;
                }
            }
            Instruction::Measure { clbit, .. } => {
                layer = layer.max(clbit_layer[*clbit]);
                clbit_layer[*clbit] = layer;
            }
            Instruction::Reset { .. } => {}
        }
        for &q in instruction.qubits() {
            qubit_layer[q] = layer;
        }
        depth = depth.max(layer);
    }
    depth
}

/// Most qubits live at one instruction position; a `Reset` ends a lifetime
/// and begins the next.
fn peak_live_qubits(program: &Circuit) -> usize {
    let steps = program.len();
    // change[i] is the net number of lifetimes that begin at position i,
    // less those that ended at position i − 1.
    let mut change = vec![0i64; steps + 1];
    // The open lifetime of each qubit: (first position, last position).
    let mut open: Vec<Option<(usize, usize)>> = vec![None; program.qubits()];
    let close = |span: Option<(usize, usize)>, change: &mut [i64]| {
        if let Some((first, last)) = span {
            change[first] += 1;
            change[last + 1] -= 1;
        }
    };
    for (position, instruction) in program.instructions().iter().enumerate() {
        let reset = matches!(instruction, Instruction::Reset { .. });
        for &q in instruction.qubits() {
            if reset {
                close(open[q].take(), &mut change);
            }
            open[q] = Some(match open[q] {
                Some((first, _)) => (first, position),
                None => (position, position),
            });
        }
    }
    for span in open {
        close(span, &mut change);
    }
    let (mut live, mut peak) = (0i64, 0i64);
    for delta in change {
        live += delta;
        peak = peak.max(live);
    }
    usize::try_from(peak).unwrap_or(0)
}

/// The logical resources of a circuit, without executing it.
///
/// # Errors
/// As [`lower`]: the circuit must be a logical program.
pub fn resources(circuit: &Circuit, angle_tolerance: f64) -> Result<ResourceTrace> {
    Ok(trace_of(&lower(circuit, angle_tolerance)?))
}

/// The logical resources of a circuit after synthesising its off-grid
/// rotations, without executing it.
///
/// # Errors
/// As [`lower_synthesising`].
pub fn resources_synthesising(
    ctx: &Ctx,
    circuit: &Circuit,
    angle_tolerance: f64,
    synthesis: &synthesis::Options,
) -> Result<ResourceTrace> {
    Ok(trace_of(&lower_synthesising(
        ctx,
        circuit,
        angle_tolerance,
        synthesis,
    )?))
}

fn trace_of(lowered: &Lowered) -> ResourceTrace {
    let program = &lowered.program;
    let is_t = |g: Gate| matches!(g, Gate::T | Gate::Tdg);
    let is_toffoli = |g: Gate| matches!(g, Gate::Ccx | Gate::Ccz);
    let (mut measurement_count, mut reset_count, mut conditioned_count) = (0, 0, 0);
    for instruction in program.instructions() {
        match instruction {
            Instruction::Measure { .. } => measurement_count += 1,
            Instruction::Reset { .. } => reset_count += 1,
            Instruction::Gate { condition, .. } => {
                conditioned_count += usize::from(condition.is_some());
            }
        }
    }
    ResourceTrace {
        qubits: program.qubits(),
        t_count: program.count(is_t),
        toffoli_count: program.count(is_toffoli),
        clifford_count: program.count(Gate::is_clifford),
        measurement_count,
        reset_count,
        conditioned_count,
        logical_depth: program.depth(),
        t_depth: layered_depth(program, is_t),
        toffoli_depth: layered_depth(program, is_toffoli),
        peak_live_qubits: peak_live_qubits(program),
        rotations_lowered: lowered.rotations_lowered,
        largest_angle_snap: lowered.largest_angle_snap,
        rotations_synthesised: lowered.synthesised.len(),
        synthesis_error_bound: lowered.synthesised.iter().fold(0.0, |acc, r| acc + r.error),
    }
}

/// Validate `circuit` as a logical program — synthesising its off-grid
/// rotations when [`Options::synthesis`] asks for it — execute it without
/// noise, and report the logical resources it used.
///
/// # Errors
/// As [`lower`], or [`lower_synthesising`] when synthesis is asked for, for a
/// circuit that is not a logical program;
/// [`QError::Unsupported`] when no backend can hold it — a register above the
/// statevector ceiling with a `T` or a Toffoli in the program, or the
/// stabilizer backend asked for such a program; and whatever the backend
/// refuses: [`QError::MemoryExceeded`], [`QError::Cancelled`],
/// [`QError::Numeric`].
pub fn run(ctx: &Ctx, circuit: &Circuit, options: &Options) -> Result<Output> {
    ctx.check_cancelled()?;
    let lowered = match &options.synthesis {
        Some(synthesis) => lower_synthesising(ctx, circuit, options.angle_tolerance, synthesis)?,
        None => lower(circuit, options.angle_tolerance)?,
    };
    let trace = trace_of(&lowered);
    let clifford_only = trace.t_count == 0 && trace.toffoli_count == 0;
    let fits_statevector = trace.qubits <= statevector::MAX_QUBITS;
    let backend = match options.backend {
        Backend::Auto if fits_statevector => Backend::Statevector,
        Backend::Auto if clifford_only => Backend::Stabilizer,
        Backend::Auto => {
            return Err(QError::Unsupported {
                what: format!(
                    "a logical program on {} qubits with {} T gates and {} Toffolis",
                    trace.qubits, trace.t_count, trace.toffoli_count
                ),
                hint: Some(format!(
                    "the statevector backend stops at {} qubits and the stabilizer backend \
                     simulates Clifford gates only; the resource trace of such a program is \
                     still available from qemicore_sim::logical::resources",
                    statevector::MAX_QUBITS
                )),
            });
        }
        chosen => chosen,
    };
    let synthesised = lowered.synthesised;
    let lowered_program = lowered.program;
    let (state, clbits) = if backend == Backend::Stabilizer {
        let options = stabilizer::Options { seed: options.seed };
        let out = stabilizer::run(ctx, &lowered_program, &options)?;
        (FinalState::Stabilizer(out.tableau), out.clbits)
    } else {
        let options = statevector::Options {
            seed: options.seed,
            ..statevector::Options::default()
        };
        let out = statevector::run(ctx, &lowered_program, &options)?;
        (FinalState::Statevector(out.state), out.clbits)
    };
    Ok(Output {
        program: lowered_program,
        trace,
        synthesised,
        state,
        clbits,
    })
}
