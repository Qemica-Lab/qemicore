//! The compile verb: a Hamiltonian and a construction become a circuit.
//!
//! The order of work is the order of the result: read the Hamiltonian, build
//! and lower the construction through its own entry point in `qemicore_qir`,
//! write the initial state in front of it when one was asked for, count,
//! optimize, count again, ask the logical simulator whether the circuit is a
//! fault-tolerant program — synthesising its off-grid rotations into
//! Clifford+`T` words first when `synthesis` asks for it — and write it in
//! the formats that were asked for.
//!
//! The structural counts are those of the construction's node, read from the
//! IR without lowering; the gate counts are of the whole circuit, initial
//! state included. They answer different questions and are not reconciled
//! here beyond what `qemicore_qir`'s own tests hold them to.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_interop::{qasm3, qir_llvm};
use qemicore_ops::PauliSum;
use qemicore_qir::block_encoding::{self, LcuBlockEncoding};
use qemicore_qir::circuit::Gate;
use qemicore_qir::optimize::{self, GateCounts};
use qemicore_qir::program::{Counts, Layout, Lowered, Node, Role, append_mapped};
use qemicore_qir::state_prep::{self, Prepare};
use qemicore_qir::trotter::{self, ProductFormula};
use qemicore_qir::walk::{self, QubitizationWalk};
use qemicore_qir::{Circuit, qpe};
use qemicore_sim::logical;
use serde::Serialize;

use super::prepare::{self, Fermion, StateDoc};
use super::simulate::ResourceTraceDoc;
use super::{
    CircuitFormat, Compile, Construction, InitialState, OperatorSummary, SelectionState,
    SystemState, Trotter, Unitary, invalid, load_operator,
};

/// One register of a circuit.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct RegisterDoc {
    /// `system`, `selection`, `control`, `phase` or `scratch` for a
    /// construction, then `preparation` for the ancillas of a prepared
    /// initial state; `system`, `index`, `flag`, `bond` and `scratch` for a
    /// preparation circuit on its own.
    pub role: &'static str,
    /// Its first qubit.
    pub start: usize,
    /// How many qubits it holds.
    pub len: usize,
}

/// The structural counts of the construction, from the IR.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct StructureDoc {
    /// Applications of PREPARE or its adjoint.
    pub prepare: u64,
    /// Applications of SELECT.
    pub select: u64,
    /// Reflections about the all-zero state of a selection register.
    pub reflection: u64,
    /// Pauli-string exponentials.
    pub pauli_rotation: u64,
    /// Fourier transforms.
    pub fourier: u64,
    /// Toffoli-class gates the stated lowering emits.
    pub toffoli: u64,
}

impl From<Counts> for StructureDoc {
    fn from(counts: Counts) -> Self {
        Self {
            prepare: counts.prepare,
            select: counts.select,
            reflection: counts.reflection,
            pauli_rotation: counts.pauli_rotation,
            fourier: counts.fourier,
            toffoli: counts.toffoli,
        }
    }
}

/// What a circuit costs, counted the way a Clifford+T estimate counts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct GateCountsDoc {
    /// All gates.
    pub gates: usize,
    /// `T` and `T†`.
    pub t: usize,
    /// `CCX` and `CCZ`.
    pub toffoli: usize,
    /// `CX`.
    pub cx: usize,
    /// All two-qubit gates, `CX` included.
    pub two_qubit: usize,
    /// Gates that are Clifford by construction.
    pub clifford: usize,
    /// `Rx`, `Ry`, `Rz` and `Phase` at arbitrary angles.
    pub rotations: usize,
    /// Circuit depth.
    pub depth: usize,
}

impl From<GateCounts> for GateCountsDoc {
    fn from(counts: GateCounts) -> Self {
        Self {
            gates: counts.gates,
            t: counts.t,
            toffoli: counts.toffoli,
            cx: counts.cx,
            two_qubit: counts.two_qubit,
            clifford: counts.clifford,
            rotations: counts.rotations,
            depth: counts.depth,
        }
    }
}

/// The state preparation written in front of the construction.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct PreparationDoc {
    /// `basis`, `amplitudes` or `prepared`.
    pub system: &'static str,
    /// Whether `PREPARE` was applied to the selection register.
    pub selection_prepared: bool,
    /// Gates the preparation added, before optimization.
    pub gates: usize,
    /// For a prepared state: the module that lowered it, `sum_of_slaters` or
    /// `mps_prep`.
    pub construction: Option<&'static str>,
    /// For a prepared state: the ancillas of its circuit, which are the
    /// `preparation` register and return to `|0⟩`.
    pub ancillas: Option<usize>,
    /// For a prepared state: the state, as the prepare verb reports it.
    pub state: Option<Box<StateDoc>>,
}

/// What the optimizer did.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct OptimizationDoc {
    /// Whether the pipeline ran.
    pub enabled: bool,
    /// Rounds it took.
    pub rounds: u32,
    /// Whether the last round returned the circuit it was given.
    pub converged: bool,
    /// Sum of the rotation angles, in radians, treated as zero; the optimized
    /// unitary is within half of it of the original in operator norm.
    pub discarded_angle: f64,
}

/// Whether the final circuit is a fault-tolerant program, and what it costs.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct LogicalDoc {
    /// The tolerance a rotation angle was held to a multiple of `π/4` within.
    pub angle_tolerance: f64,
    /// The logical resources, when the circuit is in the gate set.
    pub trace: Option<ResourceTraceDoc>,
    /// Why it is not, in the logical simulator's words.
    pub refusal: Option<QError>,
}

/// How the phase register of a phase estimation is read as an energy.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ReadoutDoc {
    /// Size of the phase register; qubit `j` of it is bit `j` of the integer
    /// `m` the formula is in.
    pub bits: usize,
    /// `walk` or `trotter`.
    pub unitary: &'static str,
    /// The energy as a function of `m`.
    pub formula: &'static str,
    /// The normalisation `λ` of the walk.
    pub lambda: Option<f64>,
    /// The evolution time of the product formula.
    pub time: Option<f64>,
    /// The largest change of the decoded energy between neighbouring `m`.
    pub energy_step: f64,
    /// What the readout does not include.
    pub note: &'static str,
}

/// The emitted step count of a product formula against the commutator bound
/// of Childs, Su, Tran, Wiebe and Zhu (2021),
/// `qemicore_resource::dynamics::steps_for`, over the terms in the canonical
/// order of the sum — the order the formula applies them in.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct TrotterBoundDoc {
    /// The library the bound is from.
    pub source: &'static str,
    /// Order of the formula emitted.
    pub order: u32,
    /// Evolution time of one application of the formula.
    pub time: f64,
    /// Steps emitted.
    pub steps: u32,
    /// `Σ_{γ<γ'} ‖[H_γ, H_γ']‖`, the first-order constant.
    pub first_commutator_sum: f64,
    /// The second-order constant (an upper bound by the triangle inequality).
    pub second_commutator_sum: f64,
    /// The operator-norm error the request asked the steps to guarantee.
    pub target_error: Option<f64>,
    /// Steps the bound needs for that error, at the emitted order.
    pub bound_steps: Option<u64>,
    /// The error the bound guarantees at the emitted steps:
    /// `t²·S₁/(2r)` at first order, `|t|³·S₂/r²` at second.
    pub implied_error: Option<f64>,
    /// `met` (a target the steps meet), `reported` (no target: the bound is
    /// stated, not enforced) or `no_bound` (an order the bound is not held
    /// for).
    pub verdict: &'static str,
    /// What the figures cover.
    pub note: &'static str,
}

/// The product formula run at the step count its commutator bound
/// licenses, against the exact evolution
/// (`qemicore_resource::trotter_check::run`; `compile.verify_trotter`).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct TrotterCheckDoc {
    /// The library.
    pub source: &'static str,
    /// `zero`, `basis` or `amplitudes`: the state the run starts from.
    pub initial_state: &'static str,
    /// Order of the formula.
    pub order: u32,
    /// Evolution time.
    pub time: f64,
    /// The operator-norm error checked against.
    pub target_error: f64,
    /// `request` (`construction.error`) or `implied` (the error the bound
    /// guarantees at the emitted steps).
    pub target_from: &'static str,
    /// Steps the compiled formula emitted.
    pub emitted_steps: u32,
    /// Steps the bound requires for the target, the count the check ran.
    pub bound_steps: u64,
    /// Exponentials of Pauli strings in the run circuit.
    pub exponentials: u64,
    /// Gates of the run circuit.
    pub gates: usize,
    /// `‖ψ_circuit − e^{−iHt}ψ‖` reached.
    pub state_error: f64,
    /// `‖U_circuit − e^{−iHt}‖`, on registers small enough to form it.
    pub operator_error: Option<f64>,
    /// Whether the achieved error is within the target.
    pub within_target: bool,
    /// Target over achieved: how loose the bound is here.
    pub looseness: f64,
    /// How the numbers were obtained, in the library's words.
    pub model: String,
}

/// The final circuit as text.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ExportsDoc {
    /// Which circuit was written: `optimized` or `lowered`.
    pub circuit: &'static str,
    /// The `OpenQASM` 3 text, when asked for.
    pub qasm3: Option<String>,
    /// The QIR text, when asked for and when the base profile can hold the
    /// circuit.
    pub qir: Option<String>,
    /// Why it cannot, in the QIR writer's words.
    pub qir_refusal: Option<QError>,
}

/// What a compile produced.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct CompileData {
    /// The construction, by name.
    pub construction: &'static str,
    /// What the Hamiltonian source held.
    pub hamiltonian: Option<OperatorSummary>,
    /// The normalisation `λ` of the block encoding — the one-norm of the real
    /// coefficients it encodes — for the constructions built on one.
    pub lambda: Option<f64>,
    /// Number of qubits.
    pub qubits: usize,
    /// Number of classical bits.
    pub clbits: usize,
    /// The registers, in qubit order.
    pub registers: Vec<RegisterDoc>,
    /// The structural counts of the construction's node.
    pub structure: StructureDoc,
    /// The state preparation written in front of it.
    pub preparation: Option<PreparationDoc>,
    /// Gate counts of the lowered circuit, preparation included.
    pub gates_before: GateCountsDoc,
    /// Gate counts of the final circuit.
    pub gates_after: GateCountsDoc,
    /// What the optimizer did.
    pub optimization: OptimizationDoc,
    /// The logical resource trace of the final circuit, or why it has none.
    pub logical: LogicalDoc,
    /// How to read the phase register, for a phase estimation.
    pub readout: Option<ReadoutDoc>,
    /// The emitted Trotter steps against the commutator bound, for a product
    /// formula or a phase estimation over one; absent otherwise.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub trotter_bound: Option<TrotterBoundDoc>,
    /// The formula run at the bound's step count against the exact
    /// evolution, when `verify_trotter` asked for it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub trotter_check: Option<TrotterCheckDoc>,
    /// The final circuit as text.
    pub exports: ExportsDoc,
}

pub(super) const fn role_name(role: Role) -> &'static str {
    match role {
        Role::System => "system",
        Role::Selection => "selection",
        Role::Control => "control",
        Role::Phase => "phase",
        Role::Scratch => "scratch",
    }
}

/// A lowered construction and what the result says about it beyond the
/// circuit.
struct Built {
    lowered: Lowered,
    lambda: Option<f64>,
    readout: Option<ReadoutDoc>,
    /// PREPARE of the block encoding, where the construction holds a walk.
    selection: Option<Prepare>,
}

fn formula_options(trotter: Trotter) -> trotter::Options {
    trotter::Options {
        order: trotter.order,
        steps: trotter.steps,
    }
}

const BOUND_SOURCE: &str = "qemicore_resource::dynamics::steps_for (Childs, Su, Tran, Wiebe \
    and Zhu 2021, commutator scaling), terms in the canonical order of the sum";

const BOUND_NOTE: &str = "operator-norm distance between one application of the emitted \
    formula and exp(-i H time), for every initial state; a phase estimation applies it up to \
    2^bits - 1 times and the errors of the powers add. Rotation synthesis and the optimizer's \
    angle tolerance are not in it";

/// The product formula a construction emits, if any.
fn formula_of(construction: &Construction) -> Option<Trotter> {
    match construction {
        Construction::Trotter(formula)
        | Construction::Qpe {
            over: Unitary::Trotter(formula),
            ..
        } => Some(*formula),
        _ => None,
    }
}

/// The emitted steps of a product formula against the commutator bound, and
/// a refusal when a stated target error needs more.
///
/// # Errors
/// [`QError::InvalidInput`] for a target outside `(0, 2)`, a target on an
/// order the bound is not held for, and steps below the bound's count for the
/// target, naming that count; the bound's own refusals.
fn trotter_bound(formula: Trotter, hamiltonian: &PauliSum) -> Result<TrotterBoundDoc> {
    use qemicore_resource::dynamics::{self, Order};
    let field = "compile.construction.error";
    if let Some(error) = formula.error
        && !(error.is_finite() && error > 0.0 && error < 2.0)
    {
        return Err(invalid(
            field,
            format!(
                "target error {error} must be in (0, 2): it is an operator-norm distance \
                 between unitaries"
            ),
        ));
    }
    let sums = dynamics::commutator_sums(hamiltonian)?;
    let order = match formula.order {
        1 => Some(Order::First),
        2 => Some(Order::Second),
        _ => None,
    };
    let time = formula.time.abs();
    let mut doc = TrotterBoundDoc {
        source: BOUND_SOURCE,
        order: formula.order,
        time: formula.time,
        steps: formula.steps,
        first_commutator_sum: sums.first,
        second_commutator_sum: sums.second,
        target_error: formula.error,
        bound_steps: None,
        implied_error: None,
        verdict: "no_bound",
        note: BOUND_NOTE,
    };
    let Some(order) = order else {
        if formula.error.is_some() {
            return Err(invalid(
                field,
                format!(
                    "a target error is checked against the commutator bound, which is held \
                     for orders 1 and 2; order {} has none here. Use order 2 or drop the \
                     target",
                    formula.order
                ),
            ));
        }
        return Ok(doc);
    };
    let r = f64::from(formula.steps.max(1));
    doc.implied_error = Some(match order {
        Order::First => time * time * sums.first / (2.0 * r),
        Order::Second => time.powi(3) * sums.second / (r * r),
    });
    let Some(error) = formula.error else {
        doc.verdict = "reported";
        return Ok(doc);
    };
    let needed = dynamics::steps_for(order, time, error, sums)?;
    doc.bound_steps = Some(needed);
    if u64::from(formula.steps) < needed {
        return Err(invalid(
            "compile.construction.steps",
            format!(
                "{} steps of the order-{} product formula over time {} guarantee an \
                 operator-norm error of {:.3e} by the commutator bound, above the target \
                 {error:e}; the bound needs {needed} steps. Set steps = {needed}, or loosen \
                 the target error",
                formula.steps,
                formula.order,
                formula.time,
                doc.implied_error.unwrap_or(f64::NAN),
            ),
        ));
    }
    doc.verdict = "met";
    Ok(doc)
}

/// The state a Trotter check starts from: `|0…0⟩`, or the system
/// register's basis or amplitude state.
fn check_state(
    state: Option<&InitialState>,
    qubits: usize,
) -> Result<(Vec<qemicore_ops::Complex>, &'static str)> {
    use qemicore_ops::Complex;
    let dimension = 1_usize << qubits;
    let mut psi = vec![Complex::ZERO; dimension];
    match state.map(|s| &s.system) {
        None => {
            psi[0] = Complex::ONE;
            Ok((psi, "zero"))
        }
        Some(SystemState::Basis(bits)) => {
            if bits.len() != qubits || !bits.bytes().all(|b| b == b'0' || b == b'1') {
                return Err(invalid(
                    "compile.initial_state.system.basis",
                    format!("{bits:?} is not one 0 or 1 for each of the {qubits} system qubits"),
                ));
            }
            let index = bits
                .bytes()
                .enumerate()
                .filter(|(_, b)| *b == b'1')
                .fold(0_usize, |acc, (j, _)| acc | 1 << j);
            psi[index] = Complex::ONE;
            Ok((psi, "basis"))
        }
        Some(SystemState::Amplitudes(amplitudes)) => {
            if amplitudes.len() != dimension {
                return Err(invalid(
                    "compile.initial_state.system.amplitudes",
                    format!(
                        "{} amplitudes for a system register of {qubits} qubits",
                        amplitudes.len()
                    ),
                ));
            }
            Ok((
                amplitudes.iter().map(|a| Complex::real(*a)).collect(),
                "amplitudes",
            ))
        }
        Some(SystemState::Prepared(_)) => Err(QError::Internal {
            location: "quantum::compile".into(),
            message: "a Trotter check with a prepared state passed the resolver".into(),
        }),
    }
}

/// Run the formula at the bound's step count for the request's target (or
/// the error its emitted steps imply) and measure it.
///
/// # Errors
/// What `qemicore_resource::trotter_check::run` refuses — a register above
/// its ceiling, a step count too long to run — and the state's refusals.
fn trotter_check(
    ctx: &Ctx,
    formula: Trotter,
    bound: &TrotterBoundDoc,
    hamiltonian: &PauliSum,
    state: Option<&InitialState>,
) -> Result<TrotterCheckDoc> {
    use qemicore_resource::dynamics::{Order, Settings};
    use qemicore_resource::trotter_check;
    let order = match formula.order {
        1 => Order::First,
        2 => Order::Second,
        other => {
            return Err(invalid(
                "compile.verify_trotter",
                format!("the bound is held for orders 1 and 2; order {other} has none"),
            ));
        }
    };
    let (target, from) = match (formula.error, bound.implied_error) {
        (Some(error), _) => (error, "request"),
        (None, Some(implied)) if implied.is_finite() && implied > 0.0 && implied < 2.0 => {
            (implied, "implied")
        }
        (None, implied) => {
            return Err(invalid(
                "compile.verify_trotter",
                format!(
                    "the error the bound implies at the emitted steps ({}) is not an \
                     operator-norm distance in (0, 2) to check against; give \
                     construction.error",
                    implied.map_or_else(|| "none".to_owned(), |e| format!("{e:e}"))
                ),
            ));
        }
    };
    let (psi, kind) = check_state(state, hamiltonian.qubits())?;
    let check = trotter_check::run(
        ctx,
        hamiltonian,
        &psi,
        Settings {
            time: formula.time,
            error: target,
            order,
        },
    )?;
    Ok(TrotterCheckDoc {
        source: "qemicore_resource::trotter_check::run",
        initial_state: kind,
        order: formula.order,
        time: formula.time,
        target_error: target,
        target_from: from,
        emitted_steps: formula.steps,
        bound_steps: check.steps,
        exponentials: check.exponentials,
        gates: check.gates,
        state_error: check.state_error,
        operator_error: check.operator_error,
        within_target: check.within_target,
        looseness: check.looseness,
        model: check.model,
    })
}

/// `2π / 2^bits`: the phase one step of the readout integer stands for.
fn phase_step(bits: usize) -> f64 {
    std::f64::consts::TAU * 0.5_f64.powi(i32::try_from(bits).unwrap_or(i32::MAX))
}

fn build(ctx: &Ctx, construction: &Construction, hamiltonian: Option<&PauliSum>) -> Result<Built> {
    let operator = || {
        hamiltonian.ok_or_else(|| QError::Internal {
            location: "quantum::compile".into(),
            message: "a construction over a Hamiltonian was dispatched without one".into(),
        })
    };
    let plain = |lowered| Built {
        lowered,
        lambda: None,
        readout: None,
        selection: None,
    };
    Ok(match construction {
        Construction::StatePrep { amplitudes } => plain(state_prep::run(ctx, amplitudes)?),
        Construction::Trotter(formula) => plain(trotter::run(
            ctx,
            operator()?,
            formula.time,
            formula_options(*formula),
        )?),
        Construction::BlockEncoding {} => {
            let encoding = LcuBlockEncoding::new(operator()?)?;
            Built {
                lambda: Some(encoding.normalisation()),
                ..plain(block_encoding::run(ctx, operator()?)?)
            }
        }
        Construction::Walk {} => {
            let encoding = LcuBlockEncoding::new(operator()?)?;
            Built {
                lambda: Some(encoding.normalisation()),
                selection: Some(encoding.prepare().clone()),
                ..plain(walk::run(ctx, operator()?)?)
            }
        }
        Construction::Qpe {
            bits,
            measure,
            over,
        } => {
            let options = qpe::Options {
                bits: *bits,
                measure: *measure,
            };
            match over {
                Unitary::Walk {} => {
                    let encoding = LcuBlockEncoding::new(operator()?)?;
                    let lambda = encoding.normalisation();
                    let selection = encoding.prepare().clone();
                    let node = Node::Walk(Box::new(QubitizationWalk::new(encoding)));
                    Built {
                        lowered: qpe::run(ctx, &node, options)?,
                        lambda: Some(lambda),
                        readout: Some(ReadoutDoc {
                            bits: *bits,
                            unitary: "walk",
                            formula: "energy = lambda * cos(2*pi*m / 2^bits); m and 2^bits - m \
                                      are the two eigenphases of one energy",
                            lambda: Some(lambda),
                            time: None,
                            energy_step: lambda * phase_step(*bits),
                            note: "exact in the Hamiltonian: the walk carries no Trotter \
                                   error. The readout of a state that is not an eigenstate is \
                                   distributed over its eigenstates",
                        }),
                        selection: Some(selection),
                    }
                }
                Unitary::Trotter(formula) => {
                    let node = Node::ProductFormula(ProductFormula::new(
                        operator()?,
                        formula.time,
                        formula_options(*formula),
                    )?);
                    Built {
                        lowered: qpe::run(ctx, &node, options)?,
                        lambda: None,
                        readout: Some(ReadoutDoc {
                            bits: *bits,
                            unitary: "trotter",
                            formula: "energy = -2*pi*s / (time * 2^bits), with s = m for \
                                      m < 2^(bits-1) and s = m - 2^bits otherwise",
                            lambda: None,
                            time: Some(formula.time),
                            energy_step: if formula.time == 0.0 {
                                f64::INFINITY
                            } else {
                                phase_step(*bits) / formula.time.abs()
                            },
                            note: "an energy outside (-pi/|time|, pi/|time|] aliases into it, \
                                   and the product formula's own error is in the phase read",
                        }),
                        selection: None,
                    }
                }
            }
        }
    })
}

/// A prepared state, lowered, ready to be written in front of a construction.
struct Prepared {
    circuit: Circuit,
    construction: &'static str,
    state: StateDoc,
}

/// Build and lower the state a specification names, for a system register of
/// `width` qubits.
fn prepared(
    ctx: &Ctx,
    fermion: Option<&Fermion>,
    spec: &prepare::StateSpec,
    width: usize,
) -> Result<Prepared> {
    let fermion = fermion.ok_or_else(|| QError::Internal {
        location: "quantum::compile".into(),
        message: "a state specification was resolved without its fermionic Hamiltonian".into(),
    })?;
    if fermion.doc.qubits != width {
        return Err(invalid(
            "compile.initial_state.system.prepared",
            format!(
                "the state is prepared on the {} spin orbitals of the dump and the system \
                 register of the construction has {width} qubits",
                fermion.doc.qubits
            ),
        ));
    }
    let built = prepare::build_state(ctx, fermion, spec, None)?;
    let lowering = prepare::lower(ctx, &built.held)?;
    Ok(Prepared {
        circuit: lowering.circuit,
        construction: lowering.doc.construction,
        state: built.doc,
    })
}

/// Write the initial state on a fresh register and the construction after it.
///
/// A prepared state brings ancillas of its own: they are appended behind the
/// construction's registers and named in the third value.
fn prepend(
    ctx: &Ctx,
    built: &Built,
    state: &InitialState,
    fermion: Option<&Fermion>,
) -> Result<(Circuit, PreparationDoc, Option<RegisterDoc>)> {
    let layout: &Layout = &built.lowered.layout;
    let system = layout.qubits_of(Role::System);
    let lowered = &built.lowered.circuit;
    let prepared = match &state.system {
        SystemState::Prepared(spec) => Some(prepared(ctx, fermion, spec, system.len())?),
        SystemState::Basis(_) | SystemState::Amplitudes(_) => None,
    };
    let ancillas = prepared.as_ref().map(|p| p.circuit.qubits() - system.len());
    let mut circuit = Circuit::new(lowered.qubits() + ancillas.unwrap_or(0), lowered.clbits())?;
    let kind = match &state.system {
        SystemState::Basis(bits) => {
            if bits.len() != system.len() || !bits.bytes().all(|b| b == b'0' || b == b'1') {
                return Err(invalid(
                    "compile.initial_state.system.basis",
                    format!(
                        "{bits:?} is not one 0 or 1 for each of the {} system qubits",
                        system.len()
                    ),
                ));
            }
            for (&qubit, bit) in system.iter().zip(bits.bytes()) {
                if bit == b'1' {
                    circuit.gate(Gate::X, &[qubit])?;
                }
            }
            "basis"
        }
        SystemState::Amplitudes(amplitudes) => {
            let prepare = Prepare::new(amplitudes)?;
            if prepare.qubits() != system.len() {
                return Err(invalid(
                    "compile.initial_state.system.amplitudes",
                    format!(
                        "{} amplitudes describe {} qubits and the system register has {}",
                        amplitudes.len(),
                        prepare.qubits(),
                        system.len()
                    ),
                ));
            }
            prepare.emit(ctx, &mut circuit, &system, false)?;
            "amplitudes"
        }
        SystemState::Prepared(_) => {
            if let Some(prepared) = &prepared {
                // System qubit `j` of the preparation is spin orbital `j`, the
                // `j`-th qubit of the construction's system register; its
                // ancillas follow the construction's last qubit.
                let map: Vec<usize> = system
                    .iter()
                    .copied()
                    .chain(lowered.qubits()..circuit.qubits())
                    .collect();
                append_mapped(&mut circuit, &prepared.circuit, &map)?;
            }
            "prepared"
        }
    };
    let selection_prepared = state.selection == Some(SelectionState::Prepare);
    if selection_prepared {
        let prepare = built.selection.as_ref().ok_or_else(|| QError::Internal {
            location: "quantum::compile".into(),
            message: "a selection preparation was resolved for a construction with no walk".into(),
        })?;
        prepare.emit(ctx, &mut circuit, &layout.qubits_of(Role::Selection), false)?;
    }
    let gates = circuit.len();
    circuit.append(lowered)?;
    let register = ancillas.filter(|&len| len > 0).map(|len| RegisterDoc {
        role: "preparation",
        start: lowered.qubits(),
        len,
    });
    let (construction, state) = prepared.map_or((None, None), |p| {
        (Some(p.construction), Some(Box::new(p.state)))
    });
    Ok((
        circuit,
        PreparationDoc {
            system: kind,
            selection_prepared,
            gates,
            construction,
            ancillas,
            state,
        },
        register,
    ))
}

/// The circuit after the pipeline the request asks for, its counts, and what
/// the pipeline did; the circuit as it was when optimization is off.
fn optimized(
    ctx: &Ctx,
    lowered: Circuit,
    before: GateCounts,
    request: &Compile,
) -> Result<(Circuit, GateCounts, OptimizationDoc)> {
    if !request.optimize.enabled {
        let doc = OptimizationDoc {
            enabled: false,
            rounds: 0,
            converged: true,
            discarded_angle: 0.0,
        };
        return Ok((lowered, before, doc));
    }
    let optimized = optimize::run(
        ctx,
        &lowered,
        optimize::Options {
            angle_tolerance: request.optimize.angle_tolerance,
            max_rounds: request.optimize.max_rounds,
            resynthesize: request.optimize.resynthesize,
        },
    )?;
    let doc = OptimizationDoc {
        enabled: true,
        rounds: optimized.rounds,
        converged: optimized.converged,
        discarded_angle: optimized.discarded_angle,
    };
    Ok((optimized.circuit, optimized.after, doc))
}

/// A circuit in the formats named. A format that cannot hold it leaves its
/// writer's refusal in place of the text. `which` says which circuit it is.
pub(super) fn exported(
    ctx: &Ctx,
    circuit: &Circuit,
    formats: &[CircuitFormat],
    version: qir_llvm::Version,
    which: &'static str,
) -> Result<ExportsDoc> {
    let mut exports = ExportsDoc {
        circuit: which,
        qasm3: None,
        qir: None,
        qir_refusal: None,
    };
    for format in formats {
        ctx.check_cancelled()?;
        match format {
            CircuitFormat::Qasm3 => exports.qasm3 = Some(qasm3::export(circuit)),
            CircuitFormat::Qir => match qir_llvm::export_version(circuit, version) {
                Ok(text) => exports.qir = Some(text),
                Err(refusal) => exports.qir_refusal = Some(refusal),
            },
        }
    }
    Ok(exports)
}

/// Run a resolved compile request.
///
/// The second value is the refusal of an export that was asked for: the data
/// is complete without it, and the request has still failed.
#[allow(
    clippy::too_many_lines,
    reason = "the order of work is the order of the result, read top to bottom"
)]
pub(super) fn compile(ctx: &Ctx, request: &Compile) -> Result<(CompileData, Option<QError>)> {
    ctx.check_cancelled()?;
    // A prepared initial state reads the same dump as the construction: it
    // is parsed once, into the integrals both are built from.
    let specified = request
        .initial_state
        .as_ref()
        .is_some_and(|state| matches!(state.system, SystemState::Prepared(_)));
    let (hamiltonian, fermion) = match &request.hamiltonian {
        Some(source) if specified => {
            let fermion = prepare::load_fermion(ctx, source)?;
            (Some(prepare::qubit_operator(&fermion)?), Some(fermion))
        }
        Some(source) => (Some(load_operator(ctx, source)?), None),
        None => (None, None),
    };
    // Checked before the circuit is built: a step count the request's own
    // target refuses is not worth lowering.
    let trotter_bound = match (formula_of(&request.construction), hamiltonian.as_ref()) {
        (Some(formula), Some(h)) => Some(trotter_bound(formula, &h.sum)?),
        _ => None,
    };
    let checked = match (
        request.verify_trotter,
        &request.construction,
        trotter_bound.as_ref(),
        hamiltonian.as_ref(),
    ) {
        (true, Construction::Trotter(formula), Some(bound), Some(h)) => Some(trotter_check(
            &ctx.child("trotter_check"),
            *formula,
            bound,
            &h.sum,
            request.initial_state.as_ref(),
        )?),
        _ => None,
    };
    let mut built = build(
        ctx,
        &request.construction,
        hamiltonian.as_ref().map(|h| &h.sum),
    )?;
    // The construction's circuit is handed on, not copied: what is read of
    // `built` after this is its layout, counts and readout. (A copy of it
    // was held to the end of the request: a quarter of the 3.6 GB a phase
    // estimation of six million gates took.)
    let (preparation, extra, prepended) = match &request.initial_state {
        Some(state) => {
            let (circuit, doc, extra) = prepend(ctx, &built, state, fermion.as_ref())?;
            (Some(doc), extra, Some(circuit))
        }
        None => (None, None, None),
    };
    let emptied = Circuit::new(
        built.lowered.circuit.qubits(),
        built.lowered.circuit.clbits(),
    )?;
    let constructed = std::mem::replace(&mut built.lowered.circuit, emptied);
    let lowered = prepended.unwrap_or(constructed);
    ctx.check_cancelled()?;

    let gates_before = optimize::gate_counts(&lowered);
    let (circuit, gates_after, optimization) = optimized(ctx, lowered, gates_before, request)?;
    ctx.check_cancelled()?;

    let traced = match request.synthesis {
        // The off-grid rotations synthesised, and the trace counted on the
        // same lowering: the library's one call for both.
        Some(asked) => {
            let options = qemicore_sim::synthesis::Options {
                epsilon: asked.epsilon,
                max_t_count: asked
                    .max_t_count
                    .unwrap_or(qemicore_sim::synthesis::DEFAULT_MAX_T_COUNT),
            };
            logical::lower_synthesising_traced(ctx, &circuit, logical::ANGLE_TOLERANCE, &options)
                .map(|(lowered, trace)| ResourceTraceDoc::synthesised(trace, &lowered.synthesised))
        }
        None => logical::resources(&circuit, logical::ANGLE_TOLERANCE).map(Into::into),
    };
    let logical = match traced {
        Ok(trace) => LogicalDoc {
            angle_tolerance: logical::ANGLE_TOLERANCE,
            trace: Some(trace),
            refusal: None,
        },
        // Cancellation is the caller's, never a property of the circuit.
        Err(error @ QError::Cancelled { .. }) => return Err(error),
        Err(refusal) => LogicalDoc {
            angle_tolerance: logical::ANGLE_TOLERANCE,
            trace: None,
            refusal: Some(refusal),
        },
    };
    let which = if request.optimize.enabled {
        "optimized"
    } else {
        "lowered"
    };
    let exports = exported(
        ctx,
        &circuit,
        &request.export,
        super::qir_version(request.qir_version),
        which,
    )?;
    let failure = exports.qir_refusal.clone();

    let layout = &built.lowered.layout;
    let data = CompileData {
        construction: request.construction.name(),
        hamiltonian: hamiltonian.map(|h| h.summary),
        lambda: built.lambda,
        qubits: circuit.qubits(),
        clbits: circuit.clbits(),
        registers: layout
            .registers()
            .iter()
            .map(|register| RegisterDoc {
                role: role_name(register.role),
                start: register.start,
                len: register.len,
            })
            .chain(extra)
            .collect(),
        structure: built.lowered.counts.into(),
        preparation,
        gates_before: gates_before.into(),
        gates_after: gates_after.into(),
        optimization,
        logical,
        readout: built.readout,
        trotter_bound,
        trotter_check: checked,
        exports,
    };
    Ok((data, failure))
}
