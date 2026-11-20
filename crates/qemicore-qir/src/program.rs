//! The program level of the IR: nodes that are objects, not gate lists.
//!
//! A [`Node`] is a state preparation, a SELECT, a block encoding, a walk
//! operator, a product formula, a Fourier transform, a multiply controlled
//! gate, a phase estimation over another node — or a controlled version, a
//! power or the adjoint of one. A node answers three questions without being
//! lowered: which registers it acts on ([`Node::layout`]), what it means
//! ([`Node::meaning`], stated precisely enough to be checked against the
//! operator algebra of `qemicore_ops`) and what it is made of
//! ([`Node::counts`]). [`Node::lower`] then turns it into a
//! [`Circuit`] over the logical gate set.
//!
//! # Registers
//!
//! Every node lays its qubits out in the same order, so that composing two of
//! them is a relabelling and never a search:
//!
//! ```text
//! [ system | selection | control | phase | scratch ]
//! ```
//!
//! The system register comes first and starts at qubit zero, which is the
//! convention of `qemicore_ops`: a Pauli sum on `n` qubits and the node that
//! encodes it agree about qubits `0..n` with no relabelling. The *body* of a
//! node is its system and selection registers together. A controlled node
//! places its one control directly after the body; scratch qubits come last
//! because their number is the only thing that changes with the control.
//!
//! Scratch qubits are **clean**: every lowering here takes them in `|0⟩` and
//! returns them to `|0⟩` exactly, so a node's unitary is defined on the
//! subspace where its scratch register is zero and the statement of what a
//! node means is always about that subspace.
//!
//! # Control
//!
//! A node is controlled natively where a native route exists — only the `Rz`
//! of a Pauli exponential, only the SELECT and the reflection of a walk
//! operator — and otherwise gate by gate through [`crate::control`]. One
//! level of control is supported; a doubly controlled node is refused, not
//! approximated. The global phase of a node becomes a relative phase the
//! moment it is controlled, so every lowering tracks it exactly and the
//! controlled form carries it as a phase gate on the control.

use std::ops::Range;

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_ops::{PauliString, PauliSum};

use crate::block_encoding::LcuBlockEncoding;
use crate::circuit::{Circuit, Instruction};
use crate::control;
use crate::fourier::Fourier;
use crate::multi_control::{Kind, MultiControlled};
use crate::pauli_rotation::PauliRotation;
use crate::qpe::PhaseEstimation;
use crate::select::Select;
use crate::state_prep::Prepare;
use crate::trotter::ProductFormula;
use crate::walk::QubitizationWalk;

/// Most instructions a lowering will emit.
///
/// About 1.3 GiB of circuit. A node whose lowering would pass it is refused
/// with the count named; [`Node::counts`] still describes it.
pub const MAX_GATES: usize = 1 << 24;

/// Bytes one instruction is charged at when a lowering is admitted against the
/// memory budget: the instruction and the operand list it owns.
pub const INSTRUCTION_BYTES: u64 = (size_of::<Instruction>() + 3 * size_of::<usize>()) as u64;

/// What a register is for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    /// The qubits the encoded operator, or the prepared state, lives on.
    System,
    /// The index register of a linear combination of unitaries.
    Selection,
    /// The single control of a controlled node.
    Control,
    /// The readout register of a phase estimation.
    Phase,
    /// Clean ancillas, taken and returned in `|0⟩`.
    Scratch,
}

/// A contiguous run of qubits with one role.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Register {
    /// What the register is for.
    pub role: Role,
    /// Its first qubit.
    pub start: usize,
    /// How many qubits it holds.
    pub len: usize,
}

/// The registers of a node, in the fixed order the module documentation gives.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Layout {
    registers: Vec<Register>,
    qubits: usize,
}

impl Layout {
    /// Lay the five registers out in order, leaving out the empty ones.
    #[must_use]
    pub fn new(
        system: usize,
        selection: usize,
        controlled: bool,
        phase: usize,
        scratch: usize,
    ) -> Self {
        let parts = [
            (Role::System, system),
            (Role::Selection, selection),
            (Role::Control, usize::from(controlled)),
            (Role::Phase, phase),
            (Role::Scratch, scratch),
        ];
        let mut registers = Vec::new();
        let mut start = 0;
        for (role, len) in parts {
            if len > 0 {
                registers.push(Register { role, start, len });
            }
            start += len;
        }
        Self {
            registers,
            qubits: start,
        }
    }

    /// Total number of qubits.
    #[must_use]
    pub const fn qubits(&self) -> usize {
        self.qubits
    }

    /// The non-empty registers, in order.
    #[must_use]
    pub fn registers(&self) -> &[Register] {
        &self.registers
    }

    /// The qubits of one role; an empty range when the node has none.
    #[must_use]
    pub fn range(&self, role: Role) -> Range<usize> {
        self.registers
            .iter()
            .find(|r| r.role == role)
            .map_or(self.qubits..self.qubits, |r| r.start..r.start + r.len)
    }

    /// The qubits of one role, as a list.
    #[must_use]
    pub fn qubits_of(&self, role: Role) -> Vec<usize> {
        self.range(role).collect()
    }

    /// Width of the body: the system and selection registers together.
    #[must_use]
    pub fn body(&self) -> usize {
        self.range(Role::System).len() + self.range(Role::Selection).len()
    }

    /// The control qubit of a controlled node.
    #[must_use]
    pub fn control(&self) -> Option<usize> {
        let range = self.range(Role::Control);
        (!range.is_empty()).then_some(range.start)
    }
}

/// What a node is made of, counted from its structure and not from a circuit.
///
/// The call counts are applications of the named sub-object, an adjoint
/// counting as one. `toffoli` is the number of Toffoli-class gates (`ccx` and
/// `ccz`) the stated lowering emits; it is a closed form or a walk over the
/// node's tree, and the tests hold it equal to the count in the lowered
/// circuit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Counts {
    /// Applications of PREPARE or its adjoint.
    pub prepare: u64,
    /// Applications of SELECT.
    pub select: u64,
    /// Reflections about the all-zero state of a selection register.
    pub reflection: u64,
    /// Pauli-string exponentials.
    pub pauli_rotation: u64,
    /// Fourier transforms, forward or inverse.
    pub fourier: u64,
    /// Toffoli-class gates in the lowered circuit.
    pub toffoli: u64,
}

fn overflow() -> QError {
    QError::Unsupported {
        what: "a structural count above 2^64".into(),
        hint: None,
    }
}

impl Counts {
    /// The counts of two nodes in sequence.
    ///
    /// # Errors
    /// [`QError::Unsupported`] when a count leaves `u64`.
    pub fn plus(self, other: Self) -> Result<Self> {
        let add = |a: u64, b: u64| a.checked_add(b).ok_or_else(overflow);
        Ok(Self {
            prepare: add(self.prepare, other.prepare)?,
            select: add(self.select, other.select)?,
            reflection: add(self.reflection, other.reflection)?,
            pauli_rotation: add(self.pauli_rotation, other.pauli_rotation)?,
            fourier: add(self.fourier, other.fourier)?,
            toffoli: add(self.toffoli, other.toffoli)?,
        })
    }

    /// The counts of a node repeated `times` times.
    ///
    /// # Errors
    /// [`QError::Unsupported`] when a count leaves `u64`.
    pub fn times(self, times: u64) -> Result<Self> {
        let mul = |a: u64| a.checked_mul(times).ok_or_else(overflow);
        Ok(Self {
            prepare: mul(self.prepare)?,
            select: mul(self.select)?,
            reflection: mul(self.reflection)?,
            pauli_rotation: mul(self.pauli_rotation)?,
            fourier: mul(self.fourier)?,
            toffoli: mul(self.toffoli)?,
        })
    }
}

/// What a node is, stated so that it can be checked.
///
/// Each variant is a claim about the unitary a node lowers to, on the
/// subspace where its scratch register is `|0⟩`. The integration tests check
/// every one against matrices built through `qemicore_ops`.
#[derive(Debug, Clone, PartialEq)]
pub enum Meaning {
    /// The unitary of the gates it holds, and nothing more is claimed.
    Gates,
    /// Exactly `exp(-i·angle·P)`.
    Exponential {
        /// The Pauli string `P`.
        string: PauliString,
        /// The angle.
        angle: f64,
    },
    /// A product formula for `exp(-i·H·time)`: exact when the terms of `H`
    /// commute, and otherwise in error by `O(time·(time/steps)^order)`.
    Evolution {
        /// The Hamiltonian `H`.
        hamiltonian: PauliSum,
        /// The evolution time.
        time: f64,
        /// The order of the formula.
        order: u32,
        /// The number of steps the time is divided into.
        steps: u32,
    },
    /// Maps `|0…0⟩` to `Σ_l a_l |l⟩`.
    State {
        /// The amplitudes `a_l`, index `l` read least significant bit first.
        amplitudes: Vec<f64>,
    },
    /// `Σ_l |l⟩⟨l| ⊗ s_l P_l`, the identity on indices past the last term.
    Select {
        /// The strings `P_l` with their signs `s_l = ±1`.
        terms: Vec<(PauliString, f64)>,
    },
    /// `(⟨0|⊗1) U (|0⟩⊗1) = H/λ` on the selection register.
    BlockEncodes {
        /// The operator `H`.
        operator: PauliSum,
        /// The normalisation `λ`.
        normalisation: f64,
    },
    /// The qubitization walk operator of `H`: for every eigenvalue `E_k` it
    /// has the eigenphases `±arccos(E_k/λ)`.
    Walk {
        /// The operator `H`.
        operator: PauliSum,
        /// The normalisation `λ`.
        normalisation: f64,
    },
    /// `|x⟩ → 2^{-t/2} Σ_y e^{±2πi·xy/2^t} |y⟩`, minus for the inverse.
    Fourier {
        /// The register size `t`.
        bits: usize,
        /// Whether it is the inverse transform.
        inverse: bool,
    },
    /// `X` or `Z` on the last system qubit when all the others are `|1⟩`.
    MultiControlled {
        /// The number of controls.
        controls: usize,
        /// The controlled Pauli.
        kind: Kind,
    },
    /// The inner unitary applied when the control qubit is `|1⟩`.
    Controlled(Box<Self>),
    /// The inner unitary applied the stated number of times.
    Power(Box<Self>, u32),
    /// The inverse of the inner unitary.
    Adjoint(Box<Self>),
    /// Textbook phase estimation: on an eigenvector of the inner unitary with
    /// eigenvalue `e^{2πiφ}` the phase register, read least significant bit
    /// first, holds `2^bits·φ` when that is an integer.
    PhaseEstimate {
        /// What is estimated.
        of: Box<Self>,
        /// Size of the phase register.
        bits: usize,
    },
}

/// A node of the high-level program.
#[derive(Debug, Clone, PartialEq)]
pub enum Node {
    /// A logical circuit, taken as given.
    Gates(Circuit),
    /// `exp(-iθP)` for one Pauli string.
    PauliRotation(PauliRotation),
    /// A Trotter–Suzuki product formula.
    ProductFormula(ProductFormula),
    /// A real-amplitude state preparation.
    Prepare(Prepare),
    /// SELECT over signed Pauli strings.
    Select(Select),
    /// The LCU block encoding `PREPARE†·SELECT·PREPARE`.
    BlockEncoding(Box<LcuBlockEncoding>),
    /// The qubitization walk operator of a block encoding.
    Walk(Box<QubitizationWalk>),
    /// The quantum Fourier transform or its inverse.
    Fourier(Fourier),
    /// A multiply controlled `X` or `Z`.
    MultiControlled(MultiControlled),
    /// The inner node, controlled on one further qubit.
    Controlled(Box<Self>),
    /// The inner node applied a number of times.
    Power(Box<Self>, u32),
    /// The inverse of the inner node.
    Adjoint(Box<Self>),
    /// Phase estimation over the inner node.
    PhaseEstimation(Box<PhaseEstimation>),
}

/// A node together with its lowering.
#[derive(Debug, Clone, PartialEq)]
pub struct Lowered {
    /// The logical circuit.
    pub circuit: Circuit,
    /// Where each register of the node sits in the circuit.
    pub layout: Layout,
    /// The structural counts of the node.
    pub counts: Counts,
}

fn refuse_nested(controlled: bool, what: &str) -> Result<()> {
    if controlled {
        return Err(QError::Unsupported {
            what: format!("a controlled {what}"),
            hint: Some(
                "one level of control is lowered; lower the inner node and control the \
                 circuit with qemicore_qir::control::controlled"
                    .into(),
            ),
        });
    }
    Ok(())
}

impl Node {
    /// The registers of the node.
    ///
    /// # Errors
    /// [`QError::Unsupported`] for a doubly controlled node or a controlled
    /// phase estimation.
    pub fn layout(&self) -> Result<Layout> {
        self.shape(false)
    }

    /// The structural counts of the node, without lowering it.
    ///
    /// # Errors
    /// As [`Node::layout`], and when a count leaves `u64`.
    pub fn counts(&self) -> Result<Counts> {
        self.tally(false)
    }

    /// Lower the node to a logical circuit on the qubits of [`Node::layout`].
    ///
    /// # Errors
    /// As [`Node::layout`]; [`QError::Unsupported`] when the circuit would pass
    /// [`MAX_GATES`] or a circuit that is not unitary must be inverted or
    /// controlled; [`QError::MemoryExceeded`]; [`QError::Cancelled`].
    pub fn lower(&self, ctx: &Ctx) -> Result<Circuit> {
        self.build(ctx, false)
    }

    /// The node's layout, counts and circuit together.
    ///
    /// # Errors
    /// As [`Node::lower`].
    pub fn lowered(&self, ctx: &Ctx) -> Result<Lowered> {
        Ok(Lowered {
            layout: self.layout()?,
            counts: self.counts()?,
            circuit: self.lower(ctx)?,
        })
    }

    /// What the node means.
    #[must_use]
    pub fn meaning(&self) -> Meaning {
        match self {
            Self::Gates(_) => Meaning::Gates,
            Self::PauliRotation(n) => Meaning::Exponential {
                string: n.string(),
                angle: n.angle(),
            },
            Self::ProductFormula(n) => Meaning::Evolution {
                hamiltonian: n.hamiltonian().clone(),
                time: n.time(),
                order: n.options().order,
                steps: n.options().steps,
            },
            Self::Prepare(n) => Meaning::State {
                amplitudes: n.amplitudes().to_vec(),
            },
            Self::Select(n) => Meaning::Select {
                terms: n
                    .terms()
                    .iter()
                    .map(|&(string, negative)| (string, if negative { -1.0 } else { 1.0 }))
                    .collect(),
            },
            Self::BlockEncoding(n) => Meaning::BlockEncodes {
                operator: n.operator().clone(),
                normalisation: n.normalisation(),
            },
            Self::Walk(n) => Meaning::Walk {
                operator: n.encoding().operator().clone(),
                normalisation: n.encoding().normalisation(),
            },
            Self::Fourier(n) => Meaning::Fourier {
                bits: n.bits(),
                inverse: n.inverse(),
            },
            Self::MultiControlled(n) => Meaning::MultiControlled {
                controls: n.controls(),
                kind: n.kind(),
            },
            Self::Controlled(inner) => Meaning::Controlled(Box::new(inner.meaning())),
            Self::Power(inner, times) => Meaning::Power(Box::new(inner.meaning()), *times),
            Self::Adjoint(inner) => Meaning::Adjoint(Box::new(inner.meaning())),
            Self::PhaseEstimation(n) => Meaning::PhaseEstimate {
                of: Box::new(n.unitary().meaning()),
                bits: n.bits(),
            },
        }
    }

    pub(crate) fn shape(&self, controlled: bool) -> Result<Layout> {
        Ok(match self {
            Self::Gates(c) => control::layout(c, controlled),
            Self::PauliRotation(n) => n.layout(controlled),
            Self::ProductFormula(n) => n.layout(controlled),
            Self::Prepare(n) => n.layout(controlled),
            Self::Select(n) => n.layout(controlled),
            Self::BlockEncoding(n) => n.layout(controlled),
            Self::Walk(n) => n.layout(controlled),
            Self::Fourier(n) => n.layout(controlled),
            Self::MultiControlled(n) => n.layout(controlled),
            Self::Controlled(inner) => {
                refuse_nested(controlled, "controlled node")?;
                inner.shape(true)?
            }
            Self::Power(inner, _) | Self::Adjoint(inner) => inner.shape(controlled)?,
            Self::PhaseEstimation(n) => {
                refuse_nested(controlled, "phase estimation")?;
                n.layout()?
            }
        })
    }

    pub(crate) fn tally(&self, controlled: bool) -> Result<Counts> {
        Ok(match self {
            Self::Gates(c) => Counts {
                toffoli: control::toffolis(c, controlled),
                ..Counts::default()
            },
            Self::PauliRotation(n) => n.counts(),
            Self::ProductFormula(n) => n.counts()?,
            Self::Prepare(n) => n.counts(controlled),
            Self::Select(n) => n.counts(controlled),
            Self::BlockEncoding(n) => n.counts(controlled),
            Self::Walk(n) => n.counts(controlled),
            Self::Fourier(n) => n.counts(controlled),
            Self::MultiControlled(n) => n.counts(controlled),
            Self::Controlled(inner) => {
                refuse_nested(controlled, "controlled node")?;
                inner.tally(true)?
            }
            Self::Power(inner, times) => inner.tally(controlled)?.times(u64::from(*times))?,
            Self::Adjoint(inner) => inner.tally(controlled)?,
            Self::PhaseEstimation(n) => {
                refuse_nested(controlled, "phase estimation")?;
                n.counts()?
            }
        })
    }

    pub(crate) fn build(&self, ctx: &Ctx, controlled: bool) -> Result<Circuit> {
        ctx.check_cancelled()?;
        match self {
            Self::Gates(c) => {
                if controlled {
                    control::controlled(ctx, c)
                } else {
                    Ok(c.clone())
                }
            }
            Self::PauliRotation(n) => n.lower(controlled),
            Self::ProductFormula(n) => n.lower(ctx, controlled),
            Self::Prepare(n) => n.lower(ctx, controlled),
            Self::Select(n) => n.lower(ctx, controlled),
            Self::BlockEncoding(n) => n.lower(ctx, controlled),
            Self::Walk(n) => n.lower(ctx, controlled),
            Self::Fourier(n) => n.lower(ctx, controlled),
            Self::MultiControlled(n) => n.lower(controlled),
            Self::Controlled(inner) => {
                refuse_nested(controlled, "controlled node")?;
                inner.build(ctx, true)
            }
            Self::Power(inner, times) => {
                let once = inner.build(ctx, controlled)?;
                repeat(ctx, &once, *times)
            }
            Self::Adjoint(inner) => inner.build(ctx, controlled)?.adjoint(),
            Self::PhaseEstimation(n) => {
                refuse_nested(controlled, "phase estimation")?;
                n.lower(ctx)
            }
        }
    }
}

/// Refuse a lowering of `gates` instructions that passes [`MAX_GATES`] or the
/// memory budget of `ctx`, and honour a cancellation.
///
/// # Errors
/// [`QError::Unsupported`], [`QError::MemoryExceeded`] or [`QError::Cancelled`].
pub fn admit(ctx: &Ctx, gates: u64) -> Result<()> {
    ctx.check_cancelled()?;
    if gates > MAX_GATES as u64 {
        return Err(QError::Unsupported {
            what: format!("a lowered circuit of {gates} instructions"),
            hint: Some(format!(
                "lowering stops at {MAX_GATES} instructions; Node::counts describes the \
                 program without lowering it"
            )),
        });
    }
    ctx.memory().check(gates.saturating_mul(INSTRUCTION_BYTES))
}

/// `circuit` applied `times` times in sequence.
///
/// # Errors
/// As [`admit`], for the repeated circuit.
pub fn repeat(ctx: &Ctx, circuit: &Circuit, times: u32) -> Result<Circuit> {
    admit(ctx, (circuit.len() as u64).saturating_mul(u64::from(times)))?;
    let mut out = Circuit::new(circuit.qubits(), circuit.clbits())?;
    for _ in 0..times {
        ctx.check_cancelled()?;
        out.append(circuit)?;
    }
    Ok(out)
}

/// Append `source` to `target`, sending qubit `j` of `source` to `map[j]`.
///
/// Classical bits keep their indices, and the global phase is carried over.
///
/// # Errors
/// [`QError::InvalidInput`] when `map` does not name one distinct qubit of
/// `target` for every qubit of `source`.
pub fn append_mapped(target: &mut Circuit, source: &Circuit, map: &[usize]) -> Result<()> {
    let mut seen = map.to_vec();
    seen.sort_unstable();
    let distinct = seen.windows(2).all(|w| w[0] != w[1]);
    let inside = seen.last().is_none_or(|&q| q < target.qubits());
    if map.len() != source.qubits() || !distinct || !inside {
        return Err(QError::InvalidInput {
            field: "program.map".into(),
            message: format!(
                "a map of {} entries does not place {} qubits distinctly in a register of {}",
                map.len(),
                source.qubits(),
                target.qubits()
            ),
        });
    }
    let mut mapped = Vec::with_capacity(3);
    for instruction in source.instructions() {
        match instruction {
            Instruction::Gate {
                gate,
                qubits,
                condition,
            } => {
                mapped.clear();
                mapped.extend(qubits.iter().map(|&q| map[q]));
                match condition {
                    None => target.gate(*gate, &mapped)?,
                    Some(clbit) => target.gate_if(*clbit, *gate, &mapped)?,
                };
            }
            Instruction::Measure { qubit, clbit } => {
                target.measure(map[*qubit], *clbit)?;
            }
            Instruction::Reset { qubit } => {
                target.reset(map[*qubit])?;
            }
        }
    }
    target.add_global_phase(source.global_phase())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::circuit::Gate;

    #[test]
    fn registers_are_laid_out_in_the_documented_order() {
        let layout = Layout::new(3, 2, true, 0, 4);
        assert_eq!(layout.qubits(), 10);
        assert_eq!(layout.range(Role::System), 0..3);
        assert_eq!(layout.range(Role::Selection), 3..5);
        assert_eq!(layout.control(), Some(5));
        assert!(layout.range(Role::Phase).is_empty());
        assert_eq!(layout.qubits_of(Role::Scratch), vec![6, 7, 8, 9]);
        assert_eq!(layout.body(), 5);
        assert_eq!(layout.registers().len(), 4);
        assert_eq!(Layout::new(2, 0, false, 0, 0).control(), None);
    }

    #[test]
    fn counts_add_and_scale_and_refuse_to_wrap() {
        let a = Counts {
            prepare: 2,
            select: 1,
            toffoli: 7,
            ..Counts::default()
        };
        let twice = a.times(2).unwrap();
        assert_eq!(twice, a.plus(a).unwrap());
        assert_eq!(twice.toffoli, 14);
        assert!(a.times(u64::MAX).is_err());
        let full = Counts {
            fourier: u64::MAX,
            ..Counts::default()
        };
        assert!(full.plus(full).is_err());
    }

    #[test]
    fn a_mapped_append_relabels_and_refuses_a_bad_map() {
        let mut source = Circuit::new(2, 1).unwrap();
        source.gate(Gate::Cx, &[0, 1]).unwrap();
        source.measure(1, 0).unwrap();
        source.add_global_phase(0.5).unwrap();
        let mut target = Circuit::new(4, 1).unwrap();
        append_mapped(&mut target, &source, &[3, 1]).unwrap();
        assert_eq!(target.instructions()[0].qubits(), &[3, 1]);
        assert_eq!(target.instructions()[1].qubits(), &[1]);
        assert!((target.global_phase() - 0.5).abs() < 1e-15);
        assert!(append_mapped(&mut target, &source, &[1, 1]).is_err());
        assert!(append_mapped(&mut target, &source, &[0, 4]).is_err());
        assert!(append_mapped(&mut target, &source, &[0]).is_err());
    }

    #[test]
    fn a_lowering_past_the_gate_ceiling_or_the_budget_is_refused() {
        let ctx = Ctx::new();
        assert!(admit(&ctx, MAX_GATES as u64).is_ok());
        assert!(matches!(
            admit(&ctx, MAX_GATES as u64 + 1),
            Err(QError::Unsupported { .. })
        ));
        let small = Ctx::new().with_memory_limit(1024);
        assert!(matches!(
            admit(&small, 1000),
            Err(QError::MemoryExceeded { .. })
        ));
        ctx.cancel_token().cancel();
        assert!(matches!(admit(&ctx, 1), Err(QError::Cancelled { .. })));
    }
}
