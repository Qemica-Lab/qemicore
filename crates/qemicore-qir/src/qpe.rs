//! Textbook quantum phase estimation over a node.
//!
//! # The circuit
//!
//! With a phase register of `t` qubits, qubit `j` its bit `j`:
//!
//! ```text
//! H on every phase qubit
//! controlled-U^{2^j} from phase qubit j, for j = 0 … t-1
//! inverse Fourier transform on the phase register
//! (measure phase qubit j into classical bit j)
//! ```
//!
//! For an eigenvector `U|ψ⟩ = e^{2πiφ}|ψ⟩` the controlled powers leave the
//! phase register in `2^{-t/2} Σ_y e^{2πi·φy}|y⟩`, which is `QFT|2^t·φ⟩` when
//! `2^t·φ` is an integer; the inverse transform of [`crate::fourier`] then
//! leaves exactly that integer, reduced mod `2^t`. When it is not an integer
//! the readout is distributed about it in the usual way (Nielsen and Chuang,
//! Sec. 5.2) — that distribution is a property of the algorithm and is not
//! reshaped here.
//!
//! The unitary is any node that can be controlled: a qubitization walk, whose
//! eigenphases are `±arccos(E/λ)`; a product formula, whose eigenphases are
//! `-E·t` up to its Trotter error; a circuit. `U^{2^j}` is `2^j` repetitions
//! of the controlled node, so the circuit holds `2^t - 1` of them. No
//! shortcut is taken for a node whose power is cheaper than its repetition.
//!
//! # Why the phase of U matters here
//!
//! A controlled-`U` is `|0⟩⟨0|⊗1 + |1⟩⟨1|⊗U`: a global phase of `U` is a
//! phase kicked back onto the control. Every node therefore lowers its
//! controlled form with the phase carried exactly — the `π` of the walk's
//! reflection, the `-c·t` of a Hamiltonian's identity term — and the readout
//! is the eigenphase of the operator the node means, not of that operator up
//! to a phase.
//!
//! # Registers
//!
//! The body of the unitary comes first, then the phase register, then the
//! scratch qubits the controlled unitary takes. The system register must be
//! prepared in the state of interest by whatever precedes this circuit; phase
//! estimation does not prepare it.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};

use crate::circuit::{Circuit, Gate};
use crate::fourier::{Fourier, MAX_BITS};
use crate::program::{Counts, Layout, Lowered, Node, Role, admit, append_mapped};

/// Phase estimation over one node.
#[derive(Debug, Clone, PartialEq)]
pub struct PhaseEstimation {
    unitary: Node,
    bits: usize,
    measure: bool,
}

/// What to estimate with, and whether to read it out.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Options {
    /// Size of the phase register: the phase is read to `bits` binary digits.
    pub bits: usize,
    /// Whether to end with a measurement of the phase register.
    pub measure: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            bits: 8,
            measure: true,
        }
    }
}

impl PhaseEstimation {
    /// Phase estimation of `unitary` to `options.bits` binary digits.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for an empty phase register;
    /// [`QError::Unsupported`] above [`MAX_BITS`] phase qubits, or for a node
    /// that cannot be controlled — a controlled node, or another phase
    /// estimation.
    pub fn new(unitary: Node, options: Options) -> Result<Self> {
        if options.bits == 0 {
            return Err(QError::InvalidInput {
                field: "qpe.bits".into(),
                message: "a phase estimation reads at least one bit".into(),
            });
        }
        if options.bits > MAX_BITS {
            return Err(QError::Unsupported {
                what: format!("a phase register of {} qubits", options.bits),
                hint: Some(format!(
                    "the exact Fourier transform stops at {MAX_BITS} qubits"
                )),
            });
        }
        unitary.shape(true)?;
        Ok(Self {
            unitary,
            bits: options.bits,
            measure: options.measure,
        })
    }

    /// The node whose eigenphase is estimated.
    #[must_use]
    pub const fn unitary(&self) -> &Node {
        &self.unitary
    }

    /// Size of the phase register.
    #[must_use]
    pub const fn bits(&self) -> usize {
        self.bits
    }

    /// Applications of the controlled unitary: `2^bits - 1`.
    #[must_use]
    pub const fn calls(&self) -> u64 {
        (1u64 << self.bits) - 1
    }

    /// The registers: the body of the unitary, the phase register, and the
    /// scratch qubits of the controlled unitary.
    ///
    /// # Errors
    /// As [`Node::layout`] for the controlled unitary.
    pub fn layout(&self) -> Result<Layout> {
        let inner = self.unitary.shape(true)?;
        Ok(Layout::new(
            inner.range(Role::System).len(),
            inner.range(Role::Selection).len(),
            false,
            self.bits,
            inner.range(Role::Scratch).len(),
        ))
    }

    /// The structural counts: `2^bits - 1` controlled unitaries and one
    /// inverse Fourier transform. Available for registers far past what can
    /// be lowered.
    ///
    /// # Errors
    /// [`QError::Unsupported`] when a count leaves `u64`.
    pub fn counts(&self) -> Result<Counts> {
        self.unitary.tally(true)?.times(self.calls())?.plus(Counts {
            fourier: 1,
            ..Counts::default()
        })
    }

    /// Lower to a circuit on the qubits of [`Self::layout`], with one
    /// classical bit per phase qubit when the phase register is measured.
    ///
    /// # Errors
    /// [`QError::Unsupported`] when the circuit would pass the gate ceiling
    /// or the unitary is not one unitary; [`QError::MemoryExceeded`];
    /// [`QError::Cancelled`].
    pub fn lower(&self, ctx: &Ctx) -> Result<Circuit> {
        let layout = self.layout()?;
        let phase = layout.qubits_of(Role::Phase);
        let scratch = layout.qubits_of(Role::Scratch);
        let body = layout.body();
        let controlled = self.unitary.build(ctx, true)?;
        admit(ctx, (controlled.len() as u64).saturating_mul(self.calls()))?;

        let clbits = if self.measure { self.bits } else { 0 };
        let mut circuit = Circuit::new(layout.qubits(), clbits)?;
        for &q in &phase {
            circuit.gate(Gate::H, &[q])?;
        }
        // The controlled unitary sits on [body | control | scratch]; here its
        // control is one phase qubit and its scratch follows the register.
        let mut map: Vec<usize> = (0..body).collect();
        map.push(phase[0]);
        map.extend(&scratch);
        for (j, &control) in phase.iter().enumerate() {
            map[body] = control;
            for _ in 0..1u64 << j {
                ctx.check_cancelled()?;
                append_mapped(&mut circuit, &controlled, &map)?;
            }
        }
        Fourier::new(self.bits, true)?.emit(ctx, &mut circuit, &phase)?;
        if self.measure {
            for (j, &q) in phase.iter().enumerate() {
                circuit.measure(q, j)?;
            }
        }
        Ok(circuit)
    }
}

/// Build and lower phase estimation of `unitary`.
///
/// # Errors
/// As [`PhaseEstimation::new`] and [`PhaseEstimation::lower`].
pub fn run(ctx: &Ctx, unitary: &Node, options: Options) -> Result<Lowered> {
    let estimation = PhaseEstimation::new(unitary.clone(), options)?;
    Ok(Lowered {
        layout: estimation.layout()?,
        counts: estimation.counts()?,
        circuit: estimation.lower(ctx)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::circuit::Instruction;
    use crate::pauli_rotation::PauliRotation;
    use qemicore_ops::{Pauli, PauliString};

    fn rotation() -> Node {
        Node::PauliRotation(PauliRotation::new(1, PauliString::single(0, Pauli::Z), 0.3).unwrap())
    }

    #[test]
    fn the_circuit_has_the_textbook_shape() {
        let ctx = Ctx::new();
        let options = Options {
            bits: 3,
            measure: true,
        };
        let lowered = run(&ctx, &rotation(), options).unwrap();
        assert_eq!(lowered.layout.range(Role::System), 0..1);
        assert_eq!(lowered.layout.range(Role::Phase), 1..4);
        assert_eq!(lowered.circuit.clbits(), 3);
        assert_eq!(lowered.counts.pauli_rotation, 7);
        assert_eq!(lowered.counts.fourier, 1);
        // Seven controlled rotations, each with one Rz pair on the system.
        assert_eq!(lowered.circuit.count(|g| matches!(g, Gate::Rz(_))), 2 * 7);
        let measured: Vec<(usize, usize)> = lowered
            .circuit
            .instructions()
            .iter()
            .filter_map(|i| match i {
                Instruction::Measure { qubit, clbit } => Some((*qubit, *clbit)),
                _ => None,
            })
            .collect();
        assert_eq!(measured, vec![(1, 0), (2, 1), (3, 2)]);
        let unmeasured = run(
            &ctx,
            &rotation(),
            Options {
                bits: 3,
                measure: false,
            },
        )
        .unwrap();
        assert!(unmeasured.circuit.is_unitary());
    }

    #[test]
    fn structure_is_counted_far_past_what_can_be_lowered() {
        let options = Options {
            bits: 40,
            measure: true,
        };
        let estimation = PhaseEstimation::new(rotation(), options).unwrap();
        assert_eq!(estimation.calls(), (1u64 << 40) - 1);
        assert_eq!(
            estimation.counts().unwrap().pauli_rotation,
            (1u64 << 40) - 1
        );
        assert!(matches!(
            estimation.lower(&Ctx::new()),
            Err(QError::Unsupported { .. })
        ));
    }

    #[test]
    fn malformed_estimations_are_refused() {
        let ctx = Ctx::new();
        let bits = |bits| Options {
            bits,
            measure: false,
        };
        assert!(matches!(
            run(&ctx, &rotation(), bits(0)),
            Err(QError::InvalidInput { .. })
        ));
        assert!(matches!(
            run(&ctx, &rotation(), bits(MAX_BITS + 1)),
            Err(QError::Unsupported { .. })
        ));
        // A node that is already controlled cannot be controlled again.
        let nested = Node::Controlled(Box::new(rotation()));
        assert!(matches!(
            run(&ctx, &nested, bits(2)),
            Err(QError::Unsupported { .. })
        ));
        let inner = PhaseEstimation::new(rotation(), bits(2)).unwrap();
        let estimate_of_estimate = Node::PhaseEstimation(Box::new(inner));
        assert!(matches!(
            run(&ctx, &estimate_of_estimate, bits(2)),
            Err(QError::Unsupported { .. })
        ));
        let small = Ctx::new().with_memory_limit(2048);
        assert!(matches!(
            run(&small, &rotation(), bits(8)),
            Err(QError::MemoryExceeded { .. })
        ));
        ctx.cancel_token().cancel();
        assert!(matches!(
            run(&ctx, &rotation(), bits(2)),
            Err(QError::Cancelled { .. })
        ));
    }
}
