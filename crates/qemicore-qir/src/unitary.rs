//! The dense meaning of a circuit: its action on a state vector and its matrix.
//!
//! This is the reference the lowerings and the passes are checked against, and
//! nothing else. It is the plainest possible reading of the gate set — one
//! loop over amplitudes per gate, no reordering, no fusion — so that an
//! agreement between a lowered circuit and the operator algebra of
//! `qemicore_ops` is an agreement between two independent computations. The
//! simulators in `qemicore-sim` sit above this crate and are the tools for
//! anything larger; this module stops at [`MAX_STATE_QUBITS`] for a state and
//! [`MAX_MATRIX_QUBITS`] for a matrix and says so.
//!
//! Basis-state index bit `j` is qubit `j`, as everywhere in the workspace. The
//! global phase of the circuit is applied, so two circuits compare as
//! operators and not up to a phase.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_ops::Complex;
use qemicore_tensor::dense::Matrix;

use crate::circuit::{Circuit, Gate, Instruction};

/// Largest register [`apply`] will act on: `2^20` amplitudes, 16 MiB.
pub const MAX_STATE_QUBITS: usize = 20;

/// Largest register [`matrix`] will build: `2^10 × 2^10` complex entries,
/// 16 MiB, at a cost of `4^10` amplitude updates per gate.
pub const MAX_MATRIX_QUBITS: usize = 10;

/// Instructions between two cancellation checks.
const CHECK_EVERY: usize = 256;

fn refuse_non_unitary(circuit: &Circuit) -> Result<()> {
    if circuit.is_unitary() {
        return Ok(());
    }
    Err(QError::Unsupported {
        what: "the unitary of a circuit with measurement, reset or classical control".into(),
        hint: Some("a circuit that is not one unitary needs a simulator from qemicore-sim".into()),
    })
}

/// A gate as a one-qubit matrix applied to its last operand under the
/// controls before it; `None` for the swap, which is not of that form.
fn controlled_form(gate: Gate) -> Option<[Complex; 4]> {
    match gate {
        Gate::Cx | Gate::Ccx => Gate::X.matrix(),
        Gate::Cy => Gate::Y.matrix(),
        Gate::Cz | Gate::Ccz => Gate::Z.matrix(),
        Gate::Swap => None,
        other => other.matrix(),
    }
}

fn apply_gate(gate: Gate, qubits: &[usize], state: &mut [Complex]) {
    let Some(m) = controlled_form(gate) else {
        let (a, b) = (1usize << qubits[0], 1usize << qubits[1]);
        for i in 0..state.len() {
            if i & a != 0 && i & b == 0 {
                state.swap(i, i ^ a ^ b);
            }
        }
        return;
    };
    let (controls, target) = qubits.split_at(qubits.len() - 1);
    let mask = controls.iter().fold(0usize, |acc, &q| acc | (1 << q));
    let bit = 1usize << target[0];
    for i in 0..state.len() {
        if i & bit == 0 && i & mask == mask {
            let (lo, hi) = (state[i], state[i | bit]);
            state[i] = m[0] * lo + m[1] * hi;
            state[i | bit] = m[2] * lo + m[3] * hi;
        }
    }
}

/// Apply a unitary circuit to a state vector in place.
///
/// # Errors
/// [`QError::Unsupported`] above [`MAX_STATE_QUBITS`] or for a circuit that is
/// not one unitary; [`QError::InvalidInput`] when the vector does not have
/// `2^qubits` amplitudes; [`QError::Cancelled`].
pub fn apply(ctx: &Ctx, circuit: &Circuit, state: &mut [Complex]) -> Result<()> {
    let qubits = circuit.qubits();
    if qubits > MAX_STATE_QUBITS {
        return Err(QError::Unsupported {
            what: format!("the reference action of a circuit on {qubits} qubits"),
            hint: Some(format!(
                "the reference stops at {MAX_STATE_QUBITS} qubits; use qemicore-sim"
            )),
        });
    }
    refuse_non_unitary(circuit)?;
    if state.len() != 1usize << qubits {
        return Err(QError::InvalidInput {
            field: "unitary.state".into(),
            message: format!(
                "a state on {qubits} qubits has {} amplitudes, not {}",
                1usize << qubits,
                state.len()
            ),
        });
    }
    for (index, instruction) in circuit.instructions().iter().enumerate() {
        if index % CHECK_EVERY == 0 {
            ctx.check_cancelled()?;
        }
        if let Instruction::Gate { gate, qubits, .. } = instruction {
            apply_gate(*gate, qubits, state);
        }
    }
    let (sin, cos) = circuit.global_phase().sin_cos();
    let phase = Complex::new(cos, sin);
    for amplitude in state.iter_mut() {
        *amplitude = *amplitude * phase;
    }
    Ok(())
}

/// The matrix of a unitary circuit, global phase included.
///
/// Entry `(row, column)` is `⟨row| U |column⟩`. The matrix is returned, so it
/// is admitted against the memory budget of `ctx` and not held.
///
/// # Errors
/// [`QError::Unsupported`] above [`MAX_MATRIX_QUBITS`] or for a circuit that
/// is not one unitary; [`QError::MemoryExceeded`]; [`QError::Cancelled`].
pub fn matrix(ctx: &Ctx, circuit: &Circuit) -> Result<Matrix<Complex>> {
    let qubits = circuit.qubits();
    if qubits > MAX_MATRIX_QUBITS {
        return Err(QError::Unsupported {
            what: format!("the dense unitary of a circuit on {qubits} qubits"),
            hint: Some(format!(
                "dense unitaries stop at {MAX_MATRIX_QUBITS} qubits; apply the circuit to \
                 the states of interest, or use qemicore-sim"
            )),
        });
    }
    refuse_non_unitary(circuit)?;
    let dim = 1usize << qubits;
    ctx.memory()
        .check((dim as u64) * (dim as u64) * (size_of::<Complex>() as u64))?;
    let mut data = vec![Complex::ZERO; dim * dim];
    for (column, state) in data.chunks_exact_mut(dim).enumerate() {
        state[column] = Complex::ONE;
        apply(ctx, circuit, state)?;
    }
    Matrix::from_col_major(dim, dim, data)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: Complex, b: Complex) -> bool {
        (a - b).abs() < 1e-14
    }

    #[test]
    fn two_qubit_gates_act_on_the_documented_operands() {
        let ctx = Ctx::new();
        // CX with control 0 and target 1 sends |01⟩ (index 1) to |11⟩ (index 3).
        let mut c = Circuit::new(2, 0).unwrap();
        c.gate(Gate::Cx, &[0, 1]).unwrap();
        let m = matrix(&ctx, &c).unwrap();
        assert!(close(m.get(3, 1), Complex::ONE));
        assert!(close(m.get(1, 3), Complex::ONE));
        assert!(close(m.get(2, 2), Complex::ONE));
        assert!(close(m.get(0, 0), Complex::ONE));
        // CY carries the phase of Y: Y|0⟩ = i|1⟩.
        let mut c = Circuit::new(2, 0).unwrap();
        c.gate(Gate::Cy, &[0, 1]).unwrap();
        let m = matrix(&ctx, &c).unwrap();
        assert!(close(m.get(3, 1), Complex::I));
        assert!(close(m.get(1, 3), -Complex::I));
        // Swap exchanges |01⟩ and |10⟩.
        let mut c = Circuit::new(2, 0).unwrap();
        c.gate(Gate::Swap, &[0, 1]).unwrap();
        let m = matrix(&ctx, &c).unwrap();
        assert!(close(m.get(2, 1), Complex::ONE));
        assert!(close(m.get(1, 2), Complex::ONE));
        assert!(close(m.get(3, 3), Complex::ONE));
    }

    #[test]
    fn three_qubit_gates_and_the_global_phase() {
        let ctx = Ctx::new();
        let mut c = Circuit::new(3, 0).unwrap();
        c.gate(Gate::Ccx, &[0, 2, 1]).unwrap();
        let m = matrix(&ctx, &c).unwrap();
        // Controls 0 and 2 set: |101⟩ (5) ↔ |111⟩ (7); |011⟩ (3) is untouched.
        assert!(close(m.get(7, 5), Complex::ONE));
        assert!(close(m.get(5, 7), Complex::ONE));
        assert!(close(m.get(3, 3), Complex::ONE));
        let mut c = Circuit::new(3, 0).unwrap();
        c.gate(Gate::Ccz, &[0, 1, 2]).unwrap();
        c.add_global_phase(std::f64::consts::FRAC_PI_2).unwrap();
        let m = matrix(&ctx, &c).unwrap();
        assert!(close(m.get(7, 7), -Complex::I));
        assert!(close(m.get(6, 6), Complex::I));
    }

    #[test]
    fn one_qubit_gates_agree_with_their_matrices() {
        let ctx = Ctx::new();
        let mut c = Circuit::new(2, 0).unwrap();
        c.gate(Gate::Ry(0.7), &[1]).unwrap();
        let m = matrix(&ctx, &c).unwrap();
        let g = Gate::Ry(0.7).matrix().unwrap();
        // Qubit 1 is the high bit: the gate sits in the outer index.
        assert!(close(m.get(0, 0), g[0]));
        assert!(close(m.get(0, 2), g[1]));
        assert!(close(m.get(2, 0), g[2]));
        assert!(close(m.get(3, 1), g[2]));
    }

    #[test]
    fn ceilings_and_non_unitary_circuits_are_refused() {
        let ctx = Ctx::new();
        let wide = Circuit::new(MAX_MATRIX_QUBITS + 1, 0).unwrap();
        assert!(matches!(
            matrix(&ctx, &wide),
            Err(QError::Unsupported { .. })
        ));
        let wider = Circuit::new(MAX_STATE_QUBITS + 1, 0).unwrap();
        assert!(matches!(
            apply(&ctx, &wider, &mut []),
            Err(QError::Unsupported { .. })
        ));
        let mut measured = Circuit::new(1, 1).unwrap();
        measured.measure(0, 0).unwrap();
        assert!(matches!(
            matrix(&ctx, &measured),
            Err(QError::Unsupported { .. })
        ));
        let one = Circuit::new(1, 0).unwrap();
        assert!(matches!(
            apply(&ctx, &one, &mut [Complex::ONE]),
            Err(QError::InvalidInput { .. })
        ));
    }

    #[test]
    fn the_matrix_is_admitted_against_the_budget_and_can_be_cancelled() {
        let mut c = Circuit::new(4, 0).unwrap();
        c.gate(Gate::H, &[0]).unwrap();
        let small = Ctx::new().with_memory_limit(1024);
        assert!(matches!(
            matrix(&small, &c),
            Err(QError::MemoryExceeded { .. })
        ));
        let ctx = Ctx::new();
        ctx.cancel_token().cancel();
        assert!(matches!(matrix(&ctx, &c), Err(QError::Cancelled { .. })));
    }
}
