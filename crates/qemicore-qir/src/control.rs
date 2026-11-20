//! Adding one control to a logical circuit, gate by gate.
//!
//! This is the general route to a controlled node, used wherever a node has
//! no cheaper native one. Each gate is replaced by its controlled form over
//! the same gate set, and the circuit's global phase `φ` — a relative phase
//! once the circuit is controlled — becomes `Phase(φ)` on the control. The
//! result is an identity of operators: `|0⟩⟨0|⊗1 + |1⟩⟨1|⊗U`.
//!
//! # The decompositions
//!
//! With control `c` and target `t`, in circuit order:
//!
//! | gate | controlled form |
//! |---|---|
//! | `X`, `Y`, `Z` | `CX`, `CY`, `CZ` |
//! | `H` | `Ry(-π/4) t`, `CZ`, `Ry(π/4) t`, since `H = Ry(π/4)·Z·Ry(-π/4)` |
//! | `Phase(θ)`, `S`, `T` and adjoints | `Phase(θ/2) c`, `Phase(θ/2) t`, `CX`, `Phase(-θ/2) t`, `CX` |
//! | `Rz(θ)`, `Ry(θ)` | `R(θ/2) t`, `CX`, `R(-θ/2) t`, `CX` |
//! | `Rx(θ)` | `Rx(θ/2) t`, `CZ`, `Rx(-θ/2) t`, `CZ` |
//! | `Sx`, `Sx†` | `Phase(±π/4) c` and controlled `Rx(±π/2)`, since `Sx = e^{iπ/4}Rx(π/2)` |
//! | `CX`, `CZ` | `CCX`, `CCZ` |
//! | `CY(a,b)` | `S† b`, `CCX(c,a,b)`, `S b` |
//! | `Swap(a,b)` | `CX(b,a)`, `CCX(c,a,b)`, `CX(b,a)` |
//! | `CCX`, `CCZ` on `(a,b,t)` | `CCX(c,a,s)`, the gate on `(s,b,t)`, `CCX(c,a,s)` |
//!
//! The last row needs one clean scratch qubit `s`, returned to `|0⟩` by the
//! gadget itself; a circuit with no three-qubit gate needs none.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};

use crate::circuit::{Circuit, Gate, Instruction};
use crate::program::{Layout, admit};

/// Whether the circuit holds a three-qubit gate, and so needs the scratch
/// qubit to be controlled.
#[must_use]
pub fn needs_scratch(circuit: &Circuit) -> bool {
    circuit.count(|g| matches!(g, Gate::Ccx | Gate::Ccz)) > 0
}

/// The registers of a circuit taken as a node: its qubits as the system, and
/// when controlled the control and the scratch qubit [`needs_scratch`] asks for.
#[must_use]
pub fn layout(circuit: &Circuit, is_controlled: bool) -> Layout {
    let scratch = usize::from(is_controlled && needs_scratch(circuit));
    Layout::new(circuit.qubits(), 0, is_controlled, 0, scratch)
}

/// Toffoli-class gates in the circuit, or in its controlled form.
///
/// Controlled, each two-qubit gate becomes one and each three-qubit gate three.
#[must_use]
pub fn toffolis(circuit: &Circuit, is_controlled: bool) -> u64 {
    let three = circuit.count(|g| g.arity() == 3) as u64;
    if is_controlled {
        circuit.count(|g| g.arity() == 2) as u64 + 3 * three
    } else {
        three
    }
}

fn controlled_rotation(
    out: &mut Circuit,
    control: usize,
    target: usize,
    half: [Gate; 2],
    entangler: Gate,
) -> Result<()> {
    out.gate(half[0], &[target])?;
    out.gate(entangler, &[control, target])?;
    out.gate(half[1], &[target])?;
    out.gate(entangler, &[control, target])?;
    Ok(())
}

fn controlled_phase(out: &mut Circuit, control: usize, target: usize, angle: f64) -> Result<()> {
    let half = angle / 2.0;
    out.gate(Gate::Phase(half), &[control])?;
    out.gate(Gate::Phase(half), &[target])?;
    out.gate(Gate::Cx, &[control, target])?;
    out.gate(Gate::Phase(-half), &[target])?;
    out.gate(Gate::Cx, &[control, target])?;
    Ok(())
}

fn controlled_gate(
    out: &mut Circuit,
    control: usize,
    scratch: Option<usize>,
    gate: Gate,
    q: &[usize],
) -> Result<()> {
    use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI};
    match gate {
        Gate::X => out.gate(Gate::Cx, &[control, q[0]]).map(|_| ()),
        Gate::Y => out.gate(Gate::Cy, &[control, q[0]]).map(|_| ()),
        Gate::Z => out.gate(Gate::Cz, &[control, q[0]]).map(|_| ()),
        Gate::H => {
            out.gate(Gate::Ry(-FRAC_PI_4), &[q[0]])?;
            out.gate(Gate::Cz, &[control, q[0]])?;
            out.gate(Gate::Ry(FRAC_PI_4), &[q[0]])?;
            Ok(())
        }
        Gate::S => controlled_phase(out, control, q[0], FRAC_PI_2),
        Gate::Sdg => controlled_phase(out, control, q[0], -FRAC_PI_2),
        Gate::T => controlled_phase(out, control, q[0], FRAC_PI_4),
        Gate::Tdg => controlled_phase(out, control, q[0], -FRAC_PI_4),
        Gate::Phase(t) => controlled_phase(out, control, q[0], t),
        Gate::Rz(t) => {
            let half = [Gate::Rz(t / 2.0), Gate::Rz(-t / 2.0)];
            controlled_rotation(out, control, q[0], half, Gate::Cx)
        }
        Gate::Ry(t) => {
            let half = [Gate::Ry(t / 2.0), Gate::Ry(-t / 2.0)];
            controlled_rotation(out, control, q[0], half, Gate::Cx)
        }
        Gate::Rx(t) => {
            let half = [Gate::Rx(t / 2.0), Gate::Rx(-t / 2.0)];
            controlled_rotation(out, control, q[0], half, Gate::Cz)
        }
        Gate::Sx | Gate::Sxdg => {
            let sign = if gate == Gate::Sx { 1.0 } else { -1.0 };
            out.gate(Gate::Phase(sign * FRAC_PI_4), &[control])?;
            let quarter = sign * PI / 4.0;
            let half = [Gate::Rx(quarter), Gate::Rx(-quarter)];
            controlled_rotation(out, control, q[0], half, Gate::Cz)
        }
        Gate::Cx => out.gate(Gate::Ccx, &[control, q[0], q[1]]).map(|_| ()),
        Gate::Cz => out.gate(Gate::Ccz, &[control, q[0], q[1]]).map(|_| ()),
        Gate::Cy => {
            out.gate(Gate::Sdg, &[q[1]])?;
            out.gate(Gate::Ccx, &[control, q[0], q[1]])?;
            out.gate(Gate::S, &[q[1]])?;
            Ok(())
        }
        Gate::Swap => {
            out.gate(Gate::Cx, &[q[1], q[0]])?;
            out.gate(Gate::Ccx, &[control, q[0], q[1]])?;
            out.gate(Gate::Cx, &[q[1], q[0]])?;
            Ok(())
        }
        Gate::Ccx | Gate::Ccz => {
            let Some(s) = scratch else {
                return Err(QError::InvalidInput {
                    field: "control.scratch".into(),
                    message: format!(
                        "controlling {} takes a clean scratch qubit and none was given",
                        gate.name()
                    ),
                });
            };
            out.gate(Gate::Ccx, &[control, q[0], s])?;
            out.gate(gate, &[s, q[1], q[2]])?;
            out.gate(Gate::Ccx, &[control, q[0], s])?;
            Ok(())
        }
    }
}

/// Append to `out` the circuit `source` controlled on qubit `control`.
///
/// Qubit `j` of `source` is qubit `j` of `out`. `scratch` is a clean qubit of
/// `out` outside `source`, needed only when `source` holds a three-qubit gate.
///
/// # Errors
/// [`QError::Unsupported`] for a source that measures, resets or conditions a
/// gate; [`QError::InvalidInput`] when the control or the scratch qubit lies
/// inside `source`, a needed scratch qubit is missing, or `out` is too small;
/// [`QError::Cancelled`].
pub fn append_controlled(
    ctx: &Ctx,
    out: &mut Circuit,
    source: &Circuit,
    control: usize,
    scratch: Option<usize>,
) -> Result<()> {
    if !source.is_unitary() {
        return Err(QError::Unsupported {
            what: "the controlled form of a circuit with measurement, reset or classical \
                   control"
                .into(),
            hint: None,
        });
    }
    let inside = |q: usize| q < source.qubits();
    if inside(control) || scratch.is_some_and(|s| inside(s) || s == control) {
        return Err(QError::InvalidInput {
            field: "control.qubits".into(),
            message: format!(
                "the control and the scratch qubit must be distinct and outside the {} qubits \
                 of the controlled circuit",
                source.qubits()
            ),
        });
    }
    for (index, instruction) in source.instructions().iter().enumerate() {
        if index % 1024 == 0 {
            ctx.check_cancelled()?;
        }
        if let Instruction::Gate { gate, qubits, .. } = instruction {
            controlled_gate(out, control, scratch, *gate, qubits)?;
        }
    }
    if source.global_phase() != 0.0 {
        out.gate(Gate::Phase(source.global_phase()), &[control])?;
    }
    Ok(())
}

/// The circuit controlled on one further qubit, on the registers of [`layout`]:
/// the control directly after the circuit's own qubits, then the scratch qubit
/// if one is needed.
///
/// # Errors
/// As [`append_controlled`], and when the result passes the gate ceiling or
/// the memory budget.
pub fn controlled(ctx: &Ctx, circuit: &Circuit) -> Result<Circuit> {
    // Five gates is the longest controlled form of one gate.
    admit(ctx, (circuit.len() as u64).saturating_mul(5))?;
    let shape = layout(circuit, true);
    let control = circuit.qubits();
    let scratch = needs_scratch(circuit).then_some(control + 1);
    let mut out = Circuit::new(shape.qubits(), 0)?;
    append_controlled(ctx, &mut out, circuit, control, scratch)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::unitary;
    use qemicore_ops::Complex;

    const GATES: [(Gate, usize); 20] = [
        (Gate::H, 1),
        (Gate::X, 1),
        (Gate::Y, 1),
        (Gate::Z, 1),
        (Gate::S, 1),
        (Gate::Sdg, 1),
        (Gate::Sx, 1),
        (Gate::Sxdg, 1),
        (Gate::T, 1),
        (Gate::Tdg, 1),
        (Gate::Rx(0.37), 1),
        (Gate::Ry(-1.2), 1),
        (Gate::Rz(2.9), 1),
        (Gate::Phase(0.61), 1),
        (Gate::Cx, 2),
        (Gate::Cy, 2),
        (Gate::Cz, 2),
        (Gate::Swap, 2),
        (Gate::Ccx, 3),
        (Gate::Ccz, 3),
    ];

    /// Every gate of the set, controlled, is `|0⟩⟨0|⊗1 + |1⟩⟨1|⊗U` exactly —
    /// the definition, built from the gate's own matrix and not from the
    /// decomposition under test.
    #[test]
    fn every_gate_controlled_is_the_block_matrix_of_its_definition() {
        let ctx = Ctx::new();
        for (gate, arity) in GATES {
            let mut c = Circuit::new(arity, 0).unwrap();
            let operands: Vec<usize> = (0..arity).collect();
            c.gate(gate, &operands).unwrap();
            c.add_global_phase(0.3).unwrap();
            let u = unitary::matrix(&ctx, &c).unwrap();
            let cu = unitary::matrix(&ctx, &controlled(&ctx, &c).unwrap()).unwrap();
            let dim = 1usize << arity;
            // Scratch, when present, is the top qubit and stays |0⟩.
            for row in 0..2 * dim {
                for col in 0..2 * dim {
                    let expected = match (row >= dim, col >= dim) {
                        (false, false) if row == col => Complex::ONE,
                        (true, true) => u.get(row - dim, col - dim),
                        _ => Complex::ZERO,
                    };
                    assert!(
                        (cu.get(row, col) - expected).abs() < 1e-13,
                        "{gate:?} at ({row}, {col})"
                    );
                }
            }
            assert_eq!(
                toffolis(&c, true),
                controlled(&ctx, &c).unwrap().count(|g| g.arity() == 3) as u64
            );
        }
    }

    #[test]
    fn misplaced_qubits_and_non_unitary_circuits_are_refused() {
        let ctx = Ctx::new();
        let mut c = Circuit::new(3, 1).unwrap();
        c.gate(Gate::Ccx, &[0, 1, 2]).unwrap();
        let mut out = Circuit::new(5, 0).unwrap();
        assert!(append_controlled(&ctx, &mut out, &c, 2, Some(4)).is_err());
        assert!(append_controlled(&ctx, &mut out, &c, 3, Some(3)).is_err());
        assert!(append_controlled(&ctx, &mut out, &c, 3, None).is_err());
        assert!(append_controlled(&ctx, &mut out, &c, 3, Some(4)).is_ok());
        c.measure(0, 0).unwrap();
        assert!(matches!(
            controlled(&ctx, &c),
            Err(QError::Unsupported { .. })
        ));
    }
}
