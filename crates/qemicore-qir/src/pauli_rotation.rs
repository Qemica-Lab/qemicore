//! The exponential of one Pauli string, `exp(-iθP)`.
//!
//! # The lowering
//!
//! A change of basis takes `P` to a string of `Z`s, a ladder of CX gates
//! writes the parity of those qubits onto the last of them, one `Rz` rotates
//! by that parity, and everything but the rotation is undone:
//!
//! ```text
//! X:  H          Y:  S†, H        basis change in  (H·S†  maps Y to Z)
//! CX(q_0, q_1), CX(q_1, q_2), …   parity onto the last active qubit
//! Rz(2θ)                          exp(-iθ Z…Z), since Rz(φ) = exp(-iφZ/2)
//! … the ladder and the basis change in reverse, with S for S†
//! ```
//!
//! The circuit is `exp(-iθP)` exactly, with no global phase left over. The
//! identity string is the one case with no gate at all: `exp(-iθ·1)` is the
//! global phase `-θ`, and it is recorded as such.
//!
//! # Control
//!
//! Only the rotation depends on `θ`, so only the rotation is controlled:
//! `Rz(θ)`, `CX`, `Rz(-θ)`, `CX` on the last active qubit. With the control
//! off the basis change and the ladder cancel against their inverses. The
//! identity string's phase becomes `Phase(-θ)` on the control — the reason a
//! global phase is never dropped here.

use qemicore_common::{QError, Result};
use qemicore_ops::pauli::PRUNE_THRESHOLD;
use qemicore_ops::{Pauli, PauliString, PauliSum};

use crate::circuit::{Circuit, Gate};
use crate::program::{Counts, Layout};

/// Largest imaginary part a coefficient may carry and still be read as real.
///
/// The threshold `qemicore_ops` itself treats as arithmetic noise. A Hermitian
/// sum of Pauli strings has real coefficients; anything above this is a
/// non-Hermitian operator and is refused.
pub const IMAGINARY_TOLERANCE: f64 = PRUNE_THRESHOLD;

fn outside(string: &PauliString, qubits: usize) -> bool {
    let support = string.x | string.z;
    qubits < 64 && support >> qubits != 0
}

/// The terms of a Hermitian Pauli sum with their real coefficients, in the
/// canonical order of the sum.
///
/// That order is the one `qemicore_resource::dynamics` computes its Trotter
/// bound in, so a product formula built from this list is the evolution that
/// bound describes.
///
/// # Errors
/// [`QError::Unsupported`] for a coefficient with an imaginary part above
/// [`IMAGINARY_TOLERANCE`]; [`QError::InvalidInput`] for a coefficient that is
/// not finite or a string that acts outside the register.
pub fn real_terms(operator: &PauliSum) -> Result<Vec<(PauliString, f64)>> {
    let mut terms = Vec::with_capacity(operator.len());
    for (string, coefficient) in operator.terms() {
        if !coefficient.re.is_finite() || !coefficient.im.is_finite() {
            return Err(QError::InvalidInput {
                field: "operator.coefficient".into(),
                message: format!(
                    "the coefficient of {} is not finite",
                    string.label(operator.qubits())
                ),
            });
        }
        if coefficient.im.abs() > IMAGINARY_TOLERANCE {
            return Err(QError::Unsupported {
                what: format!(
                    "a Pauli sum whose coefficient of {} has imaginary part {:.3e}",
                    string.label(operator.qubits()),
                    coefficient.im
                ),
                hint: Some(
                    "a Hermitian operator has real Pauli coefficients; this one is not \
                     Hermitian"
                        .into(),
                ),
            });
        }
        if outside(string, operator.qubits()) {
            return Err(QError::InvalidInput {
                field: "operator.string".into(),
                message: format!(
                    "a term acts outside the register of {} qubits",
                    operator.qubits()
                ),
            });
        }
        terms.push((*string, coefficient.re));
    }
    Ok(terms)
}

/// The qubits a string acts on, in increasing order.
fn support(string: &PauliString) -> Vec<usize> {
    let mut bits = string.x | string.z;
    let mut qubits = Vec::with_capacity(bits.count_ones() as usize);
    while bits != 0 {
        qubits.push(bits.trailing_zeros() as usize);
        bits &= bits - 1;
    }
    qubits
}

/// Append `exp(-i·angle·P)`, controlled on `control` when one is given.
///
/// Qubit `j` of the string is qubit `j` of the circuit.
///
/// # Errors
/// [`QError::InvalidInput`] for an angle that is not finite, a string that
/// acts outside the circuit, or a control inside the string's support.
pub fn emit(
    circuit: &mut Circuit,
    string: &PauliString,
    angle: f64,
    control: Option<usize>,
) -> Result<()> {
    // The parity ladder runs through every qubit of the support, so a control
    // among them would be entangled with the parity it is meant to condition:
    // the gates below would be accepted and the circuit would be wrong.
    if let Some(c) = control
        && c < qemicore_ops::pauli::MAX_QUBITS
        && ((string.x | string.z) >> c) & 1 == 1
    {
        return Err(QError::InvalidInput {
            field: "pauli_rotation.control".into(),
            message: format!("control qubit {c} is inside the string's support"),
        });
    }
    let active = support(string);
    let Some(&last) = active.last() else {
        return match control {
            None => circuit.add_global_phase(-angle),
            Some(c) => circuit.gate(Gate::Phase(-angle), &[c]).map(|_| ()),
        };
    };
    for &q in &active {
        match string.at(q) {
            Pauli::X => {
                circuit.gate(Gate::H, &[q])?;
            }
            Pauli::Y => {
                circuit.gate(Gate::Sdg, &[q])?;
                circuit.gate(Gate::H, &[q])?;
            }
            Pauli::Z | Pauli::I => {}
        }
    }
    for pair in active.windows(2) {
        circuit.gate(Gate::Cx, pair)?;
    }
    match control {
        None => {
            circuit.gate(Gate::Rz(2.0 * angle), &[last])?;
        }
        Some(c) => {
            circuit.gate(Gate::Rz(angle), &[last])?;
            circuit.gate(Gate::Cx, &[c, last])?;
            circuit.gate(Gate::Rz(-angle), &[last])?;
            circuit.gate(Gate::Cx, &[c, last])?;
        }
    }
    for pair in active.windows(2).rev() {
        circuit.gate(Gate::Cx, pair)?;
    }
    for &q in active.iter().rev() {
        match string.at(q) {
            Pauli::X => {
                circuit.gate(Gate::H, &[q])?;
            }
            Pauli::Y => {
                circuit.gate(Gate::H, &[q])?;
                circuit.gate(Gate::S, &[q])?;
            }
            Pauli::Z | Pauli::I => {}
        }
    }
    Ok(())
}

/// `exp(-iθP)` as a node on `qubits` system qubits.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PauliRotation {
    qubits: usize,
    string: PauliString,
    angle: f64,
}

impl PauliRotation {
    /// The exponential `exp(-i·angle·string)` on a register of `qubits`.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for an angle that is not finite, a register
    /// above 64 qubits (one qubit less than that when it is to be controlled
    /// is the caller's concern, and a circuit refuses it), or a string that
    /// acts outside the register.
    pub fn new(qubits: usize, string: PauliString, angle: f64) -> Result<Self> {
        if !angle.is_finite() {
            return Err(QError::InvalidInput {
                field: "pauli_rotation.angle".into(),
                message: format!("{angle} is not finite"),
            });
        }
        if qubits > 64 || outside(&string, qubits) {
            return Err(QError::InvalidInput {
                field: "pauli_rotation.string".into(),
                message: format!("the string does not fit a register of {qubits} qubits"),
            });
        }
        Ok(Self {
            qubits,
            string,
            angle,
        })
    }

    /// The Pauli string `P`.
    #[must_use]
    pub const fn string(&self) -> PauliString {
        self.string
    }

    /// The angle `θ`.
    #[must_use]
    pub const fn angle(&self) -> f64 {
        self.angle
    }

    /// The registers: the system, then the control if any.
    #[must_use]
    pub fn layout(&self, controlled: bool) -> Layout {
        Layout::new(self.qubits, 0, controlled, 0, 0)
    }

    /// The structural counts: one exponential.
    #[must_use]
    pub fn counts(&self) -> Counts {
        Counts {
            pauli_rotation: 1,
            ..Counts::default()
        }
    }

    /// Lower to a circuit on the qubits of [`Self::layout`].
    ///
    /// # Errors
    /// Only what [`emit`] returns, which a node built by [`Self::new`] does
    /// not provoke.
    pub fn lower(&self, controlled: bool) -> Result<Circuit> {
        let layout = self.layout(controlled);
        let mut circuit = Circuit::new(layout.qubits(), 0)?;
        emit(&mut circuit, &self.string, self.angle, layout.control())?;
        Ok(circuit)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qemicore_ops::Complex;

    #[test]
    fn the_identity_string_is_a_global_phase_or_a_phase_on_the_control() {
        let node = PauliRotation::new(2, PauliString::IDENTITY, 0.4).unwrap();
        let plain = node.lower(false).unwrap();
        assert!(plain.is_empty());
        assert!((plain.global_phase() + 0.4).abs() < 1e-15);
        let controlled = node.lower(true).unwrap();
        assert_eq!(controlled.len(), 1);
        assert_eq!(controlled.instructions()[0].qubits(), &[2]);
        assert!(controlled.global_phase().abs() < 1e-15);
    }

    /// A control on any qubit of the string is refused before a gate is
    /// appended, the last qubit and the others alike; one outside is taken.
    #[test]
    fn a_control_inside_the_support_is_refused() {
        let zz = PauliString { x: 0, z: 0b011 };
        let xy = PauliString { x: 0b101, z: 0b100 };
        for (string, inside, outside) in [(zz, [0, 1], 2), (xy, [0, 2], 1)] {
            let mut circuit = Circuit::new(3, 0).unwrap();
            for control in inside {
                assert!(matches!(
                    emit(&mut circuit, &string, 0.3, Some(control)),
                    Err(QError::InvalidInput { .. })
                ));
                assert!(circuit.is_empty());
            }
            emit(&mut circuit, &string, 0.3, Some(outside)).unwrap();
            assert!(!circuit.is_empty());
        }
    }

    #[test]
    fn malformed_rotations_are_refused() {
        let z3 = PauliString::single(3, Pauli::Z);
        assert!(PauliRotation::new(3, z3, 0.1).is_err());
        assert!(PauliRotation::new(4, z3, f64::NAN).is_err());
        assert!(PauliRotation::new(65, z3, 0.1).is_err());
        assert!(PauliRotation::new(4, z3, 0.1).is_ok());
    }

    #[test]
    fn complex_and_misplaced_terms_are_refused_and_real_ones_kept_in_order() {
        let mut h = PauliSum::new(2).unwrap();
        h.add(PauliString::single(1, Pauli::Z), Complex::real(0.5));
        h.add(PauliString::single(0, Pauli::X), Complex::real(-0.25));
        let terms = real_terms(&h).unwrap();
        let listed: Vec<PauliString> = h.terms().map(|(s, _)| *s).collect();
        assert_eq!(terms.iter().map(|t| t.0).collect::<Vec<_>>(), listed);
        assert!(terms.iter().any(|t| (t.1 + 0.25).abs() < 1e-15));

        let mut complex = h.clone();
        complex.add(PauliString::single(0, Pauli::Y), Complex::new(0.0, 0.1));
        assert!(matches!(
            real_terms(&complex),
            Err(QError::Unsupported { .. })
        ));
        let mut wide = h.clone();
        wide.add(PauliString::single(2, Pauli::Z), Complex::ONE);
        assert!(matches!(
            real_terms(&wide),
            Err(QError::InvalidInput { .. })
        ));
        let mut infinite = h;
        infinite.add(PauliString::IDENTITY, Complex::real(f64::INFINITY));
        assert!(matches!(
            real_terms(&infinite),
            Err(QError::InvalidInput { .. })
        ));
    }
}
