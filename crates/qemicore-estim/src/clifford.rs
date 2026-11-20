//! Conjugating Pauli strings through Clifford gates, and the Clifford circuit
//! that makes a commuting set of them diagonal.
//!
//! # Conjugation
//!
//! A Clifford gate `G` maps every Pauli string to a signed Pauli string,
//! `G P G† = ±Q`. [`conjugate_gate`] holds the images of the single-qubit
//! Paulis for each supported gate and multiplies them with
//! `PauliString::mul`, which carries the phases; the table itself is checked
//! against the statevector simulator in this crate's tests, gate by gate and
//! Pauli by Pauli, not against a second copy of the same rules.
//!
//! # Simultaneous diagonalisation
//!
//! Mutually commuting strings can be measured in one shot after a Clifford
//! circuit `U` that maps each of them to `±Z_m`. [`diagonalise`] builds `U` by
//! elimination on the symplectic vectors `(x | z)`:
//!
//! 1. Row-reduce on the `x` part. Multiplying generators is not a gate, so
//!    this costs nothing. What remains is `r` pivot rows, each with an `X` or
//!    `Y` on its own pivot qubit `q_i` and on no other pivot qubit, and rows
//!    with no `x` part at all.
//! 2. `CX(q_i, t)` for every non-pivot qubit `t` in the `x` part of pivot row
//!    `i` leaves that row with `x = e_{q_i}`.
//! 3. The `z` parts of the pivot rows now form a symmetric matrix on the
//!    pivot qubits, because the rows commute. `CZ(q_i, t)` clears an
//!    off-diagonal bit (and its mirror image), and `S†` on `q_i` turns a `Y`
//!    into an `X`.
//! 4. `H` on every pivot qubit turns `X_{q_i}` into `Z_{q_i}`. The rows
//!    without an `x` part commute with every `X_{q_i}` and so carry no `Z` on
//!    a pivot qubit: they were `Z`-type and stay so.
//!
//! The circuit has at most `n` Hadamards, `n` phase gates and `O(n²)`
//! two-qubit gates. The result is never trusted: every input string is
//! conjugated through the finished circuit and must come out `±Z_m`.

use qemicore_common::{QError, Result};
use qemicore_ops::{Pauli, PauliString};
use qemicore_qir::circuit::{Circuit, Gate, Instruction};

use crate::observable::within;

/// A string after a diagonalising circuit: `sign × Z_mask`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Diagonal {
    /// Qubits carrying a `Z`.
    pub mask: u64,
    /// Whether the sign is `−1`.
    pub negative: bool,
}

impl Diagonal {
    /// The sign as `±1.0`.
    #[must_use]
    pub const fn sign(&self) -> f64 {
        if self.negative { -1.0 } else { 1.0 }
    }
}

fn invalid(message: String) -> QError {
    QError::InvalidInput {
        field: "clifford".into(),
        message,
    }
}

fn internal(message: String) -> QError {
    QError::Internal {
        location: "qemicore_estim::clifford".into(),
        message,
    }
}

/// `a ⊗ b` for strings on different qubits.
fn join(a: PauliString, b: PauliString) -> PauliString {
    PauliString {
        x: a.x | b.x,
        z: a.z | b.z,
    }
}

/// `G P G†` for a single-qubit Pauli `P` on operand `position` of `gate`:
/// whether the sign is negative, and the image.
fn image(
    gate: Gate,
    operands: &[usize],
    position: usize,
    pauli: Pauli,
) -> Result<(bool, PauliString)> {
    let q = operands[position];
    let on = |qubit: usize, p: Pauli| PauliString::single(qubit, p);
    let same = on(q, pauli);
    let flips = |negative: bool| (negative, same);
    Ok(match (gate, pauli) {
        (_, Pauli::I) => (false, PauliString::IDENTITY),
        (Gate::H, Pauli::X) => (false, on(q, Pauli::Z)),
        (Gate::H, Pauli::Z) | (Gate::Sdg, Pauli::Y) => (false, on(q, Pauli::X)),
        (Gate::H, Pauli::Y) => flips(true),
        (Gate::S, Pauli::X) => (false, on(q, Pauli::Y)),
        (Gate::S, Pauli::Y) => (true, on(q, Pauli::X)),
        (Gate::Sdg, Pauli::X) => (true, on(q, Pauli::Y)),
        (Gate::S | Gate::Sdg, Pauli::Z) => flips(false),
        (Gate::X, p) => flips(p != Pauli::X),
        (Gate::Y, p) => flips(p != Pauli::Y),
        (Gate::Z, p) => flips(p != Pauli::Z),
        (Gate::Cx, p) => {
            let (control, target) = (operands[0], operands[1]);
            match (position, p) {
                (0, Pauli::X | Pauli::Y) => (false, join(same, on(target, Pauli::X))),
                (1, Pauli::Y | Pauli::Z) => (false, join(on(control, Pauli::Z), same)),
                _ => flips(false),
            }
        }
        (Gate::Cz, p) => {
            let other = operands[1 - position];
            match p {
                Pauli::X | Pauli::Y => (false, join(same, on(other, Pauli::Z))),
                _ => flips(false),
            }
        }
        (Gate::Swap, p) => (false, on(operands[1 - position], p)),
        (other, _) => {
            return Err(QError::Unsupported {
                what: format!("conjugating a Pauli string through {}", other.name()),
                hint: Some(
                    "the supported Clifford gates are H, S, Sdg, X, Y, Z, CX, CZ and SWAP".into(),
                ),
            });
        }
    })
}

/// `G P G† = ±Q`: whether the sign is negative, and `Q`.
///
/// # Errors
/// [`QError::Unsupported`] for a gate outside H, S, S†, X, Y, Z, CX, CZ and
/// SWAP; [`QError::InvalidInput`] for a wrong operand count, a repeated
/// operand, or an operand at or above 64.
pub fn conjugate_gate(
    gate: Gate,
    operands: &[usize],
    string: PauliString,
) -> Result<(bool, PauliString)> {
    if operands.len() != gate.arity() {
        return Err(invalid(format!(
            "{} takes {} qubits, {} given",
            gate.name(),
            gate.arity(),
            operands.len()
        )));
    }
    let mut touched = 0u64;
    for &q in operands {
        if q >= 64 || touched >> q & 1 == 1 {
            return Err(invalid(format!(
                "{} has operand {q} repeated or outside 64 qubits",
                gate.name()
            )));
        }
        touched |= 1 << q;
    }
    let mut out = PauliString {
        x: string.x & !touched,
        z: string.z & !touched,
    };
    // Power of i accumulated by the products of the images.
    let mut exponent = 0u32;
    for (position, &q) in operands.iter().enumerate() {
        let (negative, factor) = image(gate, operands, position, string.at(q))?;
        let (phase, product) = out.mul(&factor);
        exponent += if phase.re > 0.5 {
            0
        } else if phase.im > 0.5 {
            1
        } else if phase.re < -0.5 {
            2
        } else {
            3
        };
        exponent += if negative { 2 } else { 0 };
        out = product;
    }
    match exponent % 4 {
        0 => Ok((false, out)),
        2 => Ok((true, out)),
        _ => Err(internal(format!(
            "{} mapped a Hermitian string to a non-Hermitian one",
            gate.name()
        ))),
    }
}

/// `U P U† = ±Q` for the unitary `U` of `circuit`.
///
/// # Errors
/// As [`conjugate_gate`], and [`QError::Unsupported`] for a circuit with a
/// measurement, a reset or a classically controlled gate.
pub fn conjugate(circuit: &Circuit, string: PauliString) -> Result<(bool, PauliString)> {
    let mut negative = false;
    let mut current = string;
    for instruction in circuit.instructions() {
        let Instruction::Gate {
            gate,
            qubits,
            condition: None,
        } = instruction
        else {
            return Err(QError::Unsupported {
                what: "conjugating a Pauli string through a non-unitary circuit".into(),
                hint: Some("measurement, reset and conditioned gates have no Pauli image".into()),
            });
        };
        let (flip, next) = conjugate_gate(*gate, qubits, current)?;
        negative ^= flip;
        current = next;
    }
    Ok((negative, current))
}

/// The image of `string` under `circuit`, if it is `±Z_m`.
///
/// # Errors
/// As [`conjugate`].
pub fn diagonal_image(circuit: &Circuit, string: PauliString) -> Result<Option<Diagonal>> {
    let (negative, image) = conjugate(circuit, string)?;
    Ok((image.x == 0).then_some(Diagonal {
        mask: image.z,
        negative,
    }))
}

/// A circuit and the diagonal image of every string it was built for.
#[derive(Debug, Clone, PartialEq)]
pub struct Diagonalisation {
    /// The basis change: measure every qubit in `Z` after it.
    pub circuit: Circuit,
    /// The image of each input string, in input order.
    pub images: Vec<Diagonal>,
}

/// Apply `gate` to the circuit and to every tracked row.
fn push(
    circuit: &mut Circuit,
    rows: &mut [PauliString],
    gate: Gate,
    operands: &[usize],
) -> Result<()> {
    circuit.gate(gate, operands)?;
    for row in rows {
        *row = conjugate_gate(gate, operands, *row)?.1;
    }
    Ok(())
}

/// The Clifford circuit that maps every string of a commuting set to `±Z_m`.
///
/// # Errors
/// [`QError::InvalidInput`] when the strings do not all commute or one acts
/// outside the register; [`QError::Unsupported`] above 64 qubits;
/// [`QError::Internal`] if the finished circuit fails its own check.
pub fn diagonalise(qubits: usize, strings: &[PauliString]) -> Result<Diagonalisation> {
    if qubits > 64 {
        return Err(QError::Unsupported {
            what: format!("diagonalising Pauli strings on {qubits} qubits"),
            hint: Some("Pauli strings are two 64-bit masks".into()),
        });
    }
    if strings.iter().any(|s| !within(qubits, s)) {
        return Err(invalid(format!(
            "a string acts outside the register of {qubits} qubits"
        )));
    }

    // Step 1: full row reduction on the x part.
    let mut rows = strings.to_vec();
    let mut pivot_of_row = vec![false; rows.len()];
    let mut pivots: Vec<(usize, usize)> = Vec::new();
    for q in 0..qubits {
        let bit = 1u64 << q;
        let Some(r) = (0..rows.len()).find(|&r| !pivot_of_row[r] && rows[r].x & bit != 0) else {
            continue;
        };
        pivot_of_row[r] = true;
        pivots.push((r, q));
        let pivot = rows[r];
        for (other, row) in rows.iter_mut().enumerate() {
            if other != r && row.x & bit != 0 {
                row.x ^= pivot.x;
                row.z ^= pivot.z;
            }
        }
    }
    // The reduced rows generate the same group, so they commute exactly when
    // the inputs do; only pairs involving a pivot row can fail.
    for &(r, _) in &pivots {
        if rows.iter().any(|row| !rows[r].commutes(row)) {
            return Err(invalid(
                "the strings do not all commute, so no single basis measures them".into(),
            ));
        }
    }

    let mut circuit = Circuit::new(qubits, 0)?;
    let mut basis: Vec<PauliString> = pivots.iter().map(|&(r, _)| rows[r]).collect();
    // Step 2: clear the x part off the pivot qubit.
    for (i, &(_, q)) in pivots.iter().enumerate() {
        let mut extra = basis[i].x & !(1u64 << q);
        while extra != 0 {
            let t = extra.trailing_zeros() as usize;
            extra &= extra - 1;
            push(&mut circuit, &mut basis, Gate::Cx, &[q, t])?;
        }
    }
    // Step 3: clear the z part.
    for (i, &(_, q)) in pivots.iter().enumerate() {
        let mut z = basis[i].z;
        while z != 0 {
            let t = z.trailing_zeros() as usize;
            z &= z - 1;
            if t == q {
                push(&mut circuit, &mut basis, Gate::Sdg, &[q])?;
            } else {
                push(&mut circuit, &mut basis, Gate::Cz, &[q, t])?;
            }
        }
    }
    // Step 4: X to Z on the pivot qubits.
    for &(_, q) in &pivots {
        push(&mut circuit, &mut basis, Gate::H, &[q])?;
    }

    let mut images = Vec::with_capacity(strings.len());
    for string in strings {
        let Some(diagonal) = diagonal_image(&circuit, *string)? else {
            return Err(internal(format!(
                "the diagonalising circuit left {} off the diagonal",
                string.label(qubits)
            )));
        };
        images.push(diagonal);
    }
    Ok(Diagonalisation { circuit, images })
}

/// The single-qubit basis change for a qubit-wise commuting set: `H` where
/// `basis` holds an `X`, `S†` then `H` where it holds a `Y`, nothing where it
/// holds a `Z` or the identity.
///
/// # Errors
/// [`QError::InvalidInput`] when `basis` acts outside the register.
pub fn local_basis_change(qubits: usize, basis: PauliString) -> Result<Circuit> {
    if !within(qubits, &basis) {
        return Err(invalid(format!(
            "the measurement basis acts outside the register of {qubits} qubits"
        )));
    }
    let mut circuit = Circuit::new(qubits, 0)?;
    for q in 0..qubits.min(64) {
        match basis.at(q) {
            Pauli::X => {
                circuit.gate(Gate::H, &[q])?;
            }
            Pauli::Y => {
                circuit.gate(Gate::Sdg, &[q])?;
                circuit.gate(Gate::H, &[q])?;
            }
            Pauli::I | Pauli::Z => {}
        }
    }
    Ok(circuit)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn string(label: &str) -> PauliString {
        label
            .chars()
            .enumerate()
            .fold(PauliString::IDENTITY, |acc, (q, c)| {
                let p = match c {
                    'X' => Pauli::X,
                    'Y' => Pauli::Y,
                    'Z' => Pauli::Z,
                    _ => Pauli::I,
                };
                join(acc, PauliString::single(q, p))
            })
    }

    /// The images this module is built on, written out from the definitions
    /// `H = (X+Z)/√2`, `S = diag(1, i)`, `CX`, `CZ`.
    #[test]
    fn textbook_images() {
        let c = |gate, operands: &[usize], label: &str| {
            let (negative, image) = conjugate_gate(gate, operands, string(label)).unwrap();
            format!("{}{}", if negative { "-" } else { "+" }, image.label(2))
        };
        assert_eq!(c(Gate::H, &[0], "XI"), "+ZI");
        assert_eq!(c(Gate::H, &[0], "YI"), "-YI");
        assert_eq!(c(Gate::S, &[0], "XI"), "+YI");
        assert_eq!(c(Gate::S, &[0], "YI"), "-XI");
        assert_eq!(c(Gate::Sdg, &[0], "YI"), "+XI");
        assert_eq!(c(Gate::Cx, &[0, 1], "XI"), "+XX");
        assert_eq!(c(Gate::Cx, &[0, 1], "IZ"), "+ZZ");
        // X_c Z_t → (X_c X_t)(Z_c Z_t) = (XZ)⊗(XZ) = (−iY)⊗(−iY) = −YY.
        assert_eq!(c(Gate::Cx, &[0, 1], "XZ"), "-YY");
        assert_eq!(c(Gate::Cz, &[0, 1], "XI"), "+XZ");
        // X_a X_b → (X_a Z_b)(Z_a X_b) = (XZ)⊗(ZX) = (−iY)⊗(iY) = YY.
        assert_eq!(c(Gate::Cz, &[0, 1], "XX"), "+YY");
        assert_eq!(c(Gate::Swap, &[0, 1], "XZ"), "+ZX");
        assert!(conjugate_gate(Gate::T, &[0], string("XI")).is_err());
        assert!(conjugate_gate(Gate::Cx, &[0, 0], string("XI")).is_err());
        assert!(conjugate_gate(Gate::H, &[0, 1], string("XI")).is_err());
    }

    #[test]
    fn a_bell_basis_is_diagonalised() {
        // XX, ZZ and their product −YY commute; no single-qubit basis
        // measures all three.
        let set = [string("XX"), string("ZZ"), string("YY")];
        let out = diagonalise(2, &set).unwrap();
        for (s, image) in set.iter().zip(&out.images) {
            assert_eq!(
                diagonal_image(&out.circuit, *s).unwrap(),
                Some(*image),
                "{}",
                s.label(2)
            );
        }
        // The three images multiply to −1: XX·ZZ = −YY.
        let product_mask = out.images[0].mask ^ out.images[1].mask;
        assert_eq!(product_mask, out.images[2].mask);
        assert_ne!(
            out.images[0].negative ^ out.images[1].negative,
            out.images[2].negative
        );
    }

    #[test]
    fn anticommuting_strings_are_refused() {
        assert!(matches!(
            diagonalise(2, &[string("XI"), string("ZI")]),
            Err(QError::InvalidInput { .. })
        ));
        assert!(diagonalise(1, &[string("IX")]).is_err());
        assert!(diagonalise(65, &[]).is_err());
        assert!(local_basis_change(1, string("IX")).is_err());
    }

    #[test]
    fn the_local_basis_change_maps_its_basis_to_z() {
        let basis = string("XYZI");
        let circuit = local_basis_change(4, basis).unwrap();
        assert_eq!(
            diagonal_image(&circuit, basis).unwrap(),
            Some(Diagonal {
                mask: 0b0111,
                negative: false
            })
        );
        assert_eq!(diagonal_image(&circuit, string("ZIII")).unwrap(), None);
    }
}
