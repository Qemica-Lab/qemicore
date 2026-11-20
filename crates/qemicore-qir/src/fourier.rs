//! The quantum Fourier transform and its inverse.
//!
//! # Convention
//!
//! On `t` qubits holding the integer `x`, qubit `j` its bit `j`:
//!
//! ```text
//! QFT |x⟩ = 2^{-t/2} Σ_y e^{2πi·xy/2^t} |y⟩
//! ```
//!
//! and the inverse has the conjugate phase. This is the transform a phase
//! estimation undoes: a register in `2^{-t/2} Σ_y e^{2πi·φy}|y⟩` with
//! `2^t·φ` an integer is `QFT|2^t·φ⟩`.
//!
//! # The lowering
//!
//! The textbook circuit, exact, with no approximation of small rotations:
//! from the most significant qubit down, a Hadamard on qubit `j` and then a
//! controlled phase `π/2^{j-i}` from every lower qubit `i`; finally the swaps
//! that reverse the register. A controlled phase `θ` is `Phase(θ/2)` on both
//! qubits, `CX`, `Phase(-θ/2)` on the target, `CX` — an identity with no
//! global phase. That is `t` Hadamards, `t(t-1)/2` controlled phases and
//! `⌊t/2⌋` swaps. The inverse is the adjoint circuit.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};

use crate::circuit::{Circuit, Gate};
use crate::control;
use crate::program::{Counts, Layout, admit, append_mapped};

/// Largest register transformed: beyond it the smallest rotation angle,
/// `π/2^{t-1}`, is below the resolution of a double near `π`.
pub const MAX_BITS: usize = 52;

/// The Fourier transform on `bits` qubits, as a node.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Fourier {
    bits: usize,
    inverse: bool,
}

impl Fourier {
    /// The transform on `bits` qubits, or its inverse.
    ///
    /// # Errors
    /// [`QError::Unsupported`] above [`MAX_BITS`].
    pub fn new(bits: usize, inverse: bool) -> Result<Self> {
        if bits > MAX_BITS {
            return Err(QError::Unsupported {
                what: format!("an exact Fourier transform on {bits} qubits"),
                hint: Some(format!(
                    "the exact transform stops at {MAX_BITS} qubits, where its smallest \
                     rotation leaves double precision"
                )),
            });
        }
        Ok(Self { bits, inverse })
    }

    /// Size of the register.
    #[must_use]
    pub const fn bits(&self) -> usize {
        self.bits
    }

    /// Whether this is the inverse transform.
    #[must_use]
    pub const fn inverse(&self) -> bool {
        self.inverse
    }

    fn forward(&self) -> Result<Circuit> {
        let t = self.bits;
        let mut circuit = Circuit::new(t, 0)?;
        for j in (0..t).rev() {
            circuit.gate(Gate::H, &[j])?;
            for i in (0..j).rev() {
                // π / 2^{j-i}, halved for the two-CX form of a controlled phase.
                let half = std::f64::consts::PI / (1u64 << (j - i + 1)) as f64;
                circuit.gate(Gate::Phase(half), &[i])?;
                circuit.gate(Gate::Phase(half), &[j])?;
                circuit.gate(Gate::Cx, &[i, j])?;
                circuit.gate(Gate::Phase(-half), &[j])?;
                circuit.gate(Gate::Cx, &[i, j])?;
            }
        }
        for j in 0..t / 2 {
            circuit.gate(Gate::Swap, &[j, t - 1 - j])?;
        }
        Ok(circuit)
    }

    /// Append the transform on `qubits`, least significant first.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] when `qubits` does not name the register;
    /// [`QError::MemoryExceeded`] or [`QError::Cancelled`] as [`admit`]
    /// refuses.
    pub fn emit(&self, ctx: &Ctx, circuit: &mut Circuit, qubits: &[usize]) -> Result<()> {
        if qubits.len() != self.bits {
            return Err(QError::InvalidInput {
                field: "fourier.qubits".into(),
                message: format!(
                    "{} qubits given for a register of {}",
                    qubits.len(),
                    self.bits
                ),
            });
        }
        let t = self.bits as u64;
        admit(ctx, t + 5 * t * t.saturating_sub(1) / 2 + t / 2)?;
        let mut local = self.forward()?;
        if self.inverse {
            local = local.adjoint()?;
        }
        append_mapped(circuit, &local, qubits)
    }

    /// The registers: the transformed qubits as the system, then the control
    /// if any.
    #[must_use]
    pub fn layout(&self, controlled: bool) -> Layout {
        Layout::new(self.bits, 0, controlled, 0, 0)
    }

    /// The structural counts. Controlled gate by gate, the two CX gates of
    /// each controlled phase and the one CX each swap keeps become Toffolis.
    #[must_use]
    pub fn counts(&self, controlled: bool) -> Counts {
        let t = self.bits as u64;
        Counts {
            fourier: 1,
            toffoli: if controlled {
                t * t.saturating_sub(1) + t / 2
            } else {
                0
            },
            ..Counts::default()
        }
    }

    /// Lower to a circuit on the qubits of [`Self::layout`].
    ///
    /// # Errors
    /// As [`Self::emit`].
    pub fn lower(&self, ctx: &Ctx, controlled: bool) -> Result<Circuit> {
        let mut plain = Circuit::new(self.bits, 0)?;
        let qubits: Vec<usize> = (0..self.bits).collect();
        self.emit(ctx, &mut plain, &qubits)?;
        if controlled {
            control::controlled(ctx, &plain)
        } else {
            Ok(plain)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::unitary;
    use qemicore_ops::Complex;

    /// The definition, entry by entry.
    fn definition(bits: usize, inverse: bool, row: usize, col: usize) -> Complex {
        let dim = 1usize << bits;
        let sign = if inverse { -1.0 } else { 1.0 };
        let angle = sign * std::f64::consts::TAU * ((row * col) % dim) as f64 / dim as f64;
        Complex::new(angle.cos(), angle.sin()).scale(1.0 / (dim as f64).sqrt())
    }

    #[test]
    fn the_circuit_is_the_transform_of_the_definition_with_no_phase_to_spare() {
        let ctx = Ctx::new();
        for bits in 0..=5 {
            for inverse in [false, true] {
                let node = Fourier::new(bits, inverse).unwrap();
                let u = unitary::matrix(&ctx, &node.lower(&ctx, false).unwrap()).unwrap();
                for row in 0..u.rows() {
                    for col in 0..u.cols() {
                        let want = definition(bits, inverse, row, col);
                        assert!(
                            (u.get(row, col) - want).abs() < 1e-13,
                            "{bits} bits, inverse {inverse}, ({row}, {col})"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn the_controlled_transform_acts_only_under_its_control() {
        let ctx = Ctx::new();
        let node = Fourier::new(3, false).unwrap();
        let circuit = node.lower(&ctx, true).unwrap();
        assert_eq!(circuit.qubits(), 4);
        assert_eq!(
            circuit.count(|g| g.arity() == 3) as u64,
            node.counts(true).toffoli
        );
        let u = unitary::matrix(&ctx, &circuit).unwrap();
        for row in 0..16usize {
            for col in 0..16usize {
                let want = match (row >= 8, col >= 8) {
                    (false, false) if row == col => Complex::ONE,
                    (true, true) => definition(3, false, row - 8, col - 8),
                    _ => Complex::ZERO,
                };
                assert!((u.get(row, col) - want).abs() < 1e-13);
            }
        }
    }

    #[test]
    fn gate_counts_are_the_textbook_ones_and_refusals_hold() {
        let ctx = Ctx::new();
        let circuit = Fourier::new(6, false).unwrap().lower(&ctx, false).unwrap();
        assert_eq!(circuit.count(|g| g == Gate::H), 6);
        assert_eq!(circuit.count(|g| g == Gate::Cx), 2 * 15);
        assert_eq!(circuit.count(|g| g == Gate::Swap), 3);
        assert!(matches!(
            Fourier::new(MAX_BITS + 1, false),
            Err(QError::Unsupported { .. })
        ));
        let node = Fourier::new(3, true).unwrap();
        let mut target = Circuit::new(4, 0).unwrap();
        assert!(node.emit(&ctx, &mut target, &[0, 1]).is_err());
        let small = Ctx::new().with_memory_limit(64);
        assert!(matches!(
            node.lower(&small, false),
            Err(QError::MemoryExceeded { .. })
        ));
    }
}
