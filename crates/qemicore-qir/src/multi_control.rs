//! Multiply controlled `X` and `Z` over the Toffoli, CX and one-qubit set.
//!
//! # The ancilla scheme
//!
//! A clean ladder, the compute–act–uncompute construction with work qubits
//! of Nielsen and Chuang, Sec. 4.3, in the family Barenco *et al.*, Phys.
//! Rev. A 52, 3457 (1995) analyse. With `k ≥ 3` controls `c_0 … c_{k-1}` and `k - 2` clean
//! scratch qubits `s_0 … s_{k-3}`:
//!
//! ```text
//! s_0 = c_0 ∧ c_1            one Toffoli
//! s_i = s_{i-1} ∧ c_{i+1}    one Toffoli each, i = 1 … k-3
//! act on the target under s_{k-3} and c_{k-1}   one CCX or CCZ
//! uncompute the ladder       k - 2 Toffolis
//! ```
//!
//! That is `2k - 3` Toffoli-class gates and `k - 2` scratch qubits, each
//! returned to `|0⟩` exactly, so the gate is the multiply controlled Pauli on
//! the subspace where the scratch register is zero and no phase is left
//! behind. Zero, one and two controls are the gates `X`/`Z`, `CX`/`CZ` and
//! `CCX`/`CCZ` themselves and take no scratch.
//!
//! The scratch qubits must be clean. A ladder on borrowed (dirty) qubits is a
//! different construction with about twice the Toffolis and is not offered.

use qemicore_common::{QError, Result};

use crate::circuit::{Circuit, Gate};
use crate::program::{Counts, Layout, Role};

/// The Pauli a multiply controlled gate applies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// Flip the target.
    X,
    /// Negate the amplitude where the target and every control are `|1⟩`.
    Z,
}

/// Clean scratch qubits the ladder takes for `controls` controls.
#[must_use]
pub const fn scratch(controls: usize) -> usize {
    controls.saturating_sub(2)
}

/// Toffoli-class gates the ladder emits for `controls` controls.
#[must_use]
pub const fn toffolis(controls: usize) -> u64 {
    match controls {
        0 | 1 => 0,
        2 => 1,
        k => 2 * (k as u64) - 3,
    }
}

/// Append a multiply controlled `X` or `Z`.
///
/// Every control acts on `|1⟩`; a control on `|0⟩` is the caller's `X` before
/// and after.
///
/// # Errors
/// [`QError::InvalidInput`] when fewer than [`scratch`] scratch qubits are
/// given, or an operand is repeated or outside the register.
pub fn emit(
    circuit: &mut Circuit,
    controls: &[usize],
    target: usize,
    kind: Kind,
    scratch_qubits: &[usize],
) -> Result<()> {
    let (one, two, three) = match kind {
        Kind::X => (Gate::X, Gate::Cx, Gate::Ccx),
        Kind::Z => (Gate::Z, Gate::Cz, Gate::Ccz),
    };
    match *controls {
        [] => {
            circuit.gate(one, &[target])?;
        }
        [a] => {
            circuit.gate(two, &[a, target])?;
        }
        [a, b] => {
            circuit.gate(three, &[a, b, target])?;
        }
        _ => {
            let k = controls.len();
            if scratch_qubits.len() < scratch(k) {
                return Err(QError::InvalidInput {
                    field: "multi_control.scratch".into(),
                    message: format!(
                        "{k} controls take {} clean scratch qubits, {} given",
                        scratch(k),
                        scratch_qubits.len()
                    ),
                });
            }
            let s = &scratch_qubits[..k - 2];
            let mut ladder = Vec::with_capacity(k - 2);
            ladder.push([controls[0], controls[1], s[0]]);
            for i in 1..k - 2 {
                ladder.push([s[i - 1], controls[i + 1], s[i]]);
            }
            for step in &ladder {
                circuit.gate(Gate::Ccx, step)?;
            }
            circuit.gate(three, &[s[k - 3], controls[k - 1], target])?;
            for step in ladder.iter().rev() {
                circuit.gate(Gate::Ccx, step)?;
            }
        }
    }
    Ok(())
}

/// A multiply controlled `X` or `Z` as a node.
///
/// The system register holds the controls, qubits `0..controls`, and then the
/// target.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MultiControlled {
    controls: usize,
    kind: Kind,
}

impl MultiControlled {
    /// A gate with `controls` controls.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] when the gate with its scratch register would
    /// not fit a circuit.
    pub fn new(controls: usize, kind: Kind) -> Result<Self> {
        if controls >= crate::circuit::MAX_QUBITS / 2 {
            return Err(QError::InvalidInput {
                field: "multi_control.controls".into(),
                message: format!(
                    "{controls} controls and their scratch qubits exceed a register of {}",
                    crate::circuit::MAX_QUBITS
                ),
            });
        }
        Ok(Self { controls, kind })
    }

    /// The number of controls.
    #[must_use]
    pub const fn controls(&self) -> usize {
        self.controls
    }

    /// The controlled Pauli.
    #[must_use]
    pub const fn kind(&self) -> Kind {
        self.kind
    }

    /// The registers: controls and target as the system, then the further
    /// control if any, then the ladder's scratch qubits.
    #[must_use]
    pub fn layout(&self, controlled: bool) -> Layout {
        let k = self.controls + usize::from(controlled);
        Layout::new(self.controls + 1, 0, controlled, 0, scratch(k))
    }

    /// The structural counts: the ladder's Toffolis.
    #[must_use]
    pub fn counts(&self, controlled: bool) -> Counts {
        Counts {
            toffoli: toffolis(self.controls + usize::from(controlled)),
            ..Counts::default()
        }
    }

    /// Lower to a circuit on the qubits of [`Self::layout`]. A further control
    /// is one more rung of the ladder.
    ///
    /// # Errors
    /// Only what [`emit`] returns, which a layout built here does not provoke.
    pub fn lower(&self, controlled: bool) -> Result<Circuit> {
        let layout = self.layout(controlled);
        let mut controls: Vec<usize> = (0..self.controls).collect();
        controls.extend(layout.control());
        let mut circuit = Circuit::new(layout.qubits(), 0)?;
        emit(
            &mut circuit,
            &controls,
            self.controls,
            self.kind,
            &layout.qubits_of(Role::Scratch),
        )?;
        Ok(circuit)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::unitary;
    use qemicore_common::ctx::Ctx;
    use qemicore_ops::Complex;

    /// The definition, written out: a permutation or a sign on basis states.
    fn expected(kind: Kind, controls: usize, row: usize, col: usize) -> Complex {
        let all = (1usize << controls) - 1;
        let target = 1usize << controls;
        let active = col & all == all;
        match kind {
            Kind::X => {
                let image = if active { col ^ target } else { col };
                if row == image {
                    Complex::ONE
                } else {
                    Complex::ZERO
                }
            }
            Kind::Z => {
                if row != col {
                    Complex::ZERO
                } else if active && col & target != 0 {
                    -Complex::ONE
                } else {
                    Complex::ONE
                }
            }
        }
    }

    #[test]
    fn the_ladder_is_the_multiply_controlled_pauli_with_clean_scratch() {
        let ctx = Ctx::new();
        for kind in [Kind::X, Kind::Z] {
            for controls in 0..=5 {
                let node = MultiControlled::new(controls, kind).unwrap();
                let circuit = node.lower(false).unwrap();
                assert_eq!(circuit.qubits(), controls + 1 + scratch(controls));
                assert_eq!(
                    circuit.count(|g| g.arity() == 3) as u64,
                    node.counts(false).toffoli
                );
                let u = unitary::matrix(&ctx, &circuit).unwrap();
                let body = 1usize << (controls + 1);
                // Columns with the scratch register clean; the rows run over
                // the whole space, so a scratch qubit left dirty is an error.
                for col in 0..body {
                    for row in 0..u.rows() {
                        let want = if row < body {
                            expected(kind, controls, row, col)
                        } else {
                            Complex::ZERO
                        };
                        assert!(
                            (u.get(row, col) - want).abs() < 1e-14,
                            "{kind:?} with {controls} controls at ({row}, {col})"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn a_further_control_is_one_more_control() {
        let ctx = Ctx::new();
        for kind in [Kind::X, Kind::Z] {
            let node = MultiControlled::new(2, kind).unwrap();
            let circuit = node.lower(true).unwrap();
            assert_eq!(node.layout(true).control(), Some(3));
            assert_eq!(circuit.qubits(), 5);
            assert_eq!(node.counts(true).toffoli, 3);
            let u = unitary::matrix(&ctx, &circuit).unwrap();
            for col in 0..16usize {
                // Controls are qubits 0, 1 and 3; the target is qubit 2.
                let active = col & 0b1011 == 0b1011;
                let (image, sign) = match kind {
                    Kind::X if active => (col ^ 0b100, 1.0),
                    Kind::Z if active && col & 0b100 != 0 => (col, -1.0),
                    _ => (col, 1.0),
                };
                assert!((u.get(image, col) - Complex::real(sign)).abs() < 1e-14);
            }
        }
    }

    #[test]
    fn counts_follow_the_stated_formula_and_short_scratch_is_refused() {
        assert_eq!(toffolis(0), 0);
        assert_eq!(toffolis(1), 0);
        assert_eq!(toffolis(2), 1);
        assert_eq!(toffolis(3), 3);
        assert_eq!(toffolis(7), 11);
        assert_eq!(scratch(2), 0);
        assert_eq!(scratch(7), 5);
        let mut circuit = Circuit::new(6, 0).unwrap();
        assert!(emit(&mut circuit, &[0, 1, 2, 3], 4, Kind::X, &[5]).is_err());
        assert!(circuit.is_empty());
        assert!(MultiControlled::new(crate::circuit::MAX_QUBITS, Kind::X).is_err());
    }
}
