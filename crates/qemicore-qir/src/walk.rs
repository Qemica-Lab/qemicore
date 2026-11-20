//! The qubitization walk operator of an LCU block encoding.
//!
//! # The operator
//!
//! With `|L⟩ = PREPARE|0⟩` and SELECT as in [`crate::block_encoding`]:
//!
//! ```text
//! W = (2|L⟩⟨L| - 1) ⊗ 1 · SELECT
//! ```
//!
//! SELECT is applied first. For every eigenpair `H|k⟩ = E_k|k⟩` the plane
//! spanned by `|L⟩|k⟩` and `W|L⟩|k⟩` is invariant, and on it `W` is a
//! rotation with eigenvalues `e^{±i·arccos(E_k/λ)}` (Low and Chuang 2019;
//! the form here is that of Babbush *et al.* 2018). Phase estimation on `W`
//! therefore reads `arccos(E_k/λ)` with no Trotter error at all: the walk is
//! an exact function of `H`.
//!
//! # The lowering
//!
//! ```text
//! SELECT
//! PREPARE†
//! X on every selection qubit, Z-on-all-ones over them, X again   = 1 - 2|0⟩⟨0|
//! PREPARE
//! global phase π                                                  = 2|0⟩⟨0| - 1
//! ```
//!
//! The multiply controlled `Z` is the clean ladder of
//! [`crate::multi_control`], on the scratch qubits SELECT has just returned.
//! The sign that turns `1 - 2|0⟩⟨0|` into the reflection the theorem is about
//! is a global phase of `π`, and it is recorded: dropped, the walk would be
//! `-W`, whose eigenphases are shifted by `π` and read as `-E_k`.
//!
//! A Hamiltonian of one term has no selection register; the reflection is
//! then the scalar one and `W` is SELECT alone.
//!
//! # Control
//!
//! `PREPARE` and its adjoint are left uncontrolled, since they cancel when
//! the reflection between them is off. SELECT takes the control as the root
//! flag of its tree walk, the reflection takes it as one more control of its
//! `Z`, and the phase `π` becomes `Z` on the control.

use qemicore_common::Result;
use qemicore_common::ctx::Ctx;
use qemicore_ops::PauliSum;

use crate::block_encoding::LcuBlockEncoding;
use crate::circuit::{Circuit, Gate};
use crate::multi_control::{self, Kind};
use crate::program::{Counts, Layout, Lowered, Role};

/// The walk operator of one block encoding, as a node.
#[derive(Debug, Clone, PartialEq)]
pub struct QubitizationWalk {
    encoding: LcuBlockEncoding,
}

impl QubitizationWalk {
    /// The walk operator of `encoding`.
    #[must_use]
    pub const fn new(encoding: LcuBlockEncoding) -> Self {
        Self { encoding }
    }

    /// The block encoding the walk is built from, with its operator and its
    /// normalisation `λ`.
    #[must_use]
    pub const fn encoding(&self) -> &LcuBlockEncoding {
        &self.encoding
    }

    /// The eigenphase the walk carries for an eigenvalue `energy` of the
    /// encoded operator: `arccos(energy/λ)`, in `[0, π]`. The walk has this
    /// phase and its negative.
    #[must_use]
    pub fn eigenphase(&self, energy: f64) -> f64 {
        (energy / self.encoding.normalisation()).acos()
    }

    /// The number of qubits the reflection's `Z` acts on.
    fn reflected(&self, controlled: bool) -> usize {
        let selection = self.encoding.select().selection();
        if selection == 0 {
            0
        } else {
            selection + usize::from(controlled)
        }
    }

    /// The registers: those of the block encoding. The reflection needs no
    /// scratch beyond what SELECT already has.
    #[must_use]
    pub fn layout(&self, controlled: bool) -> Layout {
        self.encoding.layout(controlled)
    }

    /// The structural counts: one SELECT, PREPARE and its adjoint, and one
    /// reflection when there is a selection register to reflect.
    #[must_use]
    pub fn counts(&self, controlled: bool) -> Counts {
        let reflected = self.reflected(controlled);
        Counts {
            prepare: 2,
            select: 1,
            reflection: u64::from(reflected > 0),
            toffoli: self.encoding.select().toffolis(controlled)
                + multi_control::toffolis(reflected.saturating_sub(1)),
            ..Counts::default()
        }
    }

    /// Lower to a circuit on the qubits of [`Self::layout`].
    ///
    /// # Errors
    /// [`qemicore_common::QError::Unsupported`] when the circuit would pass
    /// the gate ceiling; [`qemicore_common::QError::MemoryExceeded`];
    /// [`qemicore_common::QError::Cancelled`].
    pub fn lower(&self, ctx: &Ctx, controlled: bool) -> Result<Circuit> {
        let layout = self.layout(controlled);
        let selection = layout.qubits_of(Role::Selection);
        let scratch = layout.qubits_of(Role::Scratch);
        let mut circuit = Circuit::new(layout.qubits(), 0)?;
        self.encoding
            .select()
            .emit(ctx, &mut circuit, &selection, layout.control(), &scratch)?;
        let Some((&target, rest)) = selection.split_last() else {
            return Ok(circuit);
        };
        let prepare = self.encoding.prepare();
        prepare.emit(ctx, &mut circuit, &selection, true)?;
        for &q in &selection {
            circuit.gate(Gate::X, &[q])?;
        }
        let mut controls = rest.to_vec();
        controls.extend(layout.control());
        multi_control::emit(&mut circuit, &controls, target, Kind::Z, &scratch)?;
        for &q in &selection {
            circuit.gate(Gate::X, &[q])?;
        }
        prepare.emit(ctx, &mut circuit, &selection, false)?;
        match layout.control() {
            None => circuit.add_global_phase(std::f64::consts::PI)?,
            Some(c) => {
                circuit.gate(Gate::Z, &[c])?;
            }
        }
        Ok(circuit)
    }
}

/// Build and lower the qubitization walk operator of `operator`.
///
/// The selection and scratch registers of the returned layout start in
/// `|0⟩`; `PREPARE` (see [`LcuBlockEncoding::prepare`]) takes the selection
/// register to the state the walk's invariant planes are built on.
///
/// # Errors
/// As [`LcuBlockEncoding::new`] and [`QubitizationWalk::lower`].
pub fn run(ctx: &Ctx, operator: &PauliSum) -> Result<Lowered> {
    let walk = QubitizationWalk::new(LcuBlockEncoding::new(operator)?);
    Ok(Lowered {
        layout: walk.layout(false),
        counts: walk.counts(false),
        circuit: walk.lower(ctx, false)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use qemicore_common::QError;
    use qemicore_ops::{Complex, Pauli, PauliString};

    fn operator(terms: usize) -> PauliSum {
        let mut h = PauliSum::new(3).unwrap();
        let paulis = [Pauli::X, Pauli::Z, Pauli::Y];
        for l in 0..terms {
            let string = PauliString::single(l % 3, paulis[(l / 3) % 3]);
            h.add(string, Complex::real(0.1 + 0.2 * l as f64));
        }
        h
    }

    #[test]
    fn the_reflection_reuses_the_scratch_of_select_and_is_counted() {
        let ctx = Ctx::new();
        for terms in [1, 2, 3, 5, 9] {
            let walk = QubitizationWalk::new(LcuBlockEncoding::new(&operator(terms)).unwrap());
            for controlled in [false, true] {
                let circuit = walk.lower(&ctx, controlled).unwrap();
                assert_eq!(circuit.qubits(), walk.layout(controlled).qubits());
                assert_eq!(
                    circuit.count(|g| g.arity() == 3) as u64,
                    walk.counts(controlled).toffoli,
                    "{terms} terms, controlled {controlled}"
                );
            }
            let counts = walk.counts(false);
            assert_eq!((counts.prepare, counts.select), (2, 1));
            assert_eq!(counts.reflection, u64::from(terms > 1));
        }
    }

    #[test]
    fn the_sign_of_the_reflection_is_carried_as_a_phase() {
        let ctx = Ctx::new();
        let walk = QubitizationWalk::new(LcuBlockEncoding::new(&operator(3)).unwrap());
        let plain = walk.lower(&ctx, false).unwrap();
        assert!((plain.global_phase() - std::f64::consts::PI).abs() < 1e-15);
        let controlled = walk.lower(&ctx, true).unwrap();
        assert!(controlled.global_phase().abs() < 1e-15);
        let control = walk.layout(true).control().unwrap();
        let last = controlled.instructions().last().unwrap();
        assert_eq!(last.qubits(), &[control]);
        // One term: no selection register, no reflection, no phase.
        let single = QubitizationWalk::new(LcuBlockEncoding::new(&operator(1)).unwrap());
        assert!(single.lower(&ctx, false).unwrap().global_phase().abs() < 1e-15);
    }

    #[test]
    fn the_eigenphase_is_the_arccosine_of_the_scaled_energy() {
        let walk = QubitizationWalk::new(LcuBlockEncoding::new(&operator(2)).unwrap());
        let lambda = walk.encoding().normalisation();
        assert!(walk.eigenphase(lambda).abs() < 1e-7);
        assert!((walk.eigenphase(0.0) - std::f64::consts::FRAC_PI_2).abs() < 1e-15);
        assert!((walk.eigenphase(-lambda) - std::f64::consts::PI).abs() < 1e-7);
    }

    #[test]
    fn refusals_pass_through() {
        let ctx = Ctx::new();
        assert!(matches!(
            run(&ctx, &PauliSum::new(2).unwrap()),
            Err(QError::InvalidInput { .. })
        ));
        ctx.cancel_token().cancel();
        assert!(matches!(
            run(&ctx, &operator(3)),
            Err(QError::Cancelled { .. })
        ));
    }
}
