//! The LCU block encoding of a Pauli sum, built and lowered.
//!
//! This is the *constructive* object: a circuit whose top-left block is the
//! operator. The cost models of published encodings — Toffoli counts read off
//! formulas, with no circuit behind them — are a different thing and live in
//! `qemicore_resource::encoding`.
//!
//! # The encoding
//!
//! For a Hermitian `H = Σ_l α_l P_l` with real `α_l`, taken in the canonical
//! order of the sum, and `λ = Σ_l |α_l|`:
//!
//! ```text
//! PREPARE |0⟩      = Σ_l √(|α_l|/λ) |l⟩ = |L⟩
//! SELECT           = Σ_l |l⟩⟨l| ⊗ sign(α_l) P_l
//! U                = PREPARE† · SELECT · PREPARE
//! (⟨0|⊗1) U (|0⟩⊗1) = Σ_l (|α_l|/λ) sign(α_l) P_l = H/λ
//! ```
//!
//! The sign of a coefficient goes into SELECT, so PREPARE has non-negative
//! amplitudes and SELECT stays Hermitian and self-inverse. The selection
//! register is `m = ⌈log₂ L⌉` qubits; the indices past the last term carry
//! zero amplitude. An identity term is an ordinary term whose string touches
//! nothing, so the scalar offset of `H` is encoded with it and `λ` includes
//! its magnitude — an energy read from this encoding needs no offset added
//! back.
//!
//! PREPARE is the rotation tree of [`crate::state_prep`], SELECT the tree
//! walk of [`crate::select`]. The circuit is the block encoding **exactly**:
//! no approximation enters, and the scratch qubits of SELECT return to `|0⟩`.
//!
//! # Control
//!
//! Only SELECT is controlled. With the control off, `PREPARE†·PREPARE` is the
//! identity, so the controlled circuit is `|0⟩⟨0|⊗1 + |1⟩⟨1|⊗U`.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_ops::{PauliString, PauliSum};

use crate::circuit::Circuit;
use crate::pauli_rotation::real_terms;
use crate::program::{Counts, Layout, Lowered, Role};
use crate::select::Select;
use crate::state_prep::Prepare;

/// The LCU block encoding of one Pauli sum, as a node.
#[derive(Debug, Clone, PartialEq)]
pub struct LcuBlockEncoding {
    operator: PauliSum,
    terms: Vec<(PauliString, f64)>,
    normalisation: f64,
    prepare: Prepare,
    select: Select,
}

impl LcuBlockEncoding {
    /// The block encoding of `operator`.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for an operator with no terms or with
    /// coefficients that sum to zero in magnitude — there is nothing to
    /// normalise by — and what [`real_terms`] refuses: an operator that is
    /// not Hermitian, not finite, or acts outside its register.
    /// [`QError::Unsupported`] for more terms than a state preparation holds.
    pub fn new(operator: &PauliSum) -> Result<Self> {
        let terms = real_terms(operator)?;
        if terms.is_empty() {
            return Err(QError::InvalidInput {
                field: "block_encoding.operator".into(),
                message: "the zero operator has no normalisation to encode it under".into(),
            });
        }
        let weights: Vec<f64> = terms.iter().map(|t| t.1.abs()).collect();
        let (prepare, normalisation) = Prepare::from_weights(&weights)?;
        let select = Select::new(
            operator.qubits(),
            terms.iter().map(|&(s, c)| (s, c < 0.0)).collect(),
        )?;
        Ok(Self {
            operator: operator.clone(),
            terms,
            normalisation,
            prepare,
            select,
        })
    }

    /// The operator `H` that is encoded.
    #[must_use]
    pub const fn operator(&self) -> &PauliSum {
        &self.operator
    }

    /// The strings and real coefficients of `H`, in selection-index order.
    #[must_use]
    pub fn terms(&self) -> &[(PauliString, f64)] {
        &self.terms
    }

    /// The normalisation `λ = Σ_l |α_l|`: the encoded block is `H/λ`.
    #[must_use]
    pub const fn normalisation(&self) -> f64 {
        self.normalisation
    }

    /// PREPARE: the state `Σ_l √(|α_l|/λ) |l⟩` on the selection register.
    #[must_use]
    pub const fn prepare(&self) -> &Prepare {
        &self.prepare
    }

    /// SELECT over the signed strings of `H`.
    #[must_use]
    pub const fn select(&self) -> &Select {
        &self.select
    }

    /// The registers: system, selection, the control if any, and the scratch
    /// qubits of SELECT.
    #[must_use]
    pub fn layout(&self, controlled: bool) -> Layout {
        self.select.layout(controlled)
    }

    /// The structural counts: PREPARE and its adjoint, one SELECT.
    #[must_use]
    pub fn counts(&self, controlled: bool) -> Counts {
        Counts {
            prepare: 2,
            select: 1,
            toffoli: self.select.toffolis(controlled),
            ..Counts::default()
        }
    }

    /// Lower to a circuit on the qubits of [`Self::layout`].
    ///
    /// # Errors
    /// [`QError::Unsupported`] when the circuit would pass the gate ceiling;
    /// [`QError::MemoryExceeded`]; [`QError::Cancelled`].
    pub fn lower(&self, ctx: &Ctx, controlled: bool) -> Result<Circuit> {
        let layout = self.layout(controlled);
        let selection = layout.qubits_of(Role::Selection);
        let mut circuit = Circuit::new(layout.qubits(), 0)?;
        self.prepare.emit(ctx, &mut circuit, &selection, false)?;
        self.select.emit(
            ctx,
            &mut circuit,
            &selection,
            layout.control(),
            &layout.qubits_of(Role::Scratch),
        )?;
        self.prepare.emit(ctx, &mut circuit, &selection, true)?;
        Ok(circuit)
    }
}

/// Build and lower the LCU block encoding of `operator`.
///
/// The circuit `U` satisfies `(⟨0|⊗1) U (|0⟩⊗1) = operator/λ` exactly, with
/// `⟨0|` on the selection and scratch registers of the returned layout and
/// `λ` the one-norm of the coefficients.
///
/// # Errors
/// As [`LcuBlockEncoding::new`] and [`LcuBlockEncoding::lower`].
pub fn run(ctx: &Ctx, operator: &PauliSum) -> Result<Lowered> {
    let encoding = LcuBlockEncoding::new(operator)?;
    Ok(Lowered {
        layout: encoding.layout(false),
        counts: encoding.counts(false),
        circuit: encoding.lower(ctx, false)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use qemicore_ops::{Complex, Pauli};

    fn operator() -> PauliSum {
        let mut h = PauliSum::new(2).unwrap();
        h.add(PauliString::single(0, Pauli::X), Complex::real(0.5));
        h.add(PauliString::single(1, Pauli::Z), Complex::real(-1.5));
        h.add(PauliString::IDENTITY, Complex::real(0.25));
        h
    }

    #[test]
    fn the_normalisation_is_the_one_norm_and_signs_go_to_select() {
        let encoding = LcuBlockEncoding::new(&operator()).unwrap();
        assert!((encoding.normalisation() - 2.25).abs() < 1e-15);
        assert!((encoding.normalisation() - operator().one_norm()).abs() < 1e-15);
        assert!(encoding.prepare().amplitudes().iter().all(|a| *a >= 0.0));
        let negated: Vec<bool> = encoding.select().terms().iter().map(|t| t.1).collect();
        let expected: Vec<bool> = encoding.terms().iter().map(|t| t.1 < 0.0).collect();
        assert_eq!(negated, expected);
        assert_eq!(negated.iter().filter(|n| **n).count(), 1);
        // Three terms: two selection qubits, the fourth index empty.
        assert_eq!(encoding.select().selection(), 2);
        assert!(encoding.prepare().amplitudes()[3].abs() < 1e-300);
    }

    #[test]
    fn structure_is_reported_without_lowering() {
        let encoding = LcuBlockEncoding::new(&operator()).unwrap();
        let counts = encoding.counts(false);
        assert_eq!((counts.prepare, counts.select), (2, 1));
        let layout = encoding.layout(true);
        assert_eq!(layout.range(Role::System), 0..2);
        assert_eq!(layout.range(Role::Selection), 2..4);
        assert_eq!(layout.control(), Some(4));
        assert_eq!(layout.range(Role::Scratch), 5..7);
    }

    #[test]
    fn operators_that_cannot_be_encoded_are_refused() {
        let ctx = Ctx::new();
        let empty = PauliSum::new(2).unwrap();
        assert!(matches!(
            run(&ctx, &empty),
            Err(QError::InvalidInput { .. })
        ));
        let mut zero = PauliSum::new(2).unwrap();
        zero.add(PauliString::single(0, Pauli::X), Complex::ZERO);
        assert!(matches!(run(&ctx, &zero), Err(QError::InvalidInput { .. })));
        let mut complex = operator();
        complex.add(PauliString::single(0, Pauli::Y), Complex::I);
        assert!(matches!(
            run(&ctx, &complex),
            Err(QError::Unsupported { .. })
        ));
        let small = Ctx::new().with_memory_limit(256);
        assert!(matches!(
            run(&small, &operator()),
            Err(QError::MemoryExceeded { .. })
        ));
        ctx.cancel_token().cancel();
        assert!(matches!(
            run(&ctx, &operator()),
            Err(QError::Cancelled { .. })
        ));
    }
}
