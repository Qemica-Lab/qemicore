//! Trotter–Suzuki product formulas for `exp(-iHt)` of a Pauli sum.
//!
//! # The formulas
//!
//! For `H = Σ_j c_j P_j` with real `c_j`, the terms taken in the canonical
//! order of the sum, and a step `δ = t / steps`:
//!
//! ```text
//! S_1(δ)  = Π_j exp(-i c_j δ P_j)                              first order
//! S_2(δ)  = Π_{j→} exp(-i c_j δ/2 P_j) · Π_{j←} exp(-i c_j δ/2 P_j)
//! S_2k(δ) = S_{2k-2}(u δ)² · S_{2k-2}((1-4u) δ) · S_{2k-2}(u δ)²,
//!           u = 1 / (4 - 4^{1/(2k-1)})                         Suzuki's recursion
//! ```
//!
//! and the evolution is `S(δ)^steps`. A formula of order `p` is in error by
//! `O(t·δ^p)`; the constant is a sum of nested commutators of the terms, and
//! the rigorous bound on it is `qemicore_resource::dynamics`, computed in the
//! same term order. The formula is exact when all terms commute.
//!
//! Each factor is lowered by [`crate::pauli_rotation`]. Adjacent factors of
//! the same term — the turning point of `S_2`, and the joins of the recursion
//! — are merged into one exponential, so a second-order step is `2L - 1`
//! exponentials for `L` terms and not `2L`. Steps are not merged with one
//! another: every step is the same circuit.
//!
//! # Phase and control
//!
//! An identity term `c·1` contributes the global phase `-c·t`, recorded on
//! the circuit. The controlled formula controls only the `Rz` of each
//! exponential and turns that phase into a phase gate on the control, so it
//! is `|0⟩⟨0|⊗1 + |1⟩⟨1|⊗S(δ)^steps` as an operator — what a phase estimation
//! over the evolution needs to read the energy with its offset.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_ops::{PauliString, PauliSum};

use crate::circuit::Circuit;
use crate::pauli_rotation::{emit, real_terms};
use crate::program::{Counts, Layout, Lowered, admit};

/// Highest order offered: Suzuki's recursion multiplies the length of a step
/// by five for every two orders.
pub const MAX_ORDER: u32 = 8;

/// Which formula, and how many steps.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Options {
    /// Order of the formula: 1, or an even number up to [`MAX_ORDER`].
    pub order: u32,
    /// Number of steps the evolution time is divided into.
    pub steps: u32,
}

impl Default for Options {
    fn default() -> Self {
        Self { order: 2, steps: 1 }
    }
}

/// A product formula for `exp(-i·H·time)`, as a node on the qubits of `H`.
#[derive(Debug, Clone, PartialEq)]
pub struct ProductFormula {
    hamiltonian: PauliSum,
    terms: Vec<(PauliString, f64)>,
    time: f64,
    options: Options,
}

/// One step of the formula as `(term, fraction of δ)` pairs, in circuit order.
fn suzuki(order: u32, fraction: f64, terms: usize, out: &mut Vec<(usize, f64)>) {
    match order {
        1 => out.extend((0..terms).map(|j| (j, fraction))),
        2 => {
            out.extend((0..terms).map(|j| (j, fraction / 2.0)));
            out.extend((0..terms).rev().map(|j| (j, fraction / 2.0)));
        }
        _ => {
            let u = 1.0 / (4.0 - 4.0_f64.powf(1.0 / f64::from(order - 1)));
            for scale in [u, u, 1.0 - 4.0 * u, u, u] {
                suzuki(order - 2, scale * fraction, terms, out);
            }
        }
    }
}

impl ProductFormula {
    /// The formula `options` names for `exp(-i·hamiltonian·time)`.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for a time that is not finite, zero steps, or
    /// an order that is neither 1 nor an even number up to [`MAX_ORDER`]; and
    /// what [`real_terms`] refuses — a Hamiltonian that is not Hermitian, not
    /// finite, or acts outside its register.
    pub fn new(hamiltonian: &PauliSum, time: f64, options: Options) -> Result<Self> {
        if !time.is_finite() {
            return Err(QError::InvalidInput {
                field: "trotter.time".into(),
                message: format!("{time} is not finite"),
            });
        }
        if options.steps == 0 {
            return Err(QError::InvalidInput {
                field: "trotter.steps".into(),
                message: "a product formula takes at least one step".into(),
            });
        }
        let order = options.order;
        if order == 0 || order > MAX_ORDER || (order > 1 && !order.is_multiple_of(2)) {
            return Err(QError::InvalidInput {
                field: "trotter.order".into(),
                message: format!(
                    "order {order} is not 1 or an even number up to {MAX_ORDER}; Suzuki's \
                     recursion yields no odd order above the first"
                ),
            });
        }
        Ok(Self {
            terms: real_terms(hamiltonian)?,
            hamiltonian: hamiltonian.clone(),
            time,
            options,
        })
    }

    /// The Hamiltonian `H`.
    #[must_use]
    pub const fn hamiltonian(&self) -> &PauliSum {
        &self.hamiltonian
    }

    /// The evolution time.
    #[must_use]
    pub const fn time(&self) -> f64 {
        self.time
    }

    /// The order and the number of steps.
    #[must_use]
    pub const fn options(&self) -> Options {
        self.options
    }

    /// One step as `(term index, fraction of the step)` pairs in circuit
    /// order, adjacent factors of one term merged. The term index is into the
    /// canonical order of the Hamiltonian's terms.
    #[must_use]
    pub fn sequence(&self) -> Vec<(usize, f64)> {
        let mut raw = Vec::new();
        suzuki(self.options.order, 1.0, self.terms.len(), &mut raw);
        let mut merged: Vec<(usize, f64)> = Vec::with_capacity(raw.len());
        for (term, fraction) in raw {
            match merged.last_mut() {
                Some(last) if last.0 == term => last.1 += fraction,
                _ => merged.push((term, fraction)),
            }
        }
        merged
    }

    /// The registers: the system, then the control if any.
    #[must_use]
    pub fn layout(&self, controlled: bool) -> Layout {
        Layout::new(self.hamiltonian.qubits(), 0, controlled, 0, 0)
    }

    /// The structural counts: the exponentials of all the steps.
    ///
    /// # Errors
    /// [`QError::Unsupported`] when the count leaves `u64`.
    pub fn counts(&self) -> Result<Counts> {
        Counts {
            pauli_rotation: self.sequence().len() as u64,
            ..Counts::default()
        }
        .times(u64::from(self.options.steps))
    }

    /// Lower to a circuit on the qubits of [`Self::layout`].
    ///
    /// # Errors
    /// [`QError::Unsupported`] when the circuit would pass the gate ceiling;
    /// [`QError::MemoryExceeded`]; [`QError::Cancelled`].
    pub fn lower(&self, ctx: &Ctx, controlled: bool) -> Result<Circuit> {
        let layout = self.layout(controlled);
        let delta = self.time / f64::from(self.options.steps);
        let mut step = Circuit::new(layout.qubits(), 0)?;
        for (index, (term, fraction)) in self.sequence().into_iter().enumerate() {
            if index % 256 == 0 {
                admit(ctx, step.len() as u64)?;
            }
            let (string, coefficient) = self.terms[term];
            emit(
                &mut step,
                &string,
                coefficient * fraction * delta,
                layout.control(),
            )?;
        }
        crate::program::repeat(ctx, &step, self.options.steps)
    }
}

/// Lower the product formula `options` names for `exp(-i·hamiltonian·time)`.
///
/// The circuit acts on the qubits of the Hamiltonian, in its own numbering.
///
/// # Errors
/// As [`ProductFormula::new`] and [`ProductFormula::lower`].
pub fn run(ctx: &Ctx, hamiltonian: &PauliSum, time: f64, options: Options) -> Result<Lowered> {
    let formula = ProductFormula::new(hamiltonian, time, options)?;
    Ok(Lowered {
        layout: formula.layout(false),
        counts: formula.counts()?,
        circuit: formula.lower(ctx, false)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use qemicore_ops::{Complex, Pauli};

    fn three_terms() -> PauliSum {
        let mut h = PauliSum::new(2).unwrap();
        h.add(PauliString::single(0, Pauli::X), Complex::real(0.3));
        h.add(PauliString::single(1, Pauli::Z), Complex::real(-0.7));
        h.add(PauliString::IDENTITY, Complex::real(0.2));
        h
    }

    #[test]
    fn every_order_spends_exactly_the_step_on_every_term() {
        for order in [1, 2, 4, 6, 8] {
            let formula =
                ProductFormula::new(&three_terms(), 1.0, Options { order, steps: 1 }).unwrap();
            let mut spent = [0.0; 3];
            for (term, fraction) in formula.sequence() {
                spent[term] += fraction;
            }
            for total in spent {
                assert!((total - 1.0).abs() < 1e-13, "order {order}: {total}");
            }
        }
    }

    #[test]
    fn adjacent_factors_of_one_term_are_merged() {
        let h = three_terms();
        let count = |order| {
            ProductFormula::new(&h, 1.0, Options { order, steps: 1 })
                .unwrap()
                .sequence()
                .len()
        };
        assert_eq!(count(1), 3);
        // 2L - 1: the turning point is one factor.
        assert_eq!(count(2), 5);
        // Five second-order steps of 2L - 1, joined at four places.
        assert_eq!(count(4), 5 * 5 - 4);
        let formula = ProductFormula::new(&h, 1.0, Options { order: 2, steps: 7 }).unwrap();
        assert_eq!(formula.counts().unwrap().pauli_rotation, 35);
    }

    #[test]
    fn the_identity_term_is_the_global_phase_of_the_whole_evolution() {
        let ctx = Ctx::new();
        let lowered = run(&ctx, &three_terms(), 1.5, Options { order: 2, steps: 4 }).unwrap();
        assert!((lowered.circuit.global_phase() + 0.2 * 1.5).abs() < 1e-14);
        assert_eq!(lowered.layout.qubits(), 2);
    }

    #[test]
    fn malformed_formulas_are_refused() {
        let h = three_terms();
        let bad = |order, steps| ProductFormula::new(&h, 1.0, Options { order, steps }).is_err();
        assert!(bad(0, 1));
        assert!(bad(3, 1));
        assert!(bad(10, 1));
        assert!(bad(2, 0));
        assert!(ProductFormula::new(&h, f64::INFINITY, Options::default()).is_err());
        let mut complex = h;
        complex.add(PauliString::single(0, Pauli::Y), Complex::I);
        assert!(matches!(
            ProductFormula::new(&complex, 1.0, Options::default()),
            Err(QError::Unsupported { .. })
        ));
    }

    #[test]
    fn a_long_evolution_is_refused_by_the_ceiling_the_budget_and_a_cancellation() {
        let h = three_terms();
        let ctx = Ctx::new();
        let long = Options {
            order: 2,
            steps: u32::MAX,
        };
        assert!(matches!(
            run(&ctx, &h, 1.0, long),
            Err(QError::Unsupported { .. })
        ));
        let small = Ctx::new().with_memory_limit(4096);
        let many = Options {
            order: 2,
            steps: 1000,
        };
        assert!(matches!(
            run(&small, &h, 1.0, many),
            Err(QError::MemoryExceeded { .. })
        ));
        ctx.cancel_token().cancel();
        assert!(matches!(
            run(&ctx, &h, 1.0, Options::default()),
            Err(QError::Cancelled { .. })
        ));
    }
}
