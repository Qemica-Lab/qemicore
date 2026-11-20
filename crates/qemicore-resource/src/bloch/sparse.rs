//! The sparse Bloch-orbital block encoding: its one-norm, the Toffolis of one
//! walk step and the logical qubits.
//!
//! # The source, and what was transcribed from where
//!
//! Rubin *et al.*, PRX Quantum 4, 040303 (2023), read as arXiv:2302.05531v1,
//! Section III A and Appendix A 3:
//!
//! - Eqs. (25)–(27): `λ = λ_H̃₁ + λ_H₂`, the sums of `|Re| + |Im|` over the
//!   corrected one-body coefficients `h′` of Eq. (A6) and over every
//!   two-electron integral. [`lambda`].
//! - Eq. (A16): the QROM output, `m = ℵ + 8n_N + 6n_k + 5` bits.
//! - Eqs. (A17)–(A18): the QROM over the `d` symmetry-unique nonzero
//!   coefficients and its erasure.
//! - Eq. (A20): the Toffolis of one step,
//!   `⌈d/k₁⌉ + m(k₁ − 1) + ⌈d/k₂⌉ + k₂ + 6NN_k + 8n_N + 12n_k + 2ℵ + 7⌈log d⌉
//!   − 6η + 4b_r − 8`.
//! - Eq. (A21): the logical qubits,
//!   `2⌈log(𝓘 + 1)⌉ + NN_k + ⌈log d⌉ + b_r + ℵ + mk₁ + ⌈log(d/k₁)⌉ + 8`.
//!
//! `d` counts basis states of the state preparation: the retained
//! symmetry-unique one- and two-body coefficients, real and imaginary parts
//! counted separately (Appendix A 3, first paragraphs). It is an input; this
//! crate holds no Bloch-orbital integrals.
//!
//! # Inconsistencies inside the source
//!
//! **Eq. (A19) against Eq. (A20) and against its own left-hand side.** The
//! minor costs are listed and then summed in Eq. (A19). The listed terms,
//! `2(3⌈log d⌉ − 3η + 2b_r − 9) + (6NN_k − 6) + (ℵ + 4n_N + 3n_k + 2) + 4n_N +
//! 9n_k + ⌈log d⌉ + ℵ + 6 + 2 + 3`, add to `… + 12n_k … − 11`. Eq. (A19)
//! prints their sum as `… + 10⌈log N_k⌉ … − 8`, and Eq. (A20) as
//! `… + 12n_k … − 8`. Eq. (A20), the total the paper states, is what is
//! transcribed: `12n_k` and `−8`. A reader adding the itemised list gets three
//! Toffolis fewer per step.
//!
//! **`6n_k` against `6⌈log N_k⌉`.** Eq. (A16) gives the output width with
//! `6n_k`; the sentences below Eqs. (A20) and (A21) repeat it with
//! `6⌈log N_k⌉`, which is a different number on any mesh whose sides are not
//! powers of two (`[3,3,3]`: 36 against 30). Eq. (A16) is used.
//!
//! **Item 2 of the minor costs** says the controlled swaps act on
//! `n_N + 3n_k + 2` qubits and then costs them at `4n_N + 3n_k + 2`; the
//! explanation that follows ("`4⌈log(N/2)⌉` are for the values of `p`, `q`,
//! `r` and `s`") and Eq. (A19) both carry the `4`.
//!
//! # What was and was not held to a table
//!
//! Tables III and VI do not print `d`, and Table III does not print `λ`, so
//! no sparse row can be recomputed from printed inputs: every cost carries
//! [`TABLE_CHECK`]. What the tests do hold: Eqs. (A20)–(A21) against a hand
//! evaluation; and, as a consistency check with one unknown, that the `d`
//! which meets a Table VI row's Toffoli count also meets its qubit count —
//! within six qubits on all eight rows, provided each momentum component is
//! given at least one bit (`n_k = Σ max(1, ⌈log N_i⌉)`), which is Eq. (A12)
//! on the five rows whose mesh has no axis of one point.
//!
//! # `λ` is the Pauli one-norm, where no two terms share a string
//!
//! Eqs. (25)–(27) add the absolute weights of the linear combination the
//! circuit implements, one unitary per term and Pauli string. For the
//! one-body operator that is exactly the coefficient one-norm of its
//! Jordan–Wigner image without the identity. For the two-body operator it is
//! an upper bound: a Coulomb-like and an exchange-like integral of the same
//! spin act through the same Pauli strings, which the collected Pauli sum
//! merges and the linear combination does not. The tests build both cases
//! from `qemicore_ops` ladder operators.

use qemicore_common::Result;

use super::{Cell, Qrom, SOURCE};
use crate::encoding::{BlockEncoding, Cost, Inputs};

/// Carried by every cost of this module.
pub const TABLE_CHECK: &str = "UNVERIFIED AGAINST TABLE: Rubin et al. Tables III and VI print no number of nonzero terms d, and Table III no lambda, so no sparse row can be recomputed from printed inputs; with d backed out of a Table VI row's Toffoli count the row's logical qubits are met within 6 on all eight rows when each momentum component has at least one bit";

/// The sparse symmetry-adapted block encoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Sparse {
    /// The primitive cell and mesh.
    pub cell: Cell,
    /// `d`: basis states of the state preparation, the retained
    /// symmetry-unique coefficients with real and imaginary parts apart.
    pub nonzero: u64,
    /// `b_r`. See [`super::DEFAULT_ROTATION_BITS`].
    pub rotation_bits: u32,
}

/// Everything Eqs. (A16)–(A21) produce.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Details {
    /// `n_k`, the momentum-register width used.
    pub momentum_bits: u64,
    /// `m`, Eq. (A16).
    pub output_bits: u64,
    /// The preparation QROM, Eq. (A17): `k₁` and its Toffolis.
    pub preparation: Qrom,
    /// Its erasure, Eq. (A18): `k₂` and its Toffolis.
    pub erasure: Qrom,
    /// Toffolis of one step, Eq. (A20).
    pub toffolis_per_step: u64,
    /// Steps, Eq. (15).
    pub steps: u64,
    /// Logical qubits, Eq. (A21).
    pub logical_qubits: u64,
}

/// The two parts of Eq. (25).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Lambda {
    /// `λ_H̃₁`, Eq. (26).
    pub one_body: f64,
    /// `λ_H₂`, Eq. (27).
    pub two_body: f64,
}

impl Lambda {
    /// `λ = λ_H̃₁ + λ_H₂`, Eq. (25).
    #[must_use]
    pub fn total(&self) -> f64 {
        self.one_body + self.two_body
    }
}

/// Eqs. (25)–(27): `Σ (|Re| + |Im|)` over the corrected one-body coefficients
/// `h′_{pk,qk} = h_{pk,qk} + Σ_{k′,r} V_{pk,qk,rk′,rk′}` (Eq. (A6)), one entry
/// per `(k, p, q)`, and over the two-electron integrals
/// `V_{pk,q(k⊖Q),r(k′⊖Q),sk′}`, one entry per `(k, k′, Q, p, q, r, s)`. Each
/// entry is `[re, im]`, in the energy unit the caller chooses.
///
/// Summed serially in the order given, so the value is reproducible.
///
/// # Errors
/// [`qemicore_common::QError::InvalidInput`] for an entry that is not finite.
pub fn lambda(corrected_one_body: &[[f64; 2]], two_body: &[[f64; 2]]) -> Result<Lambda> {
    let sum = |name: &str, entries: &[[f64; 2]]| -> Result<f64> {
        let mut total = 0.0;
        for (index, [re, im]) in entries.iter().enumerate() {
            if !(re.is_finite() && im.is_finite()) {
                return Err(super::invalid(
                    name,
                    format!("coefficient {index} is {re} + {im}i, which is not finite"),
                ));
            }
            total += re.abs() + im.abs();
        }
        Ok(total)
    };
    Ok(Lambda {
        one_body: sum("corrected_one_body", corrected_one_body)?,
        two_body: sum("two_body", two_body)?,
    })
}

impl Sparse {
    /// Eqs. (A16)–(A21) for these inputs.
    ///
    /// # Errors
    /// [`qemicore_common::QError::InvalidInput`] for a cell outside the stated
    /// domain, an
    /// [`Inputs`] whose spin-orbital count is not `N N_k`, a one-norm or
    /// precision that is not positive and finite, widths outside
    /// `1..=`[`crate::encoding::MAX_PRECISION_BITS`], or `d = 0`;
    /// [`qemicore_common::QError::Numeric`] if a count leaves the range this
    /// build holds.
    pub fn details(&self, inputs: &Inputs) -> Result<Details> {
        let checked = super::check(&self.cell, inputs, self.rotation_bits)?;
        if self.nonzero == 0 {
            return Err(super::invalid(
                "nonzero",
                "a sparse encoding with no nonzero coefficient encodes nothing".into(),
            ));
        }
        let d = super::items(u128::from(self.nonzero), "the number of nonzero terms")?;
        let n = i128::from(self.cell.system_qubits());
        let n_k = self.cell.momentum_bits()?;
        let n_n = self.cell.band_bits();
        let aleph = checked.coefficient_bits;
        let b_r = checked.rotation_bits;
        let log_d = super::ceil_log2(d);
        // "η an integer such that 2^η is a factor of d" (below Eq. (A20)).
        let eta = super::power_of_two_factor(d);

        // Eq. (A16): m = ℵ + 8n_N + 6n_k + 5.
        let m = aleph + 8 * n_n + 6 * n_k + 5;
        // Eq. (A17): ⌈d/k₁⌉ + m(k₁ − 1).
        let preparation = super::qrom(&[d], m, 1);
        // Eq. (A18): ⌈d/k₂⌉ + k₂.
        let erasure = super::qrom_erasure(&[d], 1);
        let s = |x: u64| i128::from(x);
        // Eq. (A20), in the order printed.
        let step = super::signed(preparation.toffolis, "the preparation QROM")?
            + super::signed(erasure.toffolis, "the erasure QROM")?
            + 6 * n
            + 8 * s(n_n)
            + 12 * s(n_k)
            + 2 * s(aleph)
            + 7 * s(log_d)
            - 6 * s(eta)
            + 4 * s(b_r)
            - 8;
        // Eq. (A21): 2⌈log(𝓘 + 1)⌉ + NN_k + ⌈log d⌉ + b_r + ℵ + mk₁ +
        // ⌈log(d/k₁)⌉ + 8.
        let qubits = 2 * s(super::ceil_log2(u128::from(checked.steps) + 1))
            + n
            + s(log_d)
            + s(b_r)
            + s(aleph)
            + s(m) * s(preparation.split)
            + s(super::address_bits(d, preparation.split))
            + 8;
        Ok(Details {
            momentum_bits: n_k,
            output_bits: m,
            preparation,
            erasure,
            toffolis_per_step: super::count(step, "Eq. (A20)")?,
            steps: checked.steps,
            logical_qubits: super::count(qubits, "Eq. (A21)")?,
        })
    }
}

impl BlockEncoding for Sparse {
    fn name(&self) -> &'static str {
        "bloch-sparse"
    }

    fn cost(&self, inputs: &Inputs) -> Result<Cost> {
        let d = self.details(inputs)?;
        let toffolis = d
            .toffolis_per_step
            .checked_mul(d.steps)
            .ok_or_else(|| super::overflow("the Toffoli count"))?;
        Ok(Cost {
            encoding: self.name(),
            toffolis_per_step: d.toffolis_per_step,
            steps: d.steps,
            toffolis,
            logical_qubits: d.logical_qubits,
            rotation_bits: self.rotation_bits,
            model: format!(
                "sparse Bloch-orbital qubitization after {SOURCE}, Appendix A 3: N = {n} spin \
                 orbitals per cell on a {mesh:?} mesh (N_k = {nk}), d = {nonzero} symmetry-unique \
                 nonzero coefficients, n_k = {n_k} momentum bits ({register}), aleph = {aleph}, \
                 b_r = {b_r}. QROM output m = aleph + 8 n_N + 6 n_k + 5 = {m} (Eq. (A16)); one \
                 step = ceil(d/k1) + m(k1 - 1) + ceil(d/k2) + k2 + 6 N N_k + 8 n_N + 12 n_k + \
                 2 aleph + 7 ceil(log d) - 6 eta + 4 b_r - 8 = {step} Toffolis with k1 = {k1}, \
                 k2 = {k2} (Eq. (A20) as printed; the itemised list behind Eq. (A19) adds to 3 \
                 fewer). steps = ceil(pi lambda/(2 eps)) = {steps} with lambda = {lambda:.6} and \
                 eps = {eps} (Eq. (15)); lambda and eps must both be for the whole cell or both \
                 per cell. Logical qubits by Eq. (A21), excluding magic-state factories and \
                 routing. {TABLE_CHECK}.",
                n = self.cell.spin_orbitals,
                mesh = self.cell.mesh,
                nk = self.cell.k_points(),
                nonzero = self.nonzero,
                n_k = d.momentum_bits,
                register = if self.cell.momentum_register.is_some() {
                    "declared by the caller"
                } else {
                    "Eq. (A12)"
                },
                aleph = inputs.coefficient_bits,
                b_r = self.rotation_bits,
                m = d.output_bits,
                step = d.toffolis_per_step,
                k1 = d.preparation.split,
                k2 = d.erasure.split,
                steps = d.steps,
                lambda = inputs.lambda,
                eps = inputs.precision,
            ),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_non_finite_coefficient_is_refused_and_the_rest_is_summed() {
        let l = lambda(&[[1.0, -2.0], [0.5, 0.0]], &[[-0.25, 0.75]]).unwrap();
        assert!((l.one_body - 3.5).abs() < 1e-15 && (l.two_body - 1.0).abs() < 1e-15);
        assert!((l.total() - 4.5).abs() < 1e-15);
        let err = lambda(&[[f64::NAN, 0.0]], &[]).unwrap_err();
        assert_eq!(err.code(), "INVALID_INPUT");
    }
}
