//! Qubitized phase estimation of the square-lattice Hubbard model at leading
//! order: the one-norm, the walk-operator query bound, the T count and the
//! logical qubits.
//!
//! # The source, and what was transcribed from where
//!
//! Babbush, Gidney, Berry, Wiebe, `McClean`, Paler, Fowler and Neven,
//! "Encoding electronic spectra in quantum circuits with linear T
//! complexity", Phys. Rev. X 8, 041015 (2018), read as arXiv:1805.03662v2,
//! Section V and Tables IV and VI:
//!
//! - Eq. (60): `λ = 2Nt + Nu/2` for the spinful periodic model on `N` spin
//!   orbitals. Derived here from `(L, t, u)` and never taken as an input the
//!   caller could get wrong; an [`Inputs::lambda`] that disagrees is refused.
//! - Eq. (24): `m = ⌈log₂(√2 πλ/(2ΔE))⌉` phase-estimation control qubits, and
//!   Eq. (26): "at most `2^m < √2 πλ/ΔE` queries" to the walk operator. The
//!   paper's tables are built from the bound, so the bound is what
//!   [`Cost::steps`] holds; `2^m` is reported beside it.
//! - Fig. 19 and Eq. (61): the SELECT circuit has "a T count of `10N +
//!   O(log N)`" — two Majorana operators at `4N` and one indexed operation at
//!   `2N` — and PREPARE costs `O(log(N/ε))`.
//! - Eq. (62): `log(√2 πλ/(2ΔE)) + 3 log N + O(1)` ancillas.
//! - Section VI: "the compute AND circuit contains 4 T gates, and no other
//!   part of the data or Majorana operator circuits contain T gates", which is
//!   what lets the T count be restated as one Toffoli per four.
//!
//! # This is a leading-order model, and says so
//!
//! The paper gives the `O(log N)` remainder of SELECT and the whole of PREPARE
//! as orders, not constants, and its own Table IV is computed from Eq. (63),
//! which keeps `10N` and nothing else. So that is what is costed: `10N` T
//! gates per query, with [`LEADING_ORDER`] in every model string. The omitted
//! terms are logarithmic against a linear one — at `N = 72` the Majorana
//! operator's exact count is `4N − 4` (Table VIII) against the `4N` used — but
//! they are omitted, not zero.
//!
//! # What reproduces, and what does not
//!
//! Table VI's walk-query column reproduces to its two printed figures on all
//! four rows. Table IV's T count reproduces on the `8 × 8` and `10 × 10` rows;
//! the `6 × 6` and `20 × 20` rows are printed from the constant of Eq. (63)
//! rounded up to `1.8 × 10⁴` before multiplying (`9.3 × 10⁷` and
//! `1.2 × 10¹⁰` against `9.2 × 10⁷` and `1.1 × 10¹⁰` from `40√2 π·100`).
//!
//! Table IV's logical-ancilla column is **not** reproduced. It follows
//! Eq. (64), `log(8√2 π t N³/ΔE) < 12 + 3 log N`, which is not Eq. (62) at
//! `λ = 4Nt`: that would be `log(2√2 π t N⁴/ΔE)`. This module follows
//! Eqs. (24) and (62), so it reports `m − 12` more ancillas than the table,
//! `12` being `⌈log₂(8√2 π·100)⌉` — 37 against 33 at `6 × 6`, 50 against 42
//! at `20 × 20` — and the tests hold that difference rather than hide it.

use qemicore_common::{QError, Result};

use super::Lattice;
use crate::encoding::{BlockEncoding, Cost, Inputs};

/// Carried by every model string of this module.
pub const LEADING_ORDER: &str = "LEADING ORDER: 10N T gates per walk query (Babbush et al. 2018, Eq. (61)); SELECT's O(log N) remainder and PREPARE's O(log(N/eps)) cost are given by the source as orders, not constants, and are NOT included";

/// What was and was not held to a table.
pub const TABLE_CHECK: &str = "walk queries reproduce Table VI on all four rows; the T count reproduces Table IV at 8x8 and 10x10 and is within the source's rounded constant at 6x6 and 20x20; UNVERIFIED AGAINST TABLE: logical ancillae follow Eqs. (24) and (62) and exceed Table IV's, which follow Eq. (64), by m - 12 (4 to 8 qubits on its rows)";

/// T gates per spin orbital and walk query at leading order, the `10` of
/// "a T count of `10N + O(log N)`" (Fig. 19).
pub const T_PER_SPIN_ORBITAL: u64 = 10;

/// T gates per compute-AND, the paper's Toffoli-like primitive (Section VI).
const T_PER_AND: u64 = crate::counts::T_PER_TOFFOLI;

/// The qubitized walk for the periodic `L × L` Hubbard model with spin.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HubbardQubitization {
    /// The model.
    pub lattice: Lattice,
}

/// What the leading-order model produces, before it is folded into a [`Cost`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Details {
    /// `λ = 2Nt + Nu/2`, Eq. (60), in the unit of the hopping.
    pub lambda: f64,
    /// Control qubits `m = ⌈log₂(√2 πλ/(2ΔE))⌉`, Eq. (24).
    pub phase_bits: u32,
    /// `⌈√2 πλ/ΔE⌉`: the bound of Eq. (26) on walk queries, which the paper's
    /// tables use. The circuit itself makes `2^m`, never more than this.
    pub queries: u64,
    /// T gates per query at leading order, `10N`.
    pub t_per_query: u64,
    /// T gates in total, `queries × t_per_query`: Eq. (61) with `P` dropped.
    pub t_gates: u64,
    /// Ancillas `m + 3⌈log₂N⌉`, Eq. (62) without its unstated `O(1)`.
    pub logical_ancillas: u64,
}

impl HubbardQubitization {
    /// `λ = 2Nt + Nu/2` (Eq. (60)): `2N` hopping bonds at `t/2` for each of
    /// `XZX` and `YZY`, and `u/4` per site for each of `ZZ`, the two `Z` and
    /// the identity.
    ///
    /// # Errors
    /// As [`Lattice::validate`].
    pub fn lambda(&self) -> Result<f64> {
        self.lattice.validate()?;
        #[expect(
            clippy::cast_precision_loss,
            reason = "N = 2L^2 is at most 2 MAX_SIDE^2, far below 2^53"
        )]
        let n = self.lattice.spin_orbitals() as f64;
        Ok(2.0 * n * self.lattice.hopping + n * self.lattice.interaction / 2.0)
    }

    /// The [`Inputs`] this encoding expects for a target precision `ΔE`, in the
    /// unit of the hopping.
    ///
    /// # Errors
    /// As [`HubbardQubitization::lambda`].
    pub fn inputs(&self, precision: f64) -> Result<Inputs> {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "N = 2L^2 is at most 2 MAX_SIDE^2, far below usize::MAX on any supported target"
        )]
        let spin_orbitals = self.lattice.spin_orbitals() as usize;
        Ok(Inputs {
            spin_orbitals,
            lambda: self.lambda()?,
            precision,
            coefficient_bits: crate::encoding::DEFAULT_COEFFICIENT_BITS,
        })
    }

    /// The leading-order figures for a target RMS energy error `precision`.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for a lattice outside the stated domain or a
    /// precision that is not positive and finite; [`QError::Numeric`] if a
    /// count leaves the `u64` range.
    pub fn details(&self, precision: f64) -> Result<Details> {
        let lambda = self.lambda()?;
        if !(precision.is_finite() && precision > 0.0) {
            return Err(QError::InvalidInput {
                field: "hubbard.precision".into(),
                message: format!("precision {precision} must be positive and finite"),
            });
        }
        let n = self.lattice.spin_orbitals();
        // Eq. (26): fewer than √2 πλ/ΔE queries.
        let bound = std::f64::consts::SQRT_2 * std::f64::consts::PI * lambda / precision;
        if !bound.is_finite() || bound >= 2f64.powi(62) {
            return Err(overflow("the walk-query bound"));
        }
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "finite, positive and below 2^62 on the lines above"
        )]
        let queries = bound.ceil().max(1.0) as u64;
        // Eq. (24): m = ⌈log₂(√2 πλ/(2ΔE))⌉, never negative.
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "the logarithm of a value in [1, 2^62) rounded up is in 0..=62"
        )]
        let phase_bits = (bound / 2.0).max(1.0).log2().ceil() as u32;
        let t_per_query = T_PER_SPIN_ORBITAL * n;
        let t_gates = queries
            .checked_mul(t_per_query)
            .ok_or_else(|| overflow("the T count"))?;
        // Eq. (62): log(√2 πλ/(2ΔE)) + 3 log N, each rounded up to whole qubits.
        let index_bits = u64::from(u64::BITS - (n - 1).leading_zeros());
        Ok(Details {
            lambda,
            phase_bits,
            queries,
            t_per_query,
            t_gates,
            logical_ancillas: u64::from(phase_bits) + 3 * index_bits,
        })
    }
}

impl BlockEncoding for HubbardQubitization {
    fn name(&self) -> &'static str {
        "hubbard-qubitization"
    }

    /// The leading-order cost in the shared [`Cost`] shape: one Toffoli for
    /// every four T gates (the paper's compute-AND), so `4 × toffolis` is the
    /// T count exactly.
    ///
    /// `inputs.coefficient_bits` is not used: PREPARE is not costed.
    fn cost(&self, inputs: &Inputs) -> Result<Cost> {
        let details = self.details(inputs.precision)?;
        let n = self.lattice.spin_orbitals();
        if inputs.spin_orbitals as u64 != n {
            return Err(QError::InvalidInput {
                field: "encoding.spin_orbitals".into(),
                message: format!(
                    "{} spin orbitals; a {L} x {L} Hubbard model with spin has 2L^2 = {n}",
                    inputs.spin_orbitals,
                    L = self.lattice.side
                ),
            });
        }
        let lambda_matches = inputs.lambda.is_finite()
            && (inputs.lambda - details.lambda).abs() <= 1e-9 * details.lambda;
        if !lambda_matches {
            return Err(QError::InvalidInput {
                field: "encoding.lambda".into(),
                message: format!(
                    "one-norm {}; this encoding normalises by lambda = 2Nt + Nu/2 = {} \
                     (Babbush et al. 2018, Eq. (60)) and costs no other normalisation",
                    inputs.lambda, details.lambda
                ),
            });
        }
        // 10N/4 = 5L²: N = 2L² makes the division exact.
        let toffolis_per_step = details.t_per_query / T_PER_AND;
        let toffolis = toffolis_per_step
            .checked_mul(details.queries)
            .ok_or_else(|| overflow("the Toffoli count"))?;
        Ok(Cost {
            encoding: self.name(),
            toffolis_per_step,
            steps: details.queries,
            toffolis,
            logical_qubits: n + details.logical_ancillas,
            rotation_bits: 0,
            model: format!(
                "qubitized walk for the periodic {L} x {L} Hubbard model, t = {t}, u = {u}, after \
                 Babbush et al., Phys. Rev. X 8, 041015 (2018), arXiv:1805.03662v2, Sec. V. \
                 lambda = 2Nt + Nu/2 = {lambda:.6} (Eq. (60)), N = {n}. steps = \
                 ceil(sqrt(2) pi lambda/dE) = {queries}, the bound of Eq. (26) for an RMS error \
                 dE = {precision}; the circuit makes 2^m = 2^{m} queries with m = \
                 ceil(log2(sqrt(2) pi lambda/(2 dE))) control qubits (Eq. (24)). {LEADING_ORDER}. \
                 Toffolis are compute-ANDs at {T_PER_AND} T gates each (Sec. VI), so the T count \
                 is {t_gates}. Logical qubits = N + m + 3 ceil(log2 N) (Eq. (62) without its \
                 unstated O(1)), excluding T factories and routing. {TABLE_CHECK}.",
                L = self.lattice.side,
                t = self.lattice.hopping,
                u = self.lattice.interaction,
                lambda = details.lambda,
                queries = details.queries,
                precision = inputs.precision,
                m = details.phase_bits,
                t_gates = details.t_gates,
            ),
        })
    }
}

fn overflow(what: &str) -> QError {
    QError::Numeric {
        operation: "hubbard qubitization cost".into(),
        message: format!(
            "{what} exceeds the range this build holds; no saturated count is reported"
        ),
    }
}
