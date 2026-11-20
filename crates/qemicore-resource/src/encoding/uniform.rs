//! Finite-angle, success-flagged uniform preparation without a statevector.
//!
//! The circuit is the inequality/rotation/reflection construction of Lee et al.,
//! Appendix C, step 3(a): <https://arxiv.org/html/2011.03494v3#A3>.
//! Write M = 2^n, r = d/M and |s> = H^n|0>. Starting from |s,0>, rotate the
//! ancilla by R(theta) = [[cos(theta), -sin(theta)], [sin(theta), cos(theta)]],
//! flip the phase on valid indices with ancilla zero, undo R, then reflect
//! about |s,0>. Finally compute the valid-index flag. The reflection is
//! 2|s,0><s,0| - I; changing its sign changes only an overall phase.
//!
//! For r >= 1/4 the ideal angle obeys cos(theta)^2 = 1/(4r). Below that
//! density, theta = 0 minimizes failure but one round cannot reach certainty;
//! the remaining failure is reported even at infinite angle precision. With
//! c = cos(theta), s = sin(theta), the output amplitudes on normalized uniform
//! valid/invalid index states are
//! ```text
//! good,0: sqrt(r) [1 + (2 - 4r)c^2]
//! good,1: -2 sqrt(r) c s
//! bad,0:  sqrt(1-r) [1 - 4r c^2]; bad,1: 0.
//! ```
//! Thus **conditional on success, the index distribution stays exactly
//! uniform** even for a rounded angle. Failure is not a coefficient-rounding
//! error and cannot simply be discarded in a coherent block encoding.
//!
//! The angle here is nearest dyadic turns (ties even), an explicit native
//! convention. It is NOT the cost-only precision search in the parent module.
//! Ideal flags, Hadamards, reflections and exact finite-angle gates are assumed;
//! synthesis, physical faults and floating-point enclosure are excluded. No
//! circuit compiler or new job control is implied by this public primitive.

use qemicore_common::{QError, Result, ctx::Ctx, units::Energy};

/// Versioned circuit, angle-register and success-flag convention.
pub const METHOD: &str = "native-flagged-uniform/1";

/// Largest index register: every integer count is exactly representable in f64.
pub const MAX_INDEX_BITS: u32 = 52;

/// Constant-storage description of the actual finite-angle prepared state.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Prepared {
    valid_states: u64,
    index_bits: u32,
    angle_bits: u32,
    angle: Option<Angle>,
    good: [f64; 2],
    bad: [f64; 2],
}

/// R(theta) angle, not the doubled angle used by the conventional `Ry` gate.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Angle {
    /// Failure-minimizing continuous angle, evaluated in ordinary f64 radians.
    pub ideal: f64,
    /// Unsigned numerator of theta/(2 pi), with denominator 2^angle_bits.
    pub numerator: u64,
    /// Radians reconstructed from that numerator.
    pub encoded: f64,
}

impl Prepared {
    /// Number of valid computational-basis indices.
    pub fn valid_states(&self) -> u64 {
        self.valid_states
    }
    /// Number of index qubits, including any caller-declared padding.
    pub fn index_bits(&self) -> u32 {
        self.index_bits
    }
    /// Finite angle-register width, 1..=64.
    pub fn angle_bits(&self) -> u32 {
        self.angle_bits
    }
    /// Whether a continuous angle can make this one-round preparation exact.
    /// Below density 1/4, more amplification or a different register is needed.
    pub fn exact_target_reachable(&self) -> bool {
        self.valid_states * 4 >= 1_u64 << self.index_bits
    }
    /// None when all indices are valid: Hadamards suffice, with no rotation.
    pub fn angle(&self) -> Option<Angle> {
        self.angle
    }
    /// Ancilla amplitudes multiplying the normalized uniform valid-index state.
    pub fn good_amplitudes(&self) -> [f64; 2] {
        self.good
    }
    /// Ancilla amplitudes multiplying the normalized uniform invalid-index state.
    /// Both zero when that subspace is empty.
    pub fn bad_amplitudes(&self) -> [f64; 2] {
        self.bad
    }
    /// Probability of the final valid-index flag being zero.
    /// Computed directly, not by subtracting a near-one success probability.
    pub fn failure_probability(&self) -> f64 {
        self.bad[0] * self.bad[0] + self.bad[1] * self.bad[1]
    }
    /// Probability of success; no post-hoc normalization or clamping.
    pub fn success_probability(&self) -> f64 {
        self.good[0] * self.good[0] + self.good[1] * self.good[1]
    }
    /// Measured norm-squared residual, not an outward-rounded error enclosure.
    pub fn normalization_residual(&self) -> f64 {
        (self.success_probability() + self.failure_probability() - 1.0).abs()
    }

    /// Bound `2 lambda p_fail` for a **flag-preserving** fixed-operator LCU.
    ///
    /// Requires: subsequent preparation preserves the valid-index flag; SELECT
    /// is block diagonal in that flag, ignores the rotated ancilla, and is a
    /// contraction on both flag sectors. The successful sector must implement
    /// the intended normalized LCU A. Then the actual block is
    /// `(1-p_fail) A + p_fail B`, with ||A||, ||B|| <= 1. This bound allows an
    /// arbitrary failed-sector B, including identity; it does not postselect.
    /// For Hermitian A and B it also bounds eigenvalue replacement. Ideal scalar
    /// restoration and lambda must be held fixed. Nested amplified SF/DF blocks
    /// need separate composition; this is NOT a total SF/DF energy certificate.
    ///
    /// # Errors
    /// Refuses negative/nonfinite lambda and overflow of the final bound.
    pub fn flag_preserving_lcu_error(&self, lambda: Energy) -> Result<Energy> {
        let lambda = lambda.as_hartree();
        if !lambda.is_finite() || lambda < 0.0 {
            return Err(invalid("LCU normalization must be finite and nonnegative"));
        }
        let error = lambda * (2.0 * self.failure_probability());
        if !error.is_finite() {
            return Err(invalid("uniform-preparation LCU error overflowed"));
        }
        Ok(Energy::hartree(error))
    }
}

/// Describe uniform preparation on an arbitrary predicate with `valid_states`
/// satisfying indices in a `2^index_bits` register. Only its cardinality matters.
/// Rectangular or triangular predicates need no enumeration. All-valid registers
/// use only Hadamards. At density below 1/4, the optimum angle is zero and the
/// unavoidable one-round failure remains explicit, not a complex rotation.
/// Allocation-free and O(1), even at the largest supported register size.
/// Widths beyond the f64 significand do not recover lost angle precision.
///
/// # Errors
/// Refuses zero/oversized counts, index widths above 52,
/// angle widths outside 1..=64 and cancelled contexts.
pub fn prepare(ctx: &Ctx, valid_states: u64, index_bits: u32, angle_bits: u32) -> Result<Prepared> {
    ctx.check_cancelled()?;
    if index_bits > MAX_INDEX_BITS || !(1..=64).contains(&angle_bits) {
        return Err(invalid("index bits must be 0..=52 and angle bits 1..=64"));
    }
    let states = 1_u64 << index_bits;
    if valid_states == 0 || valid_states > states {
        return Err(invalid("valid count must be in 1..=2^index_bits"));
    }
    let mut result = Prepared {
        valid_states,
        index_bits,
        angle_bits,
        angle: None,
        good: [1.0, 0.0],
        bad: [0.0, 0.0],
    };
    if valid_states == states {
        return Ok(result);
    }
    let density = valid_states as f64 / states as f64;
    let ideal = if result.exact_target_reachable() {
        (0.5 / density.sqrt()).acos()
    } else {
        0.0
    };
    let slots = (1_u128 << angle_bits) as f64;
    // The angle lies in [0, pi/3], hence numerator <= 2^64/6 < u64::MAX.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let numerator = (ideal / std::f64::consts::TAU * slots).round_ties_even() as u64;
    let encoded = numerator as f64 / slots * std::f64::consts::TAU;
    let (sin, cos) = encoded.sin_cos();
    let defect = 1.0 - 4.0 * density * cos * cos;
    result.angle = Some(Angle {
        ideal,
        numerator,
        encoded,
    });
    result.good = [
        density.sqrt() * (defect + 2.0 * cos * cos),
        -2.0 * density.sqrt() * cos * sin,
    ];
    result.bad = [(1.0 - density).sqrt() * defect, 0.0];
    Ok(result)
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "encoding.uniform".into(),
        message: message.into(),
    }
}
