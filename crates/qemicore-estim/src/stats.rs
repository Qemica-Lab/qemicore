//! Tail bounds, the normal quantile, and the shot counts built from them.
//!
//! Every count this crate reports comes from one of four statements, and each
//! is written out here with its assumptions so that the modules above can say
//! which one they used.
//!
//! **Hoeffding.** For independent `Y_i ∈ [a_i, b_i]`,
//! `P(|Σ(Y_i − E Y_i)| ≥ t) ≤ 2 exp(−2t² / Σ(b_i − a_i)²)`. It needs only the
//! range of a single shot and holds at every sample size.
//!
//! **Bernstein.** For independent, identically distributed `X_i` with variance
//! at most `V` and `|X_i − E X_i| ≤ b`, the mean of `N` of them satisfies
//! `P(|mean − μ| ≥ ε) ≤ 2 exp(−N ε² / (2V + 2bε/3))`. It needs a variance
//! bound and a range, and for small `ε` it is governed by the variance.
//!
//! **Median of means.** Split the samples into `K` batches of `B`. By
//! Chebyshev a batch mean misses `μ` by `ε` or more with probability at most
//! `V / (B ε²)`, which is at most `1/4` once `B ≥ 4V/ε²`. The median of the
//! batch means misses by `ε` only if at least half the batches do, and by
//! Hoeffding applied to the `K` indicators that has probability at most
//! `exp(−2K(1/2 − 1/4)²) = exp(−K/8)`. So `B = ⌈4V/ε²⌉` and
//! `K = ⌈8 ln(L/δ)⌉` give all `L` estimates within `ε` with probability at
//! least `1 − δ`. It needs a variance bound and nothing else. The constants 4
//! and 8 are those of this textbook argument; they are **not** the constants
//! of Huang, Kueng and Preskill's Theorem 1, which this crate does not assert.
//!
//! **Central limit.** For large `N` the mean is approximately normal with
//! variance `σ²/N`, so `N ≈ z² σ² / ε²` with `z` the two-sided normal quantile
//! at `δ/L`. This is an approximation at any finite `N`, it uses a variance
//! that was itself estimated or supplied, and it is the only one of the four
//! labelled [`Confidence::Estimate`].

use std::f64::consts::{PI, SQRT_2};

use qemicore_common::schema::error_term::ConfidenceBasis;
use qemicore_common::{QError, Result};

/// What a reported shot count rests on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Confidence {
    /// A finite-sample inequality: the stated failure probability is an upper
    /// bound whatever the state.
    Bound,
    /// The central limit theorem with measured or supplied variances: the
    /// stated failure probability is approximate.
    Estimate,
}

impl Confidence {
    /// The basis this maps to in the error-budget schema.
    ///
    /// An estimate maps to `Heuristic`, not `Calibrated`: the schema reserves
    /// `Calibrated` for a term checked against benchmark data with stated
    /// coverage, and a normal approximation has not been.
    #[must_use]
    pub const fn schema_basis(self) -> ConfidenceBasis {
        match self {
            Self::Bound => ConfidenceBasis::Bound,
            Self::Estimate => ConfidenceBasis::Heuristic,
        }
    }
}

/// Smallest failure probability a target may ask for.
pub const MIN_FAILURE_PROBABILITY: f64 = 1e-300;

/// Largest shot count this crate will report; above it the count is refused
/// as unrepresentable, never saturated.
pub const MAX_REPORTED_SHOTS: f64 = 9.0e18;

fn invalid(field: &str, message: String) -> QError {
    QError::InvalidInput {
        field: field.into(),
        message,
    }
}

/// Check a precision target: `ε > 0`, `0 < δ < 1`, at least one estimate.
///
/// # Errors
/// [`QError::InvalidInput`] naming the field that is out of range.
pub fn check_target(epsilon: f64, failure_probability: f64, estimates: usize) -> Result<()> {
    if !(epsilon.is_finite() && epsilon > 0.0) {
        return Err(invalid(
            "target.epsilon",
            format!("the precision must be positive and finite, not {epsilon}"),
        ));
    }
    if !(MIN_FAILURE_PROBABILITY..1.0).contains(&failure_probability) {
        return Err(invalid(
            "target.failure_probability",
            format!(
                "the failure probability must lie in [{MIN_FAILURE_PROBABILITY:e}, 1), not \
                 {failure_probability}"
            ),
        ));
    }
    if estimates == 0 {
        return Err(invalid(
            "target.estimates",
            "a precision target needs at least one quantity to apply to".into(),
        ));
    }
    Ok(())
}

/// `⌈x⌉` as a count, refused when it is not finite or does not fit.
///
/// # Errors
/// [`QError::Unsupported`] above [`MAX_REPORTED_SHOTS`]; [`QError::Numeric`]
/// for a value that is negative or not finite.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "the value was checked to lie in [0, 9e18], inside u64"
)]
pub fn ceil_count(x: f64) -> Result<u64> {
    if !(x.is_finite() && x >= 0.0) {
        return Err(QError::Numeric {
            operation: "shot count".into(),
            message: format!("the required number of shots evaluated to {x}"),
        });
    }
    if x > MAX_REPORTED_SHOTS {
        return Err(QError::Unsupported {
            what: format!("a shot count of {x:e}"),
            hint: Some(format!(
                "counts above {MAX_REPORTED_SHOTS:e} are refused, not saturated; loosen the \
                 target"
            )),
        });
    }
    Ok(x.ceil() as u64)
}

/// The Hoeffding multiplier `2 ln(2L/δ)`.
///
/// An estimator that is a sum over independent shots, with `Σ_g λ_g²/n_g`
/// the sum over settings of the squared half-range of one shot divided by the
/// shots spent there, is within `ε` of its mean for all `L` estimates at once
/// with probability at least `1 − δ` when
/// `Σ_g λ_g²/n_g ≤ ε² / (2 ln(2L/δ))`.
#[must_use]
pub fn hoeffding_multiplier(estimates: usize, failure_probability: f64) -> f64 {
    2.0 * (2.0 * estimates as f64 / failure_probability).ln()
}

/// Samples for the empirical mean under Bernstein's inequality:
/// `N = ⌈(2V + 2bε/3) ln(2L/δ) / ε²⌉`.
///
/// `variance` bounds the variance of one sample and `deviation` bounds
/// `|X − E X|`.
///
/// # Errors
/// As [`check_target`] and [`ceil_count`]; [`QError::InvalidInput`] for a
/// negative or non-finite variance or deviation bound.
pub fn bernstein_shots(
    variance: f64,
    deviation: f64,
    epsilon: f64,
    estimates: usize,
    failure_probability: f64,
) -> Result<u64> {
    check_target(epsilon, failure_probability, estimates)?;
    check_moment("variance", variance)?;
    check_moment("deviation", deviation)?;
    let log = (2.0 * estimates as f64 / failure_probability).ln();
    let shots =
        2.0f64.mul_add(variance, 2.0 * deviation * epsilon / 3.0) * log / (epsilon * epsilon);
    Ok(ceil_count(shots)?.max(1))
}

/// A median-of-means design: `batches` batches of `batch_size` samples.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MedianOfMeans {
    /// Samples in each batch, `⌈4V/ε²⌉`.
    pub batch_size: u64,
    /// Number of batches, `⌈8 ln(L/δ)⌉`.
    pub batches: u64,
}

impl MedianOfMeans {
    /// Total samples, `batch_size × batches`.
    ///
    /// # Errors
    /// [`QError::Unsupported`] when the product does not fit a `u64`.
    pub fn total(&self) -> Result<u64> {
        self.batch_size
            .checked_mul(self.batches)
            .ok_or_else(|| QError::Unsupported {
                what: "a median-of-means sample count beyond 64 bits".into(),
                hint: Some("loosen the target".into()),
            })
    }
}

/// The median-of-means design of the module documentation.
///
/// # Errors
/// As [`check_target`] and [`ceil_count`]; [`QError::InvalidInput`] for a
/// negative or non-finite variance bound.
pub fn median_of_means(
    variance: f64,
    epsilon: f64,
    estimates: usize,
    failure_probability: f64,
) -> Result<MedianOfMeans> {
    check_target(epsilon, failure_probability, estimates)?;
    check_moment("variance", variance)?;
    let batch_size = ceil_count(4.0 * variance / (epsilon * epsilon))?.max(1);
    let batches = ceil_count(8.0 * (estimates as f64 / failure_probability).ln())?.max(1);
    Ok(MedianOfMeans {
        batch_size,
        batches,
    })
}

/// Samples for the empirical mean under the normal approximation:
/// `N = ⌈z² σ² / ε²⌉` with `z` the two-sided quantile at `δ/L`.
///
/// # Errors
/// As [`check_target`], [`normal_two_sided_quantile`] and [`ceil_count`].
pub fn clt_shots(
    variance: f64,
    epsilon: f64,
    estimates: usize,
    failure_probability: f64,
) -> Result<u64> {
    check_target(epsilon, failure_probability, estimates)?;
    check_moment("variance", variance)?;
    let z = normal_two_sided_quantile(failure_probability / estimates as f64)?;
    Ok(ceil_count(z * z * variance / (epsilon * epsilon))?.max(1))
}

fn check_moment(name: &str, value: f64) -> Result<()> {
    if !(value.is_finite() && value >= 0.0) {
        return Err(invalid(
            name,
            format!("a {name} bound must be non-negative and finite, not {value}"),
        ));
    }
    Ok(())
}

/// Where [`erfc`] changes from the power series to the continued fraction.
const ERFC_SWITCH: f64 = 2.5;

/// Depth of the continued fraction, evaluated from the bottom up.
const ERFC_DEPTH: u32 = 400;

/// The complementary error function for `x ≥ 0`.
///
/// Below 2.5 it is one minus the all-positive series
/// `erf(x) = (2/√π) e^{−x²} Σ_n 2ⁿ x^{2n+1} / (1·3·…·(2n+1))`; above, the
/// continued fraction
/// `erfc(x) = e^{−x²} / (√π (x + (1/2)/(x + 1/(x + (3/2)/(x + …)))))`,
/// which keeps relative accuracy in the tail where `1 − erf` would not.
/// Negative arguments use `erfc(−x) = 2 − erfc(x)`.
#[must_use]
pub fn erfc(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x < 0.0 {
        return 2.0 - erfc(-x);
    }
    if x < ERFC_SWITCH {
        let mut term = x;
        let mut sum = x;
        let mut n = 0.0;
        while term > sum * 1e-17 {
            n += 1.0;
            term *= 2.0 * x * x / 2.0f64.mul_add(n, 1.0);
            sum += term;
        }
        return 1.0 - 2.0 / PI.sqrt() * (-x * x).exp() * sum;
    }
    let mut tail = x;
    for m in (1..=ERFC_DEPTH).rev() {
        tail = x + f64::from(m) / 2.0 / tail;
    }
    (-x * x).exp() / (PI.sqrt() * tail)
}

/// `z` such that a standard normal variable exceeds `z` in absolute value
/// with probability `tail`: the solution of `erfc(z/√2) = tail`, by bisection.
///
/// # Errors
/// [`QError::InvalidInput`] unless `tail` lies in
/// `[MIN_FAILURE_PROBABILITY, 1]`.
pub fn normal_two_sided_quantile(tail: f64) -> Result<f64> {
    if !(MIN_FAILURE_PROBABILITY..=1.0).contains(&tail) {
        return Err(invalid(
            "tail",
            format!("a two-sided tail probability must lie in [1e-300, 1], not {tail}"),
        ));
    }
    let (mut low, mut high) = (0.0f64, 40.0f64);
    for _ in 0..200 {
        let mid = 0.5 * (low + high);
        if erfc(mid / SQRT_2) > tail {
            low = mid;
        } else {
            high = mid;
        }
    }
    Ok(0.5 * (low + high))
}

/// The median: the middle value, or the mean of the two middle values.
///
/// Sorts `values` in place. `None` for an empty slice.
pub fn median(values: &mut [f64]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    values.sort_by(f64::total_cmp);
    let mid = values.len() / 2;
    Some(if values.len().is_multiple_of(2) {
        0.5 * (values[mid - 1] + values[mid])
    } else {
        values[mid]
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `⌈x⌉` for the small positive values of these tests, written without
    /// `ceil_count` so that the expected values do not pass through the code
    /// under test.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "test values are small and positive"
    )]
    fn ceil(x: f64) -> u64 {
        x.ceil() as u64
    }

    /// `erf` at 0.5, 1 and 2 as tabulated to ten decimals in Abramowitz and
    /// Stegun, "Handbook of Mathematical Functions" (1964), Table 7.1.
    #[test]
    fn erfc_matches_the_tabulated_error_function() {
        let table = [
            (0.5, 0.520_499_877_8),
            (1.0, 0.842_700_792_9),
            (2.0, 0.995_322_265_0),
        ];
        for (x, erf) in table {
            let got = 1.0 - erfc(x);
            assert!(
                (got - erf).abs() < 6e-11,
                "erf({x}) = {got}, tabulated {erf}"
            );
        }
        assert!((erfc(0.0) - 1.0).abs() < 1e-15);
        assert!((erfc(-1.0) + erfc(1.0) - 2.0).abs() < 1e-15);
    }

    /// The tail against its definition, `(2/√π) ∫ₓ^∞ e^{−t²} dt`, by composite
    /// Simpson quadrature: a computation that shares nothing with the series
    /// or the continued fraction.
    #[test]
    fn erfc_matches_quadrature_of_its_definition() {
        for x in [0.3, 1.7, 2.4, 2.6, 3.0, 5.0, 7.0] {
            let (width, panels) = (12.0, 240_000);
            let h = width / f64::from(panels);
            let f = |t: f64| (-t * t).exp();
            let mut sum = f(x) + f(x + width);
            for k in 1..panels {
                let weight = if k % 2 == 1 { 4.0 } else { 2.0 };
                sum += weight * f(x + f64::from(k) * h);
            }
            let quadrature = 2.0 / PI.sqrt() * sum * h / 3.0;
            let got = erfc(x);
            assert!(
                ((got - quadrature) / quadrature).abs() < 1e-9,
                "erfc({x}) = {got:e}, quadrature {quadrature:e}"
            );
        }
    }

    /// The series and the continued fraction agree where one hands over to
    /// the other.
    #[test]
    fn the_two_branches_of_erfc_agree_at_the_switch() {
        let below = erfc(ERFC_SWITCH - 1e-9);
        let above = erfc(ERFC_SWITCH + 1e-9);
        assert!(
            ((below - above) / above).abs() < 1e-7,
            "{below:e} {above:e}"
        );
        let x: f64 = 2.6;
        let mut term = x;
        let mut sum = x;
        let mut n = 0.0;
        while term > sum * 1e-17 {
            n += 1.0;
            term *= 2.0 * x * x / (2.0 * n + 1.0);
            sum += term;
        }
        let series = 1.0 - 2.0 / PI.sqrt() * (-x * x).exp() * sum;
        assert!(((series - erfc(x)) / erfc(x)).abs() < 1e-10);
    }

    /// The familiar quantiles: 68.27 %, 95 % and 99 % two-sided.
    #[test]
    fn normal_quantiles_match_the_familiar_ones() {
        let cases = [
            (0.317_310_507_862_914_1, 1.0),
            (0.05, 1.959_963_984_540_054),
            (0.01, 2.575_829_303_548_900_4),
        ];
        for (tail, z) in cases {
            let got = normal_two_sided_quantile(tail).unwrap();
            assert!((got - z).abs() < 1e-10, "{tail}: {got} vs {z}");
        }
        assert!(normal_two_sided_quantile(0.0).is_err());
        assert!(normal_two_sided_quantile(1.5).is_err());
    }

    #[test]
    fn the_median_takes_the_middle() {
        assert_eq!(median(&mut []), None);
        assert_eq!(median(&mut [3.0, 1.0, 2.0]), Some(2.0));
        assert_eq!(median(&mut [4.0, 1.0, 2.0, 3.0]), Some(2.5));
    }

    /// The counts are the stated formulas, evaluated by hand.
    #[test]
    fn shot_formulas_evaluate_as_written() {
        // Bernstein: (2·9 + 2·10·0.1/3)·ln(2·4/0.05)/0.01.
        let bernstein = bernstein_shots(9.0, 10.0, 0.1, 4, 0.05).unwrap();
        let expected = (18.0 + 2.0 / 3.0) * (160.0f64).ln() / 0.01;
        assert_eq!(bernstein, ceil(expected));
        // Median of means: ⌈4·9/0.01⌉ per batch, ⌈8 ln(4/0.05)⌉ batches.
        let design = median_of_means(9.0, 0.1, 4, 0.05).unwrap();
        assert_eq!(design.batch_size, 3600);
        assert_eq!(design.batches, ceil(8.0 * 80.0f64.ln()));
        assert_eq!(design.total().unwrap(), 3600 * design.batches);
        // CLT: one estimate at δ = 0.05 is z = 1.96.
        let clt = clt_shots(1.0, 0.1, 1, 0.05).unwrap();
        assert_eq!(clt, ceil(1.959_963_984_540_054f64.powi(2) * 100.0));
        assert!((hoeffding_multiplier(1, 0.05) - 2.0 * 40.0f64.ln()).abs() < 1e-14);
    }

    #[test]
    fn malformed_targets_and_unrepresentable_counts_are_refused() {
        assert!(check_target(0.0, 0.1, 1).is_err());
        assert!(check_target(f64::NAN, 0.1, 1).is_err());
        assert!(check_target(0.1, 0.0, 1).is_err());
        assert!(check_target(0.1, 1.0, 1).is_err());
        assert!(check_target(0.1, 0.1, 0).is_err());
        assert!(bernstein_shots(-1.0, 1.0, 0.1, 1, 0.1).is_err());
        assert!(matches!(
            clt_shots(1.0, 1e-12, 1, 0.05),
            Err(QError::Unsupported { .. })
        ));
        assert!(ceil_count(f64::INFINITY).is_err());
        assert_eq!(
            Confidence::Estimate.schema_basis(),
            ConfidenceBasis::Heuristic
        );
        assert_eq!(Confidence::Bound.schema_basis(), ConfidenceBasis::Bound);
    }
}
