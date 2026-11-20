//! Median-centered empirical intervals with conformal-style quantile ranks.
//! The same observations fit the median and scores; this is not an independent
//! split-conformal calibration or a certificate of predictive coverage.

use qemicore_common::{QError, Result};

/// An empirical benchmark interval at a stated nominal coverage.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Interval {
    /// Half-width, in the units of the residuals.
    ///
    /// Symmetric about the **median-corrected** prediction, not about zero: a
    /// method with a systematic bias has residuals centred somewhere else, and
    /// an interval about zero would have to be wide enough to reach the bias
    /// before it started covering the scatter.
    pub half_width: f64,
    /// Median residual, the systematic part.
    ///
    /// A method that always errs one way has a non-zero median, and subtracting
    /// it is a *correction* rather than a fudge: it is the same quantity an
    /// empirical scaling factor captures, measured rather than assumed.
    pub median: f64,
    /// Coverage the interval was built for, e.g. `0.90`.
    pub coverage: f64,
    /// Residuals it was built from.
    pub count: usize,
}

impl Interval {
    /// How far **below** and **above** a computed value the true one may lie,
    /// both non-negative.
    ///
    /// # The sign convention, spelled out
    ///
    /// A residual is `computed − reference`. A positive median means the method
    /// overshoots, so the truth sits *below* the computed value — that is a
    /// deviation on the `minus` side, of up to `median + half_width`. On the
    /// `plus` side the truth can exceed the computed value only by
    /// `half_width − median`, which is **negative** when the bias is larger than
    /// the scatter: the entire interval then lies below the computed value and
    /// the upper deviation is zero, not the absolute value of a negative number.
    ///
    /// The first version took absolute values on both sides, which reported a
    /// method that always overshoots by two as one that might also undershoot
    /// by two. The test that pins the asymmetry is what caught it.
    #[must_use]
    pub fn deviations(&self) -> (f64, f64) {
        (
            (self.median + self.half_width).max(0.0),
            (self.half_width - self.median).max(0.0),
        )
    }
}

/// The conformal rank: which order statistic the interval uses.
///
/// `⌈(1−α)(n+1)⌉`, with a nudge below the ceiling. The nudge is not cosmetic:
/// `0.9 × 10` is `9.000000000000002` in floating point, and without it a
/// sample of nine — exactly enough for 90% coverage on paper — was refused as
/// needing ten. One helper serves both [`minimum_sample`] and [`interval`], so
/// the two cannot disagree about where the boundary is.
fn rank(coverage: f64, n: usize) -> usize {
    let raw = (coverage * (n as f64 + 1.0) - 1e-9).ceil().max(1.0);
    // `raw` is at least one and at most `n + 1`, so the cast neither truncates
    // nor loses a sign; the lints cannot see the bounds and are told so.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    {
        raw as usize
    }
}

/// The smallest sample that can support a coverage.
///
/// The conformal quantile is the `⌈(1−α)(n+1)⌉`-th order statistic, which must
/// be at most `n`. Rearranged: `n ≥ (1−α)/α`. Nineteen residuals for 95%, nine
/// for 90%, four for 80%.
#[must_use]
pub fn minimum_sample(coverage: f64) -> usize {
    if !(coverage > 0.0 && coverage < 1.0) {
        return usize::MAX;
    }
    // The closed form `n ≥ (1−α)/α` is right to within the rounding that
    // `rank` nudges, so the answer is within one of it: start there and step
    // until the rank fits, using the same rounding `interval` will use. Bounded
    // by construction, unlike an open search the lint rightly distrusts.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let guess = (coverage / (1.0 - coverage)).floor().max(1.0) as usize;
    (guess.saturating_sub(1)..=guess.saturating_add(2))
        .find(|&n| n >= 1 && rank(coverage, n) <= n)
        .unwrap_or(usize::MAX)
}

/// Build a median-centered empirical interval from residuals.
///
/// Residuals are `computed − reference`, in any consistent unit; the interval
/// comes back in the same one.
///
/// # Errors
/// Returns [`QError::InvalidInput`] for a coverage outside `(0, 1)`, a
/// non-finite residual, or **a sample too small to support the requested
/// coverage** — which is refused rather than widened, because an interval that
/// claims a coverage its data cannot support is worse than none.
/// Finite inputs whose centered scores or interval endpoints overflow are also
/// refused; they are not dropped or represented by infinite uncertainty.
pub fn interval(residuals: &[f64], coverage: f64) -> Result<Interval> {
    if !(coverage.is_finite() && coverage > 0.0 && coverage < 1.0) {
        return Err(QError::InvalidInput {
            field: "coverage".into(),
            message: format!("expected a coverage strictly between 0 and 1, got {coverage}"),
        });
    }
    if residuals.iter().any(|r| !r.is_finite()) {
        return Err(QError::InvalidInput {
            field: "residuals".into(),
            message: "a non-finite residual: a calculation that failed cannot contribute \
                      to a calibration, and dropping it silently would bias the interval \
                      toward the systems that happened to work"
                .into(),
        });
    }
    let needed = minimum_sample(coverage);
    if residuals.len() < needed {
        return Err(QError::InvalidInput {
            field: "residuals".into(),
            message: format!(
                "{} residuals cannot support {:.0}% coverage; the conformal quantile is \
                 the ceil((1-a)(n+1))-th order statistic and needs at least {needed}. \
                 Widen the interval by asking for less coverage, or calibrate on more \
                 systems — but do not claim this one",
                residuals.len(),
                100.0 * coverage
            ),
        });
    }

    let mut sorted: Vec<f64> = residuals.to_vec();
    sorted.sort_by(f64::total_cmp);
    let median = if sorted.len() % 2 == 1 {
        sorted[sorted.len() / 2]
    } else {
        let lower = sorted[sorted.len() / 2 - 1];
        let upper = sorted[sorted.len() / 2];
        let sum = lower + upper;
        if sum.is_finite() {
            // Preserve the established arithmetic, including subnormal rounding.
            0.5 * sum
        } else {
            // Overflow requires same-sign large operands. Halving them first
            // cannot underflow here and keeps their representable midpoint.
            0.5 * lower + 0.5 * upper
        }
    };

    // The conformity score is the absolute residual about the median, so the
    // interval covers the *scatter* and the median carries the bias. Scoring
    // about zero instead folds a systematic error into the width, which makes a
    // biased method look imprecise rather than wrong.
    let mut scores: Vec<f64> = residuals.iter().map(|r| (r - median).abs()).collect();
    if scores.iter().any(|score| !score.is_finite()) {
        return Err(QError::InvalidInput {
            field: "residuals".into(),
            message: "centered residual magnitude overflows; no observations were dropped".into(),
        });
    }
    scores.sort_by(f64::total_cmp);
    let half_width = scores[rank(coverage, scores.len()).min(scores.len()) - 1];
    if !(median + half_width).is_finite() || !(half_width - median).is_finite() {
        return Err(QError::InvalidInput {
            field: "residuals".into(),
            message: "empirical interval endpoint overflows".into(),
        });
    }

    Ok(Interval {
        half_width,
        median,
        coverage,
        count: residuals.len(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The interval covers the stated fraction of the data it was built from.
    ///
    /// The weakest form of the guarantee — in-sample coverage — but the one that
    /// fails immediately if the order statistic is off by one, which is the
    /// classic mistake in this formula.
    #[test]
    fn the_interval_covers_its_own_sample() {
        let residuals: Vec<f64> = (0..40).map(|i| f64::from(i) * 0.1 - 2.0).collect();
        for coverage in [0.80, 0.90, 0.95] {
            let calibrated = interval(&residuals, coverage).expect("interval");
            let covered = residuals
                .iter()
                .filter(|r| (**r - calibrated.median).abs() <= calibrated.half_width)
                .count();
            let fraction = covered as f64 / residuals.len() as f64;
            assert!(
                fraction >= coverage,
                "{coverage:.2} coverage requested, {fraction:.3} achieved"
            );
        }
    }

    /// A held-out synthetic check, not a distribution-free coverage proof.
    /// Fit the median and scores on one half and count coverage on the other;
    /// this fixture checks transfer beyond the fitted observations but does
    /// not establish validity for other populations or molecular jobs.
    #[test]
    fn the_interval_covers_data_it_never_saw() {
        // A deliberately non-Gaussian population: skewed and heavy-tailed, which
        // is what a method's residuals against a better one actually look like
        // and what a mean-and-sigma interval gets wrong.
        let population: Vec<f64> = (0..400)
            .map(|i| {
                let x = f64::from(i) / 400.0;
                // Exponential-ish tail on one side, tight on the other.
                if i % 7 == 0 { 3.0 * x * x * x } else { 0.2 * x }
            })
            .collect();
        let calibrate: Vec<f64> = population.iter().step_by(2).copied().collect();
        let held_out: Vec<f64> = population.iter().skip(1).step_by(2).copied().collect();

        let model = interval(&calibrate, 0.90).expect("interval");
        let covered = held_out
            .iter()
            .filter(|r| (**r - model.median).abs() <= model.half_width)
            .count();
        let fraction = covered as f64 / held_out.len() as f64;
        assert!(
            fraction >= 0.85,
            "held-out coverage {fraction:.3} against a nominal 0.90"
        );
    }

    /// A sample too small for the requested coverage is **refused**.
    ///
    /// The rule that keeps this honest. Nine residuals cannot support 95%
    /// coverage — the required order statistic does not exist — and returning a
    /// widened interval anyway would put a number on a claim the data cannot
    /// make.
    #[test]
    fn a_sample_too_small_for_the_coverage_is_refused() {
        let few: Vec<f64> = (0..9).map(f64::from).collect();
        assert_eq!(minimum_sample(0.90), 9);
        assert_eq!(minimum_sample(0.95), 19);
        assert!(
            interval(&few, 0.90).is_ok(),
            "nine is exactly enough for 90%"
        );
        let error = interval(&few, 0.95).expect_err("nine cannot support 95%");
        assert_eq!(error.code(), "INVALID_INPUT");
        assert!(error.to_string().contains("at least 19"), "{error}");
    }

    /// A systematic bias goes into the median, not into the width.
    ///
    /// A method that always errs one way is *wrong*, not imprecise, and an
    /// interval about zero would have to be wide enough to reach the bias before
    /// it covered any of the scatter. Two samples differing only by a constant
    /// shift must therefore have the same half-width.
    #[test]
    fn a_systematic_bias_moves_the_median_and_not_the_width() {
        let scatter: Vec<f64> = (0..30).map(|i| f64::from(i) * 0.01).collect();
        let shifted: Vec<f64> = scatter.iter().map(|r| r + 5.0).collect();
        let a = interval(&scatter, 0.90).expect("interval");
        let b = interval(&shifted, 0.90).expect("interval");
        assert!(
            (a.half_width - b.half_width).abs() < 1e-12,
            "a shift changed the width from {} to {}",
            a.half_width,
            b.half_width
        );
        assert!((b.median - a.median - 5.0).abs() < 1e-12);
    }

    /// The deviations are asymmetric when the bias is, which is what reaches the
    /// error budget.
    #[test]
    fn a_biased_interval_reports_asymmetric_deviations() {
        let biased: Vec<f64> = (0..20).map(|i| 2.0 + f64::from(i) * 0.05).collect();
        let model = interval(&biased, 0.90).expect("interval");
        let (minus, plus) = model.deviations();
        assert!(
            (plus - minus).abs() > 1.0,
            "a bias of about 2 must show as asymmetry, got {minus:.3} and {plus:.3}"
        );
    }

    /// A failed calculation cannot contribute, and is refused rather than
    /// dropped.
    ///
    /// Dropping it silently would bias the interval toward the systems that
    /// happened to work — and those are systematically the easy ones.
    #[test]
    fn a_non_finite_residual_is_refused() {
        let mut residuals: Vec<f64> = (0..20).map(f64::from).collect();
        residuals.push(f64::NAN);
        assert!(interval(&residuals, 0.90).is_err());
    }

    #[test]
    fn an_impossible_coverage_is_refused() {
        let residuals: Vec<f64> = (0..40).map(f64::from).collect();
        for coverage in [0.0, 1.0, -0.1, 1.5, f64::NAN] {
            assert!(
                interval(&residuals, coverage).is_err(),
                "coverage {coverage} must be refused"
            );
        }
    }

    #[test]
    fn extreme_constant_samples_keep_their_representable_median() {
        for value in [f64::MAX, -f64::MAX] {
            let fitted = interval(&[value; 20], 0.90).unwrap();
            assert_eq!(fitted.median.to_bits(), value.to_bits());
            assert_eq!(fitted.half_width.to_bits(), 0.0_f64.to_bits());
            let (minus, plus) = fitted.deviations();
            assert!(minus.is_finite() && plus.is_finite());
            let shifted = if value > 0.0 { minus } else { plus };
            assert_eq!(shifted.to_bits(), f64::MAX.to_bits());
        }
    }

    #[test]
    fn opposite_extremes_have_finite_center_and_endpoints() {
        let residuals: Vec<_> = (0..20)
            .map(|i| if i % 2 == 0 { f64::MAX } else { -f64::MAX })
            .collect();
        let fitted = interval(&residuals, 0.90).unwrap();
        assert_eq!(fitted.median.to_bits(), 0.0_f64.to_bits());
        assert_eq!(fitted.half_width.to_bits(), f64::MAX.to_bits());
        let (minus, plus) = fitted.deviations();
        assert_eq!(minus.to_bits(), f64::MAX.to_bits());
        assert_eq!(plus.to_bits(), f64::MAX.to_bits());
    }

    #[test]
    fn overflowing_scores_are_refused_even_outside_the_selected_quantile() {
        for sign in [-1.0, 1.0] {
            let mut residuals = [sign * f64::MAX; 20];
            residuals[0] = -sign * f64::MAX;
            let error = interval(&residuals, 0.50).unwrap_err();
            assert_eq!(error.code(), "INVALID_INPUT");
            assert!(error.to_string().contains("centered residual"));
        }
    }

    #[test]
    fn finite_scores_with_overflowing_interval_endpoints_are_refused() {
        for sign in [-1.0, 1.0] {
            let mut residuals = [sign * (0.75 * f64::MAX); 30];
            residuals[..10].fill(0.0);
            let error = interval(&residuals, 0.90).unwrap_err();
            assert_eq!(error.code(), "INVALID_INPUT");
            assert!(error.to_string().contains("interval endpoint"));
        }
    }

    #[test]
    fn safe_median_path_preserves_ordinary_and_subnormal_rounding_bits() {
        for value in [0.125, -3.0, f64::from_bits(1), -f64::from_bits(1), -0.0] {
            let fitted = interval(&[value; 20], 0.90).unwrap();
            let expected = 0.5 * (value + value);
            assert_eq!(fitted.median.to_bits(), expected.to_bits());
            assert_eq!(fitted.half_width.to_bits(), 0.0_f64.to_bits());
        }
    }
}
