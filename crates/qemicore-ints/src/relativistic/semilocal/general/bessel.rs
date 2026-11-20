//! Exponentially scaled modified spherical Bessel functions of the first kind,
//! `ĩ_λ(x) = e^{−x} i_λ(x)` for `0 ≤ λ ≤ 7`, scalar-generic.
//!
//! Two regimes, both free of cancellation where they are used:
//!
//! - `x ≤ SERIES_LIMIT`: the positive power series (DLMF 10.53.3)
//!   `i_λ(x) = x^λ/(2λ+1)!! Σ_k (x²/2)^k / (k! Π_{j=1}^{k}(2λ+2j+1))`,
//!   with a term count fixed by `x` alone, then multiplied by `e^{−x}`.
//! - `x > SERIES_LIMIT`: the closed forms `ĩ_0 = (1−e^{−2x})/(2x)` and
//!   `ĩ_1 = [(1+e^{−2x}) − (1−e^{−2x})/x]/(2x)` (DLMF 10.49.8) and the upward
//!   recurrence `ĩ_{n+1} = ĩ_{n−1} − (2n+1)/x ĩ_n` (DLMF 10.51.4). Upward
//!   recurrence of the minimal solution loses at most a few units in the last
//!   place for `x > 16`, `n ≤ 7`; the tests hold both regimes against a
//!   compensated series (`x ≤ 40`) and a 90-digit decimal table (`x ≥ 45`).
//!
//! No growing exponential is ever formed, so the caller combines `ĩ_λ` with
//! the Gaussian envelope `e^{−α(r−d)²}` without overflow.

use qemicore_tensor::dual::{Certificate, Real};

/// Below or at this argument the power series is used.
pub(super) const SERIES_LIMIT: f64 = 16.0;

/// Highest order evaluated.
pub(super) const ORDER_MAX: usize = 7;

/// The first-derivative accuracy the tests measure: relative error of the
/// dual tangent against `ĩ_λ' = ĩ_{λ+1} + (λ/x − 1) ĩ_λ` on the test grid
/// (largest seen when set: 2.4e-15; values 6.5e-16). Nested duals are refused.
pub(super) const CERTIFICATE: Certificate = Certificate::new(
    "qemicore_ints::relativistic::semilocal::general::bessel::scaled",
    &[1e-13],
);

/// `ĩ_λ(x)` for `λ = 0..=lmax` into `out[..=lmax]`. `x ≥ 0` is the caller's
/// contract (a product of nonnegative distances and exponents).
pub(super) fn scaled<R: Real>(x: R, lmax: usize, out: &mut [R; ORDER_MAX + 2]) {
    debug_assert!(lmax <= ORDER_MAX + 1);
    let value = x.value();
    if value <= SERIES_LIMIT {
        let envelope = (-x).exp();
        let half_square = x * x * R::from_f64(0.5);
        // Fixed by the value alone: enough for the series and its tangent.
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let terms = 24 + (3.0 * value).ceil() as usize;
        let mut power = R::ONE;
        let mut double_factorial = 1.0;
        for (lambda, slot) in out.iter_mut().enumerate().take(lmax + 1) {
            if lambda > 0 {
                power *= x;
                double_factorial *= (2 * lambda + 1) as f64;
            }
            let mut term = R::ONE;
            let mut total = R::ONE;
            for k in 1..terms {
                term *= half_square / R::from_f64((k * (2 * lambda + 2 * k + 1)) as f64);
                total += term;
            }
            *slot = envelope * power * total / R::from_f64(double_factorial);
        }
        return;
    }
    let inv = R::ONE / x;
    let one_minus = -(R::from_f64(-2.0) * x).exp_m1();
    let tail = (R::from_f64(-2.0) * x).exp();
    out[0] = R::from_f64(0.5) * inv * one_minus;
    if lmax >= 1 {
        out[1] = R::from_f64(0.5) * inv * (R::ONE + tail - one_minus * inv);
    }
    for n in 1..lmax {
        let previous = out[n - 1];
        let current = out[n];
        out[n + 1] = previous - R::from_f64((2 * n + 1) as f64) * inv * current;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qemicore_tensor::dual::Dual;

    /// e^{-x} x^λ/(2λ+1)!! Σ_k (x²/2)^k/(k! Π(2λ+2j+1)) with a compensated
    /// (two-sum) accumulation: an evaluation independent of both production
    /// regimes, used for x ≤ 40 where every factor is representable.
    fn reference(lambda: usize, x: f64) -> f64 {
        let half_square = x * x / 2.0;
        let mut term = 1.0_f64;
        let (mut hi, mut lo) = (1.0_f64, 0.0_f64);
        let mut k = 1;
        loop {
            term *= half_square / (k * (2 * lambda + 2 * k + 1)) as f64;
            let s = hi + term;
            let bp = s - hi;
            lo += (hi - (s - bp)) + (term - bp);
            hi = s;
            if term < 1e-22 * hi {
                break;
            }
            k += 1;
        }
        let mut df = 1.0;
        for j in (1..=2 * lambda + 1).step_by(2) {
            df *= j as f64;
        }
        (-x).exp() * x.powi(i32::try_from(lambda).unwrap()) / df * (hi + lo)
    }

    /// Large-argument rows: the same series summed in 90-digit decimal
    /// arithmetic (Python `decimal`, one-time, printed to 17 digits).
    #[allow(clippy::unreadable_literal, clippy::excessive_precision)]
    const LARGE: [(f64, [f64; 8]); 4] = [
        (
            45.0,
            [
                1.11111111111111115e-02,
                1.08641975308641971e-02,
                1.03868312757201646e-02,
                9.71010516689529112e-03,
                8.87637047198089682e-03,
                7.93483107249911071e-03,
                6.93674509870333654e-03,
                5.93088248842925814e-03,
            ],
        ),
        (
            80.0,
            [
                6.25000000000000035e-03,
                6.17187500000000028e-03,
                6.01855468750000025e-03,
                5.79571533203124961e-03,
                5.51142959594726548e-03,
                5.17567950248718281e-03,
                4.79977366435527762e-03,
                4.39571628202945017e-03,
            ],
        ),
        (
            150.0,
            [
                3.33333333333333355e-03,
                3.31111111111111103e-03,
                3.26711111111111126e-03,
                3.20220740740740761e-03,
                3.11767476543209875e-03,
                3.01514692148148163e-03,
                2.89656399119012347e-03,
                2.76411137557833761e-03,
            ],
        ),
        (
            300.0,
            [
                1.66666666666666677e-03,
                1.66111111111111103e-03,
                1.65005555555555565e-03,
                1.63361018518518508e-03,
                1.61193798456790130e-03,
                1.58525204564814812e-03,
                1.55381207622746912e-03,
                1.51792018901162457e-03,
            ],
        ),
    ];

    #[test]
    fn both_regimes_match_independent_references_to_a_few_ulps() {
        let mut worst: f64 = 0.0;
        let mut check = |x: f64, want: &dyn Fn(usize) -> f64| {
            let mut out = [0.0; ORDER_MAX + 2];
            scaled(x, ORDER_MAX, &mut out);
            for (lambda, &got) in out.iter().enumerate().take(ORDER_MAX + 1) {
                let w = want(lambda);
                if w < 1e-280 {
                    continue;
                }
                worst = worst.max(((got - w) / w).abs());
            }
        };
        for &x in &[
            1e-6, 1e-3, 0.1, 0.5, 1.0, 2.5, 4.0, 7.0, 10.0, 15.9, 16.0, 16.1, 20.0, 30.0, 40.0,
        ] {
            check(x, &|lambda| reference(lambda, x));
        }
        for (x, row) in LARGE {
            check(x, &|lambda| row[lambda]);
        }
        assert!(worst < 5e-15, "worst relative error {worst:e}");
    }

    #[test]
    fn zero_argument_is_exact_and_orders_above_zero_vanish() {
        let mut out = [1.0; ORDER_MAX + 2];
        scaled(0.0, ORDER_MAX, &mut out);
        assert!((out[0] - 1.0).abs() < f64::MIN_POSITIVE);
        assert!(out[1..=ORDER_MAX].iter().all(|&v| v == 0.0));
    }

    #[test]
    fn dual_tangent_matches_the_recurrence_derivative() {
        let mut worst: f64 = 0.0;
        for &x in &[0.05, 0.7, 3.0, 9.0, 15.5, 16.5, 25.0, 60.0, 200.0] {
            let mut out = [Dual::constant(0.0); ORDER_MAX + 2];
            scaled(
                Dual {
                    value: x,
                    derivative: 1.0,
                },
                ORDER_MAX + 1,
                &mut out,
            );
            for lambda in 0..=ORDER_MAX {
                let want = out[lambda + 1].value + (lambda as f64 / x - 1.0) * out[lambda].value;
                let got = out[lambda].derivative;
                let scale = out[lambda].value.abs().max(want.abs());
                if scale < 1e-280 {
                    continue;
                }
                worst = worst.max(((got - want) / scale).abs());
            }
        }
        assert!(worst < 1e-13, "worst relative tangent error {worst:e}");
    }
}
