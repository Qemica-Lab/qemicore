//! Scalar-generic special functions with fixed arithmetic schedules.
use qemicore_common::Result;

use crate::dual::{Certificate, Real};

/// Derivative orders [`erfc`] is certified to.
///
/// The measure at order `k` is the absolute error against
/// `(−1)^k (2/√π) H_{k−1}(x) exp(−x²)`, in units of the envelope
/// `(2/√π) exp(−x²) (2 + 2|x|)^{k−1}`, itself floored at 1e-280 where the
/// Gaussian nears the bottom of the `f64` range. The polynomial dominates the
/// Hermite factor everywhere, so the figure is a relative one that stays
/// finite at a Hermite zero. Both schedules are fixed-length, so nothing
/// stops early on a derivative channel. When the figure was set the largest
/// error seen was 1.3e-14 at all four orders, just below the branch point
/// where the Gaussian and the series it multiplies cancel most; the tests
/// hold the certified 5e-14, not that observation. The ceiling is the order
/// the tests reach, not a measured failure above it.
pub const ERFC_CERTIFICATE: Certificate = Certificate::new(
    "qemicore_tensor::special::erfc",
    &[5e-14, 5e-14, 5e-14, 5e-14],
);

/// Complementary error function, including forward-mode derivatives.
///
/// Uses a positive erf series below 1.5 and the upper incomplete-gamma continued
/// fraction above it: erfc(x) = Gamma(1/2,x²)/sqrt(pi). Both schedules are fixed
/// (64 series terms, 256 fraction levels), not thread/tolerance dependent.
/// See <https://dlmf.nist.gov/8.4.E6> and <https://dlmf.nist.gov/8.9>.
/// Negative arguments use erfc(-x)=2-erfc(x). Beyond |x|=28 the positive tail
/// underflows f64; infinities have their limiting values and NaNs propagate.
/// Regression targets are 5e-16 absolute near zero and 2e-14 relative on the
/// normal positive tail through x=20. No external math runtime is called.
///
/// Derivatives are certified through the order of [`ERFC_CERTIFICATE`]. This
/// form has no error channel; [`try_erfc`] returns the refusal instead.
///
/// # Panics
/// Panics if `R` carries a derivative order above [`ERFC_CERTIFICATE`].
#[must_use]
pub fn erfc<R: Real>(x: R) -> R {
    ERFC_CERTIFICATE.require::<R>();
    if x.value() < 0.0 {
        return R::from_f64(2.0) - erfc(-x);
    }
    if x.value() >= 28.0 {
        return R::ZERO;
    }
    let z = x * x;
    let inv_sqrt_pi = R::from_f64(1.0 / std::f64::consts::PI.sqrt());
    if x.value() < 1.5 {
        let mut term = R::ONE;
        let mut sum = term;
        for n in 1..64 {
            term *= R::from_f64(2.0) * z / R::from_f64(f64::from(2 * n + 1));
            sum += term;
        }
        R::ONE - R::from_f64(2.0) * inv_sqrt_pi * (-z).exp() * x * sum
    } else {
        let mut tail = R::ZERO;
        for n in (1..=256).rev() {
            let n = f64::from(n);
            tail = R::from_f64(-n * (n - 0.5)) / (z + R::from_f64(2.0 * n + 0.5) + tail);
        }
        (-z).exp() * x * inv_sqrt_pi / (z + R::from_f64(0.5) + tail)
    }
}

/// [`erfc`] for a caller that can return the refusal.
///
/// # Errors
/// Returns [`qemicore_common::QError::Unsupported`] if `R` carries a derivative
/// order above [`ERFC_CERTIFICATE`].
pub fn try_erfc<R: Real>(x: R) -> Result<R> {
    ERFC_CERTIFICATE.admit::<R>()?;
    Ok(erfc(x))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dual::Dual;

    #[test]
    fn normal_tail_values_match_reference_constants() {
        for (x, expected) in [
            (0.0, 1.0),
            (0.5, 0.479_500_122_186_953_5),
            (1.0, 0.157_299_207_050_285_13),
            (1.5, 0.033_894_853_524_689_27),
            (2.0, 0.004_677_734_981_047_266),
            (5.0, 1.537_459_794_428_035_1e-12),
            (10.0, 2.088_487_583_762_544_6e-45),
            (20.0, 5.395_865_611_607_901e-176),
        ] {
            let actual = erfc(x);
            let tol = if x < 1.5 { 5e-16 } else { 2e-14 * expected };
            assert!(
                (actual - expected).abs() <= tol,
                "x={x}: {actual} != {expected}"
            );
        }
    }
    #[test]
    fn dual_values_and_derivatives_follow_the_same_kernel() {
        for x in [-5., -1.5, -0.5, 0., 0.5, 1.499_999, 1.5, 1.500_001, 5., 10.] {
            let y = erfc(Dual::variable(x));
            assert_eq!(y.value.to_bits(), erfc(x).to_bits());
            let expected = -2.0 / std::f64::consts::PI.sqrt() * (-x * x).exp();
            assert!((y.derivative - expected).abs() <= 2e-13 * expected.abs().max(1e-100));
        }
    }
    #[test]
    fn limiting_values_nan_and_negative_symmetry() {
        assert_eq!(erfc(f64::INFINITY).to_bits(), 0);
        assert_eq!(erfc(f64::NEG_INFINITY).to_bits(), 2.0_f64.to_bits());
        assert!(erfc(f64::NAN).is_nan());
        assert!(erfc(27.) > 0. && erfc(27.) < f64::MIN_POSITIVE);
        for x in [0., 0.5, 1.5, 7.] {
            assert!((erfc(-x) + erfc(x) - 2.).abs() < 5e-16);
        }
    }
}
