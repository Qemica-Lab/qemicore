//! Forward-mode dual numbers over the five density variables.
//!
//! # Why this exists
//!
//! Every functional here must supply `∂e/∂ρ_σ` and `∂e/∂σ`, and they are what
//! enters the Fock matrix — a potential that is subtly wrong still converges the
//! SCF, to the wrong answer. For the LDA and PBE the derivatives were short
//! enough to differentiate by hand and check against finite differences. LYP is
//! not: it is a page of nested rational and exponential terms in five variables,
//! and hand-differentiating it is a large surface for exactly the kind of error
//! that hides.
//!
//! A dual number carries a value and its five partial derivatives together, and
//! every arithmetic operation propagates both. Write the energy once, get the
//! derivatives exactly — to machine precision, not to a finite-difference
//! tolerance — and the chain rule cannot be misapplied because it is never
//! applied by hand.
//!
//! The default scalar remains `f64`: six numbers through every operation.
//! That is paid per grid point and is small against the `nbf²` Fock accumulation
//! at the same point.
//!
//! Instantiating [`Dual`] over [`qemicore_tensor::dual::Dual`] carries one
//! directional derivative of the value and of all five partials (twelve
//! numbers). This supplies a Hessian-vector product through the *same* energy
//! formula without changing the default first-order storage or operation order.
//! It differentiates the branch actually taken; screened or zero-gradient
//! branch conventions are not automatically the physical limiting XC kernel.
//!
//! The finite-difference checks still run against these functionals. They are no
//! longer catching chain-rule slips — they are catching a variable wired to the
//! wrong slot, which no amount of exact differentiation would notice.

use std::ops::{Add, Div, Mul, Neg, Sub};

use qemicore_tensor::dual::{Dual as Directional, Real};

/// Scalar operations needed by density-variable automatic differentiation.
///
/// This local extension leaves the shared tensor [`Real`] contract unchanged.
/// Ordinary SCF uses `f64`; nested directional differentiation uses
/// [`qemicore_tensor::dual::Dual`].
pub trait DensityScalar: Real + Default {
    /// Inverse hyperbolic sine, including any carried directional derivative.
    #[must_use]
    fn asinh(self) -> Self;
    /// Cube root, retaining the native value-channel operation.
    #[must_use]
    fn cbrt(self) -> Self;
    /// Inverse tangent, retaining the native value-channel operation.
    #[must_use]
    fn atan(self) -> Self;
}

impl DensityScalar for f64 {
    fn asinh(self) -> Self {
        f64::asinh(self)
    }
    fn cbrt(self) -> Self {
        f64::cbrt(self)
    }
    fn atan(self) -> Self {
        f64::atan(self)
    }
}

impl DensityScalar for Directional {
    fn asinh(self) -> Self {
        Self {
            value: self.value.asinh(),
            derivative: self.derivative / self.value.mul_add(self.value, 1.0).sqrt(),
        }
    }
    fn cbrt(self) -> Self {
        let value = self.value.cbrt();
        Self {
            value,
            // A fixed empty spin channel has no change in its cube root.
            // A nonzero direction at zero remains singular, not regularized.
            derivative: if self.derivative == 0.0 {
                0.0
            } else {
                self.derivative / (3.0 * value * value)
            },
        }
    }
    fn atan(self) -> Self {
        Self {
            value: self.value.atan(),
            derivative: self.derivative / self.value.mul_add(self.value, 1.0),
        }
    }
}

/// Number of variables differentiated with respect to: `ρ_α`, `ρ_β`, `σ_αα`,
/// `σ_αβ`, `σ_ββ`, in that order.
pub const VARIABLES: usize = 5;

/// A value and its gradient with respect to the five density variables.
///
/// Nest a directional scalar to differentiate the gradient without allocating
/// a full Hessian:
///
/// ```
/// use qemicore_dft::functional::dual::Dual;
/// use qemicore_tensor::dual::Dual as Directional;
///
/// let rho = Dual::variable(Directional { value: 2.0, derivative: 3.0 }, 0);
/// let energy = rho * rho;
/// // d(rho²)/d(rho) = 2 rho; its change along delta-rho = 3 is 6.
/// assert_eq!(energy.partials[0].derivative.to_bits(), 6.0_f64.to_bits());
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Dual<T = f64> {
    /// The value.
    pub value: T,
    /// Partial derivatives, indexed as described on [`VARIABLES`].
    pub partials: [T; VARIABLES],
}

impl<T: DensityScalar> Dual<T> {
    /// A constant: no dependence on any variable.
    #[must_use]
    pub const fn constant(value: T) -> Self {
        Self {
            value,
            partials: [T::ZERO; VARIABLES],
        }
    }

    /// Variable `index`, seeded with `∂/∂index = 1`.
    #[must_use]
    pub fn variable(value: T, index: usize) -> Self {
        let mut partials = [T::ZERO; VARIABLES];
        partials[index] = T::ONE;
        Self { value, partials }
    }

    /// Apply `f` with derivative `df`, by the chain rule.
    fn chain(self, f: T, df: T) -> Self {
        let mut partials = [T::ZERO; VARIABLES];
        for (out, p) in partials.iter_mut().zip(self.partials.iter()) {
            *out = df * *p;
        }
        Self { value: f, partials }
    }

    /// `self^exponent`.
    #[must_use]
    pub fn powf(self, exponent: f64) -> Self {
        if self.value.value() == 0.0 {
            return Self::constant(T::ZERO);
        }
        let value = self.value.powf(exponent);
        self.chain(
            value,
            T::from_f64(exponent) * self.value.powf(exponent - 1.0),
        )
    }

    /// `exp(self)`.
    #[must_use]
    pub fn exp(self) -> Self {
        let value = self.value.exp();
        self.chain(value, value)
    }

    /// `ln(self)`.
    #[must_use]
    pub fn ln(self) -> Self {
        self.chain(self.value.ln(), T::ONE / self.value)
    }

    /// `√self`.
    #[must_use]
    pub fn sqrt(self) -> Self {
        if self.value.value() <= 0.0 {
            return Self::constant(T::ZERO);
        }
        let value = self.value.sqrt();
        self.chain(value, T::from_f64(0.5) / value)
    }

    /// `asinh(self)`, which B88 needs.
    #[must_use]
    pub fn asinh(self) -> Self {
        self.chain(
            self.value.asinh(),
            T::ONE / self.value.mul_add(self.value, T::ONE).sqrt(),
        )
    }
}

impl<T: DensityScalar> Add for Dual<T> {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        let mut partials = [T::ZERO; VARIABLES];
        for (out, (a, b)) in partials
            .iter_mut()
            .zip(self.partials.iter().zip(rhs.partials.iter()))
        {
            *out = *a + *b;
        }
        Self {
            value: self.value + rhs.value,
            partials,
        }
    }
}

impl<T: DensityScalar> Sub for Dual<T> {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        self + (-rhs)
    }
}

impl<T: DensityScalar> Neg for Dual<T> {
    type Output = Self;
    fn neg(self) -> Self {
        let mut partials = [T::ZERO; VARIABLES];
        for (out, p) in partials.iter_mut().zip(self.partials.iter()) {
            *out = -*p;
        }
        Self {
            value: -self.value,
            partials,
        }
    }
}

impl<T: DensityScalar> Mul for Dual<T> {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        let mut partials = [T::ZERO; VARIABLES];
        for (out, (a, b)) in partials
            .iter_mut()
            .zip(self.partials.iter().zip(rhs.partials.iter()))
        {
            *out = self.value.mul_add(*b, rhs.value * *a);
        }
        Self {
            value: self.value * rhs.value,
            partials,
        }
    }
}

impl<T: DensityScalar> Div for Dual<T> {
    type Output = Self;
    fn div(self, rhs: Self) -> Self {
        let inverse = T::ONE / rhs.value;
        let value = self.value * inverse;
        let mut partials = [T::ZERO; VARIABLES];
        for (out, (a, b)) in partials
            .iter_mut()
            .zip(self.partials.iter().zip(rhs.partials.iter()))
        {
            *out = (*a - value * *b) * inverse;
        }
        Self { value, partials }
    }
}

impl<T: DensityScalar> Mul<f64> for Dual<T> {
    type Output = Self;
    fn mul(self, rhs: f64) -> Self {
        self * Self::constant(T::from_f64(rhs))
    }
}

impl<T: DensityScalar> Add<f64> for Dual<T> {
    type Output = Self;
    fn add(self, rhs: f64) -> Self {
        self + Self::constant(T::from_f64(rhs))
    }
}

impl<T: DensityScalar> Sub<f64> for Dual<T> {
    type Output = Self;
    fn sub(self, rhs: f64) -> Self {
        self + Self::constant(T::from_f64(-rhs))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every operation, against a finite difference of the same expression.
    ///
    /// The dual arithmetic is what makes the functionals' derivatives exact, so
    /// it is checked the same way they are — against something that shares none
    /// of its code.
    #[test]
    fn the_arithmetic_differentiates_correctly() {
        /// An expression written twice: once in `f64`, once in `Dual`.
        type Case = (&'static str, fn(f64, f64) -> f64, fn(Dual, Dual) -> Dual);

        let expressions: [Case; 8] = [
            ("sum", |x, y| x + y, |x, y| x + y),
            ("difference", |x, y| x - y, |x, y| x - y),
            ("product", |x, y| x * y, |x, y| x * y),
            ("quotient", |x, y| x / y, |x, y| x / y),
            ("power", |x, y| x.powf(1.7) * y, |x, y| x.powf(1.7) * y),
            (
                "nested",
                |x, y| (x * y + 1.0).ln() / (x + y),
                |x, y| (x * y + 1.0).ln() / (x + y),
            ),
            (
                "exponential",
                |x, y| (-x / y).exp() * x.sqrt(),
                |x, y| (-(x / y)).exp() * x.sqrt(),
            ),
            (
                "asinh",
                |x, y| x.asinh() * y + x.powf(4.0 / 3.0),
                |x, y| x.asinh() * y + x.powf(4.0 / 3.0),
            ),
        ];

        for (label, plain, dual) in expressions {
            for (x, y) in [(0.7_f64, 1.3_f64), (2.5, 0.4), (0.05, 9.0)] {
                let evaluated = dual(Dual::variable(x, 0), Dual::variable(y, 1));
                assert!(
                    (evaluated.value - plain(x, y)).abs() < 1e-12 * plain(x, y).abs().max(1e-9),
                    "{label}: value disagrees at ({x}, {y})"
                );

                let step = 1e-6;
                let numeric_x = (plain(x + step, y) - plain(x - step, y)) / (2.0 * step);
                let numeric_y = (plain(x, y + step) - plain(x, y - step)) / (2.0 * step);
                for (index, numeric) in [(0, numeric_x), (1, numeric_y)] {
                    let analytic = evaluated.partials[index];
                    assert!(
                        (analytic - numeric).abs() < 1e-6 * numeric.abs().max(1e-6),
                        "{label}: ∂/∂v{index} is {analytic} but the finite difference \
                         gives {numeric} at ({x}, {y})"
                    );
                }
            }
        }
    }

    /// A constant has no derivatives, and a variable has exactly one.
    #[test]
    fn seeding_is_what_it_says() {
        assert!(Dual::constant(3.0).partials.iter().all(|p| *p == 0.0));
        let v = Dual::variable(3.0, 2);
        assert!((v.partials[2] - 1.0).abs() < 1e-15);
        assert_eq!(v.partials.iter().filter(|p| **p != 0.0).count(), 1);
    }

    /// Zero is a common density value and must not produce a NaN through the
    /// fractional powers the functionals use.
    #[test]
    fn zero_survives_the_fractional_powers() {
        let zero = Dual::variable(0.0, 0);
        for value in [zero.powf(4.0 / 3.0), zero.powf(-1.0 / 3.0), zero.sqrt()] {
            assert!(value.value.is_finite(), "value is {}", value.value);
            assert!(value.partials.iter().all(|p| p.is_finite()));
        }
    }
}
