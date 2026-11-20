//! Forward-mode automatic differentiation by dual numbers:
//! the scalar the differentiable core is generic over.
//!
//! A dual number `a + b·ε` with `ε² = 0` carries a value and the derivative
//! of that value with respect to one chosen input. Every arithmetic operation
//! on it applies the chain rule exactly, in the same operation order the
//! `f64` computation uses, so a kernel written once over [`Real`] gives the
//! value when instantiated at `f64` and the value *and* its derivative when
//! instantiated at [`Dual`] — with the determinism contract untouched,
//! because the derivative rides along the same fixed-shape reductions.
//!
//! One direction at a time is the honest cost of forward mode: a gradient over
//! `3N` coordinates is `3N` passes. That is right for a geometry optimisation
//! step and for Hessian-vector products, and it is where the decision starts;
//! a reverse-mode tape is the later answer where the direction count demands
//! it. Kernels written after this are generic over [`Real`]; the ones written
//! before it are ported as they are touched, each checked against the
//! hand-derived derivative it replaces.
//!
//! The coefficient scalar is itself generic: [`HyperDual`] is `Dual<Dual>`.
//! Nesting applies the same chain rule to its coefficients and carries two
//! first directions plus their mixed second derivative. It does not supply
//! missing implicit SCF response or differentiate a discontinuous branch.
//!
//! Nesting is exact for field operations and elementary functions, and only
//! for those. A kernel that truncates a series was truncated for its value;
//! each derivative order has a remainder of its own, and nothing about the
//! type says where it stops being small. [`Real::ORDER`] names the depth a
//! scalar carries and a [`Certificate`] names the depth a kernel was tested
//! to, so an approximate kernel refuses the orders nobody measured.

use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

use qemicore_common::{QError, Result};

use crate::scalar::Scalar;

/// What a numerical kernel needs of its scalar beyond storage: the field
/// operations, the elementary functions the integrals and functionals use,
/// and the comparisons screening decides on. `f64` is the plain instance;
/// [`Dual`] carries a derivative through the same code.
pub trait Real:
    Scalar
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
    + AddAssign
    + SubAssign
    + MulAssign
    + DivAssign
    + PartialOrd
{
    /// The derivative order the scalar carries: zero for `f64`, and one more
    /// for each [`Dual`] level around it.
    ///
    /// A kernel does not branch its arithmetic on this. It is what a
    /// [`Certificate`] compares with the order the kernel was tested to.
    const ORDER: u32;
    /// A constant lifted into the scalar, with no derivative.
    fn from_f64(value: f64) -> Self;
    /// The value, without any derivative it carries.
    fn value(self) -> f64;
    /// Square root.
    #[must_use]
    fn sqrt(self) -> Self;
    /// Exponential.
    #[must_use]
    fn exp(self) -> Self;
    /// Exponential minus one, retaining accuracy near zero. Its precision and
    /// platform scope follow `f64::exp_m1`, as for the other elementary functions.
    #[must_use]
    fn exp_m1(self) -> Self;
    /// Sine and cosine, with the same value-channel operation as `f64::sin_cos`.
    #[must_use]
    fn sin_cos(self) -> (Self, Self);
    /// Natural logarithm.
    #[must_use]
    fn ln(self) -> Self;
    /// Integer power.
    #[must_use]
    fn powi(self, n: i32) -> Self;
    /// Real power.
    #[must_use]
    fn powf(self, p: f64) -> Self;
    /// Absolute value.
    #[must_use]
    fn abs(self) -> Self;
    /// The larger of two.
    #[must_use]
    fn max(self, other: Self) -> Self;
    /// The smaller of two.
    #[must_use]
    fn min(self, other: Self) -> Self;
    /// `self · a + b`, fused where the scalar fuses it: written once, a kernel
    /// keeps `f64::mul_add`'s bits on `f64` and gets the product rule on a
    /// dual.
    #[must_use]
    fn mul_add(self, a: Self, b: Self) -> Self;
}

impl Real for f64 {
    const ORDER: u32 = 0;
    fn from_f64(value: f64) -> Self {
        value
    }
    fn value(self) -> f64 {
        self
    }
    fn sqrt(self) -> Self {
        f64::sqrt(self)
    }
    fn exp(self) -> Self {
        f64::exp(self)
    }
    fn exp_m1(self) -> Self {
        f64::exp_m1(self)
    }
    fn sin_cos(self) -> (Self, Self) {
        f64::sin_cos(self)
    }
    fn ln(self) -> Self {
        f64::ln(self)
    }
    fn powi(self, n: i32) -> Self {
        f64::powi(self, n)
    }
    fn powf(self, p: f64) -> Self {
        f64::powf(self, p)
    }
    fn abs(self) -> Self {
        f64::abs(self)
    }
    fn max(self, other: Self) -> Self {
        f64::max(self, other)
    }
    fn min(self, other: Self) -> Self {
        f64::min(self, other)
    }
    fn mul_add(self, a: Self, b: Self) -> Self {
        f64::mul_add(self, a, b)
    }
}

/// `value + derivative · ε`, `ε² = 0`: a value and its derivative with
/// respect to one input.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Dual<R = f64> {
    /// The value.
    pub value: R,
    /// The derivative of the value with respect to the seeded input.
    pub derivative: R,
}

impl<R: Real> Dual<R> {
    /// A constant: no derivative.
    #[must_use]
    pub const fn constant(value: R) -> Self {
        Self {
            value,
            derivative: R::ZERO,
        }
    }

    /// The input being differentiated with respect to: derivative one.
    #[must_use]
    pub const fn variable(value: R) -> Self {
        Self {
            value,
            derivative: R::ONE,
        }
    }
}

impl<R: Real> Scalar for Dual<R> {
    const ZERO: Self = Self::constant(R::ZERO);
    const ONE: Self = Self::constant(R::ONE);
}

impl<R: Real> PartialOrd for Dual<R> {
    /// Ordered by value alone: a screening decision must not depend on the
    /// derivative, or the derivative's presence would change which terms
    /// the value is built from.
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        self.value.partial_cmp(&other.value)
    }
}

impl<R: Real> Add for Dual<R> {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self {
            value: self.value + rhs.value,
            derivative: self.derivative + rhs.derivative,
        }
    }
}

impl<R: Real> Sub for Dual<R> {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        Self {
            value: self.value - rhs.value,
            derivative: self.derivative - rhs.derivative,
        }
    }
}

impl<R: Real> Mul for Dual<R> {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        Self {
            value: self.value * rhs.value,
            derivative: self.derivative * rhs.value + self.value * rhs.derivative,
        }
    }
}

impl<R: Real> Div for Dual<R> {
    type Output = Self;
    fn div(self, rhs: Self) -> Self {
        let value = self.value / rhs.value;
        Self {
            value,
            derivative: (self.derivative - value * rhs.derivative) / rhs.value,
        }
    }
}

impl<R: Real> Neg for Dual<R> {
    type Output = Self;
    fn neg(self) -> Self {
        Self {
            value: -self.value,
            derivative: -self.derivative,
        }
    }
}

impl<R: Real> AddAssign for Dual<R> {
    fn add_assign(&mut self, rhs: Self) {
        *self = *self + rhs;
    }
}

impl<R: Real> SubAssign for Dual<R> {
    fn sub_assign(&mut self, rhs: Self) {
        *self = *self - rhs;
    }
}

impl<R: Real> MulAssign for Dual<R> {
    fn mul_assign(&mut self, rhs: Self) {
        *self = *self * rhs;
    }
}

impl<R: Real> DivAssign for Dual<R> {
    fn div_assign(&mut self, rhs: Self) {
        *self = *self / rhs;
    }
}

impl<R: Real> Real for Dual<R> {
    const ORDER: u32 = R::ORDER + 1;
    fn from_f64(value: f64) -> Self {
        Self::constant(R::from_f64(value))
    }
    fn value(self) -> f64 {
        self.value.value()
    }
    fn sqrt(self) -> Self {
        let root = self.value.sqrt();
        Self {
            value: root,
            derivative: self.derivative / (R::from_f64(2.0) * root),
        }
    }
    fn exp(self) -> Self {
        let e = self.value.exp();
        Self {
            value: e,
            derivative: self.derivative * e,
        }
    }
    fn exp_m1(self) -> Self {
        Self {
            value: self.value.exp_m1(),
            // Do not reconstruct exp(x) as expm1(x)+1: in the negative
            // tail expm1 rounds to -1 while exp and its derivative survive.
            derivative: self.derivative * self.value.exp(),
        }
    }
    fn sin_cos(self) -> (Self, Self) {
        let (sin, cos) = self.value.sin_cos();
        (
            Self {
                value: sin,
                derivative: self.derivative * cos,
            },
            Self {
                value: cos,
                derivative: -self.derivative * sin,
            },
        )
    }
    fn ln(self) -> Self {
        Self {
            value: self.value.ln(),
            derivative: self.derivative / self.value,
        }
    }
    fn powi(self, n: i32) -> Self {
        if n == 0 {
            return Self::ONE;
        }
        // n-1 cannot be represented for MIN. Use x^n/x on this branch only,
        // preserving the existing operation order for every other exponent.
        if n == i32::MIN {
            let value = self.value.powi(n);
            return Self {
                value,
                derivative: R::from_f64(f64::from(n)) * value / self.value * self.derivative,
            };
        }
        Self {
            value: self.value.powi(n),
            derivative: R::from_f64(f64::from(n)) * self.value.powi(n - 1) * self.derivative,
        }
    }
    fn powf(self, p: f64) -> Self {
        if p == 0.0 {
            return Self::ONE;
        }
        Self {
            value: self.value.powf(p),
            derivative: R::from_f64(p) * self.value.powf(p - 1.0) * self.derivative,
        }
    }
    fn abs(self) -> Self {
        // The derivative of |x| at zero is taken as zero, the symmetric
        // choice; a kernel that differentiates through |x| at x = 0 has a
        // kink no rule resolves.
        let sign = if self.value.value() > 0.0 {
            R::ONE
        } else if self.value.value() < 0.0 {
            -R::ONE
        } else {
            R::ZERO
        };
        Self {
            value: self.value.abs(),
            derivative: sign * self.derivative,
        }
    }
    fn max(self, other: Self) -> Self {
        // By value, so the choice is the one the `f64` code makes; the
        // derivative follows the branch taken.
        if self.value >= other.value {
            self
        } else {
            other
        }
    }
    fn min(self, other: Self) -> Self {
        if self.value <= other.value {
            self
        } else {
            other
        }
    }
    fn mul_add(self, a: Self, b: Self) -> Self {
        Self {
            value: self.value.mul_add(a.value, b.value),
            derivative: self.derivative * a.value + self.value * a.derivative + b.derivative,
        }
    }
}

/// Two nested dual levels, carrying mixed second directional derivatives.
///
/// The channels are `value.value` (f), `value.derivative` (first direction),
/// `derivative.value` (second direction), and `derivative.derivative` (mixed).
/// Equal input directions give a second directional derivative, without a
/// factorial factor. For an affine input map, seed with [`Self::directions`].
/// For a curved input map, also supply its mixed derivative in the fourth
/// channel; the ordinary chain rule then includes that curvature.
///
/// ```
/// use qemicore_tensor::dual::{HyperDual, Real};
/// let x = HyperDual::directions(2., 1., 1.);
/// let y = x.powi(3);
/// assert_eq!(y.value.value, 8.);
/// assert_eq!(y.value.derivative, 12.);
/// assert_eq!(y.derivative.value, 12.);
/// assert_eq!(y.derivative.derivative, 12.);
/// ```
pub type HyperDual = Dual<Dual>;

impl Dual<Dual> {
    /// Seed two independent affine input directions, with zero mixed input
    /// curvature. Use one such scalar per input coordinate; directions need
    /// not be unit vectors. This does not validate a physical model's domain.
    #[must_use]
    pub const fn directions(value: f64, first: f64, second: f64) -> Self {
        Self {
            value: Dual {
                value,
                derivative: first,
            },
            derivative: Dual {
                value: second,
                derivative: 0.,
            },
        }
    }
}

/// The derivative order an approximate kernel is certified to, and the error
/// it was held to at each order.
///
/// `tolerance[k − 1]` is the bound the kernel's tests enforce on its `k`-th
/// derivative, in the measure the kernel documents beside its certificate, so
/// the certified order is the number of tolerances and an order cannot be
/// claimed without one. Value accuracy is the kernel's ordinary contract and is
/// not restated here. A kernel with no certified derivative has none.
///
/// Refusal is one runtime comparison against [`Real::ORDER`], a constant of
/// the scalar type, so at a certified order it is a comparison of two
/// constants and no arithmetic changes. It is deliberately not a compile-time
/// assertion: that would fire inside every generic caller at monomorphisation,
/// where no error can be returned or tested, and not at all under `cargo check`.
///
/// ```
/// use qemicore_tensor::dual::{Certificate, Dual, HyperDual};
/// const SERIES: Certificate = Certificate::new("my::series", &[1e-14]);
/// assert_eq!(SERIES.order(), 1);
/// assert!(SERIES.admit::<Dual>().is_ok());
/// assert_eq!(SERIES.admit::<HyperDual>().unwrap_err().code(), "UNSUPPORTED");
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Certificate {
    kernel: &'static str,
    tolerance: &'static [f64],
}

impl Certificate {
    /// A certificate for `kernel`, its full path, with one tested tolerance
    /// per derivative order starting at the first.
    #[must_use]
    pub const fn new(kernel: &'static str, tolerance: &'static [f64]) -> Self {
        Self { kernel, tolerance }
    }

    /// The kernel this certifies.
    #[must_use]
    pub const fn kernel(&self) -> &'static str {
        self.kernel
    }

    /// The highest derivative order the kernel's tests cover.
    #[must_use]
    pub const fn order(&self) -> u32 {
        // A tolerance table is a handful of entries; one that overflowed
        // `u32` would certify every order a scalar type can express.
        if self.tolerance.len() > u32::MAX as usize {
            u32::MAX
        } else {
            #[allow(clippy::cast_possible_truncation, reason = "bounded just above")]
            {
                self.tolerance.len() as u32
            }
        }
    }

    /// The bound the kernel's `order`-th derivative is tested to.
    ///
    /// # Panics
    /// Panics if `order` is zero or above [`Self::order`]: there is no tested
    /// figure to return, and a default would be an invented one.
    #[must_use]
    pub fn tolerance(&self, order: u32) -> f64 {
        assert!(
            order >= 1 && order <= self.order(),
            "{} has no certified tolerance at derivative order {order}",
            self.kernel
        );
        self.tolerance[order as usize - 1]
    }

    fn refusal<R: Real>(&self) -> String {
        format!(
            "{} is certified through derivative order {}; a scalar nested to depth {} \
             asks it for an order beyond that",
            self.kernel,
            self.order(),
            R::ORDER
        )
    }

    /// Admit the scalar `R`, or refuse it by name.
    ///
    /// # Errors
    /// Returns [`QError::Unsupported`] naming the kernel and its ceiling when
    /// `R` carries a higher derivative order than the kernel is certified to.
    pub fn admit<R: Real>(&self) -> Result<()> {
        if R::ORDER > self.order() {
            return Err(QError::Unsupported {
                what: format!("derivative order {} through {}", R::ORDER, self.kernel),
                hint: Some(self.refusal::<R>()),
            });
        }
        Ok(())
    }

    /// [`Self::admit`] for a kernel with no error channel.
    ///
    /// Such a kernel sits beneath callers that return `Result` and admit the
    /// scalar themselves; reaching this with an uncertified one means a caller
    /// did not, and the kernel stops rather than hand back the number.
    ///
    /// # Panics
    /// Panics, naming the kernel and its ceiling, when `R` carries a higher
    /// derivative order than the kernel is certified to.
    #[track_caller]
    pub fn require<R: Real>(&self) {
        assert!(R::ORDER <= self.order(), "{}", self.refusal::<R>());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A Gaussian primitive product with a Boys-like tail, as a kernel would
    /// write it, generic over the scalar.
    fn sample<T: Real>(x: T) -> T {
        let a = T::from_f64(0.7);
        let g = (-(a * x * x)).exp();
        let root = (T::ONE + x * x).sqrt();
        g * root / (T::from_f64(2.0) + x.abs()) + x.powi(3) - x.powf(1.5).ln() * T::from_f64(0.1)
    }

    /// **The dual derivative is the derivative**: against a central difference
    /// at every point of a range, and the value is the `f64` value bit for bit.
    #[test]
    fn the_dual_derivative_matches_finite_differences() {
        for k in 1..=20 {
            let x = 0.1 * f64::from(k);
            let dual = sample(Dual::variable(x));
            assert_eq!(dual.value.to_bits(), sample(x).to_bits(), "value at {x}");
            let h = 1e-6;
            let numeric = (sample(x + h) - sample(x - h)) / (2.0 * h);
            assert!(
                (dual.derivative - numeric).abs() < 1e-7 * numeric.abs().max(1.0),
                "derivative at {x}: dual {} vs numeric {numeric}",
                dual.derivative
            );
        }
    }

    /// The chain rule through every operator, and the algebra of ε.
    #[test]
    #[allow(
        clippy::float_cmp,
        reason = "these derivatives are exact in floating point: products of small integers and halves"
    )]
    fn the_operators_obey_the_chain_rule() {
        let x = Dual::variable(1.5);
        let c = Dual::constant(2.0);
        assert_eq!((x * x).derivative, 3.0);
        assert_eq!((x / c).derivative, 0.5);
        assert_eq!((c / x).derivative, -2.0 / 2.25);
        assert_eq!((x - c + x).derivative, 2.0);
        assert_eq!((-x).derivative, -1.0);
        let mut y = x;
        y *= x;
        y += c;
        y -= x;
        y /= c;
        assert!((y.value - (2.25 + 2.0 - 1.5) / 2.0).abs() < 1e-15);
        assert!((y.derivative - (3.0 - 1.0) / 2.0).abs() < 1e-15);
        assert_eq!(x.powi(0), Dual::ONE);
        assert!((x.sqrt().derivative - 0.5 / 1.5_f64.sqrt()).abs() < 1e-15);
        assert!((x.exp().derivative - 1.5_f64.exp()).abs() < 1e-13);
        assert!((x.ln().derivative - 1.0 / 1.5).abs() < 1e-15);
    }

    /// Comparisons and `max`/`min` go by value, so a screening decision made
    /// on a dual is the decision the `f64` code makes.
    #[test]
    #[allow(clippy::float_cmp, reason = "the derivative of |x| is ±1 or 0 exactly")]
    fn comparisons_ignore_the_derivative() {
        let a = Dual {
            value: 1.0,
            derivative: 100.0,
        };
        let b = Dual {
            value: 2.0,
            derivative: -100.0,
        };
        assert!(a < b);
        assert_eq!(a.max(b), b);
        assert_eq!(a.min(b), a);
        assert_eq!(Dual::variable(-2.0).abs().derivative, -1.0);
        assert_eq!(Dual::variable(0.0).abs().derivative, 0.0);
    }
}
