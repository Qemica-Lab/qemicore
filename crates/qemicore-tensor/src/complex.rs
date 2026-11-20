//! Shared complex scalar, preserving the operator layer's existing arithmetic.
//! No external complex-number backend is exposed in the public API.
//!
//! The components are generic over [`Real`]. [`Complex`] is the `f64` instance
//! every caller written before the port names. Each operation below is the one
//! the `f64`-only scalar performed, in the same order, so its bits are
//! unchanged, and `Debug` is written by hand to keep the rendering
//! `Complex { re, im }` that the `f64`-only scalar derived. What does change is
//! the type's own name, as `std::any::type_name` reports it. [`ComplexOf`] over
//! a [`crate::dual::Dual`] carries a derivative through that same arithmetic.
//!
//! The derivative is with respect to a *real* parameter, one component at a
//! time: `d(conj z) = conj(dz)`, and `|z|²` is an ordinary real function of the
//! two components. Nothing here is a holomorphic or Wirtinger derivative.
//!
//! Every operation is a field operation or an elementary function of the
//! component scalar, so none of it carries a derivative-order ceiling; a kernel
//! built on it that is *not* exact declares a [`crate::dual::Certificate`] over
//! the component scalar, as [`crate::hermitian::EIGH_CERTIFICATE`] does.

use std::fmt;
use std::ops::{Add, AddAssign, Mul, Neg, Sub};

use crate::dual::Real;

/// `re + i·im`, with both components in one scalar.
#[derive(Clone, Copy, PartialEq, Default)]
pub struct ComplexOf<R> {
    /// Real part.
    pub re: R,
    /// Imaginary part.
    pub im: R,
}

/// Rendered under the name `Complex` at every component scalar, which is what
/// the `f64` scalar printed before it became an instance of this one. The
/// components show which scalar it is.
impl<R: fmt::Debug> fmt::Debug for ComplexOf<R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Complex")
            .field("re", &self.re)
            .field("im", &self.im)
            .finish()
    }
}

/// The plain complex scalar: `f64` components and no derivative.
pub type Complex = ComplexOf<f64>;

impl<R: Real> ComplexOf<R> {
    /// Zero.
    pub const ZERO: Self = Self {
        re: R::ZERO,
        im: R::ZERO,
    };
    /// One.
    pub const ONE: Self = Self {
        re: R::ONE,
        im: R::ZERO,
    };
    /// The imaginary unit.
    pub const I: Self = Self {
        re: R::ZERO,
        im: R::ONE,
    };

    /// `re + 0i`.
    #[must_use]
    pub const fn real(re: R) -> Self {
        Self { re, im: R::ZERO }
    }

    /// `re + i·im`.
    #[must_use]
    pub const fn new(re: R, im: R) -> Self {
        Self { re, im }
    }

    /// The `[real, imaginary]` pair [`crate::fft`] stores, as a complex scalar.
    /// Every channel of both components is kept.
    #[must_use]
    pub const fn from_pair([re, im]: [R; 2]) -> Self {
        Self { re, im }
    }

    /// The `[real, imaginary]` pair [`crate::fft`] stores.
    /// Every channel of both components is kept.
    #[must_use]
    pub const fn to_pair(self) -> [R; 2] {
        [self.re, self.im]
    }

    /// A constant lifted into the scalar, with no derivative: [`Real::from_f64`]
    /// on each component.
    #[must_use]
    pub fn from_value(value: Complex) -> Self {
        Self {
            re: R::from_f64(value.re),
            im: R::from_f64(value.im),
        }
    }

    /// The value, without any derivative it carries: [`Real::value`] on each
    /// component. A kernel that is not ported refuses a derivative-carrying
    /// scalar by name instead of calling this on its input.
    #[must_use]
    pub fn value(self) -> Complex {
        ComplexOf {
            re: self.re.value(),
            im: self.im.value(),
        }
    }

    /// `i^k`, for `k` taken modulo four.
    #[must_use]
    pub fn i_pow(k: u32) -> Self {
        match k % 4 {
            0 => Self::ONE,
            1 => Self::I,
            2 => -Self::ONE,
            _ => -Self::I,
        }
    }

    /// Complex conjugate.
    #[must_use]
    pub fn conj(self) -> Self {
        Self {
            re: self.re,
            im: -self.im,
        }
    }

    /// `|z|²`, smooth everywhere including zero.
    #[must_use]
    pub fn norm_sqr(self) -> R {
        self.re * self.re + self.im * self.im
    }

    /// `|z|`.
    ///
    /// At zero this is not differentiable: the derivative channels follow the
    /// scalar's `sqrt` (and are not finite there) rather than inventing a
    /// derivative. That includes a constant zero whose derivative channels are
    /// all zero: its modulus has the value zero and derivative channels that
    /// are not a number, so the modulus of a structurally zero entry must not
    /// be taken through a derivative-carrying scalar. The value channel is
    /// `f64::sqrt` of [`Self::norm_sqr`], as it always was.
    #[must_use]
    pub fn abs(self) -> R {
        self.norm_sqr().sqrt()
    }

    /// Scale by a real number, which may carry a derivative of its own.
    #[must_use]
    pub fn scale(self, s: R) -> Self {
        Self {
            re: self.re * s,
            im: self.im * s,
        }
    }
}

impl<R: Real> Add for ComplexOf<R> {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self {
            re: self.re + rhs.re,
            im: self.im + rhs.im,
        }
    }
}

impl<R: Real> AddAssign for ComplexOf<R> {
    fn add_assign(&mut self, rhs: Self) {
        self.re += rhs.re;
        self.im += rhs.im;
    }
}

impl<R: Real> Sub for ComplexOf<R> {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        Self {
            re: self.re - rhs.re,
            im: self.im - rhs.im,
        }
    }
}

impl<R: Real> Mul for ComplexOf<R> {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        Self {
            re: self.re * rhs.re - self.im * rhs.im,
            im: self.re * rhs.im + self.im * rhs.re,
        }
    }
}

impl<R: Real> Neg for ComplexOf<R> {
    type Output = Self;
    fn neg(self) -> Self {
        Self {
            re: -self.re,
            im: -self.im,
        }
    }
}

impl<R: Real> crate::scalar::Scalar for ComplexOf<R> {
    const ZERO: Self = Self::ZERO;
    const ONE: Self = Self::ONE;
}
