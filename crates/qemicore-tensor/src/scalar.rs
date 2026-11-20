//! The scalar trait.
//!
//! Generic from the start rather than `f64`-only: `qemicore-sim` needs
//! `Complex64` statevectors and the mixed-precision tier needs `f32`
//! integrals with `f64` refinement. Written `f64`-only, the simulator grows a
//! parallel numeric stack and the precision tier becomes unreachable.
//!
//! Storage and indexing in [`crate::dense`] are generic over this trait;
//! identity and transpose are generic too. Dense real arithmetic uses
//! [`crate::dual::Real`], including dual and nested-dual coefficients.
//!
//! [`crate::complex::ComplexOf`] is the complex scalar over any
//! [`crate::dual::Real`] component, with conjugation, and
//! [`crate::complex::Complex`] is its `f64` instance. Complex matrix arithmetic
//! is not supplied by the real arithmetic API: [`crate::hermitian`] supplies
//! validation, products, adjoints and congruences over the component scalar.
//! Eigensolvers and conditioning guards remain `f64`-only; the Hermitian
//! eigensolver refuses a derivative-carrying scalar by name through
//! [`crate::hermitian::eigh_scalar`]. The one spectral operation that carries
//! a derivative is [`crate::spectral::invariant_split`]: the two subspaces on
//! either side of a gap in a real symmetric spectrum, not its eigenvectors.

/// Element type of a tensor.
pub trait Scalar: Copy + Clone + PartialEq + std::fmt::Debug + Send + Sync + 'static {
    /// Additive identity.
    const ZERO: Self;
    /// Multiplicative identity.
    const ONE: Self;
    /// Bytes per element, used for memory accounting.
    const SIZE: usize = size_of::<Self>();
}

impl Scalar for f64 {
    const ZERO: Self = 0.0;
    const ONE: Self = 1.0;
}

impl Scalar for f32 {
    const ZERO: Self = 0.0;
    const ONE: Self = 1.0;
}
