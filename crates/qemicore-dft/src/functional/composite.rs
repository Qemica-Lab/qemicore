//! What a functional declares beyond its semilocal part.
//!
//! Two kinds of term are not a function of the density, its gradient and the
//! kinetic-energy density at a point, and so cannot come out of
//! [`Functional::evaluate`] or [`Functional::evaluate_kinetic`]:
//!
//! * **Range-separated exact exchange.** A global hybrid reports one number,
//!   [`Functional::exact_exchange`], and the SCF driver scales the exchange
//!   matrix by it. A range-separated hybrid weights the exchange over
//!   `erfc(ω r₁₂)/r₁₂` and over `erf(ω r₁₂)/r₁₂` differently, which is two
//!   numbers and an `ω`, and needs integrals over the attenuated operator.
//! * **Nonlocal correlation.** A double integral over space
//!   ([`crate::nonlocal`]).
//!
//! A functional with either declares it ([`Functional::range_separation`],
//! [`Functional::nonlocal_correlation`]); both default to `None`, so every
//! functional that existed before the declarations did is untouched. A
//! consumer that integrates a functional on a grid and adds nothing else
//! computes only part of such a functional, and must call [`refuse`].

use qemicore_common::{QError, Result};

use super::Functional;

/// The exact-exchange split of a range-separated hybrid:
/// `E_x^exact = short_range · E_x[erfc(ω r)/r] + long_range · E_x[erf(ω r)/r]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RangeSeparation {
    /// The range-separation parameter `ω`, in inverse Bohr.
    pub omega: f64,
    /// Fraction of exact exchange over the short-range operator.
    pub short_range: f64,
    /// Fraction of exact exchange over the long-range operator.
    pub long_range: f64,
}

/// The parameters of the VV10 nonlocal correlation a functional adds.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NonlocalCorrelation {
    /// The short-range damping parameter `b`.
    pub b: f64,
    /// The parameter `C` that sets the asymptotic dispersion coefficients.
    pub c: f64,
}

/// Whether `functional` is more than its semilocal part and a global
/// fraction of exact exchange.
#[must_use]
pub fn is_composite(functional: &dyn Functional) -> bool {
    functional.range_separation().is_some() || functional.nonlocal_correlation().is_some()
}

/// Refuse a range-separated hybrid, or a functional with nonlocal
/// correlation, on behalf of a consumer that supplies neither term.
///
/// `consumer` names the code path in the words a user would recognise; the
/// functional names itself.
///
/// # Errors
/// Returns [`QError::Unsupported`] when `functional` declares either term,
/// and nothing otherwise.
pub fn refuse(functional: &dyn Functional, consumer: &str) -> Result<()> {
    let what = match (
        functional.range_separation().is_some(),
        functional.nonlocal_correlation().is_some(),
    ) {
        (false, false) => return Ok(()),
        (true, false) => "the range-separated hybrid",
        (false, true) => "the nonlocal-correlation functional",
        (true, true) => "the range-separated hybrid with nonlocal correlation",
    };
    Err(QError::Unsupported {
        what: format!("{consumer} for {what} {}", functional.name()),
        hint: Some(
            "this path integrates the semilocal part only and would drop the long-range exact \
             exchange and the nonlocal correlation; such functionals run as Kohn-Sham single \
             points through qemicore_dft::range_separated"
                .into(),
        ),
    })
}
