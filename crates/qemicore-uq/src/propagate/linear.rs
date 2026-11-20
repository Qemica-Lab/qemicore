//! Exact interval propagation through a linear combination.
//!
//! `y = c₀ + Σ cᵢ xᵢ`. Every error source's signed effect on `y` is the same
//! combination of its signed effects on the inputs, so a source shared between
//! inputs cancels or reinforces *before* distinct sources are combined — the
//! reaction-level cancellation the error budget asks for, and the one thing neither a
//! linear nor a quadrature sum of per-species intervals can express.
//!
//! A source's reach on `y` is the range of a piecewise-linear function of one
//! standardized variable through the origin: with `a = Σ cᵢ·at_upperᵢ` and
//! `b = Σ cᵢ·at_lowerᵢ` it is `[min(0, a, b), max(0, a, b)]`. A negative
//! coefficient therefore exchanges an asymmetric term's sides, as it must.
//!
//! Distinct sources are then combined by the caller's [`Combination`] through
//! the budget's own total; see [`crate::propagate`].

use qemicore_common::ctx::Ctx;
use qemicore_common::schema::error_term::Combination;
use qemicore_common::{QError, Result};

use super::{Ledger, MAX_INPUTS, Propagated, Quantity, invalid};

/// Propagate through `constant + Σ coefficient × quantity`.
///
/// The result's contributions carry each source's signed effect on the output,
/// so it can enter a further linear step through
/// [`Propagated::as_quantity`] without losing a cancellation.
///
/// # Errors
/// Returns [`QError::InvalidInput`] for no inputs, a non-finite coefficient,
/// constant or value, a malformed quantity, one identity naming two kinds of
/// approximation, or a non-finite result; [`QError::Unsupported`] past
/// [`MAX_INPUTS`] inputs or [`super::MAX_SOURCES`] distinct sources; and
/// propagates cancellation.
pub fn run(
    ctx: &Ctx,
    label: &str,
    terms: &[(f64, &Quantity)],
    constant: f64,
    combination: Combination,
) -> Result<Propagated> {
    ctx.check_cancelled()?;
    if terms.is_empty() {
        return Err(invalid(label, "a linear combination of no inputs".into()));
    }
    if terms.len() > MAX_INPUTS {
        return Err(QError::Unsupported {
            what: format!(
                "a linear combination of {} inputs; the ceiling is {MAX_INPUTS}",
                terms.len()
            ),
            hint: None,
        });
    }
    if !constant.is_finite() {
        return Err(invalid(
            label,
            format!("the constant {constant} is not finite"),
        ));
    }

    let mut value = constant;
    let mut ledger = Ledger::default();
    for (coefficient, quantity) in terms {
        ctx.check_cancelled()?;
        if !coefficient.is_finite() {
            return Err(invalid(
                label,
                format!(
                    "the coefficient {coefficient} of {:?} is not finite",
                    quantity.label
                ),
            ));
        }
        quantity.validate()?;
        value += coefficient * quantity.value;
        ledger.add(*coefficient, quantity)?;
    }
    let result = ledger.finish(label, value, combination);
    if !(result.value.is_finite()
        && result
            .contributions
            .iter()
            .all(|c| c.source.at_upper.is_finite() && c.source.at_lower.is_finite()))
    {
        return Err(QError::Numeric {
            operation: "propagate.linear".into(),
            message: format!("the combination {label:?} overflowed"),
        });
    }
    Ok(result)
}

#[cfg(test)]
#[allow(clippy::float_cmp)]
mod tests {
    use super::*;
    use qemicore_common::schema::error_term::{ConfidenceBasis, ErrorTerm, TermKind};

    fn method(magnitude: f64) -> ErrorTerm {
        ErrorTerm::symmetric(TermKind::Method, magnitude, ConfidenceBasis::Heuristic)
    }

    #[test]
    fn a_shared_source_cancels_in_a_difference_and_adds_in_a_sum() {
        let ctx = Ctx::new();
        let a = Quantity::with_terms("a", 5.0, [("method", method(2.0))]);
        let b = Quantity::with_terms("b", 3.0, [("method", method(2.0))]);
        let difference = run(
            &ctx,
            "a-b",
            &[(1.0, &a), (-1.0, &b)],
            0.0,
            Combination::Linear,
        )
        .unwrap();
        assert_eq!(difference.value, 2.0);
        assert_eq!((difference.minus, difference.plus), (0.0, 0.0));
        // The basis survives the cancellation: it rests on the shared-source
        // assumption, which is no stronger than the term.
        assert_eq!(difference.basis, Some(ConfidenceBasis::Heuristic));
        assert!(difference.dominant().is_none());

        let sum = run(
            &ctx,
            "a+b",
            &[(1.0, &a), (1.0, &b)],
            0.0,
            Combination::Quadrature,
        )
        .unwrap();
        assert_eq!((sum.minus, sum.plus), (4.0, 4.0));
    }

    #[test]
    fn a_negative_coefficient_exchanges_an_asymmetric_terms_sides() {
        let ctx = Ctx::new();
        let one_sided = ErrorTerm::asymmetric(TermKind::Basis, 0.0, 3.0, ConfidenceBasis::Bound);
        let x = Quantity::with_terms("x", 1.0, [("basis", one_sided)]);
        let y = run(&ctx, "-2x", &[(-2.0, &x)], 0.5, Combination::Linear).unwrap();
        assert_eq!(y.value, -1.5);
        assert_eq!((y.minus, y.plus), (6.0, 0.0));
    }

    #[test]
    fn orientation_survives_chaining() {
        let ctx = Ctx::new();
        let x = Quantity::with_terms("x", 1.0, [("m", method(1.0))]);
        let negated = run(&ctx, "-x", &[(-1.0, &x)], 0.0, Combination::Linear)
            .unwrap()
            .as_quantity()
            .unwrap();
        let zero = run(
            &ctx,
            "x-x",
            &[(1.0, &negated), (1.0, &x)],
            0.0,
            Combination::Linear,
        )
        .unwrap();
        assert_eq!((zero.value, zero.minus, zero.plus), (0.0, 0.0, 0.0));
    }

    #[test]
    fn malformed_combinations_are_refused() {
        let ctx = Ctx::new();
        let x = Quantity::exact("x", 1.0);
        assert!(run(&ctx, "y", &[], 0.0, Combination::Linear).is_err());
        assert!(run(&ctx, "y", &[(f64::NAN, &x)], 0.0, Combination::Linear).is_err());
        assert!(run(&ctx, "y", &[(1.0, &x)], f64::INFINITY, Combination::Linear).is_err());
        let a = Quantity::with_terms("a", 1.0, [("s", method(1.0))]);
        let basis = ErrorTerm::symmetric(TermKind::Basis, 1.0, ConfidenceBasis::Bound);
        let b = Quantity::with_terms("b", 1.0, [("s", basis)]);
        assert!(run(&ctx, "y", &[(1.0, &a), (1.0, &b)], 0.0, Combination::Linear).is_err());
        let too_many = vec![(1.0, &x); MAX_INPUTS + 1];
        assert!(matches!(
            run(&ctx, "y", &too_many, 0.0, Combination::Linear),
            Err(QError::Unsupported { .. })
        ));
        ctx.cancel_token().cancel();
        assert!(matches!(
            run(&ctx, "y", &[(1.0, &x)], 0.0, Combination::Linear),
            Err(QError::Cancelled { .. })
        ));
    }
}
