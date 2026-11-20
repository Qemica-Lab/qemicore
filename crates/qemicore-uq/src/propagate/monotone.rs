//! Exact interval propagation through a monotone map, by its endpoints.
//!
//! If `f` is monotone on `[x − minus, x + plus]`, the image of that interval is
//! exactly `[f(lower), f(upper)]` in one order or the other. No linearization
//! is involved and none is wanted: `exp(−ΔG/kT)` turns a symmetric `±1 kcal/mol`
//! into a factor of `5.4` either way at 298.15 K, which about the central value
//! is `−82% / +441%`. The result is reported with both sides, never as a `±`.
//!
//! # What "monotone" rests on
//!
//! The caller declares the direction. This module cannot prove it, so it checks
//! what it can and refuses on any contradiction: the map is evaluated at the two
//! endpoints, the centre and [`PROBES`] evenly spaced interior points, and every
//! consecutive pair must be ordered as declared. A probe is evidence, not proof;
//! a map that reverses between two probes passes. [`boltzmann`] is the case
//! where the direction is known rather than probed.
//!
//! # The dominant-term report after a nonlinear map
//!
//! The map acts on the *composed* interval, so attribution is inherited from
//! the argument: each side of the output interval is the image of one side of
//! the argument's, and a source's share of it is its Euler share of that
//! argument side. Fractions are those shares weighted by the output's two side
//! widths. Each contribution also carries the source's own effect — the image
//! of its interval alone — which under a convex or concave map does not add up
//! to the total and is not meant to.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};

use super::{Contribution, Propagated, Route, Source, invalid, report};

/// Interior points at which the declared direction is checked.
pub const PROBES: usize = 64;

/// The direction a map is declared monotone in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Direction {
    /// `f(a) ≤ f(b)` for `a < b`.
    Increasing,
    /// `f(a) ≥ f(b)` for `a < b`.
    Decreasing,
}

/// Map a linearly propagated quantity through a monotone `map`.
///
/// # Errors
/// Returns [`QError::Unsupported`] when `argument` did not come from the linear
/// route; [`QError::InvalidInput`] when a probe contradicts `direction`;
/// [`QError::Numeric`] when the map is not finite at the centre, an endpoint or
/// a probe; and propagates cancellation.
pub fn run(
    ctx: &Ctx,
    label: &str,
    argument: &Propagated,
    map: &dyn Fn(f64) -> f64,
    direction: Direction,
) -> Result<Propagated> {
    ctx.check_cancelled()?;
    if argument.route != Route::Linear {
        return Err(QError::Unsupported {
            what: format!(
                "a monotone map of {:?}, which was propagated by the {:?} route",
                argument.label, argument.route
            ),
            hint: Some("compose the maps and apply the composition to a linear quantity".into()),
        });
    }
    let evaluate = |x: f64| -> Result<f64> {
        let y = map(x);
        if y.is_finite() {
            Ok(y)
        } else {
            Err(QError::Numeric {
                operation: "propagate.monotone".into(),
                message: format!("{label:?} is {y} at the argument {x}"),
            })
        }
    };
    let centre = evaluate(argument.value)?;

    let rising = direction == Direction::Increasing;
    let mut contributions = Vec::with_capacity(argument.contributions.len());
    for c in &argument.contributions {
        ctx.check_cancelled()?;
        let (share_minus, share_plus) = if rising {
            (c.share_minus, c.share_plus)
        } else {
            (c.share_plus, c.share_minus)
        };
        contributions.push(Contribution {
            source: Source {
                at_upper: evaluate(argument.value + c.source.at_upper)? - centre,
                at_lower: evaluate(argument.value + c.source.at_lower)? - centre,
                ..c.source.clone()
            },
            share_minus,
            share_plus,
            fraction: 0.0,
        });
    }

    let (minus, plus) = if argument.is_complete() {
        let (lower, upper) = (argument.lower(), argument.upper());
        let ordered = |a: f64, b: f64| if rising { a <= b } else { a >= b };
        #[allow(clippy::cast_precision_loss)]
        let step = (upper - lower) / (PROBES + 1) as f64;
        #[allow(clippy::cast_precision_loss)]
        let mut points: Vec<f64> = (1..=PROBES).map(|p| lower + step * p as f64).collect();
        // The endpoints and the centre are probes too, each in its place.
        points.extend([lower, argument.value, upper]);
        points.sort_by(f64::total_cmp);
        let mut previous: Option<f64> = None;
        for x in points {
            ctx.check_cancelled()?;
            let y = evaluate(x)?;
            if previous.is_some_and(|before| !ordered(before, y)) {
                return Err(not_monotone(label, direction, x));
            }
            previous = Some(y);
        }
        let (at_lower, at_upper) = (evaluate(lower)?, evaluate(upper)?);
        if rising {
            (centre - at_lower, at_upper - centre)
        } else {
            (centre - at_upper, at_lower - centre)
        }
    } else {
        (f64::NAN, f64::NAN)
    };

    Ok(report(Propagated {
        label: label.to_owned(),
        value: centre,
        minus,
        plus,
        basis: None,
        combination: argument.combination,
        route: Route::MonotoneEndpoints,
        contributions,
        omitted: argument.omitted.clone(),
        first_order: None,
    }))
}

/// `prefactor × exp(−energy / kt)`: the map behind every rate and equilibrium
/// constant. Decreasing for a positive prefactor by inspection, which is why it
/// is offered by name.
///
/// `energy` and `kt` must be in the same units.
///
/// # Errors
/// Returns [`QError::InvalidInput`] for a non-positive or non-finite `kt` or
/// `prefactor`, and everything [`run`] returns — in particular
/// [`QError::Numeric`] when the exponential overflows at an endpoint.
pub fn boltzmann(
    ctx: &Ctx,
    label: &str,
    energy: &Propagated,
    kt: f64,
    prefactor: f64,
) -> Result<Propagated> {
    for (name, value) in [("kT", kt), ("prefactor", prefactor)] {
        if !(value.is_finite() && value > 0.0) {
            return Err(invalid(
                label,
                format!("{name} must be positive and finite, got {value}"),
            ));
        }
    }
    run(
        ctx,
        label,
        energy,
        &|e| prefactor * (-e / kt).exp(),
        Direction::Decreasing,
    )
}

fn not_monotone(label: &str, direction: Direction, at: f64) -> QError {
    invalid(
        label,
        format!(
            "the map is not {direction:?} across the interval: the order breaks near the \
             argument {at}. Endpoint mapping is exact only for a monotone relation; use the \
             first-order route for this one"
        ),
    )
}

#[cfg(test)]
#[allow(clippy::float_cmp)]
mod tests {
    use super::*;
    use crate::propagate::{Quantity, linear};
    use qemicore_common::schema::error_term::{Combination, ConfidenceBasis, ErrorTerm, TermKind};

    fn argument(ctx: &Ctx, value: f64, minus: f64, plus: f64) -> Propagated {
        let term = ErrorTerm::asymmetric(TermKind::Method, minus, plus, ConfidenceBasis::Bound);
        let q = Quantity::with_terms("x", value, [("m", term)]);
        linear::run(ctx, "x", &[(1.0, &q)], 0.0, Combination::Linear).unwrap()
    }

    #[test]
    fn endpoints_map_exactly_in_both_directions() {
        let ctx = Ctx::new();
        let x = argument(&ctx, 2.0, 1.0, 0.5);
        let cubed = run(&ctx, "x^3", &x, &|v| v * v * v, Direction::Increasing).unwrap();
        assert_eq!(
            (cubed.lower(), cubed.value, cubed.upper()),
            (1.0, 8.0, 15.625)
        );
        let inverse = run(&ctx, "1/x", &x, &|v| 1.0 / v, Direction::Decreasing).unwrap();
        assert_eq!(inverse.value, 0.5);
        assert!((inverse.lower() - 0.4).abs() < 1e-16);
        assert!((inverse.upper() - 1.0).abs() < 1e-16);
        assert_eq!(inverse.route, Route::MonotoneEndpoints);
        assert!((inverse.contributions[0].fraction - 1.0).abs() < 1e-15);
    }

    #[test]
    fn a_map_that_turns_inside_the_interval_is_refused() {
        let ctx = Ctx::new();
        let x = argument(&ctx, 0.5, 1.0, 1.0);
        let refusal = run(&ctx, "x^2", &x, &|v| v * v, Direction::Increasing);
        assert!(matches!(refusal, Err(QError::InvalidInput { .. })));
        // Away from the turning point the same map is accepted.
        let x = argument(&ctx, 3.0, 1.0, 1.0);
        assert!(run(&ctx, "x^2", &x, &|v| v * v, Direction::Increasing).is_ok());
        // And the wrong declared direction is refused.
        assert!(run(&ctx, "x^2", &x, &|v| v * v, Direction::Decreasing).is_err());
    }

    #[test]
    fn non_finite_maps_chained_maps_and_bad_scales_are_refused() {
        let ctx = Ctx::new();
        let x = argument(&ctx, 1.0, 2.0, 1.0);
        assert!(matches!(
            run(&ctx, "ln", &x, &f64::ln, Direction::Increasing),
            Err(QError::Numeric { .. })
        ));
        let once = run(&ctx, "exp", &x, &f64::exp, Direction::Increasing).unwrap();
        assert!(matches!(
            run(&ctx, "exp exp", &once, &f64::exp, Direction::Increasing),
            Err(QError::Unsupported { .. })
        ));
        assert!(boltzmann(&ctx, "k", &x, 0.0, 1.0).is_err());
        assert!(boltzmann(&ctx, "k", &x, 1.0, -1.0).is_err());
        ctx.cancel_token().cancel();
        assert!(matches!(
            run(&ctx, "exp", &x, &f64::exp, Direction::Increasing),
            Err(QError::Cancelled { .. })
        ));
    }

    #[test]
    fn an_incomplete_budget_maps_the_value_and_no_interval() {
        let ctx = Ctx::new();
        let mut q = Quantity::exact("x", 1.0);
        q.omitted.push("basis-set incompleteness".into());
        let x = linear::run(&ctx, "x", &[(1.0, &q)], 0.0, Combination::Linear).unwrap();
        let y = run(&ctx, "exp", &x, &f64::exp, Direction::Increasing).unwrap();
        assert_eq!(y.value, 1.0_f64.exp());
        assert!(y.minus.is_nan() && y.plus.is_nan());
        assert_eq!(y.basis, None);
        assert!(y.dominant().is_none());
    }
}
