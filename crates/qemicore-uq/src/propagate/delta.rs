//! First-order (delta-method) interval propagation, labelled as the estimate
//! it is.
//!
//! For a smooth `f(x₁…xₙ)` that is not monotone in the error sources — a
//! Boltzmann population, which rises with some energies and falls with others
//! that may share a source with them — neither exact route applies. To first
//! order `δf = Σ gᵢ δxᵢ` with `gᵢ = ∂f/∂xᵢ` at the centre, which is a linear
//! combination and is propagated as one, shared sources and all.
//!
//! # What is left out, and how much
//!
//! The second-order term `½ δᵀH δ`. It is reported, never folded into the
//! interval, in one of two forms:
//!
//! - **Bounded**, when the caller supplies `M ≥ |∂²f/∂xᵢ∂xⱼ|` for every pair
//!   over the box of worst-case deviations: Taylor's theorem then gives
//!   `|R| ≤ ½ M (Σ dᵢ)²`, where `dᵢ` is the sum of the magnitudes of every
//!   source on input `i`. The box is the worst-case one whatever combination
//!   rule the interval uses, because a bound has to hold for every deviation
//!   the sources allow.
//! - **Estimated**, otherwise: second differences of `f` across each input's
//!   box and each pair's, `½ Σᵢ |f(x+dᵢ) − 2f(x) + f(x−dᵢ)| +
//!   ¼ Σ_{i<j} |f(++) − f(+−) − f(−+) + f(−−)|`. This is curvature seen from
//!   the centre at the scale of the box; it is not a bound.
//!
//! A remainder comparable to the interval means the first-order interval should
//! not be trusted, and the caller is told rather than protected: nothing here
//! widens the interval to compensate.
//!
//! # The gradient
//!
//! Supplied by the caller where it is known in closed form; otherwise central
//! differences at [`RELATIVE_STEP`] times each input's scale, the larger of its
//! magnitude and its worst-case deviation (or the bare step when both vanish).
//! Which was used is recorded on the result.

use qemicore_common::ctx::Ctx;
use qemicore_common::schema::error_term::Combination;
use qemicore_common::{QError, Result};

use super::{
    FirstOrder, GradientSource, Ledger, Propagated, Quantity, Remainder, Route, invalid, report,
};

/// Largest number of inputs: the curvature estimate costs `2n²` evaluations.
pub const MAX_INPUTS: usize = 64;

/// Central-difference step for a gradient, relative to the input's scale: the
/// cube root of the double-precision rounding unit, to one figure.
pub const RELATIVE_STEP: f64 = 6.0e-6;

/// A smooth relation and what the caller knows about its derivatives.
pub struct Relation<'a> {
    /// `f(x₁…xₙ)`, with the inputs in the order given to [`run`].
    pub function: &'a dyn Fn(&[f64]) -> f64,
    /// `∂f/∂xᵢ` at the central values, where known in closed form.
    pub gradient: Option<&'a [f64]>,
    /// A bound on `|∂²f/∂xᵢ∂xⱼ|` for every pair over the box of worst-case
    /// deviations, where one is known.
    pub curvature_bound: Option<f64>,
}

/// Propagate to first order through `relation`.
///
/// The result's route is [`Route::FirstOrder`] and its `first_order` record
/// holds the gradient, its origin and the second-order remainder.
///
/// # Errors
/// Returns [`QError::InvalidInput`] for no inputs, a malformed quantity, a
/// gradient of the wrong length or with a non-finite entry, or a negative or
/// non-finite curvature bound; [`QError::Unsupported`] past [`MAX_INPUTS`];
/// [`QError::Numeric`] when the relation is not finite at a point it is
/// evaluated at; and propagates cancellation.
pub fn run(
    ctx: &Ctx,
    label: &str,
    inputs: &[&Quantity],
    relation: &Relation<'_>,
    combination: Combination,
) -> Result<Propagated> {
    ctx.check_cancelled()?;
    if inputs.is_empty() {
        return Err(invalid(label, "a relation of no inputs".into()));
    }
    if inputs.len() > MAX_INPUTS {
        return Err(QError::Unsupported {
            what: format!(
                "first-order propagation through {} inputs; the ceiling is {MAX_INPUTS}",
                inputs.len()
            ),
            hint: None,
        });
    }
    for quantity in inputs {
        quantity.validate()?;
    }
    // Worst-case reach of each input: the box a bound must hold over.
    let reach: Vec<f64> = inputs
        .iter()
        .map(|q| {
            q.sources
                .iter()
                .map(|s| s.at_upper.abs().max(s.at_lower.abs()))
                .sum()
        })
        .collect();
    let probe = Probe {
        label,
        function: relation.function,
        centre: inputs.iter().map(|q| q.value).collect(),
    };
    let value = probe.at(&[])?;

    let (gradient, gradient_source) = if let Some(supplied) = relation.gradient {
        if supplied.len() != inputs.len() || supplied.iter().any(|g| !g.is_finite()) {
            return Err(invalid(
                label,
                format!(
                    "the gradient needs {} finite entries, one per input",
                    inputs.len()
                ),
            ));
        }
        (supplied.to_vec(), GradientSource::Analytic)
    } else {
        (
            central_gradient(ctx, &probe, &reach)?,
            GradientSource::CentralDifference {
                relative_step: RELATIVE_STEP,
            },
        )
    };

    let remainder = if let Some(bound) = relation.curvature_bound {
        if !(bound.is_finite() && bound >= 0.0) {
            return Err(invalid(
                label,
                format!("the curvature bound must be finite and non-negative, got {bound}"),
            ));
        }
        let total: f64 = reach.iter().sum();
        Remainder::Bounded(0.5 * bound * total * total)
    } else {
        Remainder::Estimated(curvature_estimate(ctx, &probe, value, &reach)?)
    };

    let mut ledger = Ledger::default();
    for (g, quantity) in gradient.iter().zip(inputs) {
        ledger.add(*g, quantity)?;
    }
    let mut result = ledger.finish(label, value, combination);
    result.route = Route::FirstOrder;
    result.first_order = Some(FirstOrder {
        gradient,
        gradient_source,
        remainder,
    });
    // `finish` already ordered the report; re-running it is idempotent and
    // keeps this function from depending on that.
    Ok(report(result))
}

/// The relation, evaluated at its centre displaced along chosen inputs.
struct Probe<'a> {
    label: &'a str,
    function: &'a dyn Fn(&[f64]) -> f64,
    centre: Vec<f64>,
}

impl Probe<'_> {
    /// `f` at the centre with each `(input, displacement)` applied.
    fn at(&self, moves: &[(usize, f64)]) -> Result<f64> {
        let mut point = self.centre.clone();
        for &(input, by) in moves {
            point[input] += by;
        }
        let y = (self.function)(&point);
        if y.is_finite() {
            Ok(y)
        } else {
            Err(QError::Numeric {
                operation: "propagate.delta".into(),
                message: format!("{:?} is {y} at {point:?}", self.label),
            })
        }
    }
}

/// `∂f/∂xᵢ` by central differences at [`RELATIVE_STEP`] times each scale.
fn central_gradient(ctx: &Ctx, probe: &Probe<'_>, reach: &[f64]) -> Result<Vec<f64>> {
    let mut gradient = Vec::with_capacity(reach.len());
    for (at, (x, d)) in probe.centre.iter().zip(reach).enumerate() {
        ctx.check_cancelled()?;
        let scale = x.abs().max(*d);
        let step = RELATIVE_STEP * if scale > 0.0 { scale } else { 1.0 };
        gradient.push((probe.at(&[(at, step)])? - probe.at(&[(at, -step)])?) / (2.0 * step));
    }
    Ok(gradient)
}

/// `½ Σᵢⱼ |Hᵢⱼ| dᵢ dⱼ` with `H` from second differences across the box, in
/// which the step lengths cancel against the `dᵢ dⱼ` they multiply.
fn curvature_estimate(ctx: &Ctx, probe: &Probe<'_>, value: f64, reach: &[f64]) -> Result<f64> {
    let moving: Vec<(usize, f64)> = reach
        .iter()
        .copied()
        .enumerate()
        .filter(|(_, d)| *d > 0.0)
        .collect();
    let mut estimate = 0.0;
    for (first, &(i, di)) in moving.iter().enumerate() {
        ctx.check_cancelled()?;
        let (up, down) = (probe.at(&[(i, di)])?, probe.at(&[(i, -di)])?);
        estimate += 0.5 * (up - 2.0 * value + down).abs();
        for &(j, dj) in &moving[first + 1..] {
            let mixed = probe.at(&[(i, di), (j, dj)])?
                - probe.at(&[(i, di), (j, -dj)])?
                - probe.at(&[(i, -di), (j, dj)])?
                + probe.at(&[(i, -di), (j, -dj)])?;
            estimate += 0.25 * mixed.abs();
        }
    }
    Ok(estimate)
}

#[cfg(test)]
#[allow(clippy::float_cmp)]
mod tests {
    use super::*;
    use qemicore_common::schema::error_term::{ConfidenceBasis, ErrorTerm, TermKind};

    fn input(label: &str, value: f64, id: &str, magnitude: f64) -> Quantity {
        let term = ErrorTerm::symmetric(TermKind::Method, magnitude, ConfidenceBasis::Calibrated);
        Quantity::with_terms(label, value, [(id, term)])
    }

    #[test]
    fn a_quadratic_has_the_remainder_its_curvature_implies() {
        // f = x² + xy at (1, 2) with ±0.1 and ±0.2: gradient (4, 1), second
        // derivatives 2, 1, 0 — so the second-order term is exactly known.
        let ctx = Ctx::new();
        let (x, y) = (input("x", 1.0, "a", 0.1), input("y", 2.0, "b", 0.2));
        let f = |p: &[f64]| p[0] * p[0] + p[0] * p[1];
        let relation = Relation {
            function: &f,
            gradient: None,
            curvature_bound: None,
        };
        let r = run(&ctx, "f", &[&x, &y], &relation, Combination::Linear).unwrap();
        assert_eq!(r.value, 3.0);
        assert_eq!(r.route, Route::FirstOrder);
        let record = r.first_order.as_ref().unwrap();
        assert!((record.gradient[0] - 4.0).abs() < 1e-9);
        assert!((record.gradient[1] - 1.0).abs() < 1e-9);
        assert!((r.plus - (4.0 * 0.1 + 0.2)).abs() < 1e-9);
        // ½(2·0.1²) + (1·0.1·0.2) = 0.03, exactly, since f is quadratic.
        let Remainder::Estimated(estimate) = record.remainder else {
            panic!("no bound was supplied");
        };
        assert!((estimate - 0.03).abs() < 1e-12);
        // The true extreme over the box exceeds the first-order one by no
        // more than that remainder (to the accuracy of the differenced gradient).
        let extreme = f(&[1.1, 2.2]) - 3.0;
        assert!(extreme > r.plus && extreme - r.plus <= estimate + 1e-8);

        let analytic = Relation {
            function: &f,
            gradient: Some(&[4.0, 1.0]),
            curvature_bound: Some(2.0),
        };
        let r = run(&ctx, "f", &[&x, &y], &analytic, Combination::Linear).unwrap();
        let record = r.first_order.clone().unwrap();
        assert_eq!(record.gradient_source, GradientSource::Analytic);
        let Remainder::Bounded(bound) = record.remainder else {
            panic!("a bound was supplied");
        };
        assert!((bound - 0.5 * 2.0 * 0.3 * 0.3).abs() < 1e-15);
        assert!(matches!(r.as_quantity(), Err(QError::Unsupported { .. })));
    }

    #[test]
    fn a_shared_source_cancels_to_first_order() {
        // f = x/y with the same relative error on both is unchanged to first
        // order: g = (1/y, −x/y²) and the shared deviations are (x, y)·ε.
        let ctx = Ctx::new();
        let (x, y) = (
            input("x", 2.0, "scale", 0.02),
            input("y", 4.0, "scale", 0.04),
        );
        let f = |p: &[f64]| p[0] / p[1];
        let relation = Relation {
            function: &f,
            gradient: Some(&[0.25, -0.125]),
            curvature_bound: None,
        };
        let r = run(&ctx, "x/y", &[&x, &y], &relation, Combination::Linear).unwrap();
        assert!(r.minus.abs() < 1e-17 && r.plus.abs() < 1e-17);
    }

    #[test]
    fn malformed_relations_are_refused() {
        let ctx = Ctx::new();
        let x = input("x", 1.0, "a", 0.1);
        let f = |p: &[f64]| p[0];
        let relation = |gradient, curvature_bound| Relation {
            function: &f,
            gradient,
            curvature_bound,
        };
        let plain = relation(None, None);
        assert!(run(&ctx, "f", &[], &plain, Combination::Linear).is_err());
        let short = relation(Some(&[][..]), None);
        assert!(run(&ctx, "f", &[&x], &short, Combination::Linear).is_err());
        let negative = relation(None, Some(-1.0));
        assert!(run(&ctx, "f", &[&x], &negative, Combination::Linear).is_err());
        let pole = |p: &[f64]| 1.0 / (p[0] - 1.0);
        let singular = Relation {
            function: &pole,
            gradient: None,
            curvature_bound: None,
        };
        assert!(matches!(
            run(&ctx, "f", &[&x], &singular, Combination::Linear),
            Err(QError::Numeric { .. })
        ));
        let many = vec![&x; MAX_INPUTS + 1];
        assert!(matches!(
            run(&ctx, "f", &many, &plain, Combination::Linear),
            Err(QError::Unsupported { .. })
        ));
        ctx.cancel_token().cancel();
        assert!(matches!(
            run(&ctx, "f", &[&x], &plain, Combination::Linear),
            Err(QError::Cancelled { .. })
        ));
    }
}
