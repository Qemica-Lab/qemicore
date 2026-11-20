//! Adaptive Gauss–Legendre quadrature for the thermal averages of this layer.
//!
//! # The rule
//!
//! Each panel is integrated by the [`ORDER`]-point Gauss–Legendre rule, then by
//! the same rule on its two halves. The difference is the panel's error
//! estimate. A panel is accepted when that estimate is below
//! [`RELATIVE_TOLERANCE`] times the magnitude of the whole integral (taken from
//! the first pass over the caller's panels) and bisected otherwise. The halves'
//! sum, the more accurate of the two, is what is kept.
//!
//! The caller supplies the initial breakpoints, and that is where knowledge of
//! the integrand goes. Refinement is driven by what the nodes see: a feature
//! with algebraic tails announces itself and is bisected down to, but one that
//! switches on across a width far below the first panel's node spacing, with
//! nothing outside it, is invisible to both passes and silently missed. The
//! breakpoints must therefore grade down to the width of any such feature — a
//! unit test shows both the failure and the cure.
//!
//! # Nothing is recalled
//!
//! Nodes and weights come from Newton iteration on the Legendre recurrence at
//! every call rather than from a typed table; a unit test checks that the rule
//! integrates every monomial through degree `2·ORDER − 1` exactly.
//!
//! # Determinism and refusal
//!
//! Panels are processed in a fixed left-to-right order and summed serially, so
//! the result is a pure function of the integrand and the breakpoints. A panel
//! that still fails at [`MAX_DEPTH`] bisections, or an integral that needs more
//! than [`MAX_EVALUATIONS`] integrand values, is refused: an unconverged
//! average is not returned as a number.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};

/// Points of the Gauss–Legendre rule on each panel.
pub(crate) const ORDER: usize = 16;

/// Panel error accepted, relative to the magnitude of the whole integral.
pub(crate) const RELATIVE_TOLERANCE: f64 = 1e-13;

/// Bisections of one initial panel before the integral is refused.
pub(crate) const MAX_DEPTH: u32 = 48;

/// Integrand evaluations before the integral is refused.
pub(crate) const MAX_EVALUATIONS: usize = 4_000_000;

/// A converged integral and what it cost.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Integral {
    /// The value.
    pub(crate) value: f64,
    /// Sum of the accepted panels' error estimates.
    pub(crate) error_estimate: f64,
    /// Integrand evaluations used.
    pub(crate) evaluations: usize,
}

/// Gauss–Legendre nodes and weights on `[−1, 1]`.
struct Rule {
    nodes: [f64; ORDER],
    weights: [f64; ORDER],
}

impl Rule {
    /// Roots of `P_n` by Newton's method from the Chebyshev-like first guess,
    /// with weights `2 / ((1 − x²) P_n′(x)²)`.
    fn gauss_legendre() -> Self {
        let mut rule = Self {
            nodes: [0.0; ORDER],
            weights: [0.0; ORDER],
        };
        #[allow(clippy::cast_precision_loss)]
        let n = ORDER as f64;
        for at in 0..ORDER {
            #[allow(clippy::cast_precision_loss)]
            let mut x = (std::f64::consts::PI * (at as f64 + 0.75) / (n + 0.5)).cos();
            // `P_n(x)` and `P_n′(x)` by the three-term recurrence.
            let legendre = |x: f64| -> (f64, f64) {
                let (mut previous, mut current) = (1.0, x);
                for degree in 2..=ORDER {
                    #[allow(clippy::cast_precision_loss)]
                    let k = degree as f64;
                    let next = ((2.0 * k - 1.0) * x * current - (k - 1.0) * previous) / k;
                    previous = current;
                    current = next;
                }
                (current, n * (x * current - previous) / (x * x - 1.0))
            };
            for _ in 0..100 {
                let (value, derivative) = legendre(x);
                let step = value / derivative;
                x -= step;
                if step.abs() <= 4.0 * f64::EPSILON {
                    break;
                }
            }
            // The weight needs the derivative at the converged root, not at
            // the iterate before it.
            let (_, derivative) = legendre(x);
            rule.nodes[at] = x;
            rule.weights[at] = 2.0 / ((1.0 - x * x) * derivative * derivative);
        }
        rule
    }

    /// `∫_a^b f` by the rule.
    fn panel(&self, f: &dyn Fn(f64) -> f64, a: f64, b: f64) -> f64 {
        let (half, middle) = (0.5 * (b - a), 0.5 * (a + b));
        let mut sum = 0.0;
        for (x, w) in self.nodes.iter().zip(&self.weights) {
            sum += w * f(middle + half * x);
        }
        half * sum
    }
}

/// `∫ f` over `[breakpoints.first(), breakpoints.last()]`.
///
/// `breakpoints` must be finite and strictly ascending, at least two.
///
/// # Errors
/// Returns [`QError::Internal`] for malformed breakpoints, [`QError::Numeric`]
/// for a non-finite panel or an integral that does not converge within
/// [`MAX_DEPTH`] and [`MAX_EVALUATIONS`], and propagates cancellation.
pub(crate) fn integrate(
    ctx: &Ctx,
    what: &str,
    f: &dyn Fn(f64) -> f64,
    breakpoints: &[f64],
) -> Result<Integral> {
    if breakpoints.len() < 2
        || breakpoints.iter().any(|b| !b.is_finite())
        || breakpoints.windows(2).any(|w| w[0] >= w[1])
    {
        return Err(QError::Internal {
            location: "qemicore-opt/answers/quadrature".into(),
            message: format!("{what}: breakpoints must be finite and ascending"),
        });
    }
    let rule = Rule::gauss_legendre();
    let unconverged = |why: String| QError::Numeric {
        operation: what.to_owned(),
        message: why,
    };

    // First pass: the caller's panels, and from them the scale of the whole.
    let mut evaluations = 0;
    let mut pending: Vec<(f64, f64, f64, u32)> = Vec::with_capacity(breakpoints.len());
    let mut scale = 0.0;
    for window in breakpoints.windows(2) {
        ctx.check_cancelled()?;
        let whole = rule.panel(f, window[0], window[1]);
        evaluations += ORDER;
        if !whole.is_finite() {
            return Err(unconverged(format!(
                "the integrand is not finite on [{}, {}]",
                window[0], window[1]
            )));
        }
        scale += whole.abs();
        pending.push((window[0], window[1], whole, 0));
    }
    // A stack, so reverse it: the leftmost panel is processed first and a
    // bisected panel's left half before its right.
    pending.reverse();

    let (mut value, mut error_estimate) = (0.0, 0.0);
    while let Some((a, b, whole, depth)) = pending.pop() {
        ctx.check_cancelled()?;
        let middle = 0.5 * (a + b);
        let (left, right) = (rule.panel(f, a, middle), rule.panel(f, middle, b));
        evaluations += 2 * ORDER;
        let refined = left + right;
        if !refined.is_finite() {
            return Err(unconverged(format!(
                "the integrand is not finite on [{a}, {b}]"
            )));
        }
        let error = (refined - whole).abs();
        if error <= RELATIVE_TOLERANCE * scale {
            value += refined;
            error_estimate += error;
            continue;
        }
        if depth == MAX_DEPTH || evaluations > MAX_EVALUATIONS {
            return Err(unconverged(format!(
                "the quadrature did not converge: panel [{a}, {b}] still differs by {error:e} \
                 from its halves after {depth} bisections and {evaluations} evaluations"
            )));
        }
        pending.push((middle, b, right, depth + 1));
        pending.push((a, middle, left, depth + 1));
    }
    Ok(Integral {
        value,
        error_estimate,
        evaluations,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_rule_is_exact_through_degree_two_n_minus_one() {
        let rule = Rule::gauss_legendre();
        let total: f64 = rule.weights.iter().sum();
        assert!((total - 2.0).abs() < 1e-14);
        assert!(rule.nodes.windows(2).all(|w| w[0] > w[1]));
        for degree in 0..2 * ORDER {
            let power = i32::try_from(degree).unwrap();
            let numeric = rule.panel(&|x| x.powi(power), -1.0, 1.0);
            // ∫_{-1}^{1} x^k = 2/(k+1) for even k, 0 for odd.
            let exact = if degree % 2 == 0 {
                2.0 / (f64::from(power) + 1.0)
            } else {
                0.0
            };
            assert!(
                (numeric - exact).abs() < 2e-15,
                "degree {degree}: {numeric}"
            );
        }
        // One degree further the rule is no longer exact.
        let beyond = i32::try_from(2 * ORDER).unwrap();
        let numeric = rule.panel(&|x| x.powi(beyond), -1.0, 1.0);
        assert!((numeric - 2.0 / (f64::from(beyond) + 1.0)).abs() > 1e-12);
    }

    #[test]
    fn refinement_converges_on_what_the_nodes_can_see() {
        let ctx = Ctx::new();
        // ∫_0^50 e^{-x} dx, and a Lorentzian of width 1e-3 inside one panel,
        // whose integral is two arctangents.
        let smooth = integrate(&ctx, "exp", &|x| (-x).exp(), &[0.0, 50.0]).unwrap();
        assert!((smooth.value - (1.0 - (-50.0_f64).exp())).abs() < 1e-13);
        let (centre, width) = (1.0 / 3.0, 1e-3);
        let peak = |x: f64| width / ((x - centre) * (x - centre) + width * width);
        let exact = ((2.0 - centre) / width).atan() + (centre / width).atan();
        let found = integrate(&ctx, "peak", &peak, &[0.0, 2.0]).unwrap();
        assert!((found.value / exact - 1.0).abs() < 1e-12, "{}", found.value);
        // More than the three passes an unrefined panel costs.
        assert!(found.evaluations > 3 * ORDER);
        assert!(found.error_estimate < 1e-11);
        // Deterministic to the bit.
        let again = integrate(&ctx, "peak", &peak, &[0.0, 2.0]).unwrap();
        assert_eq!(found.value.to_bits(), again.value.to_bits());
    }

    /// The limitation the module documentation states, and its cure.
    #[test]
    fn a_feature_below_the_node_spacing_needs_graded_breakpoints() {
        let ctx = Ctx::new();
        // A two-sided exponential of width 1e-6 at x = 1: integral 2.
        let width = 1e-6;
        let spike = |x: f64| (-(x - 1.0).abs() / width).exp() / width;
        let blind = integrate(&ctx, "spike", &spike, &[0.0, 1.0, 2.0]).unwrap();
        assert!(
            blind.value < 1e-100,
            "every node misses it: {}",
            blind.value
        );

        let mut breakpoints = vec![1.0];
        let mut reach = width;
        while reach < 1.0 {
            breakpoints.extend([1.0 - reach, 1.0 + reach]);
            reach *= 2.0;
        }
        breakpoints.extend([0.0, 2.0]);
        breakpoints.sort_by(f64::total_cmp);
        let graded = integrate(&ctx, "spike", &spike, &breakpoints).unwrap();
        assert!((graded.value - 2.0).abs() < 1e-12, "{}", graded.value);
    }

    #[test]
    fn what_cannot_be_integrated_is_refused() {
        let ctx = Ctx::new();
        assert!(matches!(
            integrate(&ctx, "bad", &|x| x, &[1.0, 1.0]),
            Err(QError::Internal { .. })
        ));
        assert!(matches!(
            integrate(&ctx, "pole", &|x| 1.0 / x, &[0.0, 1.0]),
            Err(QError::Numeric { .. })
        ));
        assert!(matches!(
            integrate(&ctx, "nan", &|_| f64::NAN, &[0.0, 1.0]),
            Err(QError::Numeric { .. })
        ));
        ctx.cancel_token().cancel();
        assert!(matches!(
            integrate(&ctx, "exp", &|x| x, &[0.0, 1.0]),
            Err(QError::Cancelled { .. })
        ));
    }
}
