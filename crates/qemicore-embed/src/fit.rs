//! A deterministic Levenberg–Marquardt least-squares minimiser.
//!
//! Three fits in this crate are small nonlinear least-squares problems with
//! a handful of parameters: the correlation potentials of
//! [`crate::periodic_dmet`] and [`crate::sc_dmet`] and the bath of
//! [`crate::dmft`]. All go through this one routine, so that
//! "deterministic" means the same thing in each: the starting point is the
//! caller's, the Jacobian is a central difference with a fixed step or the
//! caller's analytic one ([`minimise_analytic`]), every sum runs in index
//! order, and nothing is random.
//!
//! The damping is Levenberg's, scaled by the largest diagonal element of
//! `JᵀJ`, so a direction the residual does not depend on — a uniform shift of
//! a correlation potential, say — receives no step instead of an arbitrary
//! one.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};

/// Trial steps allowed at one Jacobian before the fit is declared stalled.
const MAX_DAMPING_STEPS: u32 = 40;

/// Largest damping, relative to the largest diagonal element of `JᵀJ`,
/// beyond which no descent direction is being found.
const MAX_DAMPING: f64 = 1e12;

/// Controls of one fit.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Controls {
    /// Jacobians allowed.
    pub(crate) max_steps: u32,
    /// Largest parameter change of an accepted step at convergence.
    pub(crate) step_tolerance: f64,
    /// Central-difference step, relative to `max(1, |x|)`.
    pub(crate) difference: f64,
}

/// What a fit found.
#[derive(Debug, Clone)]
pub(crate) struct Fitted {
    /// The parameters.
    pub(crate) parameters: Vec<f64>,
    /// `Σ r²` there.
    pub(crate) cost: f64,
    /// Jacobians evaluated.
    pub(crate) steps: u32,
    /// Whether the last accepted step was below the tolerance, the gradient
    /// vanished, or no damping found a descent (a stationary point to the
    /// accuracy of the differences).
    pub(crate) converged: bool,
}

fn numeric(message: String) -> QError {
    QError::Numeric {
        operation: "embed/fit".into(),
        message,
    }
}

fn squared(r: &[f64]) -> f64 {
    let mut acc = 0.0;
    for x in r {
        acc += x * x;
    }
    acc
}

/// Solve the symmetric positive-definite system `a x = b` by Cholesky;
/// `None` when a pivot is not positive.
pub(crate) fn cholesky_solve(a: &[f64], b: &[f64]) -> Option<Vec<f64>> {
    let n = b.len();
    let mut l = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut acc = a[i * n + j];
            for k in 0..j {
                acc -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if !(acc.is_finite() && acc > 0.0) {
                    return None;
                }
                l[i * n + i] = acc.sqrt();
            } else {
                l[i * n + j] = acc / l[j * n + j];
            }
        }
    }
    let mut y = vec![0.0; n];
    for i in 0..n {
        let mut acc = b[i];
        for k in 0..i {
            acc -= l[i * n + k] * y[k];
        }
        y[i] = acc / l[i * n + i];
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut acc = y[i];
        for k in (i + 1)..n {
            acc -= l[k * n + i] * x[k];
        }
        x[i] = acc / l[i * n + i];
    }
    x.iter().all(|v| v.is_finite()).then_some(x)
}

/// A least-squares problem: its residual, and the Jacobian of that residual.
trait Problem {
    /// `r(x)`, or `None` where it is not defined.
    fn residual(&mut self, x: &[f64]) -> Result<Option<Vec<f64>>>;
    /// `∂r_i/∂x_j`, row-major `m × p`, at a point where the residual is `r`.
    fn jacobian(&mut self, x: &[f64], m: usize) -> Result<Vec<f64>>;
}

/// The Jacobian by central differences of the residual.
struct Differenced<'a> {
    residual: &'a mut dyn FnMut(&[f64]) -> Result<Option<Vec<f64>>>,
    difference: f64,
}

impl Problem for Differenced<'_> {
    fn residual(&mut self, x: &[f64]) -> Result<Option<Vec<f64>>> {
        (self.residual)(x)
    }

    fn jacobian(&mut self, x: &[f64], m: usize) -> Result<Vec<f64>> {
        let p = x.len();
        let mut jacobian = vec![0.0; m * p];
        for j in 0..p {
            let h = self.difference * x[j].abs().max(1.0);
            let mut shifted = x.to_vec();
            shifted[j] = x[j] + h;
            let plus = (self.residual)(&shifted)?;
            shifted[j] = x[j] - h;
            let minus = (self.residual)(&shifted)?;
            let (Some(plus), Some(minus)) = (plus, minus) else {
                return Err(numeric(format!(
                    "the residual is not defined within the difference step {h:e} of parameter \
                     {j}"
                )));
            };
            if plus.len() != m || minus.len() != m {
                return Err(numeric("the residual changed its length".into()));
            }
            for i in 0..m {
                jacobian[i * p + j] = (plus[i] - minus[i]) / (2.0 * h);
            }
        }
        Ok(jacobian)
    }
}

/// The Jacobian from the caller.
struct Analytic<'a> {
    residual: &'a mut dyn FnMut(&[f64]) -> Result<Option<Vec<f64>>>,
    jacobian: &'a mut dyn FnMut(&[f64]) -> Result<Vec<f64>>,
}

impl Problem for Analytic<'_> {
    fn residual(&mut self, x: &[f64]) -> Result<Option<Vec<f64>>> {
        (self.residual)(x)
    }

    fn jacobian(&mut self, x: &[f64], m: usize) -> Result<Vec<f64>> {
        let jacobian = (self.jacobian)(x)?;
        if jacobian.len() != m * x.len() {
            return Err(numeric(format!(
                "the Jacobian has {} elements, not {m} x {}",
                jacobian.len(),
                x.len()
            )));
        }
        Ok(jacobian)
    }
}

/// Minimise `Σ r(x)²` from `start`.
///
/// `residual` returns `None` where the residual is not defined (a lattice
/// determinant whose gap closed, say); such a trial point is rejected like
/// one that raised the cost. The starting point and every point of a
/// difference must be defined.
///
/// # Errors
/// [`QError::Numeric`] for an undefined starting point or difference point, a
/// residual whose length changes or that is not finite; whatever `residual`
/// raises; [`QError::Cancelled`].
pub(crate) fn minimise(
    ctx: &Ctx,
    start: &[f64],
    controls: Controls,
    residual: &mut dyn FnMut(&[f64]) -> Result<Option<Vec<f64>>>,
) -> Result<Fitted> {
    levenberg_marquardt(
        ctx,
        start,
        controls,
        &mut Differenced {
            residual,
            difference: controls.difference,
        },
    )
}

/// [`minimise`] with the Jacobian supplied by `jacobian` (row-major
/// `m × p`, `∂r_i/∂x_j`) instead of differenced; `controls.difference` is
/// not used.
///
/// # Errors
/// As [`minimise`], and [`QError::Numeric`] for a Jacobian of the wrong size.
pub(crate) fn minimise_analytic(
    ctx: &Ctx,
    start: &[f64],
    controls: Controls,
    residual: &mut dyn FnMut(&[f64]) -> Result<Option<Vec<f64>>>,
    jacobian: &mut dyn FnMut(&[f64]) -> Result<Vec<f64>>,
) -> Result<Fitted> {
    levenberg_marquardt(ctx, start, controls, &mut Analytic { residual, jacobian })
}

fn levenberg_marquardt(
    ctx: &Ctx,
    start: &[f64],
    controls: Controls,
    problem: &mut dyn Problem,
) -> Result<Fitted> {
    let p = start.len();
    let mut x = start.to_vec();
    let mut r = problem
        .residual(&x)?
        .ok_or_else(|| numeric("the residual is not defined at the starting point".into()))?;
    let m = r.len();
    let mut cost = squared(&r);
    if !cost.is_finite() {
        return Err(numeric(
            "the residual at the starting point is not finite".into(),
        ));
    }
    let mut damping = 1e-3;
    let mut steps = 0;
    let mut converged = p == 0 || m == 0;
    while !converged && steps < controls.max_steps {
        ctx.check_cancelled()?;
        steps += 1;
        let jacobian = problem.jacobian(&x, m)?;
        let mut normal = vec![0.0; p * p];
        let mut gradient = vec![0.0; p];
        for a in 0..p {
            for b in 0..=a {
                let mut acc = 0.0;
                for i in 0..m {
                    acc += jacobian[i * p + a] * jacobian[i * p + b];
                }
                normal[a * p + b] = acc;
                normal[b * p + a] = acc;
            }
            let mut acc = 0.0;
            for i in 0..m {
                acc += jacobian[i * p + a] * r[i];
            }
            gradient[a] = acc;
        }
        let largest = (0..p).fold(0.0_f64, |s, a| s.max(normal[a * p + a]));
        let slope = gradient.iter().fold(0.0_f64, |s, g| s.max(g.abs()));
        if !(largest.is_finite() && slope.is_finite()) {
            return Err(numeric("the Jacobian is not finite".into()));
        }
        if largest == 0.0 || slope <= f64::EPSILON * (1.0 + cost) {
            converged = true;
            break;
        }
        let mut accepted = None;
        for _ in 0..MAX_DAMPING_STEPS {
            let mut shifted = normal.clone();
            for a in 0..p {
                shifted[a * p + a] += damping * largest;
            }
            let negative: Vec<f64> = gradient.iter().map(|g| -g).collect();
            if let Some(step) = cholesky_solve(&shifted, &negative) {
                let trial: Vec<f64> = x.iter().zip(&step).map(|(a, b)| a + b).collect();
                if let Some(candidate) = problem.residual(&trial)? {
                    let trial_cost = squared(&candidate);
                    if candidate.len() == m && trial_cost.is_finite() && trial_cost < cost {
                        accepted = Some((trial, candidate, trial_cost, step));
                        break;
                    }
                }
            }
            damping *= 10.0;
            if damping > MAX_DAMPING {
                break;
            }
        }
        let Some((trial, candidate, trial_cost, step)) = accepted else {
            // No damping lowers the cost: stationary to the accuracy of the
            // differences.
            converged = true;
            break;
        };
        let moved = step.iter().fold(0.0_f64, |s, d| s.max(d.abs()));
        x = trial;
        r = candidate;
        cost = trial_cost;
        damping = (damping * 0.1).max(1e-12);
        if moved < controls.step_tolerance {
            converged = true;
        }
    }
    Ok(Fitted {
        parameters: x,
        cost,
        steps,
        converged,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const CONTROLS: Controls = Controls {
        max_steps: 200,
        step_tolerance: 1e-12,
        difference: 1e-6,
    };

    /// A linear problem is solved to its normal-equations solution, and a
    /// parameter the residual does not depend on is left where it started.
    #[test]
    fn a_linear_problem_reaches_its_normal_solution_and_leaves_null_directions() {
        let ctx = Ctx::new();
        // r = A x − b with A = [[1, 2], [3, 4], [5, 6]], b = [1, 2, 4];
        // normal solution x = (AᵀA)⁻¹Aᵀb = [2/3, 1/12].
        let mut f = |x: &[f64]| {
            Ok(Some(vec![
                x[0] + 2.0 * x[1] - 1.0,
                3.0 * x[0] + 4.0 * x[1] - 2.0,
                5.0 * x[0] + 6.0 * x[1] - 4.0,
            ]))
        };
        let fit = minimise(&ctx, &[0.0, 0.0, 7.5], CONTROLS, &mut f).expect("fit");
        assert!(fit.converged);
        assert!((fit.parameters[0] - 2.0 / 3.0).abs() < 1e-8, "{fit:?}");
        assert!((fit.parameters[1] - 1.0 / 12.0).abs() < 1e-8);
        assert_eq!(fit.parameters[2].to_bits(), 7.5_f64.to_bits());
        assert!((fit.cost - 1.0 / 6.0).abs() < 1e-10);
    }

    /// The analytic route reaches the same normal-equations solution, and a
    /// Jacobian of the wrong size is refused.
    #[test]
    fn an_analytic_jacobian_reaches_the_same_solution() {
        let ctx = Ctx::new();
        let mut f = |x: &[f64]| {
            Ok(Some(vec![
                x[0] + 2.0 * x[1] - 1.0,
                3.0 * x[0] + 4.0 * x[1] - 2.0,
                5.0 * x[0] + 6.0 * x[1] - 4.0,
            ]))
        };
        let mut j = |_: &[f64]| Ok(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let fit = minimise_analytic(&ctx, &[0.0, 0.0], CONTROLS, &mut f, &mut j).expect("fit");
        assert!(fit.converged);
        assert!((fit.parameters[0] - 2.0 / 3.0).abs() < 1e-10, "{fit:?}");
        assert!((fit.parameters[1] - 1.0 / 12.0).abs() < 1e-10);
        let mut wrong = |_: &[f64]| Ok(vec![1.0, 2.0]);
        let error = minimise_analytic(&ctx, &[0.0, 0.0], CONTROLS, &mut f, &mut wrong).unwrap_err();
        assert_eq!(error.code(), "NUMERIC");
    }

    /// Rosenbrock's function as a two-residual problem: the minimum at (1, 1)
    /// is found from the standard start, identically on a second run.
    #[test]
    fn a_curved_valley_is_followed_to_its_minimum_reproducibly() {
        let ctx = Ctx::new();
        let mut f = |x: &[f64]| Ok(Some(vec![10.0 * (x[1] - x[0] * x[0]), 1.0 - x[0]]));
        let first = minimise(&ctx, &[-1.2, 1.0], CONTROLS, &mut f).expect("fit");
        let second = minimise(&ctx, &[-1.2, 1.0], CONTROLS, &mut f).expect("fit");
        assert!(first.converged && first.cost < 1e-18, "{first:?}");
        assert!((first.parameters[0] - 1.0).abs() < 1e-8);
        assert_eq!(
            first.parameters[1].to_bits(),
            second.parameters[1].to_bits()
        );
    }

    /// An undefined trial point is rejected; an undefined start is an error.
    #[test]
    fn undefined_points_are_rejected_or_refused() {
        let ctx = Ctx::new();
        let mut walled = |x: &[f64]| Ok((x[0] < 0.9).then(|| vec![x[0] - 2.0]));
        let few = Controls {
            max_steps: 3,
            ..CONTROLS
        };
        let fit = minimise(&ctx, &[0.0], few, &mut walled).expect("fit");
        assert!(
            fit.parameters[0] < 0.9 && fit.parameters[0] > 0.3,
            "{fit:?}"
        );
        assert!(!fit.converged && fit.steps == 3);
        let mut nowhere = |_: &[f64]| Ok(None);
        assert_eq!(
            minimise(&ctx, &[0.0], CONTROLS, &mut nowhere)
                .unwrap_err()
                .code(),
            "NUMERIC"
        );
        assert!(cholesky_solve(&[1.0, 2.0, 2.0, 1.0], &[1.0, 1.0]).is_none());
    }
}
