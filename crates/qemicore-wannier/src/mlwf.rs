//! Maximally localised Wannier functions of a group of states: the gauge
//! `U(k)` that minimises the Marzari–Vanderbilt spread.
//!
//! # The functional
//!
//! With `M̃^{(k,b)} = U(k)† M^{(k,b)} U(k+b)` the overlaps in the current gauge
//! and `⟨·⟩` the mean over the mesh,
//!
//! ```text
//! r̄_n  = −⟨Σ_b w_b b φ_n⟩ ,      φ_n = Im ln M̃_nn ,
//! Ω_I  = ⟨Σ_b w_b (J − Σ_mn |M̃_mn|²)⟩ ,
//! Ω_OD = ⟨Σ_b w_b Σ_{m≠n} |M̃_mn|²⟩ ,
//! Ω_D  = ⟨Σ_b w_b Σ_n (φ_n + b·r̄_n)²⟩ ,
//! ```
//!
//! and `Ω = Ω_I + Ω_OD + Ω_D = Σ_n (⟨r²⟩_n − r̄_n²)`. `Ω_I` does not depend on
//! the gauge; the other two are what the minimisation removes. The branch of
//! the logarithm is taken relative to a guiding centre per function — the
//! centre of its trial function at the start, its own centre afterwards — so a
//! function far from the origin, or a direction with a single mesh point, does
//! not cross the cut.
//!
//! # The minimisation
//!
//! The start is the Löwdin-orthonormalised projection `U = A (A†A)^{-1/2}`.
//! Each step moves along the gradient of Marzari and Vanderbilt,
//!
//! ```text
//! G(k) = 4 Σ_b w_b ( A[R] − S[T] ) ,  R_mn = M̃_mn M̃_nn* ,  T_mn = (M̃_mn/M̃_nn)(φ_n + b·r̄_n),
//! ```
//!
//! with `A[R] = (R − R†)/2` and `S[T] = (T + T†)/2i`, by
//! `U(k) ← U(k) exp(t D(k)/4w)`, `w = Σ_b w_b`. `G` is the derivative of the
//! spread in the sense `dΩ = ⟨Re tr[G(k) dW(k)]⟩` for `U → U exp(dW)`, which a
//! test checks against a finite difference.
//!
//! Two methods share that update ([`Method`]):
//!
//! - **steepest descent**, `D = G` with a fixed step `t = α`. A step that
//!   raises the spread is not taken; `α` is halved and the step retried, and
//!   the halved value is kept;
//! - **conjugate gradient**, the default: Fletcher–Reeves directions
//!   `D = G + β D_prev`, `β = ⟨‖G‖²⟩/⟨‖G_prev‖²⟩`, restarted from the gradient
//!   every [`RESET_INTERVAL`] steps and whenever `D` does not descend. The step
//!   is the minimum of the parabola through `Ω(0)`, the slope there and a
//!   trial value `Ω(α)`, taken when it is lower than the trial itself. The
//!   previous direction is not transported to the new gauge, which costs
//!   conjugacy but not correctness: every accepted step lowers the spread.
//!   Both methods are tested to reach the same minimum.
//!
//! The run stops when the spread changes by less than the tolerance on three
//! consecutive steps. A run that reaches the iteration limit, or cannot find a
//! descending step, returns `converged == false` with its history. The
//! spread is not convex in the gauge: a minimisation can end in a local
//! minimum, and the commonest sign of one is a Wannier function that is not
//! real, which the reality check reports.

use qemicore_common::{Result, ctx::Ctx};
use qemicore_tensor::complex::Complex;

use crate::{
    bloch::Bloch,
    linear::{CMatrix, adjoint_mul, dot3, exp_antihermitian, invalid, lowdin, mul, norm_sqr},
    overlaps::Overlaps,
    realspace,
};

/// Smallest eigenvalue of `A†A` accepted when the projections are
/// orthonormalised.
pub const PROJECTION_FLOOR: f64 = 1e-8;

/// Consecutive steps that must each change the spread by less than the
/// tolerance.
pub const CONVERGENCE_WINDOW: usize = 3;

/// Steps between two restarts of the conjugate directions from the gradient.
pub const RESET_INTERVAL: usize = 5;

/// How the search direction and step length are chosen.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Method {
    /// Along the gradient with the fixed step `α`, halved (and kept halved)
    /// when a step would raise the spread.
    SteepestDescent,
    /// Fletcher–Reeves conjugate directions, restarted from the gradient
    /// every [`RESET_INTERVAL`] steps and whenever a direction does not
    /// descend, with the step from the parabola through the spread, its slope
    /// and one trial value at `α`.
    ConjugateGradient,
}

/// Iteration controls.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Controls {
    /// Largest number of steps. Zero returns the projected gauge unchanged,
    /// with `converged == false`.
    pub max_iterations: u32,
    /// Convergence threshold on the change of the spread per step, in Bohr².
    pub tolerance: f64,
    /// The step `α` in units of `1/4w`: the step of steepest descent, the
    /// trial step of the line search.
    pub step: f64,
    /// Search direction and step length.
    pub method: Method,
    /// Build every Wannier function on the supercell grid and report its
    /// imaginary-to-real ratio.
    pub reality_check: bool,
}

impl Default for Controls {
    fn default() -> Self {
        Self {
            max_iterations: 5000,
            tolerance: 1e-10,
            step: 0.5,
            method: Method::ConjugateGradient,
            reality_check: true,
        }
    }
}

/// The spread and its three parts, in Bohr².
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Spread {
    /// Gauge-invariant part `Ω_I`.
    pub invariant: f64,
    /// Band-off-diagonal part `Ω_OD`.
    pub off_diagonal: f64,
    /// Band-diagonal part `Ω_D`.
    pub diagonal: f64,
    /// Their sum.
    pub total: f64,
}

/// A localised gauge and what it was measured to be.
#[derive(Debug, Clone)]
pub struct Wannier {
    /// Whether the convergence criterion was met.
    pub converged: bool,
    /// The spread at the start and after every accepted step.
    pub history: Vec<Spread>,
    /// The final spread.
    pub spread: Spread,
    /// Centres `r̄_n`, Cartesian, in Bohr.
    pub centres: Vec<[f64; 3]>,
    /// Spreads `⟨r²⟩_n − r̄_n²` in Bohr².
    pub spreads: Vec<f64>,
    /// `U(k)`: the rotation within the group of states of the overlaps.
    pub rotations: Vec<CMatrix>,
    /// `V(k) = frame(k) U(k)`: Wannier functions as columns over all bands of
    /// the Bloch set.
    pub gauge: Vec<CMatrix>,
    /// Frobenius norm of the gradient, `(⟨‖G(k)‖²⟩)^{1/2}`, at the end.
    pub gradient_norm: f64,
    /// The step `α` in use at the end.
    pub step: f64,
    /// The imaginary-to-real ratio of every Wannier function
    /// ([`realspace::imaginary_ratio`]); `None` when the check was not
    /// requested.
    pub reality: Option<Vec<f64>>,
}

/// Spread, centres and per-function spreads of rotated overlaps.
struct Measure {
    spread: Spread,
    centres: Vec<[f64; 3]>,
    spreads: Vec<f64>,
    /// `φ_n` for every mesh point and vector.
    phases: Vec<Vec<Vec<f64>>>,
}

fn rotate(overlaps: &Overlaps, u: &[CMatrix]) -> Vec<Vec<CMatrix>> {
    overlaps
        .m
        .iter()
        .enumerate()
        .map(|(k, row)| {
            row.iter()
                .enumerate()
                .map(|(b, m)| adjoint_mul(&u[k], &mul(m, &u[overlaps.neighbours[k][b]])))
                .collect()
        })
        .collect()
}

#[allow(clippy::needless_range_loop)] // `n` and `axis` index several parallel tables.
fn measure(overlaps: &Overlaps, rotated: &[Vec<CMatrix>], guides: &[[f64; 3]]) -> Measure {
    let count = guides.len();
    let points = rotated.len() as f64;
    let vectors = &overlaps.shells.vectors;
    let mut centres = vec![[0.0; 3]; count];
    let mut phases = Vec::with_capacity(rotated.len());
    for row in rotated {
        let mut per_point = Vec::with_capacity(vectors.len());
        for (matrix, b) in row.iter().zip(vectors) {
            let mut per_vector = Vec::with_capacity(count);
            for n in 0..count {
                // Im ln M̃_nn on the branch nearest −b·guide.
                let reference = dot3(b.cartesian, guides[n]);
                let turned = matrix.get(n, n) * Complex::new(reference.cos(), reference.sin());
                let phase = turned.im.atan2(turned.re) - reference;
                for axis in 0..3 {
                    centres[n][axis] -= b.weight * b.cartesian[axis] * phase;
                }
                per_vector.push(phase);
            }
            per_point.push(per_vector);
        }
        phases.push(per_point);
    }
    for centre in &mut centres {
        for x in centre.iter_mut() {
            *x /= points;
        }
    }
    let mut spread = Spread::default();
    let mut spreads = vec![0.0; count];
    for (row, per_point) in rotated.iter().zip(&phases) {
        for ((matrix, b), per_vector) in row.iter().zip(vectors).zip(per_point) {
            let mut diagonal_weight = 0.0;
            for n in 0..count {
                let own = matrix.get(n, n).norm_sqr();
                let q = per_vector[n] + dot3(b.cartesian, centres[n]);
                diagonal_weight += own;
                spread.diagonal += b.weight * q * q;
                spreads[n] += b.weight * ((1.0 - own) + q * q);
            }
            let all = norm_sqr(matrix);
            spread.invariant += b.weight * (count as f64 - all);
            spread.off_diagonal += b.weight * (all - diagonal_weight);
        }
    }
    spread.invariant /= points;
    spread.off_diagonal /= points;
    spread.diagonal /= points;
    spread.total = spread.invariant + spread.off_diagonal + spread.diagonal;
    for s in &mut spreads {
        *s /= points;
    }
    Measure {
        spread,
        centres,
        spreads,
        phases,
    }
}

/// `z / w`.
fn divide(z: Complex, w: Complex) -> Complex {
    (z * w.conj()).scale(1.0 / w.norm_sqr())
}

/// `G(k)` for every mesh point.
fn gradient(overlaps: &Overlaps, rotated: &[Vec<CMatrix>], measured: &Measure) -> Vec<CMatrix> {
    let count = measured.centres.len();
    let vectors = &overlaps.shells.vectors;
    rotated
        .iter()
        .zip(&measured.phases)
        .map(|(row, per_point)| {
            let mut g = CMatrix::zeros(count, count);
            for ((matrix, b), per_vector) in row.iter().zip(vectors).zip(per_point) {
                let q: Vec<f64> = (0..count)
                    .map(|n| per_vector[n] + dot3(b.cartesian, measured.centres[n]))
                    .collect();
                for m in 0..count {
                    for n in 0..count {
                        // A[R]_mn = (R_mn − R_nm*)/2 and S[T]_mn = (T_mn + T_nm*)/2i.
                        let r_mn = matrix.get(m, n) * matrix.get(n, n).conj();
                        let r_nm = matrix.get(n, m) * matrix.get(m, m).conj();
                        let t_mn = divide(matrix.get(m, n), matrix.get(n, n)).scale(q[n]);
                        let t_nm = divide(matrix.get(n, m), matrix.get(m, m)).scale(q[m]);
                        let a = (r_mn - r_nm.conj()).scale(0.5);
                        let sum = t_mn + t_nm.conj();
                        // Division by 2i: (x + iy)/(2i) = (y − ix)/2.
                        let s = Complex::new(0.5 * sum.im, -0.5 * sum.re);
                        g.set(m, n, g.get(m, n) + (a - s).scale(4.0 * b.weight));
                    }
                }
            }
            g
        })
        .collect()
}

fn check(overlaps: &Overlaps, controls: &Controls) -> Result<usize> {
    let count = overlaps.trials();
    if count == 0 || overlaps.states() != count {
        return Err(invalid(
            "wannier.overlaps",
            format!(
                "{} states for {count} Wannier functions: a localisation needs as many states as functions; entangled bands go through disentangle::run first",
                overlaps.states()
            ),
        ));
    }
    let shaped = overlaps.m.len() == overlaps.a.len()
        && overlaps.neighbours.len() == overlaps.a.len()
        && overlaps.frame.len() == overlaps.a.len()
        && overlaps.centres.len() == count
        && overlaps
            .m
            .iter()
            .zip(&overlaps.neighbours)
            .all(|(row, neighbours)| {
                row.len() == overlaps.shells.vectors.len()
                    && neighbours.len() == row.len()
                    && neighbours.iter().all(|&k| k < overlaps.a.len())
                    && row.iter().all(|m| m.rows() == count && m.cols() == count)
            })
        && overlaps
            .a
            .iter()
            .all(|a| a.rows() == count && a.cols() == count)
        && overlaps.frame.iter().all(|f| f.cols() == count);
    if !shaped {
        return Err(invalid(
            "wannier.overlaps",
            "overlaps, projections, neighbours and frames do not have consistent shapes",
        ));
    }
    let fine = controls.tolerance.is_finite()
        && controls.tolerance > 0.0
        && controls.step.is_finite()
        && controls.step > 0.0;
    if !fine {
        return Err(invalid(
            "wannier.controls",
            "need a positive finite tolerance and a positive finite step",
        ));
    }
    Ok(count)
}

/// The spread, centres and gradient of an explicit gauge `u` — what [`run`]
/// evaluates at every step, exposed so that the gradient can be checked
/// against a finite difference of the spread.
///
/// # Errors
/// Refuses overlaps of inconsistent shape and a gauge that does not match them.
pub fn evaluate(overlaps: &Overlaps, u: &[CMatrix]) -> Result<(Spread, Vec<CMatrix>)> {
    let count = check(overlaps, &Controls::default())?;
    if u.len() != overlaps.a.len() || u.iter().any(|m| m.rows() != count || m.cols() != count) {
        return Err(invalid(
            "wannier.gauge",
            "one square rotation per mesh point is required",
        ));
    }
    let rotated = rotate(overlaps, u);
    let measured = measure(overlaps, &rotated, &overlaps.centres);
    let measured = measure(overlaps, &rotated, &measured.centres);
    let g = gradient(overlaps, &rotated, &measured);
    Ok((measured.spread, g))
}

/// Minimise the spread of the group of states of `overlaps`, starting from its
/// projections. `bloch` is the set the overlaps were computed from; it is read
/// only for the reality check.
///
/// # Errors
/// Refuses overlaps with more states than trial functions (entangled bands:
/// see [`crate::disentangle`]), inconsistent shapes, invalid controls and
/// trial functions that are linearly dependent inside the group
/// ([`PROJECTION_FLOOR`]); with the reality check, also a mesh whose supercell
/// grid has no transform. Propagates memory exhaustion and cancellation.
/// Non-convergence is not an error: see [`Wannier::converged`].
#[allow(clippy::too_many_lines)] // Start, direction, line search and acceptance, read in order.
pub fn run(ctx: &Ctx, bloch: &Bloch, overlaps: &Overlaps, controls: &Controls) -> Result<Wannier> {
    ctx.check_cancelled()?;
    let count = check(overlaps, controls)?;
    let points = overlaps.a.len();
    if points != bloch.kpoints() || overlaps.frame.iter().any(|f| f.rows() != bloch.bands()) {
        return Err(invalid(
            "wannier.overlaps",
            "the overlaps were not computed from this Bloch set",
        ));
    }
    let mut u: Vec<CMatrix> = overlaps
        .a
        .iter()
        .map(|a| lowdin(ctx, a, PROJECTION_FLOOR, "wannier.trials"))
        .collect::<Result<_>>()?;
    let total_weight = overlaps.shells.total_weight();
    let unit = 1.0 / (4.0 * total_weight);
    let mut rotated = rotate(overlaps, &u);
    let mut measured = measure(overlaps, &rotated, &overlaps.centres);
    let mut history = vec![measured.spread];
    let mut step = controls.step;
    let mut quiet = 0;
    let mut converged = false;
    let mut g = gradient(overlaps, &rotated, &measured);
    let mut direction = g.clone();
    let mut previous_square = 0.0;
    let mut since_reset = 0;
    let conjugate = controls.method == Method::ConjugateGradient;
    'steps: for _ in 0..controls.max_iterations {
        ctx.check_cancelled()?;
        let mut square = 0.0;
        for matrix in &g {
            square += norm_sqr(matrix);
        }
        // dΩ/dt along U exp(t D/4w) is ⟨Re tr[G D]⟩/4w = −⟨G, D⟩/4w.
        let mut slope = -square;
        if conjugate && since_reset > 0 && previous_square > 0.0 {
            let beta = square / previous_square;
            let mut along = 0.0;
            for (d, gradient) in direction.iter_mut().zip(&g) {
                for j in 0..count {
                    for i in 0..count {
                        let value = gradient.get(i, j) + d.get(i, j).scale(beta);
                        along += (gradient.get(i, j).conj() * value).re;
                        d.set(i, j, value);
                    }
                }
            }
            slope = -along;
        }
        if !conjugate || since_reset == 0 || slope >= 0.0 {
            direction.clone_from(&g);
            slope = -square;
            since_reset = 0;
        }
        let slope = slope * unit / points as f64;
        let advance = |t: f64| -> Result<(Vec<CMatrix>, Vec<Vec<CMatrix>>, Measure)> {
            let trial: Vec<CMatrix> = u
                .iter()
                .zip(&direction)
                .map(|(rotation, d)| {
                    let mut w = d.clone();
                    for j in 0..count {
                        for i in 0..count {
                            w.set(i, j, d.get(i, j).scale(t * unit));
                        }
                    }
                    Ok(mul(rotation, &exp_antihermitian(ctx, &w)?))
                })
                .collect::<Result<_>>()?;
            let trial_rotated = rotate(overlaps, &trial);
            let trial_measured = measure(overlaps, &trial_rotated, &measured.centres);
            Ok((trial, trial_rotated, trial_measured))
        };
        // A rise within rounding of the spread itself is not a rise.
        let slack = 1e-13 * measured.spread.total.abs().max(1.0);
        let mut accepted = None;
        let mut t = step;
        for _ in 0..40 {
            let mut candidate = advance(t)?;
            if conjugate {
                // The parabola through Ω(0), its slope there and Ω(t).
                let curvature =
                    (candidate.2.spread.total - measured.spread.total - slope * t) / (t * t);
                if curvature > 0.0 {
                    let best = (-slope / (2.0 * curvature)).clamp(0.02 * t, 8.0 * t);
                    let refined = advance(best)?;
                    if refined.2.spread.total < candidate.2.spread.total {
                        candidate = refined;
                    }
                }
            }
            if candidate.2.spread.total <= measured.spread.total + slack {
                accepted = Some(candidate);
                break;
            }
            t *= 0.5;
        }
        if !conjugate {
            step = t;
        }
        let Some((next, next_rotated, next_measured)) = accepted else {
            break 'steps;
        };
        let change = measured.spread.total - next_measured.spread.total;
        u = next;
        rotated = next_rotated;
        measured = next_measured;
        history.push(measured.spread);
        previous_square = square;
        since_reset = (since_reset + 1) % RESET_INTERVAL;
        g = gradient(overlaps, &rotated, &measured);
        quiet = if change < controls.tolerance {
            quiet + 1
        } else {
            0
        };
        if quiet >= CONVERGENCE_WINDOW {
            converged = true;
            break;
        }
    }
    let mut gradient_square = 0.0;
    for matrix in &g {
        gradient_square += norm_sqr(matrix);
    }
    let gauge: Vec<CMatrix> = overlaps
        .frame
        .iter()
        .zip(&u)
        .map(|(frame, rotation)| mul(frame, rotation))
        .collect();
    let reality = if controls.reality_check {
        let mut ratios = Vec::with_capacity(count);
        for n in 0..count {
            let field = realspace::wannier_function(ctx, bloch, &gauge, n)?;
            ratios.push(realspace::imaginary_ratio(&field));
        }
        Some(ratios)
    } else {
        None
    };
    Ok(Wannier {
        converged,
        history,
        spread: measured.spread,
        centres: measured.centres,
        spreads: measured.spreads,
        rotations: u,
        gauge,
        gradient_norm: (gradient_square / points as f64).sqrt(),
        step,
        reality,
    })
}
