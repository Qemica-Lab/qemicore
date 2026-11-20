//! The two iterations of the factored CASPT2: the first-order equations by
//! preconditioned conjugate gradients, and the smallest denominator the
//! perturbation couples to by the Lanczos iteration.
//!
//! Both take the operator `A = P_SD (F − E_0) P_SD` as a product with a
//! vector. Every inner product is a serial sum in index order, so given a
//! thread-independent product the iterations are thread-independent too.
//!
//! # The first-order equations
//!
//! The preconditioner is the diagonal `δ` of `A`, the diagonal
//! denominators.
//!
//! - no shift or a real shift `ε`: `(A + ε) c = −b`, conjugate gradients
//!   preconditioned by `|δ + ε|`. The operator must be positive on the
//!   space the iteration explores — the functions `H|0⟩` couples to — and a
//!   search direction with `pᵀ(A + ε)p ≤ 0` is the proof that it is not;
//! - an imaginary shift `ε`: the real part of the solution of
//!   `(A + iε) z = −b` is `c = −A (A² + ε²)⁻¹ b`, the frame's
//!   `c_k = −β_k Δ_k / (Δ_k² + ε²)` in the eigenbasis of `A`. It solves
//!   `(A² + ε²) c = −A b`, whose operator is positive whatever the spectrum
//!   of `A`, by conjugate gradients preconditioned by `δ² + ε²`.
//!
//! - a regulariser of the diagonal denominators: `B c = −b` with `B` the
//!   operator with its diagonal `δ` replaced by the regularised `r(δ)`,
//!   preconditioned by `|r(δ)|`. `B` is symmetric but not positive when a
//!   diagonal denominator is negative; a direction of curvature that is
//!   not positive then restarts the solve on `B² c = −B b`, preconditioned
//!   by `r(δ)²` ([`regularised`]).
//!
//! Convergence is judged on the residual of the equations actually solved,
//! recomputed from the solution and not taken from the recurrence.
//!
//! # The smallest denominator
//!
//! The frame takes it over the eigenvalues `Δ_k` of `A` whose eigenvector
//! has a component `β_k` on `b` above the coupling floor. `A` has lower
//! eigenvalues of other symmetries, with `β_k` at roundoff, and they must
//! not be found. An eigenvalue iteration that merely starts from `b` does
//! find them: roundoff seeds them and a preconditioned iteration amplifies
//! whatever lies lowest (measured: water in 6-31G with CASSCF(4,4)
//! orbitals, `0.570` returned where the coupled spectrum starts at
//! `1.050`).
//!
//! So the couplings are computed with the eigenvalues. `k` steps of the
//! Lanczos iteration on `A` from `b` give a tridiagonal matrix whose
//! eigenvalues `θ_j` and squared first eigenvector components `w_j` are the
//! nodes and weights of a Gauss quadrature of the measure
//! `Σ_k β_k² δ(Δ − Δ_k)`: the Ritz value `θ_j` carries the coupling
//! `‖b‖² w_j`. The smallest denominator is the lowest `θ_j` whose coupling
//! is above the frame's floor — the frame's criterion, applied to the same
//! quantity — and an eigenvalue that roundoff brings in has a weight at the
//! square of roundoff and is passed over. The iteration is not
//! preconditioned, because a preconditioner would change the measure; it
//! stops when the residual `β_k |s_j(k)|` of that Ritz pair is small.
//!
//! A state that couples so weakly that it has not emerged by then is not
//! seen. Emerging takes a number of steps that grows with the logarithm of
//! the inverse coupling, so this limit is a coupling several orders of
//! magnitude above the floor, not the floor itself.

use qemicore_common::{Result, ctx::Ctx};

use crate::mrpt::caspt2::Shift;
use crate::mrpt::frame::{dot, numeric};

/// Smallest magnitude a preconditioner's denominator is given.
const PRECONDITIONER_FLOOR: f64 = 1e-3;

/// Largest number of sweeps the tridiagonal eigensolver gives one
/// eigenvalue.
const TRIDIAGONAL_SWEEPS: usize = 80;

/// How the refusal of a denominator that is not positive begins.
const INTRUDER: &str = "intruder state";

/// How the refusal of a squared operator that is not positive begins.
const POSITIVITY: &str = "the imaginary-shifted operator";

/// A product `y = A x`.
pub(super) type Product<'a> = &'a (dyn Fn(&[f64], &mut [f64]) -> Result<()> + Sync);

/// The solution of the first-order equations.
#[derive(Debug)]
pub(super) struct Solution {
    /// The amplitudes `c`.
    pub(super) amplitudes: Vec<f64>,
    /// `A c`, unshifted.
    pub(super) image: Vec<f64>,
    pub(super) iterations: usize,
    /// Relative residual after each iteration, the starting one first.
    pub(super) history: Vec<f64>,
    /// Relative residual of the returned amplitudes, recomputed.
    pub(super) residual: f64,
}

fn axpy(factor: f64, x: &[f64], y: &mut [f64]) {
    for (value, &component) in y.iter_mut().zip(x) {
        *value += factor * component;
    }
}

fn norm(x: &[f64]) -> f64 {
    dot(x, x).sqrt()
}

/// The refusal of a coupled denominator that is not positive after the
/// real shift, in the words of the frame.
pub(super) fn intruder(value: f64) -> qemicore_common::QError {
    numeric(
        "corr/mrpt/caspt2",
        format!(
            "{INTRUDER}: a state of the first-order space the perturbation couples to has \
             denominator {value:.3e} Eh, not positive after the shift; use a larger real shift \
             or an imaginary one"
        ),
    )
}

/// Solve the first-order equations for the amplitudes.
///
/// # Errors
/// [`qemicore_common::QError::Numeric`] when the shifted operator is found
/// not positive (no shift or a real one), and when the residual has not
/// reached `tolerance` after `max_iterations`, with the residual history;
/// cancellation.
#[allow(
    clippy::too_many_lines,
    reason = "one iteration with its two operators, restart and refusals read in order"
)]
pub(super) fn amplitudes(
    ctx: &Ctx,
    product: Product<'_>,
    diagonal: &[f64],
    coupling: &[f64],
    shift: Shift,
    tolerance: f64,
    max_iterations: usize,
) -> Result<Solution> {
    // Its own scope: an observer follows the residual iteration by
    // iteration, and a cancellation inside the iteration says where it was.
    let ctx = &ctx.child("equations");
    let size = coupling.len();
    let mut x = vec![0.0; size];
    let mut image = vec![0.0; size];
    if size == 0 || coupling.iter().all(|&value| value == 0.0) {
        return Ok(Solution {
            amplitudes: x,
            image,
            iterations: 0,
            history: Vec::new(),
            residual: 0.0,
        });
    }
    let imaginary = match shift {
        Shift::Imaginary(value) => Some(value * value),
        _ => None,
    };
    let real = match shift {
        Shift::Real(value) => value,
        _ => 0.0,
    };
    // The right-hand side and the inverse of the preconditioner.
    let mut rhs = vec![0.0; size];
    let mut scratch = vec![0.0; size];
    if imaginary.is_some() {
        product(coupling, &mut rhs)?;
        for value in &mut rhs {
            *value = -*value;
        }
    } else {
        for (value, &b) in rhs.iter_mut().zip(coupling) {
            *value = -b;
        }
    }
    let inverse = |k: usize| -> f64 {
        let own = diagonal[k];
        let value = match imaginary {
            Some(square) => own * own + square,
            None => (own + real).abs(),
        };
        value.max(PRECONDITIONER_FLOOR).recip()
    };
    // `out = B p` for the operator of the equations solved.
    let operate = |p: &[f64], out: &mut [f64], scratch: &mut [f64]| -> Result<()> {
        if let Some(square) = imaginary {
            product(p, scratch)?;
            product(scratch, out)?;
            axpy(square, p, out);
        } else {
            product(p, out)?;
            if real != 0.0 {
                axpy(real, p, out);
            }
        }
        Ok(())
    };
    let scale = norm(&rhs);
    if scale == 0.0 || !scale.is_finite() {
        if scale.is_finite() {
            return Ok(Solution {
                amplitudes: x,
                image,
                iterations: 0,
                history: Vec::new(),
                residual: 0.0,
            });
        }
        return Err(numeric(
            "corr/mrpt/caspt2",
            "nonfinite Hamiltonian action on the reference".into(),
        ));
    }
    let mut r = rhs.clone();
    let mut z = vec![0.0; size];
    let mut p = vec![0.0; size];
    let mut q = vec![0.0; size];
    let mut history = vec![1.0];
    let mut iterations = 0;
    let mut last_true = f64::INFINITY;
    let failed = |iterations: usize, history: &[f64]| {
        let listed: Vec<String> = history.iter().map(|value| format!("{value:.2e}")).collect();
        numeric(
            "corr/mrpt/caspt2",
            format!(
                "the first-order equations did not converge in {iterations} iterations: \
                 relative residual {:.3e} against {tolerance:.3e}. A zeroth-order operator close \
                 to singular on the first-order space — an intruder state — converges slowly; a \
                 level shift removes it. Residual history: {}",
                history.last().copied().unwrap_or(f64::NAN),
                listed.join(" ")
            ),
        )
    };
    let residual = loop {
        // One run of conjugate gradients from the current amplitudes and
        // their true residual.
        for (k, value) in z.iter_mut().enumerate() {
            *value = r[k] * inverse(k);
        }
        p.copy_from_slice(&z);
        let mut rz = dot(&r, &z);
        let mut recurred = norm(&r) / scale;
        while recurred > tolerance {
            ctx.check_cancelled()?;
            if iterations == max_iterations {
                return Err(failed(iterations, &history));
            }
            iterations += 1;
            operate(&p, &mut q, &mut scratch)?;
            let curvature = dot(&p, &q);
            if !curvature.is_finite() {
                return Err(numeric(
                    "corr/mrpt/caspt2",
                    "nonfinite zeroth-order operator on the first-order space".into(),
                ));
            }
            if curvature <= 0.0 {
                if imaginary.is_some() {
                    // `A² + ε²` is positive by construction.
                    return Err(numeric(
                        "corr/mrpt/caspt2",
                        format!("{POSITIVITY} lost its positivity to roundoff"),
                    ));
                }
                // The Rayleigh quotient of the unshifted operator along the
                // direction: an upper bound on a coupled denominator.
                return Err(intruder(curvature / dot(&p, &p) - real));
            }
            let step = rz / curvature;
            axpy(step, &p, &mut x);
            axpy(-step, &q, &mut r);
            recurred = norm(&r) / scale;
            history.push(recurred);
            ctx.progress(Some(iterations as u64), Some(recurred), None);
            if !recurred.is_finite() {
                return Err(failed(iterations, &history));
            }
            for (k, value) in z.iter_mut().enumerate() {
                *value = r[k] * inverse(k);
            }
            let next = dot(&r, &z);
            let ratio = next / rz;
            rz = next;
            for (direction, &preconditioned) in p.iter_mut().zip(&z) {
                *direction = preconditioned + ratio * *direction;
            }
        }
        // The residual of the equations at the amplitudes found.
        operate(&x, &mut q, &mut scratch)?;
        for ((value, &b), &applied) in r.iter_mut().zip(&rhs).zip(&q) {
            *value = b - applied;
        }
        let exact = norm(&r) / scale;
        if exact <= tolerance {
            break exact;
        }
        // The recurrence drifted from the equations: go on from the true
        // residual, unless that no longer gains anything.
        if exact >= 0.5 * last_true {
            history.push(exact);
            return Err(failed(iterations, &history));
        }
        last_true = exact;
        if let Some(last) = history.last_mut() {
            *last = exact;
        }
    };
    product(&x, &mut image)?;
    Ok(Solution {
        amplitudes: x,
        image,
        iterations,
        history,
        residual,
    })
}

/// Solve `B c = −b` for the regularised operator `B`, which is symmetric but
/// need not be positive: by conjugate gradients on `B` itself, and when
/// that meets a direction of curvature that is not positive, on
/// `B² c = −B b` from the start — the same solution wherever `B` is not
/// singular. `diagonal` is the regularised diagonal of `B`.
///
/// # Errors
/// [`qemicore_common::QError::Numeric`] when `B` is singular on the space
/// the iteration explores, and when the residual has not reached
/// `tolerance` after `max_iterations`; cancellation.
pub(super) fn regularised(
    ctx: &Ctx,
    product: Product<'_>,
    diagonal: &[f64],
    coupling: &[f64],
    tolerance: f64,
    max_iterations: usize,
) -> Result<Solution> {
    let direct = amplitudes(
        ctx,
        product,
        diagonal,
        coupling,
        Shift::None,
        tolerance,
        max_iterations,
    );
    match direct {
        Err(qemicore_common::QError::Numeric { message, .. }) if message.starts_with(INTRUDER) => {
            // `Shift::Imaginary(0)` is the squared system with nothing
            // added to it.
            amplitudes(
                ctx,
                product,
                diagonal,
                coupling,
                Shift::Imaginary(0.0),
                tolerance,
                max_iterations,
            )
            .map_err(|error| match error {
                qemicore_common::QError::Numeric { message, .. }
                    if message.starts_with(POSITIVITY) =>
                {
                    numeric(
                        "corr/mrpt/caspt2",
                        "the regularised zeroth-order operator is singular on a state the \
                         perturbation couples to"
                            .into(),
                    )
                }
                other => other,
            })
        }
        other => other,
    }
}

/// The smallest coupled denominator and how it was found.
#[derive(Debug)]
pub(super) struct Lowest {
    /// The Ritz value.
    pub(super) value: f64,
    /// `β²`: the squared component of the right-hand side on its vector.
    pub(super) coupling: f64,
    /// Lanczos steps taken.
    pub(super) iterations: usize,
    /// Residual norm `‖A v − θ v‖` of the Ritz pair, from the recurrence.
    pub(super) residual: f64,
    /// Diagonal of the Lanczos matrix.
    diagonal: Vec<f64>,
    /// Its off-diagonal, one shorter.
    offdiagonal: Vec<f64>,
}

/// Eigenvalues of the symmetric tridiagonal matrix with the given diagonal
/// and off-diagonal, with the first and the last component of each
/// normalised eigenvector: implicit QL with Wilkinson shifts, the rotations
/// applied to two rows of the eigenvector matrix only.
fn tridiagonal(diagonal: &[f64], offdiagonal: &[f64]) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>)> {
    let n = diagonal.len();
    let mut d = diagonal.to_vec();
    let mut e = vec![0.0; n];
    e[..n - 1].copy_from_slice(&offdiagonal[..n - 1]);
    let mut first = vec![0.0; n];
    let mut last = vec![0.0; n];
    first[0] = 1.0;
    last[n - 1] = 1.0;
    for l in 0..n {
        let mut sweeps = 0;
        loop {
            // The first negligible off-diagonal element at or after `l`.
            let mut m = l;
            while m + 1 < n {
                let scale = d[m].abs() + d[m + 1].abs();
                if e[m].abs() <= f64::EPSILON * scale {
                    break;
                }
                m += 1;
            }
            if m == l {
                break;
            }
            sweeps += 1;
            if sweeps > TRIDIAGONAL_SWEEPS {
                return Err(numeric(
                    "corr/mrpt/caspt2",
                    "the Lanczos matrix could not be diagonalised".into(),
                ));
            }
            let mut g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            let mut r = g.hypot(1.0);
            g = d[m] - d[l] + e[l] / (g + r.copysign(g));
            let (mut s, mut c, mut p) = (1.0, 1.0, 0.0);
            let mut deflated = false;
            for i in (l..m).rev() {
                let mut f = s * e[i];
                let b = c * e[i];
                r = f.hypot(g);
                e[i + 1] = r;
                if r == 0.0 {
                    d[i + 1] -= p;
                    e[m] = 0.0;
                    deflated = true;
                    break;
                }
                s = f / r;
                c = g / r;
                g = d[i + 1] - p;
                r = (d[i] - g) * s + 2.0 * c * b;
                p = s * r;
                d[i + 1] = g + p;
                g = c * r - b;
                for row in [&mut first, &mut last] {
                    f = row[i + 1];
                    row[i + 1] = s * row[i] + c * f;
                    row[i] = c * row[i] - s * f;
                }
            }
            if deflated {
                continue;
            }
            d[l] -= p;
            e[l] = g;
            e[m] = 0.0;
        }
    }
    Ok((d, first, last))
}

/// The smallest eigenvalue of `A` whose eigenvector has a squared
/// component above `floor` on `coupling`, or `None` when the whole Krylov
/// space of `coupling` holds no such eigenvector.
///
/// # Errors
/// [`qemicore_common::QError::Numeric`] when the residual of that Ritz pair
/// has not reached `tolerance` after `max_iterations`; cancellation.
pub(super) fn lowest(
    ctx: &Ctx,
    product: Product<'_>,
    coupling: &[f64],
    floor: f64,
    tolerance: f64,
    max_iterations: usize,
) -> Result<Option<Lowest>> {
    let ctx = &ctx.child("denominator");
    let size = coupling.len();
    let length = norm(coupling);
    let mut q: Vec<f64> = coupling.iter().map(|&value| value / length).collect();
    let mut previous = vec![0.0; size];
    let mut w = vec![0.0; size];
    let mut diagonal = Vec::new();
    let mut offdiagonal: Vec<f64> = Vec::new();
    // The largest element of the Lanczos matrix so far: the scale a
    // vanishing off-diagonal element is judged against.
    let mut scale = 0.0_f64;
    loop {
        ctx.check_cancelled()?;
        let step = diagonal.len() + 1;
        product(&q, &mut w)?;
        if let Some(&before) = offdiagonal.last() {
            axpy(-before, &previous, &mut w);
        }
        let mut own = dot(&q, &w);
        axpy(-own, &q, &mut w);
        // Once more against the current vector: the one orthogonality the
        // recurrence loses first.
        let again = dot(&q, &w);
        axpy(-again, &q, &mut w);
        own += again;
        let next = norm(&w);
        if !own.is_finite() || !next.is_finite() {
            return Err(numeric(
                "corr/mrpt/caspt2",
                "nonfinite zeroth-order operator on the first-order space".into(),
            ));
        }
        diagonal.push(own);
        scale = scale.max(own.abs()).max(next);
        // The Krylov space of the right-hand side is exhausted: the
        // Lanczos matrix is the operator on everything it couples to.
        let exhausted = step == size || next <= 1e3 * f64::EPSILON * scale;
        if exhausted || step <= 64 || step % 4 == 0 || step == max_iterations {
            let (values, first, last) = tridiagonal(&diagonal, &offdiagonal)?;
            let found = (0..step)
                .filter(|&j| (first[j] * length).powi(2) > floor)
                .min_by(|&a, &b| values[a].total_cmp(&values[b]));
            if let Some(j) = found {
                let residual = if exhausted { 0.0 } else { next * last[j].abs() };
                ctx.progress(Some(step as u64), Some(values[j]), None);
                if residual <= tolerance * values[j].abs().max(1.0) {
                    return Ok(Some(Lowest {
                        value: values[j],
                        coupling: (first[j] * length).powi(2),
                        iterations: step,
                        residual,
                        diagonal,
                        offdiagonal,
                    }));
                }
                if step == max_iterations {
                    return Err(numeric(
                        "corr/mrpt/caspt2",
                        format!(
                            "the smallest denominator did not converge in {step} Lanczos steps: \
                             estimate {:.6e} Eh with residual {residual:.3e} against \
                             {tolerance:.3e}",
                            values[j]
                        ),
                    ));
                }
            }
            if exhausted {
                // Every coupling is at or under the floor: the frame
                // reports no denominator either.
                return Ok(None);
            }
            if step == max_iterations {
                return Err(numeric(
                    "corr/mrpt/caspt2",
                    format!(
                        "the smallest denominator did not emerge in {step} Lanczos steps: no \
                         Ritz value couples to the reference above the coupling floor"
                    ),
                ));
            }
        }
        offdiagonal.push(next);
        for ((old, current), &new) in previous.iter_mut().zip(&mut q).zip(&w) {
            *old = *current;
            *current = new / next;
        }
    }
}

/// The Ritz vector of the pair [`lowest`] returned, by running the same
/// recurrence again: the price of not keeping the Lanczos vectors.
///
/// # Errors
/// Cancellation, and a numeric error when the Lanczos matrix cannot be
/// inverted at the Ritz value.
pub(super) fn ritz_vector(
    ctx: &Ctx,
    product: Product<'_>,
    coupling: &[f64],
    found: &Lowest,
) -> Result<Vec<f64>> {
    let ctx = &ctx.child("denominator");
    let steps = found.diagonal.len();
    // The eigenvector of the Lanczos matrix by inverse iteration: two
    // solves of the shifted tridiagonal system, from a vector with a
    // component on every eigenvector.
    let shift = found.value + 1e-10 * found.value.abs().max(1.0);
    let mut small: Vec<f64> = (0..steps).map(|j| 1.0 / (1.0 + j as f64)).collect();
    for _ in 0..3 {
        // Gaussian elimination without pivoting on the shifted matrix,
        // which is nearly singular by intent; the solution is normalised.
        let mut pivots = vec![0.0; steps];
        let mut rhs = small.clone();
        pivots[0] = found.diagonal[0] - shift;
        for j in 1..steps {
            if pivots[j - 1] == 0.0 {
                pivots[j - 1] = f64::EPSILON;
            }
            let factor = found.offdiagonal[j - 1] / pivots[j - 1];
            pivots[j] = found.diagonal[j] - shift - factor * found.offdiagonal[j - 1];
            rhs[j] -= factor * rhs[j - 1];
        }
        if pivots[steps - 1] == 0.0 {
            pivots[steps - 1] = f64::EPSILON;
        }
        small[steps - 1] = rhs[steps - 1] / pivots[steps - 1];
        for j in (0..steps - 1).rev() {
            small[j] = (rhs[j] - found.offdiagonal[j] * small[j + 1]) / pivots[j];
        }
        let length = norm(&small);
        if !(length.is_finite() && length > 0.0) {
            return Err(numeric(
                "corr/mrpt/caspt2",
                "the eigenvector of the Lanczos matrix could not be formed".into(),
            ));
        }
        for value in &mut small {
            *value /= length;
        }
    }
    let size = coupling.len();
    let length = norm(coupling);
    let mut q: Vec<f64> = coupling.iter().map(|&value| value / length).collect();
    let mut previous = vec![0.0; size];
    let mut w = vec![0.0; size];
    let mut vector = vec![0.0; size];
    for (step, &weight) in small.iter().enumerate() {
        ctx.check_cancelled()?;
        axpy(weight, &q, &mut vector);
        if step + 1 == steps {
            break;
        }
        product(&q, &mut w)?;
        if step > 0 {
            axpy(-found.offdiagonal[step - 1], &previous, &mut w);
        }
        axpy(-found.diagonal[step], &q, &mut w);
        let next = found.offdiagonal[step];
        for ((old, current), &new) in previous.iter_mut().zip(&mut q).zip(&w) {
            *old = *current;
            *current = new / next;
        }
    }
    let length = norm(&vector);
    for value in &mut vector {
        *value /= length;
    }
    Ok(vector)
}
