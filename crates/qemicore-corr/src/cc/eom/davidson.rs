//! Davidson's method for the lowest eigenvalues of a matrix that is not
//! symmetric, and its sibling for a linear system with the same matrix.
//!
//! Both work in a growing orthonormal subspace `W`: the matrix is known only
//! through products with a vector, the projected matrix `Wᵀ A W` is small
//! and dense, and each iteration adds, for every unconverged target, the
//! residual divided by an approximate diagonal — the preconditioner of
//! Davidson's original paper, adapted to the non-symmetric case by Hirao and
//! Nakatsuji.
//!
//! # What "the lowest roots" means here
//!
//! Every iteration takes the eigenvalues of the projected matrix with the
//! smallest real parts. There is no overlap-based root following: a state
//! that enters the subspace below a current target displaces it, which is
//! the behaviour that makes "the lowest `n`" mean what it says, and a state
//! with no component in the subspace — by symmetry, say — is never found,
//! which no iterative solver can help.
//!
//! # Complex eigenvalues
//!
//! A real non-symmetric matrix can have complex-conjugate pairs. A pair
//! whose imaginary part is within the residual tolerance is two degenerate
//! real roots as far as this calculation can tell, and is treated as that.
//! A pair with a larger imaginary part is carried through the iteration as
//! the real plane it spans — projected matrices of an unconverged subspace
//! often have such pairs, and they usually separate into real roots as the
//! subspace grows. If one is still there when its plane has converged, the
//! matrix itself has the pair, and that is returned as an error naming it:
//! an excitation energy is a real number.
//!
//! # Determinism
//!
//! Nothing here is parallel. All the parallel work is inside the product,
//! which is bitwise reproducible, so the iteration is too.

use std::fmt::Write as _;

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};

use super::schur;

/// Smallest magnitude of a preconditioner denominator, in the units of the
/// matrix. Smaller ones are replaced by this with their sign.
const DENOMINATOR_FLOOR: f64 = 1e-4;

/// A unit vector that keeps less than this norm after projection out of the
/// subspace is linearly dependent on it and is not added.
const DEPENDENCE: f64 = 1e-6;

/// What stops the eigenvalue iteration.
#[derive(Debug, Clone, Copy)]
pub(super) struct Settings {
    /// Eigenvalues wanted.
    pub(super) roots: usize,
    /// Largest Euclidean residual norm of a converged root.
    pub(super) residual_tolerance: f64,
    /// Largest change of a converged eigenvalue between iterations.
    pub(super) energy_tolerance: f64,
    /// Iterations allowed.
    pub(super) max_iterations: u32,
    /// Subspace size at which the basis is collapsed onto the current
    /// approximations.
    pub(super) max_subspace: usize,
}

/// One iteration, as it is recorded.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Step {
    /// `0` for the guess space, then one per expansion.
    pub(super) iteration: u32,
    /// Vectors in the subspace when the roots were evaluated.
    pub(super) subspace: usize,
    /// The target eigenvalues (real parts), ascending.
    pub(super) values: Vec<f64>,
    /// The residual norm of each.
    pub(super) residuals: Vec<f64>,
}

/// Converged eigenpairs.
#[derive(Debug, Clone)]
pub(super) struct Solution {
    /// Eigenvalues, ascending.
    pub(super) values: Vec<f64>,
    /// Unit eigenvectors, in the order of the eigenvalues.
    pub(super) vectors: Vec<Vec<f64>>,
    /// Residual norm of each eigenpair.
    pub(super) residuals: Vec<f64>,
    /// Every iteration, in order.
    pub(super) history: Vec<Step>,
    /// Products with the matrix that were evaluated.
    pub(super) products: usize,
}

fn dot(x: &[f64], y: &[f64]) -> f64 {
    let mut acc = 0.0;
    for (p, q) in x.iter().zip(y) {
        acc += p * q;
    }
    acc
}

fn norm(x: &[f64]) -> f64 {
    dot(x, x).sqrt()
}

/// `Σ_k c_k v_k`.
fn combination(vectors: &[Vec<f64>], coefficients: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; vectors.first().map_or(0, Vec::len)];
    for (vector, c) in vectors.iter().zip(coefficients) {
        for (acc, x) in out.iter_mut().zip(vector) {
            *acc += c * x;
        }
    }
    out
}

/// Scale `candidate` to unit length, project the basis out of it twice, and
/// return it normalised — or `None` if it was (numerically) in the span.
fn orthonormalised(basis: &[Vec<f64>], mut candidate: Vec<f64>) -> Option<Vec<f64>> {
    let size = norm(&candidate);
    if !(size.is_finite() && size > 0.0) {
        return None;
    }
    for x in &mut candidate {
        *x /= size;
    }
    for _ in 0..2 {
        for held in basis {
            let overlap = dot(held, &candidate);
            for (x, h) in candidate.iter_mut().zip(held) {
                *x -= overlap * h;
            }
        }
    }
    let rest = norm(&candidate);
    if !(rest.is_finite() && rest > DEPENDENCE) {
        return None;
    }
    for x in &mut candidate {
        *x /= rest;
    }
    Some(candidate)
}

/// The subspace: an orthonormal basis, its images, and the projected matrix.
struct Subspace<'a> {
    apply: &'a mut dyn FnMut(&[f64]) -> Result<Vec<f64>>,
    basis: Vec<Vec<f64>>,
    images: Vec<Vec<f64>>,
    /// `basis[p] · images[q]`, row-major over the current size.
    projected: Vec<f64>,
    products: usize,
}

impl Subspace<'_> {
    fn len(&self) -> usize {
        self.basis.len()
    }

    /// Add a vector if it is independent of the basis; one product.
    fn push(&mut self, candidate: Vec<f64>) -> Result<bool> {
        let Some(vector) = orthonormalised(&self.basis, candidate) else {
            return Ok(false);
        };
        let image = (self.apply)(&vector)?;
        self.products += 1;
        self.basis.push(vector);
        self.images.push(image);
        self.project();
        Ok(true)
    }

    fn project(&mut self) {
        let m = self.len();
        self.projected = vec![0.0; m * m];
        for p in 0..m {
            for q in 0..m {
                self.projected[p * m + q] = dot(&self.basis[p], &self.images[q]);
            }
        }
    }

    /// Replace the basis by the orthonormalised combinations `columns`, with
    /// no new product: the images are combined the same way.
    fn collapse(&mut self, columns: &[Vec<f64>]) {
        let mut kept: Vec<Vec<f64>> = Vec::with_capacity(columns.len());
        for column in columns {
            if let Some(unit) = orthonormalised(&kept, column.clone()) {
                kept.push(unit);
            }
        }
        let basis = kept.iter().map(|c| combination(&self.basis, c)).collect();
        let images = kept.iter().map(|c| combination(&self.images, c)).collect();
        self.basis = basis;
        self.images = images;
        self.project();
    }
}

/// One target of an iteration: a Ritz vector, or one of the two real vectors
/// of a complex pair's plane.
struct Target {
    value: f64,
    /// The imaginary part of the pair this target belongs to; zero if real.
    imaginary: f64,
    coefficients: Vec<f64>,
    vector: Vec<f64>,
    residual: Vec<f64>,
    residual_norm: f64,
}

/// The lowest targets of the current subspace: at least `roots`, one more
/// when a complex pair straddles the cut.
fn targets(space: &Subspace<'_>, roots: usize, real_below: f64) -> Result<Vec<Target>> {
    let m = space.len();
    let mut out: Vec<Target> = Vec::with_capacity(roots + 1);
    for eigen in schur::eigen(&space.projected, m)? {
        if out.len() >= roots {
            break;
        }
        // A pair below the tolerance is two degenerate real roots; either
        // way a pair is judged by the defect of its plane, A X − X (Xᵀ A X).
        let pair = eigen.vectors.len() == 2;
        let complex = pair && eigen.im > real_below;
        let vectors: Vec<Vec<f64>> = eigen
            .vectors
            .iter()
            .map(|c| combination(&space.basis, c))
            .collect();
        let images: Vec<Vec<f64>> = eigen
            .vectors
            .iter()
            .map(|c| combination(&space.images, c))
            .collect();
        for k in 0..vectors.len() {
            let mut residual = images[k].clone();
            if pair {
                for vector in &vectors {
                    let element = dot(vector, &images[k]);
                    for (r, x) in residual.iter_mut().zip(vector) {
                        *r -= element * x;
                    }
                }
            } else {
                for (r, x) in residual.iter_mut().zip(&vectors[k]) {
                    *r -= eigen.re * x;
                }
            }
            out.push(Target {
                value: eigen.re,
                imaginary: if complex { eigen.im } else { 0.0 },
                coefficients: eigen.vectors[k].clone(),
                vector: vectors[k].clone(),
                residual_norm: norm(&residual),
                residual,
            });
        }
    }
    Ok(out)
}

fn history_text(history: &[Step]) -> String {
    let mut text = String::new();
    for step in history {
        // Writing to a String cannot fail.
        let _ = write!(text, " [{} n={}", step.iteration, step.subspace);
        for (value, residual) in step.values.iter().zip(&step.residuals) {
            let _ = write!(text, " {value:.10}/{residual:.2e}");
        }
        text.push(']');
    }
    text
}

fn failure(ctx: &Ctx, what: &str, history: &[Step]) -> QError {
    QError::Numeric {
        operation: "eom/davidson".into(),
        message: format!(
            "{what} at {}; iteration, subspace size, then eigenvalue/residual norm per root:{}",
            ctx.scope(),
            history_text(history)
        ),
    }
}

/// One preconditioned residual per target still above tolerance: the
/// residual divided by `θ − d`, then projected.
fn corrections(
    found: &[Target],
    diagonal: &[f64],
    project: &dyn Fn(&mut [f64]),
    tolerance: f64,
) -> Vec<Vec<f64>> {
    let mut out = Vec::new();
    for target in found {
        if target.residual_norm <= tolerance {
            continue;
        }
        let mut correction = target.residual.clone();
        for (x, d) in correction.iter_mut().zip(diagonal) {
            let gap = target.value - d;
            let gap = if gap.abs() < DENOMINATOR_FLOOR {
                DENOMINATOR_FLOOR.copysign(gap)
            } else {
                gap
            };
            *x /= gap;
        }
        project(&mut correction);
        out.push(correction);
    }
    out
}

/// The error for a complex pair among the requested roots that is the
/// matrix's own: its plane has converged, or the subspace is everything.
fn complex_pair(
    ctx: &Ctx,
    found: &[Target],
    whole: bool,
    settings: &Settings,
    history: &[Step],
) -> Option<QError> {
    let pair = found
        .iter()
        .take(settings.roots)
        .find(|t| t.imaginary > 0.0 && (whole || t.residual_norm <= settings.residual_tolerance))?;
    Some(failure(
        ctx,
        &format!(
            "the transformed Hamiltonian has a complex pair of eigenvalues {:.10} ± {:.3e}i \
             among the requested roots, so those two states have no real excitation energy \
             in this model",
            pair.value, pair.imaginary
        ),
        history,
    ))
}

/// The `settings.roots` eigenvalues of smallest real part of the matrix
/// behind `apply`, and their right eigenvectors.
///
/// `guesses` seed the subspace and must span at least `roots` directions;
/// `diagonal` approximates the matrix's diagonal for the preconditioner;
/// `project` is applied to every correction vector and should be a
/// projector onto an invariant subspace the guesses lie in (or do nothing).
/// When the subspace reaches `full_dimension` — the dimension of that
/// invariant subspace — the projected problem is the whole problem and its
/// roots are returned as converged.
///
/// # Errors
/// Returns [`QError::Numeric`] carrying the iteration history when the
/// roots do not converge in `max_iterations`, when no independent correction
/// can be formed, or when a converged target is a complex pair;
/// [`QError::Internal`] for too few independent guesses; and propagates the
/// product's errors and cancellation.
pub(super) fn eigenpairs(
    ctx: &Ctx,
    apply: &mut dyn FnMut(&[f64]) -> Result<Vec<f64>>,
    project: &dyn Fn(&mut [f64]),
    diagonal: &[f64],
    guesses: Vec<Vec<f64>>,
    full_dimension: usize,
    settings: &Settings,
) -> Result<Solution> {
    let roots = settings.roots;
    let mut space = Subspace {
        apply,
        basis: Vec::new(),
        images: Vec::new(),
        projected: Vec::new(),
        products: 0,
    };
    for guess in guesses {
        ctx.check_cancelled()?;
        space.push(guess)?;
    }
    if space.len() < roots {
        return Err(QError::Internal {
            location: "corr/cc/eom/davidson".into(),
            message: format!(
                "{} independent guess vectors for {roots} roots",
                space.len()
            ),
        });
    }

    let mut history: Vec<Step> = Vec::new();
    let mut previous: Vec<f64> = Vec::new();
    for iteration in 0..=settings.max_iterations {
        ctx.check_cancelled()?;
        let found = targets(&space, roots, settings.residual_tolerance)?;
        let whole = space.len() >= full_dimension;
        history.push(Step {
            iteration,
            subspace: space.len(),
            values: found.iter().take(roots).map(|t| t.value).collect(),
            residuals: found.iter().take(roots).map(|t| t.residual_norm).collect(),
        });
        ctx.progress(
            Some(u64::from(iteration)),
            found.first().map(|t| t.value),
            None,
        );

        let settled = |k: usize, target: &Target| -> bool {
            target.residual_norm <= settings.residual_tolerance
                && (whole
                    || previous
                        .get(k)
                        .is_some_and(|old| (target.value - old).abs() <= settings.energy_tolerance))
        };
        if let Some(error) = complex_pair(ctx, &found, whole, settings, &history) {
            return Err(error);
        }
        if found
            .iter()
            .take(roots)
            .enumerate()
            .all(|(k, t)| settled(k, t))
        {
            let kept: Vec<&Target> = found.iter().take(roots).collect();
            return Ok(Solution {
                values: kept.iter().map(|t| t.value).collect(),
                vectors: kept.iter().map(|t| t.vector.clone()).collect(),
                residuals: kept.iter().map(|t| t.residual_norm).collect(),
                history,
                products: space.products,
            });
        }
        if iteration == settings.max_iterations {
            break;
        }
        previous = found.iter().map(|t| t.value).collect();

        let corrections = corrections(&found, diagonal, project, settings.residual_tolerance);
        if space.len() + corrections.len() > settings.max_subspace {
            let columns: Vec<Vec<f64>> = found.iter().map(|t| t.coefficients.clone()).collect();
            space.collapse(&columns);
        }
        let mut added = false;
        for correction in corrections {
            ctx.check_cancelled()?;
            added |= space.push(correction)?;
        }
        if !added
            && found
                .iter()
                .any(|t| t.residual_norm > settings.residual_tolerance)
        {
            return Err(failure(
                ctx,
                "the Davidson iteration stalled: every correction vector is linearly dependent \
                 on the subspace while a residual is still above tolerance",
                &history,
            ));
        }
    }
    Err(failure(
        ctx,
        &format!(
            "the Davidson iteration did not converge {roots} roots in {} iterations (residual \
             tolerance {:e}, eigenvalue tolerance {:e})",
            settings.max_iterations, settings.residual_tolerance, settings.energy_tolerance
        ),
        &history,
    ))
}

/// What stops the linear solver.
#[derive(Debug, Clone, Copy)]
pub(super) struct LinearSettings {
    /// Largest Euclidean norm of `A x − b` at convergence.
    pub(super) residual_tolerance: f64,
    /// Iterations allowed.
    pub(super) max_iterations: u32,
    /// Subspace size at which the solver restarts from its current
    /// solution.
    pub(super) max_subspace: usize,
}

/// A converged solution of a linear system.
#[derive(Debug, Clone)]
pub(super) struct LinearSolution {
    /// The solution.
    pub(super) vector: Vec<f64>,
    /// Residual norm after each iteration, the starting vector's first.
    pub(super) history: Vec<f64>,
}

/// Solve the dense system `matrix · x = rhs` of order `n` by elimination
/// with partial pivoting; `None` if it is singular to working precision.
pub(super) fn solve_dense(matrix: &mut [f64], rhs: &mut [f64], n: usize) -> Option<Vec<f64>> {
    let largest = matrix.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    for col in 0..n {
        let mut pivot = col;
        for row in col + 1..n {
            if matrix[row * n + col].abs() > matrix[pivot * n + col].abs() {
                pivot = row;
            }
        }
        let size = matrix[pivot * n + col].abs();
        if size.is_nan() || size <= 1e-14 * largest {
            return None;
        }
        if pivot != col {
            for k in 0..n {
                matrix.swap(col * n + k, pivot * n + k);
            }
            rhs.swap(col, pivot);
        }
        for row in col + 1..n {
            let factor = matrix[row * n + col] / matrix[col * n + col];
            for k in col..n {
                matrix[row * n + k] -= factor * matrix[col * n + k];
            }
            rhs[row] -= factor * rhs[col];
        }
    }
    let mut solution = vec![0.0; n];
    for row in (0..n).rev() {
        let mut acc = rhs[row];
        for k in row + 1..n {
            acc -= matrix[row * n + k] * solution[k];
        }
        solution[row] = acc / matrix[row * n + row];
    }
    Some(solution)
}

/// Solve `A x = rhs` for the matrix behind `apply`, in the subspace spanned
/// by successive preconditioned residuals. When the subspace reaches
/// `max_subspace` the solver restarts: the solution so far is kept, the
/// subspace is emptied, and the correction to it is sought in a new one.
///
/// # Errors
/// Returns [`QError::Numeric`] carrying the residual history when the
/// system does not converge, and propagates the product's errors and
/// cancellation.
pub(super) fn linear(
    ctx: &Ctx,
    apply: &mut dyn FnMut(&[f64]) -> Result<Vec<f64>>,
    project: &dyn Fn(&mut [f64]),
    diagonal: &[f64],
    rhs: &[f64],
    settings: &LinearSettings,
) -> Result<LinearSolution> {
    let mut space = Subspace {
        apply,
        basis: Vec::new(),
        images: Vec::new(),
        projected: Vec::new(),
        products: 0,
    };
    let preconditioned = |residual: &[f64]| -> Vec<f64> {
        let mut out: Vec<f64> = residual
            .iter()
            .zip(diagonal)
            .map(|(r, d)| {
                let d = if d.abs() < DENOMINATOR_FLOOR {
                    DENOMINATOR_FLOOR.copysign(*d)
                } else {
                    *d
                };
                r / d
            })
            .collect();
        project(&mut out);
        out
    };
    let mut history = Vec::new();
    // The solution is `settled + correction`: `settled` from before the
    // last restart, `correction` from the current subspace, which solves
    // A·correction = start with `start` the residual at that restart.
    let mut settled = vec![0.0; rhs.len()];
    let mut correction = vec![0.0; rhs.len()];
    let mut start: Vec<f64> = rhs.to_vec();
    let mut residual: Vec<f64> = rhs.to_vec();
    for iteration in 0..=settings.max_iterations {
        ctx.check_cancelled()?;
        let size = norm(&residual);
        history.push(size);
        ctx.progress(Some(u64::from(iteration)), Some(size), None);
        if size <= settings.residual_tolerance {
            for (x, c) in settled.iter_mut().zip(&correction) {
                *x += c;
            }
            return Ok(LinearSolution {
                vector: settled,
                history,
            });
        }
        if !size.is_finite() || iteration == settings.max_iterations {
            break;
        }
        if space.len() >= settings.max_subspace.max(1) {
            for (x, c) in settled.iter_mut().zip(&correction) {
                *x += c;
            }
            correction.fill(0.0);
            start.clone_from(&residual);
            space.basis.clear();
            space.images.clear();
        }
        if !space.push(preconditioned(&residual))? {
            break;
        }
        // (Wᵀ A W) y = Wᵀ start, then the correction W y and the residual
        // start − A W y.
        let m = space.len();
        let mut matrix = space.projected.clone();
        let mut small: Vec<f64> = space.basis.iter().map(|w| dot(w, &start)).collect();
        let Some(y) = solve_dense(&mut matrix, &mut small, m) else {
            break;
        };
        correction = combination(&space.basis, &y);
        let image = combination(&space.images, &y);
        residual = start.iter().zip(&image).map(|(b, a)| b - a).collect();
    }
    let mut text = String::new();
    for value in &history {
        // Writing to a String cannot fail.
        let _ = write!(text, " {value:.3e}");
    }
    Err(QError::Numeric {
        operation: "eom/linear".into(),
        message: format!(
            "the linear equations did not converge to a residual of {:e} in {} iterations at \
             {}; residual norms:{text}",
            settings.residual_tolerance,
            settings.max_iterations,
            ctx.scope()
        ),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A diagonally dominant non-symmetric matrix with a known spectrum
    /// order: diagonal `1, 2, 3, …` plus a small unstructured part.
    fn matrix(n: usize, coupling: f64) -> Vec<f64> {
        let mut a = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                a[i * n + j] = coupling * ((1.3 * i as f64 + 0.7 * j as f64 + 0.2).sin());
            }
            a[i * n + i] += 1.0 + i as f64;
        }
        a
    }

    fn times(a: &[f64], n: usize, x: &[f64]) -> Vec<f64> {
        (0..n)
            .map(|i| (0..n).map(|j| a[i * n + j] * x[j]).sum())
            .collect()
    }

    fn unit(n: usize, k: usize) -> Vec<f64> {
        let mut e = vec![0.0; n];
        e[k] = 1.0;
        e
    }

    fn settings(roots: usize) -> Settings {
        Settings {
            roots,
            residual_tolerance: 1e-9,
            energy_tolerance: 1e-11,
            max_iterations: 60,
            max_subspace: 16,
        }
    }

    #[test]
    fn the_lowest_roots_agree_with_the_dense_solver_and_survive_a_collapse() {
        let ctx = Ctx::new();
        let n = 60;
        let a = matrix(n, 0.15);
        let diagonal: Vec<f64> = (0..n).map(|i| a[i * n + i]).collect();
        let dense = schur::eigen(&a, n).expect("dense");
        let roots = 4;
        let mut apply = |x: &[f64]| Ok(times(&a, n, x));
        let solution = eigenpairs(
            &ctx,
            &mut apply,
            &|_| {},
            &diagonal,
            (0..roots).map(|k| unit(n, k)).collect(),
            n,
            &settings(roots),
        )
        .expect("davidson");
        for (k, value) in solution.values.iter().enumerate() {
            assert!((value - dense[k].re).abs() < 1e-10, "root {k}");
            let image = times(&a, n, &solution.vectors[k]);
            let defect: f64 = image
                .iter()
                .zip(&solution.vectors[k])
                .map(|(y, x)| (y - value * x).powi(2))
                .sum::<f64>()
                .sqrt();
            assert!(defect < 1e-9 && (solution.residuals[k] - defect).abs() < 1e-12);
            assert!((norm(&solution.vectors[k]) - 1.0).abs() < 1e-12);
        }
        // Sixteen vectors cannot hold the iteration: it collapsed at least
        // once and still converged.
        assert!(solution.products > 16);
        assert!(solution.history.iter().all(|s| s.subspace <= 16));
        let last = solution.history.last().expect("history");
        assert!(last.residuals.iter().all(|r| *r <= 1e-9));
    }

    #[test]
    fn a_subspace_that_is_the_whole_space_is_exact_at_once() {
        let ctx = Ctx::new();
        let n = 7;
        let a = matrix(n, 0.3);
        let diagonal: Vec<f64> = (0..n).map(|i| a[i * n + i]).collect();
        let dense = schur::eigen(&a, n).expect("dense");
        let mut apply = |x: &[f64]| Ok(times(&a, n, x));
        let mut all = settings(n);
        all.max_subspace = n;
        let solution = eigenpairs(
            &ctx,
            &mut apply,
            &|_| {},
            &diagonal,
            (0..n).map(|k| unit(n, k)).collect(),
            n,
            &all,
        )
        .expect("davidson");
        assert_eq!((solution.history.len(), solution.products), (1, n));
        for (value, exact) in solution.values.iter().zip(&dense) {
            assert!((value - exact.re).abs() < 1e-12);
        }
    }

    #[test]
    fn a_complex_pair_among_the_roots_is_an_error_that_names_it() {
        let ctx = Ctx::new();
        // Block diagonal: a rotation-like block with eigenvalues 1 ± 0.5i
        // below a real spectrum starting at 3.
        let n = 6;
        let mut a = vec![0.0; n * n];
        a[0] = 1.0;
        a[1] = -0.5;
        a[n] = 0.5;
        a[n + 1] = 1.0;
        for i in 2..n {
            a[i * n + i] = 1.0 + i as f64;
        }
        let diagonal: Vec<f64> = (0..n).map(|i| a[i * n + i]).collect();
        let mut apply = |x: &[f64]| Ok(times(&a, n, x));
        let error = eigenpairs(
            &ctx,
            &mut apply,
            &|_| {},
            &diagonal,
            vec![unit(n, 0), unit(n, 1), unit(n, 2)],
            n,
            &settings(2),
        )
        .expect_err("complex");
        let QError::Numeric { message, .. } = &error else {
            panic!("expected NUMERIC, got {error:?}");
        };
        assert!(message.contains("complex pair") && message.contains("1.0000000000 ± 5.000e-1i"));
    }

    #[test]
    fn too_few_iterations_is_an_error_carrying_every_step() {
        let ctx = Ctx::new();
        let n = 40;
        let a = matrix(n, 0.4);
        let diagonal: Vec<f64> = (0..n).map(|i| a[i * n + i]).collect();
        let mut apply = |x: &[f64]| Ok(times(&a, n, x));
        let mut short = settings(2);
        short.max_iterations = 2;
        let error = eigenpairs(
            &ctx,
            &mut apply,
            &|_| {},
            &diagonal,
            vec![unit(n, 0), unit(n, 1)],
            n,
            &short,
        )
        .expect_err("unconverged");
        let QError::Numeric { message, .. } = &error else {
            panic!("expected NUMERIC, got {error:?}");
        };
        assert!(message.contains("did not converge 2 roots in 2 iterations"));
        assert!(
            message.contains("[0 n=2 ") && message.contains("[1 n=4 ") && message.contains("[2 n=")
        );

        let mut one = |x: &[f64]| Ok(times(&a, n, x));
        assert_eq!(
            eigenpairs(
                &ctx,
                &mut one,
                &|_| {},
                &diagonal,
                vec![unit(n, 0)],
                n,
                &short
            )
            .expect_err("too few guesses")
            .code(),
            "INTERNAL"
        );
    }

    #[test]
    fn the_linear_solver_solves_and_reports_when_it_cannot() {
        let ctx = Ctx::new();
        let n = 50;
        let a = matrix(n, 0.2);
        let diagonal: Vec<f64> = (0..n).map(|i| a[i * n + i]).collect();
        let rhs: Vec<f64> = (0..n).map(|i| (0.9 * i as f64).cos()).collect();
        let mut apply = |x: &[f64]| Ok(times(&a, n, x));
        let solved = linear(
            &ctx,
            &mut apply,
            &|_| {},
            &diagonal,
            &rhs,
            &LinearSettings {
                residual_tolerance: 1e-10,
                max_iterations: 40,
                max_subspace: 40,
            },
        )
        .expect("linear");
        let image = times(&a, n, &solved.vector);
        let defect: f64 = image
            .iter()
            .zip(&rhs)
            .map(|(y, b)| (y - b).powi(2))
            .sum::<f64>()
            .sqrt();
        assert!(defect < 1e-10);
        assert!(solved.history.len() > 2 && solved.history[0] > 1.0);

        // Restarted every four vectors it needs more iterations and reaches
        // the same solution.
        let mut restarted = |x: &[f64]| Ok(times(&a, n, x));
        let again = linear(
            &ctx,
            &mut restarted,
            &|_| {},
            &diagonal,
            &rhs,
            &LinearSettings {
                residual_tolerance: 1e-10,
                max_iterations: 200,
                max_subspace: 4,
            },
        )
        .expect("restarted");
        assert!(again.history.len() > solved.history.len());
        for (x, y) in again.vector.iter().zip(&solved.vector) {
            assert!((x - y).abs() < 1e-9);
        }

        let mut again = |x: &[f64]| Ok(times(&a, n, x));
        let error = linear(
            &ctx,
            &mut again,
            &|_| {},
            &diagonal,
            &rhs,
            &LinearSettings {
                residual_tolerance: 1e-10,
                max_iterations: 2,
                max_subspace: 40,
            },
        )
        .expect_err("unconverged");
        assert_eq!(error.code(), "NUMERIC");
    }

    #[test]
    fn cancellation_is_seen_between_iterations() {
        let ctx = Ctx::new();
        ctx.cancel_token().cancel();
        let mut apply = |x: &[f64]| Ok(x.to_vec());
        let error = eigenpairs(
            &ctx,
            &mut apply,
            &|_| {},
            &[1.0, 2.0],
            vec![unit(2, 0)],
            2,
            &settings(1),
        )
        .expect_err("cancelled");
        assert_eq!(error.code(), "CANCELLED");
    }
}
