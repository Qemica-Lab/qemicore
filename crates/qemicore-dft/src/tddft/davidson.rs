//! Block Davidson solvers for the two excitation eigenproblems.
//!
//! Two solvers over one subspace type:
//!
//! - `symmetric`: the lowest eigenpairs of a symmetric operator. Used for
//!   the Tamm–Dancoff matrix `A` and for the Hermitian form
//!   `(A−B)^{1/2}(A+B)(A−B)^{1/2}` of a pure functional, whose eigenvalues are
//!   `ω²`.
//! - `paired`: the lowest roots of `(A−B)(A+B) R = ω² R` for two symmetric
//!   operators that are both applied to one shared basis, after Stratmann,
//!   Scuseria and Frisch. The projected problem is solved in its Hermitian
//!   form `M̃^{1/2} K̃ M̃^{1/2}` inside the subspace, where the square root is a
//!   small dense matrix, and each root contributes a right (`X+Y`) and a left
//!   (`X−Y`) correction.
//!
//! # What a solve guarantees
//!
//! Both follow the requested roots and a few guards above them, start from
//! unit vectors on the softest orbital-energy differences with a degenerate
//! shell completed, and extend the subspace by diagonally preconditioned
//! residuals. A subspace that reaches the whole space is exact: the result is
//! then the matrix's own spectrum and [`super::Excitations::exhaustive`] says so.
//! Otherwise a converged root is an eigenpair to its residual, but a root no
//! starting vector spanned, lying behind every guard, is not found — the
//! limitation every Davidson solve has, stated and not hidden.
//!
//! A solve that does not converge is an error carrying its history. Nothing
//! here is parallel: the operators are, and their determinism is theirs.
//!
//! The operators are applied to every vector that has no image yet in one
//! call — the starting vectors, then each iteration's corrections — so an
//! operator that contracts a batch of vectors for less than as many single
//! ones gets the batch. Every Rayleigh–Ritz step reports itself as a progress
//! event: the iteration, and the largest residual of the requested roots.

use std::fmt::Write as _;

use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_tensor::{dense::Matrix, linalg};

/// Norm below which a normalized candidate, orthogonalized against the
/// subspace, is taken to lie inside it.
const INDEPENDENCE: f64 = 1e-8;

/// Relative spacing of diagonal entries taken as one degenerate shell when the
/// starting vectors are chosen: a shell is seeded whole or not at all.
const SHELL: f64 = 1e-4;

/// Smallest magnitude of a preconditioner denominator, in Hartree.
const DENOMINATOR_FLOOR: f64 = 1e-6;

/// One iteration of a solve.
#[derive(Debug, Clone, PartialEq)]
pub struct Step {
    /// Iteration number, from one.
    pub iteration: u32,
    /// Subspace dimension at this Rayleigh–Ritz step.
    pub subspace: usize,
    /// Excitation energies of the followed roots, in Hartree.
    pub energies: Vec<f64>,
    /// Their residual norms, in Hartree.
    pub residuals: Vec<f64>,
}

/// How far a solve goes.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Controls {
    /// Roots that must meet `tolerance`.
    pub roots: usize,
    /// Roots followed: the requested ones and the guards.
    pub followed: usize,
    /// Residual norm for the requested roots, in Hartree.
    pub tolerance: f64,
    /// Residual norm for the guards, in Hartree.
    pub guard_tolerance: f64,
    /// Iterations allowed.
    pub max_iterations: u32,
    /// Largest subspace; equal to the dimension for an exhaustive solve.
    pub capacity: usize,
}

/// What a solve returns besides its roots.
#[derive(Debug, Clone, Default)]
pub(crate) struct Outcome {
    /// Every Rayleigh–Ritz step.
    pub history: Vec<Step>,
    /// Operator applications.
    pub products: usize,
    /// Subspace collapses.
    pub restarts: usize,
    /// Whether the subspace spanned the whole space.
    pub exhaustive: bool,
}

/// The lowest eigenpairs of a symmetric operator.
#[derive(Debug, Clone)]
pub(crate) struct Symmetric {
    /// Eigenvalues, ascending.
    pub values: Vec<f64>,
    /// Unit eigenvectors.
    pub vectors: Vec<Vec<f64>>,
    /// Reported residuals, as [`Step::residuals`].
    pub residuals: Vec<f64>,
    /// The solve's record.
    pub outcome: Outcome,
}

/// The lowest roots of the paired problem.
#[derive(Debug, Clone)]
pub(crate) struct Paired {
    /// Excitation energies `ω`, ascending.
    pub energies: Vec<f64>,
    /// Right vectors `X + Y`.
    pub right: Vec<Vec<f64>>,
    /// Left vectors `X − Y`, with `⟨X−Y|X+Y⟩ = 1`.
    pub left: Vec<Vec<f64>>,
    /// The larger of the two residual norms of each root.
    pub residuals: Vec<f64>,
    /// The solve's record.
    pub outcome: Outcome,
}

/// A subspace in which a problem is not positive definite: the reference is
/// unstable, and the value is a certificate of it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Breach {
    /// `A − B` has this non-positive Rayleigh quotient in the subspace.
    Minus(f64),
    /// `(A−B)(A+B)` has this non-positive `ω²` in the subspace, which requires
    /// `A + B` to have a non-positive Rayleigh quotient there.
    Plus(f64),
}

/// How a symmetric operator's eigenvalue reads as an excitation energy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Reading {
    /// The eigenvalue is `ω`; the residual norm is reported as it is.
    Energy,
    /// The eigenvalue is `ω²`. The energy is its root and the residual is
    /// divided by `2ω`, its first-order equivalent in energy.
    Squared,
}

impl Reading {
    fn energy(self, value: f64) -> f64 {
        match self {
            Self::Energy => value,
            Self::Squared => value.max(0.0).sqrt(),
        }
    }

    fn residual(self, value: f64, norm: f64) -> f64 {
        match self {
            Self::Energy => norm,
            Self::Squared => {
                let omega = value.max(0.0).sqrt();
                if omega > 0.0 {
                    norm / (2.0 * omega)
                } else {
                    norm
                }
            }
        }
    }
}

/// The operators of a solve applied to a batch of vectors: one list of
/// images per operator, each in the batch's order.
type Apply<'a> = dyn FnMut(&[Vec<f64>]) -> Result<Vec<Vec<Vec<f64>>>> + 'a;

/// One operator's batch application from its single-vector one.
#[cfg(test)]
fn each(
    mut apply: impl FnMut(&[f64]) -> Vec<f64>,
) -> impl FnMut(&[Vec<f64>]) -> Result<Vec<Vec<Vec<f64>>>> {
    move |vectors| Ok(vec![vectors.iter().map(|v| apply(v)).collect()])
}

pub(crate) fn dot(a: &[f64], b: &[f64]) -> f64 {
    let mut total = 0.0;
    for (x, y) in a.iter().zip(b) {
        total += x * y;
    }
    total
}

fn norm(v: &[f64]) -> f64 {
    dot(v, v).sqrt()
}

fn add_scaled(target: &mut [f64], factor: f64, source: &[f64]) {
    for (t, s) in target.iter_mut().zip(source) {
        *t += factor * s;
    }
}

fn combine(vectors: &[Vec<f64>], coefficients: &[f64], dimension: usize) -> Vec<f64> {
    let mut out = vec![0.0; dimension];
    for (vector, &c) in vectors.iter().zip(coefficients) {
        add_scaled(&mut out, c, vector);
    }
    out
}

fn numeric(message: impl Into<String>) -> QError {
    QError::Numeric {
        operation: "tddft/davidson".into(),
        message: message.into(),
    }
}

/// Normalize `v` and remove its components along an orthonormal `basis`.
/// `None` when nothing independent of the basis is left.
fn orthonormalize(mut v: Vec<f64>, basis: &[Vec<f64>]) -> Option<Vec<f64>> {
    let initial = norm(&v);
    if !initial.is_finite() || initial <= 0.0 {
        return None;
    }
    for x in &mut v {
        *x /= initial;
    }
    // Twice is enough for a normalized vector; a third sweep follows the
    // rescaling of a small remainder, which amplifies what the first two left.
    for sweep in 0..3 {
        for b in basis {
            let overlap = dot(b, &v);
            add_scaled(&mut v, -overlap, b);
        }
        if sweep >= 1 {
            let remaining = norm(&v);
            if !remaining.is_finite() || remaining < INDEPENDENCE {
                return None;
            }
            for x in &mut v {
                *x /= remaining;
            }
        }
    }
    Some(v)
}

/// An orthonormal basis, the images of its vectors under each operator, and
/// the symmetrized projections of the operators onto it.
struct Subspace {
    dimension: usize,
    basis: Vec<Vec<f64>>,
    images: Vec<Vec<Vec<f64>>>,
    /// Lower triangles: `projected[operator][i][j]` for `j <= i`.
    projected: Vec<Vec<Vec<f64>>>,
    products: usize,
}

impl Subspace {
    fn new(dimension: usize, operators: usize, basis: Vec<Vec<f64>>) -> Self {
        Self {
            dimension,
            basis,
            images: vec![Vec::new(); operators],
            projected: vec![Vec::new(); operators],
            products: 0,
        }
    }

    fn len(&self) -> usize {
        self.basis.len()
    }

    /// Apply every operator to every basis vector that has no image yet, all
    /// of them in one call.
    fn apply_pending(&mut self, ctx: &Ctx, apply: &mut Apply<'_>) -> Result<()> {
        let first = self.images[0].len();
        if first == self.basis.len() {
            return Ok(());
        }
        ctx.check_cancelled()?;
        let pending = self.basis.len() - first;
        let images = apply(&self.basis[first..])?;
        let well_formed = images.len() == self.images.len()
            && images.iter().all(|list| {
                list.len() == pending
                    && list.iter().all(|image| {
                        image.len() == self.dimension && image.iter().all(|v| v.is_finite())
                    })
            });
        if !well_formed {
            return Err(numeric(
                "the operator returned a malformed or nonfinite vector",
            ));
        }
        for (which, list) in images.into_iter().enumerate() {
            self.images[which].extend(list);
            self.products += pending;
        }
        for index in first..self.basis.len() {
            for which in 0..self.images.len() {
                let row: Vec<f64> = (0..=index)
                    .map(|other| {
                        0.5 * (dot(&self.basis[other], &self.images[which][index])
                            + dot(&self.basis[index], &self.images[which][other]))
                    })
                    .collect();
                self.projected[which].push(row);
            }
        }
        Ok(())
    }

    fn matrix(&self, which: usize) -> Matrix<f64> {
        let m = self.len();
        let mut out = Matrix::zeros(m, m);
        for (i, row) in self.projected[which].iter().enumerate() {
            for (j, &value) in row.iter().enumerate() {
                out.set(i, j, value);
                out.set(j, i, value);
            }
        }
        out
    }

    fn vector(&self, coefficients: &[f64]) -> Vec<f64> {
        combine(&self.basis, coefficients, self.dimension)
    }

    fn image(&self, which: usize, coefficients: &[f64]) -> Vec<f64> {
        combine(&self.images[which], coefficients, self.dimension)
    }

    /// Replace the basis by orthonormal combinations of itself. The images are
    /// recombined, not recomputed.
    fn collapse(&mut self, coefficients: &[Vec<f64>]) {
        let m = self.len();
        let basis: Vec<Vec<f64>> = coefficients.iter().map(|c| self.vector(c)).collect();
        for which in 0..self.images.len() {
            let old = self.matrix(which);
            let images: Vec<Vec<f64>> = coefficients.iter().map(|c| self.image(which, c)).collect();
            let projected: Vec<Vec<f64>> = (0..coefficients.len())
                .map(|i| {
                    (0..=i)
                        .map(|j| {
                            let mut total = 0.0;
                            for p in 0..m {
                                for q in 0..m {
                                    total +=
                                        coefficients[i][p] * old.get(p, q) * coefficients[j][q];
                                }
                            }
                            total
                        })
                        .collect()
                })
                .collect();
            self.images[which] = images;
            self.projected[which] = projected;
        }
        self.basis = basis;
    }

    /// Add what `candidate` holds outside the subspace; false when nothing.
    fn push(&mut self, candidate: Vec<f64>) -> bool {
        if self.len() >= self.dimension {
            return false;
        }
        match orthonormalize(candidate, &self.basis) {
            Some(v) => {
                self.basis.push(v);
                true
            }
            None => false,
        }
    }
}

/// Unit vectors on the softest coordinates of `diagonal`, softest first, with
/// index order breaking ties so the choice is a function of the input alone.
fn starting_vectors(diagonal: &[f64], controls: Controls) -> Vec<Vec<f64>> {
    let dimension = diagonal.len();
    let mut order: Vec<usize> = (0..dimension).collect();
    order.sort_by(|&a, &b| diagonal[a].total_cmp(&diagonal[b]).then(a.cmp(&b)));
    let mut count = if controls.capacity >= dimension {
        dimension
    } else {
        (2 * controls.followed)
            .max(controls.followed + 8)
            .min(controls.capacity)
    };
    // Complete a degenerate shell, while the subspace has room for it.
    while count < dimension && count < controls.capacity {
        let last = diagonal[order[count - 1]];
        if (diagonal[order[count]] - last).abs() > SHELL * last.abs().max(1.0) {
            break;
        }
        count += 1;
    }
    order[..count]
        .iter()
        .map(|&index| {
            let mut v = vec![0.0; dimension];
            v[index] = 1.0;
            v
        })
        .collect()
}

fn check_controls(dimension: usize, controls: Controls) -> Result<()> {
    if dimension == 0
        || controls.roots == 0
        || controls.roots > controls.followed
        || controls.followed > dimension
        || controls.capacity > dimension
        || controls.capacity < controls.followed
        || (controls.capacity < dimension && controls.capacity < 4 * controls.followed)
        || controls.max_iterations == 0
        || !controls.tolerance.is_finite()
        || controls.tolerance <= 0.0
        || !controls.guard_tolerance.is_finite()
    {
        return Err(QError::InvalidInput {
            field: "tddft.davidson".into(),
            message: "inconsistent solver controls".into(),
        });
    }
    Ok(())
}

/// The diagonal correction `r / (θ − d)`, with small denominators floored.
fn correction(residual: &[f64], value: f64, diagonal: &[f64]) -> Vec<f64> {
    residual
        .iter()
        .zip(diagonal)
        .map(|(r, d)| {
            let denominator = value - d;
            let floored = if denominator.abs() < DENOMINATOR_FLOOR {
                DENOMINATOR_FLOOR.copysign(if denominator == 0.0 {
                    -1.0
                } else {
                    denominator
                })
            } else {
                denominator
            };
            r / floored
        })
        .collect()
}

fn resolved(controls: Controls, root: usize, residual: f64) -> bool {
    let limit = if root < controls.roots {
        controls.tolerance
    } else {
        controls.tolerance.max(controls.guard_tolerance)
    };
    residual <= limit
}

/// One Rayleigh–Ritz step as a progress event: the iteration and the largest
/// residual of the requested roots that the step has, in Hartree.
fn report(ctx: &Ctx, controls: Controls, iteration: u32, residuals: &[f64]) {
    let worst = residuals
        .iter()
        .take(controls.roots)
        .fold(0.0_f64, |a, &b| a.max(b));
    ctx.progress(Some(u64::from(iteration)), Some(worst), None);
}

fn not_converged(ctx: &Ctx, what: &str, controls: Controls, history: &[Step], why: &str) -> QError {
    let mut message = format!(
        "the {what} Davidson solve {why} for {} roots at a residual tolerance of {:e} Eh \
         ({} iterations allowed) at {}; iteration, subspace, largest residual of the \
         requested roots:",
        controls.roots,
        controls.tolerance,
        controls.max_iterations,
        ctx.scope()
    );
    for step in history {
        let worst = step
            .residuals
            .iter()
            .take(controls.roots)
            .fold(0.0_f64, |a, &b| a.max(b));
        // Writing to a String cannot fail.
        let _ = write!(
            message,
            " [{} {} {:.3e}]",
            step.iteration, step.subspace, worst
        );
    }
    numeric(message)
}

/// The `followed` lowest eigenpairs of a symmetric operator.
///
/// `diagonal` is the preconditioner and decides the starting vectors. With a
/// `floor`, the solve stops as soon as its lowest Ritz value is at or below
/// it and returns that value as the error arm: a Ritz value is never below
/// the lowest eigenvalue, so this is a certificate and not a guess.
///
/// # Errors
/// Refuses inconsistent controls; propagates operator failures and
/// cancellation, which is checked before every product; returns
/// [`QError::Numeric`] with the history when the iterations run out or no
/// independent correction is left.
pub(crate) fn symmetric(
    ctx: &Ctx,
    diagonal: &[f64],
    controls: Controls,
    reading: Reading,
    floor: Option<f64>,
    apply: &mut Apply<'_>,
) -> Result<std::result::Result<Symmetric, f64>> {
    let dimension = diagonal.len();
    check_controls(dimension, controls)?;
    let mut space = Subspace::new(dimension, 1, starting_vectors(diagonal, controls));
    let mut outcome = Outcome::default();
    for iteration in 1..=controls.max_iterations {
        ctx.check_cancelled()?;
        space.apply_pending(ctx, apply)?;
        let (values, rotation) = linalg::eigh(ctx, &space.matrix(0))?;
        let count = controls.followed.min(space.len());
        let coefficients: Vec<Vec<f64>> = (0..count).map(|k| rotation.column(k).to_vec()).collect();
        let vectors: Vec<Vec<f64>> = coefficients.iter().map(|c| space.vector(c)).collect();
        let raw: Vec<Vec<f64>> = (0..count)
            .map(|k| {
                let mut r = space.image(0, &coefficients[k]);
                add_scaled(&mut r, -values[k], &vectors[k]);
                r
            })
            .collect();
        let residuals: Vec<f64> = (0..count)
            .map(|k| reading.residual(values[k], norm(&raw[k])))
            .collect();
        outcome.exhaustive = space.len() == dimension;
        outcome.products = space.products;
        outcome.history.push(Step {
            iteration,
            subspace: space.len(),
            energies: values[..count].iter().map(|&v| reading.energy(v)).collect(),
            residuals: residuals.clone(),
        });
        report(ctx, controls, iteration, &residuals);
        if let Some(floor) = floor
            && values[0] <= floor
        {
            return Ok(Err(values[0]));
        }
        let done = |k: usize| outcome.exhaustive || resolved(controls, k, residuals[k]);
        if count == controls.followed && (0..count).all(done) {
            let keep = controls.roots;
            return Ok(Ok(Symmetric {
                values: values[..keep].to_vec(),
                vectors: vectors[..keep].to_vec(),
                residuals: residuals[..keep].to_vec(),
                outcome,
            }));
        }
        let additions: Vec<Vec<f64>> = (0..count)
            .filter(|&k| !done(k))
            .map(|k| correction(&raw[k], values[k], diagonal))
            .collect();
        if space.len() + additions.len() > controls.capacity {
            space.collapse(&coefficients);
            outcome.restarts += 1;
        }
        let mut grown = false;
        for addition in additions {
            grown |= space.push(addition);
        }
        if !grown {
            return Err(not_converged(
                ctx,
                "symmetric",
                controls,
                &outcome.history,
                "ran out of independent corrections",
            ));
        }
    }
    Err(not_converged(
        ctx,
        "symmetric",
        controls,
        &outcome.history,
        "did not converge",
    ))
}

/// `U diag(w^p) Uᵀ` for a symmetric matrix with eigenvalues `w` and
/// eigenvectors `U`.
pub(crate) fn spectral_power(
    weights: &[f64],
    frame: &Matrix<f64>,
    exponent: f64,
) -> Result<Matrix<f64>> {
    let n = frame.rows();
    let mut scaled = Matrix::zeros(n, n);
    for (j, weight) in weights.iter().enumerate() {
        let factor = weight.powf(exponent);
        for i in 0..n {
            scaled.set(i, j, frame.get(i, j) * factor);
        }
    }
    scaled.matmul(&frame.transpose())
}

/// `½(M + Mᵀ)`.
pub(crate) fn symmetric_part(matrix: &Matrix<f64>) -> Matrix<f64> {
    let n = matrix.rows();
    let mut out = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            out.set(i, j, 0.5 * (matrix.get(i, j) + matrix.get(j, i)));
        }
    }
    out
}

/// The paired problem inside a subspace.
struct Reduced {
    energies: Vec<f64>,
    right: Vec<Vec<f64>>,
    left: Vec<Vec<f64>>,
}

/// Solve `M̃ K̃ R̃ = ω² R̃` for symmetric `M̃` (`A−B`) and `K̃` (`A+B`) through
/// the Hermitian form `M̃^{1/2} K̃ M̃^{1/2} T = ω² T`, with
/// `R̃ = M̃^{1/2} T / √ω` and `L̃ = M̃^{-1/2} T √ω`, so that `L̃ᵀ R̃ = 1`,
/// `K̃ R̃ = ω L̃` and `M̃ L̃ = ω R̃`.
fn reduce(
    ctx: &Ctx,
    minus: &Matrix<f64>,
    plus: &Matrix<f64>,
    count: usize,
) -> Result<std::result::Result<Reduced, Breach>> {
    let m = minus.rows();
    let (weights, frame) = linalg::eigh(ctx, minus)?;
    if weights[0] <= 0.0 || !weights[0].is_finite() {
        return Ok(Err(Breach::Minus(weights[0])));
    }
    let half = spectral_power(&weights, &frame, 0.5)?;
    let inverse_half = spectral_power(&weights, &frame, -0.5)?;
    let (squares, modes) = linalg::eigh(ctx, &symmetric_part(&half.matmul(plus)?.matmul(&half)?))?;
    if squares[0] <= 0.0 || !squares[0].is_finite() {
        return Ok(Err(Breach::Plus(squares[0])));
    }
    let mut reduced = Reduced {
        energies: Vec::with_capacity(count),
        right: Vec::with_capacity(count),
        left: Vec::with_capacity(count),
    };
    for (k, square) in squares.iter().enumerate().take(count) {
        let omega = square.sqrt();
        let mode = modes.column(k);
        let apply = |matrix: &Matrix<f64>, factor: f64| -> Vec<f64> {
            (0..m)
                .map(|i| {
                    let mut total = 0.0;
                    for (j, &t) in mode.iter().enumerate() {
                        total += matrix.get(i, j) * t;
                    }
                    total * factor
                })
                .collect()
        };
        reduced.energies.push(omega);
        reduced.right.push(apply(&half, 1.0 / omega.sqrt()));
        reduced.left.push(apply(&inverse_half, omega.sqrt()));
    }
    Ok(Ok(reduced))
}

/// Orthonormal combinations spanning the given coefficient vectors.
fn orthonormal_span(candidates: Vec<Vec<f64>>) -> Vec<Vec<f64>> {
    let mut kept: Vec<Vec<f64>> = Vec::new();
    for candidate in candidates {
        if let Some(v) = orthonormalize(candidate, &kept) {
            kept.push(v);
        }
    }
    kept
}

/// The `followed` lowest roots of `(A−B)(A+B) R = ω² R`.
///
/// `apply` returns the images under `A + B` and then under `A − B`; both act
/// on one shared orthonormal basis. A root is converged when both `(A+B)R − ωL` and
/// `(A−B)L − ωR` are below tolerance. The error arm is a certificate that one
/// of the two operators is not positive definite: the reference is unstable.
///
/// # Errors
/// As [`symmetric`].
pub(crate) fn paired(
    ctx: &Ctx,
    differences: &[f64],
    controls: Controls,
    apply: &mut Apply<'_>,
) -> Result<std::result::Result<Paired, Breach>> {
    let dimension = differences.len();
    check_controls(dimension, controls)?;
    let mut space = Subspace::new(dimension, 2, starting_vectors(differences, controls));
    let mut outcome = Outcome::default();
    for iteration in 1..=controls.max_iterations {
        ctx.check_cancelled()?;
        space.apply_pending(ctx, apply)?;
        let count = controls.followed.min(space.len());
        let reduced = match reduce(ctx, &space.matrix(1), &space.matrix(0), count)? {
            Ok(reduced) => reduced,
            Err(breach) => return Ok(Err(breach)),
        };
        let right: Vec<Vec<f64>> = reduced.right.iter().map(|c| space.vector(c)).collect();
        let left: Vec<Vec<f64>> = reduced.left.iter().map(|c| space.vector(c)).collect();
        let mut raw_right = Vec::with_capacity(count);
        let mut raw_left = Vec::with_capacity(count);
        let mut residuals = Vec::with_capacity(count);
        for k in 0..count {
            let omega = reduced.energies[k];
            let mut w_right = space.image(0, &reduced.right[k]);
            add_scaled(&mut w_right, -omega, &left[k]);
            let mut w_left = space.image(1, &reduced.left[k]);
            add_scaled(&mut w_left, -omega, &right[k]);
            residuals.push(norm(&w_right).max(norm(&w_left)));
            raw_right.push(w_right);
            raw_left.push(w_left);
        }
        outcome.exhaustive = space.len() == dimension;
        outcome.products = space.products;
        outcome.history.push(Step {
            iteration,
            subspace: space.len(),
            energies: reduced.energies.clone(),
            residuals: residuals.clone(),
        });
        report(ctx, controls, iteration, &residuals);
        let done = |k: usize| outcome.exhaustive || resolved(controls, k, residuals[k]);
        if count == controls.followed && (0..count).all(done) {
            let keep = controls.roots;
            return Ok(Ok(Paired {
                energies: reduced.energies[..keep].to_vec(),
                right: right[..keep].to_vec(),
                left: left[..keep].to_vec(),
                residuals: residuals[..keep].to_vec(),
                outcome,
            }));
        }
        let mut additions = Vec::new();
        for k in (0..count).filter(|&k| !done(k)) {
            // A side that already meets the root's limit adds nothing useful.
            for raw in [&raw_right[k], &raw_left[k]] {
                if !resolved(controls, k, norm(raw)) {
                    additions.push(correction(raw, reduced.energies[k], differences));
                }
            }
        }
        if space.len() + additions.len() > controls.capacity {
            let kept: Vec<Vec<f64>> = reduced
                .right
                .iter()
                .zip(&reduced.left)
                .flat_map(|(r, l)| [r.clone(), l.clone()])
                .collect();
            space.collapse(&orthonormal_span(kept));
            outcome.restarts += 1;
        }
        let mut grown = false;
        for addition in additions {
            grown |= space.push(addition);
        }
        if !grown {
            return Err(not_converged(
                ctx,
                "paired",
                controls,
                &outcome.history,
                "ran out of independent corrections",
            ));
        }
    }
    Err(not_converged(
        ctx,
        "paired",
        controls,
        &outcome.history,
        "did not converge",
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn controls(roots: usize, guards: usize, dimension: usize, capacity: usize) -> Controls {
        Controls {
            roots,
            followed: (roots + guards).min(dimension),
            tolerance: 1e-10,
            guard_tolerance: 1e-3,
            max_iterations: 200,
            capacity,
        }
    }

    /// `diag(d) + c·(sub/super-diagonal)`.
    fn chain(d: &[f64], coupling: f64) -> impl Fn(&[f64]) -> Vec<f64> + '_ {
        move |x: &[f64]| {
            let n = x.len();
            (0..n)
                .map(|i| {
                    let mut y = d[i] * x[i];
                    if i > 0 {
                        y += coupling * x[i - 1];
                    }
                    if i + 1 < n {
                        y += coupling * x[i + 1];
                    }
                    y
                })
                .collect()
        }
    }

    /// `diag(d) + c·u uᵀ` has the secular equation
    /// `1 + c Σ_i u_i² / (d_i − λ) = 0`, and for `c < 0` its roots interlace
    /// the diagonal from below: `λ_1 < d_1 < λ_2 < d_2 < …`. Both are checked
    /// without ever diagonalizing anything.
    #[test]
    fn the_symmetric_solve_satisfies_a_secular_equation() {
        let n = 150;
        let d: Vec<f64> = (0..n).map(|i| 1.0 + 0.01 * i as f64).collect();
        let u: Vec<f64> = (0..n).map(|i| (1.0 + (i % 7) as f64) / 40.0).collect();
        let c = -0.5;
        let operator = |x: &[f64]| -> Vec<f64> {
            let overlap = dot(&u, x);
            (0..n).map(|i| d[i] * x[i] + c * overlap * u[i]).collect()
        };
        let ctx = Ctx::new();
        let solved = symmetric(
            &ctx,
            &d,
            controls(3, 2, n, 40),
            Reading::Energy,
            None,
            &mut each(|x| operator(x)),
        )
        .expect("solve")
        .expect("no floor");
        assert!(!solved.outcome.exhaustive);
        assert!(solved.outcome.history.len() > 1);
        for (k, &value) in solved.values.iter().enumerate() {
            let secular: f64 = 1.0 + c * (0..n).map(|i| u[i] * u[i] / (d[i] - value)).sum::<f64>();
            let slope: f64 = c
                * (0..n)
                    .map(|i| u[i] * u[i] / ((d[i] - value) * (d[i] - value)))
                    .sum::<f64>();
            // The Newton step to the root of the secular function.
            assert!(
                (secular / slope).abs() < 1e-10,
                "root {k} at {value}: secular {secular:e}, slope {slope:e}"
            );
            assert!(value < d[k], "root {k} at {value} is not below d[{k}]");
            if k > 0 {
                assert!(value > d[k - 1], "root {k} at {value} skipped a pole");
            }
            assert!((norm(&solved.vectors[k]) - 1.0).abs() < 1e-12);
            let mut r = operator(&solved.vectors[k]);
            add_scaled(&mut r, -value, &solved.vectors[k]);
            assert!(norm(&r) < 1e-9, "true residual {}", norm(&r));
        }
    }

    #[test]
    fn a_space_within_capacity_is_diagonalized_outright() {
        let n = 12;
        let d: Vec<f64> = (0..n).map(|i| 1.0 + 0.1 * i as f64).collect();
        let ctx = Ctx::new();
        let operator = chain(&d, 0.05);
        let solved = symmetric(
            &ctx,
            &d,
            controls(n, 0, n, n),
            Reading::Energy,
            None,
            &mut each(|x| operator(x)),
        )
        .expect("solve")
        .expect("no floor");
        assert!(solved.outcome.exhaustive);
        assert_eq!(solved.outcome.products, n);
        assert_eq!(solved.outcome.history.len(), 1);
        // The trace is basis independent.
        let trace: f64 = solved.values.iter().sum();
        assert!((trace - d.iter().sum::<f64>()).abs() < 1e-12);
    }

    #[test]
    fn a_ritz_value_below_the_floor_stops_the_symmetric_solve() {
        let n = 60;
        let mut d: Vec<f64> = (0..n).map(|i| 1.0 + 0.05 * i as f64).collect();
        d[0] = -0.2;
        let ctx = Ctx::new();
        let operator = chain(&d, 0.01);
        let breach = symmetric(
            &ctx,
            &d,
            controls(2, 2, n, 24),
            Reading::Squared,
            Some(0.0),
            &mut each(|x| operator(x)),
        )
        .expect("solve")
        .expect_err("a negative root");
        assert!(breach < -0.19, "{breach}");
    }

    /// Diagonal `M` and a chain `K`: the product's roots follow from the
    /// similar symmetric matrix `M^{1/2} K M^{1/2}`, built here explicitly.
    fn paired_reference(m: &[f64], d: &[f64], coupling: f64) -> Vec<f64> {
        let n = m.len();
        let mut hermitian = Matrix::zeros(n, n);
        for i in 0..n {
            hermitian.set(i, i, m[i] * d[i]);
            if i + 1 < n {
                let value = coupling * (m[i] * m[i + 1]).sqrt();
                hermitian.set(i, i + 1, value);
                hermitian.set(i + 1, i, value);
            }
        }
        let (squares, _) = linalg::eigh(&Ctx::new(), &hermitian).expect("eigh");
        squares.into_iter().map(f64::sqrt).collect()
    }

    #[test]
    fn the_paired_solve_matches_the_hermitian_form() {
        let n = 90;
        let m: Vec<f64> = (0..n).map(|i| 0.4 + 0.02 * i as f64).collect();
        let d: Vec<f64> = (0..n).map(|i| 0.5 + 0.02 * i as f64).collect();
        let exact = paired_reference(&m, &d, 0.04);
        let ctx = Ctx::new();
        let k_operator = chain(&d, 0.04);
        let solved = paired(&ctx, &m, controls(4, 2, n, 36), &mut |vectors: &[Vec<
            f64,
        >]| {
            Ok(vec![
                vectors.iter().map(|x| k_operator(x)).collect(),
                vectors
                    .iter()
                    .map(|x| x.iter().zip(&m).map(|(x, m)| x * m).collect())
                    .collect(),
            ])
        })
        .expect("solve")
        .expect("stable");
        assert!(!solved.outcome.exhaustive);
        for (k, &energy) in solved.energies.iter().enumerate() {
            assert!(
                (energy - exact[k]).abs() < 1e-10,
                "root {k}: {energy} vs {}",
                exact[k]
            );
            // Biorthonormal, and each a true solution of both equations.
            assert!((dot(&solved.left[k], &solved.right[k]) - 1.0).abs() < 1e-10);
            let mut r = k_operator(&solved.right[k]);
            add_scaled(&mut r, -solved.energies[k], &solved.left[k]);
            assert!(norm(&r) < 1e-9);
        }
    }

    #[test]
    fn the_paired_solve_reports_which_operator_is_indefinite() {
        let n = 30;
        let ctx = Ctx::new();
        let positive: Vec<f64> = (0..n).map(|i| 0.5 + 0.03 * i as f64).collect();
        let mut negative = positive.clone();
        negative[0] = -0.1;
        let identity_like = chain(&positive, 0.0);
        let broken = chain(&negative, 0.0);
        let plus = paired(
            &ctx,
            &positive,
            controls(2, 1, n, n),
            &mut |vectors: &[Vec<f64>]| {
                Ok(vec![
                    vectors.iter().map(|x| broken(x)).collect(),
                    vectors.iter().map(|x| identity_like(x)).collect(),
                ])
            },
        )
        .expect("solve")
        .expect_err("A + B is indefinite");
        assert!(matches!(plus, Breach::Plus(v) if v < 0.0), "{plus:?}");
        let minus = paired(
            &ctx,
            &positive,
            controls(2, 1, n, n),
            &mut |vectors: &[Vec<f64>]| {
                Ok(vec![
                    vectors.iter().map(|x| identity_like(x)).collect(),
                    vectors.iter().map(|x| broken(x)).collect(),
                ])
            },
        )
        .expect("solve")
        .expect_err("A - B is indefinite");
        assert!(matches!(minus, Breach::Minus(v) if v < 0.0), "{minus:?}");
    }

    #[test]
    fn running_out_of_iterations_is_an_error_with_the_history() {
        let n = 200;
        let d = vec![1.0; n];
        let ctx = Ctx::new();
        let operator = chain(&d, -0.45);
        let mut tight = controls(3, 2, n, 24);
        tight.max_iterations = 3;
        let error = symmetric(
            &ctx,
            &d,
            tight,
            Reading::Energy,
            None,
            &mut each(|x| operator(x)),
        )
        .expect_err("three iterations cannot converge this");
        let QError::Numeric { operation, message } = error else {
            panic!("wrong error");
        };
        assert_eq!(operation, "tddft/davidson");
        assert!(message.contains("did not converge"), "{message}");
        // One bracket per iteration: iteration, subspace, residual.
        assert_eq!(message.matches('[').count(), 3, "{message}");
        assert!(message.contains("[3 "), "{message}");
    }

    #[test]
    fn cancellation_stops_a_solve_between_batches() {
        let n = 80;
        let d = vec![1.0; n];
        let ctx = Ctx::new();
        let operator = chain(&d, -0.3);
        let mut calls = 0;
        // A clone shares the token, as a controlling thread's handle would.
        let handle = ctx.clone();
        let error = symmetric(
            &ctx,
            &d,
            controls(2, 2, n, 24),
            Reading::Energy,
            None,
            &mut each(|x| {
                calls += 1;
                if calls == 5 {
                    handle.cancel_token().cancel();
                }
                operator(x)
            }),
        )
        .expect_err("cancelled");
        assert!(matches!(error, QError::Cancelled { .. }), "{error:?}");
        // The solve asks between batches; an operator asks inside its own.
        // The first batch is the starting vectors — the degenerate diagonal
        // fills the subspace of twenty-four — and no second one is applied.
        assert_eq!(calls, 24);
    }

    #[test]
    fn inconsistent_controls_are_refused() {
        let ctx = Ctx::new();
        let d = vec![1.0; 10];
        let mut bad = controls(2, 2, 10, 10);
        bad.capacity = 5;
        let error = symmetric(
            &ctx,
            &d,
            bad,
            Reading::Energy,
            None,
            &mut each(<[f64]>::to_vec),
        )
        .expect_err("capacity below four per followed root");
        assert!(matches!(error, QError::InvalidInput { .. }));
    }

    #[test]
    fn a_collapse_recombines_images_exactly() {
        let n = 40;
        let d: Vec<f64> = (0..n).map(|i| 1.0 + 0.07 * i as f64).collect();
        let operator = chain(&d, 0.2);
        let ctx = Ctx::new();
        let basis = starting_vectors(&d, controls(2, 0, n, 8));
        let mut space = Subspace::new(n, 1, basis);
        space
            .apply_pending(&ctx, &mut each(|x| operator(x)))
            .expect("apply");
        let (_, rotation) = linalg::eigh(&ctx, &space.matrix(0)).expect("eigh");
        let kept: Vec<Vec<f64>> = (0..3).map(|k| rotation.column(k).to_vec()).collect();
        space.collapse(&kept);
        assert_eq!(space.len(), 3);
        for k in 0..3 {
            let direct = operator(&space.basis[k]);
            for (a, b) in direct.iter().zip(&space.images[0][k]) {
                assert!((a - b).abs() < 1e-13);
            }
            for j in 0..=k {
                let expected = dot(&space.basis[j], &direct);
                assert!((space.projected[0][k][j] - expected).abs() < 1e-13);
            }
        }
    }
}
