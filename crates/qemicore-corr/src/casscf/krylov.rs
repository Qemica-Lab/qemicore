//! The trust-region step on an orbital Hessian that is applied to vectors
//! and never stored.
//!
//! The stored form ([`super::orbital::Curvature`]) diagonalises the whole
//! `r × r` Hessian over the rotations once per macro-iteration and solves
//! every step in its eigenvectors. Its memory is the square of the rotation
//! count and its time the cube, which is what [`super::MAX_ROTATIONS`]
//! bounds. Here the Hessian enters only through products `H·x`
//! ([`super::orbital::hessian_product_with`]) and its diagonal, and the same
//! trust-region subproblem is solved over a subspace that grows until the
//! answer is the full-space one to a stated residual.
//!
//! # The subspace
//!
//! An orthonormal basis `V` of at most [`MAX_SUBSPACE`] vectors and their
//! images `W = H·V`. The Hessian projected on it, `T = ½(VᵀW + WᵀV)`, is
//! small and is handed to the stored form's own solver, so the step inside
//! the subspace is chosen by exactly the rules of the stored method: the
//! Newton step when `T` is positive beyond the floor and the step fits,
//! otherwise the level shift that puts it on the sphere, completed along the
//! lowest eigenvector in the saddle case.
//!
//! 1. **The lowest eigenvalue** (Davidson). The basis starts from the
//!    normalised gradient, a fixed pseudo-random vector — so that no
//!    eigenvector, whatever symmetry it has, is orthogonal to the start —
//!    and the unit vectors of the [`START_UNITS`] smallest diagonal
//!    elements. It is extended by the residual of the lowest Ritz pair,
//!    divided by the diagonal less the Ritz value, until
//!    `‖Hv − θv‖ ≤ EIGEN_TOLERANCE · max(1, max|diag H|)`. That value is the
//!    reported lowest curvature, the convergence test's and the shift's.
//! 2. **The step**, for each trust radius tried at the point. The shifted
//!    Newton part `s` of the subspace solution, at shift `μ`, is checked
//!    against the full space: `‖(H + μ)s + g‖ ≤ max(STEP_TOLERANCE·‖g‖,
//!    ROUNDING_FLOOR · max(1, max|diag H|))`. Until it is, the residual
//!    divided by the diagonal plus the shift extends the basis. The basis
//!    is kept between radii, so a rejected step usually costs no product.
//!
//! When the basis is full it is collapsed onto the first start vector (the
//! normalised gradient, when there is one), the [`KEEP`] lowest Ritz vectors
//! and, while a step is being solved, the current step, by linear
//! combination of the stored images: no product is repeated. If neither the preconditioned residual nor the residual itself
//! adds a direction the basis does not hold, the basis spans the space (the
//! solution is then exact to rounding) or the iteration has stagnated,
//! which is a [`QError::Numeric`] — as is exceeding [`MAX_PRODUCTS`]
//! products at one point. Nothing is returned that was not checked against
//! the full space.
//!
//! # What it certifies, and what it does not
//!
//! The step equals the stored form's to the step tolerance, so the
//! macro-iterations take the same path. The lowest eigenvalue is found by an
//! iteration from a start with a component along every direction; like any
//! Krylov eigensolver it could in principle converge to a higher eigenvalue
//! if that component were lost to rounding, which is the one way this form
//! can disagree with the stored one about whether a point is a saddle.
//!
//! # Determinism
//!
//! Every product is the thread-count-independent one of
//! [`super::orbital::hessian_product_with`]; every dot product, combination
//! and orthogonalisation here is serial in index order.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::linalg;

use super::orbital::Curvature;

/// Largest number of basis vectors held; the basis is collapsed when full.
pub(super) const MAX_SUBSPACE: usize = 40;

/// Largest number of Hessian-vector products at one point, over the
/// eigenvalue search and every step tried there, before the solve is
/// declared stagnant.
pub(super) const MAX_PRODUCTS: u32 = 2000;

/// Residual of the lowest Ritz pair at which it is accepted, relative to
/// `max(1, max |diag H|)`.
pub(super) const EIGEN_TOLERANCE: f64 = 1e-8;

/// Residual of the shifted Newton system at which a step is accepted,
/// relative to the gradient norm.
pub(super) const STEP_TOLERANCE: f64 = 1e-8;

/// Floor of the step tolerance relative to `max(1, max |diag H|)`: below it
/// a residual is rounding in the products, not a step error.
pub(super) const ROUNDING_FLOOR: f64 = 1e-13;

/// Unit vectors of the smallest diagonal elements in the starting basis.
pub(super) const START_UNITS: usize = 4;

/// Lowest Ritz vectors kept when the basis is collapsed.
pub(super) const KEEP: usize = 8;

/// Smallest magnitude a diagonal preconditioner element is divided by.
const PRECONDITIONER_FLOOR: f64 = 1e-4;

/// A new direction shorter than this fraction of what it was before
/// orthogonalisation is taken to lie in the basis already.
const DEPENDENCE: f64 = 1e-8;

/// A Hessian-vector product at the current point.
pub(super) type Apply<'a> = &'a dyn Fn(&[f64]) -> Result<Vec<f64>>;

fn dot(a: &[f64], b: &[f64]) -> f64 {
    let mut acc = 0.0;
    for (x, y) in a.iter().zip(b) {
        acc += x * y;
    }
    acc
}

fn norm(a: &[f64]) -> f64 {
    dot(a, a).sqrt()
}

/// `Σ_i vectors[i] · coefficients[i]`.
fn combine(vectors: &[Vec<f64>], coefficients: &[f64], length: usize) -> Vec<f64> {
    let mut out = vec![0.0; length];
    for (vector, &c) in vectors.iter().zip(coefficients) {
        for (acc, v) in out.iter_mut().zip(vector) {
            *acc += c * v;
        }
    }
    out
}

/// The first `count` columns of `vectors`, each a coefficient vector over
/// the basis.
fn columns(vectors: &Matrix<f64>, count: usize) -> Vec<Vec<f64>> {
    (0..count.min(vectors.cols()))
        .map(|k| (0..vectors.rows()).map(|i| vectors.get(i, k)).collect())
        .collect()
}

/// What a collapse keeps: the first basis vector, then `extra`.
fn kept(dimension: usize, extra: Vec<Vec<f64>>) -> Vec<Vec<f64>> {
    let mut first = vec![0.0; dimension];
    first[0] = 1.0;
    let mut keep = vec![first];
    keep.extend(extra);
    keep
}

fn stagnated(what: &str, products: u32) -> QError {
    QError::Numeric {
        operation: "casscf/krylov".into(),
        message: format!(
            "the matrix-free orbital-Hessian solve for {what} stagnated after {products} \
             Hessian-vector products: no new direction reduces its residual"
        ),
    }
}

/// The quadratic model of one point, held as a subspace of the rotations.
pub(super) struct Krylov {
    gradient: Vec<f64>,
    diagonal: Vec<f64>,
    /// Orthonormal basis vectors.
    basis: Vec<Vec<f64>>,
    /// The Hessian applied to each.
    images: Vec<Vec<f64>>,
    /// `T = ½(VᵀW + WᵀV)`, row stride [`MAX_SUBSPACE`].
    projected: Vec<f64>,
    /// `Vᵀg`.
    reduced_gradient: Vec<f64>,
    /// `max(1, max |diag H|)`.
    scale: f64,
    lowest: f64,
    products: u32,
}

impl Krylov {
    /// Build the starting basis and converge the lowest eigenpair.
    ///
    /// # Errors
    /// Cancellation, a product's own errors, and [`QError::Numeric`] on
    /// stagnation or more than [`MAX_PRODUCTS`] products.
    pub(super) fn new(
        ctx: &Ctx,
        gradient: &[f64],
        diagonal: Vec<f64>,
        apply: Apply<'_>,
    ) -> Result<Self> {
        let count = gradient.len();
        let scale = diagonal.iter().fold(1.0_f64, |m, d| m.max(d.abs()));
        let mut this = Self {
            gradient: gradient.to_vec(),
            diagonal,
            basis: Vec::new(),
            images: Vec::new(),
            projected: vec![0.0; MAX_SUBSPACE * MAX_SUBSPACE],
            reduced_gradient: Vec::new(),
            scale,
            lowest: f64::NAN,
            products: 0,
        };
        let mut starts = Vec::new();
        let length = norm(gradient);
        if length > 0.0 {
            starts.push(gradient.iter().map(|g| g / length).collect::<Vec<f64>>());
        }
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        starts.push(
            (0..count)
                .map(|_| {
                    state = state
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1_442_695_040_888_963_407);
                    ((state >> 11) as f64 / (1_u64 << 53) as f64) * 2.0 - 1.0
                })
                .collect(),
        );
        let mut order: Vec<usize> = (0..count).collect();
        order.sort_by(|&i, &j| {
            this.diagonal[i]
                .total_cmp(&this.diagonal[j])
                .then(i.cmp(&j))
        });
        for &i in order.iter().take(START_UNITS) {
            let mut unit = vec![0.0; count];
            unit[i] = 1.0;
            starts.push(unit);
        }
        for start in starts {
            this.expand(ctx, start, apply)?;
        }
        if this.basis.is_empty() {
            return Err(QError::Internal {
                location: "corr/casscf/krylov".into(),
                message: "no starting vector survived orthogonalisation".into(),
            });
        }
        this.converge_lowest(ctx, apply)?;
        Ok(this)
    }

    /// The lowest eigenvalue of the Hessian, to the eigen tolerance.
    pub(super) fn lowest(&self) -> f64 {
        self.lowest
    }

    /// Hessian-vector products made at this point so far.
    pub(super) fn products(&self) -> u32 {
        self.products
    }

    fn dimension(&self) -> usize {
        self.basis.len()
    }

    /// The projected Hessian as a matrix.
    fn matrix(&self) -> Matrix<f64> {
        let k = self.dimension();
        let mut out = Matrix::square(k);
        for i in 0..k {
            for j in 0..k {
                out.set(i, j, self.projected[i * MAX_SUBSPACE + j]);
            }
        }
        out
    }

    /// Orthonormalise `vector` against the basis and, if it adds a
    /// direction, append it with its image. Returns whether it did.
    fn expand(&mut self, ctx: &Ctx, mut vector: Vec<f64>, apply: Apply<'_>) -> Result<bool> {
        ctx.check_cancelled()?;
        let before = norm(&vector);
        if !(before.is_finite() && before > 0.0) || self.dimension() >= self.gradient.len() {
            return Ok(false);
        }
        // Gram–Schmidt twice: once is not orthogonal to rounding when the
        // vector lies mostly in the basis.
        for _ in 0..2 {
            for v in &self.basis {
                let overlap = dot(v, &vector);
                for (x, y) in vector.iter_mut().zip(v) {
                    *x -= overlap * y;
                }
            }
        }
        let after = norm(&vector);
        if after.is_nan() || after <= DEPENDENCE * before {
            return Ok(false);
        }
        for x in &mut vector {
            *x /= after;
        }
        if self.products >= MAX_PRODUCTS {
            return Err(QError::Numeric {
                operation: "casscf/krylov".into(),
                message: format!(
                    "the matrix-free orbital-Hessian solve did not converge in {MAX_PRODUCTS} \
                     Hessian-vector products at one point"
                ),
            });
        }
        let image = apply(&vector)?;
        self.products += 1;
        let k = self.dimension();
        for i in 0..k {
            let value = 0.5 * dot(&self.basis[i], &image) + 0.5 * dot(&vector, &self.images[i]);
            self.projected[i * MAX_SUBSPACE + k] = value;
            self.projected[k * MAX_SUBSPACE + i] = value;
        }
        self.projected[k * MAX_SUBSPACE + k] = dot(&vector, &image);
        self.reduced_gradient.push(dot(&vector, &self.gradient));
        self.basis.push(vector);
        self.images.push(image);
        Ok(true)
    }

    /// Replace the basis by the orthonormalised combinations `keep` (each a
    /// coefficient vector over the current basis), their images combined
    /// from the stored ones.
    fn collapse(&mut self, keep: &[Vec<f64>]) {
        let k = self.dimension();
        let mut coefficients: Vec<Vec<f64>> = Vec::new();
        for target in keep {
            let mut c = target.clone();
            let before = norm(&c);
            if !(before.is_finite() && before > 0.0) {
                continue;
            }
            for _ in 0..2 {
                for previous in &coefficients {
                    let overlap = dot(previous, &c);
                    for (x, y) in c.iter_mut().zip(previous) {
                        *x -= overlap * y;
                    }
                }
            }
            let after = norm(&c);
            if after > DEPENDENCE * before {
                for x in &mut c {
                    *x /= after;
                }
                coefficients.push(c);
            }
        }
        let length = self.gradient.len();
        let basis: Vec<Vec<f64>> = coefficients
            .iter()
            .map(|c| combine(&self.basis, &c[..k], length))
            .collect();
        let images: Vec<Vec<f64>> = coefficients
            .iter()
            .map(|c| combine(&self.images, &c[..k], length))
            .collect();
        self.basis = basis;
        self.images = images;
        let k = self.dimension();
        self.reduced_gradient = self.basis.iter().map(|v| dot(v, &self.gradient)).collect();
        for i in 0..k {
            for j in 0..k {
                let value = 0.5 * dot(&self.basis[i], &self.images[j])
                    + 0.5 * dot(&self.basis[j], &self.images[i]);
                self.projected[i * MAX_SUBSPACE + j] = value;
            }
        }
    }

    /// `residual[j] / max(|diag[j] + shift|, floor)`.
    fn precondition(&self, residual: &[f64], shift: f64) -> Vec<f64> {
        residual
            .iter()
            .zip(&self.diagonal)
            .map(|(r, d)| r / (d + shift).abs().max(PRECONDITIONER_FLOOR))
            .collect()
    }

    /// Extend the basis by the preconditioned residual, or by the residual
    /// itself when that adds nothing. Returns whether the basis grew.
    fn extend(
        &mut self,
        ctx: &Ctx,
        residual: Vec<f64>,
        shift: f64,
        apply: Apply<'_>,
    ) -> Result<bool> {
        let preconditioned = self.precondition(&residual, shift);
        if self.expand(ctx, preconditioned, apply)? {
            return Ok(true);
        }
        self.expand(ctx, residual, apply)
    }

    /// Davidson for the lowest eigenpair.
    fn converge_lowest(&mut self, ctx: &Ctx, apply: Apply<'_>) -> Result<()> {
        let length = self.gradient.len();
        loop {
            ctx.check_cancelled()?;
            let (values, vectors) = linalg::eigh(ctx, &self.matrix())?;
            let theta = values[0];
            let ritz = columns(&vectors, KEEP);
            let u = &ritz[0];
            let v = combine(&self.basis, u, length);
            let w = combine(&self.images, u, length);
            let residual: Vec<f64> = w.iter().zip(&v).map(|(a, b)| a - theta * b).collect();
            if norm(&residual) <= EIGEN_TOLERANCE * self.scale {
                self.lowest = theta;
                return Ok(());
            }
            if self.dimension() == MAX_SUBSPACE {
                self.collapse(&kept(MAX_SUBSPACE, ritz));
            }
            if !self.extend(ctx, residual, -theta, apply)? {
                if self.dimension() == length {
                    // The basis spans the space: the Ritz pair is exact to
                    // rounding.
                    self.lowest = theta;
                    return Ok(());
                }
                return Err(stagnated("the lowest curvature", self.products));
            }
        }
    }

    /// The trust-region step of radius `radius`, as
    /// [`Curvature::step`] would take it on the stored Hessian.
    ///
    /// # Errors
    /// Cancellation, a product's own errors, and [`QError::Numeric`] on
    /// stagnation or more than [`MAX_PRODUCTS`] products.
    pub(super) fn step(
        &mut self,
        ctx: &Ctx,
        radius: f64,
        negative_curvature: f64,
        apply: Apply<'_>,
    ) -> Result<(Vec<f64>, f64)> {
        let length = self.gradient.len();
        let tolerance = (STEP_TOLERANCE * norm(&self.gradient)).max(ROUNDING_FLOOR * self.scale);
        loop {
            ctx.check_cancelled()?;
            let small = Curvature::new(ctx, &self.matrix(), &self.reduced_gradient)?;
            let solution = small.solve(radius, negative_curvature);
            let shift = solution.shift;
            let coefficients = small.shifted_part(&solution);
            let s = combine(&self.basis, &coefficients, length);
            let hs = combine(&self.images, &coefficients, length);
            let residual: Vec<f64> = hs
                .iter()
                .zip(&s)
                .zip(&self.gradient)
                .map(|((a, b), g)| a + shift * b + g)
                .collect();
            let converged = norm(&residual) <= tolerance;
            if !converged {
                if self.dimension() == MAX_SUBSPACE {
                    let mut extra = vec![coefficients];
                    extra.extend(columns(&small.vectors, KEEP));
                    self.collapse(&kept(MAX_SUBSPACE, extra));
                }
                if self.extend(ctx, residual, shift, apply)? {
                    continue;
                }
                if self.dimension() < length {
                    return Err(stagnated("a trust-region step", self.products));
                }
                // The basis spans the space: the step is exact to rounding.
            }
            let (reduced, predicted) = small.assemble(solution);
            return Ok((combine(&self.basis, &reduced, length), predicted));
        }
    }
}

/// Doubles the applied form holds at its peak for `n` orbitals, `o`
/// occupied, `r` rotations and `t` threads: the basis and its images
/// `2·MAX_SUBSPACE·r`, twelve more vectors over the rotations (gradient,
/// diagonal, step, image, residual and the collapse's combinations), five
/// `MAX_SUBSPACE²` for the projected matrix and its eigensolver, and one
/// product's scratch `n² + 4·n·o + 2·o⁴ + 2·t·o³`.
pub(super) fn applied_doubles(n: u128, o: u128, r: u128, t: u128) -> Option<u128> {
    let k = MAX_SUBSPACE as u128;
    let subspace = k
        .checked_mul(2)?
        .checked_add(12)?
        .checked_mul(r)?
        .checked_add(k.checked_mul(k)?.checked_mul(5)?)?;
    let product = n
        .checked_mul(n)?
        .checked_add(n.checked_mul(o)?.checked_mul(4)?)?
        .checked_add(o.checked_pow(4)?.checked_mul(2)?)?
        .checked_add(t.checked_mul(o.checked_pow(3)?)?.checked_mul(2)?)?;
    subspace.checked_add(product)
}

/// Doubles the stored form holds: the intermediate `Y`, `o²n²`, and four
/// `r²` for the Hessian, its eigenvectors and the eigensolver.
pub(super) fn stored_doubles(n: u128, o: u128, r: u128) -> Option<u128> {
    o.checked_mul(o)?
        .checked_mul(n.checked_mul(n)?)?
        .checked_add(r.checked_mul(r)?.checked_mul(4)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    fn stream(seed: u64) -> impl FnMut() -> f64 {
        let mut state = seed;
        move || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((state >> 11) as f64 / (1_u64 << 53) as f64) * 2.0 - 1.0
        }
    }

    /// `Q·diag(values)·Qᵀ` with `Q = exp(A)`, `A` random antisymmetric of
    /// size `mixing`: a spectrum known exactly, in a basis whose diagonal is
    /// informative but not exact, as an orbital Hessian's is. Returns the
    /// matrix and `Q`.
    fn model(values: &[f64], mixing: f64, seed: u64) -> (Matrix<f64>, Matrix<f64>) {
        let r = values.len();
        let mut next = stream(seed);
        let mut generator = Matrix::square(r);
        for i in 0..r {
            for j in 0..i {
                let value = mixing * next();
                generator.set(i, j, value);
                generator.set(j, i, -value);
            }
        }
        let q = linalg::expm_skew(&generator).unwrap();
        let mut h = Matrix::square(r);
        for i in 0..r {
            for j in 0..r {
                let mut acc = 0.0;
                for (k, value) in values.iter().enumerate() {
                    acc += q.get(i, k) * value * q.get(j, k);
                }
                h.set(i, j, acc);
            }
        }
        (h, q)
    }

    fn product(h: &Matrix<f64>, x: &[f64]) -> Vec<f64> {
        (0..h.rows())
            .map(|i| {
                let mut acc = 0.0;
                for (j, value) in x.iter().enumerate() {
                    acc += h.get(i, j) * value;
                }
                acc
            })
            .collect()
    }

    /// The applied form's lowest eigenvalue and step against the stored
    /// form's on the same matrix: the eigenvalue to `1e-10`, the predicted
    /// energy change to `1e-9` relative, and the step to `1e-6` of its
    /// length, the step tolerance divided by the smallest shifted
    /// eigenvalue. In the saddle case the stored and the applied lowest
    /// eigenvectors need not have the same phase, so the step is compared
    /// with its component along that vector taken in magnitude. Returns the
    /// products the applied form made.
    fn agree(h: &Matrix<f64>, q: &Matrix<f64>, gradient: &[f64], radii: &[f64]) -> u32 {
        let ctx = Ctx::new();
        let stored = Curvature::new(&ctx, h, gradient).unwrap();
        let diagonal: Vec<f64> = (0..h.rows()).map(|i| h.get(i, i)).collect();
        let apply = |x: &[f64]| -> Result<Vec<f64>> { Ok(product(h, x)) };
        let mut krylov = Krylov::new(&ctx, gradient, diagonal, &apply).unwrap();
        assert!(
            (krylov.lowest() - stored.lowest()).abs() < 1e-10,
            "{} against {}",
            krylov.lowest(),
            stored.lowest()
        );
        let lowest: Vec<f64> = (0..h.rows()).map(|i| q.get(i, 0)).collect();
        for &radius in radii {
            let (expected, predicted) = stored.step(radius, 1e-6);
            let (step, found) = krylov.step(&ctx, radius, 1e-6, &apply).unwrap();
            assert!(
                (found - predicted).abs() <= 1e-9 * predicted.abs().max(1e-12),
                "radius {radius}: predicted {found:e} against {predicted:e}"
            );
            let along = |x: &[f64]| dot(x, &lowest);
            let (a, b) = (along(&expected), along(&step));
            assert!((a.abs() - b.abs()).abs() <= 1e-6 * norm(&expected) + 1e-12);
            let mut worst = 0.0_f64;
            for ((x, y), l) in expected.iter().zip(&step).zip(&lowest) {
                worst = worst.max(((x - a * l) - (y - b * l)).abs());
            }
            assert!(
                worst <= 1e-6 * norm(&expected) + 1e-12,
                "radius {radius}: {worst:e} of {}",
                norm(&expected)
            );
        }
        krylov.products()
    }

    fn spectrum(count: usize, low: f64, high: f64) -> Vec<f64> {
        (0..count)
            .map(|k| low + (high - low) * (k as f64 / (count - 1) as f64).powi(2))
            .collect()
    }

    #[test]
    fn a_positive_hessian_gives_the_newton_step_and_the_step_on_the_sphere() {
        let values = spectrum(12, 0.05, 3.0);
        let (h, q) = model(&values, 0.3, 1);
        let mut next = stream(2);
        let gradient: Vec<f64> = (0..12).map(|_| 0.2 * next()).collect();
        agree(&h, &q, &gradient, &[10.0, 0.3, 0.05, 1e-4]);
    }

    #[test]
    fn an_indefinite_hessian_and_a_saddle_point_are_left_as_the_stored_form_leaves_them() {
        let mut values = spectrum(10, 0.1, 2.0);
        values[0] = -0.4;
        let (h, q) = model(&values, 0.3, 3);
        let mut next = stream(4);
        let gradient: Vec<f64> = (0..10).map(|_| 0.1 * next()).collect();
        agree(&h, &q, &gradient, &[1.0, 0.2, 0.01]);

        // No gradient along the descending mode: the shifted step stays
        // inside the sphere and is completed along that mode.
        let lowest: Vec<f64> = (0..10).map(|i| q.get(i, 0)).collect();
        let overlap = dot(&gradient, &lowest);
        let orthogonal: Vec<f64> = gradient
            .iter()
            .zip(&lowest)
            .map(|(g, l)| g - overlap * l)
            .collect();
        agree(&h, &q, &orthogonal, &[1.0, 0.5]);
        // And none at all: a symmetric saddle point.
        agree(&h, &q, &[0.0; 10], &[0.3]);
    }

    #[test]
    fn a_flat_mode_without_gradient_takes_no_step() {
        let mut values = spectrum(8, 0.2, 1.5);
        values[0] = 0.0;
        let (h, q) = model(&values, 0.2, 5);
        let mut next = stream(6);
        let raw: Vec<f64> = (0..8).map(|_| 0.1 * next()).collect();
        let lowest: Vec<f64> = (0..8).map(|i| q.get(i, 0)).collect();
        let overlap = dot(&raw, &lowest);
        let gradient: Vec<f64> = raw
            .iter()
            .zip(&lowest)
            .map(|(g, l)| g - overlap * l)
            .collect();
        agree(&h, &q, &gradient, &[1.0]);
    }

    #[test]
    fn more_rotations_than_the_subspace_holds_collapse_and_still_agree() {
        // The lowest eigenvalues 1.6e-4 apart, the diagonal only roughly
        // informative: several collapses before the eigenpair converges.
        let values = spectrum(160, 0.01, 4.0);
        let (h, q) = model(&values, 0.06, 7);
        let mut next = stream(8);
        let gradient: Vec<f64> = (0..160).map(|_| 0.05 * next()).collect();
        let products = agree(&h, &q, &gradient, &[2.0, 0.1]);
        println!("160 rotations: {products} products");
        assert!(
            products > u32::try_from(MAX_SUBSPACE).unwrap(),
            "{products} products: the collapse was not exercised"
        );
    }

    #[test]
    fn cancellation_is_checked_between_products() {
        let values = spectrum(30, 0.01, 4.0);
        let (h, _) = model(&values, 0.3, 9);
        let gradient = vec![0.1; 30];
        let diagonal: Vec<f64> = (0..30).map(|i| h.get(i, i)).collect();
        let ctx = Ctx::new();
        let made = Cell::new(0_u32);
        let apply = |x: &[f64]| -> Result<Vec<f64>> {
            made.set(made.get() + 1);
            if made.get() == 3 {
                ctx.cancel_token().cancel();
            }
            Ok(product(&h, x))
        };
        let error = Krylov::new(&ctx, &gradient, diagonal, &apply)
            .err()
            .expect("cancelled");
        assert_eq!(error.code(), "CANCELLED");
        assert_eq!(made.get(), 3, "no product after the token was pulled");
    }

    #[test]
    fn the_applied_storage_is_linear_in_the_rotations() {
        let (n, o, t) = (300, 12, 8);
        let one = applied_doubles(n, o, 5000, t).unwrap();
        let two = applied_doubles(n, o, 10_000, t).unwrap();
        assert_eq!(two - one, (2 * MAX_SUBSPACE as u128 + 12) * 5000);
        let stored = stored_doubles(n, o, 5000).unwrap();
        assert_eq!(stored, o * o * n * n + 4 * 5000 * 5000);
        assert!(one < stored / 100);
        assert!(applied_doubles(u128::MAX, o, 1, t).is_none());
    }
}
