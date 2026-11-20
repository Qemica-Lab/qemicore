//! Small dense kernels the crate shares: a row-major matrix, a real singular
//! value decomposition and a Davidson eigensolver.
//!
//! # The singular value decomposition
//!
//! One-sided Jacobi (Hestenes), the real counterpart of the routine the
//! matrix-product simulator uses. A truncation report is a sum of squared
//! singular values, most of them small, and the eigenvalues of `MᵀM` would
//! lose every one below `√ε` of the largest; rotating the columns of `M`
//! until they are orthogonal never forms that product and resolves values
//! down to `ε` of the largest. A column whose norm has fallen to rounding
//! residue is left alone and returned with its tiny singular value; the
//! caller drops every triplet at or below [`RANK_TOLERANCE`] of the largest,
//! which is well above that floor.
//!
//! # The eigensolver
//!
//! Davidson's method with a diagonal preconditioner, for a few lowest roots
//! of a real symmetric operator given as a closure. The subspace is kept
//! orthonormal by two passes of modified Gram–Schmidt, restarted from the
//! Ritz vectors when it fills, and the solver reports whether the residuals
//! met the tolerance — it never claims convergence it did not reach.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::linalg;

/// Singular values at or below this fraction of the largest are rank
/// deficiency, not signal, and are dropped wherever a decomposition is used.
pub const RANK_TOLERANCE: f64 = 1e-14;

/// Sweeps after which the Jacobi iteration is declared failed.
const MAX_SWEEPS: usize = 60;

/// A dense row-major matrix.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Mat {
    pub(crate) rows: usize,
    pub(crate) cols: usize,
    pub(crate) data: Vec<f64>,
}

impl Mat {
    pub(crate) fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: vec![0.0; rows * cols],
        }
    }

    pub(crate) fn identity(n: usize) -> Self {
        let mut out = Self::zeros(n, n);
        for i in 0..n {
            out.data[i * n + i] = 1.0;
        }
        out
    }

    pub(crate) fn get(&self, i: usize, j: usize) -> f64 {
        self.data[i * self.cols + j]
    }

    pub(crate) fn at(&mut self, i: usize, j: usize) -> &mut f64 {
        &mut self.data[i * self.cols + j]
    }

    pub(crate) fn row(&self, i: usize) -> &[f64] {
        &self.data[i * self.cols..(i + 1) * self.cols]
    }

    /// `self · rhs`. The shapes are the caller's invariant.
    pub(crate) fn mul(&self, rhs: &Self) -> Self {
        debug_assert_eq!(self.cols, rhs.rows);
        let mut out = Self::zeros(self.rows, rhs.cols);
        if out.data.is_empty() {
            return out;
        }
        for (i, target) in out.data.chunks_exact_mut(rhs.cols).enumerate() {
            for (k, &a) in self.row(i).iter().enumerate() {
                if a == 0.0 {
                    continue;
                }
                for (t, &b) in target.iter_mut().zip(rhs.row(k)) {
                    *t += a * b;
                }
            }
        }
        out
    }

    pub(crate) fn transpose(&self) -> Self {
        let mut out = Self::zeros(self.cols, self.rows);
        for i in 0..self.rows {
            for j in 0..self.cols {
                out.data[j * self.rows + i] = self.data[i * self.cols + j];
            }
        }
        out
    }

    /// `self += factor · other`.
    pub(crate) fn add_scaled(&mut self, factor: f64, other: &Self) {
        debug_assert_eq!((self.rows, self.cols), (other.rows, other.cols));
        for (a, &b) in self.data.iter_mut().zip(&other.data) {
            *a += factor * b;
        }
    }
}

/// `Σ a_i b_i`, summed in index order.
pub(crate) fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).fold(0.0, |acc, (x, y)| acc + x * y)
}

/// A thin singular value decomposition `A = U · diag(s) · Vᵀ`.
#[derive(Debug, Clone)]
pub(crate) struct Svd {
    /// Left vectors, `rows × k`. A column whose singular value is at or below
    /// rounding of the largest is residue and must be dropped by the caller.
    pub(crate) u: Mat,
    /// Singular values, descending.
    pub(crate) s: Vec<f64>,
    /// `Vᵀ`, `k × cols`.
    pub(crate) vt: Mat,
}

impl Svd {
    /// Number of triplets above [`RANK_TOLERANCE`] of the largest.
    pub(crate) fn rank(&self) -> usize {
        let largest = self.s.first().copied().unwrap_or(0.0);
        self.s
            .iter()
            .take_while(|&&s| s > RANK_TOLERANCE * largest && s > 0.0)
            .count()
    }
}

/// Rotate the columns of the column-major `rows × cols` matrix `g` until they
/// are mutually orthogonal, accumulating the rotations in `v`.
fn orthogonalise(ctx: &Ctx, g: &mut [f64], v: &mut [f64], rows: usize, cols: usize) -> Result<()> {
    let tolerance = 4.0 * f64::EPSILON * (rows as f64).sqrt();
    let frobenius = g.iter().fold(0.0, |acc, z| acc + z * z);
    let floor = f64::EPSILON * f64::EPSILON * frobenius / cols.max(1) as f64;
    for _ in 0..MAX_SWEEPS {
        ctx.check_cancelled()?;
        let mut rotated = false;
        for p in 0..cols {
            for q in p + 1..cols {
                let (head, tail) = g.split_at_mut(q * rows);
                let (gp, gq) = (&mut head[p * rows..(p + 1) * rows], &mut tail[..rows]);
                let (mut alpha, mut beta, mut gamma) = (0.0, 0.0, 0.0);
                for (a, b) in gp.iter().zip(gq.iter()) {
                    alpha += a * a;
                    beta += b * b;
                    gamma += a * b;
                }
                if alpha <= floor
                    || beta <= floor
                    || gamma.abs() <= tolerance * (alpha * beta).sqrt()
                {
                    continue;
                }
                rotated = true;
                // The smaller root of t² + 2ζt − 1 = 0.
                let zeta = (beta - alpha) / (2.0 * gamma);
                let t = zeta.signum() / (zeta.abs() + zeta.hypot(1.0));
                let c = 1.0 / t.hypot(1.0);
                let s = c * t;
                for (a, b) in gp.iter_mut().zip(gq.iter_mut()) {
                    let (x, y) = (*a, *b);
                    *a = c * x - s * y;
                    *b = s * x + c * y;
                }
                let (head, tail) = v.split_at_mut(q * cols);
                let (vp, vq) = (&mut head[p * cols..(p + 1) * cols], &mut tail[..cols]);
                for (a, b) in vp.iter_mut().zip(vq.iter_mut()) {
                    let (x, y) = (*a, *b);
                    *a = c * x - s * y;
                    *b = s * x + c * y;
                }
            }
        }
        if !rotated {
            return Ok(());
        }
    }
    Err(QError::Numeric {
        operation: "qemicore_stateprep::svd".into(),
        message: format!("one-sided Jacobi did not converge in {MAX_SWEEPS} sweeps"),
    })
}

/// The thin SVD of `a`.
///
/// # Errors
/// [`QError::Numeric`] for a non-finite entry or sweeps that do not converge;
/// [`QError::Cancelled`].
pub(crate) fn svd(ctx: &Ctx, a: &Mat) -> Result<Svd> {
    if a.data.iter().any(|v| !v.is_finite()) {
        return Err(QError::Numeric {
            operation: "qemicore_stateprep::svd".into(),
            message: "an entry is not finite".into(),
        });
    }
    let (rows, cols) = (a.rows, a.cols);
    // The iteration needs at least as many rows as columns; a wide matrix is
    // decomposed through its transpose.
    let wide = rows < cols;
    let (m, n) = if wide { (cols, rows) } else { (rows, cols) };
    let largest = a.data.iter().fold(0.0_f64, |acc, z| acc.max(z.abs()));
    let unscale = if largest > 0.0 { largest } else { 1.0 };
    let mut g = vec![0.0; m * n];
    for r in 0..rows {
        for c in 0..cols {
            let z = a.data[r * cols + c] / unscale;
            if wide {
                g[r * m + c] = z;
            } else {
                g[c * m + r] = z;
            }
        }
    }
    let mut v = vec![0.0; n * n];
    for j in 0..n {
        v[j * n + j] = 1.0;
    }
    orthogonalise(ctx, &mut g, &mut v, m, n)?;

    let norms: Vec<f64> = (0..n)
        .map(|j| dot(&g[j * m..(j + 1) * m], &g[j * m..(j + 1) * m]).sqrt())
        .collect();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| norms[j].total_cmp(&norms[i]).then(i.cmp(&j)));

    // For the tall problem `left` is m × n and `right` is n × n.
    let mut s = Vec::with_capacity(n);
    let mut left = Mat::zeros(m, n);
    let mut right = Mat::zeros(n, n);
    for (slot, &j) in order.iter().enumerate() {
        let sigma = norms[j];
        s.push(sigma * unscale);
        if sigma > 0.0 {
            for r in 0..m {
                *left.at(r, slot) = g[j * m + r] / sigma;
            }
        }
        for c in 0..n {
            *right.at(slot, c) = v[j * n + c];
        }
    }
    if wide {
        // A = (Aᵀ)ᵀ = V S Uᵀ: the two factors exchange roles.
        Ok(Svd {
            u: right.transpose(),
            s,
            vt: left.transpose(),
        })
    } else {
        Ok(Svd {
            u: left,
            s,
            vt: right,
        })
    }
}

/// Orthogonalise `vector` against `basis` (two passes of modified
/// Gram–Schmidt) and append it, normalised, unless what is left of it is
/// below `1e-8` of what it started with.
pub(crate) fn push_orthonormal(basis: &mut Vec<Vec<f64>>, mut vector: Vec<f64>) -> bool {
    let start = dot(&vector, &vector).sqrt();
    if start.is_nan() || start <= 0.0 {
        return false;
    }
    for _ in 0..2 {
        for b in basis.iter() {
            let overlap = dot(b, &vector);
            for (x, y) in vector.iter_mut().zip(b) {
                *x -= overlap * y;
            }
        }
    }
    let norm = dot(&vector, &vector).sqrt();
    if norm.is_nan() || norm <= 1e-8 * start {
        return false;
    }
    for x in &mut vector {
        *x /= norm;
    }
    basis.push(vector);
    true
}

/// How a Davidson solve is run.
#[derive(Debug, Clone, Copy)]
pub(crate) struct DavidsonOptions {
    /// Lowest roots wanted.
    pub(crate) roots: usize,
    /// Residual norm, relative to `max(1, |θ|)`, at which a root is converged.
    pub(crate) tolerance: f64,
    /// Operator applications after which the solve stops unconverged.
    pub(crate) max_applications: usize,
    /// Subspace size at which the basis collapses to the Ritz vectors.
    pub(crate) max_subspace: usize,
}

/// What a Davidson solve found.
#[derive(Debug, Clone)]
pub(crate) struct Eigenpairs {
    /// Ritz values, ascending.
    pub(crate) values: Vec<f64>,
    /// Ritz vectors, orthonormal, one per value.
    pub(crate) vectors: Vec<Vec<f64>>,
    /// Residual norms `‖Hx − θx‖`.
    pub(crate) residuals: Vec<f64>,
    /// Operator applications used.
    pub(crate) applications: usize,
    /// Whether every residual met the tolerance (or the subspace is the whole
    /// space, in which case the Ritz pairs are exact to rounding).
    pub(crate) converged: bool,
}

struct Ritz {
    values: Vec<f64>,
    vectors: Vec<Vec<f64>>,
    applied: Vec<Vec<f64>>,
    residuals: Vec<Vec<f64>>,
    norms: Vec<f64>,
}

fn combine(columns: &[Vec<f64>], y: &Matrix<f64>, root: usize) -> Vec<f64> {
    let mut out = vec![0.0; columns[0].len()];
    for (i, column) in columns.iter().enumerate() {
        let weight = y.get(i, root);
        for (o, c) in out.iter_mut().zip(column) {
            *o += weight * c;
        }
    }
    out
}

fn rayleigh_ritz(
    ctx: &Ctx,
    basis: &[Vec<f64>],
    applied: &[Vec<f64>],
    roots: usize,
) -> Result<Ritz> {
    let m = basis.len();
    let mut projected = Matrix::zeros(m, m);
    for (i, vector) in basis.iter().enumerate() {
        for (j, image) in applied.iter().enumerate().skip(i) {
            let value = dot(vector, image);
            projected.set(i, j, value);
            projected.set(j, i, value);
        }
    }
    let (theta, y) = linalg::eigh(ctx, &projected)?;
    let k = roots.min(m);
    let mut ritz = Ritz {
        values: theta[..k].to_vec(),
        vectors: Vec::with_capacity(k),
        applied: Vec::with_capacity(k),
        residuals: Vec::with_capacity(k),
        norms: Vec::with_capacity(k),
    };
    for (root, &value) in theta.iter().enumerate().take(k) {
        let x = combine(basis, &y, root);
        let ax = combine(applied, &y, root);
        let residual: Vec<f64> = ax.iter().zip(&x).map(|(a, b)| a - value * b).collect();
        ritz.norms.push(dot(&residual, &residual).sqrt());
        ritz.vectors.push(x);
        ritz.applied.push(ax);
        ritz.residuals.push(residual);
    }
    Ok(ritz)
}

/// The lowest `options.roots` eigenpairs of the symmetric operator `apply`,
/// whose diagonal is `diagonal`.
///
/// `guesses` seed the subspace; unit vectors on the lowest diagonal entries
/// fill it up to the number of roots.
///
/// # Errors
/// [`QError::InvalidInput`] for an empty operator; the errors of `apply` and
/// of the projected eigenproblem; [`QError::Cancelled`].
pub(crate) fn davidson(
    ctx: &Ctx,
    diagonal: &[f64],
    guesses: Vec<Vec<f64>>,
    options: &DavidsonOptions,
    apply: &mut dyn FnMut(&[f64]) -> Result<Vec<f64>>,
) -> Result<Eigenpairs> {
    let dim = diagonal.len();
    if dim == 0 || options.roots == 0 {
        return Err(QError::InvalidInput {
            field: "davidson".into(),
            message: "an eigenproblem of dimension zero has no roots".into(),
        });
    }
    let roots = options.roots.min(dim);
    let mut basis: Vec<Vec<f64>> = Vec::new();
    for guess in guesses {
        if guess.len() == dim {
            push_orthonormal(&mut basis, guess);
        }
    }
    let mut by_diagonal: Vec<usize> = (0..dim).collect();
    by_diagonal.sort_by(|&i, &j| diagonal[i].total_cmp(&diagonal[j]).then(i.cmp(&j)));
    for &i in &by_diagonal {
        if basis.len() >= roots {
            break;
        }
        let mut unit = vec![0.0; dim];
        unit[i] = 1.0;
        push_orthonormal(&mut basis, unit);
    }
    let mut applied: Vec<Vec<f64>> = Vec::new();
    let mut applications = 0;
    loop {
        ctx.check_cancelled()?;
        while applied.len() < basis.len() {
            applied.push(apply(&basis[applied.len()])?);
            applications += 1;
        }
        let ritz = rayleigh_ritz(ctx, &basis, &applied, roots)?;
        let met = |r: usize| ritz.norms[r] <= options.tolerance * ritz.values[r].abs().max(1.0);
        let converged = (0..ritz.values.len()).all(met) || basis.len() == dim;
        let mut grown = false;
        if !converged && applications < options.max_applications {
            let pending: Vec<usize> = (0..ritz.values.len()).filter(|&r| !met(r)).collect();
            if basis.len() + pending.len() > options.max_subspace.max(2 * roots) {
                basis.clone_from(&ritz.vectors);
                applied.clone_from(&ritz.applied);
            }
            for &r in &pending {
                let correction = ritz.residuals[r]
                    .iter()
                    .zip(diagonal)
                    .map(|(res, d)| {
                        let gap = ritz.values[r] - d;
                        let guarded = if gap.abs() < 1e-6 {
                            1e-6_f64.copysign(if gap == 0.0 { 1.0 } else { gap })
                        } else {
                            gap
                        };
                        res / guarded
                    })
                    .collect();
                grown |= push_orthonormal(&mut basis, correction);
            }
            if !grown {
                for &r in &pending {
                    grown |= push_orthonormal(&mut basis, ritz.residuals[r].clone());
                }
            }
        }
        if !grown {
            return Ok(Eigenpairs {
                values: ritz.values,
                vectors: ritz.vectors,
                residuals: ritz.norms,
                applications,
                converged,
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A fixed pseudo-random matrix, entries in (−½, ½).
    fn random(rows: usize, cols: usize, seed: u64) -> Mat {
        let mut state = seed;
        let mut next = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((state >> 11) as f64) / ((1_u64 << 53) as f64) - 0.5
        };
        let mut m = Mat::zeros(rows, cols);
        for v in &mut m.data {
            *v = next();
        }
        m
    }

    fn check_svd(a: &Mat) {
        let ctx = Ctx::new();
        let d = svd(&ctx, a).unwrap();
        let k = a.rows.min(a.cols);
        assert_eq!(d.s.len(), k);
        assert!(d.s.windows(2).all(|w| w[0] >= w[1]));
        let mut us = d.u.clone();
        for i in 0..us.rows {
            for j in 0..k {
                *us.at(i, j) *= d.s[j];
            }
        }
        let back = us.mul(&d.vt);
        for (x, y) in back.data.iter().zip(&a.data) {
            assert!((x - y).abs() < 1e-13, "reconstruction {x} vs {y}");
        }
        let gram = d.u.transpose().mul(&d.u);
        let other = d.vt.mul(&d.vt.transpose());
        for i in 0..d.rank() {
            for j in 0..d.rank() {
                let expected = f64::from(u8::from(i == j));
                assert!((gram.get(i, j) - expected).abs() < 1e-13);
                assert!((other.get(i, j) - expected).abs() < 1e-13);
            }
        }
    }

    #[test]
    fn the_svd_reconstructs_tall_wide_and_rank_deficient_matrices() {
        check_svd(&random(7, 4, 1));
        check_svd(&random(3, 9, 2));
        check_svd(&random(5, 5, 3));
        // Rank two in a 6 × 5 matrix: an outer-product sum.
        let (a, b) = (random(6, 2, 4), random(2, 5, 5));
        let low = a.mul(&b);
        check_svd(&low);
        let d = svd(&Ctx::new(), &low).unwrap();
        assert_eq!(d.rank(), 2);
        // The singular values of a diagonal matrix are its entries.
        let mut diagonal = Mat::zeros(3, 3);
        *diagonal.at(0, 0) = 0.5;
        *diagonal.at(1, 1) = -3.0;
        *diagonal.at(2, 2) = 1.25;
        let d = svd(&Ctx::new(), &diagonal).unwrap();
        for (found, expected) in d.s.iter().zip([3.0, 1.25, 0.5]) {
            assert!((found - expected).abs() < 1e-15);
        }
    }

    /// Davidson against the dense eigensolver on a diagonally dominant
    /// symmetric matrix, two roots, with a subspace small enough to restart.
    #[test]
    fn davidson_agrees_with_dense_diagonalisation() {
        let ctx = Ctx::new();
        let n = 60;
        let noise = random(n, n, 7);
        let mut dense = Matrix::zeros(n, n);
        for i in 0..n {
            for j in 0..n {
                let off = 0.05 * (noise.get(i, j) + noise.get(j, i));
                dense.set(i, j, if i == j { i as f64 * 0.3 + off } else { off });
            }
        }
        let (exact, _) = linalg::eigh(&ctx, &dense).unwrap();
        let diagonal: Vec<f64> = (0..n).map(|i| dense.get(i, i)).collect();
        let options = DavidsonOptions {
            roots: 2,
            tolerance: 1e-10,
            max_applications: 500,
            max_subspace: 12,
        };
        let mut apply = |x: &[f64]| -> Result<Vec<f64>> {
            Ok((0..n)
                .map(|i| (0..n).fold(0.0, |acc, j| acc + dense.get(i, j) * x[j]))
                .collect())
        };
        let found = davidson(&ctx, &diagonal, Vec::new(), &options, &mut apply).unwrap();
        assert!(found.converged);
        assert!((found.values[0] - exact[0]).abs() < 1e-10);
        assert!((found.values[1] - exact[1]).abs() < 1e-10);
        assert!(found.residuals.iter().all(|r| *r < 1e-9));
    }

    #[test]
    fn davidson_on_a_tiny_space_is_exact_and_an_unconverged_solve_says_so() {
        let ctx = Ctx::new();
        let diagonal = [2.0, -1.0];
        let mut apply = |x: &[f64]| -> Result<Vec<f64>> {
            Ok(vec![2.0 * x[0] + 0.5 * x[1], 0.5 * x[0] - x[1]])
        };
        let options = DavidsonOptions {
            roots: 1,
            tolerance: 1e-12,
            max_applications: 50,
            max_subspace: 8,
        };
        let found = davidson(&ctx, &diagonal, Vec::new(), &options, &mut apply).unwrap();
        let exact = 0.5 - (2.25_f64 + 0.25).sqrt();
        assert!(found.converged);
        assert!((found.values[0] - exact).abs() < 1e-13);

        let starved = DavidsonOptions {
            max_applications: 1,
            ..options
        };
        let found = davidson(&ctx, &diagonal, Vec::new(), &starved, &mut apply).unwrap();
        assert!(!found.converged);
    }
}
