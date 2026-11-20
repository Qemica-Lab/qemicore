//! Small dense complex algebra for the k-blocked problem.
//!
//! Row-major storage, because every tensor in this crate is indexed
//! `[k][row][col]` with the column fastest. The Hermitian eigensolver is the
//! workspace's own ([`qemicore_tensor::hermitian::eigh`]); only the glue and a
//! pivoted Cholesky factorisation live here.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_tensor::complex::Complex;
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::hermitian;

/// The complex scalar of this crate.
pub type C = Complex;

/// `e^{ix}`.
pub(crate) fn phase(x: f64) -> C {
    C::new(x.cos(), x.sin())
}

/// A dense complex matrix, row-major.
#[derive(Debug, Clone, PartialEq)]
pub struct CMatrix {
    rows: usize,
    cols: usize,
    data: Vec<C>,
}

impl CMatrix {
    /// A zero-filled `rows × cols` matrix.
    #[must_use]
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: vec![C::ZERO; rows * cols],
        }
    }

    /// Row count.
    #[must_use]
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Column count.
    #[must_use]
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Element `(i, j)`.
    ///
    /// # Panics
    /// If an index is out of range.
    #[must_use]
    pub fn get(&self, i: usize, j: usize) -> C {
        self.data[i * self.cols + j]
    }

    /// Set element `(i, j)`.
    ///
    /// # Panics
    /// If an index is out of range.
    pub fn set(&mut self, i: usize, j: usize, value: C) {
        self.data[i * self.cols + j] = value;
    }

    /// The elements, row-major.
    #[must_use]
    pub fn as_slice(&self) -> &[C] {
        &self.data
    }

    pub(crate) fn as_mut_slice(&mut self) -> &mut [C] {
        &mut self.data
    }

    /// The conjugate transpose.
    #[must_use]
    pub fn adjoint(&self) -> Self {
        let mut out = Self::zeros(self.cols, self.rows);
        for i in 0..self.rows {
            for j in 0..self.cols {
                out.data[j * self.rows + i] = self.data[i * self.cols + j].conj();
            }
        }
        out
    }

    /// `self · rhs`, summed over the inner index in ascending order.
    ///
    /// # Panics
    /// If the inner dimensions disagree, which is a programming error here:
    /// every caller multiplies matrices whose shapes it built.
    #[must_use]
    pub fn matmul(&self, rhs: &Self) -> Self {
        assert_eq!(self.cols, rhs.rows, "inner dimensions disagree");
        let mut out = Self::zeros(self.rows, rhs.cols);
        for i in 0..self.rows {
            let row = &self.data[i * self.cols..(i + 1) * self.cols];
            let target = &mut out.data[i * rhs.cols..(i + 1) * rhs.cols];
            for (k, &a) in row.iter().enumerate() {
                if a == C::ZERO {
                    continue;
                }
                let other = &rhs.data[k * rhs.cols..(k + 1) * rhs.cols];
                for (slot, &b) in target.iter_mut().zip(other) {
                    *slot += a * b;
                }
            }
        }
        out
    }

    /// `self + factor · other`.
    ///
    /// # Panics
    /// If the shapes disagree.
    #[must_use]
    pub fn add_scaled(&self, factor: f64, other: &Self) -> Self {
        assert_eq!((self.rows, self.cols), (other.rows, other.cols));
        let mut out = self.clone();
        for (slot, &b) in out.data.iter_mut().zip(&other.data) {
            *slot += b.scale(factor);
        }
        out
    }

    /// `Re tr(self · other)`, the pairing every energy in this crate is.
    ///
    /// # Panics
    /// If `other` is not shaped as the transpose of `self`.
    #[must_use]
    pub fn trace_product(&self, other: &Self) -> f64 {
        assert_eq!((self.rows, self.cols), (other.cols, other.rows));
        let mut acc = 0.0;
        for i in 0..self.rows {
            for j in 0..self.cols {
                let (a, b) = (self.data[i * self.cols + j], other.data[j * other.cols + i]);
                acc += a.re * b.re - a.im * b.im;
            }
        }
        acc
    }

    /// Largest `|a_ij − conj(a_ji)|`: zero for a Hermitian matrix.
    ///
    /// # Panics
    /// If the matrix is not square.
    #[must_use]
    pub fn anti_hermitian_norm(&self) -> f64 {
        assert_eq!(self.rows, self.cols);
        let mut worst = 0.0_f64;
        for i in 0..self.rows {
            for j in 0..=i {
                let d = self.get(i, j) - self.get(j, i).conj();
                worst = worst.max(d.abs());
            }
        }
        worst
    }

    /// Largest element magnitude.
    #[must_use]
    pub fn max_abs(&self) -> f64 {
        self.data.iter().fold(0.0_f64, |m, v| m.max(v.abs()))
    }

    /// Replace the matrix by its Hermitian part, exactly mirrored.
    pub(crate) fn hermitize(&mut self) {
        for i in 0..self.rows {
            for j in 0..=i {
                let mean = (self.get(i, j) + self.get(j, i).conj()).scale(0.5);
                self.set(i, j, mean);
                self.set(j, i, mean.conj());
            }
            let d = self.get(i, i);
            self.set(i, i, C::real(d.re));
        }
    }
}

/// Ascending eigenpairs of the Hermitian part of `a`, eigenvectors in columns.
///
/// # Errors
/// Propagates the eigensolver's refusals: non-finite input, memory, cancellation
/// and failure to converge.
pub(crate) fn eigh(ctx: &Ctx, a: &CMatrix) -> Result<(Vec<f64>, CMatrix)> {
    let n = a.rows;
    let mut hermitian_part = a.clone();
    hermitian_part.hermitize();
    let mut dense = Matrix::<C>::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            dense.set(i, j, hermitian_part.get(i, j));
        }
    }
    let (values, vectors) = hermitian::eigh(ctx, &dense)?;
    let mut out = CMatrix::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            out.set(i, j, vectors.get(i, j));
        }
    }
    Ok((values, out))
}

/// A pivoted Cholesky factor of a Hermitian positive semidefinite matrix.
///
/// `matrix[pivots, pivots] = L L†` over the retained pivots, in pivot order.
/// Pivoting on the largest remaining diagonal and stopping when it falls to
/// the floor is the same thing as fitting with the retained subset of
/// functions, so nothing is renormalised: a discarded function is simply not
/// in the fitting basis, and the count says how many were.
#[derive(Debug, Clone)]
pub(crate) struct Cholesky {
    /// Retained original indices, in elimination order.
    pub(crate) pivots: Vec<usize>,
    /// `rank × rank` lower triangle, row-major.
    pub(crate) lower: Vec<C>,
}

impl Cholesky {
    /// Factor `a` (Hermitian, row-major `n × n`), discarding every pivot whose
    /// remaining diagonal is below `floor`.
    ///
    /// # Errors
    /// Returns [`QError::Numeric`] if no pivot survives.
    pub(crate) fn factor(a: &CMatrix, floor: f64) -> Result<Self> {
        let n = a.rows;
        let mut diag: Vec<f64> = (0..n).map(|i| a.get(i, i).re).collect();
        // Rows of L for every original index against the pivots chosen so far.
        let mut rows = vec![C::ZERO; n * n];
        let mut pivots: Vec<usize> = Vec::new();
        let mut taken = vec![false; n];
        loop {
            let mut best: Option<usize> = None;
            for i in 0..n {
                if !taken[i] && best.is_none_or(|b| diag[i] > diag[b]) {
                    best = Some(i);
                }
            }
            let Some(p) = best else { break };
            if diag[p].is_nan() || diag[p] <= floor {
                break;
            }
            let rank = pivots.len();
            let root = diag[p].sqrt();
            taken[p] = true;
            rows[p * n + rank] = C::real(root);
            for i in 0..n {
                if taken[i] {
                    continue;
                }
                let mut value = a.get(i, p);
                for k in 0..rank {
                    value = value - rows[i * n + k] * rows[p * n + k].conj();
                }
                let entry = value.scale(1.0 / root);
                rows[i * n + rank] = entry;
                diag[i] -= entry.norm_sqr();
            }
            pivots.push(p);
        }
        let rank = pivots.len();
        if rank == 0 {
            return Err(QError::Numeric {
                operation: "gbloch::fitting".into(),
                message: "the Coulomb metric has no direction above its floor".into(),
            });
        }
        let mut lower = vec![C::ZERO; rank * rank];
        for (r, &p) in pivots.iter().enumerate() {
            lower[r * rank..=r * rank + r].copy_from_slice(&rows[p * n..=p * n + r]);
        }
        Ok(Self { pivots, lower })
    }

    /// The factor of the complex conjugate of the matrix this one factors.
    pub(crate) fn conjugate(&self) -> Self {
        Self {
            pivots: self.pivots.clone(),
            lower: self.lower.iter().map(|v| v.conj()).collect(),
        }
    }

    /// Solve `L y = b[pivots]` for one right-hand side given as a strided
    /// column, writing the `rank` solution entries to `out`.
    pub(crate) fn forward(&self, b: &[C], stride: usize, offset: usize, out: &mut [C]) {
        let rank = self.pivots.len();
        for (r, &pivot) in self.pivots.iter().enumerate() {
            let mut value = b[pivot * stride + offset];
            let row = &self.lower[r * rank..r * rank + r];
            for (&l, &y) in row.iter().zip(out.iter()) {
                value = value - l * y;
            }
            out[r] = value.scale(1.0 / self.lower[r * rank + r].re);
        }
    }

    /// Solve `L† x = y` in place for one right-hand side held as a strided
    /// column of `rank` entries: with `y = L⁻¹ b` from [`Cholesky::forward`]
    /// the solution is the fitting coefficients `(L L†)⁻¹ b` over the
    /// retained functions, in pivot order.
    pub(crate) fn backward(&self, y: &mut [C], stride: usize, offset: usize) {
        let rank = self.pivots.len();
        for r in (0..rank).rev() {
            let mut value = y[r * stride + offset];
            for s in r + 1..rank {
                value = value - self.lower[s * rank + r].conj() * y[s * stride + offset];
            }
            y[r * stride + offset] = value.scale(1.0 / self.lower[r * rank + r].re);
        }
    }
}

/// Solve the small real symmetric system `a x = b` by Gaussian elimination
/// with partial pivoting; `None` if a pivot vanishes.
pub(crate) fn solve_real(mut a: Vec<f64>, mut b: Vec<f64>) -> Option<Vec<f64>> {
    let n = b.len();
    for col in 0..n {
        let mut pivot = col;
        for row in col + 1..n {
            if a[row * n + col].abs() > a[pivot * n + col].abs() {
                pivot = row;
            }
        }
        if a[pivot * n + col].abs() < 1e-300 {
            return None;
        }
        if pivot != col {
            for k in 0..n {
                a.swap(col * n + k, pivot * n + k);
            }
            b.swap(col, pivot);
        }
        for row in col + 1..n {
            let factor = a[row * n + col] / a[col * n + col];
            for k in col..n {
                a[row * n + k] -= factor * a[col * n + k];
            }
            b[row] -= factor * b[col];
        }
    }
    for col in (0..n).rev() {
        for k in col + 1..n {
            b[col] -= a[col * n + k] * b[k];
        }
        b[col] /= a[col * n + col];
    }
    Some(b)
}
