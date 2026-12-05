//! Dense matrices.
//!
//! **Column-major**, asserted in every constructor. The convention is fixed here
//! and nowhere else: mixed row/column-major conventions are a permanent tax of
//! transposes and the most common source of silently wrong numbers in a new
//! quantum chemistry code. Column-major because the 2-D paths
//! that will eventually reach BLAS/LAPACK expect it.
//!
//! Generic over [`crate::scalar::Scalar`] from the start — the simulator needs
//! `Complex64` and the mixed-precision tier needs `f32`, and retrofitting either
//! into an `f64`-only core means growing a parallel numeric stack. Arithmetic
//! uses [`crate::dual::Real`], including nested duals; eigensolvers and numerical
//! conditioning guards remain `f64`-only. Transpose does not conjugate scalars.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};

use rayon::prelude::*;

use crate::{dual::Real, scalar::Scalar};

/// Multiply-adds from which [`Matrix::matmul`] shares its rows out to the pool.
const PARALLEL_PRODUCT: usize = 1 << 20;

/// A dense, column-major matrix.
#[derive(Debug, Clone, PartialEq)]
pub struct Matrix<T: Scalar = f64> {
    rows: usize,
    cols: usize,
    data: Vec<T>,
}

impl<T: Scalar> Matrix<T> {
    /// A zero-filled `rows x cols` matrix.
    ///
    /// # Panics
    /// If `rows * cols` overflows `usize` — a size no allocator could satisfy,
    /// so it is a programming error rather than a runtime condition.
    #[must_use]
    pub fn zeros(rows: usize, cols: usize) -> Self {
        // Checked: in release, `rows * cols` wraps rather than panicking, and
        // the too-small buffer then fails far away as an out-of-bounds index
        // on a matrix whose dimensions look right. A size that cannot be
        // represented is a programming error, so it panics here, by name.
        let len = rows
            .checked_mul(cols)
            .expect("matrix dimensions overflow the address space");
        Self {
            rows,
            cols,
            data: vec![T::ZERO; len],
        }
    }

    /// A zero-filled matrix, checked against the job's memory budget.
    ///
    /// Allocations above [`qemicore_common::ctx::MemoryBudget::THRESHOLD`]
    /// consult the budget so admission control can know a job's footprint before
    /// it starts.
    ///
    /// This *checks* rather than reserves, because the matrix is returned to the
    /// caller and this function cannot know when it dies. Reserving here would
    /// leak the accounting — see [`qemicore_common::ctx::MemoryBudget::check`].
    ///
    /// # Errors
    /// Returns [`QError::MemoryExceeded`] if the allocation would not fit, or
    /// [`QError::Numeric`] if its shape or byte count cannot be represented.
    pub fn zeros_budgeted(ctx: &Ctx, rows: usize, cols: usize) -> Result<Self> {
        let bytes = rows
            .checked_mul(cols)
            .and_then(|n| n.checked_mul(size_of::<T>()))
            .filter(|&n| isize::try_from(n).is_ok())
            .and_then(|n| u64::try_from(n).ok())
            .ok_or_else(|| QError::Numeric {
                operation: "Matrix::zeros_budgeted".into(),
                message: "matrix shape or byte count overflows the address space".into(),
            })?;
        if bytes >= qemicore_common::ctx::MemoryBudget::THRESHOLD {
            ctx.memory().check(bytes)?;
        }
        Ok(Self::zeros(rows, cols))
    }

    /// A square zero matrix.
    #[must_use]
    pub fn square(n: usize) -> Self {
        Self::zeros(n, n)
    }

    /// Build from column-major data.
    ///
    /// # Errors
    /// Returns [`QError::Numeric`] if the shape overflows or does not match `data`.
    pub fn from_col_major(rows: usize, cols: usize, data: Vec<T>) -> Result<Self> {
        let len = rows.checked_mul(cols).ok_or_else(|| QError::Numeric {
            operation: "Matrix::from_col_major".into(),
            message: "matrix dimensions overflow the address space".into(),
        })?;
        if data.len() != len {
            return Err(QError::Numeric {
                operation: "Matrix::from_col_major".into(),
                message: format!("expected {len} elements, got {}", data.len()),
            });
        }
        Ok(Self { rows, cols, data })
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

    /// Element at `(i, j)`.
    ///
    /// # Panics
    /// Panics if the index is out of bounds.
    #[must_use]
    pub fn get(&self, i: usize, j: usize) -> T {
        assert!(
            i < self.rows && j < self.cols,
            "index ({i},{j}) out of {}x{}",
            self.rows,
            self.cols
        );
        self.data[i + j * self.rows]
    }

    /// Set the element at `(i, j)`.
    ///
    /// # Panics
    /// Panics if the index is out of bounds.
    pub fn set(&mut self, i: usize, j: usize, value: T) {
        assert!(
            i < self.rows && j < self.cols,
            "index ({i},{j}) out of {}x{}",
            self.rows,
            self.cols
        );
        self.data[i + j * self.rows] = value;
    }

    /// Underlying column-major storage.
    #[must_use]
    pub fn as_slice(&self) -> &[T] {
        &self.data
    }

    /// Column `j`, contiguous by construction.
    ///
    /// # Panics
    /// Panics if `j` is out of bounds.
    #[must_use]
    pub fn column(&self, j: usize) -> &[T] {
        assert!(j < self.cols, "column {j} out of {}", self.cols);
        &self.data[j * self.rows..(j + 1) * self.rows]
    }

    /// The `n x n` identity.
    #[must_use]
    pub fn identity(n: usize) -> Self {
        let mut m = Self::square(n);
        for i in 0..n {
            m.set(i, i, T::ONE);
        }
        m
    }

    /// Transpose without conjugation, preserving all scalar channels.
    #[must_use]
    pub fn transpose(&self) -> Self {
        let mut out = Self::zeros(self.cols, self.rows);
        if self.data.is_empty() {
            return out;
        }
        for j in 0..self.cols {
            for i in 0..self.rows {
                out.set(j, i, self.get(i, j));
            }
        }
        out
    }
}

impl<T: Real> Matrix<T> {
    /// Matrix product `self * rhs`.
    ///
    /// Every accumulation goes through [`crate::reduce::dot_real`], which is the only
    /// sanctioned reduction path. A hand-rolled triple loop would
    /// be deterministic too, but routing through `reduce` keeps the rule
    /// mechanical rather than a thing each kernel remembers.
    ///
    /// The rows of a large product are formed in parallel. An element is one
    /// dot product and depends on nothing another thread computes, so the
    /// result is the bits the serial loop gives at any thread count.
    ///
    /// # Errors
    /// Returns [`QError::Numeric`] on a shape mismatch.
    pub fn matmul(&self, rhs: &Self) -> Result<Self> {
        if self.cols != rhs.rows {
            return Err(QError::Numeric {
                operation: "matmul".into(),
                message: format!(
                    "shape mismatch: {}x{} * {}x{}",
                    self.rows, self.cols, rhs.rows, rhs.cols
                ),
            });
        }
        let mut out = Self::zeros(self.rows, rhs.cols);
        if out.data.is_empty() {
            return Ok(out);
        }
        // Row of `self` gathered once, so the inner product is over contiguous
        // slices and the summation order is fixed by index.
        let product_row = |i: usize, row: &mut [T], into: &mut [T]| {
            for (k, r) in row.iter_mut().enumerate() {
                *r = self.get(i, k);
            }
            for (j, slot) in into.iter_mut().enumerate() {
                *slot = crate::reduce::dot_real(row, rhs.column(j));
            }
        };
        // Each element is one dot product of its own, so which thread forms it
        // cannot reach its bits: rows are shared out for a product large enough
        // to repay the dispatch, and a small one stays where it is called.
        let work = self.rows.saturating_mul(self.cols).saturating_mul(rhs.cols);
        if self.rows < 2 || work < PARALLEL_PRODUCT {
            let mut row = vec![T::ZERO; self.cols];
            let mut into = vec![T::ZERO; rhs.cols];
            for i in 0..self.rows {
                product_row(i, &mut row, &mut into);
                for (j, value) in into.iter().enumerate() {
                    out.set(i, j, *value);
                }
            }
            return Ok(out);
        }
        // Rows per task: enough arithmetic that the task outweighs its handling.
        let per_row = self.cols.saturating_mul(rhs.cols).max(1);
        let rows_per_task = (PARALLEL_PRODUCT / 8 / per_row).max(1);
        let rows: Vec<Vec<T>> = (0..self.rows)
            .into_par_iter()
            .with_min_len(rows_per_task)
            .map_init(
                || vec![T::ZERO; self.cols],
                |row, i| {
                    let mut into = vec![T::ZERO; rhs.cols];
                    product_row(i, row, &mut into);
                    into
                },
            )
            .collect();
        for (i, values) in rows.iter().enumerate() {
            for (j, value) in values.iter().enumerate() {
                out.set(i, j, *value);
            }
        }
        Ok(out)
    }

    /// Elementwise `self + factor * other`.
    /// Derivatives of both matrices and of `factor` are retained.
    ///
    /// # Errors
    /// Returns [`QError::Numeric`] on a shape mismatch.
    pub fn axpy(&self, factor: T, other: &Self) -> Result<Self> {
        if self.rows != other.rows || self.cols != other.cols {
            return Err(QError::Numeric {
                operation: "axpy".into(),
                message: "shape mismatch".into(),
            });
        }
        let data = self
            .data
            .iter()
            .zip(&other.data)
            .map(|(&a, &b)| a + factor * b)
            .collect();
        Self::from_col_major(self.rows, self.cols, data)
    }

    /// Squared Frobenius norm, smooth even at the zero matrix.
    #[must_use]
    pub fn norm_squared(&self) -> T {
        crate::reduce::dot_real(&self.data, &self.data)
    }

    /// Frobenius norm, via the deterministic reduction path.
    ///
    /// At a nonempty zero matrix this is not differentiable: dual channels
    /// follow scalar `sqrt` (and may be NaN), rather than inventing a derivative.
    /// The empty matrix has the constant norm zero in every channel.
    #[must_use]
    pub fn norm(&self) -> T {
        if self.data.is_empty() {
            T::ZERO
        } else {
            self.norm_squared().sqrt()
        }
    }
}

impl Matrix<f64> {
    /// Whether every element is finite.
    ///
    /// The linear-algebra entry points gate on this because their internal
    /// comparisons are exactly the kind NaN slips through: `max` ignores NaN
    /// operands and `>` is false for them, so a NaN input used to sail past
    /// both the symmetry check (which skips the diagonal) and the convergence
    /// test, and come back as `Ok` full of NaN.
    #[must_use]
    pub fn all_finite(&self) -> bool {
        self.data.iter().all(|v| v.is_finite())
    }

    /// Largest absolute element. `0.0` for an empty matrix.
    #[must_use]
    pub fn max_abs(&self) -> f64 {
        self.data.iter().fold(0.0_f64, |m, v| m.max(v.abs()))
    }

    /// Whether the matrix is symmetric to within `tol`.
    #[must_use]
    pub fn is_symmetric(&self, tol: f64) -> bool {
        if self.rows != self.cols {
            return false;
        }
        (0..self.rows).all(|i| (0..i).all(|j| (self.get(i, j) - self.get(j, i)).abs() <= tol))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn storage_is_column_major() {
        // Column-major means the first `rows` elements are the first column.
        let m = Matrix::from_col_major(2, 2, vec![1.0_f64, 2.0, 3.0, 4.0]).expect("shape");
        // These are exactly representable, so bitwise equality is the honest
        // comparison: the test is about *layout*, not arithmetic.
        assert_eq!(m.get(0, 0).to_bits(), 1.0_f64.to_bits());
        assert_eq!(m.get(1, 0).to_bits(), 2.0_f64.to_bits());
        assert_eq!(m.get(0, 1).to_bits(), 3.0_f64.to_bits());
        assert_eq!(m.get(1, 1).to_bits(), 4.0_f64.to_bits());
        assert_eq!(m.column(0), &[1.0, 2.0]);
    }

    /// A product large enough to be shared out over rows is, element for
    /// element, the dot product the serial loop forms, at any thread count:
    /// the inner dimension is past one reduction tile, so the fold tree is
    /// exercised too.
    #[test]
    fn a_shared_out_product_is_the_serial_one_to_the_bit() {
        let (rows, inner, cols) = (37, crate::reduce::TILE + 90, 29);
        assert!(rows * inner * cols >= PARALLEL_PRODUCT);
        let entry = |i: usize, j: usize, salt: f64| {
            let x = (i * 31 + j * 17) as f64 * 0.013 + salt;
            if (i + j).is_multiple_of(97) {
                1e12 * x.sin()
            } else {
                x.cos()
            }
        };
        let mut a = Matrix::zeros(rows, inner);
        let mut b = Matrix::zeros(inner, cols);
        for i in 0..rows {
            for k in 0..inner {
                a.set(i, k, entry(i, k, 0.3));
            }
        }
        for k in 0..inner {
            for j in 0..cols {
                b.set(k, j, entry(k, j, 1.7));
            }
        }
        let mut expected = Matrix::zeros(rows, cols);
        for i in 0..rows {
            let row: Vec<f64> = (0..inner).map(|k| a.get(i, k)).collect();
            for j in 0..cols {
                expected.set(i, j, crate::reduce::dot(&row, b.column(j)));
            }
        }
        for threads in [1usize, 3, 8] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .expect("pool");
            let got = pool.install(|| a.matmul(&b)).expect("product");
            for i in 0..rows {
                for j in 0..cols {
                    assert_eq!(
                        got.get(i, j).to_bits(),
                        expected.get(i, j).to_bits(),
                        "({i},{j}) at {threads} threads"
                    );
                }
            }
        }
    }

    #[test]
    fn matmul_matches_hand_computation() {
        let a = Matrix::from_col_major(2, 2, vec![1.0, 3.0, 2.0, 4.0]).expect("a"); // [[1,2],[3,4]]
        let b = Matrix::identity(2);
        assert_eq!(a.matmul(&b).expect("ab"), a);

        let c = a.matmul(&a).expect("aa"); // [[7,10],[15,22]]
        assert!((c.get(0, 0) - 7.0).abs() < 1e-12);
        assert!((c.get(0, 1) - 10.0).abs() < 1e-12);
        assert!((c.get(1, 0) - 15.0).abs() < 1e-12);
        assert!((c.get(1, 1) - 22.0).abs() < 1e-12);
    }

    #[test]
    fn transpose_round_trips() {
        let a = Matrix::from_col_major(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).expect("a");
        assert_eq!(a.transpose().transpose(), a);
    }

    #[test]
    fn shape_mismatch_is_an_error_not_a_panic() {
        let a = Matrix::<f64>::zeros(2, 3);
        let b = Matrix::<f64>::zeros(2, 3);
        assert_eq!(a.matmul(&b).expect_err("must fail").code(), "NUMERIC");
    }
}
