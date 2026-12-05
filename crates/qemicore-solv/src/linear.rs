//! Dense factorisations for the continuum solvers: Cholesky for the
//! symmetric surface Coulomb matrix, LU for the non-symmetric IEF-PCM matrix.
//!
//! `qemicore-tensor` offers a symmetric eigensolver and no linear solve. The
//! surface matrix is symmetric positive definite by construction — it is the
//! Coulomb self-energy of distinct Gaussian charges, with a diagonal that the
//! switching function only increases — so the right tool is `S = L Lᵀ`: a
//! third of the work of an eigendecomposition, and a failed pivot is itself
//! the diagnosis that the matrix was not what the model promised.
//!
//! Both factorisations share their work over the pool where a step is large
//! enough to pay for it, in an order of operations that does not depend on
//! the sharing: the Cholesky factor a column at a time, each row computing
//! its own entry of the column, and the LU elimination a pivot at a time,
//! each row below eliminated on its own. Every entry is formed by the
//! expression, in the order, of the serial sweep, so the factors are that
//! sweep's bits at any thread count. (Serial, a cavity of 1877 elements took
//! 0.5 s to factorise and one of 4096 ten times that, beside a reaction
//! field whose every other stage already ran on the pool.) The triangular
//! solves are serial: one is `n²`, and the callers that want `n` of them run
//! one a task.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use rayon::prelude::*;

/// Multiply–subtract operations of one factorisation step above which the
/// step is shared over the pool. A performance constant: it reaches no
/// number.
const PARALLEL_WORK: usize = 1 << 15;

/// The lower-triangular factor of a symmetric positive-definite matrix,
/// stored row-major in full square storage.
#[derive(Debug, Clone)]
pub(crate) struct Cholesky {
    n: usize,
    lower: Vec<f64>,
}

impl Cholesky {
    /// Factorise the `n × n` matrix in `matrix` (row-major; only the lower
    /// triangle is read), consuming it as the factor's storage.
    ///
    /// # Errors
    /// Returns [`QError::Numeric`] at the first pivot that is not positive
    /// and finite, naming it, and [`QError::Cancelled`] on cancellation.
    pub(crate) fn factor(ctx: &Ctx, mut matrix: Vec<f64>, n: usize) -> Result<Self> {
        if matrix.len() != n * n {
            return Err(QError::Internal {
                location: "solv::linear::factor".into(),
                message: format!("{} entries cannot be a {n}x{n} matrix", matrix.len()),
            });
        }
        // Column by column: once the pivot of column `j` is known, every
        // entry below it is its own row's affair — `(A_ij − Σ_{k<j} L_ik
        // L_jk)/L_jj`, from entries of row `i` and row `j` that earlier
        // columns finished — so the rows share the column out. Each entry is
        // the expression the row-by-row sweep evaluates, its sum in the same
        // order, so the factor is that sweep's to the bit at any thread
        // count; the tests keep the sweep to say so.
        for j in 0..n {
            if j % 32 == 0 {
                ctx.check_cancelled()?;
            }
            let (above, below) = matrix.split_at_mut((j + 1) * n);
            let row = &mut above[(j * n)..];
            let mut pivot = row[j];
            for value in &row[..j] {
                pivot -= value * value;
            }
            if !(pivot.is_finite() && pivot > 0.0) {
                return Err(QError::Numeric {
                    operation: "cholesky".into(),
                    message: format!(
                        "pivot {j} of {n} is {pivot:e}: the surface Coulomb matrix is not \
                         positive definite"
                    ),
                });
            }
            let diagonal = pivot.sqrt();
            row[j] = diagonal;
            let head = &row[..j];
            let entry = |other: &mut [f64]| {
                let mut sum = other[j];
                for (a, b) in other[..j].iter().zip(head) {
                    sum -= a * b;
                }
                other[j] = sum / diagonal;
            };
            if (n - j - 1) * j >= PARALLEL_WORK {
                below.par_chunks_exact_mut(n).for_each(entry);
            } else {
                below.chunks_exact_mut(n).for_each(entry);
            }
        }
        Ok(Self { n, lower: matrix })
    }

    /// Dimension of the factorised matrix.
    #[cfg(test)]
    pub(crate) fn dimension(&self) -> usize {
        self.n
    }

    /// Solve `S x = b` in place: forward then backward substitution.
    pub(crate) fn solve(&self, rhs: &mut [f64]) {
        let n = self.n;
        debug_assert_eq!(rhs.len(), n);
        for i in 0..n {
            let row = &self.lower[(i * n)..=(i * n + i)];
            let mut sum = rhs[i];
            for (l, x) in row[..i].iter().zip(&rhs[..i]) {
                sum -= l * x;
            }
            rhs[i] = sum / row[i];
        }
        for i in (0..n).rev() {
            let (head, tail) = rhs.split_at_mut(i + 1);
            let mut sum = head[i];
            // Column i of the factor below the diagonal, one entry per row.
            for (offset, x) in tail.iter().enumerate() {
                sum -= self.lower[(i + 1 + offset) * n + i] * x;
            }
            head[i] = sum / self.lower[i * n + i];
        }
    }
}

/// The LU factorisation, with partial pivoting, of a general square matrix,
/// stored row-major in full square storage.
///
/// The IEF-PCM matrix of [`crate::ief`] is not symmetric, so the Cholesky
/// factor above does not apply to it. Rows are exchanged whole, as LAPACK's
/// `getrf` does, and [`Lu::solve`] replays the exchanges on the right-hand
/// side before the two triangular sweeps.
#[derive(Debug, Clone)]
pub(crate) struct Lu {
    n: usize,
    factors: Vec<f64>,
    pivots: Vec<usize>,
}

impl Lu {
    /// Factorise the `n × n` matrix in `matrix` (row-major), consuming it as
    /// the factors' storage: `L` (unit diagonal, not stored) below the
    /// diagonal, `U` on and above it.
    ///
    /// # Errors
    /// Returns [`QError::Numeric`] at the first column whose largest
    /// remaining entry is zero or not finite, naming it, and
    /// [`QError::Cancelled`] on cancellation.
    pub(crate) fn factor(ctx: &Ctx, mut matrix: Vec<f64>, n: usize) -> Result<Self> {
        if matrix.len() != n * n {
            return Err(QError::Internal {
                location: "solv::linear::lu".into(),
                message: format!("{} entries cannot be a {n}x{n} matrix", matrix.len()),
            });
        }
        let mut pivots = Vec::with_capacity(n);
        for k in 0..n {
            if k % 32 == 0 {
                ctx.check_cancelled()?;
            }
            let mut pivot_row = k;
            let mut largest = matrix[k * n + k].abs();
            for i in (k + 1)..n {
                let value = matrix[i * n + k].abs();
                if value > largest {
                    largest = value;
                    pivot_row = i;
                }
            }
            if !(largest.is_finite() && largest > 0.0) {
                return Err(QError::Numeric {
                    operation: "lu".into(),
                    message: format!(
                        "column {k} of {n} has no usable pivot ({largest:e}): the matrix is \
                         singular or not finite"
                    ),
                });
            }
            if pivot_row != k {
                for j in 0..n {
                    matrix.swap(k * n + j, pivot_row * n + j);
                }
            }
            pivots.push(pivot_row);
            let (upper, lower) = matrix.split_at_mut((k + 1) * n);
            let row_k = &upper[(k * n)..];
            let pivot = row_k[k];
            // Each row below the pivot is eliminated on its own, from the
            // pivot row alone: shared out, every entry is what the serial
            // sweep computes.
            let eliminate = |row: &mut [f64]| {
                let multiplier = row[k] / pivot;
                row[k] = multiplier;
                if multiplier != 0.0 {
                    for (target, source) in row[(k + 1)..].iter_mut().zip(&row_k[(k + 1)..]) {
                        *target -= multiplier * source;
                    }
                }
            };
            if (n - k - 1) * (n - k - 1) >= PARALLEL_WORK {
                lower.par_chunks_exact_mut(n).for_each(eliminate);
            } else {
                lower.chunks_exact_mut(n).for_each(eliminate);
            }
        }
        Ok(Self {
            n,
            factors: matrix,
            pivots,
        })
    }

    /// Solve `M x = b` in place.
    pub(crate) fn solve(&self, rhs: &mut [f64]) {
        let n = self.n;
        debug_assert_eq!(rhs.len(), n);
        for (k, &pivot_row) in self.pivots.iter().enumerate() {
            rhs.swap(k, pivot_row);
        }
        for i in 0..n {
            let row = &self.factors[(i * n)..(i * n + i)];
            let mut sum = rhs[i];
            for (l, x) in row.iter().zip(&rhs[..i]) {
                sum -= l * x;
            }
            rhs[i] = sum;
        }
        for i in (0..n).rev() {
            let row = &self.factors[(i * n)..((i + 1) * n)];
            let (head, tail) = rhs.split_at_mut(i + 1);
            let mut sum = head[i];
            for (u, x) in row[(i + 1)..].iter().zip(tail.iter()) {
                sum -= u * x;
            }
            head[i] = sum / row[i];
        }
    }

    /// Solve `Mᵀ x = b` in place with the same factors.
    ///
    /// `P M = L U` gives `Mᵀ = Uᵀ Lᵀ P`, so the sweeps run the other way:
    /// forward through `Uᵀ`, backward through the unit-diagonal `Lᵀ`, and the
    /// row exchanges undone last, in reverse order. The IEF-PCM gradient needs
    /// it for the left vector `M⁻ᵀ S⁻¹ V` of its adjoint.
    pub(crate) fn solve_transposed(&self, rhs: &mut [f64]) {
        let n = self.n;
        debug_assert_eq!(rhs.len(), n);
        for i in 0..n {
            let mut sum = rhs[i];
            for (k, value) in rhs[..i].iter().enumerate() {
                sum -= self.factors[k * n + i] * value;
            }
            rhs[i] = sum / self.factors[i * n + i];
        }
        for i in (0..n).rev() {
            let mut sum = rhs[i];
            for (k, value) in rhs.iter().enumerate().skip(i + 1) {
                sum -= self.factors[k * n + i] * value;
            }
            rhs[i] = sum;
        }
        for (k, &pivot_row) in self.pivots.iter().enumerate().rev() {
            rhs.swap(k, pivot_row);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A matrix with a known inverse: the Hilbert-like kernel is avoided on
    /// purpose (ill-conditioned); this is `A_ij = min(i, j) + 1`, whose
    /// inverse is the tridiagonal second-difference matrix, so the solution of
    /// `A x = b` is available in closed form.
    #[test]
    fn solves_a_system_with_a_closed_form_inverse() {
        let n = 9;
        let mut matrix = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                matrix[i * n + j] = (i.min(j) + 1) as f64;
            }
        }
        let rhs: Vec<f64> = (0..n).map(|i| 0.3 + (i as f64).sin()).collect();
        let factor = Cholesky::factor(&Ctx::new(), matrix, n).unwrap();
        assert_eq!(factor.dimension(), n);
        let mut x = rhs.clone();
        factor.solve(&mut x);
        // A⁻¹ = tridiag(−1, 2, −1) with the last diagonal entry 1.
        for i in 0..n {
            let mut expected = if i + 1 == n { rhs[i] } else { 2.0 * rhs[i] };
            if i > 0 {
                expected -= rhs[i - 1];
            }
            if i + 1 < n {
                expected -= rhs[i + 1];
            }
            assert!(
                (x[i] - expected).abs() < 1e-12,
                "{i}: {} vs {expected}",
                x[i]
            );
        }
    }

    /// The factorisations as they were written first, one row or one pivot
    /// at a time on one thread: the oracle of the shared ones.
    fn serial_cholesky(mut matrix: Vec<f64>, n: usize) -> Vec<f64> {
        for i in 0..n {
            let (above, rest) = matrix.split_at_mut(i * n);
            let row = &mut rest[..n];
            for j in 0..i {
                let other = &above[(j * n)..=(j * n + j)];
                let mut sum = row[j];
                for (a, b) in row[..j].iter().zip(&other[..j]) {
                    sum -= a * b;
                }
                row[j] = sum / other[j];
            }
            let mut pivot = row[i];
            for value in &row[..i] {
                pivot -= value * value;
            }
            row[i] = pivot.sqrt();
        }
        matrix
    }

    fn serial_lu(mut matrix: Vec<f64>, n: usize) -> (Vec<f64>, Vec<usize>) {
        let mut pivots = Vec::new();
        for k in 0..n {
            let mut pivot_row = k;
            let mut largest = matrix[k * n + k].abs();
            for i in (k + 1)..n {
                let value = matrix[i * n + k].abs();
                if value > largest {
                    largest = value;
                    pivot_row = i;
                }
            }
            if pivot_row != k {
                for j in 0..n {
                    matrix.swap(k * n + j, pivot_row * n + j);
                }
            }
            pivots.push(pivot_row);
            let (upper, lower) = matrix.split_at_mut((k + 1) * n);
            let row_k = &upper[(k * n)..];
            let pivot = row_k[k];
            for row in lower.chunks_exact_mut(n) {
                let multiplier = row[k] / pivot;
                row[k] = multiplier;
                if multiplier != 0.0 {
                    for (target, source) in row[(k + 1)..].iter_mut().zip(&row_k[(k + 1)..]) {
                        *target -= multiplier * source;
                    }
                }
            }
        }
        (matrix, pivots)
    }

    /// Large enough that most steps are shared over the pool.
    #[test]
    fn the_shared_factorisations_are_the_serial_sweeps_bit_for_bit() {
        let n = 420;
        let mut spd = vec![0.0; n * n];
        let mut general = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                let distance = (i as f64 - j as f64).abs();
                spd[i * n + j] = (-distance / 7.0).exp() + if i == j { 0.5 } else { 0.0 };
                general[i * n + j] = ((i * 37 + j * 11) % 23) as f64 / 23.0 - 0.4
                    + if (i + 5) % n == j { 3.0 } else { 0.0 };
            }
        }
        let lower_bits = |factor: &[f64]| -> Vec<u64> {
            (0..n)
                .flat_map(|i| (0..=i).map(move |j| (i, j)))
                .map(|(i, j)| factor[i * n + j].to_bits())
                .collect()
        };
        let serial = serial_cholesky(spd.clone(), n);
        let (serial_factors, serial_pivots) = serial_lu(general.clone(), n);
        for threads in [1, 3, 8] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            let (cholesky, lu) = pool.install(|| {
                (
                    Cholesky::factor(&Ctx::new(), spd.clone(), n).unwrap(),
                    Lu::factor(&Ctx::new(), general.clone(), n).unwrap(),
                )
            });
            assert_eq!(
                lower_bits(&cholesky.lower),
                lower_bits(&serial),
                "{threads}"
            );
            assert_eq!(lu.pivots, serial_pivots, "{threads}");
            assert!(
                lu.factors
                    .iter()
                    .zip(&serial_factors)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "{threads}"
            );
        }
    }

    #[test]
    fn an_indefinite_matrix_is_refused_at_its_pivot() {
        let error = Cholesky::factor(&Ctx::new(), vec![1.0, 2.0, 2.0, 1.0], 2).unwrap_err();
        assert_eq!(error.code(), "NUMERIC");
        assert!(error.to_string().contains("pivot 1"));
    }

    /// A non-symmetric system whose solution is known by construction, with a
    /// zero leading entry so that it cannot be solved without exchanging rows.
    #[test]
    fn lu_solves_a_system_that_needs_pivoting() {
        let n = 7;
        let mut matrix = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                matrix[i * n + j] =
                    ((3 * i + 5 * j) % 11) as f64 - 4.0 + if i == j { 0.5 } else { 0.0 };
            }
        }
        matrix[0] = 0.0;
        let exact: Vec<f64> = (0..n).map(|i| 1.0 - 0.3 * i as f64).collect();
        let rhs: Vec<f64> = (0..n)
            .map(|i| (0..n).map(|j| matrix[i * n + j] * exact[j]).sum())
            .collect();
        let factor = Lu::factor(&Ctx::new(), matrix, n).unwrap();
        let mut x = rhs;
        factor.solve(&mut x);
        for (got, want) in x.iter().zip(&exact) {
            assert!((got - want).abs() < 1e-12, "{got} vs {want}");
        }
        // The two-by-two exchange matrix is its own inverse.
        let swap = Lu::factor(&Ctx::new(), vec![0.0, 1.0, 1.0, 0.0], 2).unwrap();
        let mut y = vec![2.0, -3.0];
        swap.solve(&mut y);
        assert_eq!(y, vec![-3.0, 2.0]);
    }

    /// The transposed solve against an explicit transpose of the same
    /// pivoting system.
    #[test]
    fn lu_solves_the_transposed_system() {
        let n = 7;
        let mut matrix = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                matrix[i * n + j] =
                    ((3 * i + 5 * j) % 11) as f64 - 4.0 + if i == j { 0.5 } else { 0.0 };
            }
        }
        matrix[0] = 0.0;
        let exact: Vec<f64> = (0..n).map(|i| 0.7 - 0.2 * i as f64).collect();
        // b = Mᵀ x.
        let rhs: Vec<f64> = (0..n)
            .map(|j| (0..n).map(|i| matrix[i * n + j] * exact[i]).sum())
            .collect();
        let factor = Lu::factor(&Ctx::new(), matrix, n).unwrap();
        let mut x = rhs;
        factor.solve_transposed(&mut x);
        for (got, want) in x.iter().zip(&exact) {
            assert!((got - want).abs() < 1e-12, "{got} vs {want}");
        }
    }

    #[test]
    fn lu_refuses_a_singular_matrix_and_honours_cancellation() {
        let error = Lu::factor(&Ctx::new(), vec![1.0, 2.0, 2.0, 4.0], 2).unwrap_err();
        assert_eq!(error.code(), "NUMERIC");
        assert!(error.to_string().contains("column 1"));
        let ctx = Ctx::new();
        ctx.cancel_token().cancel();
        assert_eq!(
            Lu::factor(&ctx, vec![1.0], 1).unwrap_err().code(),
            "CANCELLED"
        );
    }

    #[test]
    fn cancellation_stops_the_factorisation() {
        let ctx = Ctx::new();
        ctx.cancel_token().cancel();
        let error = Cholesky::factor(&ctx, vec![1.0], 1).unwrap_err();
        assert_eq!(error.code(), "CANCELLED");
    }
}
