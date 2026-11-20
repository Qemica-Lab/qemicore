//! Small dense complex linear algebra shared by the Wannier modules.
//!
//! Every matrix here is a few bands or Wannier functions wide, so the loops
//! are plain serial folds in index order: deterministic at any thread count
//! and cheap next to the plane-wave work around them. Eigenproblems go to the
//! tensor layer's Hermitian Jacobi solver, which demands an exactly Hermitian
//! input; [`hermitise`] supplies one from a matrix that is Hermitian up to
//! rounding.

use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_tensor::{complex::Complex, hermitian};

pub(crate) use crate::CMatrix;

pub(crate) fn invalid(field: &str, message: impl Into<String>) -> QError {
    QError::InvalidInput {
        field: field.into(),
        message: message.into(),
    }
}

pub(crate) fn unsupported(what: impl Into<String>, hint: &str) -> QError {
    QError::Unsupported {
        what: what.into(),
        hint: Some(hint.into()),
    }
}

pub(crate) fn numeric(operation: &str, message: impl Into<String>) -> QError {
    QError::Numeric {
        operation: operation.into(),
        message: message.into(),
    }
}

pub(crate) fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    (a[0] * b[0] + a[1] * b[1]) + a[2] * b[2]
}

/// `a · b`.
pub(crate) fn mul(a: &CMatrix, b: &CMatrix) -> CMatrix {
    debug_assert_eq!(a.cols(), b.rows());
    let (rows, inner, cols) = (a.rows(), a.cols(), b.cols());
    let (left, right) = (a.as_slice(), b.as_slice());
    let mut out = vec![Complex::ZERO; rows * cols];
    for j in 0..cols {
        for i in 0..rows {
            let mut total = Complex::ZERO;
            for k in 0..inner {
                total += left[k * rows + i] * right[j * inner + k];
            }
            out[j * rows + i] = total;
        }
    }
    CMatrix::from_col_major(rows, cols, out).unwrap_or_else(|_| CMatrix::zeros(rows, cols))
}

/// `a† · b` without forming the adjoint.
pub(crate) fn adjoint_mul(a: &CMatrix, b: &CMatrix) -> CMatrix {
    debug_assert_eq!(a.rows(), b.rows());
    let (rows, inner, cols) = (a.cols(), a.rows(), b.cols());
    let (left, right) = (a.as_slice(), b.as_slice());
    let mut out = vec![Complex::ZERO; rows * cols];
    for j in 0..cols {
        for i in 0..rows {
            let mut total = Complex::ZERO;
            for k in 0..inner {
                total += left[i * inner + k].conj() * right[j * inner + k];
            }
            out[j * rows + i] = total;
        }
    }
    CMatrix::from_col_major(rows, cols, out).unwrap_or_else(|_| CMatrix::zeros(rows, cols))
}

/// The exactly Hermitian matrix `(a + a†)/2`.
pub(crate) fn hermitise(a: &CMatrix) -> CMatrix {
    let n = a.rows();
    let mut out = CMatrix::zeros(n, n);
    for i in 0..n {
        out.set(i, i, Complex::real(a.get(i, i).re));
        for j in 0..i {
            let value = (a.get(i, j) + a.get(j, i).conj()).scale(0.5);
            out.set(i, j, value);
            out.set(j, i, value.conj());
        }
    }
    out
}

/// Squared Frobenius norm.
pub(crate) fn norm_sqr(a: &CMatrix) -> f64 {
    let mut total = 0.0;
    for z in a.as_slice() {
        total += z.norm_sqr();
    }
    total
}

/// Largest deviation of `a† a` from the identity.
pub(crate) fn unitarity_defect(a: &CMatrix) -> f64 {
    let gram = adjoint_mul(a, a);
    let mut worst: f64 = 0.0;
    for j in 0..gram.cols() {
        for i in 0..gram.rows() {
            let target = if i == j { 1.0 } else { 0.0 };
            let z = gram.get(i, j);
            worst = worst.max((z.re - target).abs()).max(z.im.abs());
        }
    }
    worst
}

/// Ascending eigenpairs of a matrix that is Hermitian up to rounding.
pub(crate) fn eigh(ctx: &Ctx, a: &CMatrix) -> Result<(Vec<f64>, CMatrix)> {
    hermitian::eigh(ctx, &hermitise(a))
}

/// `v f(λ) v†` for eigenpairs `(λ, v)`.
pub(crate) fn rebuild(
    values: &[f64],
    vectors: &CMatrix,
    function: impl Fn(f64) -> Complex,
) -> CMatrix {
    let n = vectors.rows();
    let mapped: Vec<Complex> = values.iter().map(|&x| function(x)).collect();
    let mut out = CMatrix::zeros(n, n);
    for j in 0..n {
        for i in 0..n {
            let mut total = Complex::ZERO;
            for (k, weight) in mapped.iter().enumerate() {
                total += vectors.get(i, k) * *weight * vectors.get(j, k).conj();
            }
            out.set(i, j, total);
        }
    }
    out
}

/// Löwdin orthonormalisation `a (a† a)^{-1/2}` of the columns of `a`.
///
/// # Errors
/// Refuses columns whose Gram matrix has an eigenvalue below `floor`: the
/// trial functions are then linearly dependent inside the band subspace and
/// no gauge follows from them.
pub(crate) fn lowdin(ctx: &Ctx, a: &CMatrix, floor: f64, field: &str) -> Result<CMatrix> {
    let gram = adjoint_mul(a, a);
    let (values, vectors) = eigh(ctx, &gram)?;
    let smallest = values.first().copied().unwrap_or(1.0);
    if !smallest.is_finite() || smallest < floor {
        return Err(invalid(
            field,
            format!(
                "the trial functions are linearly dependent inside the band subspace (smallest overlap eigenvalue {smallest:e}, floor {floor:e}); choose trial functions that resemble the bands"
            ),
        ));
    }
    let inverse_root = rebuild(&values, &vectors, |x| Complex::real(1.0 / x.sqrt()));
    Ok(mul(a, &inverse_root))
}

/// `exp(w)` of an anti-Hermitian matrix `w`, unitary to rounding: `i w` is
/// Hermitian, so `exp(w) = v exp(−iλ) v†` from its eigenpairs.
pub(crate) fn exp_antihermitian(ctx: &Ctx, w: &CMatrix) -> Result<CMatrix> {
    let n = w.rows();
    let mut generator = CMatrix::zeros(n, n);
    for j in 0..n {
        for i in 0..n {
            generator.set(i, j, Complex::I * w.get(i, j));
        }
    }
    let (values, vectors) = eigh(ctx, &generator)?;
    Ok(rebuild(&values, &vectors, |x| {
        Complex::new(x.cos(), -x.sin())
    }))
}

/// Solve the small real linear system `a x = b` by Gaussian elimination with
/// partial pivoting; `None` when a pivot falls below `floor` times the largest
/// entry of the matrix.
#[allow(clippy::needless_range_loop)] // Elimination indexes rows and columns of the same small matrix.
pub(crate) fn solve_real(mut a: Vec<Vec<f64>>, mut b: Vec<f64>, floor: f64) -> Option<Vec<f64>> {
    let n = b.len();
    let scale = a
        .iter()
        .flatten()
        .fold(0.0_f64, |largest, x| largest.max(x.abs()));
    if scale == 0.0 {
        return None;
    }
    for column in 0..n {
        let pivot =
            (column..n).max_by(|&p, &q| a[p][column].abs().total_cmp(&a[q][column].abs()))?;
        if a[pivot][column].abs() <= floor * scale {
            return None;
        }
        a.swap(column, pivot);
        b.swap(column, pivot);
        for row in column + 1..n {
            let factor = a[row][column] / a[column][column];
            for k in column..n {
                a[row][k] -= factor * a[column][k];
            }
            b[row] -= factor * b[column];
        }
    }
    let mut x = vec![0.0; n];
    for row in (0..n).rev() {
        let mut total = b[row];
        for k in row + 1..n {
            total -= a[row][k] * x[k];
        }
        x[row] = total / a[row][row];
    }
    Some(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(n: usize, seed: f64) -> CMatrix {
        let mut out = CMatrix::zeros(n, n);
        for j in 0..n {
            for i in 0..n {
                let x = (i * n + j) as f64 + seed;
                out.set(i, j, Complex::new((1.3 * x).sin(), (0.7 * x + 0.2).cos()));
            }
        }
        out
    }

    #[test]
    fn lowdin_columns_are_orthonormal_and_span_the_same_space() {
        let ctx = Ctx::new();
        let a = sample(4, 0.3);
        let u = lowdin(&ctx, &a, 1e-10, "test").unwrap();
        assert!(unitarity_defect(&u) < 1e-12);
        // a = u (a†a)^{1/2}: u† a is Hermitian positive definite.
        let h = adjoint_mul(&u, &a);
        for i in 0..4 {
            for j in 0..4 {
                let d = h.get(i, j) - h.get(j, i).conj();
                assert!(d.abs() < 1e-12);
            }
        }
    }

    #[test]
    fn the_exponential_of_an_antihermitian_matrix_is_unitary_and_matches_its_series() {
        let ctx = Ctx::new();
        let a = sample(3, 1.1);
        let mut w = CMatrix::zeros(3, 3);
        for i in 0..3 {
            for j in 0..3 {
                w.set(i, j, (a.get(i, j) - a.get(j, i).conj()).scale(0.05));
            }
        }
        let e = exp_antihermitian(&ctx, &w).unwrap();
        assert!(unitarity_defect(&e) < 1e-13);
        // Independent reference: the Taylor series, summed to convergence.
        let mut series = CMatrix::identity(3);
        let mut term = CMatrix::identity(3);
        for order in 1..30 {
            term = mul(&term, &w);
            for z in 0..9 {
                let (i, j) = (z / 3, z % 3);
                let scaled = term.get(i, j).scale(1.0 / f64::from(order));
                term.set(i, j, scaled);
                series.set(i, j, series.get(i, j) + scaled);
            }
        }
        for i in 0..3 {
            for j in 0..3 {
                assert!((e.get(i, j) - series.get(i, j)).abs() < 1e-13);
            }
        }
    }

    #[test]
    fn dependent_trial_functions_are_refused() {
        let ctx = Ctx::new();
        let mut a = sample(3, 0.0);
        for i in 0..3 {
            a.set(i, 2, a.get(i, 0));
        }
        assert!(lowdin(&ctx, &a, 1e-10, "test").is_err());
    }

    #[test]
    fn the_small_real_solver_inverts_a_known_system_and_reports_singularity() {
        let x = solve_real(vec![vec![2.0, 1.0], vec![1.0, 3.0]], vec![5.0, 10.0], 1e-12).unwrap();
        assert!((x[0] - 1.0).abs() < 1e-14 && (x[1] - 3.0).abs() < 1e-14);
        assert!(solve_real(vec![vec![1.0, 2.0], vec![2.0, 4.0]], vec![1.0, 2.0], 1e-12).is_none());
    }
}
