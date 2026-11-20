//! Cholesky factorisation and triangular solves on a packed lower triangle.
//!
//! Row `i` of the lower triangle occupies `i(i+1)/2 .. i(i+1)/2 + i + 1`, so
//! every inner product below runs over contiguous memory. Serial throughout:
//! the result is a pure function of the input in a fixed operation order,
//! which is the determinism contract at no cost in bookkeeping.
//!
//! A pivot is accepted only when it exceeds `n·ε` times the diagonal entry it
//! came from. A pivot that is positive by rounding alone would otherwise
//! divide the rest of its column by a number with no correct digit, and the
//! factor would "succeed" on a matrix that is singular to working precision.

use qemicore_common::Result;
use qemicore_common::ctx::Ctx;

/// Entries in a packed lower triangle of order `n`.
#[must_use]
pub const fn packed_len(n: usize) -> usize {
    n * (n + 1) / 2
}

/// Offset of row `i` in a packed lower triangle.
#[must_use]
pub const fn row(i: usize) -> usize {
    i * (i + 1) / 2
}

/// Factor a packed symmetric matrix in place into its lower Cholesky factor.
///
/// Returns `false`, leaving the storage in an unspecified state, when the
/// matrix is not positive definite to working precision: a pivot at or below
/// `n·ε` times its diagonal entry, or a non-finite one.
///
/// # Errors
/// Propagates cancellation, checked once per row.
pub fn factor(ctx: &Ctx, matrix: &mut [f64], n: usize) -> Result<bool> {
    debug_assert_eq!(matrix.len(), packed_len(n));
    let tolerance = n as f64 * f64::EPSILON;
    for i in 0..n {
        ctx.check_cancelled()?;
        let (head, tail) = matrix.split_at_mut(row(i));
        let current = &mut tail[..=i];
        for j in 0..i {
            let other = &head[row(j)..=row(j) + j];
            let mut sum = current[j];
            for k in 0..j {
                sum -= current[k] * other[k];
            }
            current[j] = sum / other[j];
        }
        let diagonal = current[i];
        let mut pivot = diagonal;
        for value in &current[..i] {
            pivot -= value * value;
        }
        if !(pivot.is_finite() && pivot > tolerance * diagonal) {
            return Ok(false);
        }
        current[i] = pivot.sqrt();
    }
    Ok(true)
}

/// Solve `L z = b` in place.
pub fn forward(factor: &[f64], n: usize, b: &mut [f64]) {
    for i in 0..n {
        let current = &factor[row(i)..=row(i) + i];
        let mut sum = b[i];
        for k in 0..i {
            sum -= current[k] * b[k];
        }
        b[i] = sum / current[i];
    }
}

/// Solve `Lᵀ x = b` in place.
pub fn backward(factor: &[f64], n: usize, b: &mut [f64]) {
    for i in (0..n).rev() {
        let current = &factor[row(i)..=row(i) + i];
        let value = b[i] / current[i];
        b[i] = value;
        for k in 0..i {
            b[k] -= current[k] * value;
        }
    }
}

/// `ln det A = 2 Σ ln Lᵢᵢ`.
#[must_use]
pub fn log_determinant(factor: &[f64], n: usize) -> f64 {
    let mut sum = 0.0;
    for i in 0..n {
        sum += factor[row(i) + i].ln();
    }
    2.0 * sum
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pack(dense: &[Vec<f64>]) -> Vec<f64> {
        let mut packed = Vec::new();
        for (i, line) in dense.iter().enumerate() {
            packed.extend_from_slice(&line[..=i]);
        }
        packed
    }

    /// A 3×3 matrix whose factor is known by hand: `L = [[2],[1,3],[-1,2,1]]`.
    #[test]
    fn a_known_factor_is_recovered_and_solves() {
        let l = [[2.0, 0.0, 0.0], [1.0, 3.0, 0.0], [-1.0, 2.0, 1.0]];
        let mut a = vec![vec![0.0; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                a[i][j] = (0..3).map(|k| l[i][k] * l[j][k]).sum();
            }
        }
        let mut packed = pack(&a);
        assert!(factor(&Ctx::new(), &mut packed, 3).unwrap());
        let expected = [2.0, 1.0, 3.0, -1.0, 2.0, 1.0];
        for (got, want) in packed.iter().zip(expected) {
            assert!((got - want).abs() < 1e-14);
        }
        assert!((log_determinant(&packed, 3) - 36.0_f64.ln()).abs() < 1e-14);

        let x = [0.5, -2.0, 3.0];
        let mut b: Vec<f64> = (0..3)
            .map(|i| (0..3).map(|j| a[i][j] * x[j]).sum())
            .collect();
        forward(&packed, 3, &mut b);
        backward(&packed, 3, &mut b);
        for (got, want) in b.iter().zip(x) {
            assert!((got - want).abs() < 1e-13);
        }
    }

    /// Rank deficiency and indefiniteness are reported, not factored.
    #[test]
    fn singular_and_indefinite_matrices_are_reported() {
        let singular = vec![vec![1.0, 1.0], vec![1.0, 1.0]];
        assert!(!factor(&Ctx::new(), &mut pack(&singular), 2).unwrap());
        let indefinite = vec![vec![1.0, 2.0], vec![2.0, 1.0]];
        assert!(!factor(&Ctx::new(), &mut pack(&indefinite), 2).unwrap());
        let nan = vec![vec![f64::NAN]];
        assert!(!factor(&Ctx::new(), &mut pack(&nan), 1).unwrap());
    }

    #[test]
    fn cancellation_stops_the_factorisation() {
        let ctx = Ctx::new();
        ctx.cancel_token().cancel();
        let error = factor(&ctx, &mut [1.0], 1).unwrap_err();
        assert_eq!(error.code(), "CANCELLED");
    }
}
