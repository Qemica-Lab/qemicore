//! The generalized Wolfsberg–Helmholz guess.
//!
//! ```text
//! F_ii = H_ii
//! F_ij = ½ k S_ij (H_ii + H_jj),   k = 1.75
//! ```
//!
//! The bare core Hamiltonian describes an electron in the field of the nuclei
//! with no other electrons present, so its off-diagonal coupling is far too
//! strong. GWH damps that coupling by the overlap, which is a crude stand-in for
//! the screening the core guess omits. It is not variational and means nothing
//! on its own — it exists purely to start the iteration in the right basin.

use qemicore_common::{QError, Result};
use qemicore_tensor::dense::Matrix;

/// The empirical GWH scaling constant, unchanged since Wolfsberg and Helmholz
/// (1952). It is not fitted here and not a tunable: changing it changes which
/// SCF solution is found, which is a determinism-relevant choice, not a knob.
pub const K: f64 = 1.75;

/// Build the GWH matrix from the core Hamiltonian and the overlap.
///
/// # Errors
/// Returns [`QError::Numeric`] if the matrices disagree in shape.
pub fn build(h_core: &Matrix<f64>, overlap: &Matrix<f64>) -> Result<Matrix<f64>> {
    let n = h_core.rows();
    if overlap.rows() != n || overlap.cols() != n || h_core.cols() != n {
        return Err(QError::Numeric {
            operation: "guess/gwh".into(),
            message: "core Hamiltonian and overlap must be the same square shape".into(),
        });
    }

    let mut f = Matrix::zeros(n, n);
    for i in 0..n {
        f.set(i, i, h_core.get(i, i));
        for j in 0..i {
            let value = 0.5 * K * overlap.get(i, j) * (h_core.get(i, i) + h_core.get(j, j));
            f.set(i, j, value);
            f.set(j, i, value);
        }
    }
    Ok(f)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn matrices() -> (Matrix<f64>, Matrix<f64>) {
        let h = Matrix::from_col_major(2, 2, vec![-2.0, -0.9, -0.9, -1.5]).expect("h");
        let s = Matrix::from_col_major(2, 2, vec![1.0, 0.3, 0.3, 1.0]).expect("s");
        (h, s)
    }

    #[test]
    fn diagonal_is_taken_from_the_core_hamiltonian() {
        let (h, s) = matrices();
        let f = build(&h, &s).expect("gwh");
        assert!((f.get(0, 0) - h.get(0, 0)).abs() < 1e-15);
        assert!((f.get(1, 1) - h.get(1, 1)).abs() < 1e-15);
    }

    #[test]
    fn off_diagonal_follows_the_formula() {
        let (h, s) = matrices();
        let f = build(&h, &s).expect("gwh");
        let want = 0.5 * K * 0.3 * (-2.0 + -1.5);
        assert!(
            (f.get(0, 1) - want).abs() < 1e-15,
            "got {}, want {want}",
            f.get(0, 1)
        );
        assert!(
            (f.get(0, 1) - f.get(1, 0)).abs() < 1e-15,
            "must be symmetric"
        );
    }

    /// Zero overlap means no coupling: two infinitely separated fragments must
    /// not be mixed by the guess.
    #[test]
    fn vanishing_overlap_gives_a_diagonal_guess() {
        let h = Matrix::from_col_major(2, 2, vec![-2.0, -0.9, -0.9, -1.5]).expect("h");
        let s = Matrix::identity(2);
        let f = build(&h, &s).expect("gwh");
        assert!(f.get(0, 1).abs() < 1e-15);
    }

    #[test]
    fn shape_mismatch_is_reported() {
        let h = Matrix::<f64>::zeros(2, 2);
        let s = Matrix::<f64>::zeros(3, 3);
        assert_eq!(build(&h, &s).expect_err("must fail").code(), "NUMERIC");
    }
}
