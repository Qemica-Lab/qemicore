//! Dense linear algebra the embedding methods share.
//!
//! Small, serial except for the Coulomb and exchange contractions, and
//! written so that every sum has one fixed order: the parallel contraction
//! gives each task one row of the output and each element one ordered loop
//! over the density, so its result does not depend on the thread count.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::linalg;
use rayon::prelude::*;

/// Relative size of a column inner product below which two columns count as
/// orthogonal in the one-sided Jacobi singular value decomposition.
const SVD_TOLERANCE: f64 = 1e-15;

/// Sweeps the singular value decomposition may take; cyclic Jacobi converges
/// quadratically and a matrix needing more is not finite.
const SVD_MAX_SWEEPS: usize = 100;

/// Size of a column, relative to the whole matrix, below which it is a null
/// column and is no longer rotated: what is left in it is round-off, and
/// orthogonalising round-off against the other columns never ends.
const SVD_NULL_COLUMN: f64 = 1e-14;

/// `8 · elements` rounded up to a whole mebibyte; `None` is a count that
/// already overflowed.
///
/// Rounded so that every admitted problem crosses the budget's accounting
/// threshold and a small job is refused by a budget too small for it exactly
/// as a large one is.
///
/// # Errors
/// [`QError::InvalidInput`] if the byte count overflows.
pub(crate) fn mebibytes(elements: Option<u128>) -> Result<u64> {
    elements
        .and_then(|count| count.checked_mul(8))
        .and_then(|bytes| bytes.checked_add((1 << 20) - 1))
        .and_then(|bytes| u64::try_from((bytes >> 20) << 20).ok())
        .ok_or_else(|| QError::InvalidInput {
            field: "embed".into(),
            message: "workspace byte count overflow".into(),
        })
}

/// `count · nbf²` as a checked element count.
pub(crate) fn squares(count: u128, nbf: usize) -> Option<u128> {
    (nbf as u128).checked_mul(nbf as u128)?.checked_mul(count)
}

/// `Σ a_ij b_ij`, summed serially in storage order.
pub(crate) fn trace_product(a: &Matrix<f64>, b: &Matrix<f64>) -> f64 {
    let mut acc = 0.0;
    for (x, y) in a.as_slice().iter().zip(b.as_slice()) {
        acc += x * y;
    }
    acc
}

/// `(m + mᵀ) / 2`.
pub(crate) fn symmetrized(m: &Matrix<f64>) -> Matrix<f64> {
    let n = m.rows();
    let mut out = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..=i {
            let value = 0.5 * m.get(i, j) + 0.5 * m.get(j, i);
            out.set(i, j, value);
            out.set(j, i, value);
        }
    }
    out
}

/// The columns `indices` of `m`, in that order.
///
/// # Errors
/// [`QError::Numeric`] if the gathered data does not form a matrix.
pub(crate) fn columns(
    m: &Matrix<f64>,
    indices: impl Iterator<Item = usize>,
) -> Result<Matrix<f64>> {
    let mut data = Vec::new();
    let mut count = 0;
    for j in indices {
        data.extend_from_slice(m.column(j));
        count += 1;
    }
    Matrix::from_col_major(m.rows(), count, data)
}

/// `cᵀ a c`.
///
/// # Errors
/// [`QError::Numeric`] on a shape mismatch.
pub(crate) fn congruence(a: &Matrix<f64>, c: &Matrix<f64>) -> Result<Matrix<f64>> {
    Ok(symmetrized(&c.transpose().matmul(&a.matmul(c)?)?))
}

/// The symmetric square root of the overlap and its inverse.
#[derive(Debug, Clone)]
pub(crate) struct Lowdin {
    /// `S^{1/2}`.
    pub(crate) half: Matrix<f64>,
    /// `S^{-1/2}`: its columns are the symmetrically orthogonalised functions
    /// in the atomic-orbital basis.
    pub(crate) inverse_half: Matrix<f64>,
    /// Smallest eigenvalue of the overlap.
    pub(crate) smallest: f64,
}

/// Symmetric (Löwdin) powers of a positive-definite overlap: `U d^{±1/2} Uᵀ`.
///
/// # Errors
/// [`QError::Numeric`] for an overlap that is not positive definite, and
/// whatever the eigensolver raises.
pub(crate) fn lowdin(ctx: &Ctx, overlap: &Matrix<f64>) -> Result<Lowdin> {
    let (values, vectors) = linalg::eigh(ctx, overlap)?;
    let n = overlap.rows();
    let smallest = values.iter().fold(f64::INFINITY, |m, v| m.min(*v));
    if smallest.is_nan() || smallest <= 0.0 {
        return Err(QError::Numeric {
            operation: "embed/lowdin".into(),
            message: format!(
                "the overlap matrix is not positive definite: smallest eigenvalue {smallest:.3e}"
            ),
        });
    }
    let mut half = Matrix::zeros(n, n);
    let mut inverse_half = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..=i {
            let (mut plus, mut minus) = (0.0, 0.0);
            for (k, value) in values.iter().enumerate() {
                let product = vectors.get(i, k) * vectors.get(j, k);
                let root = value.sqrt();
                plus += product * root;
                minus += product / root;
            }
            half.set(i, j, plus);
            half.set(j, i, plus);
            inverse_half.set(i, j, minus);
            inverse_half.set(j, i, minus);
        }
    }
    Ok(Lowdin {
        half,
        inverse_half,
        smallest,
    })
}

/// Coulomb and exchange matrices of a density over dense integrals:
/// `J_μν = Σ (μν|λσ) D_λσ` and `K_μν = Σ (μλ|νσ) D_λσ`.
///
/// One task per row; each element is one ordered sum over the density.
///
/// # Errors
/// [`QError::Numeric`] if the density and the integrals disagree on the basis
/// size, and [`QError::Cancelled`] on cancellation.
pub(crate) fn coulomb_exchange(
    ctx: &Ctx,
    eri: &[f64],
    density: &Matrix<f64>,
) -> Result<(Matrix<f64>, Matrix<f64>)> {
    let n = density.rows();
    if density.cols() != n || n.checked_pow(4) != Some(eri.len()) {
        return Err(QError::Numeric {
            operation: "embed/coulomb_exchange".into(),
            message: "the density and the integral array disagree on the basis size".into(),
        });
    }
    if n == 0 {
        return Ok((Matrix::zeros(0, 0), Matrix::zeros(0, 0)));
    }
    // Row-major copy, so the inner loop reads the density contiguously.
    let mut flat = vec![0.0; n * n];
    for lambda in 0..n {
        for sigma in 0..n {
            flat[lambda * n + sigma] = density.get(lambda, sigma);
        }
    }
    let mut coulomb = vec![0.0; n * n];
    let mut exchange = vec![0.0; n * n];
    coulomb
        .par_chunks_mut(n)
        .zip(exchange.par_chunks_mut(n))
        .enumerate()
        .try_for_each(|(mu, (j_row, k_row))| -> Result<()> {
            ctx.check_cancelled()?;
            for nu in 0..n {
                let (mut j, mut k) = (0.0, 0.0);
                for lambda in 0..n {
                    let coulomb_row = &eri[((mu * n + nu) * n + lambda) * n..][..n];
                    let exchange_row = &eri[((mu * n + lambda) * n + nu) * n..][..n];
                    let density_row = &flat[lambda * n..][..n];
                    for sigma in 0..n {
                        j += density_row[sigma] * coulomb_row[sigma];
                        k += density_row[sigma] * exchange_row[sigma];
                    }
                }
                j_row[nu] = j;
                k_row[nu] = k;
            }
            Ok(())
        })?;
    let square = |rows: &[f64]| {
        let mut out = Matrix::zeros(n, n);
        for mu in 0..n {
            for nu in 0..=mu {
                let value = 0.5 * rows[mu * n + nu] + 0.5 * rows[nu * n + mu];
                out.set(mu, nu, value);
                out.set(nu, mu, value);
            }
        }
        out
    };
    Ok((square(&coulomb), square(&exchange)))
}

/// A thin singular value decomposition `A = U diag(σ) Vᵀ`.
#[derive(Debug, Clone)]
pub(crate) struct Svd {
    /// Left vectors, `rows × cols`; a column whose singular value is exactly
    /// zero is zero rather than an arbitrary unit vector.
    pub(crate) u: Matrix<f64>,
    /// Singular values, descending.
    pub(crate) sigma: Vec<f64>,
    /// Right vectors, `cols × cols`, orthogonal.
    pub(crate) v: Matrix<f64>,
}

/// One-sided (Hestenes) Jacobi singular value decomposition.
///
/// Chosen over an eigendecomposition of `AᵀA` because it does not square the
/// matrix: a singular value of `1e-9` is resolved as `1e-9`, not lost under
/// the `1e-16` round-off of a product whose entries are of order one. The
/// pair order is fixed, so the result is a pure function of the input.
///
/// # Errors
/// [`QError::Numeric`] for a non-finite matrix or sweeps that do not
/// converge, and [`QError::Cancelled`] on cancellation.
pub(crate) fn svd(ctx: &Ctx, a: &Matrix<f64>) -> Result<Svd> {
    let (rows, cols) = (a.rows(), a.cols());
    if !a.all_finite() {
        return Err(QError::Numeric {
            operation: "embed/svd".into(),
            message: "matrix contains a non-finite element".into(),
        });
    }
    let mut g = a.clone();
    let mut v = Matrix::identity(cols);
    let null = SVD_NULL_COLUMN * SVD_NULL_COLUMN * a.norm_squared();
    let mut converged = rows == 0 || cols < 2;
    for _ in 0..SVD_MAX_SWEEPS {
        if converged {
            break;
        }
        ctx.check_cancelled()?;
        let mut rotated = false;
        for p in 0..cols {
            for q in (p + 1)..cols {
                let (mut alpha, mut beta, mut gamma) = (0.0, 0.0, 0.0);
                for i in 0..rows {
                    let (x, y) = (g.get(i, p), g.get(i, q));
                    alpha += x * x;
                    beta += y * y;
                    gamma += x * y;
                }
                if gamma == 0.0
                    || alpha.min(beta) <= null
                    || gamma.abs() <= SVD_TOLERANCE * (alpha * beta).sqrt()
                {
                    continue;
                }
                rotated = true;
                let zeta = (beta - alpha) / (2.0 * gamma);
                let t = zeta.signum() / (zeta.abs() + (1.0 + zeta * zeta).sqrt());
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = c * t;
                for i in 0..rows {
                    let (x, y) = (g.get(i, p), g.get(i, q));
                    g.set(i, p, c * x - s * y);
                    g.set(i, q, s * x + c * y);
                }
                for i in 0..cols {
                    let (x, y) = (v.get(i, p), v.get(i, q));
                    v.set(i, p, c * x - s * y);
                    v.set(i, q, s * x + c * y);
                }
            }
        }
        converged = !rotated;
    }
    if !converged {
        return Err(QError::Numeric {
            operation: "embed/svd".into(),
            message: format!("Jacobi did not converge in {SVD_MAX_SWEEPS} sweeps"),
        });
    }
    let norms: Vec<f64> = (0..cols)
        .map(|j| {
            let mut acc = 0.0;
            for x in g.column(j) {
                acc += x * x;
            }
            acc.sqrt()
        })
        .collect();
    let mut order: Vec<usize> = (0..cols).collect();
    order.sort_by(|&i, &j| norms[j].total_cmp(&norms[i]).then_with(|| i.cmp(&j)));
    let mut u = Matrix::zeros(rows, cols);
    let mut sorted_v = Matrix::zeros(cols, cols);
    let mut sigma = Vec::with_capacity(cols);
    for (slot, &j) in order.iter().enumerate() {
        sigma.push(norms[j]);
        for i in 0..rows {
            let value = if norms[j] > 0.0 {
                g.get(i, j) / norms[j]
            } else {
                0.0
            };
            u.set(i, slot, value);
        }
        for i in 0..cols {
            sorted_v.set(i, slot, v.get(i, j));
        }
    }
    Ok(Svd {
        u,
        sigma,
        v: sorted_v,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A fixed, unstructured matrix.
    fn sample(rows: usize, cols: usize) -> Matrix<f64> {
        let mut m = Matrix::zeros(rows, cols);
        for i in 0..rows {
            for j in 0..cols {
                let x = (1 + i * 7 + j * 13) as f64;
                m.set(i, j, (x * 0.37).sin() + 0.1 * (x * 1.3).cos());
            }
        }
        m
    }

    /// The decomposition reconstructs its input, its factors are orthonormal
    /// and its values are the square roots of the eigenvalues of `AᵀA`, which
    /// is a different algorithm on a different matrix.
    #[test]
    fn the_singular_value_decomposition_reconstructs_and_matches_the_gram_spectrum() {
        let ctx = Ctx::new();
        for (rows, cols) in [(6, 3), (3, 3), (2, 4), (5, 1)] {
            let a = sample(rows, cols);
            let d = svd(&ctx, &a).expect("svd");
            for i in 0..rows {
                for j in 0..cols {
                    let mut acc = 0.0;
                    for k in 0..cols {
                        acc += d.u.get(i, k) * d.sigma[k] * d.v.get(j, k);
                    }
                    assert!((acc - a.get(i, j)).abs() < 1e-13, "{rows}x{cols}");
                }
            }
            let vtv = d.v.transpose().matmul(&d.v).expect("vtv");
            let rank = rows.min(cols);
            let utu = d.u.transpose().matmul(&d.u).expect("utu");
            for i in 0..cols {
                for j in 0..cols {
                    let target = if i == j { 1.0 } else { 0.0 };
                    assert!((vtv.get(i, j) - target).abs() < 1e-13);
                    if i < rank && j < rank {
                        assert!((utu.get(i, j) - target).abs() < 1e-12);
                    }
                }
            }
            let gram = symmetrized(&a.transpose().matmul(&a).expect("gram"));
            let (mut values, _) = linalg::eigh(&ctx, &gram).expect("eigh");
            values.reverse();
            for (sigma, value) in d.sigma.iter().zip(&values) {
                assert!((sigma * sigma - value).abs() < 1e-12);
            }
            assert!(d.sigma.windows(2).all(|w| w[0] >= w[1]));
        }
    }

    /// A singular value far below the round-off of the squared matrix is
    /// still resolved.
    #[test]
    fn a_tiny_singular_value_is_resolved_not_squared_away() {
        let ctx = Ctx::new();
        let mut a = Matrix::zeros(3, 2);
        a.set(0, 0, 1.0);
        a.set(1, 1, 3e-11);
        a.set(2, 0, 0.5);
        let d = svd(&ctx, &a).expect("svd");
        assert!((d.sigma[1] - 3e-11).abs() < 1e-24);
        let zero = svd(&ctx, &Matrix::zeros(3, 2)).expect("zero");
        assert_eq!(zero.sigma, vec![0.0, 0.0]);
        assert!(zero.u.as_slice().iter().all(|x| *x == 0.0));
    }

    /// The symmetric powers are inverse to one another and square to the
    /// overlap; a singular overlap is refused.
    #[test]
    fn the_symmetric_powers_square_to_the_overlap() {
        let ctx = Ctx::new();
        let base = sample(4, 4);
        let mut s = symmetrized(&base.transpose().matmul(&base).expect("gram"));
        for i in 0..4 {
            s.set(i, i, s.get(i, i) + 1.0);
        }
        let l = lowdin(&ctx, &s).expect("lowdin");
        let square = l.half.matmul(&l.half).expect("square");
        let unit = l.half.matmul(&l.inverse_half).expect("unit");
        for i in 0..4 {
            for j in 0..4 {
                assert!((square.get(i, j) - s.get(i, j)).abs() < 1e-12);
                let target = if i == j { 1.0 } else { 0.0 };
                assert!((unit.get(i, j) - target).abs() < 1e-12);
            }
        }
        assert!(l.smallest >= 1.0 - 1e-12);
        let singular = Matrix::zeros(2, 2);
        assert_eq!(lowdin(&ctx, &singular).unwrap_err().code(), "NUMERIC");
    }

    /// Coulomb and exchange against the definition, element by element, on
    /// integrals with the full permutational symmetry.
    #[test]
    fn coulomb_and_exchange_match_their_definitions() {
        let ctx = Ctx::new();
        let n = 3;
        let mut eri = vec![0.0; n * n * n * n];
        let value = |p: usize, q: usize, r: usize, s: usize| {
            let (a, b) = (p.min(q) + 3 * p.max(q), r.min(s) + 3 * r.max(s));
            (((a.min(b) + 11 * a.max(b)) as f64) * 0.71).sin()
        };
        for p in 0..n {
            for q in 0..n {
                for r in 0..n {
                    for s in 0..n {
                        eri[((p * n + q) * n + r) * n + s] = value(p, q, r, s);
                    }
                }
            }
        }
        let base = sample(n, n);
        let density = symmetrized(&base);
        let (j, k) = coulomb_exchange(&ctx, &eri, &density).expect("jk");
        for mu in 0..n {
            for nu in 0..n {
                let (mut ej, mut ek) = (0.0, 0.0);
                for la in 0..n {
                    for si in 0..n {
                        ej += value(mu, nu, la, si) * density.get(la, si);
                        ek += value(mu, la, nu, si) * density.get(la, si);
                    }
                }
                assert!((j.get(mu, nu) - ej).abs() < 1e-13);
                assert!((k.get(mu, nu) - ek).abs() < 1e-13);
            }
        }
        assert_eq!(
            coulomb_exchange(&ctx, &eri[1..], &density)
                .unwrap_err()
                .code(),
            "NUMERIC"
        );
    }
}
