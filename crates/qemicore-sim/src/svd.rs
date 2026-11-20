//! Singular value decomposition of a small complex matrix by one-sided
//! Jacobi rotations (Hestenes' method).
//!
//! The matrix-product backend truncates a bond by the singular values of a
//! two-site block, and the weight it reports as discarded is a sum of their
//! squares. Getting them from the eigenvalues of `M†M` would square the
//! condition number: the eigenvalues carry an absolute error of `ε‖M‖²`, so
//! every singular value below `√ε` of the largest would be lost — exactly the
//! small ones a truncation report is about. The one-sided Jacobi method never
//! forms `M†M`. It rotates pairs of columns of `M` until they are mutually
//! orthogonal, and the column norms are then the singular values, with an
//! absolute error of order `ε‖M‖`: values down to `ε` of the largest are
//! resolved, not only those down to `√ε`.
//!
//! # The floor, and what the caller must drop
//!
//! A column whose norm has fallen to `ε‖M‖_F/√n` or below is rounding residue
//! of a rank-deficient matrix. It is left alone: rotating it against the
//! others would only drive it towards the underflow range, where the
//! arithmetic of the rotation itself loses precision and corrupts `V`. Such a
//! column is therefore **not** orthogonal to the rest, and its triplet is
//! returned with a singular value at or below `ε` times the largest. The
//! caller drops every triplet at that level; the matrix-product backend drops
//! at `1e-14` of the largest, well above it.
//!
//! Rotations are taken in a fixed cyclic order and the result is sorted by a
//! stable rule, so the decomposition is a deterministic function of the input.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_ops::Complex;

/// Sweeps after which the iteration is declared failed. Convergence is
/// quadratic and ten sweeps is already unusual.
const MAX_SWEEPS: usize = 60;

/// `A = U · diag(s) · V†`, thin: `k = min(rows, cols)` triplets.
#[derive(Debug, Clone)]
pub(crate) struct Svd {
    /// Number of triplets, `min(rows, cols)`.
    pub(crate) k: usize,
    /// Left vectors, `rows × k`, row-major. Orthonormal over the triplets
    /// whose singular value is above `ε` times the largest; below that a
    /// vector is residue (a zero column when the value is exactly zero) and
    /// the caller drops the triplet.
    pub(crate) u: Vec<Complex>,
    /// Singular values, descending.
    pub(crate) s: Vec<f64>,
    /// `V†`, `k × cols`, row-major.
    pub(crate) vh: Vec<Complex>,
}

/// Orthogonalise the columns of the column-major `rows × cols` matrix `g`
/// (`rows ≥ cols`), accumulating the rotations in the column-major
/// `cols × cols` matrix `v`, so that `g = A·v` throughout. `g` must have been
/// scaled so its largest entry is of order one.
fn orthogonalise(
    ctx: &Ctx,
    g: &mut [Complex],
    v: &mut [Complex],
    rows: usize,
    cols: usize,
) -> Result<()> {
    let tolerance = 4.0 * f64::EPSILON * (rows as f64).sqrt();
    // Squared norm at or below which a column is residue: (ε‖A‖_F)²/n, which
    // is at most (ε·σ_max)².
    let frobenius = g.iter().fold(0.0, |acc, z| acc + z.norm_sqr());
    let floor = f64::EPSILON * f64::EPSILON * frobenius / cols.max(1) as f64;
    for _ in 0..MAX_SWEEPS {
        ctx.check_cancelled()?;
        let mut rotated = false;
        for p in 0..cols {
            for q in p + 1..cols {
                let (head, tail) = g.split_at_mut(q * rows);
                let (gp, gq) = (&mut head[p * rows..(p + 1) * rows], &mut tail[..rows]);
                let (mut alpha, mut beta, mut gamma) = (0.0, 0.0, Complex::ZERO);
                for (a, b) in gp.iter().zip(gq.iter()) {
                    alpha += a.norm_sqr();
                    beta += b.norm_sqr();
                    gamma += a.conj() * *b;
                }
                let magnitude = gamma.abs();
                if alpha <= floor || beta <= floor || magnitude <= tolerance * (alpha * beta).sqrt()
                {
                    continue;
                }
                rotated = true;
                // Turn column q so the inner product is real, then a real
                // rotation by the smaller root of t² + 2ζt − 1 = 0.
                let turn = Complex::new(gamma.re / magnitude, -gamma.im / magnitude);
                let zeta = (beta - alpha) / (2.0 * magnitude);
                let t = zeta.signum() / (zeta.abs() + zeta.hypot(1.0));
                let c = 1.0 / t.hypot(1.0);
                let s = c * t;
                let rotate = |x: &mut Complex, y: &mut Complex| {
                    let (a, b) = (*x, turn * *y);
                    *x = a.scale(c) - b.scale(s);
                    *y = a.scale(s) + b.scale(c);
                };
                for (a, b) in gp.iter_mut().zip(gq.iter_mut()) {
                    rotate(a, b);
                }
                let (head, tail) = v.split_at_mut(q * cols);
                let (vp, vq) = (&mut head[p * cols..(p + 1) * cols], &mut tail[..cols]);
                for (a, b) in vp.iter_mut().zip(vq.iter_mut()) {
                    rotate(a, b);
                }
            }
        }
        if !rotated {
            return Ok(());
        }
    }
    Err(QError::Numeric {
        operation: "qemicore_sim::svd".into(),
        message: format!("one-sided Jacobi did not converge in {MAX_SWEEPS} sweeps"),
    })
}

/// The thin SVD of the row-major `rows × cols` matrix `a`.
///
/// # Errors
/// [`QError::InvalidInput`] for a slice of the wrong length or a non-finite
/// entry; [`QError::Numeric`] if the sweeps do not converge;
/// [`QError::Cancelled`].
pub(crate) fn svd(ctx: &Ctx, a: &[Complex], rows: usize, cols: usize) -> Result<Svd> {
    if a.len() != rows * cols {
        return Err(QError::InvalidInput {
            field: "svd.matrix".into(),
            message: format!("{} entries do not make a {rows} × {cols} matrix", a.len()),
        });
    }
    if a.iter().any(|z| !z.re.is_finite() || !z.im.is_finite()) {
        return Err(QError::InvalidInput {
            field: "svd.matrix".into(),
            message: "an entry is not finite".into(),
        });
    }
    // The iteration needs at least as many rows as columns; a wide matrix is
    // decomposed through its adjoint, A† = V S U†.
    let wide = rows < cols;
    let (m, n) = if wide { (cols, rows) } else { (rows, cols) };
    // Scaled so the largest component is one: the floor and the rotations
    // then work far from the underflow range whatever the input's magnitude.
    let largest = a
        .iter()
        .fold(0.0_f64, |acc, z| acc.max(z.re.abs()).max(z.im.abs()));
    let unscale = if largest > 0.0 { largest } else { 1.0 };
    let mut g = vec![Complex::ZERO; m * n];
    for r in 0..rows {
        for c in 0..cols {
            let z = a[r * cols + c].scale(1.0 / unscale);
            if wide {
                g[r * m + c] = z.conj();
            } else {
                g[c * m + r] = z;
            }
        }
    }
    let mut v = vec![Complex::ZERO; n * n];
    for j in 0..n {
        v[j * n + j] = Complex::ONE;
    }
    orthogonalise(ctx, &mut g, &mut v, m, n)?;

    let norms: Vec<f64> = (0..n)
        .map(|j| {
            g[j * m..(j + 1) * m]
                .iter()
                .fold(0.0, |acc, z| acc + z.norm_sqr())
                .sqrt()
        })
        .collect();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| norms[j].total_cmp(&norms[i]).then(i.cmp(&j)));

    let k = n;
    let mut s = Vec::with_capacity(k);
    // `left` is m × k and `right_h` is k × n, for the tall problem.
    let mut left = vec![Complex::ZERO; m * k];
    let mut right_h = vec![Complex::ZERO; k * n];
    for (slot, &j) in order.iter().enumerate() {
        let sigma = norms[j];
        s.push(sigma * unscale);
        if sigma > 0.0 {
            for r in 0..m {
                left[r * k + slot] = g[j * m + r].scale(1.0 / sigma);
            }
        }
        for c in 0..n {
            right_h[slot * n + c] = v[j * n + c].conj();
        }
    }
    if !wide {
        return Ok(Svd {
            k,
            u: left,
            s,
            vh: right_h,
        });
    }
    // A = (A†)† = V_b S U_b†: the roles of the two factors exchange.
    let mut u = vec![Complex::ZERO; rows * k];
    let mut vh = vec![Complex::ZERO; k * cols];
    for slot in 0..k {
        for r in 0..rows {
            u[r * k + slot] = right_h[slot * n + r].conj();
        }
        for c in 0..cols {
            vh[slot * cols + c] = left[c * k + slot].conj();
        }
    }
    Ok(Svd { k, u, s, vh })
}

#[cfg(test)]
mod tests {
    use qemicore_tensor::dense::Matrix;
    use qemicore_tensor::hermitian;

    use super::*;
    use crate::rng::SplitMix64;

    fn random(rng: &mut SplitMix64, rows: usize, cols: usize) -> Vec<Complex> {
        (0..rows * cols)
            .map(|_| Complex::new(rng.next_f64() - 0.5, rng.next_f64() - 0.5))
            .collect()
    }

    fn check(a: &[Complex], rows: usize, cols: usize, tolerance: f64) -> Svd {
        let ctx = Ctx::new();
        let d = svd(&ctx, a, rows, cols).unwrap();
        let k = d.k;
        assert_eq!(k, rows.min(cols));
        // Reconstruction.
        for r in 0..rows {
            for c in 0..cols {
                let mut z = Complex::ZERO;
                for j in 0..k {
                    z += d.u[r * k + j].scale(d.s[j]) * d.vh[j * cols + c];
                }
                assert!((z - a[r * cols + c]).abs() < tolerance, "entry ({r},{c})");
            }
        }
        // Descending order, and orthonormal rows of V†.
        assert!(d.s.windows(2).all(|w| w[0] >= w[1]));
        for i in 0..k {
            for j in 0..k {
                let mut z = Complex::ZERO;
                for c in 0..cols {
                    z += d.vh[i * cols + c] * d.vh[j * cols + c].conj();
                }
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!((z - Complex::real(expected)).abs() < tolerance);
            }
        }
        d
    }

    /// The singular values against an independent solver: the square roots of
    /// the eigenvalues of `A†A` from the tensor layer's Hermitian Jacobi.
    #[test]
    fn singular_values_match_the_eigenvalues_of_the_gram_matrix() {
        let ctx = Ctx::new();
        let mut rng = SplitMix64::new(3);
        for (rows, cols) in [(6, 4), (4, 6), (5, 5), (8, 2), (1, 3), (3, 1)] {
            let a = random(&mut rng, rows, cols);
            let d = check(&a, rows, cols, 1e-13);
            let mut gram = vec![Complex::ZERO; cols * cols];
            for i in 0..cols {
                for j in i..cols {
                    let mut z = Complex::ZERO;
                    for r in 0..rows {
                        z += a[r * cols + i].conj() * a[r * cols + j];
                    }
                    if i == j {
                        z = Complex::real(z.re);
                    }
                    // Column-major, written Hermitian exactly.
                    gram[j * cols + i] = z;
                    gram[i * cols + j] = z.conj();
                }
            }
            let gram = Matrix::from_col_major(cols, cols, gram).unwrap();
            let (values, _) = hermitian::eigh(&ctx, &gram).unwrap();
            let mut expected: Vec<f64> = values.iter().map(|v| v.max(0.0).sqrt()).collect();
            expected.reverse();
            for (j, sigma) in d.s.iter().enumerate() {
                assert!(
                    (sigma - expected[j]).abs() < 1e-12,
                    "{rows}×{cols} value {j}"
                );
            }
        }
    }

    /// Left vectors are orthonormal wherever the singular value is not zero.
    #[test]
    fn left_vectors_are_orthonormal() {
        let mut rng = SplitMix64::new(5);
        for (rows, cols) in [(7, 3), (3, 7), (6, 6)] {
            let a = random(&mut rng, rows, cols);
            let d = check(&a, rows, cols, 1e-13);
            for i in 0..d.k {
                for j in 0..d.k {
                    let mut z = Complex::ZERO;
                    for r in 0..rows {
                        z += d.u[r * d.k + i].conj() * d.u[r * d.k + j];
                    }
                    let expected = if i == j { 1.0 } else { 0.0 };
                    assert!((z - Complex::real(expected)).abs() < 1e-13);
                }
            }
        }
    }

    /// A rank-one matrix has one singular value, the product of the two
    /// vector norms, and the rest are zero to rounding.
    #[test]
    fn a_rank_one_matrix_has_one_singular_value() {
        let x = [
            Complex::new(1.0, 2.0),
            Complex::new(0.0, -1.0),
            Complex::real(3.0),
        ];
        let y = [Complex::new(0.5, 0.5), Complex::real(-2.0)];
        let mut a = Vec::new();
        for xi in x {
            for yj in y {
                a.push(xi * yj.conj());
            }
        }
        let d = check(&a, 3, 2, 1e-13);
        let expected = (15.0_f64).sqrt() * (4.5_f64).sqrt();
        assert!((d.s[0] - expected).abs() < 1e-13);
        assert!(d.s[1] < 1e-14);
    }

    /// Singular values far below `√ε` of the largest are resolved to an
    /// absolute error of order `ε` — which the eigenvalues of `M†M` cannot do,
    /// since their own absolute error is `ε` and a singular value of `1e-10`
    /// is the square root of `1e-20`. The values are hidden by a unitary
    /// mixing on both sides, built from plane rotations.
    #[test]
    fn singular_values_below_root_epsilon_are_resolved() {
        fn rotation(i: usize, j: usize, theta: f64, phase: f64) -> Vec<Complex> {
            let mut q = vec![Complex::ZERO; 16];
            for d in 0..4 {
                q[d * 4 + d] = Complex::ONE;
            }
            let (s, c) = theta.sin_cos();
            let (ps, pc) = phase.sin_cos();
            q[i * 4 + i] = Complex::real(c);
            q[j * 4 + j] = Complex::real(c);
            q[i * 4 + j] = Complex::new(-s * pc, -s * ps);
            q[j * 4 + i] = Complex::new(s * pc, -s * ps);
            q
        }
        fn product(a: &[Complex], b: &[Complex]) -> Vec<Complex> {
            let mut out = vec![Complex::ZERO; 16];
            for i in 0..4 {
                for j in 0..4 {
                    for k in 0..4 {
                        out[i * 4 + j] += a[i * 4 + k] * b[k * 4 + j];
                    }
                }
            }
            out
        }
        let mix = |angles: [f64; 4]| {
            let mut q = rotation(0, 1, angles[0], 0.3);
            q = product(&q, &rotation(1, 2, angles[1], -1.1));
            q = product(&q, &rotation(2, 3, angles[2], 0.7));
            product(&q, &rotation(0, 3, angles[3], 2.0))
        };
        let sigmas = [1.0, 1e-5, 1e-10, 1e-12];
        let mut diagonal = vec![Complex::ZERO; 16];
        for (d, sigma) in sigmas.iter().enumerate() {
            diagonal[d * 4 + d] = Complex::real(*sigma);
        }
        let a = product(
            &product(&mix([0.7, 1.9, 0.4, 2.6]), &diagonal),
            &mix([1.3, 0.2, 2.2, 0.9]),
        );
        let ctx = Ctx::new();
        let d = svd(&ctx, &a, 4, 4).unwrap();
        for (found, expected) in d.s.iter().zip(sigmas) {
            assert!((found - expected).abs() < 1e-14, "{found} vs {expected}");
        }
    }

    /// The decomposition does not depend on the scale of the input, down to
    /// magnitudes whose squares underflow.
    #[test]
    fn the_decomposition_is_scale_invariant() {
        let ctx = Ctx::new();
        let mut rng = SplitMix64::new(8);
        let a = random(&mut rng, 5, 4);
        let reference = svd(&ctx, &a, 5, 4).unwrap();
        for scale in [1e-200, 1e150] {
            let scaled: Vec<Complex> = a.iter().map(|z| z.scale(scale)).collect();
            let d = svd(&ctx, &scaled, 5, 4).unwrap();
            for (x, y) in d.s.iter().zip(&reference.s) {
                assert!((x / scale - y).abs() < 1e-13);
            }
        }
        let zero = svd(&ctx, &[Complex::ZERO; 6], 2, 3).unwrap();
        assert_eq!(zero.s, vec![0.0, 0.0]);
    }

    /// Rank-deficient matrices, as a two-site block of a weakly entangled
    /// chain is: the triplets above the rank tolerance must still be an exact
    /// decomposition with orthonormal vectors on both sides.
    #[test]
    fn rank_deficient_matrices_decompose_with_orthonormal_kept_vectors() {
        let ctx = Ctx::new();
        let mut rng = SplitMix64::new(21);
        for (rows, cols, rank) in [(8, 8, 3), (4, 8, 2), (8, 4, 2), (8, 8, 5), (6, 8, 4)] {
            for _ in 0..20 {
                let x = random(&mut rng, rows, rank);
                let y = random(&mut rng, rank, cols);
                let mut a = vec![Complex::ZERO; rows * cols];
                for r in 0..rows {
                    for c in 0..cols {
                        for m in 0..rank {
                            a[r * cols + c] += x[r * rank + m] * y[m * cols + c];
                        }
                    }
                }
                let d = svd(&ctx, &a, rows, cols).unwrap();
                let keep = d.s.iter().take_while(|&&x| x > 1e-14 * d.s[0]).count();
                assert_eq!(keep, rank, "{rows}x{cols}: {:?}", d.s);
                for i in 0..keep {
                    for j in 0..keep {
                        let (mut uu, mut vv) = (Complex::ZERO, Complex::ZERO);
                        for r in 0..rows {
                            uu += d.u[r * d.k + i].conj() * d.u[r * d.k + j];
                        }
                        for c in 0..cols {
                            vv += d.vh[i * cols + c] * d.vh[j * cols + c].conj();
                        }
                        let expected = Complex::real(if i == j { 1.0 } else { 0.0 });
                        assert!(
                            (uu - expected).abs() < 1e-12,
                            "U {rows}x{cols} {i},{j}: {uu:?}"
                        );
                        assert!(
                            (vv - expected).abs() < 1e-12,
                            "V {rows}x{cols} {i},{j}: {vv:?}"
                        );
                    }
                }
                for r in 0..rows {
                    for c in 0..cols {
                        let mut z = Complex::ZERO;
                        for j in 0..keep {
                            z += d.u[r * d.k + j].scale(d.s[j]) * d.vh[j * cols + c];
                        }
                        assert!((z - a[r * cols + c]).abs() < 1e-12);
                    }
                }
            }
        }
    }

    #[test]
    fn malformed_input_and_cancellation_are_refused() {
        let ctx = Ctx::new();
        assert!(svd(&ctx, &[Complex::ONE; 3], 2, 2).is_err());
        assert!(svd(&ctx, &[Complex::new(f64::NAN, 0.0)], 1, 1).is_err());
        ctx.cancel_token().cancel();
        let err = svd(&ctx, &[Complex::ONE; 4], 2, 2).unwrap_err();
        assert!(matches!(err, QError::Cancelled { .. }));
    }
}
