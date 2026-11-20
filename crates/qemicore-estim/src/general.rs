//! Dense linear algebra for matrices that are not Hermitian: a singular
//! value decomposition and the eigenvalues of a general complex matrix.
//!
//! The workspace's dense solvers diagonalise Hermitian and real symmetric
//! matrices only (`qemicore_tensor::hermitian`, `qemicore_tensor::linalg`).
//! [`crate::odmd`] needs the two things below, and both are built here on
//! what exists rather than on a new dependency.
//!
//! # Singular values through a Hermitian eigenproblem
//!
//! For `X ∈ ℂ^{m×n}` the Hermitian matrix
//!
//! ```text
//! B = [ 0   X ]
//!     [ X†  0 ]
//! ```
//!
//! has the eigenvalues `±σ_i` and `|m − n|` further zeros, and an eigenvector
//! of `+σ_i > 0` is `(u_i; v_i)/√2` with `X v_i = σ_i u_i`, `X† u_i = σ_i v_i`
//! (the Jordan–Wielandt embedding). Orthonormal eigenvectors of one
//! positive eigenvalue give orthonormal `u` and orthonormal `v`: `(u; −v)/√2` belongs to `−σ` and is
//! orthogonal to every `(u′; v′)/√2`, so `⟨u,u′⟩ = ⟨v,v′⟩`, and their sum is
//! `2δ`. Unlike the Gram matrix `XX†` the embedding does not square the
//! condition number: singular values are found to an absolute accuracy of
//! rounding times `σ_max`, which is what a relative threshold needs. Only
//! the triplets of positive singular values are returned.
//!
//! # Eigenvalues of a general complex matrix
//!
//! Householder reduction to upper Hessenberg form, then the shifted QR
//! iteration with Wilkinson's shift, Givens rotations and deflation of
//! negligible subdiagonal elements; trailing `2 × 2` blocks are solved in
//! closed form — the textbook Hessenberg QR iteration (Golub and Van Loan,
//! Matrix Computations) in its complex single-shift form. Eigenvalues only:
//! the active block alone is transformed, which leaves the eigenvalues of the deflated blocks untouched. Every operation
//! is serial and in a fixed order.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_ops::Complex;
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::hermitian;

/// Largest matrix [`eigenvalues`] accepts.
pub(crate) const MAX_DIMENSION: usize = 256;

/// QR steps allowed between two deflations.
const MAX_STEPS: u32 = 300;

/// The singular triplets of a matrix whose singular values are positive.
#[derive(Debug, Clone)]
pub(crate) struct Svd {
    /// Singular values, largest first; all positive.
    pub(crate) values: Vec<f64>,
    /// Left singular vectors in columns, one per value.
    pub(crate) left: Matrix<Complex>,
    /// Right singular vectors in columns, one per value.
    pub(crate) right: Matrix<Complex>,
}

/// The singular value decomposition of `x`, restricted to the singular
/// values above rounding.
///
/// # Errors
/// [`QError::InvalidInput`] for an empty or non-finite matrix; what
/// `qemicore_tensor::hermitian::eigh` refuses; [`QError::Cancelled`].
pub(crate) fn svd(ctx: &Ctx, x: &Matrix<Complex>) -> Result<Svd> {
    let (m, n) = (x.rows(), x.cols());
    if m == 0 || n == 0 {
        return Err(QError::InvalidInput {
            field: "svd".into(),
            message: format!("a {m}×{n} matrix has no singular values"),
        });
    }
    let size = m + n;
    let mut embedded = Matrix::zeros(size, size);
    for j in 0..n {
        for i in 0..m {
            let value = x.get(i, j);
            embedded.set(i, m + j, value);
            embedded.set(m + j, i, value.conj());
        }
    }
    let (ascending, vectors) = hermitian::eigh(ctx, &embedded)?;
    let largest = ascending[size - 1];
    let floor = largest * f64::EPSILON * size as f64;
    let count = (0..m.min(n))
        .take_while(|&i| ascending[size - 1 - i] > floor)
        .count();
    let mut left = Matrix::zeros(m, count);
    let mut right = Matrix::zeros(n, count);
    let mut values = Vec::with_capacity(count);
    for k in 0..count {
        let column = size - 1 - k;
        values.push(ascending[column]);
        for i in 0..m {
            left.set(i, k, vectors.get(i, column).scale(std::f64::consts::SQRT_2));
        }
        for j in 0..n {
            right.set(
                j,
                k,
                vectors.get(m + j, column).scale(std::f64::consts::SQRT_2),
            );
        }
    }
    Ok(Svd {
        values,
        left,
        right,
    })
}

/// The principal square root.
fn sqrt(z: Complex) -> Complex {
    let modulus = z.abs();
    if modulus == 0.0 {
        return Complex::ZERO;
    }
    let re = (0.5 * (modulus + z.re)).max(0.0).sqrt();
    let im = (0.5 * (modulus - z.re)).max(0.0).sqrt();
    Complex::new(re, if z.im < 0.0 { -im } else { im })
}

/// The eigenvalues of `[[a, b], [c, d]]`, the one nearer `d` first.
fn two_by_two(a: Complex, b: Complex, c: Complex, d: Complex) -> (Complex, Complex) {
    let mean = (a + d).scale(0.5);
    let half = (a - d).scale(0.5);
    let root = sqrt(half * half + b * c);
    let (plus, minus) = (mean + root, mean - root);
    if (plus - d).abs() <= (minus - d).abs() {
        (plus, minus)
    } else {
        (minus, plus)
    }
}

/// Reduce the row-major `n × n` matrix `h` to upper Hessenberg form by
/// Householder similarity transformations.
fn hessenberg(ctx: &Ctx, h: &mut [Complex], n: usize) -> Result<()> {
    let mut v = vec![Complex::ZERO; n];
    for k in 0..n.saturating_sub(2) {
        ctx.check_cancelled()?;
        let norm = (k + 1..n)
            .fold(0.0, |acc, i| acc + h[i * n + k].norm_sqr())
            .sqrt();
        if norm == 0.0 {
            continue;
        }
        let head = h[(k + 1) * n + k];
        // α = −e^{i·arg(head)}·‖x‖, so that x − α e₁ does not cancel.
        let alpha = if head.abs() == 0.0 {
            Complex::real(-norm)
        } else {
            head.scale(-norm / head.abs())
        };
        let mut length = 0.0;
        for i in k + 1..n {
            v[i] = h[i * n + k];
            if i == k + 1 {
                v[i] = v[i] - alpha;
            }
            length += v[i].norm_sqr();
        }
        if length == 0.0 {
            continue;
        }
        let scale = 1.0 / length.sqrt();
        for value in &mut v[k + 1..n] {
            *value = value.scale(scale);
        }
        // H ← (I − 2vv†) H.
        for j in 0..n {
            let dot = (k + 1..n).fold(Complex::ZERO, |acc, i| acc + v[i].conj() * h[i * n + j]);
            for i in k + 1..n {
                h[i * n + j] = h[i * n + j] - (v[i] * dot).scale(2.0);
            }
        }
        // H ← H (I − 2vv†).
        for i in 0..n {
            let dot = (k + 1..n).fold(Complex::ZERO, |acc, j| acc + h[i * n + j] * v[j]);
            for j in k + 1..n {
                h[i * n + j] = h[i * n + j] - (dot * v[j].conj()).scale(2.0);
            }
        }
        for i in k + 2..n {
            h[i * n + k] = Complex::ZERO;
        }
    }
    Ok(())
}

/// One shifted QR step on the active block `low..=high` of the Hessenberg
/// matrix `h`: `H − μ = QR`, `H ← RQ + μ`.
fn qr_step(h: &mut [Complex], n: usize, low: usize, high: usize, shift: Complex) {
    for i in low..=high {
        h[i * n + i] = h[i * n + i] - shift;
    }
    let mut rotations = Vec::with_capacity(high - low);
    for k in low..high {
        let (a, b) = (h[k * n + k], h[(k + 1) * n + k]);
        let r = (a.norm_sqr() + b.norm_sqr()).sqrt();
        let (c, s) = if r == 0.0 {
            (Complex::ONE, Complex::ZERO)
        } else {
            (a.scale(1.0 / r), b.scale(1.0 / r))
        };
        // G = [[c̄, s̄], [−s, c]] sends (a, b) to (r, 0).
        for j in k..=high {
            let (x, y) = (h[k * n + j], h[(k + 1) * n + j]);
            h[k * n + j] = c.conj() * x + s.conj() * y;
            h[(k + 1) * n + j] = c * y - s * x;
        }
        h[(k + 1) * n + k] = Complex::ZERO;
        rotations.push((c, s));
    }
    for (offset, (c, s)) in rotations.into_iter().enumerate() {
        let k = low + offset;
        // Columns k, k + 1 times G†; R is upper triangular, so rows below
        // k + 1 are zero there.
        for i in low..=k + 1 {
            let (x, y) = (h[i * n + k], h[i * n + k + 1]);
            h[i * n + k] = x * c + y * s;
            h[i * n + k + 1] = y * c.conj() - x * s.conj();
        }
    }
    for i in low..=high {
        h[i * n + i] += shift;
    }
}

/// The eigenvalues of a square complex matrix, in the order the iteration
/// deflates them (last row first).
///
/// # Errors
/// [`QError::InvalidInput`] for a matrix that is not square or not finite;
/// [`QError::Unsupported`] above [`MAX_DIMENSION`]; [`QError::Numeric`]
/// when the iteration does not deflate within its step limit;
/// [`QError::Cancelled`].
pub(crate) fn eigenvalues(ctx: &Ctx, a: &Matrix<Complex>) -> Result<Vec<Complex>> {
    let n = a.rows();
    if a.cols() != n {
        return Err(QError::InvalidInput {
            field: "eigenvalues".into(),
            message: format!("a {n}×{} matrix is not square", a.cols()),
        });
    }
    if n > MAX_DIMENSION {
        return Err(QError::Unsupported {
            what: format!("the eigenvalues of a general matrix of dimension {n}"),
            hint: Some(format!("the dense iteration stops at {MAX_DIMENSION}")),
        });
    }
    let mut h = vec![Complex::ZERO; n * n];
    let mut scale = 0.0f64;
    for i in 0..n {
        for j in 0..n {
            let value = a.get(i, j);
            scale = scale.max(value.abs());
            h[i * n + j] = value;
        }
    }
    if !scale.is_finite() {
        return Err(QError::InvalidInput {
            field: "eigenvalues".into(),
            message: "the matrix is not finite".into(),
        });
    }
    hessenberg(ctx, &mut h, n)?;
    let mut found = Vec::with_capacity(n);
    let mut remaining = n;
    let mut steps = 0u32;
    while remaining > 0 {
        ctx.check_cancelled()?;
        let high = remaining - 1;
        // The active block starts below the last negligible subdiagonal.
        let mut low = high;
        while low > 0 {
            let neighbours = h[(low - 1) * n + low - 1].abs() + h[low * n + low].abs();
            let reference = if neighbours == 0.0 { scale } else { neighbours };
            if h[low * n + low - 1].abs() <= f64::EPSILON * reference {
                h[low * n + low - 1] = Complex::ZERO;
                break;
            }
            low -= 1;
        }
        if low == high {
            found.push(h[high * n + high]);
            remaining -= 1;
            steps = 0;
            continue;
        }
        let (a11, a12) = (h[(high - 1) * n + high - 1], h[(high - 1) * n + high]);
        let (a21, a22) = (h[high * n + high - 1], h[high * n + high]);
        let (near, far) = two_by_two(a11, a12, a21, a22);
        if low + 1 == high {
            found.push(near);
            found.push(far);
            remaining -= 2;
            steps = 0;
            continue;
        }
        steps += 1;
        if steps > MAX_STEPS {
            return Err(QError::Numeric {
                operation: "general::eigenvalues".into(),
                message: format!(
                    "the QR iteration did not deflate a block of {} in {MAX_STEPS} steps",
                    high - low + 1
                ),
            });
        }
        // An exceptional shift every tenth step breaks a cycle the
        // Wilkinson shift can fall into.
        let shift = if steps.is_multiple_of(10) {
            a22 + Complex::real(a21.abs() + h[(high - 1) * n + high - 2].abs())
        } else {
            near
        };
        qr_step(&mut h, n, low, high, shift);
    }
    Ok(found)
}

#[cfg(test)]
mod tests {
    use super::*;
    use qemicore_sim::rng::SplitMix64;

    fn random(rng: &mut SplitMix64, rows: usize, cols: usize) -> Matrix<Complex> {
        let mut m = Matrix::zeros(rows, cols);
        for j in 0..cols {
            for i in 0..rows {
                m.set(
                    i,
                    j,
                    Complex::new(rng.next_f64() - 0.5, rng.next_f64() - 0.5),
                );
            }
        }
        m
    }

    fn product(a: &Matrix<Complex>, b: &Matrix<Complex>) -> Matrix<Complex> {
        let mut out = Matrix::zeros(a.rows(), b.cols());
        for j in 0..b.cols() {
            for i in 0..a.rows() {
                let value =
                    (0..a.cols()).fold(Complex::ZERO, |acc, k| acc + a.get(i, k) * b.get(k, j));
                out.set(i, j, value);
            }
        }
        out
    }

    /// `X = UΣV†` with orthonormal columns, on a tall, a wide and a
    /// rank-deficient matrix.
    #[test]
    fn the_embedding_returns_a_singular_value_decomposition() {
        let ctx = Ctx::new();
        let mut rng = SplitMix64::new(5);
        let tall = random(&mut rng, 6, 4);
        let wide = random(&mut rng, 3, 7);
        // Rank two: the product of a 5×2 and a 2×6 matrix.
        let low = product(&random(&mut rng, 5, 2), &random(&mut rng, 2, 6));
        for (x, rank) in [(&tall, 4), (&wide, 3), (&low, 2)] {
            let out = svd(&ctx, x).unwrap();
            assert_eq!(out.values.len(), rank);
            assert!(out.values.windows(2).all(|w| w[0] >= w[1]));
            for i in 0..x.rows() {
                for j in 0..x.cols() {
                    let rebuilt = (0..rank).fold(Complex::ZERO, |acc, k| {
                        acc + (out.left.get(i, k) * out.right.get(j, k).conj()).scale(out.values[k])
                    });
                    assert!((rebuilt - x.get(i, j)).abs() < 1e-12);
                }
            }
            for a in 0..rank {
                for b in 0..rank {
                    let expected = if a == b { 1.0 } else { 0.0 };
                    for side in [&out.left, &out.right] {
                        let dot = (0..side.rows()).fold(Complex::ZERO, |acc, i| {
                            acc + side.get(i, a).conj() * side.get(i, b)
                        });
                        assert!((dot - Complex::real(expected)).abs() < 1e-12);
                    }
                }
            }
        }
        assert!(svd(&ctx, &Matrix::zeros(0, 3)).is_err());
    }

    /// The companion matrix of `Π(z − r_k)` has the roots `r_k`; a matrix
    /// `S D S⁻¹` built from a triangular `S` has the diagonal of `D`.
    #[test]
    fn the_qr_iteration_finds_known_spectra() {
        let ctx = Ctx::new();
        let roots = [
            Complex::new(0.3, 0.4),
            Complex::new(-1.0, 0.2),
            Complex::new(0.0, -0.9),
            Complex::new(0.6, -0.6),
            Complex::new(1.1, 0.0),
            Complex::new(-0.2, -0.1),
        ];
        // Coefficients of the monic polynomial, lowest degree first.
        let mut coefficients = vec![Complex::ONE];
        for root in roots {
            let mut next = vec![Complex::ZERO; coefficients.len() + 1];
            for (k, c) in coefficients.iter().enumerate() {
                next[k + 1] += *c;
                next[k] = next[k] - *c * root;
            }
            coefficients = next;
        }
        let n = roots.len();
        let mut companion = Matrix::zeros(n, n);
        for i in 0..n - 1 {
            companion.set(i, i + 1, Complex::ONE);
        }
        for (j, coefficient) in coefficients.iter().enumerate().take(n) {
            companion.set(n - 1, j, -*coefficient);
        }
        let found = eigenvalues(&ctx, &companion).unwrap();
        assert_eq!(found.len(), n);
        for root in roots {
            let nearest = found
                .iter()
                .map(|z| (*z - root).abs())
                .fold(f64::INFINITY, f64::min);
            assert!(nearest < 1e-10, "{root:?}: {nearest:e}");
        }
        // S unit lower triangular, so S⁻¹ is by forward substitution.
        let mut rng = SplitMix64::new(9);
        let size = 9;
        let diagonal: Vec<Complex> = (0..size)
            .map(|_| Complex::new(rng.next_f64() - 0.5, rng.next_f64() - 0.5))
            .collect();
        let mut s = Matrix::identity(size);
        for j in 0..size {
            for i in j + 1..size {
                s.set(
                    i,
                    j,
                    Complex::new(rng.next_f64() - 0.5, rng.next_f64() - 0.5),
                );
            }
        }
        let mut inverse = Matrix::identity(size);
        for j in 0..size {
            for i in j + 1..size {
                let value = (j..i).fold(Complex::ZERO, |acc, k| {
                    acc - s.get(i, k) * inverse.get(k, j)
                });
                inverse.set(i, j, value);
            }
        }
        let mut scaled = s.clone();
        for (j, value) in diagonal.iter().enumerate() {
            for i in 0..size {
                scaled.set(i, j, s.get(i, j) * *value);
            }
        }
        let found = eigenvalues(&ctx, &product(&scaled, &inverse)).unwrap();
        for value in &diagonal {
            let nearest = found
                .iter()
                .map(|z| (*z - *value).abs())
                .fold(f64::INFINITY, f64::min);
            assert!(nearest < 1e-9, "{value:?}: {nearest:e}");
        }
        // A real rotation has the pair e^{±iθ}; a 1×1 matrix its entry.
        let (sin, cos) = 0.7f64.sin_cos();
        let mut rotation = Matrix::zeros(2, 2);
        rotation.set(0, 0, Complex::real(cos));
        rotation.set(0, 1, Complex::real(-sin));
        rotation.set(1, 0, Complex::real(sin));
        rotation.set(1, 1, Complex::real(cos));
        let pair = eigenvalues(&ctx, &rotation).unwrap();
        assert!((pair[0].im.abs() - sin).abs() < 1e-14 && (pair[0].re - cos).abs() < 1e-14);
        assert!((pair[0].im + pair[1].im).abs() < 1e-14);
        assert!(eigenvalues(&ctx, &Matrix::zeros(2, 3)).is_err());
    }
}
