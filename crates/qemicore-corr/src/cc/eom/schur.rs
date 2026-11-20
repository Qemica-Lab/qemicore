//! Eigenvalues and invariant subspaces of a small real matrix that is not
//! symmetric.
//!
//! The similarity-transformed Hamiltonian is not Hermitian, so the matrix a
//! Davidson iteration projects it to is not symmetric and its eigenvalues
//! need not be real. This module is the dense solver for that small matrix,
//! written here because the workspace's linear algebra only diagonalises
//! symmetric ones.
//!
//! # Method
//!
//! The textbook route: Householder reduction to upper Hessenberg form, then
//! Francis's implicitly double-shifted QR iteration to a real Schur form
//! `A = Z T Zᵀ` with `Z` orthogonal and `T` upper triangular except for
//! `2 × 2` diagonal blocks, each of which holds one complex-conjugate pair
//! (a `2 × 2` block whose eigenvalues turn out real is rotated to triangular
//! form, so a block that remains *is* a complex pair). Invariant subspaces
//! are then read off `T` by back-substitution, in real arithmetic
//! throughout: one vector for a real eigenvalue, and for a complex pair two
//! real vectors spanning the pair's invariant plane.
//!
//! Everything is serial and data-independent in its order of operations, so
//! the result is the same on every run and every thread count.

use qemicore_common::{QError, Result};

/// QR sweeps allowed per deflation before the iteration is declared stuck.
const MAX_SWEEPS: u32 = 120;

/// The looser deflation test applied once [`MAX_SWEEPS`] sweeps have not
/// met the strict one, relative to the two diagonal neighbours.
///
/// What stalls is a cluster of eigenvalues that coincide to rounding — a
/// degenerate level of a symmetric molecule, which the projected matrix,
/// built from computed products, holds only to the products' rounding. Its
/// subdiagonal elements are then that rounding (`3e-12` relative was seen
/// for methane in a subspace of eighteen), the shifts cannot resolve the
/// cluster further, and the strict test (`ε`) is never met. Setting such an
/// element to zero moves the eigenvalues of a well-conditioned block by no
/// more than its size, far below any convergence tolerance of the
/// iteration that asked. Never reached by a block the strict test deflates,
/// so no result that met it changes.
const STALLED_DEFLATION: f64 = 1e-9;

/// One real eigenvalue, or one complex-conjugate pair.
#[derive(Debug, Clone)]
pub(super) struct Eigen {
    /// Real part of the eigenvalue.
    pub(super) re: f64,
    /// Imaginary part: zero for a real eigenvalue, positive for a pair
    /// (which stands for `re ± i·im`).
    pub(super) im: f64,
    /// One unit vector for a real eigenvalue; two real vectors spanning the
    /// invariant plane of a pair.
    pub(super) vectors: Vec<Vec<f64>>,
}

fn stuck() -> QError {
    QError::Numeric {
        operation: "eom/schur".into(),
        message: format!(
            "the QR iteration on the projected matrix did not deflate in {MAX_SWEEPS} sweeps"
        ),
    }
}

/// A row-major square matrix with the two operations the reduction applies.
struct Square {
    n: usize,
    a: Vec<f64>,
}

impl Square {
    fn at(&self, i: usize, j: usize) -> f64 {
        self.a[i * self.n + j]
    }

    fn set(&mut self, i: usize, j: usize, value: f64) {
        self.a[i * self.n + j] = value;
    }

    /// Rows `first..first + v.len()`, columns `from..n`:
    /// `M ← (1 − β v vᵀ) M`.
    fn reflect_rows(&mut self, first: usize, v: &[f64], beta: f64, from: usize) {
        for j in from..self.n {
            let mut dot = 0.0;
            for (k, x) in v.iter().enumerate() {
                dot += x * self.at(first + k, j);
            }
            let scaled = beta * dot;
            for (k, x) in v.iter().enumerate() {
                self.a[(first + k) * self.n + j] -= scaled * x;
            }
        }
    }

    /// Columns `first..first + v.len()`, rows `0..until`:
    /// `M ← M (1 − β v vᵀ)`.
    fn reflect_columns(&mut self, first: usize, v: &[f64], beta: f64, until: usize) {
        for i in 0..until {
            let mut dot = 0.0;
            for (k, x) in v.iter().enumerate() {
                dot += x * self.at(i, first + k);
            }
            let scaled = beta * dot;
            for (k, x) in v.iter().enumerate() {
                self.a[i * self.n + first + k] -= scaled * x;
            }
        }
    }
}

/// The Householder vector `v` and factor `β` with `(1 − β v vᵀ) x = α e₁`,
/// or `None` when `x` is already a multiple of `e₁` with nothing below.
fn householder(x: &[f64]) -> Option<(Vec<f64>, f64)> {
    let mut tail = 0.0;
    for value in &x[1..] {
        tail += value * value;
    }
    if tail == 0.0 {
        return None;
    }
    let norm = (x[0] * x[0] + tail).sqrt();
    let alpha = if x[0] > 0.0 { -norm } else { norm };
    let mut v = x.to_vec();
    v[0] -= alpha;
    let squared = v[0] * v[0] + tail;
    Some((v, 2.0 / squared))
}

/// The real Schur form of `a`: `(T, Z)` with `a = Z T Zᵀ`.
fn real_schur(a: &[f64], n: usize) -> Result<(Square, Square)> {
    let mut t = Square { n, a: a.to_vec() };
    let mut z = Square {
        n,
        a: vec![0.0; n * n],
    };
    for i in 0..n {
        z.set(i, i, 1.0);
    }
    // Hessenberg form.
    for k in 0..n.saturating_sub(2) {
        let column: Vec<f64> = (k + 1..n).map(|i| t.at(i, k)).collect();
        if let Some((v, beta)) = householder(&column) {
            t.reflect_rows(k + 1, &v, beta, k);
            t.reflect_columns(k + 1, &v, beta, n);
            z.reflect_columns(k + 1, &v, beta, n);
            for i in k + 2..n {
                t.set(i, k, 0.0);
            }
        }
    }
    let scale = t.a.iter().fold(0.0_f64, |m, x| m.max(x.abs()));

    let mut hi = n;
    let mut sweeps = 0;
    // `hi` is one past the last row of the block still being reduced.
    while hi > 1 {
        let last = hi - 1;
        // The lowest negligible subdiagonal element splits the block.
        let mut low = last;
        while low > 0 {
            let neighbours = t.at(low - 1, low - 1).abs() + t.at(low, low).abs();
            let reference = if neighbours == 0.0 { scale } else { neighbours };
            if t.at(low, low - 1).abs() <= f64::EPSILON * reference {
                t.set(low, low - 1, 0.0);
                break;
            }
            low -= 1;
        }
        if low == last {
            hi -= 1;
            sweeps = 0;
            continue;
        }
        if low + 1 == last {
            standardise(&mut t, &mut z, low);
            hi -= 2;
            sweeps = 0;
            continue;
        }
        sweeps += 1;
        if sweeps > MAX_SWEEPS {
            // A cluster of coinciding eigenvalues has subdiagonal elements
            // that are rounding and that no shift reduces below the strict
            // test. Deflate at the smallest of them if it passes the looser
            // one; anything larger is a genuine failure.
            let Some(split) = noise_split(&t, low, last) else {
                return Err(stuck());
            };
            t.set(split, split - 1, 0.0);
            sweeps = 0;
            continue;
        }
        francis_sweep(&mut t, &mut z, low, last, sweeps);
    }
    if t.a.iter().chain(&z.a).any(|x| !x.is_finite()) {
        return Err(QError::Numeric {
            operation: "eom/schur".into(),
            message: "the projected matrix or its Schur form is not finite".into(),
        });
    }
    Ok((t, z))
}

/// The row `k` in `low + 1..=last` whose subdiagonal element is smallest
/// relative to its two diagonal neighbours, if that ratio is at most
/// [`STALLED_DEFLATION`].
fn noise_split(t: &Square, low: usize, last: usize) -> Option<usize> {
    let mut best: Option<(usize, f64)> = None;
    for k in low + 1..=last {
        let neighbours = t.at(k - 1, k - 1).abs() + t.at(k, k).abs();
        if neighbours == 0.0 {
            continue;
        }
        let ratio = t.at(k, k - 1).abs() / neighbours;
        if best.is_none_or(|(_, held)| ratio < held) {
            best = Some((k, ratio));
        }
    }
    best.and_then(|(k, ratio)| (ratio <= STALLED_DEFLATION).then_some(k))
}

/// One implicit double-shift sweep over rows `low..=last` (at least three).
fn francis_sweep(t: &mut Square, z: &mut Square, low: usize, last: usize, sweeps: u32) {
    let n = t.n;
    let m = last - 1;
    // Sum and product of the two shifts: the eigenvalues of the trailing
    // 2×2 block, or, when the iteration has stalled, the exceptional pair
    // `t_nn + (0.75 ± 0.661i)·s` of EISPACK's `hqr` — centred on the last
    // diagonal element, as `hqr` centres it by shifting the matrix. (Centred
    // on zero instead, the pair is far from a spectrum that does not contain
    // zero, and a symmetric degenerate block — methane's — never deflates.)
    let (sum, product) = if sweeps.is_multiple_of(10) {
        let s = t.at(last, m).abs() + t.at(m, m - 1).abs();
        let centre = t.at(last, last) + 0.75 * s;
        (2.0 * centre, centre * centre + 0.4375 * s * s)
    } else {
        (
            t.at(m, m) + t.at(last, last),
            t.at(m, m) * t.at(last, last) - t.at(m, last) * t.at(last, m),
        )
    };
    let mut x = t.at(low, low) * t.at(low, low) + t.at(low, low + 1) * t.at(low + 1, low)
        - sum * t.at(low, low)
        + product;
    let mut y = t.at(low + 1, low) * (t.at(low, low) + t.at(low + 1, low + 1) - sum);
    let mut w = t.at(low + 1, low) * t.at(low + 2, low + 1);
    for k in low..last - 1 {
        if let Some((v, beta)) = householder(&[x, y, w]) {
            let from = if k > low { k - 1 } else { low };
            t.reflect_rows(k, &v, beta, from);
            t.reflect_columns(k, &v, beta, (k + 4).min(last + 1));
            z.reflect_columns(k, &v, beta, n);
        }
        if k > low {
            t.set(k + 1, k - 1, 0.0);
            t.set(k + 2, k - 1, 0.0);
        }
        x = t.at(k + 1, k);
        y = t.at(k + 2, k);
        if k + 3 <= last {
            w = t.at(k + 3, k);
        }
    }
    if let Some((v, beta)) = householder(&[x, y]) {
        t.reflect_rows(m, &v, beta, m - 1);
        t.reflect_columns(m, &v, beta, last + 1);
        z.reflect_columns(m, &v, beta, n);
    }
    t.set(last, m - 1, 0.0);
}

/// Bring the 2×2 diagonal block at rows `p, p + 1` to upper triangular form
/// when its eigenvalues are real; leave it when they are a complex pair.
fn standardise(t: &mut Square, z: &mut Square, p: usize) {
    let n = t.n;
    let (a, b, c, d) = (
        t.at(p, p),
        t.at(p, p + 1),
        t.at(p + 1, p),
        t.at(p + 1, p + 1),
    );
    if c == 0.0 {
        return;
    }
    let half = 0.5 * (a - d);
    let discriminant = half * half + b * c;
    if discriminant < 0.0 {
        return;
    }
    // The eigenvalue farther from `d`, so its eigenvector `(λ − d, c)` is the
    // better conditioned of the two.
    let root = discriminant.sqrt();
    let lambda = 0.5 * (a + d) + if half >= 0.0 { root } else { -root };
    let (v0, v1) = (lambda - d, c);
    let norm = v0.hypot(v1);
    let (cosine, sine) = (v0 / norm, v1 / norm);
    // G = [[cos, −sin], [sin, cos]]; T ← Gᵀ T G, Z ← Z G.
    for j in p..n {
        let (upper, lower) = (t.at(p, j), t.at(p + 1, j));
        t.set(p, j, cosine * upper + sine * lower);
        t.set(p + 1, j, -sine * upper + cosine * lower);
    }
    for i in 0..p + 2 {
        let (left, right) = (t.at(i, p), t.at(i, p + 1));
        t.set(i, p, cosine * left + sine * right);
        t.set(i, p + 1, -sine * left + cosine * right);
    }
    for i in 0..n {
        let (left, right) = (z.at(i, p), z.at(i, p + 1));
        z.set(i, p, cosine * left + sine * right);
        z.set(i, p + 1, -sine * left + cosine * right);
    }
    t.set(p + 1, p, 0.0);
}

/// Solve a dense system of at most four unknowns by elimination with partial
/// pivoting. A pivot below `floor` is replaced by `floor`: that happens only
/// for repeated eigenvalues, where any solution will do.
fn solve_small(matrix: &mut [[f64; 4]; 4], rhs: &mut [f64; 4], size: usize, floor: f64) {
    for col in 0..size {
        let mut pivot = col;
        for row in col + 1..size {
            if matrix[row][col].abs() > matrix[pivot][col].abs() {
                pivot = row;
            }
        }
        matrix.swap(col, pivot);
        rhs.swap(col, pivot);
        if matrix[col][col].abs() < floor {
            matrix[col][col] = if matrix[col][col] < 0.0 {
                -floor
            } else {
                floor
            };
        }
        let pivot_row = matrix[col];
        for row in col + 1..size {
            let factor = matrix[row][col] / pivot_row[col];
            for (element, above) in matrix[row].iter_mut().zip(&pivot_row).skip(col) {
                *element -= factor * above;
            }
            rhs[row] -= factor * rhs[col];
        }
    }
    for row in (0..size).rev() {
        let mut acc = rhs[row];
        for k in row + 1..size {
            acc -= matrix[row][k] * rhs[k];
        }
        rhs[row] = acc / matrix[row][row];
    }
}

/// Sizes of the diagonal blocks of a quasi-triangular matrix, in order.
fn blocks(t: &Square) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut k = 0;
    while k < t.n {
        let size = if k + 1 < t.n && t.at(k + 1, k) != 0.0 {
            2
        } else {
            1
        };
        out.push((k, size));
        k += size;
    }
    out
}

/// The invariant subspace of the diagonal block at `start` of size `q`, in
/// Schur coordinates: columns `X` with `T X = X B`, `B` the block.
fn invariant(
    t: &Square,
    layout: &[(usize, usize)],
    start: usize,
    q: usize,
    floor: f64,
) -> Vec<Vec<f64>> {
    let n = t.n;
    let mut x = vec![vec![0.0; n]; q];
    for (b, column) in x.iter_mut().enumerate() {
        column[start + b] = 1.0;
    }
    let block = |a: usize, b: usize| t.at(start + a, start + b);
    for &(row, p) in layout.iter().rev() {
        if row >= start {
            continue;
        }
        // T_jj X_j − X_j B = −Σ_{l > j} T_jl X_l, unknown X_j of p × q.
        let mut matrix = [[0.0; 4]; 4];
        let mut rhs = [0.0; 4];
        for a in 0..p {
            for b in 0..q {
                let mut acc = 0.0;
                for (l, value) in x[b].iter().enumerate().take(start + q).skip(row + p) {
                    acc -= t.at(row + a, l) * value;
                }
                rhs[a * q + b] = acc;
                for other in 0..p {
                    matrix[a * q + b][other * q + b] += t.at(row + a, row + other);
                }
                for other in 0..q {
                    matrix[a * q + b][a * q + other] -= block(other, b);
                }
            }
        }
        solve_small(&mut matrix, &mut rhs, p * q, floor);
        for a in 0..p {
            for (b, column) in x.iter_mut().enumerate() {
                column[row + a] = rhs[a * q + b];
            }
        }
    }
    x
}

/// Every eigenvalue of the `n × n` row-major matrix `a`, each with a basis
/// of its invariant subspace, in ascending order of the real part (ties in
/// the order the reduction produced them, which is deterministic).
///
/// # Errors
/// Returns [`QError::Numeric`] if the QR iteration does not converge or the
/// input is not finite.
pub(super) fn eigen(a: &[f64], n: usize) -> Result<Vec<Eigen>> {
    if a.len() != n * n {
        return Err(QError::Internal {
            location: "corr/cc/eom/schur".into(),
            message: format!("{} elements for a {n}x{n} matrix", a.len()),
        });
    }
    if a.iter().any(|x| !x.is_finite()) {
        return Err(QError::Numeric {
            operation: "eom/schur".into(),
            message: "the projected matrix has a non-finite element".into(),
        });
    }
    let (t, z) = real_schur(a, n)?;
    let scale = t.a.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    let floor = (f64::EPSILON * scale).max(f64::MIN_POSITIVE);
    let layout = blocks(&t);
    let mut out = Vec::with_capacity(layout.len());
    for &(start, q) in &layout {
        let (re, im) = if q == 1 {
            (t.at(start, start), 0.0)
        } else {
            let (a11, a12, a21, a22) = (
                t.at(start, start),
                t.at(start, start + 1),
                t.at(start + 1, start),
                t.at(start + 1, start + 1),
            );
            let half = 0.5 * (a11 - a22);
            (
                0.5 * (a11 + a22),
                (-(half * half + a12 * a21)).max(0.0).sqrt(),
            )
        };
        let schur = invariant(&t, &layout, start, q, floor);
        // Back to the original coordinates, then orthonormalise the columns.
        let mut vectors: Vec<Vec<f64>> = Vec::with_capacity(q);
        for column in &schur {
            let mut u = vec![0.0; n];
            for (i, slot) in u.iter_mut().enumerate() {
                let mut acc = 0.0;
                for (l, value) in column.iter().enumerate().take(start + q) {
                    acc += z.at(i, l) * value;
                }
                *slot = acc;
            }
            for earlier in &vectors {
                let mut dot = 0.0;
                for (p, r) in earlier.iter().zip(&u) {
                    dot += p * r;
                }
                for (r, p) in u.iter_mut().zip(earlier) {
                    *r -= dot * p;
                }
            }
            let mut norm = 0.0;
            for value in &u {
                norm += value * value;
            }
            let norm = norm.sqrt();
            for value in &mut u {
                *value /= norm;
            }
            vectors.push(u);
        }
        out.push(Eigen { re, im, vectors });
    }
    out.sort_by(|p, q| p.re.total_cmp(&q.re));
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A reproducible matrix with no structure.
    fn scrambled(n: usize, seed: f64) -> Vec<f64> {
        (0..n * n)
            .map(|k| (seed + 1.7 * k as f64).sin() + 0.3 * (0.31 * k as f64 + seed).cos())
            .collect()
    }

    fn apply(a: &[f64], n: usize, x: &[f64]) -> Vec<f64> {
        (0..n)
            .map(|i| (0..n).map(|j| a[i * n + j] * x[j]).sum())
            .collect()
    }

    /// `‖A U − U (Uᵀ A U)‖` for the orthonormal columns `U`.
    fn defect(a: &[f64], n: usize, vectors: &[Vec<f64>]) -> f64 {
        let images: Vec<Vec<f64>> = vectors.iter().map(|u| apply(a, n, u)).collect();
        let mut worst = 0.0_f64;
        for image in &images {
            let mut rest = image.clone();
            for u in vectors {
                let dot: f64 = u.iter().zip(image).map(|(p, q)| p * q).sum();
                for (r, p) in rest.iter_mut().zip(u) {
                    *r -= dot * p;
                }
            }
            worst = worst.max(rest.iter().map(|x| x * x).sum::<f64>().sqrt());
        }
        worst
    }

    #[test]
    fn every_invariant_subspace_of_an_unstructured_matrix_is_invariant() {
        for (n, seed) in [(1, 0.2), (2, 0.9), (3, 1.3), (7, 0.4), (20, 2.2), (41, 5.0)] {
            let a = scrambled(n, seed);
            let found = eigen(&a, n).expect("eigen");
            let mut dimension = 0;
            let mut trace = 0.0;
            let mut pairs = 0;
            for e in &found {
                dimension += e.vectors.len();
                trace += e.re * e.vectors.len() as f64;
                assert_eq!(e.vectors.len(), if e.im > 0.0 { 2 } else { 1 });
                pairs += usize::from(e.im > 0.0);
                assert!(defect(&a, n, &e.vectors) < 1e-10, "n={n}");
                if e.im == 0.0 {
                    // A real eigenvalue is the Rayleigh quotient of its vector.
                    let u = &e.vectors[0];
                    let image = apply(&a, n, u);
                    let quotient: f64 = u.iter().zip(&image).map(|(p, q)| p * q).sum();
                    assert!((quotient - e.re).abs() < 1e-10);
                }
            }
            assert_eq!(dimension, n);
            let exact: f64 = (0..n).map(|i| a[i * n + i]).sum();
            assert!((trace - exact).abs() < 1e-10 * n as f64);
            assert!(found.windows(2).all(|w| w[0].re <= w[1].re));
            if n >= 7 {
                assert!(pairs > 0, "an unstructured matrix of order {n} has pairs");
            }
        }
    }

    #[test]
    fn a_rotation_generator_is_one_complex_pair() {
        // [[1, −2], [2, 1]] has eigenvalues 1 ± 2i.
        let found = eigen(&[1.0, -2.0, 2.0, 1.0], 2).expect("eigen");
        assert_eq!(found.len(), 1);
        assert!((found[0].re - 1.0).abs() < 1e-14 && (found[0].im - 2.0).abs() < 1e-14);
        assert_eq!(found[0].vectors.len(), 2);
    }

    #[test]
    fn a_companion_matrix_returns_the_roots_of_its_polynomial() {
        // (x − 1)(x − 2)(x − 3)(x + 4) = x⁴ − 2x³ − 13x² + 38x − 24.
        let a = [
            2.0, 13.0, -38.0, 24.0, //
            1.0, 0.0, 0.0, 0.0, //
            0.0, 1.0, 0.0, 0.0, //
            0.0, 0.0, 1.0, 0.0,
        ];
        let found = eigen(&a, 4).expect("eigen");
        let roots: Vec<f64> = found.iter().map(|e| e.re).collect();
        for (got, want) in roots.iter().zip([-4.0, 1.0, 2.0, 3.0]) {
            assert!((got - want).abs() < 1e-11, "{roots:?}");
        }
        assert!(found.iter().all(|e| e.im == 0.0));
    }

    #[test]
    fn a_symmetric_matrix_with_a_repeated_eigenvalue_keeps_independent_vectors() {
        // 2·1 + the projector onto (1,1,1)/√3 scaled by 3: eigenvalues 2, 2, 5.
        let a = [3.0, 1.0, 1.0, 1.0, 3.0, 1.0, 1.0, 1.0, 3.0];
        let found = eigen(&a, 3).expect("eigen");
        let values: Vec<f64> = found.iter().map(|e| e.re).collect();
        assert!((values[0] - 2.0).abs() < 1e-13 && (values[1] - 2.0).abs() < 1e-13);
        assert!((values[2] - 5.0).abs() < 1e-13);
        for e in &found {
            assert!(defect(&a, 3, &e.vectors) < 1e-12);
        }
        let (u, w) = (&found[0].vectors[0], &found[1].vectors[0]);
        let overlap: f64 = u.iter().zip(w).map(|(p, q)| p * q).sum();
        assert!(overlap.abs() < 0.999, "the two vectors are parallel");
    }

    /// What a Davidson subspace of a symmetric molecule holds: degenerate
    /// levels, here three triples, known only to the rounding of the
    /// products that built the matrix. The strict deflation test is never
    /// met inside a triple; the stalled one deflates it, and every
    /// eigenvalue is its level's to the size of the noise.
    #[test]
    fn degenerate_levels_known_to_rounding_deflate() {
        let levels = [
            0.4521, 0.4521, 0.4521, 0.6065, 0.6065, 0.6065, 1.0738, 1.0738, 1.0738,
        ];
        let n = levels.len();
        // An orthogonal mixing (a product of plane rotations) and a
        // non-symmetric perturbation of relative size 1e-13.
        let mut q = vec![0.0; n * n];
        for i in 0..n {
            q[i * n + i] = 1.0;
        }
        for (k, angle) in [(0, 0.7), (1, -0.4), (2, 1.1), (3, 0.3), (5, -0.9), (7, 0.5)] {
            for i in 0..n {
                let (p, r) = (k, k + 1);
                let (x, y) = (q[i * n + p], q[i * n + r]);
                let (sine, cosine) = f64::sin_cos(angle);
                q[i * n + p] = cosine * x - sine * y;
                q[i * n + r] = sine * x + cosine * y;
            }
        }
        let noise = scrambled(n, 3.3);
        let mut a = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                let mut value = 0.0;
                for (k, level) in levels.iter().enumerate() {
                    value += q[i * n + k] * level * q[j * n + k];
                }
                a[i * n + j] = value + 1e-13 * noise[i * n + j];
            }
        }
        let found = eigen(&a, n).expect("degenerate levels deflate");
        // A non-symmetric perturbation may split a level into a complex
        // pair of the perturbation's size; a pair counts twice.
        let values: Vec<f64> = found
            .iter()
            .flat_map(|e| std::iter::repeat_n(e.re, e.vectors.len()))
            .collect();
        assert_eq!(values.len(), n);
        for (got, want) in values.iter().zip(&levels) {
            assert!((got - want).abs() < 1e-11, "{values:?}");
        }
        assert!(found.iter().all(|e| e.im.abs() < 1e-11));
    }

    #[test]
    fn a_triangular_matrix_and_a_non_finite_one() {
        let found = eigen(&[1.0, 5.0, 0.0, -1.0], 2).expect("eigen");
        assert!((found[0].re + 1.0).abs() < 1e-15 && (found[1].re - 1.0).abs() < 1e-15);
        assert_eq!(
            eigen(&[1.0, f64::NAN, 0.0, 1.0], 2)
                .expect_err("non-finite")
                .code(),
            "NUMERIC"
        );
        assert_eq!(eigen(&[1.0], 2).expect_err("shape").code(), "INTERNAL");
        assert!(eigen(&[], 0).expect("empty").is_empty());
    }
}
