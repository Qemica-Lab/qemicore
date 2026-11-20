//! Small dense kernels for the domain-local method, each counting its own
//! multiply-adds.
//!
//! Every array is row-major. The work counter is what the method reports as
//! its cost: a kernel adds `m·k·n` for an `m × k` by `k × n` product and the
//! length for a dot product, so the totals are a function of the sizes alone
//! and identical on any number of threads.

/// Multiply-adds performed, accumulated by the kernels.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct Flops(pub(super) u64);

impl Flops {
    /// Add `count` multiply-adds.
    pub(super) fn add(&mut self, count: usize) {
        self.0 = self.0.saturating_add(count as u64);
    }

    /// Fold another counter in.
    pub(super) fn merge(&mut self, other: Self) {
        self.0 = self.0.saturating_add(other.0);
    }
}

/// `out (m × n) += alpha · a (m × k) · b (k × n)`.
#[allow(
    clippy::many_single_char_names,
    reason = "the conventional names of a matrix product"
)]
pub(super) fn gemm(
    alpha: f64,
    a: &[f64],
    b: &[f64],
    (m, k, n): (usize, usize, usize),
    out: &mut [f64],
    flops: &mut Flops,
) {
    for i in 0..m {
        let row = &mut out[i * n..(i + 1) * n];
        for p in 0..k {
            let x = alpha * a[i * k + p];
            for (acc, y) in row.iter_mut().zip(&b[p * n..(p + 1) * n]) {
                *acc += x * y;
            }
        }
    }
    flops.add(m * k * n);
}

/// `out (m × n) += alpha · aᵀ · b` for `a (k × m)` and `b (k × n)`.
#[allow(
    clippy::many_single_char_names,
    reason = "the conventional names of a matrix product"
)]
pub(super) fn gemm_tn(
    alpha: f64,
    a: &[f64],
    b: &[f64],
    (m, k, n): (usize, usize, usize),
    out: &mut [f64],
    flops: &mut Flops,
) {
    for p in 0..k {
        let brow = &b[p * n..(p + 1) * n];
        for i in 0..m {
            let x = alpha * a[p * m + i];
            for (acc, y) in out[i * n..(i + 1) * n].iter_mut().zip(brow) {
                *acc += x * y;
            }
        }
    }
    flops.add(m * k * n);
}

/// `out (m × n) += alpha · a · bᵀ` for `a (m × k)` and `b (n × k)`.
#[allow(
    clippy::many_single_char_names,
    reason = "the conventional names of a matrix product"
)]
pub(super) fn gemm_nt(
    alpha: f64,
    a: &[f64],
    b: &[f64],
    (m, k, n): (usize, usize, usize),
    out: &mut [f64],
    flops: &mut Flops,
) {
    for i in 0..m {
        let arow = &a[i * k..(i + 1) * k];
        for j in 0..n {
            let mut acc = 0.0;
            for (x, y) in arow.iter().zip(&b[j * k..(j + 1) * k]) {
                acc += x * y;
            }
            out[i * n + j] += alpha * acc;
        }
    }
    flops.add(m * k * n);
}

/// `a · b` as a new `m × n` array.
pub(super) fn product(
    a: &[f64],
    b: &[f64],
    dims: (usize, usize, usize),
    flops: &mut Flops,
) -> Vec<f64> {
    let mut out = vec![0.0; dims.0 * dims.2];
    gemm(1.0, a, b, dims, &mut out, flops);
    out
}

/// `aᵀ · b` as a new `m × n` array, `a` being `k × m`.
pub(super) fn product_tn(
    a: &[f64],
    b: &[f64],
    dims: (usize, usize, usize),
    flops: &mut Flops,
) -> Vec<f64> {
    let mut out = vec![0.0; dims.0 * dims.2];
    gemm_tn(1.0, a, b, dims, &mut out, flops);
    out
}

/// `a · bᵀ` as a new `m × n` array, `b` being `n × k`.
pub(super) fn product_nt(
    a: &[f64],
    b: &[f64],
    dims: (usize, usize, usize),
    flops: &mut Flops,
) -> Vec<f64> {
    let mut out = vec![0.0; dims.0 * dims.2];
    gemm_nt(1.0, a, b, dims, &mut out, flops);
    out
}

/// `Σ x_i y_i`, serially.
pub(super) fn dot(x: &[f64], y: &[f64], flops: &mut Flops) -> f64 {
    let mut acc = 0.0;
    for (a, b) in x.iter().zip(y) {
        acc += a * b;
    }
    flops.add(x.len());
    acc
}

/// `y += alpha · x`.
pub(super) fn axpy(alpha: f64, x: &[f64], y: &mut [f64], flops: &mut Flops) {
    for (acc, v) in y.iter_mut().zip(x) {
        *acc += alpha * v;
    }
    flops.add(x.len());
}

/// The transpose of an `m × n` array.
pub(super) fn transpose(a: &[f64], m: usize, n: usize) -> Vec<f64> {
    let mut out = vec![0.0; m * n];
    for i in 0..m {
        for j in 0..n {
            out[j * m + i] = a[i * n + j];
        }
    }
    out
}

/// The `rows × cols` sub-block of the square `dim × dim` array `full` at
/// the given row and column indices.
pub(super) fn gather(full: &[f64], dim: usize, rows: &[usize], cols: &[usize]) -> Vec<f64> {
    let mut out = Vec::with_capacity(rows.len() * cols.len());
    for &r in rows {
        let row = &full[r * dim..(r + 1) * dim];
        out.extend(cols.iter().map(|&c| row[c]));
    }
    out
}

/// `zaᵀ · block · zb` for a block gathered between two domains: the
/// projection of an operator on the projected atomic orbitals into two
/// spaces. `za` is `ma × na`, `block` is `ma × mb`, `zb` is `mb × nb`.
pub(super) fn sandwich(
    za: &[f64],
    block: &[f64],
    zb: &[f64],
    (ma, na): (usize, usize),
    (mb, nb): (usize, usize),
    flops: &mut Flops,
) -> Vec<f64> {
    let half = product(block, zb, (ma, mb, nb), flops);
    product_tn(za, &half, (na, ma, nb), flops)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pattern(len: usize, seed: f64) -> Vec<f64> {
        (0..len).map(|n| (seed + 0.37 * n as f64).sin()).collect()
    }

    /// The three products against the definition written as a triple loop,
    /// and the counter against `m·k·n`.
    #[test]
    fn products_match_the_definition_and_count_their_work() {
        let (m, k, n) = (3, 4, 2);
        let a = pattern(m * k, 0.1);
        let b = pattern(k * n, 0.7);
        let mut flops = Flops::default();
        let ab = product(&a, &b, (m, k, n), &mut flops);
        let at = transpose(&a, m, k);
        let atb = product_tn(&at, &b, (m, k, n), &mut flops);
        let bt = transpose(&b, k, n);
        let abt = product_nt(&a, &bt, (m, k, n), &mut flops);
        for i in 0..m {
            for j in 0..n {
                let mut want = 0.0;
                for p in 0..k {
                    want += a[i * k + p] * b[p * n + j];
                }
                for got in [ab[i * n + j], atb[i * n + j], abt[i * n + j]] {
                    assert!((got - want).abs() < 1e-14);
                }
            }
        }
        assert_eq!(flops.0, 3 * (m * k * n) as u64);
    }
}
