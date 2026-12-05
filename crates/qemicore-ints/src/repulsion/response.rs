//! The molecular-orbital blocks `(ai|bj)` and `(ab|ij)` of the exact
//! integrals, for a stability or response solve to hold as matrices.
//!
//! # Why
//!
//! A Hessian-vector product on the density route builds the response density,
//! contracts it with the four-index integrals and projects the result back:
//! one full pass over the integrals per product. A stability analysis of a
//! closed-shell solution spends a few hundred products over four rotation
//! classes, and on ethanol in cc-pVDZ that was 1.0 s of a 1.5 s calculation.
//! Every one of those operators is the Fock-block term plus a combination of
//! the two blocks formed here (see
//! [`qemicore_tensor::mean_field::ResponseBlocks`]), so forming them once —
//! about the cost of two Fock builds — turns each product into `O(o²v²)`
//! multiply-adds over data that fits in cache.
//!
//! # How
//!
//! The occupied ket index is taken in chunks so the intermediate stays small.
//! For a chunk `J` of occupied orbitals, one task per bra pair `μ ≥ ν` unpacks
//! the ket square `(μν|λσ)` and forms `U[μν][p][j] = Σ_λσ C_λp (μν|λσ) C_σj`
//! for every orbital `p` and `j ∈ J` — two small GEMMs. Then for each `j`:
//! the column `U[·][b][j]` of a virtual `b` is the bra square `(μν|bj)`, and
//! `C_vᵀ (μν|bj) C_o` is row `bj` of the Coulomb block; the column of an
//! occupied `i` is `(μν|ij)`, and `C_vᵀ (μν|ij) C_v` holds `(ab|ij)` for every
//! `a`, `b`.
//!
//! # Determinism
//!
//! Every task writes its own output and every element is one fixed chain of
//! serial GEMMs, so the blocks are bitwise independent of the thread count.
//!
//! # When it declines
//!
//! When the two blocks would hold more values than the integrals themselves:
//! the route exists to make the analysis cheap, not to make it the largest
//! allocation of the run. Past that point (`2 (ov)² > n⁴/8` for packed storage,
//! a large virtual space) the density route is the cheaper one anyway.

use qemicore_common::ctx::{Ctx, MemoryBudget};
use qemicore_common::{QError, Result};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::gemm::{self, MatMut, MatRef, Mode, Op, Order};
use qemicore_tensor::mean_field::ResponseBlocks;
use rayon::prelude::*;

use crate::packed::PackedEri;

/// Bytes the occupied-chunk intermediate `U` may take.
const CHUNK_BYTES: usize = 8 << 20;

/// Consecutive bra pairs one first-half task unpacks together. For a ket pair
/// above them, packed storage holds their values side by side, so a block
/// reads one short run per ket pair instead of one cache line per value.
const BRA_BLOCK: usize = 16;

/// The exact integrals a transform reads.
#[derive(Clone, Copy)]
pub(super) enum Source<'a> {
    /// The `n⁴` array.
    Dense { n: usize, values: &'a [f64] },
    /// One value per 8-fold symmetry class.
    Packed(&'a PackedEri),
}

impl Source<'_> {
    fn n(self) -> usize {
        match self {
            Self::Dense { n, .. } => n,
            Self::Packed(packed) => packed.n(),
        }
    }

    /// Values the source holds, the yardstick for declining.
    fn held(self) -> usize {
        match self {
            Self::Dense { values, .. } => values.len(),
            Self::Packed(packed) => packed.values().len(),
        }
    }

    /// The ket squares of the `count` bra pairs from `first` on, side by
    /// side: `stack[λ·ld + b·n + σ] = (μ_b ν_b|λσ)` with `ld = count·n`;
    /// `pairs[K]` is the `(λ, σ)` of pair index `K`.
    fn ket_squares(self, first: usize, count: usize, pairs: &[(usize, usize)], stack: &mut [f64]) {
        let n = self.n();
        let ld = count * n;
        match self {
            Self::Dense { values, .. } => {
                for b in 0..count {
                    let (mu, nu) = pairs[first + b];
                    let start = (mu * n + nu) * n * n;
                    for lambda in 0..n {
                        stack[lambda * ld + b * n..lambda * ld + (b + 1) * n]
                            .copy_from_slice(&values[start + lambda * n..start + (lambda + 1) * n]);
                    }
                }
            }
            Self::Packed(packed) => {
                let values = packed.values();
                let tri = |p: usize| p * (p + 1) / 2;
                let mut put = |b: usize, ket: usize, value: f64| {
                    let (lambda, sigma) = pairs[ket];
                    stack[lambda * ld + b * n + sigma] = value;
                    stack[sigma * ld + b * n + lambda] = value;
                };
                // Ket pairs up to each bra pair: that bra pair's own row.
                for b in 0..count {
                    let bra = first + b;
                    for (ket, &value) in values[tri(bra)..=tri(bra) + bra].iter().enumerate() {
                        put(b, ket, value);
                    }
                }
                // Ket pairs above: row `ket`, columns `first..first + count`.
                for ket in first + 1..pairs.len() {
                    let row = &values[tri(ket) + first..tri(ket) + (first + count).min(ket)];
                    for (b, &value) in row.iter().enumerate() {
                        put(b, ket, value);
                    }
                }
            }
        }
    }
}

/// A contiguous `n × cols` row-major copy of a column-major matrix.
fn row_major(matrix: &Matrix<f64>) -> Vec<f64> {
    let (rows, cols) = (matrix.rows(), matrix.cols());
    let mut out = vec![0.0; rows * cols];
    for c in 0..cols {
        for r in 0..rows {
            out[r * cols + c] = matrix.get(r, c);
        }
    }
    out
}

pub(super) fn shape(message: String) -> QError {
    QError::InvalidInput {
        field: "basis.two_electron".into(),
        message,
    }
}

/// The blocks over `occupied` and `virtual_` (functions by orbitals), or
/// `None` when they would outweigh the integrals held.
///
/// # Errors
/// Refuses coefficient matrices whose row count is not the basis size;
/// propagates memory-budget refusals and cancellation.
#[allow(
    clippy::too_many_lines,
    reason = "the two half-transforms and the two block assemblies are one algorithm with one \
              budget; split, the shared chunk bookkeeping would be passed around four ways"
)]
pub(super) fn blocks(
    ctx: &Ctx,
    source: Source<'_>,
    occupied: &Matrix<f64>,
    virtual_: &Matrix<f64>,
) -> Result<Option<ResponseBlocks<f64>>> {
    let n = source.n();
    if occupied.rows() != n || virtual_.rows() != n {
        return Err(shape(format!(
            "orbitals over {} and {} functions for integrals over {n}",
            occupied.rows(),
            virtual_.rows()
        )));
    }
    let (o, v) = (occupied.cols(), virtual_.cols());
    let ov = o * v;
    if ov == 0 {
        return Ok(Some(ResponseBlocks {
            nocc: o,
            nvir: v,
            coulomb: Vec::new(),
            exchange: Vec::new(),
        }));
    }
    let Some(elements) = ov.checked_mul(ov).and_then(|e| e.checked_mul(2)) else {
        return Ok(None);
    };
    if elements > source.held() {
        return Ok(None);
    }
    let nmo = v + o;
    let npair = n * (n + 1) / 2;
    let chunk = (CHUNK_BYTES / (size_of::<f64>() * npair * nmo).max(1)).clamp(1, o);
    let workers = rayon::current_num_threads();
    let scratch = chunk * npair * nmo
        + workers * (BRA_BLOCK * (n * n + n * chunk + chunk * nmo) + 2 * n * n + n * nmo + v * v);
    let bytes = ((elements + scratch) * size_of::<f64>()) as u64;
    if bytes >= MemoryBudget::THRESHOLD {
        ctx.memory().check(bytes)?;
    }
    ctx.check_cancelled()?;

    let co = row_major(occupied);
    let cv = row_major(virtual_);
    // Every orbital, virtuals first: column `p < v` is virtual `p`, column
    // `v + i` occupied `i`.
    let mut all = vec![0.0; n * nmo];
    for mu in 0..n {
        all[mu * nmo..mu * nmo + v].copy_from_slice(&cv[mu * v..(mu + 1) * v]);
        all[mu * nmo + v..(mu + 1) * nmo].copy_from_slice(&co[mu * o..(mu + 1) * o]);
    }
    let pairs: Vec<(usize, usize)> = (0..n)
        .flat_map(|mu| (0..=mu).map(move |nu| (mu, nu)))
        .collect();
    // `square[λn + σ] = column[(λ ≥ σ pair)]`, mirrored.
    let unpack = |u: &[f64], stride: usize, offset: usize, square: &mut [f64]| {
        for lambda in 0..n {
            for sigma in 0..=lambda {
                let value = u[(lambda * (lambda + 1) / 2 + sigma) * stride + offset];
                square[lambda * n + sigma] = value;
                square[sigma * n + lambda] = value;
            }
        }
    };

    let mut coulomb = vec![0.0; ov * ov];
    let mut exchange = vec![0.0; ov * ov];
    for j0 in (0..o).step_by(chunk) {
        let c = chunk.min(o - j0);
        let stride = nmo * c;
        // U[μν][p][j] for j in this chunk, a block of bra pairs per task.
        let mut u = vec![0.0; npair * stride];
        u.par_chunks_mut(stride * BRA_BLOCK)
            .enumerate()
            .try_for_each_init(
                || {
                    (
                        vec![0.0; BRA_BLOCK * n * n],
                        vec![0.0; BRA_BLOCK * n * c],
                        vec![0.0; BRA_BLOCK * c * nmo],
                    )
                },
                |(stack, half, image), (block, out)| -> Result<()> {
                    ctx.check_cancelled()?;
                    let first = block * BRA_BLOCK;
                    let count = out.len() / stride;
                    let ld = count * n;
                    source.ket_squares(first, count, &pairs, stack);
                    // half[j][b·n + λ] = Σ_σ C_σj (μ_b ν_b|σλ), one product
                    // for the block; read back as rows (j·count + b) of n.
                    gemm::gemm(
                        Order::Fused,
                        Mode::Overwrite,
                        Op::T,
                        MatRef::new(&co[j0..], n, c, o)?,
                        Op::N,
                        MatRef::new(&stack[..n * ld], n, ld, ld)?,
                        MatMut::new(&mut half[..c * ld], c, ld, ld)?,
                    )?;
                    // image[(j·count + b)][p] = Σ_λ half · C_λp.
                    gemm::gemm(
                        Order::Fused,
                        Mode::Overwrite,
                        Op::N,
                        MatRef::new(&half[..c * ld], c * count, n, n)?,
                        Op::N,
                        MatRef::new(&all, n, nmo, nmo)?,
                        MatMut::new(&mut image[..c * count * nmo], c * count, nmo, nmo)?,
                    )?;
                    for (b, out) in out.chunks_mut(stride).enumerate() {
                        for jj in 0..c {
                            let row = &image[(jj * count + b) * nmo..(jj * count + b + 1) * nmo];
                            for (p, &value) in row.iter().enumerate() {
                                out[p * c + jj] = value;
                            }
                        }
                    }
                    Ok(())
                },
            )?;

        for jj in 0..c {
            let j = j0 + jj;
            // Coulomb rows `bj`, `b` ascending: one contiguous block per `j`.
            coulomb[v * j * ov..(v * j + v) * ov]
                .par_chunks_mut(ov)
                .enumerate()
                .try_for_each_init(
                    || (vec![0.0; n * n], vec![0.0; n * o], vec![0.0; v * o]),
                    |(square, half, block), (b, row)| -> Result<()> {
                        ctx.check_cancelled()?;
                        unpack(&u, stride, b * c + jj, square);
                        gemm::gemm(
                            Order::Fused,
                            Mode::Overwrite,
                            Op::N,
                            MatRef::new(square, n, n, n)?,
                            Op::N,
                            MatRef::new(&co, n, o, o)?,
                            MatMut::new(half, n, o, o)?,
                        )?;
                        gemm::gemm(
                            Order::Fused,
                            Mode::Overwrite,
                            Op::T,
                            MatRef::new(&cv, n, v, v)?,
                            Op::N,
                            MatRef::new(half, n, o, o)?,
                            MatMut::new(block, v, o, o)?,
                        )?;
                        // block[a·o + i] = (ai|bj) → row[a + v·i].
                        for a in 0..v {
                            for i in 0..o {
                                row[a + v * i] = block[a * o + i];
                            }
                        }
                        Ok(())
                    },
                )?;

            // (ab|ij) for every occupied i, one task each; scattered after.
            let squares: Vec<Vec<f64>> = (0..o)
                .into_par_iter()
                .map_init(
                    || (vec![0.0; n * n], vec![0.0; n * v]),
                    |(square, half), i| -> Result<Vec<f64>> {
                        ctx.check_cancelled()?;
                        unpack(&u, stride, (v + i) * c + jj, square);
                        gemm::gemm(
                            Order::Fused,
                            Mode::Overwrite,
                            Op::N,
                            MatRef::new(square, n, n, n)?,
                            Op::N,
                            MatRef::new(&cv, n, v, v)?,
                            MatMut::new(half, n, v, v)?,
                        )?;
                        let mut block = vec![0.0; v * v];
                        gemm::gemm(
                            Order::Fused,
                            Mode::Overwrite,
                            Op::T,
                            MatRef::new(&cv, n, v, v)?,
                            Op::N,
                            MatRef::new(half, n, v, v)?,
                            MatMut::new(&mut block, v, v, v)?,
                        )?;
                        Ok(block)
                    },
                )
                .collect::<Result<_>>()?;
            // exchange[(b + v·j)·ov + a + v·i] = (ab|ij) = block_i[a·v + b].
            for (i, block) in squares.iter().enumerate() {
                for b in 0..v {
                    let row = &mut exchange[(b + v * j) * ov..(b + v * j + 1) * ov];
                    for a in 0..v {
                        row[a + v * i] = block[a * v + b];
                    }
                }
            }
        }
    }
    Ok(Some(ResponseBlocks {
        nocc: o,
        nvir: v,
        coulomb,
        exchange,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::packed::pair_index;

    /// A random-looking 8-fold symmetric array over `n` functions.
    fn integrals(n: usize) -> Vec<f64> {
        let mut full = vec![0.0; n.pow(4)];
        for i in 0..n {
            for j in 0..n {
                for k in 0..n {
                    for l in 0..n {
                        let (p, q) = (pair_index(i, j), pair_index(k, l));
                        let (p, q) = (p.max(q), p.min(q));
                        #[allow(clippy::cast_precision_loss)]
                        let x = (p * 31 + q * 17) as f64;
                        full[((i * n + j) * n + k) * n + l] = (0.37 * x).sin() / (1.0 + 0.1 * x);
                    }
                }
            }
        }
        full
    }

    fn coefficients(n: usize, cols: usize, seed: f64) -> Matrix<f64> {
        let mut m = Matrix::zeros(n, cols);
        for r in 0..n {
            for c in 0..cols {
                #[allow(clippy::cast_precision_loss)]
                let x = (r * cols + c) as f64;
                m.set(r, c, (seed * x + 0.3).cos());
            }
        }
        m
    }

    /// `(pq|rs)` over orbital columns by direct four-index sums.
    fn direct(full: &[f64], n: usize, cs: [&Matrix<f64>; 4], idx: [usize; 4]) -> f64 {
        let mut acc = 0.0;
        for mu in 0..n {
            for nu in 0..n {
                for la in 0..n {
                    for si in 0..n {
                        acc += cs[0].get(mu, idx[0])
                            * cs[1].get(nu, idx[1])
                            * cs[2].get(la, idx[2])
                            * cs[3].get(si, idx[3])
                            * full[((mu * n + nu) * n + la) * n + si];
                    }
                }
            }
        }
        acc
    }

    #[test]
    fn the_blocks_are_the_four_index_sums_from_either_storage() {
        let n = 6;
        let full = integrals(n);
        let packed = PackedEri::pack(n, &full).expect("pack");
        let (co, cv) = (coefficients(n, 2, 0.7), coefficients(n, 3, 1.3));
        let (o, v) = (2, 3);
        let ov = o * v;
        let ctx = Ctx::new();
        let dense = blocks(&ctx, Source::Dense { n, values: &full }, &co, &cv)
            .expect("dense")
            .expect("admitted");
        let from_packed = blocks(&ctx, Source::Packed(&packed), &co, &cv)
            .expect("packed")
            .expect("admitted");
        for got in [&dense, &from_packed] {
            for (j, b, i, a) in indices(o, v) {
                let (ai, bj) = (a + v * i, b + v * j);
                let coulomb = direct(&full, n, [&cv, &co, &cv, &co], [a, i, b, j]);
                let exchange = direct(&full, n, [&cv, &cv, &co, &co], [a, b, i, j]);
                assert!((got.coulomb[bj * ov + ai] - coulomb).abs() < 1e-12);
                assert!((got.exchange[bj * ov + ai] - exchange).abs() < 1e-12);
            }
        }
        // Dense and packed storage hold the same values, so the blocks agree
        // to the bit.
        assert_eq!(dense.coulomb, from_packed.coulomb);
        assert_eq!(dense.exchange, from_packed.exchange);
    }

    fn indices(o: usize, v: usize) -> impl Iterator<Item = (usize, usize, usize, usize)> {
        (0..o).flat_map(move |j| {
            (0..v).flat_map(move |b| (0..o).flat_map(move |i| (0..v).map(move |a| (j, b, i, a))))
        })
    }

    #[test]
    fn the_blocks_do_not_depend_on_the_thread_count() {
        let n = 7;
        let full = integrals(n);
        let packed = PackedEri::pack(n, &full).expect("pack");
        let (co, cv) = (coefficients(n, 3, 0.4), coefficients(n, 2, 0.9));
        let run = |threads: usize| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .expect("pool")
                .install(|| {
                    blocks(&Ctx::new(), Source::Packed(&packed), &co, &cv)
                        .expect("blocks")
                        .expect("admitted")
                })
        };
        let (one, four) = (run(1), run(4));
        assert_eq!(one.coulomb, four.coulomb);
        assert_eq!(one.exchange, four.exchange);
    }

    #[test]
    fn blocks_larger_than_the_integrals_are_declined() {
        let n = 3;
        let full = integrals(n);
        let packed = PackedEri::pack(n, &full).expect("pack");
        // ov = 4: 2·16 = 32 values against 21 packed.
        let (co, cv) = (coefficients(n, 2, 0.5), coefficients(n, 2, 0.8));
        assert!(
            blocks(&Ctx::new(), Source::Packed(&packed), &co, &cv)
                .expect("blocks")
                .is_none()
        );
    }
}
