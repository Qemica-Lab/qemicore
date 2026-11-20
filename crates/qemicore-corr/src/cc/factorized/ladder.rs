//! The particle–particle ladder without the `v⁴` block.
//!
//! The one term of the doubles equation that reads `(ac|bd)`:
//!
//! ```text
//! X_ij^ab = Σ_cd (ac|bd) τ_ij^cd        (ac|bd) = Σ_Q B^Q_ac B^Q_bd
//! ```
//!
//! # The algorithm
//!
//! One virtual pair `(a, b)` at a time. The pair's slice of the block,
//! `I[c, d] = Σ_Q B^Q_ac B^Q_bd`, is a `v × v` array built from two `N × v`
//! slices of the factors, contracted at once with every `τ_ij`, and
//! discarded:
//!
//! ```text
//! for a ≤ b:   I[c, d]  = Σ_Q B^Q_ac B^Q_bd          N·v²   per pair
//!              X_ij^ab  = Σ_cd I[c, d] τ_ij^cd       o²·v²  per pair
//!              X_ji^ba  = X_ij^ab
//! ```
//!
//! Both lines are matrix products and go to the tensor crate's blocked
//! kernel ([`qemicore_tensor::gemm`]): a slice is `(B_a)ᵀ B_b` with `B_a`
//! the `N × v` block of the factor for one `a`, and the second line is
//! taken for a batch of `o + 1` consecutive pairs at once, their slices the
//! rows of a `(o + 1) × v²` array multiplied into `τ` as `v² × o²`.
//!
//! The last line is the symmetry `τ_ij^cd = τ_ji^dc` with `(ac|bd) =
//! (bd|ac)`, which halves the pairs. Time is `½ N v⁴ + ½ o² v⁴` per
//! evaluation — the contraction costs what the dense one does, halved, and
//! the assembly of the slices is the price of not storing them; with
//! `N` several times `v` and a few occupied orbitals it is the larger part.
//! The singles-dressed alternative of DePrince and Sherrill, which folds
//! `t₁` into the factors, reaches the same scaling with a different
//! residual; it is not used because this one term is all that differs from
//! the dense equations, and they are validated.
//!
//! # Memory
//!
//! The factor `B^Q_ac` in the layout `[a][Q][c]`, `N·v²`; `τ` transposed to
//! `[c][d][i][j]`, the half-filled result `[pair][i][j]` and the returned
//! tensor, `2.5 o²v²` together; and per thread the slices of one batch,
//! `(o + 1)·v²`. That is what the residual's admission counts per thread
//! for a slice and a `(kc|bd)` slab, which is built after the ladder has
//! released its buffers. Nothing with four virtual indices exists at any
//! point.
//!
//! # Determinism
//!
//! One task per batch of virtual pairs writes those pairs' `o²` numbers
//! each; every element of a slice is one chain over the vector index
//! ascending, and every element of the result one chain over `c, d`
//! ascending, in the order every coupled-cluster product uses. The batch
//! decides which task evaluates a chain, never the chain. The result does
//! not depend on the thread count, and is symmetric under
//! `(i a) ↔ (j b)` to the last bit, which the dense contraction is only to
//! rounding.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_tensor::gemm::{self, MatMut, MatRef, Mode, Op};
use rayon::prelude::*;

use super::super::tensor::{ORDER, Tensor};

/// The virtual–virtual factors in the order the ladder reads them.
#[derive(Debug)]
pub(in crate::cc) struct PairLadder {
    /// Correlated occupied orbitals.
    o: usize,
    /// Virtual orbitals.
    v: usize,
    /// Vectors.
    vectors: usize,
    /// `B^Q_ac`, layout `[a][Q][c]`.
    factor: Tensor,
}

impl PairLadder {
    /// From the vector-major block `B^Q_ac`, `[Q][a][c]`.
    pub(super) fn new(o: usize, v: usize, vectors: usize, vector_major: &[f64]) -> Self {
        let mut factor = Tensor::zeros(&[v, vectors, v]);
        for (a, slab) in factor
            .data_mut()
            .chunks_mut((vectors * v).max(1))
            .enumerate()
        {
            for (q, row) in slab.chunks_mut(v.max(1)).enumerate() {
                row.copy_from_slice(&vector_major[(q * v + a) * v..(q * v + a + 1) * v]);
            }
        }
        Self {
            o,
            v,
            vectors,
            factor,
        }
    }

    /// The ladder of a system with nothing to correlate.
    pub(super) fn empty() -> Self {
        Self {
            o: 0,
            v: 0,
            vectors: 0,
            factor: Tensor::zeros(&[0, 0, 0]),
        }
    }

    /// `B^Q_ac`, layout `[a][Q][c]`: the factor the residual's other
    /// virtual-heavy terms read too.
    pub(super) fn factor(&self) -> &Tensor {
        &self.factor
    }

    /// `X_ij^ab = Σ_cd (ac|bd) τ_ij^cd`, layout `[i, j, a, b]`, for `τ` in
    /// the same layout.
    ///
    /// # Errors
    /// Returns [`QError::Internal`] if `τ` does not hold `o²v²` elements,
    /// and propagates cancellation.
    pub(in crate::cc) fn apply(&self, ctx: &Ctx, tau: &Tensor) -> Result<Tensor> {
        ctx.check_cancelled()?;
        let (o, v) = (self.o, self.v);
        let (oo, vv) = (o * o, v * v);
        if tau.data().len() != oo * vv {
            return Err(QError::Internal {
                location: "corr/cc/factorized/ladder".into(),
                message: format!(
                    "{} amplitudes for {o} occupied and {v} virtual orbitals",
                    tau.data().len()
                ),
            });
        }
        let mut out = Tensor::zeros(&[o, o, v, v]);
        if oo == 0 || vv == 0 {
            return Ok(out);
        }
        // τ as [c][d][i][j]: the matrix `v² × o²` a batch of slices
        // multiplies.
        let transposed = tau.permuted("ijcd", "cdij")?;
        let pairs: Vec<(usize, usize)> = (0..v).flat_map(|a| (a..v).map(move |b| (a, b))).collect();
        let mut ladder = vec![0.0; pairs.len() * oo];
        self.pairs(ctx, transposed.data(), &pairs, &mut ladder)?;

        // Serial scatter of each pair to its place and, off the diagonal,
        // to its mirror X_ji^ba.
        let data = out.data_mut();
        for (&(a, b), result) in pairs.iter().zip(ladder.chunks(oo)) {
            for i in 0..o {
                for j in 0..o {
                    let x = result[i * o + j];
                    data[((i * o + j) * v + a) * v + b] = x;
                    if a != b {
                        data[((j * o + i) * v + b) * v + a] = x;
                    }
                }
            }
        }
        Ok(out)
    }

    /// Each pair's `o²` numbers into `ladder`, `[pair][i][j]`, for `τ` as
    /// `[c][d][i][j]`: one task per batch of `o + 1` pairs.
    fn pairs(
        &self,
        ctx: &Ctx,
        amplitudes: &[f64],
        pairs: &[(usize, usize)],
        ladder: &mut [f64],
    ) -> Result<()> {
        let (o, v, n) = (self.o, self.v, self.vectors);
        let (oo, vv) = (o * o, v * v);
        let factor = self.factor.data();
        #[cfg(test)]
        {
            if super::super::tensor::reference::active() {
                return reference::pairs(ctx, [o, v, n], factor, amplitudes, pairs, ladder);
            }
        }
        let amplitudes = MatRef::new(amplitudes, vv, oo, oo)?;
        let block = |a: usize| MatRef::new(&factor[a * n * v..(a + 1) * n * v], n, v, v);
        let batch = (o + 1).min(pairs.len());
        ladder
            .par_chunks_mut(batch * oo)
            .zip(pairs.par_chunks(batch))
            .try_for_each_init(
                || vec![0.0; batch * vv],
                |slices, (result, pairs)| -> Result<()> {
                    ctx.check_cancelled()?;
                    // I^ab[c][d] = Σ_Q B^Q_ac B^Q_bd, one slice per pair.
                    for (slice, &(a, b)) in slices.chunks_mut(vv).zip(pairs) {
                        gemm::gemm(
                            ORDER,
                            Mode::Overwrite,
                            Op::T,
                            block(a)?,
                            Op::N,
                            block(b)?,
                            MatMut::new(slice, v, v, v)?,
                        )?;
                    }
                    // X^ab[i][j] = Σ_cd I^ab[c][d] τ[c][d][i][j], the batch's
                    // pairs as rows.
                    let count = pairs.len();
                    gemm::gemm(
                        ORDER,
                        Mode::Overwrite,
                        Op::N,
                        MatRef::new(&slices[..count * vv], count, vv, vv)?,
                        Op::N,
                        amplitudes,
                        MatMut::new(result, count, oo, oo)?,
                    )
                },
            )
    }
}

/// The ladder's pair loop as it was before it moved onto the blocked
/// product.
#[cfg(test)]
pub(in crate::cc) mod reference {
    use qemicore_common::Result;
    use qemicore_common::ctx::Ctx;
    use rayon::prelude::*;

    /// Each pair's `o²` numbers into `ladder`, `[pair][i][j]`: one task per
    /// pair, the slice built by a rank-one update per vector and contracted
    /// by a scalar loop, every product a separate multiply and add. The
    /// kernel the ladder used until 2026-11.
    pub(in crate::cc) fn pairs(
        ctx: &Ctx,
        [o, v, n]: [usize; 3],
        factor: &[f64],
        amplitudes: &[f64],
        pairs: &[(usize, usize)],
        ladder: &mut [f64],
    ) -> Result<()> {
        let (oo, vv) = (o * o, v * v);
        ladder
            .par_chunks_mut(oo)
            .zip(pairs.par_iter())
            .try_for_each_init(
                || vec![0.0; vv],
                |slice, (result, &(a, b))| -> Result<()> {
                    ctx.check_cancelled()?;
                    // I[c][d] = Σ_Q B^Q_ac B^Q_bd, one rank-one update per vector.
                    slice.fill(0.0);
                    for q in 0..n {
                        let left = &factor[(a * n + q) * v..(a * n + q + 1) * v];
                        let right = &factor[(b * n + q) * v..(b * n + q + 1) * v];
                        for (row, &x) in slice.chunks_mut(v).zip(left) {
                            for (acc, y) in row.iter_mut().zip(right) {
                                *acc += x * y;
                            }
                        }
                    }
                    // X^ab[i][j] = Σ_cd I[c][d] τ[c][d][i][j]
                    for (&x, row) in slice.iter().zip(amplitudes.chunks(oo)) {
                        for (acc, t) in result.iter_mut().zip(row) {
                            *acc += x * t;
                        }
                    }
                    Ok(())
                },
            )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cc::tensor::reference::{KERNEL_AGREEMENT, draw, gap, noise, run};

    /// Random factors and amplitudes with the symmetry `τ_ij^cd = τ_ji^dc`
    /// the ladder's mirror relies on.
    fn case(o: usize, v: usize, n: usize, seed: u64) -> (PairLadder, Tensor) {
        let mut next = noise(seed);
        // B^Q_ac = B^Q_ca, as integrals have it.
        let mut factors = vec![0.0; n * v * v];
        for vector in factors.chunks_mut((v * v).max(1)) {
            for a in 0..v {
                for c in 0..=a {
                    let value = next();
                    vector[a * v + c] = value;
                    vector[c * v + a] = value;
                }
            }
        }
        let mut tau = Tensor::zeros(&[o, o, v, v]);
        let raw = draw(&mut next, o * o * v * v);
        for i in 0..o {
            for j in 0..o {
                for c in 0..v {
                    for d in 0..v {
                        tau.data_mut()[((i * o + j) * v + c) * v + d] =
                            raw[((i * o + j) * v + c) * v + d] + raw[((j * o + i) * v + d) * v + c];
                    }
                }
            }
        }
        (PairLadder::new(o, v, n, &factors), tau)
    }

    /// The batched products against the pair loop they replaced, for a
    /// last batch that is short, a single vector and a single orbital.
    #[test]
    fn the_blocked_ladder_agrees_with_the_loop_it_replaced() {
        let ctx = Ctx::new();
        for (o, v, n) in [(1, 1, 1), (2, 5, 7), (3, 6, 1), (4, 9, 20)] {
            let (ladder, tau) = case(o, v, n, 17);
            let blocked = ladder.apply(&ctx, &tau).expect("blocked");
            let former = run(2, || ladder.apply(&ctx, &tau)).expect("former");
            let gap = gap(blocked.data(), former.data());
            assert!(gap <= KERNEL_AGREEMENT, "o={o} v={v} n={n}: {gap:e}");
            assert!(former.max_abs() > 0.0);
            // The element the formula names, written out from the factors.
            let (i, j, a, b) = (o - 1, 0, v - 1, v / 2);
            let factor = ladder.factor().data();
            let mut want = 0.0;
            for c in 0..v {
                for d in 0..v {
                    let mut integral = 0.0;
                    for q in 0..n {
                        integral += factor[(a * n + q) * v + c] * factor[(b * n + q) * v + d];
                    }
                    want += integral * tau.at4(i, j, c, d);
                }
            }
            let got = blocked.at4(i, j, a, b);
            assert!(
                (got - want).abs() <= 1e-12 * former.max_abs(),
                "{got} {want}"
            );
            // X_ij^ab = X_ji^ba, to the bit.
            assert_eq!(got.to_bits(), blocked.at4(j, i, b, a).to_bits());
        }
    }

    #[test]
    fn the_ladder_is_the_same_bits_on_one_two_and_eight_threads() {
        let ctx = Ctx::new();
        let (ladder, tau) = case(3, 11, 23, 29);
        let on = |threads: usize| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .expect("pool")
                .install(|| ladder.apply(&ctx, &tau).expect("ladder"))
        };
        let one = on(1);
        for threads in [2, 8] {
            let many = on(threads);
            assert!(
                one.data()
                    .iter()
                    .zip(many.data())
                    .all(|(x, y)| x.to_bits() == y.to_bits()),
                "{threads} threads"
            );
        }
    }
}
