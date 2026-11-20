//! The residual's terms with three and four virtual indices, without the
//! `(ia|bc)` block and without the `(ac|bd)` block.
//!
//! The shared amplitude equations of [`crate::cc::ccsd`] read `(ia|bc)` in
//! six places and `(ac|bd)` in one. The dense form contracts the stored
//! blocks; this module evaluates the same seven sums from the factors
//! `(pq|rs) = Σ_Q B^Q_pq B^Q_rs`, so that neither block exists. With
//! `X^Q_kc = B^Q_kc` and `V^Q_ac = B^Q_ac`, and the singles folded into the
//! factors once per evaluation,
//!
//! ```text
//! D^Q_jb = Σ_c t_j^c V^Q_cb     E^Q_ia = Σ_d V^Q_ad t_i^d
//! F^Q_ki = Σ_d X^Q_kd t_i^d     g^Q    = Σ_kd X^Q_kd t_k^d
//! ```
//!
//! the six `(ia|bc)` terms are
//!
//! ```text
//! Σ_kd [2(kd|ac) − (kc|ad)] t_k^d   = 2 Σ_Q g^Q V^Q_ac − Σ_Qk E^Q_ka X^Q_kc
//! Σ_kcd [2(kd|ac) − (kc|ad)] τ_ik^cd = Σ_Qc V^Q_ac G^Q_ic,
//!                                      G^Q_ic = Σ_kd X^Q_kd (2τ_ik^cd − τ_ik^dc)
//! Σ_c (ia|cb) t_j^c                 = Σ_Q X^Q_ia D^Q_jb
//! Σ_d t_i^d (kc|ad)                 = Σ_Q E^Q_ia X^Q_kc
//! Σ_d t_i^d (kd|ac)                 = Σ_Q F^Q_ki V^Q_ac
//! Σ_cd (kc|bd) τ_ij^cd              = Σ_cd S^b_kcd τ_ij^cd,  S^b_kcd = Σ_Q X^Q_kc V^Q_bd
//! ```
//!
//! and the seventh, the particle ladder, is [`super::ladder`]. The first five
//! never form anything with three virtual indices: every intermediate is a
//! three-index array over the vectors or a block of at most `o²v²`. The
//! sixth is a contraction over two virtual indices at once, `o³v³` work that
//! no three-index route makes cheaper, so it is evaluated one virtual `b` at
//! a time: the slab `S^b`, `o·v²`, is assembled from the factors, contracted
//! with every `τ_ij`, and discarded. One slab per thread exists at any time.
//!
//! # Cost
//!
//! Per evaluation `O(N·o²v²)` for the five, and `N·o·v³ + o³v³` for the
//! slabs: the assembly of what the dense form stored once, now repeated,
//! below the ladder's `½ N v⁴` whenever `o < v / 2`. The gain is memory —
//! `o·v³` gone from the kept blocks and from the residual's temporaries —
//! not time.
//!
//! # Determinism
//!
//! The contractions are [`crate::cc::tensor::contract`], deterministic by
//! construction; the slab builds give each task one disjoint output slab —
//! a virtual index — and inside it hand the tensor crate's blocked kernel
//! ([`qemicore_tensor::gemm`]) one product whose every element is a chain
//! over the vector index ascending, in the order every coupled-cluster
//! product uses.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_tensor::gemm::{self, MatMut, MatRef, Mode, Op};
use rayon::prelude::*;

use super::super::tensor::{ORDER, Tensor, contract};
use super::ladder::PairLadder;

/// The factors the residual's virtual-heavy terms are evaluated from.
#[derive(Debug)]
pub(in crate::cc) struct FactoredVirtuals {
    /// Correlated occupied orbitals.
    o: usize,
    /// Virtual orbitals.
    v: usize,
    /// Vectors.
    vectors: usize,
    /// The particle ladder, which holds `B^Q_ac` in the layout `[a][Q][c]`.
    ladder: PairLadder,
    /// `B^Q_kc`, layout `[Q][k][c]`.
    ov: Tensor,
}

/// The singles folded into the factors: what every singles-dressed term of
/// one residual evaluation shares.
#[derive(Debug)]
pub(in crate::cc) struct Dressed {
    /// `D^Q_jb = Σ_c t_j^c B^Q_cb`, layout `[j][Q][b]`.
    d: Tensor,
    /// `E^Q_ia = Σ_d B^Q_ad t_i^d`, layout `[a][Q][i]`.
    e: Tensor,
    /// `F^Q_ki = Σ_d B^Q_kd t_i^d`, layout `[Q][k][i]`.
    f: Tensor,
    /// `g^Q = Σ_kd B^Q_kd t_k^d`, layout `[Q]`.
    g: Tensor,
}

fn bug(message: String) -> QError {
    QError::Internal {
        location: "corr/cc/factorized/virtuals".into(),
        message,
    }
}

impl FactoredVirtuals {
    /// From the ladder and the vector-major occupied–virtual block `B^Q_kc`,
    /// `[Q][k][c]`.
    ///
    /// # Errors
    /// Returns [`QError::Internal`] if the block does not hold `N·o·v`
    /// elements.
    pub(super) fn new(
        o: usize,
        v: usize,
        vectors: usize,
        ladder: PairLadder,
        ov: Vec<f64>,
    ) -> Result<Self> {
        Ok(Self {
            o,
            v,
            vectors,
            ladder,
            ov: Tensor::from_data(&[vectors, o, v], ov)?,
        })
    }

    /// The factors of a system with nothing to correlate.
    pub(super) fn empty() -> Self {
        Self {
            o: 0,
            v: 0,
            vectors: 0,
            ladder: PairLadder::empty(),
            ov: Tensor::zeros(&[0, 0, 0]),
        }
    }

    /// `B^Q_ac`, layout `[a][Q][c]`.
    fn vv(&self) -> &Tensor {
        self.ladder.factor()
    }

    /// The bare particle ladder `Σ_cd (ac|bd) τ_ij^cd`, layout `[i, j, a, b]`.
    ///
    /// # Errors
    /// As [`PairLadder::apply`].
    pub(in crate::cc) fn particle_ladder(&self, ctx: &Ctx, tau: &Tensor) -> Result<Tensor> {
        self.ladder.apply(ctx, tau)
    }

    /// The singles folded into the factors, for `t₁` in the layout `[i, a]`.
    ///
    /// # Errors
    /// Returns [`QError::Internal`] for amplitudes of the wrong size, and
    /// propagates cancellation.
    pub(in crate::cc) fn dress(&self, ctx: &Ctx, t1: &Tensor) -> Result<Dressed> {
        if t1.data().len() != self.o * self.v {
            return Err(bug(format!(
                "{} singles for {} occupied and {} virtual orbitals",
                t1.data().len(),
                self.o,
                self.v
            )));
        }
        Ok(Dressed {
            d: contract(ctx, t1, "jc", self.vv(), "cQb", "jQb")?,
            e: contract(ctx, self.vv(), "aQd", t1, "id", "aQi")?,
            f: contract(ctx, &self.ov, "Qkd", t1, "id", "Qki")?,
            g: contract(ctx, &self.ov, "Qkd", t1, "kd", "Q")?,
        })
    }

    /// `Σ_kd [2(kd|ac) − (kc|ad)] t_k^d`, layout `[a, c]`.
    ///
    /// # Errors
    /// Propagates cancellation.
    pub(in crate::cc) fn particle_singles(&self, ctx: &Ctx, dressed: &Dressed) -> Result<Tensor> {
        let (v, n) = (self.v, self.vectors);
        let exchange = contract(ctx, &dressed.e, "aQk", &self.ov, "Qkc", "ac")?;
        // 2 Σ_Q g^Q B^Q_ac, the vector index ascending for each element.
        let vv = self.vv().data();
        let mut out = Tensor::zeros(&[v, v]);
        for (a, row) in out.data_mut().chunks_mut(v.max(1)).enumerate() {
            for (q, &x) in dressed.g.data().iter().enumerate() {
                let factor = &vv[(a * n + q) * v..(a * n + q + 1) * v];
                for (acc, y) in row.iter_mut().zip(factor) {
                    *acc += x * y;
                }
            }
        }
        for x in out.data_mut() {
            *x *= 2.0;
        }
        out.add(-1.0, &exchange)?;
        Ok(out)
    }

    /// `Σ_kcd [2(kd|ac) − (kc|ad)] τ_ik^cd`, layout `[i, a]`.
    ///
    /// # Errors
    /// Propagates cancellation and a mis-sized `τ`.
    pub(in crate::cc) fn singles_doubles(&self, ctx: &Ctx, tau: &Tensor) -> Result<Tensor> {
        // 2τ_ik^cd − τ_ik^dc, so that both integrals become one contraction.
        let mut combined = tau.clone();
        for x in combined.data_mut() {
            *x *= 2.0;
        }
        combined.add(-1.0, &tau.permuted("ikdc", "ikcd")?)?;
        let g = contract(ctx, &self.ov, "Qkd", &combined, "ikcd", "Qic")?;
        drop(combined);
        contract(ctx, self.vv(), "aQc", &g, "Qic", "ia")
    }

    /// `Σ_c (ia|cb) t_j^c`, layout `[i, j, a, b]`.
    ///
    /// # Errors
    /// Propagates cancellation.
    pub(in crate::cc) fn doubles_singles(&self, ctx: &Ctx, dressed: &Dressed) -> Result<Tensor> {
        contract(ctx, &self.ov, "Qia", &dressed.d, "jQb", "ijab")
    }

    /// `Σ_d t_i^d (kc|ad)`, layout `[i, a, k, c]`.
    ///
    /// # Errors
    /// Propagates cancellation.
    pub(in crate::cc) fn direct_singles(&self, ctx: &Ctx, dressed: &Dressed) -> Result<Tensor> {
        contract(ctx, &dressed.e, "aQi", &self.ov, "Qkc", "iakc")
    }

    /// `Σ_d t_i^d (kd|ac)`, layout `[i, a, k, c]`.
    ///
    /// One task per virtual `a` writes its `o²v` numbers, `[k][i][c]`, as
    /// the product of `F` as `[Q][(k, i)]`, transposed, with that virtual's
    /// `N × v` block of the factor; the result is then permuted.
    ///
    /// # Errors
    /// Propagates cancellation.
    pub(in crate::cc) fn exchange_singles(&self, ctx: &Ctx, dressed: &Dressed) -> Result<Tensor> {
        ctx.check_cancelled()?;
        let (o, v, n) = (self.o, self.v, self.vectors);
        let (oo, slab) = (o * o, o * o * v);
        let mut out = vec![0.0; v * slab];
        if !out.is_empty() {
            let (vv, f) = (self.vv().data(), dressed.f.data());
            out.par_chunks_mut(slab)
                .enumerate()
                .try_for_each(|(a, block)| -> Result<()> {
                    ctx.check_cancelled()?;
                    let factor = &vv[a * n * v..(a + 1) * n * v];
                    #[cfg(test)]
                    {
                        if super::super::tensor::reference::active() {
                            reference::rank_one(n, f, factor, block);
                            return Ok(());
                        }
                    }
                    gemm::gemm(
                        ORDER,
                        Mode::Overwrite,
                        Op::T,
                        MatRef::new(f, n, oo, oo)?,
                        Op::N,
                        MatRef::new(factor, n, v, v)?,
                        MatMut::new(block, oo, v, v)?,
                    )
                })?;
        }
        Tensor::from_data(&[v, o, o, v], out)?.permuted("akic", "iakc")
    }

    /// `Σ_cd (kc|bd) τ_ij^cd`, layout `[k, b, i, j]`.
    ///
    /// One task per virtual `b`: the slab `S^b_kcd = Σ_Q B^Q_kc B^Q_bd`,
    /// `o·v²`, is assembled in a buffer the thread reuses — the product of
    /// `B^Q_kc` as `[Q][(k, c)]`, transposed, with that virtual's `N × v`
    /// block — contracted with `τ` laid out `[c][d][i][j]` as `o × v²`
    /// times `v² × o²`, and discarded; the task writes its `o³` numbers,
    /// `[k][i][j]`, and the result is then permuted.
    ///
    /// # Errors
    /// Propagates cancellation and a mis-sized `τ`.
    pub(in crate::cc) fn tau_contracted(&self, ctx: &Ctx, tau: &Tensor) -> Result<Tensor> {
        ctx.check_cancelled()?;
        let (o, v, n) = (self.o, self.v, self.vectors);
        let (oo, ov, vv_len) = (o * o, o * v, v * v);
        if tau.data().len() != oo * vv_len {
            return Err(bug(format!(
                "{} amplitudes for {o} occupied and {v} virtual orbitals",
                tau.data().len()
            )));
        }
        let mut out = vec![0.0; v * o * oo];
        if !out.is_empty() {
            let transposed = tau.permuted("ijcd", "cdij")?;
            let amplitudes = transposed.data();
            let (vv, x) = (self.vv().data(), self.ov.data());
            out.par_chunks_mut(o * oo).enumerate().try_for_each_init(
                || vec![0.0; ov * v],
                |slab, (b, block)| -> Result<()> {
                    ctx.check_cancelled()?;
                    let factor = &vv[b * n * v..(b + 1) * n * v];
                    #[cfg(test)]
                    {
                        if super::super::tensor::reference::active() {
                            slab.fill(0.0);
                            reference::rank_one(n, x, factor, slab);
                            reference::weighted(oo, slab, amplitudes, block);
                            return Ok(());
                        }
                    }
                    // S[k][c][d] = Σ_Q B^Q_kc B^Q_bd
                    gemm::gemm(
                        ORDER,
                        Mode::Overwrite,
                        Op::T,
                        MatRef::new(x, n, ov, ov)?,
                        Op::N,
                        MatRef::new(factor, n, v, v)?,
                        MatMut::new(slab, ov, v, v)?,
                    )?;
                    // out[k][ij] = Σ_cd S[k][c][d] τ[c][d][ij]
                    gemm::gemm(
                        ORDER,
                        Mode::Overwrite,
                        Op::N,
                        MatRef::new(slab, o, vv_len, vv_len)?,
                        Op::N,
                        MatRef::new(amplitudes, vv_len, oo, oo)?,
                        MatMut::new(block, o, oo, oo)?,
                    )
                },
            )?;
        }
        Tensor::from_data(&[v, o, o, o], out)?.permuted("bkij", "kbij")
    }
}

/// The slab loops as they were before they moved onto the blocked product.
#[cfg(test)]
pub(in crate::cc) mod reference {
    /// `out[r][c] += Σ_Q left[Q][r] · right[Q][c]`, one rank-one update per
    /// vector with a separate multiply and add, for `left` as `[Q][rows]`
    /// and `right` as `[Q][v]`: how `exchange_singles` and the `(kc|bd)`
    /// slab were built until 2026-11.
    pub(in crate::cc) fn rank_one(n: usize, left: &[f64], right: &[f64], out: &mut [f64]) {
        if n == 0 {
            return;
        }
        let (rows, v) = (left.len() / n, right.len() / n);
        for q in 0..n {
            let factor = &right[q * v..(q + 1) * v];
            for (r, &x) in left[q * rows..(q + 1) * rows].iter().enumerate() {
                for (acc, y) in out[r * v..(r + 1) * v].iter_mut().zip(factor) {
                    *acc += x * y;
                }
            }
        }
    }

    /// `block[k][ij] += Σ_cd slab[k][cd] · amplitudes[cd][ij]`, a scalar
    /// loop with a separate multiply and add.
    pub(in crate::cc) fn weighted(oo: usize, slab: &[f64], amplitudes: &[f64], block: &mut [f64]) {
        let pairs = amplitudes.len() / oo;
        for (row, s) in block.chunks_mut(oo).zip(slab.chunks(pairs)) {
            for (&weight, column) in s.iter().zip(amplitudes.chunks(oo)) {
                for (acc, t) in row.iter_mut().zip(column) {
                    *acc += weight * t;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn filled(dims: &[usize], seed: f64) -> Tensor {
        let mut t = Tensor::zeros(dims);
        for (n, x) in t.data_mut().iter_mut().enumerate() {
            *x = (seed + 0.37 * n as f64).sin();
        }
        t
    }

    /// Random factors, the `(ia|bc)` block they stand for written out
    /// element by element, and the dense contractions of the shared residual
    /// against the factorised terms, at amplitudes that solve nothing.
    #[test]
    fn every_term_is_the_dense_contraction_with_the_block_the_factors_stand_for() {
        let ctx = Ctx::new();
        let (o, v, n) = (3, 4, 5);
        // Vector-major blocks. The virtual-virtual one is deliberately not
        // symmetric, so that a term reading B^Q_ca where the integral has
        // B^Q_ac cannot pass.
        let ov = filled(&[n, o, v], 0.2);
        let vv_major = filled(&[n, v, v], 1.1);
        let ladder = PairLadder::new(o, v, n, vv_major.data());
        let factored = FactoredVirtuals::new(o, v, n, ladder, ov.data().to_vec()).expect("factors");
        // (ia|bc) = Σ_Q B^Q_ia B^Q_bc, layout [i, a, b, c].
        let mut ovvv = Tensor::zeros(&[o, v, v, v]);
        for i in 0..o {
            for a in 0..v {
                for b in 0..v {
                    for c in 0..v {
                        let mut acc = 0.0;
                        for q in 0..n {
                            acc += ov.data()[(q * o + i) * v + a]
                                * vv_major.data()[(q * v + b) * v + c];
                        }
                        ovvv.data_mut()[((i * v + a) * v + b) * v + c] = acc;
                    }
                }
            }
        }
        let mut antisymmetrised = ovvv.clone();
        for x in antisymmetrised.data_mut() {
            *x *= 2.0;
        }
        antisymmetrised
            .add(-1.0, &ovvv.permuted("kcad", "kdac").expect("permute"))
            .expect("add");
        let t1 = filled(&[o, v], 2.3);
        let tau = filled(&[o, o, v, v], 3.7);
        let dressed = factored.dress(&ctx, &t1).expect("dress");
        let c = |a: &Tensor, la: &str, b: &Tensor, lb: &str, out: &str| {
            contract(&ctx, a, la, b, lb, out).expect("contract")
        };
        let pairs = [
            (
                factored.particle_singles(&ctx, &dressed).expect("term"),
                c(&antisymmetrised, "kdac", &t1, "kd", "ac"),
            ),
            (
                factored.singles_doubles(&ctx, &tau).expect("term"),
                c(&antisymmetrised, "kdac", &tau, "ikcd", "ia"),
            ),
            (
                factored.doubles_singles(&ctx, &dressed).expect("term"),
                c(&ovvv, "iacb", &t1, "jc", "ijab"),
            ),
            (
                factored.direct_singles(&ctx, &dressed).expect("term"),
                c(&t1, "id", &ovvv, "kcad", "iakc"),
            ),
            (
                factored.exchange_singles(&ctx, &dressed).expect("term"),
                c(&t1, "id", &ovvv, "kdac", "iakc"),
            ),
            (
                factored.tau_contracted(&ctx, &tau).expect("term"),
                c(&ovvv, "kcbd", &tau, "ijcd", "kbij"),
            ),
        ];
        for (index, (got, want)) in pairs.iter().enumerate() {
            assert_eq!(got.data().len(), want.data().len(), "term {index}");
            let scale = want.max_abs();
            assert!(scale > 0.1, "term {index} is trivially small");
            let worst = got
                .data()
                .iter()
                .zip(want.data())
                .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()));
            assert!(worst < 1e-13 * scale, "term {index}: {worst:e} of {scale}");
        }
    }

    /// The two slab builds against the loops they replaced, on random
    /// factors, and on one, two and eight threads to the bit.
    #[test]
    fn the_blocked_slabs_agree_with_the_loops_they_replaced() {
        use crate::cc::tensor::reference::{KERNEL_AGREEMENT, draw, gap, noise, run};
        let ctx = Ctx::new();
        let mut next = noise(19);
        for (o, v, n) in [(1, 1, 1), (2, 5, 7), (3, 6, 1), (4, 7, 19)] {
            let ladder = PairLadder::new(o, v, n, &draw(&mut next, n * v * v));
            let factored = FactoredVirtuals::new(o, v, n, ladder, draw(&mut next, n * o * v))
                .expect("factors");
            let t1 = Tensor::from_data(&[o, v], draw(&mut next, o * v)).expect("singles");
            let tau =
                Tensor::from_data(&[o, o, v, v], draw(&mut next, o * o * v * v)).expect("doubles");
            let all = || -> Result<Vec<Vec<f64>>> {
                let dressed = factored.dress(&ctx, &t1)?;
                Ok(vec![
                    factored.exchange_singles(&ctx, &dressed)?.data().to_vec(),
                    factored.tau_contracted(&ctx, &tau)?.data().to_vec(),
                ])
            };
            let blocked = all().expect("blocked");
            let former = run(2, all).expect("former");
            for (term, (new, old)) in blocked.iter().zip(&former).enumerate() {
                let gap = gap(new, old);
                assert!(
                    gap <= KERNEL_AGREEMENT,
                    "o={o} v={v} n={n} term {term}: {gap:e}"
                );
                assert!(old.iter().any(|x| *x != 0.0));
            }
            for threads in [1, 8] {
                let pooled = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .expect("pool")
                    .install(all)
                    .expect("pooled");
                for (new, other) in blocked.iter().zip(&pooled) {
                    assert!(
                        new.iter()
                            .zip(other)
                            .all(|(x, y)| x.to_bits() == y.to_bits()),
                        "{threads} threads"
                    );
                }
            }
        }
    }

    #[test]
    fn mis_sized_amplitudes_are_an_internal_error() {
        let ctx = Ctx::new();
        let (o, v, n) = (2, 3, 4);
        let ladder = PairLadder::new(o, v, n, &vec![0.5; n * v * v]);
        let factored =
            FactoredVirtuals::new(o, v, n, ladder, vec![0.25; n * o * v]).expect("factors");
        for result in [
            factored
                .dress(&ctx, &Tensor::zeros(&[o, v + 1]))
                .map(|_| ()),
            factored
                .tau_contracted(&ctx, &Tensor::zeros(&[o, o, v, 1]))
                .map(|_| ()),
        ] {
            assert_eq!(result.expect_err("refused").code(), "INTERNAL");
        }
        assert!(FactoredVirtuals::new(o, v, n, PairLadder::empty(), vec![0.0; 3]).is_err());
    }
}
