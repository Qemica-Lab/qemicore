//! The unrestricted residual's terms with three and four virtual indices,
//! without the `⟨ma‖ef⟩` blocks and without the `⟨ab‖ef⟩` blocks.
//!
//! The amplitude equations of [`crate::cc::unrestricted::ccsd`] read
//! `⟨ma‖ef⟩` in five places and `⟨ab‖ef⟩` in one. The dense form contracts
//! the stored spin blocks; this module evaluates the same six sums from the
//! factors `(pq|rs) = Σ_Q B^Q_pq B^Q_rs`, where `B^Q_pq` over spin orbitals
//! vanishes unless `p` and `q` carry one spin:
//!
//! ```text
//! ⟨pq‖rs⟩ = Σ_Q [ B^Q_pr B^Q_qs − B^Q_ps B^Q_qr ]
//! ```
//!
//! With the singles folded into the factors once per evaluation,
//!
//! ```text
//! D^Q_bj = Σ_f B^Q_bf t_j^f     F^Q_mj = Σ_f B^Q_mf t_j^f     g^Q = Σ_mf B^Q_mf t_m^f
//! ```
//!
//! the five `⟨ma‖ef⟩` terms are
//!
//! ```text
//! Σ_mf ⟨ma‖fe⟩ t_m^f      = Σ_Q g^Q B^Q_ae − Σ_Qm D^Q_am B^Q_me
//! ½ Σ_mef t_im^ef ⟨ma‖ef⟩ = Σ_Qf B^Q_af G^Q_fi,     G^Q_fi = Σ_me B^Q_me t_im^ef
//! Σ_ef ⟨ma‖ef⟩ τ_ij^ef    = 2 Σ_Qf B^Q_af Y^Q_fmij,  Y^Q_fmij = Σ_e B^Q_me τ_ij^ef
//! Σ_f ⟨mb‖ef⟩ t_j^f       = Σ_Q B^Q_me D^Q_bj − Σ_Q F^Q_mj B^Q_be
//! Σ_e t_i^e ⟨je‖ab⟩       = P(ab) Σ_Q B^Q_ja D^Q_bi
//! ```
//!
//! where the second and third use the antisymmetry of the amplitudes in
//! their virtual pair, and the sixth is the particle ladder, evaluated for
//! the three canonical spin blocks a virtual pair at a time:
//!
//! ```text
//! ½ Σ_ef ⟨ab‖ef⟩ τ_ij^ef = Σ_ef I^ab[e, f] τ_ij^ef,   I^ab[e, f] = Σ_Q B^Q_ae B^Q_bf
//! ```
//!
//! with `a ≤ b` and the mirror `X_ji^ba = X_ij^ab` for αα and ββ, and every
//! pair `(a_α, b_β)` for the mixed block, whose two factors differ.
//!
//! Nothing with three virtual indices is formed. The third term, whose
//! intermediate `Y` would be `N·o³·v`, is taken one occupied spin orbital `m`
//! at a time, so that `N·o²·v` exists at once.
//!
//! # Spin
//!
//! The factors are spin-blocked tensors like every other operand of the
//! equations (`super::super::blocks`): the vector index is an axis that
//! carries no spin and is keyed as α. Each line above is therefore one
//! labelled contraction, and its spin cases are generated, not written out;
//! the exceptions are the ladder and the two sums with no summed virtual
//! index, which are hand-arranged so that the virtual–virtual factor is
//! never copied into another layout.
//!
//! # Cost
//!
//! Per evaluation: the ladder, `N·v⁴ + o²·v⁴` for equal α and β counts (the
//! slices of the two same-spin blocks at half that each and of the mixed
//! block at the whole), four times the closed-shell ladder; the third term,
//! `O(N·o³·v²)`; the rest `O(N·o²·v²)`.
//!
//! # Determinism
//!
//! The contractions are [`crate::cc::tensor::contract`]; the ladder gives
//! each task a fixed batch of virtual pairs and one disjoint output slice,
//! and hands the tensor crate's blocked kernel products whose every element
//! is a chain over the summed index ascending. The batch depends on the
//! orbital counts alone. The result does not depend on the thread count.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_tensor::gemm::{self, MatMut, MatRef, Mode, Op};
use rayon::prelude::*;

use super::super::blocks::{
    AA, AAAA, ABAB, ALPHA, BB, BBBB, BETA, Blocked, Key, Spaces, completed, contract, key_of,
    spin_at,
};
use crate::cc::tensor::{ORDER, Tensor};

/// The key of the occupied–virtual factor `B^Q_kc`, layout `[Q, k, c]`, for
/// orbitals of `spin`: the vector axis carries no spin.
fn ov_key(spin: usize) -> Key {
    key_of(&[ALPHA, spin, spin])
}

/// The key of the virtual–virtual factor `B^Q_ac`, layout `[a, Q, c]`, for
/// orbitals of `spin`.
fn vv_key(spin: usize) -> Key {
    key_of(&[spin, ALPHA, spin])
}

fn bug(message: String) -> QError {
    QError::Internal {
        location: "corr/cc/unrestricted/factorized/virtuals".into(),
        message,
    }
}

/// The factors the residual's virtual-heavy terms are evaluated from.
#[derive(Debug)]
pub(in crate::cc::unrestricted) struct FactoredVirtuals {
    /// Correlated orbital counts per spin.
    spaces: Spaces,
    /// Vectors.
    vectors: usize,
    /// `B^Q_kc` per spin, layout `[Q, k, c]`.
    ov: Blocked,
    /// `B^Q_ac` per spin, layout `[a, Q, c]`.
    vv: Blocked,
}

/// The singles folded into the factors: what the singles-dressed terms of
/// one residual evaluation share.
#[derive(Debug)]
pub(in crate::cc::unrestricted) struct Dressed {
    /// `D^Q_bj = Σ_f B^Q_bf t_j^f`, layout `[b, Q, j]`.
    d: Blocked,
    /// `F^Q_mj = Σ_f B^Q_mf t_j^f`, layout `[Q, m, j]`.
    f: Blocked,
    /// `g^Q = Σ_mf B^Q_mf t_m^f` over both spins, layout `[Q]`.
    g: Blocked,
}

impl FactoredVirtuals {
    /// From each spin's occupied–virtual block `[Q, k, c]` and
    /// virtual–virtual block `[a, Q, c]`, α first.
    ///
    /// # Errors
    /// Returns [`QError::Internal`] if a block does not have the size its
    /// spin's counts give.
    pub(super) fn new(
        spaces: Spaces,
        vectors: usize,
        ov: [Vec<f64>; 2],
        vv: [Vec<f64>; 2],
    ) -> Result<Self> {
        let mut blocks = (Blocked::new(), Blocked::new());
        for (spin, (ov, vv)) in ov.into_iter().zip(vv).enumerate() {
            let (o, v) = (spaces.o[spin], spaces.v[spin]);
            blocks
                .0
                .insert(ov_key(spin), Tensor::from_data(&[vectors, o, v], ov)?);
            blocks
                .1
                .insert(vv_key(spin), Tensor::from_data(&[v, vectors, v], vv)?);
        }
        Ok(Self {
            spaces,
            vectors,
            ov: blocks.0,
            vv: blocks.1,
        })
    }

    /// `B^Q_kc` per spin, layout `[Q, k, c]`.
    pub(super) fn ov(&self) -> &Blocked {
        &self.ov
    }

    /// `B^Q_ac` per spin, layout `[a, Q, c]`.
    pub(super) fn vv(&self) -> &Blocked {
        &self.vv
    }

    /// The singles folded into the factors, for `t₁` by spin block, `[i, a]`.
    ///
    /// # Errors
    /// Propagates cancellation and a mis-sized `t₁`.
    pub(in crate::cc::unrestricted) fn dress(&self, ctx: &Ctx, t1: &Blocked) -> Result<Dressed> {
        Ok(Dressed {
            d: contract(ctx, &self.vv, "bQf", t1, "jf", "bQj")?,
            f: contract(ctx, &self.ov, "Qmf", t1, "jf", "Qmj")?,
            g: contract(ctx, &self.ov, "Qmf", t1, "mf", "Q")?,
        })
    }

    /// `Σ_mf ⟨ma‖fe⟩ t_m^f`, layout `[a, e]`.
    ///
    /// The Coulomb part, `Σ_Q g^Q B^Q_ae`, is summed in place over the
    /// vector index ascending, so that the factor is read where it lies.
    ///
    /// # Errors
    /// Propagates cancellation.
    pub(in crate::cc::unrestricted) fn particle_singles(
        &self,
        ctx: &Ctx,
        dressed: &Dressed,
    ) -> Result<Blocked> {
        ctx.check_cancelled()?;
        let mut out = Blocked::new();
        if let Some(g) = dressed.g.get(0) {
            for (spin, key) in [(ALPHA, AA), (BETA, BB)] {
                let Some(vv) = self.vv.get(vv_key(spin)) else {
                    continue;
                };
                let (v, n) = (self.spaces.v[spin], self.vectors);
                let mut coulomb = Tensor::zeros(&[v, v]);
                for (a, row) in coulomb.data_mut().chunks_mut(v).enumerate() {
                    for (q, &x) in g.data().iter().enumerate() {
                        let factor = &vv.data()[(a * n + q) * v..(a * n + q + 1) * v];
                        for (acc, y) in row.iter_mut().zip(factor) {
                            *acc += x * y;
                        }
                    }
                }
                out.insert(key, coulomb);
            }
        }
        out.add(
            -1.0,
            &contract(ctx, &dressed.d, "aQm", &self.ov, "Qme", "ae")?,
        )?;
        Ok(out)
    }

    /// `Σ_mef t_im^ef (me|af) = ½ Σ_mef t_im^ef ⟨ma‖ef⟩`, layout `[i, a]`,
    /// for `t₂` in all six spin blocks.
    ///
    /// # Errors
    /// Propagates cancellation and a mis-sized `t₂`.
    pub(in crate::cc::unrestricted) fn singles_doubles(
        &self,
        ctx: &Ctx,
        t2: &Blocked,
    ) -> Result<Blocked> {
        let g = contract(ctx, &self.ov, "Qme", t2, "imef", "Qfi")?;
        contract(ctx, &self.vv, "aQf", &g, "Qfi", "ia")
    }

    /// `Σ_ef ⟨ma‖ef⟩ τ_ij^ef`, layout `[m, a, i, j]`, for `τ` in all six
    /// spin blocks.
    ///
    /// One occupied spin orbital `m` at a time: `Y^Q_fij = Σ_e B^Q_me
    /// τ_ij^ef`, `N·o²·v`, is formed for that `m`, contracted with the
    /// virtual–virtual factor, and discarded.
    ///
    /// # Errors
    /// Propagates cancellation and a mis-sized `τ`.
    pub(in crate::cc::unrestricted) fn tau_contracted(
        &self,
        ctx: &Ctx,
        tau: &Blocked,
    ) -> Result<Blocked> {
        let (spaces, n) = (self.spaces, self.vectors);
        let mut out: Vec<(Key, Tensor)> = Vec::new();
        for spin in [ALPHA, BETA] {
            let Some(ov) = self.ov.get(ov_key(spin)) else {
                continue;
            };
            let (o, v) = (spaces.o[spin], spaces.v[spin]);
            for m in 0..o {
                ctx.check_cancelled()?;
                // B^Q_me for this m, as a block with one occupied orbital.
                let mut row = Vec::with_capacity(n * v);
                for q in 0..n {
                    row.extend_from_slice(&ov.data()[(q * o + m) * v..(q * o + m + 1) * v]);
                }
                let mut one = Blocked::new();
                one.insert(ov_key(spin), Tensor::from_data(&[n, 1, v], row)?);
                let y = contract(ctx, &one, "Qme", tau, "ijef", "Qfmij")?;
                let part = contract(ctx, &self.vv, "aQf", &y, "Qfmij", "maij")?;
                for (key, tensor) in part.iter() {
                    let dims = [
                        o,
                        spaces.v[spin_at(key, 1)],
                        spaces.o[spin_at(key, 2)],
                        spaces.o[spin_at(key, 3)],
                    ];
                    let slab = dims[1] * dims[2] * dims[3];
                    if tensor.data().len() != slab {
                        return Err(bug(format!(
                            "a slab of {} elements for the block {key:#06b} of {dims:?}",
                            tensor.data().len()
                        )));
                    }
                    let position = out
                        .iter()
                        .position(|(held, _)| *held == key)
                        .unwrap_or_else(|| {
                            out.push((key, Tensor::zeros(&dims)));
                            out.len() - 1
                        });
                    for (slot, x) in out[position].1.data_mut()[m * slab..(m + 1) * slab]
                        .iter_mut()
                        .zip(tensor.data())
                    {
                        *slot = 2.0 * x;
                    }
                }
            }
        }
        let mut blocked = Blocked::new();
        for (key, tensor) in out {
            blocked.insert(key, tensor);
        }
        Ok(blocked)
    }

    /// `Σ_f ⟨mb‖ef⟩ t_j^f`, layout `[m, b, e, j]`.
    ///
    /// The exchange part, `Σ_Q F^Q_mj B^Q_be`, has no summed virtual index:
    /// one task per virtual `b` writes its `o²·v` numbers as the product of
    /// `F` as `[Q][(m, j)]`, transposed, with that virtual's `N × v` block of
    /// the factor, and the result is then permuted.
    ///
    /// # Errors
    /// Propagates cancellation.
    pub(in crate::cc::unrestricted) fn ring_singles(
        &self,
        ctx: &Ctx,
        dressed: &Dressed,
    ) -> Result<Blocked> {
        let mut out = contract(ctx, &self.ov, "Qme", &dressed.d, "bQj", "mbej")?;
        let n = self.vectors;
        let mut exchange = Blocked::new();
        for occupied in [ALPHA, BETA] {
            let Some(f) = dressed.f.get(ov_key(occupied)) else {
                continue;
            };
            let oo = self.spaces.o[occupied] * self.spaces.o[occupied];
            for particle in [ALPHA, BETA] {
                let Some(vv) = self.vv.get(vv_key(particle)) else {
                    continue;
                };
                ctx.check_cancelled()?;
                let v = self.spaces.v[particle];
                let mut block = vec![0.0; v * oo * v];
                block.par_chunks_mut(oo * v).enumerate().try_for_each(
                    |(b, target)| -> Result<()> {
                        ctx.check_cancelled()?;
                        gemm::gemm(
                            ORDER,
                            Mode::Overwrite,
                            Op::T,
                            MatRef::new(f.data(), n, oo, oo)?,
                            Op::N,
                            MatRef::new(&vv.data()[b * n * v..(b + 1) * n * v], n, v, v)?,
                            MatMut::new(target, oo, v, v)?,
                        )
                    },
                )?;
                let o = self.spaces.o[occupied];
                exchange.insert(
                    key_of(&[occupied, particle, particle, occupied]),
                    Tensor::from_data(&[v, o, o, v], block)?.permuted("bmje", "mbej")?,
                );
            }
        }
        out.add(-1.0, &exchange)?;
        Ok(out)
    }

    /// `Σ_e t_i^e ⟨je‖ab⟩`, layout `[i, j, a, b]`.
    ///
    /// # Errors
    /// Propagates cancellation.
    pub(in crate::cc::unrestricted) fn doubles_singles(
        &self,
        ctx: &Ctx,
        dressed: &Dressed,
    ) -> Result<Blocked> {
        contract(ctx, &self.ov, "Qja", &dressed.d, "bQi", "ijab")?.antisymmetrised("ijab", 'a', 'b')
    }

    /// `½ Σ_ef ⟨ab‖ef⟩ τ_ij^ef`, layout `[i, j, a, b]`, in all six spin
    /// blocks, from the three canonical blocks of `τ`.
    ///
    /// # Errors
    /// Propagates cancellation and a mis-sized `τ`.
    pub(in crate::cc::unrestricted) fn particle_ladder(
        &self,
        ctx: &Ctx,
        tau: &Blocked,
    ) -> Result<Blocked> {
        let spaces = self.spaces;
        let block = |key: Key, left: usize, right: usize| -> Result<Tensor> {
            let dims = [
                spaces.o[left],
                spaces.o[right],
                spaces.v[left],
                spaces.v[right],
            ];
            let (Some(first), Some(second), Some(amplitudes)) = (
                self.vv.get(vv_key(left)),
                self.vv.get(vv_key(right)),
                tau.get(key),
            ) else {
                return Ok(Tensor::zeros(&dims));
            };
            ladder(
                ctx,
                dims,
                self.vectors,
                [first, second],
                amplitudes,
                left == right,
            )
        };
        completed(
            &block(AAAA, ALPHA, ALPHA)?,
            &block(BBBB, BETA, BETA)?,
            &block(ABAB, ALPHA, BETA)?,
        )
    }
}

/// `X_ij^ab = Σ_cd (ac|bd) τ_ij^cd`, layout `[i, j, a, b]`, for `τ` in the
/// same layout with extents `dims = [o₁, o₂, v₁, v₂]` and the factors
/// `B^Q_ac` (`[a, Q, c]`, over `v₁`) and `B^Q_bd` (`[b, Q, d]`, over `v₂`).
///
/// With `mirrored` the two factors are one and `τ_ij^cd = τ_ji^dc`: only
/// `a ≤ b` is evaluated and `X_ji^ba = X_ij^ab` fills the rest.
///
/// One task per batch of virtual pairs: each pair's slice
/// `I[c, d] = Σ_Q B^Q_ac B^Q_bd` is one blocked product, and the batch's
/// slices, as rows, are multiplied into `τ` laid out `[c, d, i, j]`.
fn ladder(
    ctx: &Ctx,
    dims: [usize; 4],
    vectors: usize,
    [first, second]: [&Tensor; 2],
    tau: &Tensor,
    mirrored: bool,
) -> Result<Tensor> {
    ctx.check_cancelled()?;
    let [o1, o2, v1, v2] = dims;
    let (oo, vv, n) = (o1 * o2, v1 * v2, vectors);
    if tau.data().len() != oo * vv
        || first.data().len() != v1 * n * v1
        || second.data().len() != v2 * n * v2
    {
        return Err(bug(format!(
            "{} amplitudes and factors of {} and {} elements for {dims:?} over {n} vectors",
            tau.data().len(),
            first.data().len(),
            second.data().len()
        )));
    }
    let mut out = Tensor::zeros(&dims);
    if oo == 0 || vv == 0 {
        return Ok(out);
    }
    let transposed = tau.permuted("ijcd", "cdij")?;
    let amplitudes = MatRef::new(transposed.data(), vv, oo, oo)?;
    let pairs: Vec<(usize, usize)> = (0..v1)
        .flat_map(|a| ((if mirrored { a } else { 0 })..v2).map(move |b| (a, b)))
        .collect();
    let batch = (o1.max(o2) + 1).min(pairs.len());
    let mut values = vec![0.0; pairs.len() * oo];
    values
        .par_chunks_mut(batch * oo)
        .zip(pairs.par_chunks(batch))
        .try_for_each_init(
            || vec![0.0; batch * vv],
            |slices, (result, pairs)| -> Result<()> {
                ctx.check_cancelled()?;
                for (slice, &(a, b)) in slices.chunks_mut(vv).zip(pairs) {
                    gemm::gemm(
                        ORDER,
                        Mode::Overwrite,
                        Op::T,
                        MatRef::new(&first.data()[a * n * v1..(a + 1) * n * v1], n, v1, v1)?,
                        Op::N,
                        MatRef::new(&second.data()[b * n * v2..(b + 1) * n * v2], n, v2, v2)?,
                        MatMut::new(slice, v1, v2, v2)?,
                    )?;
                }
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
        )?;

    // Serial scatter of each pair to its place and, mirrored and off the
    // diagonal, to X_ji^ba.
    let data = out.data_mut();
    for (&(a, b), result) in pairs.iter().zip(values.chunks(oo)) {
        for i in 0..o1 {
            for j in 0..o2 {
                let x = result[i * o2 + j];
                data[((i * o2 + j) * v1 + a) * v2 + b] = x;
                if mirrored && a != b {
                    data[((j * o2 + i) * v1 + b) * v2 + a] = x;
                }
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cc::unrestricted::blocks::conserving;

    const SPACES: Spaces = Spaces {
        o: [3, 2],
        v: [4, 5],
    };
    const VECTORS: usize = 6;

    fn filled(dims: &[usize], seed: f64) -> Tensor {
        let mut t = Tensor::zeros(dims);
        for (n, x) in t.data_mut().iter_mut().enumerate() {
            *x = (seed + 0.37 * n as f64).sin();
        }
        t
    }

    /// Factors with `B^Q_ac = B^Q_ca`, as integrals have it, and no other
    /// structure; the vector-major virtual–virtual blocks beside them.
    fn factors() -> (FactoredVirtuals, [Tensor; 2], [Tensor; 2]) {
        let n = VECTORS;
        let mut ov = Vec::new();
        let mut vv_major = Vec::new();
        let mut vv = Vec::new();
        for spin in [ALPHA, BETA] {
            let (o, v) = (SPACES.o[spin], SPACES.v[spin]);
            ov.push(filled(&[n, o, v], 0.2 + spin as f64));
            let raw = filled(&[n, v, v], 1.1 + spin as f64);
            let mut major = Tensor::zeros(&[n, v, v]);
            let mut layout = Tensor::zeros(&[v, n, v]);
            for q in 0..n {
                for a in 0..v {
                    for c in 0..v {
                        let value =
                            raw.data()[(q * v + a) * v + c] + raw.data()[(q * v + c) * v + a];
                        major.data_mut()[(q * v + a) * v + c] = value;
                        layout.data_mut()[(a * n + q) * v + c] = value;
                    }
                }
            }
            vv_major.push(major);
            vv.push(layout);
        }
        let [ov_a, ov_b]: [Tensor; 2] = ov.try_into().expect("two spins");
        let [vv_a, vv_b]: [Tensor; 2] = vv.try_into().expect("two spins");
        let [major_a, major_b]: [Tensor; 2] = vv_major.try_into().expect("two spins");
        let factored = FactoredVirtuals::new(
            SPACES,
            n,
            [ov_a.data().to_vec(), ov_b.data().to_vec()],
            [vv_a.data().to_vec(), vv_b.data().to_vec()],
        )
        .expect("factors");
        (factored, [ov_a, ov_b], [major_a, major_b])
    }

    /// Antisymmetrised blocks written out element by element from the
    /// factors: `⟨ma‖ef⟩` in all six spin patterns and `⟨ab‖ef⟩` in its
    /// three canonical ones.
    fn dense_blocks(ov: &[Tensor; 2], vv: &[Tensor; 2]) -> (Blocked, Blocked) {
        let n = VECTORS;
        let b_ov = |spin: usize, m: usize, e: usize| -> Vec<f64> {
            let (o, v) = (SPACES.o[spin], SPACES.v[spin]);
            (0..n)
                .map(|q| ov[spin].data()[(q * o + m) * v + e])
                .collect()
        };
        let b_vv = |spin: usize, a: usize, f: usize| -> Vec<f64> {
            let v = SPACES.v[spin];
            (0..n)
                .map(|q| vv[spin].data()[(q * v + a) * v + f])
                .collect()
        };
        let dot = |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(a, b)| a * b).sum::<f64>();
        let mut ovvv = Blocked::new();
        for key in conserving() {
            let s = [0, 1, 2, 3].map(|axis| spin_at(key, axis));
            let dims = [
                SPACES.o[s[0]],
                SPACES.v[s[1]],
                SPACES.v[s[2]],
                SPACES.v[s[3]],
            ];
            let mut t = Tensor::zeros(&dims);
            for m in 0..dims[0] {
                for a in 0..dims[1] {
                    for e in 0..dims[2] {
                        for f in 0..dims[3] {
                            let mut value = 0.0;
                            if s[0] == s[2] && s[1] == s[3] {
                                value += dot(&b_ov(s[0], m, e), &b_vv(s[1], a, f));
                            }
                            if s[0] == s[3] && s[1] == s[2] {
                                value -= dot(&b_ov(s[0], m, f), &b_vv(s[1], a, e));
                            }
                            t.data_mut()[((m * dims[1] + a) * dims[2] + e) * dims[3] + f] = value;
                        }
                    }
                }
            }
            ovvv.insert(key, t);
        }
        let mut vvvv = Blocked::new();
        for key in [AAAA, ABAB, BBBB] {
            let s = [0, 1, 2, 3].map(|axis| spin_at(key, axis));
            let dims = s.map(|spin| SPACES.v[spin]);
            let mut t = Tensor::zeros(&dims);
            for a in 0..dims[0] {
                for b in 0..dims[1] {
                    for e in 0..dims[2] {
                        for f in 0..dims[3] {
                            let mut value = dot(&b_vv(s[0], a, e), &b_vv(s[1], b, f));
                            if s[0] == s[1] {
                                value -= dot(&b_vv(s[0], a, f), &b_vv(s[1], b, e));
                            }
                            t.data_mut()[((a * dims[1] + b) * dims[2] + e) * dims[3] + f] = value;
                        }
                    }
                }
            }
            vvvv.insert(key, t);
        }
        (ovvv, vvvv)
    }

    /// Singles by spin and doubles in all six blocks, the doubles
    /// antisymmetric as amplitudes are.
    fn amplitudes() -> (Blocked, Blocked) {
        let mut t1 = Blocked::new();
        for (spin, key) in [(ALPHA, AA), (BETA, BB)] {
            t1.insert(
                key,
                filled(&[SPACES.o[spin], SPACES.v[spin]], 2.3 + spin as f64),
            );
        }
        let same = |spin: usize| -> Tensor {
            let (o, v) = (SPACES.o[spin], SPACES.v[spin]);
            let raw = filled(&[o, o, v, v], 3.7 + spin as f64);
            let mut out = raw.clone();
            out.add(-1.0, &raw.permuted("jiab", "ijab").expect("p"))
                .expect("add");
            let half = out.clone();
            out.add(-1.0, &half.permuted("ijba", "ijab").expect("p"))
                .expect("add");
            out
        };
        let mixed = filled(
            &[
                SPACES.o[ALPHA],
                SPACES.o[BETA],
                SPACES.v[ALPHA],
                SPACES.v[BETA],
            ],
            5.1,
        );
        let t2 = completed(&same(ALPHA), &same(BETA), &mixed).expect("completed");
        (t1, t2)
    }

    fn worst(got: &Blocked, want: &Blocked, name: &str) -> f64 {
        let mut worst = 0.0_f64;
        let mut scale = 0.0_f64;
        for (key, tensor) in want.iter() {
            scale = scale.max(tensor.max_abs());
            let held = got
                .get(key)
                .unwrap_or_else(|| panic!("{name}: block {key:#06b} missing"));
            assert_eq!(held.data().len(), tensor.data().len(), "{name} {key:#06b}");
            for (x, y) in held.data().iter().zip(tensor.data()) {
                worst = worst.max((x - y).abs());
            }
        }
        for (key, tensor) in got.iter() {
            if want.get(key).is_none() {
                worst = worst.max(tensor.max_abs());
            }
        }
        assert!(scale > 0.1, "{name} is trivially small");
        worst / scale
    }

    /// Every factorised term against the dense contraction of the residual
    /// with the blocks the factors stand for, for unequal α and β counts and
    /// amplitudes that solve nothing.
    #[test]
    fn every_term_is_the_dense_contraction_with_the_blocks_the_factors_stand_for() {
        let ctx = Ctx::new();
        let (factored, ov, vv) = factors();
        let (ovvv, vvvv) = dense_blocks(&ov, &vv);
        let (t1, t2) = amplitudes();
        let c = |a: &Blocked, la: &str, b: &Blocked, lb: &str, out: &str| {
            contract(&ctx, a, la, b, lb, out).expect("contract")
        };
        let dressed = factored.dress(&ctx, &t1).expect("dress");

        let cases = [
            (
                "particle singles",
                factored.particle_singles(&ctx, &dressed).expect("term"),
                c(&ovvv, "mafe", &t1, "mf", "ae"),
            ),
            (
                "singles doubles",
                factored.singles_doubles(&ctx, &t2).expect("term"),
                c(&t2, "imef", &ovvv, "maef", "ia").scaled(0.5),
            ),
            (
                "tau contracted",
                factored.tau_contracted(&ctx, &t2).expect("term"),
                c(&ovvv, "maef", &t2, "ijef", "maij"),
            ),
            (
                "ring singles",
                factored.ring_singles(&ctx, &dressed).expect("term"),
                c(&ovvv, "mbef", &t1, "jf", "mbej"),
            ),
            (
                "doubles singles",
                factored.doubles_singles(&ctx, &dressed).expect("term"),
                c(&t1, "ie", &ovvv, "jeab", "ijab"),
            ),
        ];
        for (name, got, want) in &cases {
            let gap = worst(got, want, name);
            assert!(gap < 1e-13, "{name}: {gap:e}");
        }

        // The ladder: ½ Σ ⟨ab‖ef⟩ τ for the same-spin blocks, the whole sum
        // over e_α f_β for the mixed one, completed by antisymmetry.
        let block = |key: Key, factor: f64| -> Tensor {
            let mut out = crate::cc::tensor::contract(
                &ctx,
                vvvv.get(key).expect("integrals"),
                "abef",
                t2.get(key).expect("amplitudes"),
                "ijef",
                "ijab",
            )
            .expect("contract");
            for x in out.data_mut() {
                *x *= factor;
            }
            out
        };
        let want =
            completed(&block(AAAA, 0.5), &block(BBBB, 0.5), &block(ABAB, 1.0)).expect("completed");
        let got = factored.particle_ladder(&ctx, &t2).expect("ladder");
        let gap = worst(&got, &want, "ladder");
        assert!(gap < 1e-13, "ladder: {gap:e}");
    }

    /// The same bits on one, two and eight threads, for every term.
    #[test]
    fn the_terms_are_the_same_bits_on_one_two_and_eight_threads() {
        let ctx = Ctx::new();
        let (factored, _, _) = factors();
        let (t1, t2) = amplitudes();
        let all = || -> Vec<f64> {
            let dressed = factored.dress(&ctx, &t1).expect("dress");
            let terms = [
                factored.particle_singles(&ctx, &dressed).expect("term"),
                factored.singles_doubles(&ctx, &t2).expect("term"),
                factored.tau_contracted(&ctx, &t2).expect("term"),
                factored.ring_singles(&ctx, &dressed).expect("term"),
                factored.doubles_singles(&ctx, &dressed).expect("term"),
                factored.particle_ladder(&ctx, &t2).expect("term"),
            ];
            terms
                .iter()
                .flat_map(|term| term.iter().flat_map(|(_, t)| t.data().to_vec()))
                .collect()
        };
        let on = |threads: usize| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .expect("pool")
                .install(all)
        };
        let one = on(1);
        assert!(one.iter().any(|x| *x != 0.0));
        for threads in [2, 8] {
            let many = on(threads);
            assert!(
                one.iter()
                    .zip(&many)
                    .all(|(x, y)| x.to_bits() == y.to_bits()),
                "{threads} threads"
            );
        }
    }

    #[test]
    fn mis_sized_blocks_are_an_internal_error() {
        let n = VECTORS;
        let sized = |spin: usize| vec![0.5; n * SPACES.o[spin] * SPACES.v[spin]];
        let square = |spin: usize| vec![0.5; n * SPACES.v[spin] * SPACES.v[spin]];
        assert!(
            FactoredVirtuals::new(
                SPACES,
                n,
                [sized(ALPHA), sized(BETA)],
                [square(ALPHA), vec![0.0; 3]]
            )
            .is_err()
        );
        let ctx = Ctx::new();
        let (first, second) = (Tensor::zeros(&[4, n, 4]), Tensor::zeros(&[5, n, 5]));
        let wrong = Tensor::zeros(&[3, 2, 4, 4]);
        assert_eq!(
            ladder(&ctx, [3, 2, 4, 5], n, [&first, &second], &wrong, false)
                .expect_err("refused")
                .code(),
            "INTERNAL"
        );
    }
}
