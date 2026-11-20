//! Reduced density matrices of a complex sector vector, from the direct
//! solver's excitation lists.
//!
//! The contractions are those of `qemicore_corr::casci::direct` — for
//! every determinant `K`, the vector `d_K[x] = (E_x ψ)[K]` over the
//! spin-summed excitations, and
//!
//! ```text
//! ⟨E_tu⟩      = Σ_K conj(ψ_K) d_K[tu],
//! ⟨E_tu E_vw⟩ = Σ_K conj(d_K[ut]) d_K[vw],
//! Γ[t,u,v,w]  = ⟨E_tu E_vw⟩ − δ_uv ⟨E_tw⟩
//! ```
//!
//! — with the conjugates a complex vector needs. Their real parts are the
//! direct solver's own contractions of the real and of the imaginary part
//! of the vector, added, which is what the tests hold them to. The sums
//! over `K` run over fixed blocks of alpha strings, each summed by one task
//! and the blocks added in order, so the result does not depend on the
//! number of threads.

use qemicore_common::Result;
use qemicore_common::ctx::Ctx;
use qemicore_corr::casci::direct::shared::{SectorSpace, Spin};
use qemicore_ops::Complex;
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::workspace::Reservation;
use rayon::prelude::*;

/// Blocks the alpha strings are cut into.
const BLOCKS: usize = 64;

fn blocks(count: usize) -> Vec<std::ops::Range<usize>> {
    let size = count.div_ceil(BLOCKS).max(1);
    (0..count.div_ceil(size))
        .map(|block| block * size..((block + 1) * size).min(count))
        .collect()
}

/// Real and imaginary accumulators of one length.
#[derive(Clone)]
struct Pair {
    re: Vec<f64>,
    im: Vec<f64>,
}

impl Pair {
    fn zeros(len: usize) -> Self {
        Self {
            re: vec![0.0; len],
            im: vec![0.0; len],
        }
    }

    fn add(&mut self, other: &Self) {
        for (value, x) in self.re.iter_mut().zip(&other.re) {
            *value += x;
        }
        for (value, x) in self.im.iter_mut().zip(&other.im) {
            *value += x;
        }
    }
}

/// Bytes the accumulators of a contraction hold: one set per block and two
/// more, sixteen bytes an element of `len`.
fn workspace(len: usize) -> u64 {
    (BLOCKS as u64 + 2) * 16 * len as u64
}

/// The one-particle density by spin, `D[i, j] = ⟨a†_j a_i⟩`.
pub(super) fn one_body(
    ctx: &Ctx,
    space: &SectorSpace,
    re: &[f64],
    im: &[f64],
) -> Result<[Matrix<Complex>; 2]> {
    ctx.check_cancelled()?;
    let m = space.orbitals();
    let m2 = m * m;
    let _memory = Reservation::new(ctx, 2 * workspace(m2))?;
    let nb = space.strings(Spin::Beta).len();
    let parts: Vec<[Pair; 2]> = blocks(space.strings(Spin::Alpha).len())
        .into_par_iter()
        .map(|range| -> Result<[Pair; 2]> {
            let mut sums = [Pair::zeros(m2), Pair::zeros(m2)];
            for ka in range {
                ctx.check_cancelled()?;
                let (own_re, own_im) = (&re[ka * nb..][..nb], &im[ka * nb..][..nb]);
                // E_pq |K⟩ = ±|J⟩ contributes conj(ψ_J)·ψ_K to ⟨E_pq⟩.
                let list = space.excitations(Spin::Alpha, ka);
                for ((&ja, &operator), &sign) in
                    list.targets.iter().zip(list.operators).zip(list.signs)
                {
                    let at = ja as usize * nb;
                    let (other_re, other_im) = (&re[at..][..nb], &im[at..][..nb]);
                    let (mut acc_re, mut acc_im) = (0.0, 0.0);
                    for kb in 0..nb {
                        acc_re += other_re[kb] * own_re[kb] + other_im[kb] * own_im[kb];
                        acc_im += other_re[kb] * own_im[kb] - other_im[kb] * own_re[kb];
                    }
                    sums[0].re[operator as usize] += sign * acc_re;
                    sums[0].im[operator as usize] += sign * acc_im;
                }
                for kb in 0..nb {
                    let list = space.excitations(Spin::Beta, kb);
                    for ((&jb, &operator), &sign) in
                        list.targets.iter().zip(list.operators).zip(list.signs)
                    {
                        let jb = jb as usize;
                        sums[1].re[operator as usize] +=
                            sign * (own_re[jb] * own_re[kb] + own_im[jb] * own_im[kb]);
                        sums[1].im[operator as usize] +=
                            sign * (own_re[jb] * own_im[kb] - own_im[jb] * own_re[kb]);
                    }
                }
            }
            Ok(sums)
        })
        .collect::<Result<_>>()?;
    let mut total = [Pair::zeros(m2), Pair::zeros(m2)];
    for part in &parts {
        total[0].add(&part[0]);
        total[1].add(&part[1]);
    }
    // The sums hold ⟨E_pq⟩ at q·m + p, which is D[q, p].
    let block = |pair: &Pair| {
        let mut matrix = Matrix::<Complex>::zeros(m, m);
        for i in 0..m {
            for j in 0..m {
                matrix.set(i, j, Complex::new(pair.re[i * m + j], pair.im[i * m + j]));
            }
        }
        matrix
    };
    Ok([block(&total[0]), block(&total[1])])
}

/// The spin-summed two-particle density, flat `m⁴`.
pub(super) fn two_body(
    ctx: &Ctx,
    space: &SectorSpace,
    re: &[f64],
    im: &[f64],
) -> Result<Vec<Complex>> {
    ctx.check_cancelled()?;
    let m = space.orbitals();
    let m2 = m * m;
    let _memory = Reservation::new(ctx, workspace(m2 * m2 + m2))?;
    let nb = space.strings(Spin::Beta).len();
    // Per block: Σ_K conj(d_K[x]) d_K[y] at x·m² + y, and Σ_K conj(ψ_K) d_K[x].
    let parts: Vec<(Pair, Pair)> = blocks(space.strings(Spin::Alpha).len())
        .into_par_iter()
        .map(|range| -> Result<(Pair, Pair)> {
            let mut pairs = Pair::zeros(m2 * m2);
            let mut singles = Pair::zeros(m2);
            let mut dense = Pair::zeros(m2);
            let mut seen = vec![false; m2];
            let mut touched: Vec<usize> = Vec::new();
            for ka in range {
                ctx.check_cancelled()?;
                let (own_re, own_im) = (&re[ka * nb..][..nb], &im[ka * nb..][..nb]);
                let alpha = space.excitations(Spin::Alpha, ka);
                for kb in 0..nb {
                    let mut add = |operator: u16, value_re: f64, value_im: f64| {
                        let at = operator as usize;
                        if !seen[at] {
                            seen[at] = true;
                            touched.push(at);
                        }
                        dense.re[at] += value_re;
                        dense.im[at] += value_im;
                    };
                    for ((&ja, &operator), &sign) in
                        alpha.targets.iter().zip(alpha.operators).zip(alpha.signs)
                    {
                        let at = ja as usize * nb + kb;
                        add(operator, sign * re[at], sign * im[at]);
                    }
                    let beta = space.excitations(Spin::Beta, kb);
                    for ((&jb, &operator), &sign) in
                        beta.targets.iter().zip(beta.operators).zip(beta.signs)
                    {
                        add(
                            operator,
                            sign * own_re[jb as usize],
                            sign * own_im[jb as usize],
                        );
                    }
                    let (weight_re, weight_im) = (own_re[kb], own_im[kb]);
                    for &x in &touched {
                        let (left_re, left_im) = (dense.re[x], dense.im[x]);
                        singles.re[x] += weight_re * left_re + weight_im * left_im;
                        singles.im[x] += weight_re * left_im - weight_im * left_re;
                        let row_re = &mut pairs.re[x * m2..][..m2];
                        let row_im = &mut pairs.im[x * m2..][..m2];
                        for &y in &touched {
                            row_re[y] += left_re * dense.re[y] + left_im * dense.im[y];
                            row_im[y] += left_re * dense.im[y] - left_im * dense.re[y];
                        }
                    }
                    for &x in &touched {
                        dense.re[x] = 0.0;
                        dense.im[x] = 0.0;
                        seen[x] = false;
                    }
                    touched.clear();
                }
            }
            Ok((pairs, singles))
        })
        .collect::<Result<_>>()?;
    let mut pairs = Pair::zeros(m2 * m2);
    let mut singles = Pair::zeros(m2);
    for (block_pairs, block_singles) in &parts {
        pairs.add(block_pairs);
        singles.add(block_singles);
    }
    drop(parts);
    let mut gamma = vec![Complex::ZERO; m2 * m2];
    for t in 0..m {
        for u in 0..m {
            for v in 0..m {
                for w in 0..m {
                    let at = (u * m + t) * m2 + v * m + w;
                    let mut value = Complex::new(pairs.re[at], pairs.im[at]);
                    if u == v {
                        let single = t * m + w;
                        value = value - Complex::new(singles.re[single], singles.im[single]);
                    }
                    gamma[((t * m + u) * m + v) * m + w] = value;
                }
            }
        }
    }
    Ok(gamma)
}
