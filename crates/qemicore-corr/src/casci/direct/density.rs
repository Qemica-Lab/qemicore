//! Reduced density matrices from the excitation lists.
//!
//! For every determinant `K` the list of its strings' single excitations
//! gives the vector `d_K[x] = (E_x Ψ)[K]` over the `m²` spin-summed
//! excitations `E_x = E^α_x + E^β_x` — as many entries as the two strings
//! have excitations. With `x = (v, w)` and `x̄ = (w, v)`,
//!
//! ```text
//! ⟨E_tu⟩        = Σ_K C_K d_K[tu],
//! ⟨E_tu E_vw⟩   = Σ_K d_K[ut] d_K[vw],
//! Γ[t,u,v,w]    = ⟨E_tu E_vw⟩ − δ_uv ⟨E_tw⟩,
//! ```
//!
//! the last being the spin-summed two-particle density in the convention of
//! [`crate::casscf::two_particle_density`]. The sums over `K` run over fixed
//! blocks of alpha strings, each block summed by one task and the blocks
//! added in order, so the result does not depend on the number of threads.

use qemicore_common::{Result, ctx::Ctx};
use rayon::prelude::*;

use super::strings::Space;

/// Blocks the alpha strings are cut into; each holds one set of
/// accumulators while the blocks run.
pub(super) const BLOCKS: usize = 64;

/// Ranges of alpha strings, at most [`BLOCKS`], fixed by their count.
fn blocks(count: usize) -> Vec<std::ops::Range<usize>> {
    let size = count.div_ceil(BLOCKS).max(1);
    (0..count.div_ceil(size))
        .map(|block| block * size..((block + 1) * size).min(count))
        .collect()
}

/// `⟨E^σ_qp⟩` of the vector `c` (string-pair layout) for both spins, each
/// flat `m²` at `p·m + q`: the density `D[p, q] = ⟨a†_q a_p⟩`, row-major.
pub(super) fn one_body(ctx: &Ctx, space: &Space, c: &[f64]) -> Result<[Vec<f64>; 2]> {
    let m2 = space.orbitals * space.orbitals;
    let (alpha, beta) = (space.alpha(), space.beta());
    let nb = beta.len();
    let parts: Vec<[Vec<f64>; 2]> = blocks(alpha.len())
        .into_par_iter()
        .map(|range| -> Result<[Vec<f64>; 2]> {
            let mut sums = [vec![0.0; m2], vec![0.0; m2]];
            for ka in range {
                ctx.check_cancelled()?;
                let own = &c[ka * nb..][..nb];
                let (targets, operators, signs) = alpha.excitations(ka);
                for ((&ja, &operator), &sign) in targets.iter().zip(operators).zip(signs) {
                    let other = &c[ja as usize * nb..][..nb];
                    let mut acc = 0.0;
                    for (x, y) in own.iter().zip(other) {
                        acc += x * y;
                    }
                    sums[0][operator as usize] += sign * acc;
                }
                for (kb, &weight) in own.iter().enumerate() {
                    let (targets, operators, signs) = beta.excitations(kb);
                    for ((&jb, &operator), &sign) in targets.iter().zip(operators).zip(signs) {
                        sums[1][operator as usize] += sign * weight * own[jb as usize];
                    }
                }
            }
            Ok(sums)
        })
        .collect::<Result<_>>()?;
    let mut total = [vec![0.0; m2], vec![0.0; m2]];
    for part in &parts {
        for (sum, block) in total.iter_mut().zip(part) {
            for (value, x) in sum.iter_mut().zip(block) {
                *value += x;
            }
        }
    }
    Ok(total)
}

/// The spin-summed two-particle density of the vector `c` (string-pair
/// layout), flat `m⁴` at `((t·m + u)·m + v)·m + w`.
pub(super) fn two_body(ctx: &Ctx, space: &Space, c: &[f64]) -> Result<Vec<f64>> {
    let m = space.orbitals;
    let m2 = m * m;
    let (alpha, beta) = (space.alpha(), space.beta());
    let nb = beta.len();
    // Per block: Σ_K d_K[x] d_K[y] at x·m² + y, then Σ_K C_K d_K[x].
    let parts: Vec<(Vec<f64>, Vec<f64>)> = blocks(alpha.len())
        .into_par_iter()
        .map(|range| -> Result<(Vec<f64>, Vec<f64>)> {
            let mut pairs = vec![0.0; m2 * m2];
            let mut singles = vec![0.0; m2];
            let mut dense = vec![0.0; m2];
            let mut seen = vec![false; m2];
            let mut touched: Vec<usize> = Vec::with_capacity(alpha.per + beta.per);
            for ka in range {
                ctx.check_cancelled()?;
                let own = &c[ka * nb..][..nb];
                let (alpha_targets, alpha_operators, alpha_signs) = alpha.excitations(ka);
                for (kb, &weight) in own.iter().enumerate() {
                    let mut add = |operator: u16, value: f64| {
                        let at = operator as usize;
                        if !seen[at] {
                            seen[at] = true;
                            touched.push(at);
                        }
                        dense[at] += value;
                    };
                    for ((&ja, &operator), &sign) in
                        alpha_targets.iter().zip(alpha_operators).zip(alpha_signs)
                    {
                        add(operator, sign * c[ja as usize * nb + kb]);
                    }
                    let (targets, operators, signs) = beta.excitations(kb);
                    for ((&jb, &operator), &sign) in targets.iter().zip(operators).zip(signs) {
                        add(operator, sign * own[jb as usize]);
                    }
                    for &x in &touched {
                        let left = dense[x];
                        singles[x] += weight * left;
                        let row = &mut pairs[x * m2..][..m2];
                        for &y in &touched {
                            row[y] += left * dense[y];
                        }
                    }
                    for &x in &touched {
                        dense[x] = 0.0;
                        seen[x] = false;
                    }
                    touched.clear();
                }
            }
            Ok((pairs, singles))
        })
        .collect::<Result<_>>()?;
    let mut pairs = vec![0.0; m2 * m2];
    let mut singles = vec![0.0; m2];
    for (block_pairs, block_singles) in &parts {
        for (value, x) in pairs.iter_mut().zip(block_pairs) {
            *value += x;
        }
        for (value, x) in singles.iter_mut().zip(block_singles) {
            *value += x;
        }
    }
    drop(parts);
    let mut gamma = vec![0.0; m2 * m2];
    for t in 0..m {
        for u in 0..m {
            for v in 0..m {
                for w in 0..m {
                    let mut value = pairs[(u * m + t) * m2 + v * m + w];
                    if u == v {
                        value -= singles[t * m + w];
                    }
                    gamma[((t * m + u) * m + v) * m + w] = value;
                }
            }
        }
    }
    Ok(gamma)
}
