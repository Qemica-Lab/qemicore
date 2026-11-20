//! Local MP2 in pair spaces on projected atomic orbitals.
//!
//! The equations are those of local MP2 in non-canonical occupied orbitals,
//!
//! ```text
//! R^{ij} = K^{ij} − (f_ii + f_jj − ε_a − ε_b) T^{ij} − Σ_{k≠i} f_ik T^{kj} − Σ_{k≠j} f_kj T^{ik} ,
//! ```
//!
//! with each pair's amplitudes in its own space and its residual projected
//! there; a term coupling two pairs carries their overlap `S_pq = d_pᵀ d_q`,
//! built from the PAO metric, instead of passing through the canonical
//! virtual basis. As in the projected CCSD equations, two pairs couple only
//! when their domains share an atom (the third sparse-map rule). With every pair in a complete domain the spaces are the
//! whole virtual space and the result is canonical MP2. The energy is the
//! Hylleraas functional at its stationary point, so restricting a pair's
//! space can only raise it.

use qemicore_common::Result;
use qemicore_common::ctx::Ctx;
use rayon::prelude::*;

use super::super::super::ccsd::{Diis, Iteration};
use super::super::Convergence;
use super::integrals::Integrals;
use super::linear::{Flops, axpy, gather, product, product_nt, sandwich, transpose};
use super::paos::intersects;
use super::residual::Space;

/// A converged local MP2 calculation.
pub(super) struct Lmp2 {
    /// Each pair's amplitudes in its space, `n × n`.
    pub(super) amplitudes: Vec<Vec<f64>>,
    /// Each pair's contribution to the energy.
    pub(super) pair_energies: Vec<f64>,
    /// Their sum, in pair order.
    pub(super) energy: f64,
    /// Every evaluation of the equations.
    pub(super) history: Vec<Iteration>,
    /// Multiply-adds of the whole solution, overlaps included.
    pub(super) flops: Flops,
}

/// One term coupling a pair to another through the occupied Fock block:
/// `factor · S t^{ordered} Sᵀ`.
struct Coupling {
    factor: f64,
    pair: usize,
    /// Whether the other pair's block enters transposed (`k > l` order).
    transposed: bool,
    overlap: usize,
}

/// `(2 − δ_ij) Σ_ab [2K_ab − K_ba] T_ab`.
fn energy(k: &[f64], t: &[f64], n: usize, diagonal: bool, flops: &mut Flops) -> f64 {
    let mut acc = 0.0;
    for a in 0..n {
        for b in 0..n {
            acc += (2.0 * k[a * n + b] - k[b * n + a]) * t[a * n + b];
        }
    }
    flops.add(2 * n * n);
    if diagonal { acc } else { 2.0 * acc }
}

/// Solve local MP2 for `pairs` (`i ≤ j`) in `spaces`, with `k` the
/// exchange integrals `(ia|jb)` of each pair in its space.
///
/// # Errors
/// Returns [`qemicore_common::QError::Numeric`] when the equations diverge or
/// do not converge (the message carries the history), and
/// [`qemicore_common::QError::Cancelled`] on cancellation.
#[allow(
    clippy::too_many_lines,
    reason = "the coupling lists, the overlaps and the iterations of one solver"
)]
pub(super) fn solve(
    ctx: &Ctx,
    ints: &Integrals,
    pairs: &[(usize, usize)],
    spaces: &[&Space],
    k: &[Vec<f64>],
    convergence: Convergence,
) -> Result<Lmp2> {
    let (o, nbf) = (ints.o, ints.paos);
    let mut index = vec![usize::MAX; o * o];
    for (p, &(i, j)) in pairs.iter().enumerate() {
        index[i * o + j] = p;
        index[j * o + i] = p;
    }
    let f = &ints.f_oo;
    // Each pair's couplings, and the overlaps they read.
    let mut wanted: Vec<(usize, usize)> = Vec::new();
    let couplings: Vec<Vec<Coupling>> = pairs
        .iter()
        .enumerate()
        .map(|(p, &(i, j))| {
            let mut list = Vec::new();
            for kk in 0..o {
                if kk != i {
                    let q = index[kk * o + j];
                    if q != usize::MAX
                        && f[i * o + kk] != 0.0
                        && intersects(&spaces[p].atoms, &spaces[q].atoms)
                    {
                        list.push(Coupling {
                            factor: f[i * o + kk],
                            pair: q,
                            transposed: kk > j,
                            overlap: 0,
                        });
                    }
                }
                if kk != j {
                    let q = index[i * o + kk];
                    if q != usize::MAX
                        && f[kk * o + j] != 0.0
                        && intersects(&spaces[p].atoms, &spaces[q].atoms)
                    {
                        list.push(Coupling {
                            factor: f[kk * o + j],
                            pair: q,
                            transposed: i > kk,
                            overlap: 0,
                        });
                    }
                }
            }
            for c in &mut list {
                c.overlap = wanted.len();
                wanted.push((p, c.pair));
            }
            list
        })
        .collect();
    let built: Vec<(Vec<f64>, Flops)> = wanted
        .par_iter()
        .map(|&(p, q)| {
            let mut flops = Flops::default();
            let (a, b) = (spaces[p], spaces[q]);
            let block = gather(&ints.metric, nbf, &a.functions, &b.functions);
            let s = sandwich(
                &a.z,
                &block,
                &b.z,
                (a.functions.len(), a.n),
                (b.functions.len(), b.n),
                &mut flops,
            );
            (s, flops)
        })
        .collect();
    let mut flops = Flops::default();
    let mut overlaps = Vec::with_capacity(built.len());
    for (s, work) in built {
        overlaps.push(s);
        flops.merge(work);
    }
    let gap = |p: usize, a: usize, b: usize| {
        let (i, j) = pairs[p];
        let s = spaces[p];
        ints.eo[i] + ints.eo[j] - s.eps[a] - s.eps[b]
    };
    let mut amplitudes: Vec<Vec<f64>> = pairs
        .iter()
        .enumerate()
        .map(|(p, _)| {
            let n = spaces[p].n;
            (0..n * n)
                .map(|ab| k[p][ab] / gap(p, ab / n, ab % n))
                .collect()
        })
        .collect();
    let mut diis = Diis::new(convergence.diis_space);
    let mut history: Vec<Iteration> = Vec::new();
    let mut previous = 0.0;
    for iteration in 0..=convergence.max_iterations {
        ctx.check_cancelled()?;
        let transposed: Vec<Vec<f64>> = amplitudes
            .iter()
            .zip(spaces)
            .map(|(t, s)| transpose(t, s.n, s.n))
            .collect();
        // One task per pair: its energy and its projected residual.
        let evaluated: Vec<(f64, Vec<f64>, Flops)> = pairs
            .par_iter()
            .enumerate()
            .map(|(p, &(i, j))| {
                let mut local = Flops::default();
                let n = spaces[p].n;
                let t = &amplitudes[p];
                let mut residual = k[p].clone();
                for (ab, r) in residual.iter_mut().enumerate() {
                    *r -= gap(p, ab / n, ab % n) * t[ab];
                }
                for c in &couplings[p] {
                    let other = if c.transposed {
                        &transposed[c.pair]
                    } else {
                        &amplitudes[c.pair]
                    };
                    let nq = spaces[c.pair].n;
                    let s = &overlaps[c.overlap];
                    let half = product(s, other, (n, nq, nq), &mut local);
                    let projected = product_nt(&half, s, (n, nq, n), &mut local);
                    axpy(-c.factor, &projected, &mut residual, &mut local);
                }
                let e = energy(&k[p], t, n, i == j, &mut local);
                (e, residual, local)
            })
            .collect();
        let (mut total, mut squared) = (0.0, 0.0);
        let mut step = Vec::new();
        for (p, (e, residual, work)) in evaluated.iter().enumerate() {
            total += e;
            flops.merge(*work);
            let (i, j) = pairs[p];
            let n = spaces[p].n;
            let weight = if i == j { 1.0 } else { 2.0 };
            for (ab, r) in residual.iter().enumerate() {
                squared += weight * r * r;
                step.push(r / gap(p, ab / n, ab % n));
            }
        }
        let record = Iteration {
            iteration,
            correlation: total,
            energy_change: total - previous,
            residual_norm: squared.sqrt(),
        };
        super::super::check_finite(ctx, "domain local MP2", record)?;
        history.push(record);
        if convergence.met(record) {
            return Ok(Lmp2 {
                amplitudes,
                pair_energies: evaluated.into_iter().map(|(e, _, _)| e).collect(),
                energy: total,
                history,
                flops,
            });
        }
        if iteration == convergence.max_iterations {
            break;
        }
        previous = total;
        let vector: Vec<f64> = amplitudes
            .iter()
            .flatten()
            .zip(&step)
            .map(|(t, s)| t + s)
            .collect();
        let next = diis.extrapolate(vector, step);
        let mut offset = 0;
        for t in &mut amplitudes {
            let len = t.len();
            t.copy_from_slice(&next[offset..offset + len]);
            offset += len;
        }
    }
    Err(super::super::not_converged(
        ctx,
        "domain local MP2",
        convergence,
        &history,
    ))
}
