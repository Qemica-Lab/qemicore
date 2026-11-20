//! Integral screening for the direct Fock build, with a bound it can state.
//!
//! # What the direct build does without this module
//!
//! An audit of [`crate::direct`] as it stands, because "rigorous screening"
//! has to start from what is screened today:
//!
//! * **Estimate.** The shell-pair Schwarz factors `Q_ij = √max|(ab|ab)|`
//!   over the functions of shells `i` and `j`, computed once per handle. By
//!   Cauchy–Schwarz on the positive-definite Coulomb kernel,
//!   `|(ab|cd)| ≤ Q_ij Q_kl` for every integral of the quartet: a bound on
//!   each integral, rigorous in exact arithmetic.
//! * **Where and with what.** A canonical quartet is skipped when
//!   `Q_ij Q_kl · D_max < τ`, with `D_max` the largest element of *any*
//!   density of the pass and `τ` the handle's threshold
//!   ([`crate::Screening`], `1e-12` by default). A whole bra pair is skipped
//!   early when `Q_ij · max_kl Q_kl · D_max < τ`, the maximum over the kets
//!   the pair meets, which skips exactly what the quartet test would. Until
//!   2026-10-14 that early exit omitted the ket factor — the quartet test
//!   only if no `Q_kl` exceeds one; tight core shells do exceed it, so it
//!   dropped quartets the quartet test kept, by up to the largest `Q`.
//!   Since 2026-10-14 a surviving bra walks its kets brightest first and
//!   stops at the first that fails, so the quartets it visits scale with the
//!   ones it keeps; the kept quartets and their digestion order are the
//!   canonical walk's, and so are the matrices, bit for bit.
//! * **What the density factor is not.** It is one number for the whole
//!   matrix. A quartet whose own density blocks are zero is evaluated as
//!   long as some unrelated element is large, so nothing is gained from the
//!   density's sparsity, and Coulomb and exchange — which read different
//!   blocks — cannot be told apart.
//! * **Difference densities.** These exist, one layer up:
//!   `qemicore_scf::incremental` hands the direct build `P_new − P_old`
//!   and adds the result to the previous matrices, with a full rebuild every
//!   ten increments. So the density factor does shrink as an SCF converges.
//! * **Accumulated error.** Not bounded and not reported. The threshold
//!   bounds one integral times one density element; a Fock element sums a
//!   block's worth of those per skipped quartet and any number of skipped
//!   quartets, and a difference-density chain sums again over its
//!   increments. "Tight enough not to perturb a 1e-8 convergence" is
//!   experience, not a statement the engine can make about a given build.
//!
//! None of that is changed here: this module is a separate selection, and the
//! default build's arithmetic is its own.
//!
//! # What this module adds
//!
//! **Density-weighted Schwarz estimates**, per quartet and separately for the
//! two matrices (Häser and Ahlrichs 1989). A canonical quartet `(ij|kl)`
//! feeds `J_ij` through `D_kl` and `J_kl` through `D_ij`, and feeds the four
//! exchange blocks `K_ik, K_il, K_jk, K_jl` through `D_jl, D_jk, D_il, D_ik`:
//!
//! ```text
//! J:  Q_ij Q_kl · max(|D_ij|, |D_kl|)                < τ   → not digested into J
//! K:  Q_ij Q_kl · max(|D_ik|, |D_il|, |D_jk|, |D_jl|) < τ   → not digested into K
//! ```
//!
//! with `|D_ab|` the largest magnitude in the shell block (either
//! orientation, any density of the pass). The kernel is called only if one
//! of the two survives. This is what lets exchange stop at the range of the
//! density matrix while Coulomb does not, and what a difference density's
//! shrinking blocks act on.
//!
//! **An accumulated, rigorous bound on what was neglected.** Each image of a
//! skipped quartet would have added `Σ_cd (ab|cd) D_cd` to a Coulomb element
//! and `Σ_bd (ab|cd) D_bd` to an exchange element; with the Schwarz bound
//! that is at most `Q_ij Q_kl` times the block's 1-norm:
//!
//! ```text
//! |ΔJ_ab| ≤ Σ_skipped Q_ij Q_kl ‖D_rs‖₁,      |ΔK_ac| ≤ Σ_skipped Q_ij Q_kl ‖D_qs‖₁
//! ```
//!
//! summed over the same distinct index images the digestion applies. The
//! sums are kept per shell pair and returned with the matrices
//! (`Screened::coulomb_bound`, `Screened::exchange_bound`), so the
//! engine can say, element by element, how far the screened matrix can be
//! from the unscreened one. It is a triangle-inequality bound: it ignores
//! the cancellation between quartets and inherits Schwarz's looseness for
//! distant pairs, and the tests print how loose it is rather than leave that
//! to be assumed.
//!
//! **Rigorous means the following and no more.** The bound covers the
//! neglected quartets in exact arithmetic, given the computed `Q`. It does
//! not cover the rounding of the quartets that are evaluated, nor the
//! rounding in `Q` itself (a relative `1e-15`).
//!
//! **Every canonical quartet is visited.** The default build's sorted ket
//! walk does not carry over: the bound is a sum over *every* skipped quartet
//! with a nonzero Schwarz product, so a quartet left unvisited is a term
//! missing from it. A walk that stopped early would need the tail's
//! contribution in closed form — for exchange that couples all four shells
//! through `Q_ij Q_kl ‖D_jl‖₁` under the threshold — and is not done. A
//! visit to a skipped quartet is a few multiplications and no kernel call,
//! so the integrals evaluated, which are what the estimates cut, still
//! scale with the significant quartets.
//!
//! **Not offered: distance-dependent estimates.** The QQR family (Maurer,
//! Lambrecht, Kussmann and Ochsenfeld 2012) multiplies the Schwarz product
//! by an inverse distance between well-separated charge distributions and
//! skips far more for extended systems. It is an estimate, not a bound — it
//! can underestimate — so an accumulated "bound" built on it would be false.
//! It is left out rather than offered under this module's name.
//!
//! # Use
//!
//! [`run`] is one screened build with its bound. [`crate::Direct::with_density_screening`]
//! selects the same build for every contraction through a handle — which is
//! how an SCF uses it, through [`crate::Repulsion::Direct`] and the existing
//! difference-density wrapper — and records each build in a [`Ledger`].
//!
//! # Determinism
//!
//! The task list, its order, the grouping and the fold are the direct
//! build's; the bound accumulators ride with each task's partial matrices
//! and are folded in the same order. Bitwise independent of the thread
//! count, and with nothing skipped the matrices are the default build's bit
//! for bit.
//!
//! The quartets that survive are evaluated as the default build evaluates
//! its own (`crate::direct`, "The kernel"): a group's tasks bundled by bra
//! family pair, each bundle's kept kets through the handle's shell-pair list
//! and the family kernel, every task digesting its blocks in canonical order
//! into the matrices each quartet survived for. Until 2026-11-16 each was
//! one kernel call; the matrices, the bounds and the counts are that loop's
//! bit for bit.

use std::sync::{Arc, Mutex, PoisonError};

use rayon::prelude::*;

use qemicore_common::ctx::{Ctx, MemoryBudget};
use qemicore_common::{QError, Result};
use qemicore_tensor::dense::Matrix;

#[cfg(test)]
use crate::backend::native::eri_block;
#[cfg(test)]
use crate::direct::Scratch;
use crate::direct::{Direct, FamilyWork, GROUP, IMAGES, Want, from_row_major, row_major};

/// The threshold [`DensityScreening::default`] applies, in Hartree: the
/// largest estimated contribution of a quartet that is not digested.
pub const DEFAULT_THRESHOLD: f64 = 1e-10;

/// Density-weighted Schwarz screening at a threshold.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DensityScreening {
    /// A quartet's Coulomb or exchange part is not digested when its
    /// estimate is below this. Finite and positive.
    pub threshold: f64,
}

impl Default for DensityScreening {
    fn default() -> Self {
        Self {
            threshold: DEFAULT_THRESHOLD,
        }
    }
}

impl DensityScreening {
    fn validated(self) -> Result<Self> {
        if self.threshold.is_finite() && self.threshold > 0.0 {
            Ok(self)
        } else {
            Err(QError::InvalidInput {
                field: "integrals.screening.threshold".into(),
                message: format!(
                    "a screening threshold must be finite and positive, got {}; the handle's \
                     default build with a zero threshold is the unscreened one",
                    self.threshold
                ),
            })
        }
    }
}

/// Which matrices a build produces.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Build {
    /// `J` only.
    Coulomb,
    /// `K` only.
    Exchange,
    /// Both.
    Both,
}

impl Build {
    fn want(self) -> Want {
        Want {
            coulomb: self != Self::Exchange,
            exchange: self != Self::Coulomb,
        }
    }
}

/// What a build visited, in canonical shell quartets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Counts {
    /// Canonical quartets of the basis: every one is tested.
    pub quartets: u64,
    /// Quartets whose integrals were evaluated at all.
    pub evaluated: u64,
    /// Quartets digested into `J`.
    pub coulomb: u64,
    /// Quartets digested into `K`.
    pub exchange: u64,
}

impl Counts {
    fn add(&mut self, other: Self) {
        self.quartets += other.quartets;
        self.evaluated += other.evaluated;
        self.coulomb += other.coulomb;
        self.exchange += other.exchange;
    }
}

/// One density's matrices with the bound on what screening left out of them.
#[derive(Debug, Clone)]
pub struct Contraction {
    /// `J`, or zeros when not built.
    pub coulomb: Matrix<f64>,
    /// `K`, or zeros when not built.
    pub exchange: Matrix<f64>,
    /// Element by element: an upper bound on `|J_screened − J_unscreened|`.
    /// Constant over a shell pair.
    pub coulomb_bound: Matrix<f64>,
    /// The same for `K`.
    pub exchange_bound: Matrix<f64>,
}

impl Contraction {
    /// Largest element of the bound on `c_j·J + c_k·K`: how far any element
    /// of that combination can be from its unscreened value.
    #[must_use]
    pub fn combined_bound(&self, coulomb: f64, exchange: f64) -> f64 {
        let (j, k) = (
            self.coulomb_bound.as_slice(),
            self.exchange_bound.as_slice(),
        );
        j.iter().zip(k).fold(0.0_f64, |m, (a, b)| {
            m.max(coulomb.abs() * a + exchange.abs() * b)
        })
    }

    /// An upper bound on `|tr P (c_j·ΔJ + c_k·ΔK)|` for a matrix `P`: what
    /// the neglected quartets can contribute to an energy contraction.
    ///
    /// # Errors
    /// Refuses a matrix of the wrong shape.
    pub fn trace_bound(&self, p: &Matrix<f64>, coulomb: f64, exchange: f64) -> Result<f64> {
        let n = self.coulomb.rows();
        if p.rows() != n || p.cols() != n {
            return Err(QError::InvalidInput {
                field: "integrals.screening.density".into(),
                message: format!("the matrix is {}×{}, not {n}×{n}", p.rows(), p.cols()),
            });
        }
        let mut acc = 0.0;
        for a in 0..n {
            for b in 0..n {
                acc += p.get(a, b).abs()
                    * (coulomb.abs() * self.coulomb_bound.get(a, b)
                        + exchange.abs() * self.exchange_bound.get(a, b));
            }
        }
        Ok(acc)
    }
}

/// A screened build: one [`Contraction`] per density, and what it cost.
#[derive(Debug, Clone)]
pub struct Screened {
    /// Per density, in the order given.
    pub contractions: Vec<Contraction>,
    /// Quartets tested, evaluated and digested.
    pub counts: Counts,
}

/// The running record of a handle's screened builds.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Ledger {
    /// Builds recorded.
    pub builds: u64,
    /// Quartet counts summed over the builds.
    pub counts: Counts,
    /// Largest element of the last build's Coulomb bound, over its densities.
    pub last_coulomb_bound: f64,
    /// Largest element of the last build's exchange bound.
    pub last_exchange_bound: f64,
    /// The Coulomb bounds summed over every build: a bound on the error of
    /// any matrix assembled from these builds by addition, as a
    /// difference-density chain assembles them.
    pub total_coulomb_bound: f64,
    /// The exchange bounds summed over every build.
    pub total_exchange_bound: f64,
}

/// A selected screening with its shared ledger: what a [`Direct`] handle
/// carries when [`Direct::with_density_screening`] has been called.
#[derive(Debug, Clone)]
pub(crate) struct Recorded {
    screening: DensityScreening,
    ledger: Arc<Mutex<Ledger>>,
}

impl Recorded {
    pub(crate) fn new(screening: DensityScreening) -> Result<Self> {
        Ok(Self {
            screening: screening.validated()?,
            ledger: Arc::new(Mutex::new(Ledger::default())),
        })
    }

    pub(crate) fn ledger(&self) -> Ledger {
        *self.ledger.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The handle's build, screened and recorded, in the shape the handle's
    /// own builders return.
    pub(crate) fn digest(
        &self,
        ctx: &Ctx,
        direct: &Direct,
        densities: &[&Matrix<f64>],
        want: Want,
    ) -> Result<Vec<(Matrix<f64>, Matrix<f64>)>> {
        let built = digest(ctx, direct, densities, want, self.screening.threshold)?;
        let largest = |m: &Matrix<f64>| m.max_abs();
        let (mut coulomb, mut exchange) = (0.0_f64, 0.0_f64);
        for c in &built.contractions {
            coulomb = coulomb.max(largest(&c.coulomb_bound));
            exchange = exchange.max(largest(&c.exchange_bound));
        }
        {
            let mut ledger = self.ledger.lock().unwrap_or_else(PoisonError::into_inner);
            ledger.builds += 1;
            ledger.counts.add(built.counts);
            ledger.last_coulomb_bound = coulomb;
            ledger.last_exchange_bound = exchange;
            ledger.total_coulomb_bound += coulomb;
            ledger.total_exchange_bound += exchange;
        }
        Ok(built
            .contractions
            .into_iter()
            .map(|c| (c.coulomb, c.exchange))
            .collect())
    }
}

/// Per density: the largest magnitude and the 1-norm of every ordered shell
/// block.
struct Blocks {
    /// `max |D_ab|`, `a ∈ i`, `b ∈ j`, at `i·ns + j`, over every density and
    /// both orientations of the block.
    largest: Vec<f64>,
    /// `Σ |D_ab|` per density, ordered block, at `i·ns + j`.
    norms: Vec<Vec<f64>>,
}

fn blocks(direct: &Direct, densities: &[Vec<f64>]) -> Blocks {
    let ns = direct.basis.shells.len();
    let n = direct.nbf;
    let sizes: Vec<usize> = direct
        .basis
        .shells
        .iter()
        .map(qemicore_basis::Shell::size)
        .collect();
    let mut ordered = vec![0.0_f64; ns * ns];
    let mut norms = Vec::with_capacity(densities.len());
    for density in densities {
        let mut norm = vec![0.0_f64; ns * ns];
        for i in 0..ns {
            for j in 0..ns {
                let (mut top, mut sum) = (0.0_f64, 0.0_f64);
                for a in 0..sizes[i] {
                    let row = (direct.offsets[i] + a) * n + direct.offsets[j];
                    for value in &density[row..row + sizes[j]] {
                        top = top.max(value.abs());
                        sum += value.abs();
                    }
                }
                ordered[i * ns + j] = ordered[i * ns + j].max(top);
                norm[i * ns + j] = sum;
            }
        }
        norms.push(norm);
    }
    let mut largest = vec![0.0_f64; ns * ns];
    for i in 0..ns {
        for j in 0..ns {
            largest[i * ns + j] = ordered[i * ns + j].max(ordered[j * ns + i]);
        }
    }
    Blocks { largest, norms }
}

/// The distinct shell tuples among a quartet's eight images, in the order
/// the digestion applies them.
fn distinct_images(quartet: [usize; 4]) -> ([[usize; 4]; 8], usize) {
    let mut tuples = [[0usize; 4]; 8];
    let mut count = 0;
    for image in IMAGES {
        let tuple = image.map(|slot| quartet[slot]);
        if !tuples[..count].contains(&tuple) {
            tuples[count] = tuple;
            count += 1;
        }
    }
    (tuples, count)
}

/// One task's output: the direct build's accumulators, the per-shell-pair
/// bound accumulators (`J` then `K` per density), and its counts.
struct Partial {
    matrices: Vec<Vec<f64>>,
    bounds: Vec<Vec<f64>>,
    counts: Counts,
}

/// Every canonical quartet under bra pair `(i, j)`, tested and accounted:
/// the counts and the bound of what is skipped go into `partial`, and each
/// quartet to digest is listed in `kept` — its ket's canonical pair index,
/// ascending, with the matrices it survives for — for the caller to evaluate
/// with its family ([`Direct::digest_family`]).
fn screen_pair(
    direct: &Direct,
    (i, j): (usize, usize),
    tables: &Blocks,
    want: Want,
    threshold: f64,
    partial: &mut Partial,
    kept: &mut Vec<(usize, Want)>,
) {
    kept.clear();
    let ns = direct.basis.shells.len();
    let qij = direct.bounds[i * ns + j];
    let big = &tables.largest;
    let mut ket = 0;
    for k in 0..=i {
        let l_max = if k == i { j } else { k };
        for l in 0..=l_max {
            let index = ket;
            ket += 1;
            partial.counts.quartets += 1;
            let q = qij * direct.bounds[k * ns + l];
            if q == 0.0 {
                // Every integral of the quartet is zero by the Schwarz
                // inequality: nothing to digest and nothing neglected.
                continue;
            }
            let coulomb = want.coulomb && q * big[k * ns + l].max(big[i * ns + j]) >= threshold;
            let exchange = want.exchange
                && q * big[j * ns + l]
                    .max(big[j * ns + k])
                    .max(big[i * ns + l])
                    .max(big[i * ns + k])
                    >= threshold;
            if coulomb || exchange {
                kept.push((index, Want { coulomb, exchange }));
                partial.counts.evaluated += 1;
                partial.counts.coulomb += u64::from(coulomb);
                partial.counts.exchange += u64::from(exchange);
            }
            let skipped_coulomb = want.coulomb && !coulomb;
            let skipped_exchange = want.exchange && !exchange;
            if skipped_coulomb || skipped_exchange {
                let (images, count) = distinct_images([i, j, k, l]);
                for (d, norms) in tables.norms.iter().enumerate() {
                    for &[p, q_shell, r, s] in &images[..count] {
                        if skipped_coulomb {
                            partial.bounds[2 * d][p * ns + q_shell] += q * norms[r * ns + s];
                        }
                        if skipped_exchange {
                            partial.bounds[2 * d + 1][p * ns + r] += q * norms[q_shell * ns + s];
                        }
                    }
                }
            }
        }
    }
}

/// The partials of one unit — the tasks at `unit` of `group`, all of one bra
/// family pair — each with its position: every member screened and
/// accounted on its own, then the kept quartets of all of them evaluated
/// together and digested into each member's matrices in canonical order.
#[allow(clippy::too_many_arguments)]
fn unit_partials(
    direct: &Direct,
    group: &[(usize, usize)],
    unit: &[usize],
    densities: &[Vec<f64>],
    tables: &Blocks,
    want: Want,
    threshold: f64,
    (lists, work): &mut (Vec<Vec<(usize, Want)>>, FamilyWork),
) -> Vec<(usize, Partial)> {
    let (n, ns, nd) = (direct.nbf, direct.basis.shells.len(), densities.len());
    let wanted = |slot: usize| {
        if slot.is_multiple_of(2) {
            want.coulomb
        } else {
            want.exchange
        }
    };
    let fresh = || Partial {
        matrices: (0..nd * 2)
            .map(|slot| {
                if wanted(slot) {
                    vec![0.0; n * n]
                } else {
                    Vec::new()
                }
            })
            .collect(),
        bounds: (0..nd * 2).map(|_| vec![0.0; ns * ns]).collect(),
        counts: Counts::default(),
    };
    #[cfg(test)]
    if direct.reference {
        return unit
            .iter()
            .map(|&position| {
                let mut partial = fresh();
                let mut scratch = Scratch::new(direct.max_shell, nd);
                bra_pair_reference(
                    direct,
                    group[position],
                    densities,
                    tables,
                    want,
                    threshold,
                    &mut partial,
                    &mut scratch,
                );
                (position, partial)
            })
            .collect();
    }
    if lists.len() < unit.len() {
        lists.resize_with(unit.len(), Vec::new);
    }
    let bras: Vec<(usize, usize)> = unit.iter().map(|&position| group[position]).collect();
    let mut partials: Vec<Partial> = Vec::with_capacity(unit.len());
    for (&pair, kept) in bras.iter().zip(lists.iter_mut()) {
        let mut partial = fresh();
        screen_pair(direct, pair, tables, want, threshold, &mut partial, kept);
        partials.push(partial);
    }
    let mut matrices: Vec<Vec<Vec<f64>>> = partials
        .iter_mut()
        .map(|partial| std::mem::take(&mut partial.matrices))
        .collect();
    direct.digest_family(&bras, &lists[..unit.len()], densities, &mut matrices, work);
    for (partial, matrices) in partials.iter_mut().zip(matrices) {
        partial.matrices = matrices;
    }
    unit.iter().copied().zip(partials).collect()
}

/// Every canonical quartet under bra pair `(i, j)`: tested, digested or
/// accounted, with one kernel call per digested quartet — the pass as it was
/// until 2026-11-16, kept as the reference the batched pass is held to.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn bra_pair_reference(
    direct: &Direct,
    (i, j): (usize, usize),
    densities: &[Vec<f64>],
    tables: &Blocks,
    want: Want,
    threshold: f64,
    partial: &mut Partial,
    scratch: &mut Scratch,
) {
    let ns = direct.basis.shells.len();
    let shells = &direct.basis.shells;
    let qij = direct.bounds[i * ns + j];
    let big = &tables.largest;
    for k in 0..=i {
        let l_max = if k == i { j } else { k };
        for l in 0..=l_max {
            partial.counts.quartets += 1;
            let q = qij * direct.bounds[k * ns + l];
            if q == 0.0 {
                // Every integral of the quartet is zero by the Schwarz
                // inequality: nothing to digest and nothing neglected.
                continue;
            }
            let coulomb = want.coulomb && q * big[k * ns + l].max(big[i * ns + j]) >= threshold;
            let exchange = want.exchange
                && q * big[j * ns + l]
                    .max(big[j * ns + k])
                    .max(big[i * ns + l])
                    .max(big[i * ns + k])
                    >= threshold;
            if coulomb || exchange {
                let block = eri_block(&shells[i], &shells[j], &shells[k], &shells[l]);
                direct.digest_block(
                    &block,
                    [i, j, k, l],
                    densities,
                    Want { coulomb, exchange },
                    &mut partial.matrices,
                    scratch,
                );
                partial.counts.evaluated += 1;
                partial.counts.coulomb += u64::from(coulomb);
                partial.counts.exchange += u64::from(exchange);
            }
            let skipped_coulomb = want.coulomb && !coulomb;
            let skipped_exchange = want.exchange && !exchange;
            if skipped_coulomb || skipped_exchange {
                let (images, count) = distinct_images([i, j, k, l]);
                for (d, norms) in tables.norms.iter().enumerate() {
                    for &[p, q_shell, r, s] in &images[..count] {
                        if skipped_coulomb {
                            partial.bounds[2 * d][p * ns + q_shell] += q * norms[r * ns + s];
                        }
                        if skipped_exchange {
                            partial.bounds[2 * d + 1][p * ns + r] += q * norms[q_shell * ns + s];
                        }
                    }
                }
            }
        }
    }
}

/// The screened pass: the direct build's schedule with the density-weighted
/// test in place of the global one, and the bound accumulated beside it.
fn digest(
    ctx: &Ctx,
    direct: &Direct,
    densities: &[&Matrix<f64>],
    want: Want,
    threshold: f64,
) -> Result<Screened> {
    let n = direct.nbf;
    let ns = direct.basis.shells.len();
    validate(n, densities)?;
    ctx.check_cancelled()?;
    let nd = densities.len();
    let flat: Vec<Vec<f64>> = densities.iter().map(|&d| row_major(d)).collect();
    let tables = blocks(direct, &flat);

    let per_task = nd * 2 * (n * n + ns * ns);
    let bytes = (GROUP.min(ns * (ns + 1) / 2) * per_task * size_of::<f64>()) as u64;
    if bytes >= MemoryBudget::THRESHOLD {
        ctx.memory().check(bytes)?;
    }

    // The direct build's task order, so that with nothing skipped the
    // additions are the same additions in the same order.
    let sizes: Vec<usize> = direct
        .basis
        .shells
        .iter()
        .map(qemicore_basis::Shell::size)
        .collect();
    let mut tasks: Vec<(usize, usize)> =
        (0..ns).flat_map(|i| (0..=i).map(move |j| (i, j))).collect();
    tasks.sort_by_key(|&(i, j)| std::cmp::Reverse((i + 1) * (i + 2) / 2 * sizes[i] * sizes[j]));

    let wanted = |slot: usize| {
        if slot.is_multiple_of(2) {
            want.coulomb
        } else {
            want.exchange
        }
    };
    let mut matrices: Vec<Vec<f64>> = (0..nd * 2).map(|_| vec![0.0; n * n]).collect();
    let mut bounds: Vec<Vec<f64>> = (0..nd * 2).map(|_| vec![0.0; ns * ns]).collect();
    let mut counts = Counts::default();
    for group in tasks.chunks(GROUP) {
        // The group's tasks bundled by bra family pair, each bundle one
        // unit of work; a task's partial is what it would be alone.
        let units = direct.units(group);
        let done: Vec<Vec<(usize, Partial)>> = units
            .par_iter()
            .map_init(
                || (Vec::new(), FamilyWork::new(direct.max_shell, nd)),
                |workspace, unit| {
                    ctx.check_cancelled()?;
                    Ok(unit_partials(
                        direct, group, unit, &flat, &tables, want, threshold, workspace,
                    ))
                },
            )
            .collect::<Result<Vec<_>>>()?;
        let mut slots: Vec<Option<Partial>> = (0..group.len()).map(|_| None).collect();
        for (position, partial) in done.into_iter().flatten() {
            slots[position] = Some(partial);
        }
        let partials: Vec<Partial> = slots.into_iter().flatten().collect();
        // Folded in group order, which the task list fixes.
        for partial in &partials {
            for slot in 0..nd * 2 {
                if wanted(slot) {
                    for (o, v) in matrices[slot].iter_mut().zip(&partial.matrices[slot]) {
                        *o += v;
                    }
                }
                for (o, v) in bounds[slot].iter_mut().zip(&partial.bounds[slot]) {
                    *o += v;
                }
            }
            counts.add(partial.counts);
        }
    }

    Ok(Screened {
        contractions: assemble(n, &sizes, &matrices, &bounds),
        counts,
    })
}

fn validate(n: usize, densities: &[&Matrix<f64>]) -> Result<()> {
    if densities.is_empty() {
        return Err(QError::InvalidInput {
            field: "integrals.screening.density".into(),
            message: "at least one density is required".into(),
        });
    }
    for density in densities {
        if density.rows() != n || density.cols() != n {
            return Err(QError::Numeric {
                operation: "screening::digest".into(),
                message: format!(
                    "the density is {}×{} but the basis has {n} functions",
                    density.rows(),
                    density.cols()
                ),
            });
        }
        if !density.all_finite() {
            return Err(QError::InvalidInput {
                field: "integrals.screening.density".into(),
                message: "the density has a non-finite entry".into(),
            });
        }
    }
    Ok(())
}

/// Row-major accumulators into matrices, and each shell pair's bound laid
/// over its functions.
fn assemble(
    n: usize,
    sizes: &[usize],
    matrices: &[Vec<f64>],
    bounds: &[Vec<f64>],
) -> Vec<Contraction> {
    let ns = sizes.len();
    let shell_of: Vec<usize> = sizes
        .iter()
        .enumerate()
        .flat_map(|(shell, &size)| std::iter::repeat_n(shell, size))
        .collect();
    let spread = |table: &[f64]| {
        let mut out = Matrix::zeros(n, n);
        for a in 0..n {
            for b in 0..n {
                out.set(a, b, table[shell_of[a] * ns + shell_of[b]]);
            }
        }
        out
    };
    (0..matrices.len() / 2)
        .map(|d| Contraction {
            coulomb: from_row_major(&matrices[2 * d], n),
            exchange: from_row_major(&matrices[2 * d + 1], n),
            coulomb_bound: spread(&bounds[2 * d]),
            exchange_bound: spread(&bounds[2 * d + 1]),
        })
        .collect()
}

/// One direct build with density-weighted Schwarz screening, and the bound on
/// what it neglected.
///
/// `direct` supplies the basis and the Schwarz factors; its own threshold is
/// not consulted. Nothing is assumed about the densities' symmetry.
///
/// # Errors
/// Refuses a threshold that is not finite and positive, no densities, a
/// density of the wrong shape ([`QError::Numeric`], as the direct build
/// reports it) or with a non-finite entry, accumulators over the memory
/// budget, and cancellation.
pub fn run(
    ctx: &Ctx,
    direct: &Direct,
    densities: &[&Matrix<f64>],
    build: Build,
    screening: DensityScreening,
) -> Result<Screened> {
    let screening = screening.validated()?;
    digest(ctx, direct, densities, build.want(), screening.threshold)
}
