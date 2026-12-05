//! Integral-direct Coulomb and exchange builds.
//!
//! No two-electron integral is stored. Every Fock build re-evaluates the shell
//! quartets that survive screening and digests each block into `J` and `K` on
//! the spot. The price is the kernel's work once per build instead of once per
//! calculation; the reward is `O(n²)` memory whatever the basis size. Past the
//! dense array's ceiling this is the exact path, and the reference the fitted
//! path is measured against there.
//!
//! # Digestion
//!
//! A canonical shell quartet `(ij|kl)` comes as a block over every function
//! quartet inside it. The eight index symmetries of the integral are applied
//! as shell-slot permutations, deduplicated at the shell level — coincident
//! shells make some images the same tuple, and within a shell pair the block
//! already holds both function orders. For each surviving image `(pq|rs)`:
//!
//! ```text
//! J_pq += (pq|rs) · D_rs        K_pr += (pq|rs) · D_qs
//! ```
//!
//! Nothing about `D` is assumed — no symmetry at all — so one routine serves
//! every builder: the SCF's symmetric densities, the Newton step's indefinite
//! ones, and the stability Hessians' antisymmetric and general ones. Several
//! densities are digested in one pass, which is what an unrestricted build
//! wants.
//!
//! # Screening
//!
//! A canonical quartet `(ij|kl)` is skipped when
//!
//! ```text
//! Q_ij · Q_kl · D_max < τ
//! ```
//!
//! with `Q_ij = √max|(ab|ab)|` the shell-pair Schwarz factor, `D_max` the
//! largest element magnitude of any density of the pass, and `τ` the handle's
//! threshold. By Cauchy–Schwarz every integral of
//! the quartet is at most `Q_ij Q_kl` in magnitude, so each element a skipped
//! quartet would have added to `J` or `K` — one integral times one density
//! element — is below `τ`. The Schwarz bounds are computed once, when the
//! [`Direct`] handle is built; the density factor is what makes the build
//! cheaper as the density gets sparser.
//!
//! A whole bra pair `(i, j)` is skipped before its quartets are walked when
//!
//! ```text
//! Q_ij · max_{(k,l) ≤ (i,j)} Q_kl · D_max < τ
//! ```
//!
//! with the maximum over the canonical kets the pair meets — every shell pair
//! at or before `(i, j)` in canonical order, so a prefix maximum stored with
//! the bounds. That is an upper bound on every quartet test under the pair,
//! and by monotone rounding of the products it holds in floating point too:
//! the early exit skips exactly the quartets the quartet test would, and the
//! result is the quartet test's bit for bit. Until 2026-10-14 the early exit
//! was `Q_ij · D_max < τ`, without the ket factor; tight core shells have
//! `Q_kl > 1`, so it dropped quartets whose bound was up to `max Q_kl` times
//! the threshold.
//!
//! # The ket walk
//!
//! A bra pair that passes the early exit does not test its kets one by one
//! in canonical order. That walk, the loop until 2026-10-14, tests every ket
//! at or before the bra whatever the screening keeps: `O(P)` per surviving
//! bra for `P` shell pairs, so on a chain of `N` separated molecules, where
//! the surviving bras grow as `N` and `P` as `N²`, the visits grew as `N³`
//! while the quartets kept grew as `N²` (`O(P²)`, the fourth power, before
//! the bra exit). The handle stores every
//! shell pair sorted by `Q_kl`, largest first, ties by canonical index, and
//! the bra walks that list until the first ket that fails the test. The test
//! `fl(fl(Q_ij · Q_kl) · D_max) < τ` is monotone in `Q_kl` for nonnegative
//! `Q_ij` and `D_max` — rounding to nearest is monotone, so a larger factor
//! never rounds to a smaller product — and the kets that pass are a prefix
//! of the sorted list: the first failure ends the walk and nothing past it
//! is visited. The prefix also holds kets later than the bra in canonical
//! order, which belong to other bras and are passed over; summed over all
//! bras the visits are at most twice the quartets evaluated plus one failure
//! per bra, so the loop scales with the significant quartets, not with all
//! of them.
//!
//! The kets found are sorted back into canonical order before any is
//! evaluated. The quartets evaluated are the quartet test's, the same set,
//! and each is digested in the same order into the same accumulators as the
//! canonical walk would: the matrices are the canonical walk's bit for bit,
//! not merely within rounding. The canonical walk is kept for the one case
//! the monotonicity argument does not cover — a negative density scale
//! handed to the response contraction — and as the reference the tests hold
//! the sorted walk to.
//!
//! The quartet estimate is the Schwarz screening of M. Häser and R. Ahlrichs,
//! "Improvements on the direct SCF method", J. Comput. Chem. 10, 104 (1989).
//!
//! That is the default and it reports nothing about what it skipped.
//! [`Direct::with_density_screening`] selects the density-weighted estimates
//! of [`crate::screening`] instead — per quartet, separately for `J` and `K`
//! — with a rigorous bound on what each build neglected.
//!
//! # The kernel
//!
//! Until 2026-11-16 every kept quartet was one call of the shell-quartet
//! kernel, which rebuilt both shell pairs' Hermite tables and allocated its
//! intermediates and its block each time. On alanine dipeptide in cc-pVDZ
//! (200 functions) that was 91% of a build: 64 s of 71 on one thread, against
//! 13 s for the whole stored array.
//!
//! The handle now holds the **shell-pair list** the stored array plans per
//! call: the basis's shell families — consecutive shells that share a centre,
//! an angular momentum and an exponent list, as a generally contracted set is
//! stored — and, per pair of families, the primitive pairs that survive the
//! kernel's cutoff with their Hermite tables. It is built once, beside the
//! Schwarz bounds, and read by every build; a pair too far apart for any
//! primitive pair to survive holds nothing.
//!
//! The tasks of a group are bundled by bra family pair into **units**. A
//! unit takes its bras' kept kets one leading ket family at a time, bundles
//! them by the second ket shell's family, and evaluates each bundle with one
//! call of the family kernel the stored array uses: one Boys ladder and one
//! Hermite table per primitive quartet, shared by every member quartet that
//! uses it. The intermediates, the blocks and the lists live in a workspace
//! of the worker's, reused from unit to unit; nothing is allocated per
//! quartet. Each bra then digests its blocks in the canonical order of its
//! kets.
//!
//! None of that reaches a number. A block of the family kernel is the
//! shell-quartet kernel's on its own quartet, operation for operation
//! (`family`); the quartets kept are the ones the walk above finds; and every
//! task's accumulators receive the same quartets in the same order, whatever
//! else its unit holds. The matrices are the quartet-at-a-time build's bit
//! for bit, which the tests hold against that build, kept under `cfg(test)`.
//!
//! What a unit shares stops at its group: the members of a family pair that
//! differ in their first shell lie far apart in the fold order, so they land
//! in different groups and are evaluated apart. On alanine dipeptide that
//! leaves 148M primitive quartets where evaluating whole family pairs
//! together would need 119M (and one shell quartet at a time, 760M).
//! Closing it means holding accumulators across groups, which the memory
//! bound below does not allow.
//!
//! # Determinism
//!
//! Tasks own bra shell pairs: the task for `(i, j)` walks the quartets
//! `(ij|kl)` in canonical order into accumulators of its own, and the
//! accumulators are summed afterwards in an order fixed by the basis alone —
//! tasks sorted heaviest-first by a cost estimate, in groups of [`GROUP`] so
//! that at most that many accumulator sets exist at once. Whole leading shells
//! were the first partition and left the pool idle for a third of the build:
//! the heaviest shell's quartets are a tenth of the work, and one thread had
//! them all. Every addition happens in an order the task list determines, so
//! the result is bitwise independent of the thread count.
//!
//! A task whose bra pair keeps no quartet allocates and folds nothing. Its
//! accumulators would be `+0.0` throughout, and adding `+0.0` changes no sum
//! here: every sum starts at `+0.0` and grows by addition, and an addition
//! gives `−0.0` only from two `−0.0` operands, so no sum is ever `−0.0` and
//! `x + 0.0` is `x` bit for bit. Skipping those folds removes the last cost
//! that grew with every shell pair times `n²` whether screened or not.
//!
//! # Memory
//!
//! A handle holds the Schwarz bounds, the sorted ket list and the shell-pair
//! list ([`Direct::held_bytes`]; 6.9 MB for alanine dipeptide in cc-pVDZ, of
//! which the shell-pair list is 6.6 MB). A build holds a row-major copy of
//! each density, its accumulators, at most [`GROUP`] task accumulator sets,
//! and one workspace per thread ([`Direct::build_bytes`], which prices the
//! workspaces at an upper bound). [`crate::MdEngine::direct_execution_bytes`]
//! quotes both from the basis alone, before a handle exists.
//!
//! A build's own admission check is what it was: the group of accumulator
//! sets, checked against the budget when it reaches the budget's threshold.
//! The workspaces are not in it — the per-task scratch they replace never
//! was — and neither is the handle; a caller that wants them admitted prices
//! the route with the quotes above.

use std::sync::Arc;

use rayon::prelude::*;

use qemicore_basis::BasisSet;
use qemicore_common::ctx::{Ctx, MemoryBudget};
use qemicore_common::{QError, Result};
use qemicore_tensor::dense::Matrix;

#[cfg(test)]
use crate::backend::native::eri_block_with;
use crate::backend::native::{
    Interaction, MdEngine, QuartetScratch, ShellPairs, schwarz_bounds_with,
};
use crate::engine::Screening;

pub mod tasks;

/// Shell-pair tasks digested concurrently before their accumulators are folded
/// in. Bounds the transient at `GROUP · densities · 2 · n²` doubles, and sets
/// how well a group fills the pool: sixty-four tasks of similar cost keep a
/// dozen threads busy to the last round without the group's accumulators
/// outgrowing the density matrices they feed by more than that factor.
pub const GROUP: usize = 64;

/// The eight shell-slot images of a quartet `(01|23)`.
pub(crate) const IMAGES: [[usize; 4]; 8] = [
    [0, 1, 2, 3],
    [1, 0, 2, 3],
    [0, 1, 3, 2],
    [1, 0, 3, 2],
    [2, 3, 0, 1],
    [3, 2, 0, 1],
    [2, 3, 1, 0],
    [3, 2, 1, 0],
];

/// A basis prepared for integral-direct builds: the shells, their offsets, and
/// the Schwarz bounds the screening reads.
#[derive(Debug, Clone)]
pub struct Direct {
    pub(crate) basis: BasisSet,
    threshold: f64,
    /// `ns × ns` Schwarz bounds `√(ij|ij)`, symmetric.
    pub(crate) bounds: Vec<f64>,
    /// For the bra pair at canonical index `i(i+1)/2 + j`, the largest
    /// Schwarz factor of any ket it meets — every pair at or before it in
    /// canonical order — which the bra-pair early exit multiplies in.
    ket_bounds: Vec<f64>,
    /// The canonical shell pairs `(k, l)`, `l ≤ k`, at index `k(k+1)/2 + l`.
    pairs: Vec<(usize, usize)>,
    /// Every canonical shell pair as `(Q_kl, canonical index)`, largest
    /// factor first, ties by index: the list the ket walk reads.
    ket_order: Vec<(f64, usize)>,
    /// How bra pairs find their kets.
    walk: Walk,
    pub(crate) offsets: Vec<usize>,
    pub(crate) nbf: usize,
    /// Largest shell size, which sizes the digestion scratch.
    pub(crate) max_shell: usize,
    /// Density-weighted screening with an accumulated bound, when selected
    /// ([`crate::screening`]). `None` is the build described above.
    weighted: Option<crate::screening::Recorded>,
    /// The operator the quartets are evaluated over: the Coulomb operator
    /// unless the handle came from `crate::range_separated`.
    interaction: Interaction,
    /// The shell-pair list: every family pair's primitive pairs and Hermite
    /// tables, built once here and read by every build. Clones share it.
    pair_data: Arc<ShellPairs>,
    /// What one worker's kernel scratch and block buffer can occupy, priced
    /// when the handle is built ([`Self::build_bytes`]).
    worker_bytes: u64,
    /// The most member shell pairs any family pair has: how many tasks one
    /// unit can hold.
    max_members: usize,
    /// Evaluate one quartet per kernel call, as every build did until
    /// 2026-11-16: the reference the tests hold the batched evaluation to,
    /// bit for bit.
    #[cfg(test)]
    pub(crate) reference: bool,
}

/// How a bra pair finds the kets whose quartets pass the Schwarz test.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Walk {
    /// Down the kets sorted by Schwarz factor, ending at the first failure.
    Sorted,
    /// Every ket in canonical order.
    Canonical,
}

/// Which matrices a pass accumulates.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Want {
    pub(crate) coulomb: bool,
    pub(crate) exchange: bool,
}

impl Direct {
    /// Prepare a basis: one pass over the shell pairs for the Schwarz bounds.
    ///
    /// # Errors
    /// Propagates cancellation.
    pub fn new(ctx: &Ctx, basis: &BasisSet, screening: Screening) -> Result<Self> {
        Self::with_interaction(ctx, basis, screening, Interaction::Coulomb)
    }

    /// [`Self::new`] over any operator of [`Interaction`]: the Schwarz bounds
    /// are the operator's own, and every build evaluates its quartets over it.
    pub(crate) fn with_interaction(
        ctx: &Ctx,
        basis: &BasisSet,
        screening: Screening,
        interaction: Interaction,
    ) -> Result<Self> {
        let ns = basis.shells.len();
        let bounds = schwarz_bounds_with(ctx, basis, ns, interaction)?;
        let ket_bounds = ket_bounds(&bounds, ns);
        let pairs: Vec<(usize, usize)> =
            (0..ns).flat_map(|k| (0..=k).map(move |l| (k, l))).collect();
        let ket_order = ket_order(&bounds, ns, &pairs);
        let pair_data = Arc::new(ShellPairs::new(ctx, basis)?);
        // A quote, not an allocation: a figure too large to state saturates
        // instead of refusing a handle that was never refused for it.
        let worker_bytes = MdEngine::direct_worker_bytes(ctx, basis).unwrap_or(u64::MAX);
        ctx.check_cancelled()?;
        Ok(Self {
            basis: basis.clone(),
            threshold: screening.threshold,
            bounds,
            ket_bounds,
            pairs,
            ket_order,
            walk: Walk::Sorted,
            offsets: basis.shell_offsets(),
            nbf: basis.n_functions(),
            max_shell: basis
                .shells
                .iter()
                .map(qemicore_basis::Shell::size)
                .max()
                .unwrap_or(1),
            weighted: None,
            interaction,
            max_members: pair_data.max_members(),
            pair_data,
            worker_bytes,
            #[cfg(test)]
            reference: false,
        })
    }

    /// Select density-weighted Schwarz screening for every build through
    /// this handle, at `screening`'s threshold, with the bound on what each
    /// build neglects recorded in a ledger ([`Self::screening_ledger`]).
    ///
    /// The handle's own threshold no longer decides anything: the selected
    /// screening replaces the default estimate, it does not stack on it. The
    /// response contraction that holds a reference's screening decisions
    /// fixed is not affected.
    ///
    /// # Errors
    /// Refuses a threshold that is not finite and positive, and a handle over
    /// an attenuated operator: the recorded screening evaluates Coulomb
    /// quartets.
    pub fn with_density_screening(
        mut self,
        screening: crate::screening::DensityScreening,
    ) -> Result<Self> {
        if self.interaction != Interaction::Coulomb {
            return Err(QError::Unsupported {
                what: "density-weighted screening with a recorded bound for a range-separated \
                       two-electron operator"
                    .into(),
                hint: Some(
                    "the recorded screening digests Coulomb quartets; an attenuated handle \
                     screens with its own Schwarz bounds and the largest density element"
                        .into(),
                ),
            });
        }
        self.weighted = Some(crate::screening::Recorded::new(screening)?);
        Ok(self)
    }

    /// Select the kernel every build through this handle evaluates its
    /// quartets with. [`crate::EriKernel::Scalar`] is the handle as it was
    /// built, and every matrix it returns keeps its bits. With
    /// [`crate::EriKernel::Matrix`] the held shell-pair list gains each
    /// pair's matrix form ([`Self::held_bytes`] counts it) and the blocks
    /// come from the matrix-form kernel: the same integrals to rounding,
    /// screened by the same bounds, digested in the same order, and still
    /// the same bits at any thread count.
    ///
    /// # Errors
    /// Refuses the matrix-form kernel on a handle over an attenuated
    /// operator, which it does not evaluate; propagates cancellation.
    pub fn with_kernel(mut self, ctx: &Ctx, kernel: crate::EriKernel) -> Result<Self> {
        if kernel == crate::EriKernel::Scalar {
            return Ok(self);
        }
        if self.interaction != Interaction::Coulomb {
            return Err(QError::Unsupported {
                what: "the matrix-form integral kernel for a range-separated two-electron \
                       operator"
                    .into(),
                hint: Some(
                    "the matrix-form kernel evaluates Coulomb integrals; an attenuated handle \
                     keeps the default kernel"
                        .into(),
                ),
            });
        }
        let pairs = ShellPairs::new(ctx, &self.basis)?.with_matrix_form(ctx, &self.basis)?;
        self.pair_data = Arc::new(pairs);
        Ok(self)
    }

    /// What the builds through this handle have neglected so far, when
    /// density-weighted screening is selected. Clones of a handle share one
    /// ledger.
    #[must_use]
    pub fn screening_ledger(&self) -> Option<crate::screening::Ledger> {
        self.weighted
            .as_ref()
            .map(crate::screening::Recorded::ledger)
    }

    /// Basis-function count.
    #[must_use]
    pub fn nbf(&self) -> usize {
        self.nbf
    }

    /// The screening threshold the builds apply.
    #[must_use]
    pub fn threshold(&self) -> f64 {
        self.threshold
    }

    /// `J` and `K` of one density.
    ///
    /// # Errors
    /// Returns [`QError::Numeric`] on a shape mismatch, and propagates
    /// allocation and cancellation failures.
    pub fn coulomb_exchange(
        &self,
        ctx: &Ctx,
        density: &Matrix<f64>,
    ) -> Result<(Matrix<f64>, Matrix<f64>)> {
        let mut out = self.digest(
            ctx,
            &[density],
            Want {
                coulomb: true,
                exchange: true,
            },
        )?;
        one(out.pop())
    }

    /// `J` alone, of one density.
    ///
    /// # Errors
    /// As [`Self::coulomb_exchange`].
    pub fn coulomb(&self, ctx: &Ctx, density: &Matrix<f64>) -> Result<Matrix<f64>> {
        let mut out = self.digest(
            ctx,
            &[density],
            Want {
                coulomb: true,
                exchange: false,
            },
        )?;
        Ok(one(out.pop())?.0)
    }

    /// `K` alone, of one density of any symmetry.
    ///
    /// # Errors
    /// As [`Self::coulomb_exchange`].
    pub fn exchange(&self, ctx: &Ctx, density: &Matrix<f64>) -> Result<Matrix<f64>> {
        let mut out = self.digest(
            ctx,
            &[density],
            Want {
                coulomb: false,
                exchange: true,
            },
        )?;
        Ok(one(out.pop())?.1)
    }

    /// `J` and `K` of two densities in one pass, as `(J_a, K_a, J_b, K_b)`.
    ///
    /// # Errors
    /// As [`Self::coulomb_exchange`].
    #[allow(clippy::type_complexity)]
    pub fn coulomb_exchange_pair(
        &self,
        ctx: &Ctx,
        density_a: &Matrix<f64>,
        density_b: &Matrix<f64>,
    ) -> Result<(Matrix<f64>, Matrix<f64>, Matrix<f64>, Matrix<f64>)> {
        let mut out = self.digest(
            ctx,
            &[density_a, density_b],
            Want {
                coulomb: true,
                exchange: true,
            },
        )?;
        let (jb, kb) = one(out.pop())?;
        let (ja, ka) = one(out.pop())?;
        Ok((ja, ka, jb, kb))
    }

    /// One pass over the surviving quartets for every density at once.
    fn digest(
        &self,
        ctx: &Ctx,
        densities: &[&Matrix<f64>],
        want: Want,
    ) -> Result<Vec<(Matrix<f64>, Matrix<f64>)>> {
        if let Some(recorded) = &self.weighted {
            return recorded.digest(ctx, self, densities, want);
        }
        self.digest_with_scale(ctx, densities, want, None)
    }

    /// Density derivative with the reference screening decisions held fixed.
    pub(crate) fn response(
        &self,
        ctx: &Ctx,
        densities: &[&Matrix<f64>],
        density_scale: f64,
        coulomb: bool,
        exchange: bool,
    ) -> Result<Vec<(Matrix<f64>, Matrix<f64>)>> {
        self.digest_with_scale(
            ctx,
            densities,
            Want { coulomb, exchange },
            Some(density_scale),
        )
    }

    fn digest_with_scale(
        &self,
        ctx: &Ctx,
        densities: &[&Matrix<f64>],
        want: Want,
        density_scale: Option<f64>,
    ) -> Result<Vec<(Matrix<f64>, Matrix<f64>)>> {
        let n = self.nbf;
        let ns = self.basis.shells.len();
        self.check_shapes(densities)?;
        ctx.check_cancelled()?;
        let nd = densities.len();
        let flat: Vec<Vec<f64>> = densities.iter().map(|&d| row_major(d)).collect();
        // Density screening against the largest element of any density.
        let dmax = density_scale.unwrap_or_else(|| density_bound(&flat));
        let threshold = self.threshold;

        // The transient: one accumulator set per task of a group. The
        // workers' scratch is not in this check, as the per-task scratch it
        // replaces never was; `build_bytes` quotes both.
        let per_task = nd * 2 * n * n;
        let size = group_size(nd);
        let bytes = (size.min(ns * (ns + 1) / 2) * per_task * size_of::<f64>()) as u64;
        if bytes >= MemoryBudget::THRESHOLD {
            ctx.memory().check(bytes)?;
        }

        let tasks = self.bra_tasks();
        // `J` and `K` of density `d` at slots `2d` and `2d + 1`, the layout of
        // a task's accumulators.
        let mut out: Vec<Vec<f64>> = (0..2 * nd).map(|_| vec![0.0; n * n]).collect();
        for group in tasks.chunks(size) {
            let partials = self.partials(ctx, group, &flat, want, dmax, threshold)?;
            // Folded in task order, which the task list fixes and the group
            // size does not change; a task that kept no quartet has nothing
            // to fold (module docs). Each matrix takes its tasks in that
            // order on whichever thread has it, so the sum is the serial
            // fold's bit for bit.
            fold_group(&mut out, &partials, want);
        }
        Ok(out
            .chunks(2)
            .map(|jk| (from_row_major(&jk[0], n), from_row_major(&jk[1], n)))
            .collect())
    }

    /// Refuse a density whose shape is not the basis's.
    fn check_shapes(&self, densities: &[&Matrix<f64>]) -> Result<()> {
        let n = self.nbf;
        for density in densities {
            if density.rows() != n || density.cols() != n {
                return Err(QError::Numeric {
                    operation: "direct::digest".into(),
                    message: format!(
                        "the density is {}×{} but the basis has {n} functions",
                        density.rows(),
                        density.cols()
                    ),
                });
            }
        }
        Ok(())
    }

    /// Bra shell pairs in the order their accumulators are folded: heaviest
    /// first. The quartets under `(i, j)` number about `(i+1)(i+2)/2`, each
    /// block scaling with the pair's own size, so that product is the cost
    /// estimate; a stable sort keeps ties in canonical order, and the list —
    /// with the grouping and the fold that follow it — is a pure function of
    /// the basis.
    fn bra_tasks(&self) -> Vec<(usize, usize)> {
        let ns = self.basis.shells.len();
        let sizes: Vec<usize> = self
            .basis
            .shells
            .iter()
            .map(qemicore_basis::Shell::size)
            .collect();
        let mut tasks: Vec<(usize, usize)> =
            (0..ns).flat_map(|i| (0..=i).map(move |j| (i, j))).collect();
        tasks.sort_by_key(|&(i, j)| std::cmp::Reverse((i + 1) * (i + 2) / 2 * sizes[i] * sizes[j]));
        tasks
    }

    /// The kets of bra pair `(i, j)` whose quartets pass the Schwarz test,
    /// as canonical pair indices in ascending order — the order they are
    /// digested in — and the number of kets tested to find them.
    ///
    /// The early exit multiplies in the largest ket Schwarz factor the pair
    /// meets, so it skips the pair only when every quartet test under it
    /// would fail: `Q_ij · Q_kl ≤ Q_ij · max Q_kl` for each ket, and the
    /// rounded products keep that order. Past it, the sorted walk ends at the
    /// first ket that fails (module docs); the canonical walk tests them all.
    fn kets(
        &self,
        (i, j): (usize, usize),
        dmax: f64,
        threshold: f64,
        kept: &mut Vec<usize>,
    ) -> usize {
        kept.clear();
        let ns = self.basis.shells.len();
        let bij = self.bounds[i * ns + j];
        let bra = i * (i + 1) / 2 + j;
        let ket_max = self.ket_bounds[bra];
        if bij * ket_max * dmax < threshold {
            return 0;
        }
        // The test is monotone in the ket factor only for a nonnegative
        // scale; the Schwarz factors are square roots and never negative.
        if self.walk == Walk::Canonical || bij < 0.0 || dmax < 0.0 {
            for (c, &(k, l)) in self.pairs[..=bra].iter().enumerate() {
                if bij * self.bounds[k * ns + l] * dmax < threshold {
                    continue;
                }
                kept.push(c);
            }
            return bra + 1;
        }
        let mut visited = 0;
        for &(qkl, c) in &self.ket_order {
            visited += 1;
            if bij * qkl * dmax < threshold {
                break;
            }
            if c <= bra {
                kept.push(c);
            }
        }
        kept.sort_unstable();
        visited
    }

    /// An upper bound on the scratch of a build over `densities` densities on
    /// the current rayon pool: per worker the kernel's intermediates and the
    /// blocks of one bra family pair against one ket family — both priced for
    /// the largest family pairs of the basis, as the stored array prices its
    /// kernel — the digestion sub-blocks, and the kept-ket lists of a family
    /// pair's member tasks with every ket kept.
    fn scratch_bytes(&self, densities: usize) -> u64 {
        let ns = self.basis.shells.len();
        let square = self.max_shell * self.max_shell;
        let digest = 4 * densities * 8 * square * size_of::<f64>();
        // A unit's kept lists, and the list a ket walk fills.
        let lists = (ns * (ns + 1) / 2)
            * (self.max_members * size_of::<(usize, Want)>() + size_of::<usize>());
        (rayon::current_num_threads() as u64)
            .saturating_mul(self.worker_bytes.saturating_add((digest + lists) as u64))
    }

    /// Logical bytes one build over `densities` densities holds beyond the
    /// densities it is handed, on the current rayon pool: the row-major
    /// copies of the densities, the build's accumulators and the matrices
    /// returned from them, a group of task accumulators, and the workers'
    /// scratch. The handle's own data is [`Self::held_bytes`].
    #[must_use]
    pub fn build_bytes(&self, densities: usize) -> u64 {
        let n = self.nbf as u64;
        let matrix = n.saturating_mul(n).saturating_mul(size_of::<f64>() as u64);
        let ns = self.basis.shells.len();
        let group = group_size(densities).min(ns * (ns + 1) / 2) as u64;
        let nd = densities as u64;
        // One copy of each density, two accumulators and two returned
        // matrices per density, and two accumulators per task of a group.
        matrix
            .saturating_mul(nd.saturating_mul(5 + 2 * group))
            .saturating_add(self.scratch_bytes(densities))
    }

    /// Logical bytes the handle holds for as long as it lives: the Schwarz
    /// bounds, the sorted ket list and the shell-pair list. Clones share the
    /// shell-pair list and repeat the rest.
    #[must_use]
    pub fn held_bytes(&self) -> u64 {
        let tables = self.bounds.len() * size_of::<f64>()
            + self.ket_bounds.len() * size_of::<f64>()
            + self.pairs.len() * size_of::<(usize, usize)>()
            + self.ket_order.len() * size_of::<(f64, usize)>()
            + self.offsets.len() * size_of::<usize>();
        (tables as u64).saturating_add(self.pair_data.bytes())
    }

    /// Zeroed accumulators for one task: `J` and `K` of density `d` at slots
    /// `2d` and `2d + 1`, a slot that is not wanted empty.
    fn accumulators(&self, densities: usize, want: Want) -> Vec<Vec<f64>> {
        let n = self.nbf;
        (0..densities * 2)
            .map(|slot| {
                let wanted = if slot % 2 == 0 {
                    want.coulomb
                } else {
                    want.exchange
                };
                if wanted { vec![0.0; n * n] } else { Vec::new() }
            })
            .collect()
    }

    /// Positions in `tasks` bundled by bra family pair, bundles in order of
    /// their family pair and positions ascending inside each: the units a
    /// run of tasks is evaluated in. Members of one family pair share their
    /// primitive pairs, so a unit evaluates each family quartet once for all
    /// of them. A pure function of the task run.
    pub(crate) fn units(&self, tasks: &[(usize, usize)]) -> Vec<Vec<usize>> {
        let data = &*self.pair_data;
        let mut keyed: Vec<(usize, usize)> = tasks
            .iter()
            .enumerate()
            .map(|(position, &(i, j))| {
                (
                    ShellPairs::pair_index(data.family_of(i), data.family_of(j)),
                    position,
                )
            })
            .collect();
        keyed.sort_unstable();
        keyed
            .chunk_by(|a, b| a.0 == b.0)
            .map(|unit| unit.iter().map(|&(_, position)| position).collect())
            .collect()
    }

    /// The accumulators of `tasks`, one per task and in their order: each
    /// task's surviving canonical quartets digested in canonical order into
    /// accumulators of its own, `None` when the screening keeps none.
    pub(crate) fn partials(
        &self,
        ctx: &Ctx,
        tasks: &[(usize, usize)],
        densities: &[Vec<f64>],
        want: Want,
        dmax: f64,
        threshold: f64,
    ) -> Result<Vec<Option<Vec<Vec<f64>>>>> {
        #[cfg(test)]
        if self.reference {
            return tasks
                .par_iter()
                .map(|&(i, j)| {
                    ctx.check_cancelled()?;
                    Ok(self.bra_pair_reference(i, j, densities, want, dmax, threshold))
                })
                .collect();
        }
        let nd = densities.len();
        let units = self.units(tasks);
        let done: Vec<Vec<(usize, Option<Vec<Vec<f64>>>)>> = units
            .par_iter()
            .map_init(
                || Workspace::new(self.max_shell, nd),
                |workspace, unit| {
                    ctx.check_cancelled()?;
                    Ok(self.bra_unit(tasks, unit, densities, want, dmax, threshold, workspace))
                },
            )
            .collect::<Result<Vec<_>>>()?;
        let mut out: Vec<Option<Vec<Vec<f64>>>> = (0..tasks.len()).map(|_| None).collect();
        for (position, acc) in done.into_iter().flatten() {
            out[position] = acc;
        }
        Ok(out)
    }

    /// One unit of [`Self::units`]: the tasks at `unit` of `tasks`, all of
    /// one bra family pair, each with its position and its accumulators.
    #[allow(clippy::too_many_arguments)]
    fn bra_unit(
        &self,
        tasks: &[(usize, usize)],
        unit: &[usize],
        densities: &[Vec<f64>],
        want: Want,
        dmax: f64,
        threshold: f64,
        workspace: &mut Workspace,
    ) -> Vec<(usize, Option<Vec<Vec<f64>>>)> {
        let Workspace {
            found,
            kept,
            family,
        } = workspace;
        let mut out = Vec::with_capacity(unit.len());
        let mut bras = Vec::with_capacity(unit.len());
        let mut positions = Vec::with_capacity(unit.len());
        let mut accs = Vec::with_capacity(unit.len());
        for &position in unit {
            let (i, j) = tasks[position];
            self.kets((i, j), dmax, threshold, found);
            if found.is_empty() {
                out.push((position, None));
                continue;
            }
            if kept.len() == bras.len() {
                kept.push(Vec::new());
            }
            let list = &mut kept[bras.len()];
            list.clear();
            list.extend(found.iter().map(|&c| (c, want)));
            bras.push((i, j));
            positions.push(position);
            accs.push(self.accumulators(densities.len(), want));
        }
        if !bras.is_empty() {
            self.digest_family(&bras, &kept[..bras.len()], densities, &mut accs, family);
        }
        out.extend(positions.into_iter().zip(accs.into_iter().map(Some)));
        out
    }

    /// The kept quartets of the bra pairs `bras` — all of one family pair —
    /// evaluated family quartet by family quartet and digested into each
    /// bra's own accumulators in the canonical order of its kets.
    ///
    /// `kept[m]` lists bra `m`'s kets as canonical pair indices, ascending,
    /// each with the matrices its quartet is digested into. The kets are
    /// taken one leading ket family at a time: the canonical index orders
    /// kets by their first shell, and a family is a run of consecutive
    /// shells, so each bra's kets under one leading family are a contiguous
    /// stretch of its list. Within the stretch the kets are bundled by their
    /// second shell's family, one kernel call per bundle
    /// ([`ShellPairs::blocks_into`]) for every bra at once, the blocks held;
    /// then each bra digests its stretch in list order. Every block is
    /// `eri_block_with`'s on its own quartet bit for bit, and every
    /// accumulator receives its quartets in the order the quartet-at-a-time
    /// loop gave them, so the accumulators are that loop's bit for bit.
    pub(crate) fn digest_family(
        &self,
        bras: &[(usize, usize)],
        kept: &[Vec<(usize, Want)>],
        densities: &[Vec<f64>],
        accs: &mut [Vec<Vec<f64>>],
        work: &mut FamilyWork,
    ) {
        let shells = &self.basis.shells;
        let data = &*self.pair_data;
        let (i0, j0) = bras[0];
        let (fa, fb) = (data.family_of(i0), data.family_of(j0));
        let bra_pair = ShellPairs::pair_index(fa, fb);
        let bra_size = shells[i0].size() * shells[j0].size();
        let FamilyWork {
            digest,
            kernel,
            blocks,
            entries,
            combos,
            slots,
            stretches,
            members,
        } = work;
        members.clear();
        members.extend(bras.iter().map(|&(i, j)| data.member(fa, fb, i, j)));
        // Per bra: where its current stretch starts and ends in its list, and
        // where the stretch's block positions start in `slots`.
        stretches.clear();
        stretches.resize(bras.len(), (0, 0, 0));
        for fc in 0..=fa {
            let family = data.family(fc);
            let past = family[family.len() - 1] + 1;
            let end = past * (past + 1) / 2;
            entries.clear();
            let mut total = 0;
            for (m, list) in kept.iter().enumerate() {
                let start = stretches[m].1;
                let mut stop = start;
                while stop < list.len() && list[stop].0 < end {
                    let (_, l) = self.pairs[list[stop].0];
                    entries.push((data.family_of(l), m, stop));
                    stop += 1;
                }
                stretches[m] = (start, stop, total);
                total += stop - start;
            }
            if entries.is_empty() {
                continue;
            }
            entries.sort_unstable();
            blocks.clear();
            slots.clear();
            slots.resize(total, 0);
            for bundle in entries.chunk_by(|a, b| a.0 == b.0) {
                let fd = bundle[0].0;
                let length =
                    bra_size * shells[family[0]].size() * shells[data.family(fd)[0]].size();
                combos.clear();
                for (index, &(_, m, at)) in bundle.iter().enumerate() {
                    let (k, l) = self.pairs[kept[m][at].0];
                    combos.push((members[m], data.member(fc, fd, k, l)));
                    slots[stretches[m].2 + at - stretches[m].0] = blocks.len() + index * length;
                }
                data.blocks_into(
                    self.interaction,
                    shells,
                    bra_pair,
                    ShellPairs::pair_index(fc, fd),
                    combos,
                    kernel,
                    blocks,
                );
            }
            for (m, &(i, j)) in bras.iter().enumerate() {
                let (start, stop, base) = stretches[m];
                for at in start..stop {
                    let (c, want) = kept[m][at];
                    let (k, l) = self.pairs[c];
                    let first = slots[base + at - start];
                    let length = bra_size * shells[k].size() * shells[l].size();
                    self.digest_block(
                        &blocks[first..first + length],
                        [i, j, k, l],
                        densities,
                        want,
                        &mut accs[m],
                        digest,
                    );
                }
            }
        }
        debug_assert!(
            kept.iter()
                .zip(stretches.iter())
                .all(|(list, s)| s.1 == list.len()),
            "a ket lies past the bra's own leading family"
        );
    }

    /// Every surviving canonical quartet with bra pair `(i, j)`, one kernel
    /// call per quartet, digested in canonical order into accumulators of
    /// the pair's own; `None` when the screening keeps none. The build until
    /// 2026-11-16, kept as the reference the batched route is held to.
    #[cfg(test)]
    fn bra_pair_reference(
        &self,
        i: usize,
        j: usize,
        densities: &[Vec<f64>],
        want: Want,
        dmax: f64,
        threshold: f64,
    ) -> Option<Vec<Vec<f64>>> {
        let mut kets = Vec::new();
        self.kets((i, j), dmax, threshold, &mut kets);
        if kets.is_empty() {
            return None;
        }
        let mut acc = self.accumulators(densities.len(), want);
        let shells = &self.basis.shells;
        let mut scratch = Scratch::new(self.max_shell, densities.len());
        for &c in &kets {
            let (k, l) = self.pairs[c];
            let block = eri_block_with(
                self.interaction,
                &shells[i],
                &shells[j],
                &shells[k],
                &shells[l],
            );
            self.digest_block(
                &block,
                [i, j, k, l],
                densities,
                want,
                &mut acc,
                &mut scratch,
            );
        }
        Some(acc)
    }

    /// Gather the density sub-blocks each image reads — `D_RS` for J and
    /// `D_QS` for K — and clear the sub-blocks it accumulates.
    fn stage_sub_blocks(
        &self,
        images: &[[usize; 4]],
        sizes: &[usize; 4],
        offsets: &[usize; 4],
        densities: &[Vec<f64>],
        want: Want,
        scratch: &mut Scratch,
    ) {
        let n = self.nbf;
        for (slot, density) in densities.iter().enumerate() {
            for (m, image) in images.iter().enumerate() {
                let (s_p, s_q, s_r, s_s) = (
                    sizes[image[0]],
                    sizes[image[1]],
                    sizes[image[2]],
                    sizes[image[3]],
                );
                let (o_q, o_r, o_s) = (offsets[image[1]], offsets[image[2]], offsets[image[3]]);
                let at = slot * 8 + m;
                if want.coulomb {
                    let dj = &mut scratch.dj[at];
                    for r in 0..s_r {
                        for c in 0..s_s {
                            dj[r * s_s + c] = density[(o_r + r) * n + o_s + c];
                        }
                    }
                    scratch.jsub[at][..s_p * s_q].fill(0.0);
                }
                if want.exchange {
                    let dk = &mut scratch.dk[at];
                    for q in 0..s_q {
                        for c in 0..s_s {
                            dk[q * s_s + c] = density[(o_q + q) * n + o_s + c];
                        }
                    }
                    scratch.ksub[at][..s_p * s_r].fill(0.0);
                }
            }
        }
    }

    /// One block, every distinct image, every density — through shell-pair
    /// sub-blocks that stay in cache.
    ///
    /// The naive form updates `J_pq` and `K_pr` in the full `n × n`
    /// accumulators for every integral and every image: sixteen scattered
    /// read-modify-writes per number, which is what a direct build's time went
    /// to when this was first written (seventy times the dense build on
    /// CO₂/cc-pVTZ). Here each image accumulates into a `s_P × s_Q` and a
    /// `s_P × s_R` sub-block against density sub-blocks gathered once, and the
    /// sub-blocks are added into the accumulators once per quartet. Same
    /// additions, grouped; the grouping is fixed, so the result still does not
    /// depend on the schedule.
    pub(crate) fn digest_block(
        &self,
        block: &[f64],
        quartet: [usize; 4],
        densities: &[Vec<f64>],
        want: Want,
        acc: &mut [Vec<f64>],
        scratch: &mut Scratch,
    ) {
        let n = self.nbf;
        let sizes = quartet.map(|s| self.basis.shells[s].size());
        let offsets = quartet.map(|s| self.offsets[s]);

        // The images that name distinct shell tuples, in a fixed order.
        let mut images = [[0usize; 4]; 8];
        let mut tuples = [[0usize; 4]; 8];
        let mut count = 0;
        for image in IMAGES {
            let tuple = image.map(|slot| quartet[slot]);
            if !tuples[..count].contains(&tuple) {
                tuples[count] = tuple;
                images[count] = image;
                count += 1;
            }
        }
        let images = &images[..count];
        let nd = densities.len();

        self.stage_sub_blocks(images, &sizes, &offsets, densities, want, scratch);

        // The element loop: every integral against every image's sub-blocks.
        for a in 0..sizes[0] {
            for b in 0..sizes[1] {
                for c in 0..sizes[2] {
                    for d in 0..sizes[3] {
                        let value = block[((a * sizes[1] + b) * sizes[2] + c) * sizes[3] + d];
                        let local = [a, b, c, d];
                        for (m, image) in images.iter().enumerate() {
                            let (p, q, r, t) = (
                                local[image[0]],
                                local[image[1]],
                                local[image[2]],
                                local[image[3]],
                            );
                            let (s_q, s_r, s_s) =
                                (sizes[image[1]], sizes[image[2]], sizes[image[3]]);
                            for slot in 0..nd {
                                let at = slot * 8 + m;
                                if want.coulomb {
                                    scratch.jsub[at][p * s_q + q] +=
                                        value * scratch.dj[at][r * s_s + t];
                                }
                                if want.exchange {
                                    scratch.ksub[at][p * s_r + r] +=
                                        value * scratch.dk[at][q * s_s + t];
                                }
                            }
                        }
                    }
                }
            }
        }

        // Add the sub-blocks into the accumulators, once per quartet.
        for slot in 0..nd {
            for (m, image) in images.iter().enumerate() {
                let (s_p, s_q, s_r) = (sizes[image[0]], sizes[image[1]], sizes[image[2]]);
                let (o_p, o_q, o_r) = (offsets[image[0]], offsets[image[1]], offsets[image[2]]);
                let at = slot * 8 + m;
                if want.coulomb {
                    let jsub = &scratch.jsub[at];
                    let out = &mut acc[2 * slot];
                    for p in 0..s_p {
                        let row = &mut out[(o_p + p) * n + o_q..(o_p + p) * n + o_q + s_q];
                        for (o, v) in row.iter_mut().zip(&jsub[p * s_q..(p + 1) * s_q]) {
                            *o += v;
                        }
                    }
                }
                if want.exchange {
                    let ksub = &scratch.ksub[at];
                    let out = &mut acc[2 * slot + 1];
                    for p in 0..s_p {
                        let row = &mut out[(o_p + p) * n + o_r..(o_p + p) * n + o_r + s_r];
                        for (o, v) in row.iter_mut().zip(&ksub[p * s_r..(p + 1) * s_r]) {
                            *o += v;
                        }
                    }
                }
            }
        }
    }
}

/// Scratch for [`Direct::digest_block`]: one density sub-block and one
/// accumulator sub-block per image and density, sized for the largest shell.
/// A worker holds one and reuses it for every quartet it digests.
pub(crate) struct Scratch {
    dj: Vec<Vec<f64>>,
    dk: Vec<Vec<f64>>,
    jsub: Vec<Vec<f64>>,
    ksub: Vec<Vec<f64>>,
}

impl Scratch {
    pub(crate) fn new(max_shell: usize, densities: usize) -> Self {
        let slots = densities * 8;
        let square = max_shell * max_shell;
        Self {
            dj: vec![vec![0.0; square]; slots],
            dk: vec![vec![0.0; square]; slots],
            jsub: vec![vec![0.0; square]; slots],
            ksub: vec![vec![0.0; square]; slots],
        }
    }
}

/// One worker's buffers for a run of tasks: the kets a walk finds, the kept
/// lists of one unit's member tasks, and the unit's evaluation scratch.
pub(crate) struct Workspace {
    found: Vec<usize>,
    kept: Vec<Vec<(usize, Want)>>,
    family: FamilyWork,
}

impl Workspace {
    pub(crate) fn new(max_shell: usize, densities: usize) -> Self {
        Self {
            found: Vec::new(),
            kept: Vec::new(),
            family: FamilyWork::new(max_shell, densities),
        }
    }
}

/// One worker's buffers for [`Direct::digest_family`], reused from one bra
/// family pair to the next: the digestion sub-blocks, the kernel's
/// intermediates, the blocks of one leading ket family, and the lists that
/// bundle the kets and find each block again.
pub(crate) struct FamilyWork {
    digest: Scratch,
    kernel: QuartetScratch,
    blocks: Vec<f64>,
    /// `(second ket family, bra, position in the bra's list)`.
    entries: Vec<(usize, usize, usize)>,
    combos: Vec<(usize, usize)>,
    slots: Vec<usize>,
    stretches: Vec<(usize, usize, usize)>,
    members: Vec<usize>,
}

impl FamilyWork {
    pub(crate) fn new(max_shell: usize, densities: usize) -> Self {
        Self {
            digest: Scratch::new(max_shell, densities),
            kernel: QuartetScratch::default(),
            blocks: Vec::new(),
            entries: Vec::new(),
            combos: Vec::new(),
            slots: Vec::new(),
            stretches: Vec::new(),
            members: Vec::new(),
        }
    }
}

/// The running maximum of the Schwarz factors over the canonical shell pairs
/// `(i, j)`, `j ≤ i`, in canonical order: entry `i(i+1)/2 + j` is the largest
/// `Q_kl` over every ket `(k, l)` a canonical quartet with bra `(i, j)` has.
fn ket_bounds(bounds: &[f64], ns: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity(ns * (ns + 1) / 2);
    let mut running = 0.0_f64;
    for i in 0..ns {
        for j in 0..=i {
            running = running.max(bounds[i * ns + j]);
            out.push(running);
        }
    }
    out
}

/// Every canonical shell pair as `(Q_kl, canonical index)`, sorted by factor,
/// largest first, ties by index — a pure function of the bounds, so the walk
/// and everything downstream of it is too. A NaN factor would sort first,
/// with the infinities, where the walk tests it and keeps it as the canonical
/// test does; the factors are square roots of maxima and are never NaN.
fn ket_order(bounds: &[f64], ns: usize, pairs: &[(usize, usize)]) -> Vec<(f64, usize)> {
    let rank = |q: f64| if q.is_nan() { f64::INFINITY } else { q };
    let mut order: Vec<(f64, usize)> = pairs
        .iter()
        .enumerate()
        .map(|(c, &(k, l))| (bounds[k * ns + l], c))
        .collect();
    order.sort_by(|a, b| rank(b.0).total_cmp(&rank(a.0)).then(a.1.cmp(&b.1)));
    order
}

/// The density factor of the screening test: the largest element magnitude
/// of any density of the pass, never below the smallest normal number.
fn density_bound(flat: &[Vec<f64>]) -> f64 {
    flat.iter()
        .flat_map(|d| d.iter())
        .fold(0.0_f64, |m, v| m.max(v.abs()))
        .max(f64::MIN_POSITIVE)
}

/// Tasks of one group for a pass over `densities` densities: [`GROUP`] for
/// the one or two an SCF build digests, and for more as many as hold the
/// accumulators of a two-density group, a quarter of [`GROUP`] at the least,
/// so that a response pass over a batch of trial densities holds no more
/// than a paired build does until the batch is past eight. The fold is in
/// task order whatever the group size, so the size changes what is held and
/// not what is summed.
fn group_size(densities: usize) -> usize {
    if densities <= 2 {
        GROUP
    } else {
        (2 * GROUP / densities).clamp(GROUP / 4, GROUP)
    }
}

/// Add one task's accumulators into the build's, density by density, `J`
/// before `K`, element by element in row-major order. Both sides hold `J`
/// and `K` of density `d` at slots `2d` and `2d + 1`.
fn fold(out: &mut [Vec<f64>], acc: &[Vec<f64>], want: Want) {
    for d in 0..out.len() / 2 {
        if want.coulomb {
            for (o, v) in out[2 * d].iter_mut().zip(&acc[2 * d]) {
                *o += v;
            }
        }
        if want.exchange {
            for (o, v) in out[2 * d + 1].iter_mut().zip(&acc[2 * d + 1]) {
                *o += v;
            }
        }
    }
}

/// Add a group's task accumulators into the build's: every wanted matrix
/// takes the tasks in their order, element by element in row-major order.
/// Both sides hold `J` and `K` of density `d` at slots `2d` and `2d + 1`.
/// The matrices are independent, so they are shared out over the pool; each
/// one's additions are the serial fold's, in its order.
fn fold_group(out: &mut [Vec<f64>], partials: &[Option<Vec<Vec<f64>>>], want: Want) {
    out.par_iter_mut().enumerate().for_each(|(slot, total)| {
        let wanted = if slot % 2 == 0 {
            want.coulomb
        } else {
            want.exchange
        };
        if !wanted {
            return;
        }
        for acc in partials.iter().flatten() {
            for (o, v) in total.iter_mut().zip(&acc[slot]) {
                *o += v;
            }
        }
    });
}

/// The pair a pass produced for one density; a pass always produces one per
/// density it was given, so an empty pop is an internal error, not a panic.
fn one(pair: Option<(Matrix<f64>, Matrix<f64>)>) -> Result<(Matrix<f64>, Matrix<f64>)> {
    pair.ok_or_else(|| QError::Internal {
        location: "direct::digest".into(),
        message: "a pass returned fewer pairs than densities".into(),
    })
}

pub(crate) fn row_major(m: &Matrix<f64>) -> Vec<f64> {
    let n = m.rows();
    let mut out = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            out[i * n + j] = m.get(i, j);
        }
    }
    out
}

pub(crate) fn from_row_major(data: &[f64], n: usize) -> Matrix<f64> {
    let mut out = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            out.set(i, j, data[i * n + j]);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::two_electron;
    use crate::{Derivative, IntegralEngine, MdEngine};
    use qemicore_mol::{Atom, Molecule, Point};

    fn water() -> Molecule {
        Molecule::new(
            vec![
                Atom::new("O", Point::bohr(0.0, 0.0, 0.0)).expect("O"),
                Atom::new("H", Point::bohr(0.0, 1.43, 1.11)).expect("H"),
                Atom::new("H", Point::bohr(0.0, -1.43, 1.11)).expect("H"),
            ],
            0,
            1,
        )
        .expect("water")
    }

    fn pseudo_random(n: usize, seed: u64) -> Matrix<f64> {
        let mut state = seed;
        let mut m = Matrix::zeros(n, n);
        for i in 0..n {
            for j in 0..n {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                m.set(i, j, ((state >> 11) as f64 / (1u64 << 53) as f64) - 0.5);
            }
        }
        m
    }

    fn max_difference(a: &Matrix<f64>, b: &Matrix<f64>) -> f64 {
        a.axpy(-1.0, b).expect("axpy").max_abs()
    }

    /// The direct handle and the dense array for the same basis. cc-pVDZ, so
    /// the shells reach `d` and coincident-shell images are exercised on more
    /// than `s` functions.
    fn fixture() -> (Direct, Vec<f64>, usize) {
        let ctx = Ctx::new();
        let mol = water();
        let basis = BasisSet::build("cc-pVDZ", &mol).expect("basis");
        let direct = Direct::new(&ctx, &basis, Screening::default()).expect("direct");
        let dense = MdEngine::new()
            .eri_dense(&ctx, &basis, Screening::default(), Derivative::Value)
            .expect("eri");
        let n = basis.n_functions();
        (direct, dense, n)
    }

    /// **Direct J and K equal the dense builders on symmetric, antisymmetric
    /// and general densities**, to the screening threshold: the digestion
    /// applies every distinct image of every quartet exactly once.
    #[test]
    fn direct_builds_match_the_dense_builders_for_every_density_symmetry() {
        let ctx = Ctx::new();
        let (direct, dense, n) = fixture();
        let r = pseudo_random(n, 5);
        let symmetric = r.axpy(1.0, &r.transpose()).expect("axpy");
        let antisymmetric = r.axpy(-1.0, &r.transpose()).expect("axpy");
        let general = pseudo_random(n, 9);

        let (j_ref, k_ref) = two_electron::build_jk(&ctx, &symmetric, &dense).expect("dense");
        let (j, k) = direct.coulomb_exchange(&ctx, &symmetric).expect("direct");
        assert!(
            j_ref.max_abs() > 0.1 && k_ref.max_abs() > 0.1,
            "trivial fixture"
        );
        let (dj, dk) = (max_difference(&j, &j_ref), max_difference(&k, &k_ref));
        assert!(
            dj < 1e-10 && dk < 1e-10,
            "symmetric: J off {dj:.3e}, K off {dk:.3e}"
        );
        let j_only = direct.coulomb(&ctx, &symmetric).expect("J");
        assert_eq!(
            j_only.as_slice(),
            j.as_slice(),
            "J does not depend on K being wanted"
        );

        let k_ref = two_electron::build_exchange_antisymmetric(&ctx, &antisymmetric, &dense)
            .expect("dense");
        let k = direct.exchange(&ctx, &antisymmetric).expect("direct");
        let dk = max_difference(&k, &k_ref);
        assert!(
            dk < 1e-10 && k_ref.max_abs() > 1e-3,
            "antisymmetric: K off {dk:.3e}"
        );

        let k_ref = two_electron::build_exchange_general(&ctx, &general, &dense).expect("dense");
        let k = direct.exchange(&ctx, &general).expect("direct");
        let dk = max_difference(&k, &k_ref);
        assert!(dk < 1e-10, "general: K off {dk:.3e}");

        // Two densities in one pass are the two single passes, bit for bit.
        let (j_sym, k_sym) = direct.coulomb_exchange(&ctx, &symmetric).expect("direct");
        let (j_gen, k_gen) = direct.coulomb_exchange(&ctx, &general).expect("direct");
        let (ja, ka, jb, kb) = direct
            .coulomb_exchange_pair(&ctx, &symmetric, &general)
            .expect("pair");
        assert_eq!(ja.as_slice(), j_sym.as_slice());
        assert_eq!(ka.as_slice(), k_sym.as_slice());
        assert_eq!(jb.as_slice(), j_gen.as_slice());
        assert_eq!(kb.as_slice(), k_gen.as_slice());
    }

    /// **Bitwise the same on one thread and on many.**
    #[test]
    fn direct_builds_do_not_depend_on_the_thread_count() {
        let (direct, _, n) = fixture();
        let r = pseudo_random(n, 21);
        let density = r.axpy(1.0, &r.transpose()).expect("axpy");
        let build = || {
            direct
                .coulomb_exchange(&Ctx::new(), &density)
                .expect("direct")
        };
        let many = build();
        let one = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .expect("pool")
            .install(build);
        for (a, b) in [(&many.0, &one.0), (&many.1, &one.1)] {
            assert!(
                a.as_slice()
                    .iter()
                    .zip(b.as_slice())
                    .all(|(x, y)| x.to_bits() == y.to_bits()),
                "thread count changed the bits"
            );
        }
    }

    /// Water and an H₂ about 8 bohr away, off every symmetry element of the
    /// water so no integral vanishes by symmetry: pairs across the gap span
    /// the range from well above to well below the default threshold.
    fn water_and_hydrogen() -> Molecule {
        Molecule::new(
            vec![
                Atom::new("O", Point::bohr(0.0, 0.0, 0.0)).expect("O"),
                Atom::new("H", Point::bohr(0.0, 1.43, 1.11)).expect("H"),
                Atom::new("H", Point::bohr(0.0, -1.43, 1.11)).expect("H"),
                Atom::new("H", Point::bohr(1.3, 0.7, 8.0)).expect("H"),
                Atom::new("H", Point::bohr(1.5, 0.9, 9.4)).expect("H"),
            ],
            0,
            1,
        )
        .expect("molecule")
    }

    /// What a reference build drops, decided in the test from the Schwarz
    /// factors and the canonical order alone.
    #[derive(Clone, Copy, PartialEq)]
    enum Rule {
        /// Nothing: the exact matrices.
        Exact,
        /// The Schwarz quartet test `Q_ij Q_kl · D_max < τ`.
        Quartet,
        /// The quartet test plus the bra-pair exit as it was until
        /// 2026-10-14: `Q_ij · D_max < τ`, without the ket factor.
        OldBraExit,
    }

    /// Per ordered function pair: the canonical index of its shell pair and
    /// that pair's Schwarz factor.
    fn function_pairs(direct: &Direct) -> (Vec<usize>, Vec<f64>) {
        let n = direct.nbf;
        let ns = direct.basis.shells.len();
        let mut shell_of = vec![0; n];
        for (s, &o) in direct.offsets.iter().enumerate() {
            for f in 0..direct.basis.shells[s].size() {
                shell_of[o + f] = s;
            }
        }
        let mut index = vec![0; n * n];
        let mut factor = vec![0.0; n * n];
        for p in 0..n {
            for q in 0..n {
                let (hi, lo) = (shell_of[p].max(shell_of[q]), shell_of[p].min(shell_of[q]));
                index[p * n + q] = hi * (hi + 1) / 2 + lo;
                factor[p * n + q] = direct.bounds[hi * ns + lo];
            }
        }
        (index, factor)
    }

    /// The Schwarz product of the canonical shell quartet holding the
    /// function quartet `(pq|rs)` when `rule` drops that quartet.
    fn dropped(
        pairs: &(Vec<usize>, Vec<f64>),
        bra_ket: (usize, usize),
        rule: Rule,
        tau: f64,
        dmax: f64,
    ) -> Option<f64> {
        let (index, factor) = pairs;
        let (a, b) = bra_ket;
        // The canonical bra is the pair later in canonical order.
        let (bra, ket) = if index[a] >= index[b] { (a, b) } else { (b, a) };
        let product = factor[bra] * factor[ket];
        let quartet = product * dmax < tau;
        let old_exit = factor[bra] * dmax < tau;
        match rule {
            Rule::Exact => None,
            Rule::Quartet => quartet.then_some(product),
            Rule::OldBraExit => (quartet || old_exit).then_some(product),
        }
    }

    /// The dense array with every integral of a quartet `rule` drops set to
    /// zero.
    fn masked(direct: &Direct, dense: &[f64], rule: Rule, tau: f64, dmax: f64) -> Vec<f64> {
        let n = direct.nbf;
        let pairs = function_pairs(direct);
        let mut out = dense.to_vec();
        for pq in 0..n * n {
            for rs in 0..n * n {
                if dropped(&pairs, (pq, rs), rule, tau, dmax).is_some() {
                    out[pq * n * n + rs] = 0.0;
                }
            }
        }
        out
    }

    /// `E = ½ Σ D∘J − ¼ Σ D∘K`, the closed-shell two-electron energy of a
    /// total density.
    fn energy(density: &Matrix<f64>, j: &Matrix<f64>, k: &Matrix<f64>) -> f64 {
        let n = density.rows();
        let mut e = 0.0;
        for p in 0..n {
            for q in 0..n {
                e += density.get(p, q) * (0.5 * j.get(p, q) - 0.25 * k.get(p, q));
            }
        }
        e
    }

    /// A rigorous bound on `|ΔE|` from the quartets `rule` drops: each
    /// dropped ordered integral `(pq|rs)`, at most `Q_ij Q_kl` by
    /// Cauchy–Schwarz, would have entered the energy through
    /// `½ D_pq D_rs − ¼ D_pr D_qs`.
    fn neglected_energy_bound(
        direct: &Direct,
        density: &Matrix<f64>,
        rule: Rule,
        tau: f64,
        dmax: f64,
    ) -> f64 {
        let n = direct.nbf;
        let pairs = function_pairs(direct);
        let mut bound = 0.0;
        for p in 0..n {
            for q in 0..n {
                for r in 0..n {
                    for s in 0..n {
                        if let Some(product) =
                            dropped(&pairs, (p * n + q, r * n + s), rule, tau, dmax)
                        {
                            bound += product
                                * (0.5 * (density.get(p, q) * density.get(r, s)).abs()
                                    + 0.25 * (density.get(p, r) * density.get(q, s)).abs());
                        }
                    }
                }
            }
        }
        bound
    }

    fn largest_element(m: &Matrix<f64>) -> f64 {
        m.as_slice().iter().fold(0.0_f64, |a, v| a.max(v.abs()))
    }

    /// **The bra-pair exit keeps every quartet the Schwarz quartet test
    /// keeps**, on a case built to break the old exit: water and a distant
    /// H₂ in cc-pVDZ, where the oxygen core pair's Schwarz factor is 2.18,
    /// at a threshold set between `Q_ij · D_max` and `Q_ij · max Q_kl ·
    /// D_max` for the faintest bra pair above `1e-9` that meets such a ket.
    /// The old exit `Q_ij · D_max < τ` drops that pair's quartets although
    /// their bound exceeds `τ`; the build now equals the dense array screened
    /// by the quartet test alone (an independent reimplementation over the
    /// dense integrals) to rounding, differs from the dense array screened by
    /// the old rule by far more, and its energy error is inside the bound on
    /// what the quartet test neglects.
    #[test]
    fn the_bra_pair_exit_keeps_quartets_whose_bound_exceeds_the_threshold() {
        let ctx = Ctx::new();
        let basis = BasisSet::build("cc-pVDZ", &water_and_hydrogen()).expect("basis");
        let dense = MdEngine::new()
            .eri_dense(
                &ctx,
                &basis,
                Screening { threshold: 0.0 },
                Derivative::Value,
            )
            .expect("eri");
        let probe = Direct::new(&ctx, &basis, Screening { threshold: 0.0 }).expect("direct");
        let ns = basis.shells.len();
        let n = basis.n_functions();
        let r = pseudo_random(n, 31);
        let density = r.axpy(1.0, &r.transpose()).expect("axpy");
        let dmax = largest_element(&density);

        // The faintest bra pair above 1e-9 whose kets include a factor above
        // one: faint enough that the quartet test drops little at the
        // threshold this sets, bright enough that what the old exit dropped
        // stands far above rounding.
        let mut running = 0.0_f64;
        let mut chosen: Option<(f64, f64)> = None;
        for i in 0..ns {
            for j in 0..=i {
                let qij = probe.bounds[i * ns + j];
                running = running.max(qij);
                if qij > 1e-9 && running > 1.0 && chosen.is_none_or(|(q, _)| qij < q) {
                    chosen = Some((qij, running));
                }
            }
        }
        let (qij, ket_max) = chosen.expect("a ket Schwarz factor above one");
        assert!(ket_max > 1.5, "the fixture's largest factor is {ket_max}");
        let tau = qij * dmax * ket_max.sqrt();

        let direct = Direct::new(&ctx, &basis, Screening { threshold: tau }).expect("direct");
        let pairs = function_pairs(&direct);
        let mut kept_by_quartet_test = 0usize;
        for pq in 0..n * n {
            for rs in 0..n * n {
                if dropped(&pairs, (pq, rs), Rule::OldBraExit, tau, dmax).is_some()
                    && dropped(&pairs, (pq, rs), Rule::Quartet, tau, dmax).is_none()
                {
                    kept_by_quartet_test += 1;
                }
            }
        }
        assert!(
            kept_by_quartet_test > 0,
            "the old exit drops no integral whose bound exceeds τ"
        );

        let (j, k) = direct.coulomb_exchange(&ctx, &density).expect("direct");
        let reference = |rule| {
            two_electron::build_jk(&ctx, &density, &masked(&direct, &dense, rule, tau, dmax))
                .expect("dense")
        };
        let (j_exact, k_exact) = reference(Rule::Exact);
        let (j_quartet, k_quartet) = reference(Rule::Quartet);
        let (j_old, k_old) = reference(Rule::OldBraExit);

        let to_quartet = max_difference(&j, &j_quartet).max(max_difference(&k, &k_quartet));
        let to_old = max_difference(&j, &j_old).max(max_difference(&k, &k_old));
        let new_error = max_difference(&j, &j_exact).max(max_difference(&k, &k_exact));
        let old_error = max_difference(&j_old, &j_exact).max(max_difference(&k_old, &k_exact));
        let e_exact = energy(&density, &j_exact, &k_exact);
        let new_energy_error = (energy(&density, &j, &k) - e_exact).abs();
        let old_energy_error = (energy(&density, &j_old, &k_old) - e_exact).abs();
        eprintln!(
            "tau {tau:.3e} (Q_ij {qij:.3e}, max Q_kl {ket_max:.3}, D_max {dmax:.3}); \
             integrals the old exit dropped above tau: {kept_by_quartet_test}; \
             max |JK - dense|: old {old_error:.3e}, new {new_error:.3e}; \
             |dE|: old {old_energy_error:.3e}, new {new_energy_error:.3e}; \
             new vs quartet-test reference {to_quartet:.3e}, vs old-rule reference {to_old:.3e}"
        );
        assert!(
            to_quartet < 1e-12,
            "off the quartet test by {to_quartet:.3e}"
        );
        assert!(
            to_old > 1e3 * to_quartet.max(1e-15),
            "the build still matches the old exit: {to_old:.3e}"
        );
        let bound = neglected_energy_bound(&direct, &density, Rule::Quartet, tau, dmax);
        assert!(
            new_energy_error <= bound,
            "|ΔE| {new_energy_error:.3e} exceeds the bound {bound:.3e}"
        );
    }

    /// **At the default threshold the energy error is inside the neglected
    /// bound**, on water and an H₂ 8 bohr away in cc-pVDZ, where pairs
    /// across the gap fall below the threshold. The bound is accumulated in
    /// the test from the quartets the screening drops; the build is the
    /// quartet-screened dense reference's to rounding, and bitwise the same
    /// on one thread and on many.
    #[test]
    fn the_default_threshold_error_is_inside_the_neglected_bound() {
        let ctx = Ctx::new();
        let basis = BasisSet::build("cc-pVDZ", &water_and_hydrogen()).expect("basis");
        let dense = MdEngine::new()
            .eri_dense(
                &ctx,
                &basis,
                Screening { threshold: 0.0 },
                Derivative::Value,
            )
            .expect("eri");
        let direct = Direct::new(&ctx, &basis, Screening::default()).expect("direct");
        let tau = direct.threshold();
        let n = basis.n_functions();
        let r = pseudo_random(n, 41);
        let density = r.axpy(1.0, &r.transpose()).expect("axpy");
        let dmax = largest_element(&density);

        let (j, k) = direct.coulomb_exchange(&ctx, &density).expect("direct");
        let reference = |rule| {
            two_electron::build_jk(&ctx, &density, &masked(&direct, &dense, rule, tau, dmax))
                .expect("dense")
        };
        let (j_exact, k_exact) = reference(Rule::Exact);
        let (j_quartet, k_quartet) = reference(Rule::Quartet);
        let (j_old, k_old) = reference(Rule::OldBraExit);
        let e_exact = energy(&density, &j_exact, &k_exact);
        let error = (energy(&density, &j, &k) - e_exact).abs();
        let old_error = (energy(&density, &j_old, &k_old) - e_exact).abs();
        let bound = neglected_energy_bound(&direct, &density, Rule::Quartet, tau, dmax);
        let old_bound = neglected_energy_bound(&direct, &density, Rule::OldBraExit, tau, dmax);
        let to_quartet = max_difference(&j, &j_quartet).max(max_difference(&k, &k_quartet));
        eprintln!(
            "default tau {tau:.0e}, D_max {dmax:.3}: |dE| {error:.3e} within bound {bound:.3e}; \
             old rule |dE| {old_error:.3e}, its bound {old_bound:.3e}; \
             vs quartet-test reference {to_quartet:.3e}"
        );
        assert!(
            bound > 0.0,
            "nothing is screened: the fixture is too compact"
        );
        assert!(
            error <= bound,
            "|ΔE| {error:.3e} exceeds the bound {bound:.3e}"
        );
        assert!(
            to_quartet < 1e-12,
            "off the quartet test by {to_quartet:.3e}"
        );

        let one = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .expect("pool")
            .install(|| direct.coulomb_exchange(&Ctx::new(), &density))
            .expect("direct");
        for (a, b) in [(&j, &one.0), (&k, &one.1)] {
            assert!(
                a.as_slice()
                    .iter()
                    .zip(b.as_slice())
                    .all(|(x, y)| x.to_bits() == y.to_bits()),
                "thread count changed the bits"
            );
        }
    }

    /// The ket prefix maximum is the largest factor over exactly the kets
    /// of each bra pair.
    #[test]
    fn the_ket_maximum_covers_every_ket_of_the_pair() {
        let (direct, _, _) = fixture();
        let ns = direct.basis.shells.len();
        for i in 0..ns {
            for j in 0..=i {
                let mut largest = 0.0_f64;
                for k in 0..=i {
                    let l_max = if k == i { j } else { k };
                    for l in 0..=l_max {
                        largest = largest.max(direct.bounds[k * ns + l]);
                    }
                }
                assert_eq!(
                    direct.ket_bounds[i * (i + 1) / 2 + j].to_bits(),
                    largest.to_bits()
                );
            }
        }
    }

    fn same_bits(a: &Matrix<f64>, b: &Matrix<f64>) -> bool {
        a.as_slice()
            .iter()
            .zip(b.as_slice())
            .all(|(x, y)| x.to_bits() == y.to_bits())
    }

    /// The same handle with the canonical ket walk: the loop as it was before
    /// 2026-10-14, every canonical ket tested in order.
    fn canonical(direct: &Direct) -> Direct {
        let mut out = direct.clone();
        out.walk = Walk::Canonical;
        out
    }

    /// **The sorted ket walk builds the canonical walk's matrices bit for
    /// bit**, on water and a distant H₂ in cc-pVDZ at thresholds from none
    /// to one that drops most quartets: `J` and `K` of a symmetric density,
    /// `K` of a general one, a two-density pass, and the response
    /// contraction at a fixed density scale, positive and negative.
    #[test]
    fn the_sorted_walk_builds_the_canonical_walks_matrices_bit_for_bit() {
        let ctx = Ctx::new();
        let basis = BasisSet::build("cc-pVDZ", &water_and_hydrogen()).expect("basis");
        let n = basis.n_functions();
        let r = pseudo_random(n, 51);
        let symmetric = r.axpy(1.0, &r.transpose()).expect("axpy");
        let general = pseudo_random(n, 53);
        for tau in [0.0, 1e-14, 1e-12, 1e-9, 1e-6, 1e-3, 1e-1] {
            let sorted = Direct::new(&ctx, &basis, Screening { threshold: tau }).expect("direct");
            let reference = canonical(&sorted);
            let mut outputs = Vec::new();
            for direct in [&sorted, &reference] {
                let (j, k) = direct.coulomb_exchange(&ctx, &symmetric).expect("jk");
                let kg = direct.exchange(&ctx, &general).expect("k");
                let (ja, ka, jb, kb) = direct
                    .coulomb_exchange_pair(&ctx, &general, &symmetric)
                    .expect("pair");
                let mut all = vec![j, k, kg, ja, ka, jb, kb];
                for scale in [0.5, -0.5] {
                    let (jr, kr) = one(direct
                        .response(&ctx, &[&general], scale, true, true)
                        .expect("response")
                        .pop())
                    .expect("one");
                    all.push(jr);
                    all.push(kr);
                }
                outputs.push(all);
            }
            for (a, b) in outputs[0].iter().zip(&outputs[1]) {
                assert!(same_bits(a, b), "τ={tau:e}: the walks disagree");
            }
        }
    }

    /// `count` H₂ molecules (bond 1.4 bohr) along `x`, 9 Å between centres,
    /// each nudged off the axis so no integral vanishes by symmetry.
    fn separated_hydrogens(count: usize) -> Molecule {
        let spacing = 9.0 * qemicore_common::units::BOHR_PER_ANGSTROM;
        Molecule::new(
            (0..count)
                .flat_map(|m| {
                    let x = spacing * m as f64;
                    let y = 0.1 * m as f64;
                    [
                        Atom::new("H", Point::bohr(x - 0.7, y, 0.0)).expect("H"),
                        Atom::new("H", Point::bohr(x + 0.7, y, 0.05)).expect("H"),
                    ]
                })
                .collect(),
            0,
            1,
        )
        .expect("chain")
    }

    /// Least-squares slope of `ln y` against `ln x`.
    fn slope(points: &[(f64, f64)]) -> f64 {
        let n = points.len() as f64;
        let (mut sx, mut sy, mut sxx, mut sxy) = (0.0, 0.0, 0.0, 0.0);
        for &(x, y) in points {
            let (lx, ly) = (x.ln(), y.ln());
            sx += lx;
            sy += ly;
            sxx += lx * lx;
            sxy += lx * ly;
        }
        (n * sxy - sx * sy) / (n * sxx - sx * sx)
    }

    /// What one chain's walk visits and keeps, with each bra's kept kets held
    /// to the quartet test applied to every canonical ket in order.
    struct Census {
        pairs: usize,
        significant_pairs: usize,
        quartets: usize,
        visited: usize,
        canonical_visits: usize,
        kept: usize,
    }

    fn census(direct: &Direct, dmax: f64) -> Census {
        let tau = direct.threshold();
        let ns = direct.basis.shells.len();
        let pairs = ns * (ns + 1) / 2;
        let reference = canonical(direct);
        let mut out = Census {
            pairs,
            significant_pairs: 0,
            quartets: pairs * (pairs + 1) / 2,
            visited: 0,
            canonical_visits: 0,
            kept: 0,
        };
        let mut found = Vec::new();
        for i in 0..ns {
            for j in 0..=i {
                out.canonical_visits += reference.kets((i, j), dmax, tau, &mut found);
                out.visited += direct.kets((i, j), dmax, tau, &mut found);
                out.kept += found.len();
                let bij = direct.bounds[i * ns + j];
                if bij * dmax >= tau {
                    out.significant_pairs += 1;
                }
                let mut expected = Vec::new();
                let mut c = 0;
                for k in 0..=i {
                    let l_max = if k == i { j } else { k };
                    for l in 0..=l_max {
                        if bij * direct.bounds[k * ns + l] * dmax >= tau {
                            expected.push(c);
                        }
                        c += 1;
                    }
                }
                assert_eq!(found, expected, "bra ({i}, {j})");
            }
        }
        out
    }

    /// The largest chain's build timed with both walks, and the walk alone
    /// on this thread (printed, not asserted); the builds compared bit for
    /// bit, and on one thread and many.
    fn time_and_compare(ctx: &Ctx, direct: &Direct, density: &Matrix<f64>) {
        let reference = canonical(direct);
        let time = |handle: &Direct| {
            let start = std::time::Instant::now();
            let out = handle.coulomb_exchange(ctx, density).expect("direct");
            (out, start.elapsed())
        };
        let walk_time = |handle: &Direct| {
            let ns = handle.basis.shells.len();
            let dmax = largest_element(density);
            let mut found = Vec::new();
            let start = std::time::Instant::now();
            let mut visited = 0;
            for i in 0..ns {
                for j in 0..=i {
                    visited += handle.kets((i, j), dmax, handle.threshold(), &mut found);
                }
            }
            (visited, start.elapsed())
        };
        let ((j, k), sorted_time) = time(direct);
        let ((j_ref, k_ref), canonical_time) = time(&reference);
        let (sorted_visits, sorted_walk) = walk_time(direct);
        let (canonical_visits, canonical_walk) = walk_time(&reference);
        let (j_one, k_one) = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .expect("pool")
            .install(|| direct.coulomb_exchange(&Ctx::new(), density))
            .expect("direct");
        eprintln!(
            "largest chain, debug profile: J+K build {sorted_time:.2?} sorted, \
             {canonical_time:.2?} canonical; the walk alone {sorted_walk:.2?} for \
             {sorted_visits} visits sorted, {canonical_walk:.2?} for {canonical_visits} canonical"
        );
        assert!(
            same_bits(&j, &j_ref) && same_bits(&k, &k_ref),
            "the walks disagree"
        );
        assert!(
            same_bits(&j, &j_one) && same_bits(&k, &k_one),
            "thread count changed the bits"
        );
    }

    /// **The quartets visited grow with the significant quartets, not as
    /// the fourth power**, on chains of 2 to 32 H₂ molecules 9 Å apart in
    /// STO-3G at the default threshold. Per chain: the canonical quartets
    /// that exist, the kets the sorted walk tests (every one it reads, the
    /// failure that ends it included), the kets the canonical walk tests,
    /// and the quartets kept — the last held, bra by bra, to the quartet
    /// test applied to every canonical quartet in the test. The visits obey
    /// the bound the module docs derive, at most twice the kept quartets plus
    /// one per bra pair; the fitted exponents in the molecule count are
    /// printed: about 4 for what exists, 3 for the canonical walk behind the
    /// bra exit, 2 for the sorted walk and for what is kept. The largest
    /// chain's build and walk are timed with both walks (printed, not
    /// asserted), the builds compared bit for bit, and on one thread and
    /// many.
    #[test]
    fn the_quartets_visited_grow_with_the_significant_ones_on_a_separated_chain() {
        let ctx = Ctx::new();
        let mut existing = Vec::new();
        let mut visited_points = Vec::new();
        let mut canonical_points = Vec::new();
        let mut kept_points = Vec::new();
        let mut largest = None;
        for molecules in [2usize, 4, 8, 16, 32] {
            let basis = BasisSet::build("STO-3G", &separated_hydrogens(molecules)).expect("basis");
            let direct = Direct::new(&ctx, &basis, Screening::default()).expect("direct");
            let r = pseudo_random(basis.n_functions(), 61);
            let density = r.axpy(1.0, &r.transpose()).expect("axpy");
            let c = census(&direct, largest_element(&density));
            eprintln!(
                "(H2){molecules} 9 Å/STO-3G τ={:.0e}: {} shell pairs ({} with Q·D_max ≥ τ), \
                 {} canonical quartets, {} visited ({} by the canonical walk), {} kept",
                direct.threshold(),
                c.pairs,
                c.significant_pairs,
                c.quartets,
                c.visited,
                c.canonical_visits,
                c.kept
            );
            assert!(
                c.visited <= 2 * c.kept + c.pairs,
                "{} visits exceed twice the {} kept plus {}",
                c.visited,
                c.kept,
                c.pairs
            );
            if molecules >= 4 {
                let m = molecules as f64;
                existing.push((m, c.quartets as f64));
                visited_points.push((m, c.visited as f64));
                canonical_points.push((m, c.canonical_visits as f64));
                kept_points.push((m, c.kept as f64));
            }
            largest = Some((direct, density));
        }
        let (all, seen, before, kept) = (
            slope(&existing),
            slope(&visited_points),
            slope(&canonical_points),
            slope(&kept_points),
        );
        eprintln!(
            "exponents in the molecule count over (H2)4..32: canonical quartets n^{all:.2}, \
             visited n^{seen:.2} (canonical walk n^{before:.2}), kept n^{kept:.2}"
        );
        assert!(all > 3.8, "the canonical quartets grew as n^{all:.2}");
        assert!(seen < 2.3, "the visits grew as n^{seen:.2}");
        assert!(
            before > seen + 0.5,
            "the canonical walk grew as n^{before:.2}, the sorted walk as n^{seen:.2}"
        );
        let (direct, density) = largest.expect("a chain");
        time_and_compare(&ctx, &direct, &density);
    }

    /// The same handle evaluating one quartet per kernel call: the build as
    /// it was until 2026-11-16.
    fn quartet_at_a_time(direct: &Direct) -> Direct {
        let mut out = direct.clone();
        out.reference = true;
        out
    }

    /// Every builder of a handle on one set of densities, as one list of
    /// matrices: `J` and `K` of a symmetric density (the restricted build),
    /// `J` alone, a two-density pass (the unrestricted build), `K` of a
    /// general and of an antisymmetric density (the stability and response
    /// builds), the response contraction at a fixed density scale of either
    /// sign, `J` and `K` of a small difference density (an incremental
    /// build, where the density factor of the screening is small), and
    /// `G = J − ½K` assembled by [`crate::Repulsion`].
    fn every_build(direct: &Direct, seed: u64) -> Vec<Matrix<f64>> {
        let ctx = Ctx::new();
        let n = direct.nbf();
        let r = pseudo_random(n, seed);
        let symmetric = r.axpy(1.0, &r.transpose()).expect("axpy");
        let antisymmetric = r.axpy(-1.0, &r.transpose()).expect("axpy");
        let general = pseudo_random(n, seed + 2);
        let s = pseudo_random(n, seed + 4);
        let other = s.axpy(1.0, &s.transpose()).expect("axpy");
        let difference = Matrix::zeros(n, n).axpy(1e-7, &other).expect("axpy");

        let (j, k) = direct.coulomb_exchange(&ctx, &symmetric).expect("jk");
        let j_only = direct.coulomb(&ctx, &symmetric).expect("j");
        let (ja, ka, jb, kb) = direct
            .coulomb_exchange_pair(&ctx, &symmetric, &other)
            .expect("pair");
        let k_general = direct.exchange(&ctx, &general).expect("k");
        let k_antisymmetric = direct.exchange(&ctx, &antisymmetric).expect("k");
        let (j_difference, k_difference) = direct.coulomb_exchange(&ctx, &difference).expect("jk");
        let mut all = vec![
            j,
            k,
            j_only,
            ja,
            ka,
            jb,
            kb,
            k_general,
            k_antisymmetric,
            j_difference,
            k_difference,
        ];
        for scale in [0.5, -0.5] {
            for (jr, kr) in direct
                .response(&ctx, &[&general, &symmetric], scale, true, true)
                .expect("response")
            {
                all.push(jr);
                all.push(kr);
            }
        }
        let repulsion = crate::Repulsion::Direct(direct.clone());
        all.push(repulsion.build_g(&ctx, &symmetric).expect("g"));
        all
    }

    fn on_threads<T: Send>(threads: usize, f: impl FnOnce() -> T + Send) -> T {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("pool")
            .install(f)
    }

    fn molecule(atoms: &[(&str, [f64; 3])]) -> Molecule {
        Molecule::new(
            atoms
                .iter()
                .map(|(s, [x, y, z])| Atom::new(s, Point::bohr(*x, *y, *z)).expect("atom"))
                .collect(),
            0,
            1,
        )
        .expect("molecule")
    }

    /// **The batched build is the quartet-at-a-time build bit for bit**: the
    /// family kernel through the held shell-pair list with per-worker
    /// scratch, against one kernel call per quartet with scratch of its own
    /// (the loop until 2026-11-16, kept under `cfg(test)`). Every builder of
    /// [`every_build`], on 1, 2 and 8 threads, with no threshold, the default
    /// one and one that drops many quartets, on:
    ///
    /// * water in cc-pVDZ — oxygen's three `s` and two `p` shells and each
    ///   hydrogen's two `s` shells are families, so units hold several
    ///   tasks and kets are bundled across members; pure `d`;
    /// * water and a distant H₂ in cc-pVDZ, where the screening drops
    ///   quartets and whole bra pairs;
    /// * water in 6-31G*, segmented shells that form no family;
    /// * lithium hydride in cc-pVTZ, with `f` shells and longer families.
    #[test]
    fn the_batched_build_is_the_quartet_at_a_time_build_bit_for_bit() {
        let ctx = Ctx::new();
        let lih = molecule(&[("Li", [0.0, 0.0, 0.0]), ("H", [0.1, 0.2, 3.0])]);
        // Per case: the thresholds, and the thread counts the batched build
        // is run on at the first of them (one thread at the others).
        let cases: [(&str, Molecule, &[f64], &[usize]); 4] = [
            ("cc-pVDZ", water(), &[1e-12, 0.0], &[1, 2, 8]),
            ("cc-pVDZ", water_and_hydrogen(), &[1e-12, 1e-6], &[1, 2, 8]),
            ("6-31G*", water(), &[1e-12], &[2]),
            ("cc-pVTZ", lih, &[1e-12], &[8]),
        ];
        for (basis_name, mol, thresholds, pools) in cases {
            let basis = BasisSet::build(basis_name, &mol).expect("basis");
            for (index, &threshold) in thresholds.iter().enumerate() {
                let direct = Direct::new(&ctx, &basis, Screening { threshold }).expect("direct");
                let reference = quartet_at_a_time(&direct);
                let expected = every_build(&reference, 71);
                assert!(
                    expected
                        .iter()
                        .all(|m| m.as_slice().iter().all(|v| v.is_finite())),
                    "{basis_name} τ={threshold:e}: the reference is not finite"
                );
                let pools: &[usize] = if index == 0 { pools } else { &[1] };
                for &threads in pools {
                    let built = on_threads(threads, || every_build(&direct, 71));
                    assert_eq!(built.len(), expected.len());
                    for (matrix, (a, b)) in built.iter().zip(&expected).enumerate() {
                        assert!(
                            same_bits(a, b),
                            "{basis_name} τ={threshold:e}, {threads} threads: matrix {matrix} \
                             differs from the quartet-at-a-time build"
                        );
                    }
                }
            }
        }
    }

    /// **A run of tasks gives each task the accumulators it has alone**:
    /// [`Direct::task_partials`] over runs that cut the task list anywhere —
    /// through the middle of a family pair's members included — against the
    /// quartet-at-a-time handle's partials for the whole list, task by task
    /// and bit for bit, on water in cc-pVDZ with two densities.
    #[test]
    fn a_run_of_tasks_keeps_each_tasks_bits() {
        use super::tasks::Parts;
        let ctx = Ctx::new();
        let (direct, _, n) = fixture();
        let reference = quartet_at_a_time(&direct);
        let r = pseudo_random(n, 101);
        let symmetric = r.axpy(1.0, &r.transpose()).expect("axpy");
        let general = pseudo_random(n, 103);
        let densities = [&symmetric, &general];
        let count = direct.task_count();
        let expected = reference
            .task_partials(&ctx, &densities, Parts::BOTH, 0..count)
            .expect("reference");
        assert!(expected.iter().any(Option::is_some));
        for cuts in [
            vec![0, count],
            vec![0, 1, 2, 5, 11, 40, count],
            vec![0, 7, 64, count],
        ] {
            let mut built = Vec::new();
            for run in cuts.windows(2) {
                built.extend(
                    direct
                        .task_partials(&ctx, &densities, Parts::BOTH, run[0]..run[1])
                        .expect("partials"),
                );
            }
            assert_eq!(built.len(), expected.len());
            for (task, (a, b)) in built.iter().zip(&expected).enumerate() {
                let bits = |partial: &Option<super::tasks::Partial>| {
                    partial
                        .as_ref()
                        .map(|p| p.values().map(f64::to_bits).collect::<Vec<_>>())
                };
                assert_eq!(bits(a), bits(b), "cuts {cuts:?}: task {task} differs");
            }
        }
    }

    /// **The density-weighted build keeps its bits, bounds and counts**:
    /// [`crate::screening::run`] through the batched evaluation against the
    /// quartet-at-a-time one, on water and a distant H₂ in cc-pVDZ with two
    /// densities, for each choice of matrices, at thresholds that skip
    /// nothing, some and most quartets, on 1, 2 and 8 threads.
    #[test]
    fn the_density_weighted_build_keeps_its_bits() {
        use crate::screening::{Build, DensityScreening, run};
        let ctx = Ctx::new();
        let basis = BasisSet::build("cc-pVDZ", &water_and_hydrogen()).expect("basis");
        let direct = Direct::new(&ctx, &basis, Screening::default()).expect("direct");
        let reference = quartet_at_a_time(&direct);
        let n = basis.n_functions();
        let r = pseudo_random(n, 111);
        let symmetric = r.axpy(1.0, &r.transpose()).expect("axpy");
        // A density confined to the water, so whole blocks of it vanish and
        // the weighted tests tell Coulomb from exchange.
        let mut local = pseudo_random(n, 113);
        for a in 0..n {
            for b in 0..n {
                if a >= 24 || b >= 24 {
                    local.set(a, b, 0.0);
                }
            }
        }
        let densities = [&symmetric, &local];
        let mut skipped = false;
        for threshold in [1e-300, 1e-10, 1e-6, 1e-3] {
            for build in [Build::Both, Build::Coulomb, Build::Exchange] {
                let screening = DensityScreening { threshold };
                let expected = run(&ctx, &reference, &densities, build, screening).expect("run");
                skipped |= expected.counts.evaluated < expected.counts.quartets;
                for threads in [1, 2, 8] {
                    let built = on_threads(threads, || {
                        run(&Ctx::new(), &direct, &densities, build, screening)
                    })
                    .expect("run");
                    assert_eq!(built.counts, expected.counts);
                    for (a, b) in built.contractions.iter().zip(&expected.contractions) {
                        assert!(
                            same_bits(&a.coulomb, &b.coulomb)
                                && same_bits(&a.exchange, &b.exchange)
                                && same_bits(&a.coulomb_bound, &b.coulomb_bound)
                                && same_bits(&a.exchange_bound, &b.exchange_bound),
                            "τ={threshold:e}, {build:?}, {threads} threads: the weighted \
                             builds disagree"
                        );
                    }
                }
            }
        }
        assert!(skipped, "no threshold skipped a quartet");
    }

    /// **A range-separated handle keeps its bits too**: the batched
    /// evaluation over the attenuated operators is the quartet-at-a-time
    /// one, on water in cc-pVDZ.
    #[test]
    fn the_batched_build_keeps_the_bits_of_an_attenuated_operator() {
        let ctx = Ctx::new();
        let basis = BasisSet::build("cc-pVDZ", &water()).expect("basis");
        for interaction in [Interaction::LongRange(0.4), Interaction::ShortRange(0.4)] {
            let direct = Direct::with_interaction(&ctx, &basis, Screening::default(), interaction)
                .expect("direct");
            let expected = every_build(&quartet_at_a_time(&direct), 83);
            let built = every_build(&direct, 83);
            for (index, (a, b)) in built.iter().zip(&expected).enumerate() {
                assert!(same_bits(a, b), "{interaction:?}: matrix {index} differs");
            }
        }
    }

    /// The pricing covers what a handle holds and what a build allocates:
    /// the basis-only quote is at least the handle's own figures, and the
    /// handle's shell-pair list is counted.
    #[test]
    fn the_quote_covers_the_handle_and_one_build() {
        let ctx = Ctx::new();
        let basis = BasisSet::build("cc-pVDZ", &water()).expect("basis");
        let direct = Direct::new(&ctx, &basis, Screening::default()).expect("direct");
        let n = basis.n_functions() as u64;
        for densities in [1, 2] {
            let quote = MdEngine::direct_execution_bytes(&ctx, &basis, densities).expect("quote");
            let actual = direct.held_bytes() + direct.build_bytes(densities);
            assert!(
                quote >= actual,
                "{densities} densities: quoted {quote} below {actual}"
            );
            // The group of task accumulators dominates and is in both.
            let pairs = (basis.n_shells() * (basis.n_shells() + 1) / 2).min(GROUP) as u64;
            assert!(direct.build_bytes(densities) >= pairs * 2 * densities as u64 * n * n * 8);
        }
        assert!(direct.held_bytes() > direct.pair_data.bytes());
        assert!(direct.pair_data.bytes() > 0);
    }

    /// Where one `J`+`K` build's time goes, stage by stage, for the batched
    /// evaluation and for the quartet-at-a-time reference — printed, not
    /// asserted, and ignored by default: it is a measurement, run in an
    /// optimized build on a molecule of the caller's choice.
    ///
    /// ```text
    /// QEMICORE_PROFILE_XYZ=tools/perf-bench/inputs/alanine-dipeptide.xyz \
    /// RAYON_NUM_THREADS=1 cargo test --release -p qemicore-ints --lib \
    ///     direct::tests::profile_of_one_build -- --ignored --nocapture
    /// ```
    ///
    /// The geometry is an XYZ body in ångström (default: water); the basis
    /// is `QEMICORE_PROFILE_BASIS` (default cc-pVDZ). Each stage is run on
    /// the current pool over the build's own task list: the ket walk, the
    /// kernel alone (no digestion), the digestion alone (every kept quartet's
    /// block replaced by a constant one), and the accumulators' allocation
    /// and fold. The stages overlap in loop control and do not sum exactly
    /// to the build.
    #[test]
    #[ignore = "a timing measurement for an optimized build"]
    #[allow(
        clippy::too_many_lines,
        reason = "one measurement: the counts, each stage and the two builds share their setup"
    )]
    fn profile_of_one_build() {
        use std::hint::black_box;
        use std::time::Instant;

        let xyz = std::env::var("QEMICORE_PROFILE_XYZ").map_or_else(
            |_| "O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587".to_owned(),
            |path| std::fs::read_to_string(path).expect("read xyz"),
        );
        let basis_name =
            std::env::var("QEMICORE_PROFILE_BASIS").unwrap_or_else(|_| "cc-pVDZ".to_owned());
        let atoms = xyz
            .lines()
            .filter_map(|line| {
                let f: Vec<&str> = line.split_whitespace().collect();
                (f.len() == 4).then(|| {
                    let c: Vec<f64> = f[1..].iter().map(|v| v.parse().expect("number")).collect();
                    Atom::new(f[0], Point::angstrom(c[0], c[1], c[2])).expect("atom")
                })
            })
            .collect();
        let mol = Molecule::new(atoms, 0, 1).expect("molecule");
        let basis = BasisSet::build(&basis_name, &mol).expect("basis");
        let ctx = Ctx::new();
        let start = Instant::now();
        let direct = Direct::new(&ctx, &basis, Screening::default()).expect("direct");
        let handle = start.elapsed();
        let reference = quartet_at_a_time(&direct);
        let (n, ns) = (direct.nbf, basis.shells.len());
        // The density of `examples/direct_timing.rs`.
        let mut density = Matrix::zeros(n, n);
        for i in 0..n {
            for j in 0..=i {
                let wave = ((i * 31 + j * 17) as f64 * 0.37).sin();
                let v = if i == j {
                    1.0 + 0.2 * wave
                } else {
                    0.3 * wave / (1.0 + (i - j) as f64).sqrt()
                };
                density.set(i, j, v);
                density.set(j, i, v);
            }
        }
        let flat = vec![row_major(&density)];
        let dmax = density_bound(&flat);
        let tau = direct.threshold();
        let tasks = direct.bra_tasks();
        let both = Want {
            coulomb: true,
            exchange: true,
        };
        let neither = Want {
            coulomb: false,
            exchange: false,
        };
        let seconds = |f: &mut dyn FnMut()| {
            let start = Instant::now();
            f();
            start.elapsed().as_secs_f64()
        };

        // Counts.
        let c = census(&direct, dmax);
        let mut found = Vec::new();
        let mut bras_kept = 0;
        let mut functions_kept = 0u64;
        for &(i, j) in &tasks {
            direct.kets((i, j), dmax, tau, &mut found);
            bras_kept += usize::from(!found.is_empty());
            for &ket in &found {
                let (k, l) = direct.pairs[ket];
                functions_kept += [i, j, k, l]
                    .iter()
                    .map(|&s| basis.shells[s].size() as u64)
                    .product::<u64>();
            }
        }
        let primitive = |runs: &mut dyn Iterator<Item = &[(usize, usize)]>| {
            let (mut shared, mut separate, mut calls) = (0u64, 0u64, 0u64);
            let mut found = Vec::new();
            for run in runs {
                for unit in direct.units(run) {
                    let mut by_ket: std::collections::BTreeMap<usize, Vec<(usize, usize)>> =
                        std::collections::BTreeMap::new();
                    let (i0, j0) = run[unit[0]];
                    let data = &*direct.pair_data;
                    let (fa, fb) = (data.family_of(i0), data.family_of(j0));
                    for &position in &unit {
                        let (i, j) = run[position];
                        direct.kets((i, j), dmax, tau, &mut found);
                        for &ket in &found {
                            let (k, l) = direct.pairs[ket];
                            let (fc, fd) = (data.family_of(k), data.family_of(l));
                            by_ket
                                .entry(ShellPairs::pair_index(fc, fd))
                                .or_default()
                                .push((data.member(fa, fb, i, j), data.member(fc, fd, k, l)));
                        }
                    }
                    for (ket, combos) in by_ket {
                        let (a, b) =
                            data.primitive_quartets(ShellPairs::pair_index(fa, fb), ket, &combos);
                        shared += a;
                        separate += b;
                        calls += 1;
                    }
                }
            }
            (shared, separate, calls)
        };
        let (grouped, separate, grouped_calls) = primitive(&mut tasks.chunks(GROUP));
        let (whole, _, whole_calls) = primitive(&mut std::iter::once(&tasks[..]));
        eprintln!(
            "{basis_name}: {n} functions, {ns} shells, {} threads; handle {:.3} s, holds {} kB \
             ({} kB shell-pair list)",
            rayon::current_num_threads(),
            handle.as_secs_f64(),
            direct.held_bytes() / 1024,
            direct.pair_data.bytes() / 1024,
        );
        eprintln!(
            "quartets: {} canonical, {} visited by the walk, {} kept ({} function quartets) \
             under {bras_kept} of {} bra pairs",
            c.quartets,
            c.visited,
            c.kept,
            functions_kept,
            tasks.len()
        );
        eprintln!(
            "primitive quartets: {separate} one shell quartet at a time; {grouped} in \
             {grouped_calls} kernel calls as the build bundles them (units inside groups of \
             {GROUP}); {whole} in {whole_calls} calls with every family pair's members together"
        );

        // Stages.
        let walk = seconds(&mut || {
            tasks.par_iter().for_each(|&pair| {
                let mut found = Vec::new();
                black_box(direct.kets(pair, dmax, tau, &mut found));
            });
        });
        let kernel_reference = seconds(&mut || {
            tasks.par_iter().for_each(|&(i, j)| {
                let mut found = Vec::new();
                direct.kets((i, j), dmax, tau, &mut found);
                for &ket in &found {
                    let (k, l) = direct.pairs[ket];
                    let s = &basis.shells;
                    black_box(eri_block_with(
                        Interaction::Coulomb,
                        &s[i],
                        &s[j],
                        &s[k],
                        &s[l],
                    ));
                }
            });
        });
        let kernel_batched = seconds(&mut || {
            for group in tasks.chunks(GROUP) {
                black_box(
                    direct
                        .partials(&ctx, group, &flat, neither, dmax, tau)
                        .expect("kernel"),
                );
            }
        });
        let ones = vec![1.0; direct.max_shell.pow(4)];
        let digestion = seconds(&mut || {
            tasks.par_iter().for_each(|&(i, j)| {
                let mut found = Vec::new();
                direct.kets((i, j), dmax, tau, &mut found);
                if found.is_empty() {
                    return;
                }
                let mut acc = direct.accumulators(1, both);
                let mut scratch = Scratch::new(direct.max_shell, 1);
                for &ket in &found {
                    let (k, l) = direct.pairs[ket];
                    let quartet = [i, j, k, l];
                    let length: usize = quartet.iter().map(|&s| basis.shells[s].size()).product();
                    direct.digest_block(
                        &ones[..length],
                        quartet,
                        &flat,
                        both,
                        &mut acc,
                        &mut scratch,
                    );
                }
                black_box(acc);
            });
        });
        let fold_only = seconds(&mut || {
            let mut out: Vec<Vec<f64>> = (0..2).map(|_| vec![0.0; n * n]).collect();
            for group in tasks.chunks(GROUP) {
                let partials: Vec<Option<Vec<Vec<f64>>>> = group
                    .par_iter()
                    .map(|&pair| {
                        let mut found = Vec::new();
                        direct.kets(pair, dmax, tau, &mut found);
                        (!found.is_empty()).then(|| direct.accumulators(1, both))
                    })
                    .collect();
                fold_group(&mut out, &partials, both);
            }
            black_box(out);
        });
        let build = |handle: &Direct| {
            let mut best = f64::INFINITY;
            let mut bits = 0u64;
            for _ in 0..2 {
                let start = Instant::now();
                let (j, k) = handle.coulomb_exchange(&ctx, &density).expect("jk");
                best = best.min(start.elapsed().as_secs_f64());
                bits = j
                    .as_slice()
                    .iter()
                    .chain(k.as_slice())
                    .fold(0xcbf2_9ce4_8422_2325_u64, |h, v| {
                        (h ^ v.to_bits()).wrapping_mul(0x0000_0100_0000_01b3)
                    });
            }
            (best, bits)
        };
        let (batched, batched_bits) = build(&direct);
        let (old, old_bits) = build(&reference);
        eprintln!("stage                      reference    batched   (seconds, wall)");
        eprintln!("ket walk                   {walk:9.3}  {walk:9.3}");
        eprintln!("kernel alone               {kernel_reference:9.3}  {kernel_batched:9.3}");
        eprintln!("digestion alone            {digestion:9.3}  {digestion:9.3}");
        eprintln!("allocation and fold        {fold_only:9.3}  {fold_only:9.3}");
        eprintln!("one J+K build              {old:9.3}  {batched:9.3}");
        eprintln!("bits: reference {old_bits:016x}, batched {batched_bits:016x}");
        for densities in [1, 2] {
            eprintln!(
                "{densities} densities: a build holds {} kB with the handle's {} kB; quoted \
                 from the basis alone, {} kB",
                direct.build_bytes(densities) / 1024,
                direct.held_bytes() / 1024,
                MdEngine::direct_execution_bytes(&ctx, &basis, densities).expect("quote") / 1024
            );
        }
        assert_eq!(old_bits, batched_bits);
    }

    /// A cancelled context and a mismatched density are refused.
    #[test]
    fn refusals() {
        let (direct, _, n) = fixture();
        let ctx = Ctx::new();
        assert!(matches!(
            direct.coulomb(&ctx, &Matrix::zeros(n + 1, n + 1)),
            Err(QError::Numeric { .. })
        ));
        ctx.cancel_token().cancel();
        assert!(direct.coulomb(&ctx, &Matrix::zeros(n, n)).is_err());
    }
}
