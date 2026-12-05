//! McMurchie–Davidson integrals for general angular momentum.
//!
//! The scheme rests on one identity: a product of two Cartesian Gaussians is a
//! finite sum of *Hermite* Gaussians centred on the product centre,
//!
//! ```text
//! G_i(x;a,A) G_j(x;b,B) = Σ_{t=0}^{i+j} E_t^{ij} Λ_t(x;p,P)
//! ```
//!
//! Hermite Gaussians integrate against the Coulomb operator in closed form, so
//! every integral becomes a contraction of expansion coefficients `E` with
//! Hermite Coulomb integrals `R`. Both obey simple recurrences, which is what
//! makes arbitrary `l` no harder to write than `l = 0` — only more expensive.
//!
//! # Recurrences
//!
//! ```text
//! E_0^{00} = exp(-mu X_AB^2),           mu = ab/p,  p = a+b
//! E_t^{i+1,j} = (1/2p) E_{t-1}^{ij} + X_PA E_t^{ij} + (t+1) E_{t+1}^{ij}
//! E_t^{i,j+1} = (1/2p) E_{t-1}^{ij} + X_PB E_t^{ij} + (t+1) E_{t+1}^{ij}
//!
//! R^n_{000} = (-2p)^n F_n(p |PC|^2)
//! R^n_{t+1,u,v} = t R^{n+1}_{t-1,u,v} + X_PC R^{n+1}_{t,u,v}      (and likewise u, v)
//! ```
//!
//! # Relationship to the s-only engine
//!
//! [`super::s_only::SOnlyEngine`] implements the same integrals for `l = 0` in
//! closed form, by a completely different route. It is kept precisely so the two
//! can be cross-checked: agreement between an independent closed form and the
//! general recurrence is real evidence, where a single implementation agreeing
//! with itself is none. See `agrees_with_the_s_only_engine`.
//!
//! # Cost
//!
//! Measured, because the profile was not what it looked like: integral
//! generation was 82% of a single-point calculation, not the Fock build. Three
//! changes took it from 3.1 s to 0.25 s at 56 basis functions (~12x):
//!
//! 1. **`E` tables hoisted out of the primitive loops.** The `cd` tables were
//!    built inside the `ab` loops, so each was rebuilt `n_a · n_b` times —
//!    nine-fold redundant for three-primitive contractions. They depend only on
//!    their own pair, so they hoist entirely (`pair_data`).
//! 2. **Scratch reuse.** The `R` table and Boys ladder were heap-allocated per
//!    *primitive quartet*, which put the allocator in the innermost loop. Both
//!    are now caller-owned buffers sized once per shell quartet.
//! 3. **Parallel shell quartets.** The surviving quartets are enumerated in a
//!    fixed index order, sorted heaviest-first, batched by the bytes their
//!    blocks occupy and evaluated in parallel; every slot of the array has
//!    exactly one writer, so the determinism contract is
//!    untouched whatever the order or the batching.
//!
//! Since then the contraction has been done in two steps (the ket sum once per
//! ket pair, then a short bra dot product), the Boys ladder comes from a table,
//! the `R` table is neither reallocated nor zeroed per primitive quartet, and
//! the quartet batches are packed by their bytes. What remains: the full
//! `nbf^4` array is still stored, which caps the comfortable size near 100
//! basis functions (800 MB) — not a hard limit but the point where the O(n^4)
//! build time, rather than the memory, stops being pleasant. The hard ceiling
//! is the memory budget's: about 150 functions at the 4 GiB default
//! (`DEFAULT_MEMORY_GIB`), above which the allocation is refused. That is
//! answered by the density-fitted Fock builds (`crate::rij`, opt-in through
//! `engine.fock = "df"`) and, in time, by an integral-direct path, rather than
//! by tuning this array further.

use rayon::prelude::*;

use qemicore_basis::{BasisSet, Shell, shell::double_factorial_odd};
use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_mol::{Molecule, Point};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::dual::{Certificate, Real};

use crate::boys::boys_ladder_real_into;
use crate::engine::{
    Derivative, EriKernel, IntegralEngine, OneElectronOperator, Screening, eri_index,
};

/// Schwarz bounds per shell pair: `sqrt(max |(ij|ij)|)` over each block.
///
/// Parallel over pairs and still deterministic: each pair's bound is a pure
/// function of that pair alone — no accumulation crosses pairs — and the
/// writeback walks the materialized pair list in its fixed order. This phase
/// used to be serial and uncancellable, which for a large basis put the
/// longest pre-SCF stretch outside the cancel token's reach.
pub(crate) fn schwarz_bounds(ctx: &Ctx, basis: &BasisSet, ns: usize) -> Result<Vec<f64>> {
    schwarz_bounds_with(ctx, basis, ns, Interaction::Coulomb)
}

/// [`schwarz_bounds`] for any of the operators of [`Interaction`].
///
/// The inequality `|(ij|kl)| ≤ √(ij|ij) √(kl|kl)` needs only a positive
/// definite kernel, which all three are: the Fourier transforms of `1/r`,
/// `erf(ωr)/r` and `erfc(ωr)/r` are `4π/k²`, `(4π/k²) e^{−k²/4ω²}` and
/// `(4π/k²)(1 − e^{−k²/4ω²})`, each positive for every `k`. The bounds are the
/// operator's own diagonal, not the Coulomb one.
pub(crate) fn schwarz_bounds_with(
    ctx: &Ctx,
    basis: &BasisSet,
    ns: usize,
    interaction: Interaction,
) -> Result<Vec<f64>> {
    ctx.check_cancelled()?;
    let pairs: Vec<(usize, usize)> = (0..ns).flat_map(|i| (0..=i).map(move |j| (i, j))).collect();
    let pair_bounds: Vec<f64> = pairs
        .par_iter()
        .map(|&(i, j)| {
            let block = eri_block_with(
                interaction,
                &basis.shells[i],
                &basis.shells[j],
                &basis.shells[i],
                &basis.shells[j],
            );
            block.iter().fold(0.0_f64, |m, v| m.max(v.abs())).sqrt()
        })
        .collect();
    ctx.check_cancelled()?;
    let mut bounds = vec![0.0; ns * ns];
    for (&(i, j), &bound) in pairs.iter().zip(&pair_bounds) {
        bounds[i * ns + j] = bound;
        bounds[j * ns + i] = bound;
    }
    Ok(bounds)
}

/// Scratch a quartet batch may occupy, in bytes.
///
/// Batches are packed by the bytes their blocks actually occupy — heaviest
/// quartets first, so a batch of `ffff` blocks holds a few hundred and a batch
/// of `ssss` blocks millions — up to this target. Packing by the *largest*
/// block instead, as this did until 2026-09-02, gave two hundred batches on a
/// cc-pVTZ triatomic where three suffice, and every batch ends in two barriers
/// the pool idles at: a sixth of the build's thread time was spent waiting.
///
/// A memory knob only: quartets are independent and every slot has exactly one
/// writer, so neither the order nor the batching can reach the numbers.
/// It is derived from the basis — a property of the problem —
/// never from the machine.
const QUARTET_SCRATCH_BYTES: usize = 32 << 20;

/// Highest angular momentum this engine accepts.
///
/// Not a limitation of the algorithm — the recurrences are general — but a
/// bound on the fixed-size scratch below, and a guard against a basis file
/// asking for something absurd.
pub const MAX_ANGULAR_MOMENTUM: u32 = 6;

/// The general-angular-momentum native engine.
#[derive(Debug, Clone, Copy, Default)]
pub struct MdEngine;

mod momentum_potential;
pub(crate) use momentum_potential::momentum_potential_at;
mod momentum_position;
pub(crate) use momentum_position::momentum_position_at;
mod momentum_second_moment;
pub(crate) use momentum_second_moment::second_moment_rkb_at;
mod gaussian_nucleus;
pub(crate) use gaussian_nucleus::gaussian_nuclear_at;
mod site_potential;
#[cfg(test)]
pub(crate) use site_potential::site_blocks;
pub(crate) use site_potential::{
    SiteScratch, cartesian_weights, site_density_into, site_derivative_blocks, site_weighted_into,
};
pub mod canonical_eri;
mod directional_moment;
mod family;
pub(crate) mod london_eri;
pub(crate) mod magnetic;
pub(crate) mod matrix_form;
pub use matrix_form::ClassProfile;
pub(crate) mod point_potential;
pub(crate) mod spin_orbit;
pub(crate) mod three_centre;
mod workspace;
pub(crate) use directional_moment::moment_at;

// The Gaussian-geminal seeds of `crate::f12`.
pub(crate) mod geminal;

pub(crate) fn potential_workspace_bytes(ctx: &Ctx, basis: &BasisSet, points: usize) -> Result<u64> {
    workspace::one_electron::potential_bytes(ctx, basis, points)
}

impl MdEngine {
    /// Construct the engine.
    #[must_use]
    pub fn new() -> Self {
        Self
    }

    /// Conservative simultaneous logical-buffer peak for native dense ERI values.
    ///
    /// Includes the returned tensor, work lists, Cartesian/pure transforms and
    /// recurrence buffers. All ordered quartet kernels are priced as concurrent,
    /// independently of screening, batching and worker count; this is not a
    /// minimum-memory estimate. Caller-owned inputs and subsequent SCF work are
    /// additional. This quotes storage; callers must reserve it for its lifetime.
    /// It does not bound arbitrary integral engines, derivatives or process RSS.
    ///
    /// # Errors
    /// Refuses malformed native bases, checked size overflow and cancellation.
    pub fn eri_dense_workspace_bytes(ctx: &Ctx, basis: &BasisSet) -> Result<u64> {
        workspace::bytes(ctx, basis)
    }

    /// Execution-aware logical-buffer peak of the native dense value path when
    /// it runs on the current rayon pool (`rayon::current_num_threads()` at
    /// the call: quote inside the pool that will run the integrals).
    ///
    /// Prices the returned tensor, quartet list and batch bookkeeping, the
    /// retained blocks of one batch, and one quartet kernel per worker — a
    /// kernel frees its scratch when it returns its block, so the kernels of
    /// different quartets are not live at once beyond the worker count.
    /// Never above [`Self::eri_dense_workspace_bytes`], which prices every
    /// ordered quartet's kernel as concurrent and stays the worker-independent
    /// ceiling. Caller-owned inputs and subsequent SCF work are additional; it
    /// does not bound other engines, derivatives or process RSS.
    ///
    /// # Errors
    /// Refuses malformed native bases, checked size overflow and cancellation.
    pub fn eri_dense_execution_bytes(ctx: &Ctx, basis: &BasisSet) -> Result<u64> {
        workspace::execution_bytes(ctx, basis, rayon::current_num_threads())
    }

    /// Execution-aware logical-buffer peak of the native packed value path
    /// ([`IntegralEngine::eri_packed`]) on the current rayon pool.
    ///
    /// The same quartet list, batch scratch, family-pair data and per-worker
    /// kernels as [`Self::eri_dense_execution_bytes`] — the two paths share
    /// their evaluation and differ only in the writer — with the returned
    /// array priced at its `n(n+1)/2 · (n(n+1)/2 + 1)/2` packed values
    /// instead of `n⁴`. Never above the dense quote. The full array a
    /// consumer may later unpack from it ([`crate::PackedEri::full`]) is
    /// that consumer's to price.
    ///
    /// # Errors
    /// Refuses malformed native bases, checked size overflow and cancellation.
    pub fn eri_packed_execution_bytes(ctx: &Ctx, basis: &BasisSet) -> Result<u64> {
        workspace::packed_execution_bytes(ctx, basis, rayon::current_num_threads())
    }

    /// Logical-buffer peak of the integral-direct route
    /// ([`crate::direct::Direct`]) for a basis, before any handle is built:
    /// the handle's own data — Schwarz bounds, the sorted ket list and the
    /// shell-pair list with every family pair's primitive data — and one
    /// build over `densities` densities on the current rayon pool: the
    /// densities' row-major copies, the build's accumulators and returned
    /// matrices, [`crate::direct::GROUP`] task accumulator sets, and one
    /// worker's scratch per thread (the family kernel's intermediates, the
    /// blocks of one bra family pair against one ket family, the digestion
    /// sub-blocks and a family pair's kept-ket lists).
    ///
    /// An upper bound on what [`crate::direct::Direct::held_bytes`] and
    /// [`crate::direct::Direct::build_bytes`] report for the handle once it
    /// exists: the shell-pair list is priced before the primitive-pair
    /// cutoff thins it. Caller-owned densities and whatever the SCF holds
    /// beside the build are additional; not a process RSS bound.
    ///
    /// # Errors
    /// Refuses malformed native bases, checked size overflow and cancellation.
    pub fn direct_execution_bytes(ctx: &Ctx, basis: &BasisSet, densities: usize) -> Result<u64> {
        workspace::direct_bytes(ctx, basis, densities, rayon::current_num_threads())
    }

    /// One worker's kernel scratch and block buffer in an integral-direct
    /// build: the part of [`Self::direct_execution_bytes`] a handle prices
    /// once and multiplies by the pool size per build.
    pub(crate) fn direct_worker_bytes(ctx: &Ctx, basis: &BasisSet) -> Result<u64> {
        workspace::direct_worker_bytes(ctx, basis)
    }

    /// Conservative logical-buffer peak for one native overlap, kinetic or
    /// point-nuclear-attraction matrix, including its returned values.
    ///
    /// Prices shell-pair transforms, kinetic Hermite headroom, nuclear recurrence
    /// buffers and `nuclei` nuclear records. All ordered shell pairs are priced
    /// together, although this value path evaluates them serially. The quote is
    /// independent of primitive count because these kernels reuse scratch across
    /// primitive pairs. Caller-owned inputs and other retained matrices are
    /// additional. Callers must reserve the quote for the evaluation's lifetime.
    /// It does not cover moments, derivatives, other engines or process RSS.
    ///
    /// # Errors
    /// Refuses malformed native bases, checked size overflow and cancellation.
    pub fn core_one_electron_workspace_bytes(
        ctx: &Ctx,
        basis: &BasisSet,
        nuclei: usize,
    ) -> Result<u64> {
        workspace::one_electron::bytes(ctx, basis, nuclei)
    }

    /// Conservative logical-buffer peak for one native f64 dipole matrix.
    ///
    /// Covers any Cartesian axis, the returned matrix, shell offsets, Cartesian
    /// components, Hermite tables and pure transforms. It reuses the core
    /// one-electron bound with zero nuclear records: the kinetic tables are
    /// taller than the dipole tables, and the same transform buffers suffice.
    /// All ordered shell pairs are priced together despite serial evaluation;
    /// primitive pairs reuse scratch. This is deliberately not a minimum quote.
    ///
    /// Other retained matrices (including the other two dipole axes), inputs,
    /// response/provider scratch and process RSS are not included. The caller
    /// must reserve the quote and retain admission for its output's lifetime.
    /// This does not change integral evaluation or cover higher moments,
    /// derivatives, generic scalar types or other engines.
    ///
    /// # Errors
    /// Refuses malformed native bases, checked size overflow and cancellation.
    pub fn dipole_workspace_bytes(ctx: &Ctx, basis: &BasisSet) -> Result<u64> {
        workspace::one_electron::bytes(ctx, basis, 0)
    }

    /// Conservative native f64 value workspace for one electric-moment matrix
    /// of any supported rank (one through twelve), including its output.
    ///
    /// The core quote's taller kinetic tables and unused nuclear recurrence
    /// allowance also dominate the two rank-plus-one Hermite moment vectors.
    /// Shell-pair transforms, components and offsets are included; primitive
    /// pairs and Cartesian directions reuse scratch serially. Callers must
    /// retain admission until the returned matrix is no longer needed.
    /// Geometry/basis copies, borrowed densities, other engines, derivatives,
    /// generic scalars and process RSS are outside this bound.
    ///
    /// # Errors
    /// Refuses malformed bases, checked storage overflow and cancellation.
    pub fn moment_workspace_bytes(ctx: &Ctx, basis: &BasisSet) -> Result<u64> {
        workspace::one_electron::bytes(ctx, basis, 0)
    }
}

// ─────────────────────────────────────────────────────────────────────────
// Hermite expansion coefficients
// ─────────────────────────────────────────────────────────────────────────

/// Table of `E_t^{ij}` for one Cartesian direction.
///
/// Indexed `[i][j][t]` with `i <= li`, `j <= lj`, `t <= li+lj`.
struct ETable<R = f64> {
    lj: usize,
    tdim: usize,
    data: Vec<R>,
}

impl<R: Real> ETable<R> {
    fn get(&self, i: usize, j: usize, t: usize) -> R {
        self.data[(i * (self.lj + 1) + j) * self.tdim + t]
    }

    /// `E_t` with `t` allowed past the table, where it is zero: `E_t^{ij}`
    /// vanishes for `t > i + j`, and an `s`–`s` table stops at `t = 1`.
    fn get_or_zero(&self, i: usize, j: usize, t: usize) -> R {
        if t < self.tdim {
            self.get(i, j, t)
        } else {
            R::ZERO
        }
    }

    fn set(&mut self, i: usize, j: usize, t: usize, value: R) {
        let idx = (i * (self.lj + 1) + j) * self.tdim + t;
        self.data[idx] = value;
    }
}

/// Build the `E` table for one direction.
///
/// `dist` is `A - B`; `pa` and `pb` are `P - A` and `P - B`.
fn e_table<R: Real>(li: usize, lj: usize, a: f64, b: f64, dist: R) -> ETable<R> {
    let p = a + b;
    let mu = a * b / p;
    let pa = R::from_f64(-(b / p)) * dist; // P - A, with P = (aA+bB)/p
    let pb = R::from_f64(a / p) * dist; // P - B
    e_table_shifted(li, lj, p, pa, pb, (R::from_f64(-mu) * dist * dist).exp())
}

/// Expand `(x-A)^i (x-B)^j exp(−p(x-P)²)` in Hermite Gaussians about P.
/// Explicit shifts also allow a third Gaussian to move P off the A–B line.
/// `seed` carries the one-dimensional product prefactor (or one when the
/// three-dimensional prefactor is applied separately).
fn e_table_shifted<R: Real>(li: usize, lj: usize, p: f64, pa: R, pb: R, seed: R) -> ETable<R> {
    let tdim = li + lj + 2; // one slot of headroom so t+1 never runs off the end

    let mut e = ETable {
        lj,
        tdim,
        data: vec![R::ZERO; (li + 1) * (lj + 1) * tdim],
    };
    e.set(0, 0, 0, seed);

    // Increment i at j = 0.
    for i in 1..=li {
        for t in 0..=i {
            let lower = if t == 0 {
                R::ZERO
            } else {
                e.get(i - 1, 0, t - 1)
            };
            let value = lower / R::from_f64(2.0 * p)
                + pa * e.get(i - 1, 0, t)
                + R::from_f64(t as f64 + 1.0) * e.get(i - 1, 0, t + 1);
            e.set(i, 0, t, value);
        }
    }

    // Then increment j for every i.
    for j in 1..=lj {
        for i in 0..=li {
            for t in 0..=(i + j) {
                let lower = if t == 0 {
                    R::ZERO
                } else {
                    e.get(i, j - 1, t - 1)
                };
                let value = lower / R::from_f64(2.0 * p)
                    + pb * e.get(i, j - 1, t)
                    + R::from_f64(t as f64 + 1.0) * e.get(i, j - 1, t + 1);
                e.set(i, j, t, value);
            }
        }
    }
    e
}

// ─────────────────────────────────────────────────────────────────────────
// Hermite Coulomb integrals
// ─────────────────────────────────────────────────────────────────────────

/// Table of `R^n_{tuv}` for `n + t + u + v <= tmax`.
struct RTable<R = f64> {
    dim: usize,
    data: Vec<R>,
}

impl<R: Real> RTable<R> {
    fn index(&self, n: usize, t: usize, u: usize, v: usize) -> usize {
        ((n * self.dim + t) * self.dim + u) * self.dim + v
    }

    fn get(&self, n: usize, t: usize, u: usize, v: usize) -> R {
        self.data[self.index(n, t, u, v)]
    }

    fn set(&mut self, n: usize, t: usize, u: usize, v: usize, value: R) {
        let idx = self.index(n, t, u, v);
        self.data[idx] = value;
    }
}

/// Fill an existing [`RTable`] and Boys buffer, allocating nothing.
///
/// `tmax` is fixed for a whole shell quartet while the table is rebuilt for
/// every primitive quartet — up to `n_a·n_b·n_c·n_d` times, which is 81 for
/// three-primitive contractions. Allocating a fresh `(tmax+1)^4` array each time
/// put the allocator on the hot path of the most expensive loop in the program.
fn r_table_into<R: Real>(r: &mut RTable<R>, boys: &mut Vec<R>, tmax: usize, p: f64, pc: [R; 3]) {
    debug_assert_eq!(r.dim, tmax + 1, "buffer built for a different tmax");
    // Not zeroed. Every entry the recursion reads — `(n+1, …, v−1)` and
    // `(n+1, …, v−2)` at the previous two orders — it wrote in an earlier pass,
    // and every entry a kernel reads afterwards is `n = 0` on the simplex
    // `t+u+v ≤ tmax`, all of which the passes below write. What is never read
    // is never written, and zeroing it was a `(tmax+1)⁴` memset per primitive
    // quartet: 228 KB at `tmax = 12`, seven percent of a cc-pVTZ job.

    let rpc2 = pc[0] * pc[0] + pc[1] * pc[1] + pc[2] * pc[2];
    boys_ladder_real_into(boys, tmax, R::from_f64(p) * rpc2);
    radial_table_into(r, boys, tmax, p, pc);
}

/// Hermite derivatives for a radial seed ladder with dF_n/dT = −F_(n+1).
/// Both ordinary Coulomb (Boys) and inverse-square seeds obey this identity.
fn radial_table_into<R: Real>(r: &mut RTable<R>, seeds: &[R], tmax: usize, p: f64, pc: [R; 3]) {
    // Seed: R^n_{000} = (-2p)^n F_n.
    let mut factor = 1.0;
    for (n, &f) in seeds.iter().enumerate().take(tmax + 1) {
        r.set(n, 0, 0, 0, R::from_f64(factor) * f);
        factor *= -2.0 * p;
    }

    // Raise one index at a time. Each step consumes n+1, so the usable range of
    // n shrinks as the total order grows — hence the `tmax - order` bound.
    //
    // The visiting pattern depends on `tmax` alone and is the same for every
    // primitive quartet, so it is laid out once per `tmax` as a list of
    // recurrence steps (`radial_steps`) and replayed here: the same entries in
    // the same order, each computed by the same expression — `lower + pc·R`,
    // with `lower = (k−1)·R` or zero — so every entry keeps its bits, without
    // the loop control and four-index arithmetic per entry.
    if let Some(steps) = radial_steps(tmax) {
        for step in steps {
            let lower = if step.lower == usize::MAX {
                R::ZERO
            } else {
                R::from_f64(step.factor) * r.data[step.lower]
            };
            r.data[step.target] = lower + pc[step.axis] * r.data[step.source];
        }
        return;
    }
    for order in 1..=tmax {
        for n in 0..=(tmax - order) {
            for t in 0..=order {
                for u in 0..=(order - t) {
                    let v = order - t - u;
                    // Decrement whichever index is non-zero, preferring v then u
                    // then t so the traversal is deterministic.
                    let value = if v > 0 {
                        let lower = if v > 1 {
                            R::from_f64(v as f64 - 1.0) * r.get(n + 1, t, u, v - 2)
                        } else {
                            R::ZERO
                        };
                        lower + pc[2] * r.get(n + 1, t, u, v - 1)
                    } else if u > 0 {
                        let lower = if u > 1 {
                            R::from_f64(u as f64 - 1.0) * r.get(n + 1, t, u - 2, v)
                        } else {
                            R::ZERO
                        };
                        lower + pc[1] * r.get(n + 1, t, u - 1, v)
                    } else {
                        let lower = if t > 1 {
                            R::from_f64(t as f64 - 1.0) * r.get(n + 1, t - 2, u, v)
                        } else {
                            R::ZERO
                        };
                        lower + pc[0] * r.get(n + 1, t - 1, u, v)
                    };
                    r.set(n, t, u, v, value);
                }
            }
        }
    }
}

/// One step of the Hermite recurrence of [`radial_table_into`]:
/// `R[target] = factor·R[lower] + pc[axis]·R[source]`, the first term absent
/// (`lower == usize::MAX`) where the recurrence has none.
struct RadialStep {
    target: usize,
    source: usize,
    lower: usize,
    factor: f64,
    axis: usize,
}

/// Largest `tmax` whose recurrence steps are tabulated: four shells at the
/// engine's angular-momentum ceiling, with one order of derivative headroom.
const RADIAL_STEPS_MAX: usize = 4 * MAX_ANGULAR_MOMENTUM as usize + 1;

/// The steps of [`radial_table_into`] at `tmax`, in the order its loops take
/// them, built once per process; `None` above [`RADIAL_STEPS_MAX`], where the
/// loops run instead.
fn radial_steps(tmax: usize) -> Option<&'static [RadialStep]> {
    use std::sync::OnceLock;
    static STEPS: [OnceLock<Vec<RadialStep>>; RADIAL_STEPS_MAX + 1] =
        [const { OnceLock::new() }; RADIAL_STEPS_MAX + 1];
    let slot = STEPS.get(tmax)?;
    Some(slot.get_or_init(|| {
        let dim = tmax + 1;
        let index = |n: usize, t: usize, u: usize, v: usize| ((n * dim + t) * dim + u) * dim + v;
        let mut steps = Vec::new();
        for order in 1..=tmax {
            for n in 0..=(tmax - order) {
                for t in 0..=order {
                    for u in 0..=(order - t) {
                        let v = order - t - u;
                        let (source, lower, factor, axis) = if v > 0 {
                            let lower = if v > 1 {
                                index(n + 1, t, u, v - 2)
                            } else {
                                usize::MAX
                            };
                            (index(n + 1, t, u, v - 1), lower, v as f64 - 1.0, 2)
                        } else if u > 0 {
                            let lower = if u > 1 {
                                index(n + 1, t, u - 2, v)
                            } else {
                                usize::MAX
                            };
                            (index(n + 1, t, u - 1, v), lower, u as f64 - 1.0, 1)
                        } else {
                            let lower = if t > 1 {
                                index(n + 1, t - 2, u, v)
                            } else {
                                usize::MAX
                            };
                            (index(n + 1, t - 1, u, v), lower, t as f64 - 1.0, 0)
                        };
                        steps.push(RadialStep {
                            target: index(n, t, u, v),
                            source,
                            lower,
                            factor,
                            axis,
                        });
                    }
                }
            }
        }
        steps
    }))
}

/// The two-electron operator a Coulomb-type contraction is taken over.
///
/// [`Interaction::Coulomb`] is every path this engine had before the
/// range-separated operators were added, and its arithmetic is untouched: the
/// other two variants take a branch of their own ([`attenuated_r_table_into`]).
/// See `crate::range_separated` for the derivation and the public entry points.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Interaction {
    /// `1/r₁₂`.
    Coulomb,
    /// `erf(ω r₁₂)/r₁₂`, with `ω` in inverse Bohr.
    LongRange(f64),
    /// `erfc(ω r₁₂)/r₁₂`, with `ω` in inverse Bohr.
    ShortRange(f64),
}

/// The Hermite integrals of an attenuated Coulomb operator between two
/// spherical Gaussian distributions of reduced exponent `alpha`.
///
/// For `erf(ω r)/r` the seed is `R^n_000 = θ (−2α′)^n F_n(α′ R²)` with
/// `α′ = α ω²/(α + ω²)` and `θ = (α′/α)^{1/2}`, which is handed to the shared
/// recurrence as `(−2α)^n · [θ (α′/α)^n F_n(α′ R²)]`: the bracket obeys the
/// same `∂/∂X → X·(n → n+1)` rule the recurrence rests on. For `erfc(ω r)/r`
/// the bracket is subtracted from the Coulomb `F_n(α R²)`.
///
/// `boys` and `seeds` are caller-owned scratch, as in [`r_table_into`].
fn attenuated_r_table_into<R: Real>(
    r: &mut RTable<R>,
    boys: &mut Vec<R>,
    seeds: &mut Vec<R>,
    tmax: usize,
    alpha: f64,
    pc: [R; 3],
    interaction: Interaction,
) {
    debug_assert_eq!(r.dim, tmax + 1, "buffer built for a different tmax");
    let (omega, short) = match interaction {
        Interaction::LongRange(omega) => (omega, false),
        Interaction::ShortRange(omega) => (omega, true),
        Interaction::Coulomb => {
            r_table_into(r, boys, tmax, alpha, pc);
            return;
        }
    };
    let rpc2 = pc[0] * pc[0] + pc[1] * pc[1] + pc[2] * pc[2];
    // α′/α = ω²/(α + ω²), in (0, 1).
    let ratio = omega * omega / (alpha + omega * omega);
    boys_ladder_real_into(boys, tmax, R::from_f64(alpha * ratio) * rpc2);
    seeds.clear();
    let mut scale = ratio.sqrt();
    for &f in boys.iter().take(tmax + 1) {
        seeds.push(R::from_f64(scale) * f);
        scale *= ratio;
    }
    if short {
        boys_ladder_real_into(boys, tmax, R::from_f64(alpha) * rpc2);
        for (seed, &f) in seeds.iter_mut().zip(boys.iter()) {
            *seed = f - *seed;
        }
    }
    radial_table_into(r, seeds, tmax, alpha, pc);
}

// ─────────────────────────────────────────────────────────────────────────
// Primitive integrals
// ─────────────────────────────────────────────────────────────────────────

/// 1-D overlap `S_ij = E_0^{ij} sqrt(pi/p)`, from a prebuilt table.
fn overlap_1d<R: Real>(e: &ETable<R>, i: usize, j: usize, p: f64) -> R {
    e.get(i, j, 0) * R::from_f64((std::f64::consts::PI / p).sqrt())
}

/// 1-D kinetic energy, expressed through overlaps at shifted `j`:
/// `T_ij = -2b^2 S_{i,j+2} + b(2j+1) S_{ij} - (1/2) j(j-1) S_{i,j-2}`.
fn kinetic_1d<R: Real>(e: &ETable<R>, i: usize, j: usize, p: f64, b: f64) -> R {
    let jf = j as f64;
    let term_up = R::from_f64(-2.0 * b * b) * overlap_1d(e, i, j + 2, p);
    let term_mid = R::from_f64(b * (2.0 * jf + 1.0)) * overlap_1d(e, i, j, p);
    let term_down = if j >= 2 {
        R::from_f64(-0.5 * jf * (jf - 1.0)) * overlap_1d(e, i, j - 2, p)
    } else {
        R::ZERO
    };
    term_up + term_mid + term_down
}

/// Cartesian powers of one shell.
///
/// Kept as `(u32, usize, ...)` pairs — the `u32` for `component_norm`, the
/// `usize` for table indexing — so neither side needs a cast at the call site.
/// Powers are bounded by [`MAX_ANGULAR_MOMENTUM`], so the conversion is exact.
struct Component {
    /// Cartesian powers, for normalization lookups.
    powers: (u32, u32, u32),
    /// The same, widened for indexing.
    idx: (usize, usize, usize),
}

fn components(l: u32) -> Vec<Component> {
    qemicore_basis::ordering::cartesian_components(l)
        .into_iter()
        .map(|(i, j, k)| Component {
            powers: (i, j, k),
            idx: (i as usize, j as usize, k as usize),
        })
        .collect()
}

/// Transform a two-index Cartesian block onto the shells' actual functions.
///
/// `B_pure = Tiᵀ · B_cart · Tj`, taking `(cart_i × cart_j)` to
/// `(size_i × size_j)`. A no-op when neither shell is pure, which is the whole
/// Pople family and therefore the common path.
///
/// This lives inside the kernel, before the block is returned, and that
/// placement is load-bearing rather than tidy: every caller — the one-electron
/// scatter, and `schwarz_bounds`, which takes `max|v|` over a raw block —
/// then sees a block whose dimensions match [`Shell::size`]. Transforming later,
/// at the scatter, would leave the Schwarz bound computed over Cartesian values
/// that no longer bound the integrals being screened.
fn to_pure_2<R: Real>(block: &[R], si: &Shell, sj: &Shell) -> Vec<R> {
    if !si.pure && !sj.pure {
        return block.to_vec();
    }
    let (cart_i, cart_j) = (si.cart_size(), sj.cart_size());
    let (out_i, out_j) = (si.size(), sj.size());
    let (ti, tj) = (si.transform(), sj.transform());

    // Two half-transforms rather than one fused loop: O(cart² · out) twice
    // instead of O(cart² · out²).
    let mut half = vec![R::ZERO; out_i * cart_j];
    for p in 0..out_i {
        for b in 0..cart_j {
            let mut acc = R::ZERO;
            for a in 0..cart_i {
                acc += R::from_f64(ti[a * out_i + p]) * block[a * cart_j + b];
            }
            half[p * cart_j + b] = acc;
        }
    }
    let mut out = vec![R::ZERO; out_i * out_j];
    for p in 0..out_i {
        for q in 0..out_j {
            let mut acc = R::ZERO;
            for b in 0..cart_j {
                acc += half[p * cart_j + b] * R::from_f64(tj[b * out_j + q]);
            }
            out[p * out_j + q] = acc;
        }
    }
    out
}

/// Transform a four-index Cartesian block, one index at a time.
///
/// Staged as four successive half-transforms. Done naively as a single fused
/// eight-fold loop this would be `O(ncart⁴ · npure⁴)` — 1296 × 625 for four `d`
/// shells — which is unusable; staged it is four passes of `O(ncart⁴ · npure)`.
fn to_pure_4<R: Real>(block: &[R], shells: [Option<&Shell>; 4]) -> Vec<R> {
    if shells.iter().all(|s| s.is_none_or(|shell| !shell.pure)) {
        return block.to_vec();
    }
    // A pure shell below `l = 2` transforms by the identity (`cart_to_pure`),
    // and a pass by the identity changes nothing but the sign of a zero: its
    // sums `+0 + 1·x + 0·y + …` give `x`, with `−0` made `+0`. A pass of any
    // other shell starts its sums at `+0` too, so its output never depends on
    // the sign of a zero input and is never `−0` itself. Identity passes are
    // therefore skipped when a real pass follows or precedes them, and folded
    // into one `+0 + x` when there is none — the same bits, without a matrix
    // product per s and p axis of every block.
    let real = |s: Option<&Shell>| s.is_some_and(|shell| shell.pure && shell.l >= 2);
    if !shells.into_iter().any(real) {
        return block.iter().map(|&x| R::ZERO + x).collect();
    }
    // Dimensions start Cartesian and become the shell's own, one index per pass.
    // An absent axis has extent one — it is the bookkeeping partner of a lone
    // shell in a three- or two-centre integral — and is left alone.
    let mut dims = shells.map(|s| s.map_or(1, Shell::cart_size));
    let mut current = block.to_vec();

    for axis in 0..4 {
        let Some(shell) = shells[axis] else {
            continue;
        };
        let (from, to) = (dims[axis], shell.size());
        if from == to && !(shell.pure && shell.l >= 2) {
            continue;
        }
        let matrix = shell.transform();
        let mut next_dims = dims;
        next_dims[axis] = to;
        let mut next = vec![R::ZERO; next_dims.iter().product()];

        // Strides for the axis being contracted, in the current layout.
        let inner: usize = dims[axis + 1..].iter().product();
        let outer: usize = dims[..axis].iter().product();
        let inner_next = inner;
        for o in 0..outer {
            for new in 0..to {
                for i in 0..inner {
                    let mut acc = R::ZERO;
                    for old in 0..from {
                        acc += R::from_f64(matrix[old * to + new])
                            * current[(o * from + old) * inner + i];
                    }
                    next[(o * to + new) * inner_next + i] = acc;
                }
            }
        }
        current = next;
        dims = next_dims;
    }
    current
}

/// Derivative of the overlap block with respect to the **bra** centre.
///
/// Returns `[d/dA_x, d/dA_y, d/dA_z]`, each laid out like the value block.
///
/// # The one relation this rests on
///
/// Differentiating a Cartesian Gaussian with respect to its own centre raises
/// and lowers its angular momentum:
///
/// ```text
/// d/dA_x [ x_A^i e^{-a r_A²} ] = 2a · x_A^{i+1} e^{-a r_A²} − i · x_A^{i-1} e^{-a r_A²}
/// ```
///
/// So a derivative integral is a linear combination of *value* integrals at
/// shifted angular momentum. No new recursion is needed — [`overlap_1d`] already
/// takes the component index explicitly, so `i + 1` and `i - 1` are simply other
/// arguments to the function that computes the value.
///
/// # Why the normalization works out
///
/// The relation above is between **unnormalized** primitives. The normalized
/// function is `N·x^i·e^{-a r²}`, and its derivative is `N` times the bracket —
/// the same `N`, belonging to the *original* component. So the bracket is
/// accumulated here and [`scale_by_component_norms`] then applies the original
/// shell's normalization, exactly as it does for a value block.
///
/// Building a raised `Shell` and calling the value path instead would have been
/// wrong for precisely this reason: `Shell::new` folds an `l`-dependent
/// normalization into its coefficients, so a shell at `l + 1` carries the wrong
/// constant for this purpose.
///
/// # The ket derivative is not returned, and does not need to be
///
/// An overlap integral depends on the two centres only through `A − B`, so
/// `d/dB = −d/dA` exactly. Returning both would be storing the same numbers
/// twice; a test asserts the identity rather than trusting it.
pub(crate) fn overlap_kinetic_derivative_block(
    si: &Shell,
    sj: &Shell,
) -> ([Vec<f64>; 3], [Vec<f64>; 3]) {
    let (ci, cj) = (components(si.l), components(sj.l));
    let (ni, nj) = (ci.len(), cj.len());
    let mut out = [vec![0.0; ni * nj], vec![0.0; ni * nj], vec![0.0; ni * nj]];
    let mut kinetic = [vec![0.0; ni * nj], vec![0.0; ni * nj], vec![0.0; ni * nj]];

    let li = si.l as usize;
    let lj = sj.l as usize;

    for (ip, &a) in si.exponents.iter().enumerate() {
        for (jp, &b) in sj.exponents.iter().enumerate() {
            let p = a + b;
            // A zero coefficient — the padding of a generally contracted set —
            // makes every term below a signed zero added to an accumulator
            // that starts at `+0`, so skipping it changes no bit; see
            // `pair_data_at`.
            if si.coefficients[ip] == 0.0 || sj.coefficients[jp] == 0.0 {
                continue;
            }
            let weight = si.coefficients[ip] * sj.coefficients[jp];
            // One order taller on the bra than a value block needs, because the
            // raising term reaches `i + 1`; two taller on the ket, because the
            // kinetic factor reaches `j + 2` exactly as the value path does.
            let ex = e_table(li + 1, lj + 2, a, b, si.center.x - sj.center.x);
            let ey = e_table(li + 1, lj + 2, a, b, si.center.y - sj.center.y);
            let ez = e_table(li + 1, lj + 2, a, b, si.center.z - sj.center.z);

            for (m, cm) in ci.iter().enumerate() {
                let (ix, iy, iz) = cm.idx;
                for (n, cn) in cj.iter().enumerate() {
                    let (jx, jy, jz) = cn.idx;
                    let sx = overlap_1d(&ex, ix, jx, p);
                    let sy = overlap_1d(&ey, iy, jy, p);
                    let sz = overlap_1d(&ez, iz, jz, p);

                    // 2a·S_{i+1} − i·S_{i-1}, once per Cartesian direction. The
                    // lowering term vanishes at i = 0, where there is no lower
                    // component to reach — that is the boundary an implementation
                    // gets wrong by indexing at -1.
                    let dx = 2.0 * a * overlap_1d(&ex, ix + 1, jx, p)
                        - if ix > 0 {
                            ix as f64 * overlap_1d(&ex, ix - 1, jx, p)
                        } else {
                            0.0
                        };
                    let dy = 2.0 * a * overlap_1d(&ey, iy + 1, jy, p)
                        - if iy > 0 {
                            iy as f64 * overlap_1d(&ey, iy - 1, jy, p)
                        } else {
                            0.0
                        };
                    let dz = 2.0 * a * overlap_1d(&ez, iz + 1, jz, p)
                        - if iz > 0 {
                            iz as f64 * overlap_1d(&ez, iz - 1, jz, p)
                        } else {
                            0.0
                        };

                    out[0][m * nj + n] += weight * dx * sy * sz;
                    out[1][m * nj + n] += weight * sx * dy * sz;
                    out[2][m * nj + n] += weight * sx * sy * dz;

                    // The kinetic factor is linear in the bra index, so the same
                    // raise-and-lower relation applies to it unchanged.
                    let tx = kinetic_1d(&ex, ix, jx, p, b);
                    let ty = kinetic_1d(&ey, iy, jy, p, b);
                    let tz = kinetic_1d(&ez, iz, jz, p, b);
                    let dtx = 2.0 * a * kinetic_1d(&ex, ix + 1, jx, p, b)
                        - if ix > 0 {
                            ix as f64 * kinetic_1d(&ex, ix - 1, jx, p, b)
                        } else {
                            0.0
                        };
                    let dty = 2.0 * a * kinetic_1d(&ey, iy + 1, jy, p, b)
                        - if iy > 0 {
                            iy as f64 * kinetic_1d(&ey, iy - 1, jy, p, b)
                        } else {
                            0.0
                        };
                    let dtz = 2.0 * a * kinetic_1d(&ez, iz + 1, jz, p, b)
                        - if iz > 0 {
                            iz as f64 * kinetic_1d(&ez, iz - 1, jz, p, b)
                        } else {
                            0.0
                        };

                    // T = tx·sy·sz + sx·ty·sz + sx·sy·tz, differentiated by the
                    // product rule in each direction separately.
                    kinetic[0][m * nj + n] +=
                        weight * (dtx * sy * sz + dx * ty * sz + dx * sy * tz);
                    kinetic[1][m * nj + n] +=
                        weight * (tx * dy * sz + sx * dty * sz + sx * dy * tz);
                    kinetic[2][m * nj + n] +=
                        weight * (tx * sy * dz + sx * ty * dz + sx * sy * dtz);
                }
            }
        }
    }

    for block in out.iter_mut().chain(kinetic.iter_mut()) {
        scale_by_component_norms(block, si, sj, &ci, &cj);
    }
    // ...and onto the shells' actual functions, exactly as the value path does.
    // Skipping this is invisible in a Cartesian basis, where the transform is
    // the identity, and silently wrong in a spherical one.
    let pure = |b: &mut [Vec<f64>; 3]| {
        [
            to_pure_2(&b[0], si, sj),
            to_pure_2(&b[1], si, sj),
            to_pure_2(&b[2], si, sj),
        ]
    };
    (pure(&mut out), pure(&mut kinetic))
}

/// Overlap and kinetic blocks for one contracted shell pair.
///
/// Both come from the same `E` tables, so they are produced together rather
/// than rebuilding the tables twice.
pub(crate) fn overlap_kinetic_block(si: &Shell, sj: &Shell) -> (Vec<f64>, Vec<f64>) {
    overlap_kinetic_at(si, sj, coordinates(si.center), coordinates(sj.center))
}

/// The value kernel with scalar-generic centres; exponents and normalization stay fixed.
pub(crate) fn overlap_kinetic_at<R: Real>(
    si: &Shell,
    sj: &Shell,
    ai: [R; 3],
    bj: [R; 3],
) -> (Vec<R>, Vec<R>) {
    let (ci, cj) = (components(si.l), components(sj.l));
    let (ni, nj) = (ci.len(), cj.len());
    let mut overlap = vec![R::ZERO; ni * nj];
    let mut kinetic = vec![R::ZERO; ni * nj];

    let li = si.l as usize;
    let lj = sj.l as usize;

    for (ip, &a) in si.exponents.iter().enumerate() {
        for (jp, &b) in sj.exponents.iter().enumerate() {
            let p = a + b;
            // A zero coefficient — the padding of a generally contracted set —
            // makes every term below a signed zero added to an accumulator
            // that starts at `+0`, so skipping it changes no bit; see
            // `pair_data_at`.
            if si.coefficients[ip] == 0.0 || sj.coefficients[jp] == 0.0 {
                continue;
            }
            let weight = si.coefficients[ip] * sj.coefficients[jp];
            // Kinetic needs j+2, so the tables are built two orders taller.
            let ex = e_table(li, lj + 2, a, b, ai[0] - bj[0]);
            let ey = e_table(li, lj + 2, a, b, ai[1] - bj[1]);
            let ez = e_table(li, lj + 2, a, b, ai[2] - bj[2]);

            for (m, cm) in ci.iter().enumerate() {
                let (ix, iy, iz) = cm.idx;
                for (n, cn) in cj.iter().enumerate() {
                    let (jx, jy, jz) = cn.idx;
                    let sx = overlap_1d(&ex, ix, jx, p);
                    let sy = overlap_1d(&ey, iy, jy, p);
                    let sz = overlap_1d(&ez, iz, jz, p);
                    overlap[m * nj + n] += R::from_f64(weight) * sx * sy * sz;

                    let tx = kinetic_1d(&ex, ix, jx, p, b);
                    let ty = kinetic_1d(&ey, iy, jy, p, b);
                    let tz = kinetic_1d(&ez, iz, jz, p, b);
                    kinetic[m * nj + n] +=
                        R::from_f64(weight) * (tx * sy * sz + sx * ty * sz + sx * sy * tz);
                }
            }
        }
    }

    // Apply the per-component normalization the contraction did not carry...
    scale_by_component_norms(&mut overlap, si, sj, &ci, &cj);
    scale_by_component_norms(&mut kinetic, si, sj, &ci, &cj);
    // ...and only then transform onto the shells' actual functions, because the
    // transform's coefficients are defined against normalized components.
    (to_pure_2(&overlap, si, sj), to_pure_2(&kinetic, si, sj))
}

/// Exact one-centre semilocal projector block. Caller MUST ensure both shells
/// sit on the ECP centre and l<=2. No displaced-centre derivative is represented.
/// The radial exponent/amplitude are scalar-generic for radial derivatives.
pub(crate) fn one_center_projector<R: Real>(
    si: &Shell,
    sj: &Shell,
    channel: u32,
    power: i32,
    exponent: R,
    coefficient: R,
) -> Vec<R> {
    debug_assert!(si.l <= 2 && sj.l <= 2 && channel <= 2);
    let (ci, cj) = (components(si.l), components(sj.l));
    let mut out = vec![R::ZERO; ci.len() * cj.len()];
    // ∫ r^(Li+Lj+power+2) exp(−q r²) dr. Gamma half-integers reduce to
    // M0=sqrt(pi)/(2sqrt(q)), M1=1/(2q), Mk=(k−1) M_(k−2)/(2q).
    let degree = i32::try_from(si.l + sj.l).expect("s/p/d") + power + 2;
    debug_assert!((0..=8).contains(&degree));
    let mut radial = R::ZERO;
    for (i, &a) in si.exponents.iter().enumerate() {
        for (j, &b) in sj.exponents.iter().enumerate() {
            let q = R::from_f64(a + b) + exponent;
            let mut moment = if degree % 2 == 0 {
                R::from_f64(0.5 * std::f64::consts::PI.sqrt()) / q.sqrt()
            } else {
                R::from_f64(0.5) / q
            };
            for k in ((degree % 2 + 2)..=degree).step_by(2) {
                moment = moment * R::from_f64(f64::from(k - 1)) / (R::from_f64(2.0) * q);
            }
            radial += R::from_f64(si.coefficients[i] * sj.coefficients[j]) * coefficient * moment;
        }
    }
    for (i, a) in ci.iter().enumerate() {
        for (j, b) in cj.iter().enumerate() {
            let scalar = sphere_monomial(a.powers) * sphere_monomial(b.powers)
                / (4.0 * std::f64::consts::PI);
            let full = sphere_monomial((
                a.powers.0 + b.powers.0,
                a.powers.1 + b.powers.1,
                a.powers.2 + b.powers.2,
            ));
            // A homogeneous d Cartesian polynomial contains both l=0 (trace)
            // and l=2 (traceless); treating all six functions as l=2 is wrong.
            let angular = match channel {
                0 => scalar,
                1 if si.l == 1 && sj.l == 1 => full,
                2 if si.l == 2 && sj.l == 2 => full - scalar,
                _ => 0.0,
            };
            out[i * cj.len() + j] = radial * R::from_f64(angular);
        }
    }
    scale_by_component_norms(&mut out, si, sj, &ci, &cj);
    to_pure_2(&out, si, sj)
}

/// Angular integral of a monomial over the unit sphere. Odd powers vanish.
fn sphere_monomial((x, y, z): (u32, u32, u32)) -> f64 {
    if [x, y, z].iter().any(|p| p % 2 != 0) {
        return 0.0;
    }
    4.0 * std::f64::consts::PI
        * double_factorial_odd(x / 2)
        * double_factorial_odd(y / 2)
        * double_factorial_odd(z / 2)
        / double_factorial_odd((x + y + z + 2) / 2)
}

/// Local Gaussian/polynomial or screened-Coulomb integral. The coefficient is raw,
/// not a normalized basis coefficient. Centres can carry forward derivatives.
pub(crate) fn local_gaussian_at<R: Real>(
    si: &Shell,
    sj: &Shell,
    centres: [[R; 3]; 3],
    term: qemicore_basis::ecp::GaussianTerm,
) -> Vec<R> {
    if term.power() < 0 {
        return local_singular_gaussian_at(si, sj, centres, term);
    }
    let [a_pos, b_pos, c_pos] = centres;
    let (ci, cj) = (components(si.l), components(sj.l));
    let mut out = vec![R::ZERO; ci.len() * cj.len()];
    let c = term.exponent();
    for (ip, &a) in si.exponents.iter().enumerate() {
        for (jp, &b) in sj.exponents.iter().enumerate() {
            let q = a + b + c;
            let centre = [0, 1, 2].map(|d| {
                (R::from_f64(a) * a_pos[d] + R::from_f64(b) * b_pos[d] + R::from_f64(c) * c_pos[d])
                    / R::from_f64(q)
            });
            let mut exponent = R::ZERO;
            for d in 0..3 {
                let ab = a_pos[d] - b_pos[d];
                let ac = a_pos[d] - c_pos[d];
                let bc = b_pos[d] - c_pos[d];
                exponent += R::from_f64(a * b / q) * ab * ab
                    + R::from_f64(a * c / q) * ac * ac
                    + R::from_f64(b * c / q) * bc * bc;
            }
            let weight =
                R::from_f64(si.coefficients[ip] * sj.coefficients[jp] * term.coefficient())
                    * (-exponent).exp();
            for (i, component_i) in ci.iter().enumerate() {
                let ii = [component_i.idx.0, component_i.idx.1, component_i.idx.2];
                for (j, component_j) in cj.iter().enumerate() {
                    let jj = [component_j.idx.0, component_j.idx.1, component_j.idx.2];
                    let moment = |d: usize, power: usize| {
                        local_moment(
                            ii[d],
                            jj[d],
                            power,
                            [
                                centre[d] - a_pos[d],
                                centre[d] - b_pos[d],
                                centre[d] - c_pos[d],
                            ],
                            q,
                        )
                    };
                    let base = [0, 1, 2].map(|d| moment(d, 0));
                    let integral = if term.power() == 0 {
                        base[0] * base[1] * base[2]
                    } else {
                        moment(0, 2) * base[1] * base[2]
                            + base[0] * moment(1, 2) * base[2]
                            + base[0] * base[1] * moment(2, 2)
                    };
                    out[i * cj.len() + j] += weight * integral;
                }
            }
        }
    }
    scale_by_component_norms(&mut out, si, sj, &ci, &cj);
    to_pure_2(&out, si, sj)
}

/// Integrate `c exp(−alpha |r-C|²)/|r-C|^k`, k=1 or 2, without sampling a singularity.
///
/// The three-Gaussian product has exponent q=a+b+alpha and centre Q. Expand
/// the AO polynomials about Q, then reuse the Hermite Coulomb recurrence:
/// `K (2pi/q) Σ E_t E_u E_v R^0_tuv(q,Q-C)`. This is the usual Coulomb integral
/// of the combined Gaussian, not a potential evaluated at a product centre.
/// For k=2, replace Boys F_n by G_n from `inverse_square_ladder_into` and the
/// prefactor by `2 pi^(3/2)/sqrt(q)`. The spatial Hermite recurrence is unchanged.
/// All centres remain scalar-generic, including the screened-Coulomb centre.
fn local_singular_gaussian_at<R: Real>(
    si: &Shell,
    sj: &Shell,
    centres: [[R; 3]; 3],
    term: qemicore_basis::ecp::GaussianTerm,
) -> Vec<R> {
    let [a_pos, b_pos, c_pos] = centres;
    let (ci, cj) = (components(si.l), components(sj.l));
    let (li, lj) = (si.l as usize, sj.l as usize);
    let tmax = li + lj;
    let mut out = vec![R::ZERO; ci.len() * cj.len()];
    let mut r = RTable {
        dim: tmax + 1,
        data: vec![R::ZERO; (tmax + 1).pow(4)],
    };
    let mut boys = Vec::new();
    let c = term.exponent();
    for (ip, &a) in si.exponents.iter().enumerate() {
        for (jp, &b) in sj.exponents.iter().enumerate() {
            let q = a + b + c;
            // Relative coordinates avoid subtracting two translated product
            // centres; C is also the Coulomb centre used by the R recurrence.
            let ac = [0, 1, 2].map(|d| a_pos[d] - c_pos[d]);
            let bc = [0, 1, 2].map(|d| b_pos[d] - c_pos[d]);
            let qc = [0, 1, 2]
                .map(|d| (R::from_f64(a) * ac[d] + R::from_f64(b) * bc[d]) / R::from_f64(q));
            let mut exponent = R::ZERO;
            for d in 0..3 {
                let ab = a_pos[d] - b_pos[d];
                exponent += R::from_f64(a * b / q) * ab * ab
                    + R::from_f64(a * c / q) * ac[d] * ac[d]
                    + R::from_f64(b * c / q) * bc[d] * bc[d];
            }
            let e =
                [0, 1, 2].map(|d| e_table_shifted(li, lj, q, qc[d] - ac[d], qc[d] - bc[d], R::ONE));
            let prefactor = if term.power() == -2 {
                let distance2 = qc[0] * qc[0] + qc[1] * qc[1] + qc[2] * qc[2];
                inverse_square_ladder_into(&mut boys, tmax, R::from_f64(q) * distance2);
                radial_table_into(&mut r, &boys, tmax, q, qc);
                2.0 * std::f64::consts::PI.powf(1.5) / q.sqrt()
            } else {
                r_table_into(&mut r, &mut boys, tmax, q, qc);
                2.0 * std::f64::consts::PI / q
            };
            let weight = R::from_f64(
                si.coefficients[ip] * sj.coefficients[jp] * term.coefficient() * prefactor,
            ) * (-exponent).exp();
            for (i, cm) in ci.iter().enumerate() {
                let (ix, iy, iz) = cm.idx;
                for (j, cn) in cj.iter().enumerate() {
                    let (jx, jy, jz) = cn.idx;
                    let mut integral = R::ZERO;
                    for t in 0..=ix + jx {
                        for u in 0..=iy + jy {
                            for v in 0..=iz + jz {
                                integral += e[0].get(ix, jx, t)
                                    * e[1].get(iy, jy, u)
                                    * e[2].get(iz, jz, v)
                                    * r.get(0, t, u, v);
                            }
                        }
                    }
                    out[i * cj.len() + j] += weight * integral;
                }
            }
        }
    }
    scale_by_component_norms(&mut out, si, sj, &ci, &cj);
    to_pure_2(&out, si, sj)
}

/// `G_n(T) = ∫_0^1 (1-t²)^n exp(−T(1-t²)) dt`, with G'_n = −G_(n+1).
///
/// Inserting `1/r² = ∫_0^∞ exp(−s r²) ds` in a Gaussian integral and setting
/// `t²=q/(q+s)` gives `J = 2 pi^(3/2)/sqrt(q) G_0(q|Q-C|²)`.
/// For T<=64 the positive Kummer series is used:
/// `G_n = B(1/2,n+1)/2 exp(−T) 1F1(1/2;n+3/2;T)`.
/// For T>64, expand `(1-u)^(-1/2)` in the Laplace form
/// `G_n = 1/2 ∫_0^1 u^n exp(−Tu)/sqrt(1-u) du`.
/// This gives `n!/(2T^(n+1)) Σ (1/2)_k (n+1)_k/(k! T^k)`.
/// See <https://dlmf.nist.gov/13.4.E1> and <https://dlmf.nist.gov/13.7.E1>.
///
/// Deliberately bounded to n<=5 (s/p/d pairs need n<=4, one more for derivative
/// checks). At the switch the asymptotic term at k=48 is below 6e-21 relative
/// for this domain, before the divergent tail. No quadrature or special-function
/// library is needed. Branch/termination choices use values; arithmetic carries
/// centre derivatives, retaining the linear term even at T=0.
///
/// # Panics
/// Panics if `R` carries a derivative order above
/// [`INVERSE_SQUARE_CERTIFICATE`]. The ladder has no error channel and no
/// generic public caller; this is the stop for a caller inside the crate that
/// nests deeper than the series was written for.
fn inverse_square_ladder_into<R: Real>(out: &mut Vec<R>, nmax: usize, x: R) {
    INVERSE_SQUARE_CERTIFICATE.require::<R>();
    inverse_square_series_into(out, nmax, x);
}

/// Derivative orders [`inverse_square_ladder_into`] is certified to.
///
/// The measure at order `k` is the error of `d^k G_n/dT^k` against
/// `(−1)^k G_{n+k}(T)`, relative to it. The first order is within 1.5e-13,
/// largest just below the switch at 64 where `exp(−T)` and the Kummer sum
/// cancel most.
///
/// The Kummer series stops on its *value* term, and that is what bounds the
/// orders above. The second derivative is within 3e-11 from `T = 1e-3` up,
/// but in a window around `T ≈ 5e-8` the stop comes one term early for it and
/// the error reaches 1.3e-8, which is the figure certified; between the two
/// it steps down once more, near `T ≈ 2e-5`.
///
/// A Cartesian second derivative of `G_n(q|x|²)` is
/// `4q² x_i x_j G_n″ + 2q δ_ij G_n′`, so the window enters multiplied by
/// `4qT`. The absolute error it leaves is about `1e-15 q` in the ladder's
/// units and grows in proportion to `q`. That is rounding against a diagonal
/// element, whose `2q G_n′` term has no window, and a relative error of up to
/// the certified size in an off-diagonal one, which at that geometry is
/// itself only `4qT` across.
///
/// The third derivative at `T = 0` never receives the cubic term and is wrong
/// by a third for `n = 0`, so the ladder is refused above two.
pub(crate) const INVERSE_SQUARE_CERTIFICATE: Certificate = Certificate::new(
    "qemicore_ints::backend::native::mcmurchie_davidson::inverse_square_ladder_into",
    &[6e-13, 5e-8],
);

/// The ladder's arithmetic, at whatever depth the scalar is nested to. Only
/// [`inverse_square_ladder_into`] and the tests that measure the uncertified
/// order reach it.
fn inverse_square_series_into<R: Real>(out: &mut Vec<R>, nmax: usize, x: R) {
    debug_assert!(nmax <= 5);
    debug_assert!(x.value().is_finite() && x.value() >= 0.0);
    out.clear();
    if x.value() <= 64.0 {
        let damping = (-x).exp();
        let mut beta = 1.0;
        for n in 0..=nmax {
            if n > 0 {
                beta *= (2 * n) as f64 / (2 * n + 1) as f64;
            }
            let mut term = R::ONE;
            let mut sum = term;
            for k in 0..256 {
                term = term
                    * x
                    * R::from_f64(
                        (f64::from(k) + 0.5) / (f64::from(k + 1) * (f64::from(k) + n as f64 + 1.5)),
                    );
                sum += term;
                if k >= 1 && term.value().abs() <= f64::EPSILON * sum.value().abs() {
                    break;
                }
            }
            out.push(R::from_f64(beta) * damping * sum);
        }
    } else {
        let inverse = R::ONE / x;
        let mut prefactor = R::from_f64(0.5) * inverse;
        for n in 0..=nmax {
            if n > 0 {
                prefactor = prefactor * R::from_f64(n as f64) * inverse;
            }
            let mut term = R::ONE;
            let mut sum = term;
            for k in 0..48 {
                term = term
                    * inverse
                    * R::from_f64((k as f64 + 0.5) * (n + k + 1) as f64 / (k + 1) as f64);
                sum += term;
            }
            out.push(prefactor * sum);
        }
    }
}

/// Integrate `(u+PA)^i (u+PB)^j (u+PC)^k exp(−q u²)` exactly.
/// Multiplying the polynomial one linear factor at a time avoids a second
/// angular-normalization convention. Odd moments vanish; even ones obey
/// `M_(n+2) = (n+1) M_n/(2q)`. The native ceiling gives i+j+k <= 14.
fn local_moment<R: Real>(i: usize, j: usize, k: usize, shifts: [R; 3], q: f64) -> R {
    let mut coefficients = [R::ZERO; 15];
    coefficients[0] = R::ONE;
    let mut degree = 0;
    for (power, shift) in [i, j, k].into_iter().zip(shifts) {
        for _ in 0..power {
            for n in (0..=degree + 1).rev() {
                coefficients[n] =
                    coefficients[n] * shift + if n > 0 { coefficients[n - 1] } else { R::ZERO };
            }
            degree += 1;
        }
    }
    let mut moment = (std::f64::consts::PI / q).sqrt();
    let mut integral = R::ZERO;
    for n in (0..=degree).step_by(2) {
        integral += coefficients[n] * R::from_f64(moment);
        moment *= (n as f64 + 1.0) / (2.0 * q);
    }
    integral
}

/// Derivatives of the nuclear-attraction block: basis-centre and
/// Hellmann–Feynman.
///
/// Returns `(bra, hellmann_feynman)` where `bra` is `[d/dA_x, d/dA_y, d/dA_z]`
/// and `hellmann_feynman[c]` is `[d/dC_x, d/dC_y, d/dC_z]` for nucleus `c`.
///
/// # Why this operator needs a second kind of derivative
///
/// Overlap and kinetic depend on nuclear positions only through where the basis
/// functions sit, so moving an atom moves its functions and nothing else.
/// Nuclear attraction is different: the operator `−Z_C/|r − C|` depends on `C`
/// directly. Moving atom `C` changes the integral even for basis functions
/// centred nowhere near it, and that contribution — the Hellmann–Feynman term —
/// is the one an implementation forgets, because everything still looks
/// dimensionally right without it.
///
/// # The basis-centre term is the same relation as before
///
/// `d/dA_x ⟨i|V|j⟩ = 2a⟨i+1|V|j⟩ − i⟨i-1|V|j⟩`, valid because `V` does not
/// depend on `A` at all. So it is the *value* integral at shifted bra angular
/// momentum, exactly as for the overlap — one taller `E` table and different
/// indices into it.
///
/// # The Hellmann–Feynman term is a shift in the other table
///
/// The Hermite integrals `R_tuv` are, by construction, derivatives of the Boys
/// function with respect to the Gaussian-product centre `P`:
/// `∂/∂P_x R⁰_tuv = R⁰_{t+1,u,v}`. They enter through `P − C`, so the
/// derivative with respect to the nucleus is the same shift with the opposite
/// sign: `∂/∂C_x = −R⁰_{t+1,u,v}`. No new recursion — the `R` table is built one
/// order taller and read one index further along.
///
/// Both terms therefore cost one extra order on tables that already exist.
#[allow(clippy::too_many_lines)]
pub(crate) fn nuclear_derivative_block(
    si: &Shell,
    sj: &Shell,
    mol: &Molecule,
) -> ([Vec<f64>; 3], Vec<[Vec<f64>; 3]>) {
    let (ci, cj) = (components(si.l), components(sj.l));
    let (ni, nj) = (ci.len(), cj.len());
    let zero = || [vec![0.0; ni * nj], vec![0.0; ni * nj], vec![0.0; ni * nj]];

    let mut bra = zero();
    let mut hellmann: Vec<[Vec<f64>; 3]> = (0..mol.atoms.len()).map(|_| zero()).collect();

    let li = si.l as usize;
    let lj = sj.l as usize;
    // One taller than the value path on both counts: the bra raise reaches
    // `i + 1`, and the Hellmann-Feynman shift reaches `t + 1`.
    let tmax = li + lj + 1;

    let mut r = RTable {
        dim: tmax + 1,
        data: vec![0.0; (tmax + 1).pow(4)],
    };
    let mut boys = Vec::new();

    for (ip, &a) in si.exponents.iter().enumerate() {
        for (jp, &b) in sj.exponents.iter().enumerate() {
            let p = a + b;
            // A zero coefficient — the padding of a generally contracted set —
            // makes every term below a signed zero added to an accumulator
            // that starts at `+0`, so skipping it changes no bit; see
            // `pair_data_at`.
            if si.coefficients[ip] == 0.0 || sj.coefficients[jp] == 0.0 {
                continue;
            }
            let weight = si.coefficients[ip] * sj.coefficients[jp];
            let ex = e_table(li + 1, lj, a, b, si.center.x - sj.center.x);
            let ey = e_table(li + 1, lj, a, b, si.center.y - sj.center.y);
            let ez = e_table(li + 1, lj, a, b, si.center.z - sj.center.z);
            let centre = si.center.weighted_mean(a, &sj.center, b);

            // Nuclei in a fixed order, so the sum is a pure function of input.
            for (atom_index, atom) in mol.atoms.iter().enumerate() {
                let pc = [
                    centre.x - atom.position.x,
                    centre.y - atom.position.y,
                    centre.z - atom.position.z,
                ];
                r_table_into(&mut r, &mut boys, tmax, p, pc);
                let charge = -f64::from(atom.z);
                let prefactor = weight * charge * (2.0 * std::f64::consts::PI / p);

                // `Σ_tuv E_t E_u E_v R⁰_{t+dt, u+du, v+dv}`, the one contraction
                // every term here is a special case of. `dt` is the
                // Hellmann-Feynman shift; the bra derivative varies the Cartesian
                // powers instead and leaves the shift at zero.
                let contract = |powers: (usize, usize, usize, usize, usize, usize),
                                shift: (usize, usize, usize)|
                 -> f64 {
                    let (ix, jx, iy, jy, iz, jz) = powers;
                    let mut acc = 0.0;
                    for tt in 0..=(ix + jx) {
                        for uu in 0..=(iy + jy) {
                            for vv in 0..=(iz + jz) {
                                acc += ex.get(ix, jx, tt)
                                    * ey.get(iy, jy, uu)
                                    * ez.get(iz, jz, vv)
                                    * r.get(0, tt + shift.0, uu + shift.1, vv + shift.2);
                            }
                        }
                    }
                    acc
                };

                for (m, cm) in ci.iter().enumerate() {
                    let (ix, iy, iz) = cm.idx;
                    for (n, cn) in cj.iter().enumerate() {
                        let (jx, jy, jz) = cn.idx;
                        let slot = m * nj + n;
                        let powers = (ix, jx, iy, jy, iz, jz);

                        // Basis-centre derivative: 2a·V(i+1) − i·V(i-1).
                        let raise_x = contract((ix + 1, jx, iy, jy, iz, jz), (0, 0, 0));
                        let lower_x = if ix > 0 {
                            ix as f64 * contract((ix - 1, jx, iy, jy, iz, jz), (0, 0, 0))
                        } else {
                            0.0
                        };
                        bra[0][slot] += prefactor * (2.0 * a * raise_x - lower_x);

                        let raise_y = contract((ix, jx, iy + 1, jy, iz, jz), (0, 0, 0));
                        let lower_y = if iy > 0 {
                            iy as f64 * contract((ix, jx, iy - 1, jy, iz, jz), (0, 0, 0))
                        } else {
                            0.0
                        };
                        bra[1][slot] += prefactor * (2.0 * a * raise_y - lower_y);

                        let raise_z = contract((ix, jx, iy, jy, iz + 1, jz), (0, 0, 0));
                        let lower_z = if iz > 0 {
                            iz as f64 * contract((ix, jx, iy, jy, iz - 1, jz), (0, 0, 0))
                        } else {
                            0.0
                        };
                        bra[2][slot] += prefactor * (2.0 * a * raise_z - lower_z);

                        // Hellmann-Feynman: −R_{t+1}, one axis at a time.
                        hellmann[atom_index][0][slot] -= prefactor * contract(powers, (1, 0, 0));
                        hellmann[atom_index][1][slot] -= prefactor * contract(powers, (0, 1, 0));
                        hellmann[atom_index][2][slot] -= prefactor * contract(powers, (0, 0, 1));
                    }
                }
            }
        }
    }

    for block in &mut bra {
        scale_by_component_norms(block, si, sj, &ci, &cj);
    }
    for atom in &mut hellmann {
        for block in atom.iter_mut() {
            scale_by_component_norms(block, si, sj, &ci, &cj);
        }
    }
    // See `overlap_kinetic_derivative_block`: the transform is the identity in a
    // Cartesian basis and load-bearing in a spherical one.
    let bra = [
        to_pure_2(&bra[0], si, sj),
        to_pure_2(&bra[1], si, sj),
        to_pure_2(&bra[2], si, sj),
    ];
    let hellmann = hellmann
        .iter()
        .map(|atom| {
            [
                to_pure_2(&atom[0], si, sj),
                to_pure_2(&atom[1], si, sj),
                to_pure_2(&atom[2], si, sj),
            ]
        })
        .collect();
    (bra, hellmann)
}

/// Nuclear-attraction block for one contracted shell pair, summed over nuclei.
/// A contracted block of `⟨μ|r_k|ν⟩` about the coordinate origin, row-major
/// over the pure components of `si` and `sj`.
///
/// Along the chosen axis the 1-D moment is the Hermite identity
/// `⟨a|x|b⟩ = (E₁ᵃᵇ + P_x E₀ᵃᵇ) √(π/p)` (Helgaker, Jørgensen and Olsen
/// eq. 9.5.43 with the origin at zero), `P` the Gaussian product centre; the
/// other two directions are plain overlaps. The `E` table always carries the
/// `t = 1` slot, so an `s`–`s` pair reads a stored zero rather than an
/// out-of-range index.
pub(crate) fn dipole_block(si: &Shell, sj: &Shell, axis: crate::engine::Axis) -> Vec<f64> {
    dipole_at(
        si,
        sj,
        [si.center.x, si.center.y, si.center.z],
        [sj.center.x, sj.center.y, sj.center.z],
        axis,
    )
}

/// The same position kernel with independently seeded basis centers.
pub(crate) fn dipole_at<R: Real>(
    si: &Shell,
    sj: &Shell,
    ai: [R; 3],
    bj: [R; 3],
    axis: crate::engine::Axis,
) -> Vec<R> {
    let (ci, cj) = (components(si.l), components(sj.l));
    let (ni, nj) = (ci.len(), cj.len());
    let mut out = vec![R::ZERO; ni * nj];
    let li = si.l as usize;
    let lj = sj.l as usize;
    let k = axis.index();
    for (ip, &a) in si.exponents.iter().enumerate() {
        for (jp, &b) in sj.exponents.iter().enumerate() {
            let p = a + b;
            // A zero coefficient — the padding of a generally contracted set —
            // makes every term below a signed zero added to an accumulator
            // that starts at `+0`, so skipping it changes no bit; see
            // `pair_data_at`.
            if si.coefficients[ip] == 0.0 || sj.coefficients[jp] == 0.0 {
                continue;
            }
            let weight = si.coefficients[ip] * sj.coefficients[jp];
            let tables = [
                e_table(li, lj, a, b, ai[0] - bj[0]),
                e_table(li, lj, a, b, ai[1] - bj[1]),
                e_table(li, lj, a, b, ai[2] - bj[2]),
            ];
            // The product centre's coordinate along the axis.
            let centre = (R::from_f64(a) * ai[k] + R::from_f64(b) * bj[k]) / R::from_f64(p);
            let root = R::from_f64((std::f64::consts::PI / p).sqrt());

            for (m, cm) in ci.iter().enumerate() {
                let im = [cm.idx.0, cm.idx.1, cm.idx.2];
                for (n, cn) in cj.iter().enumerate() {
                    let jn = [cn.idx.0, cn.idx.1, cn.idx.2];
                    let mut value = R::from_f64(weight);
                    for d in 0..3 {
                        let e = &tables[d];
                        value *= if d == k {
                            (e.get(im[d], jn[d], 1) + centre * e.get(im[d], jn[d], 0)) * root
                        } else {
                            overlap_1d(e, im[d], jn[d], p)
                        };
                    }
                    out[m * nj + n] += value;
                }
            }
        }
    }

    scale_by_component_norms(&mut out, si, sj, &ci, &cj);
    to_pure_2(&out, si, sj)
}

/// A contracted block of `⟨μ|r_k r_l|ν⟩` about the coordinate origin.
///
/// The 1-D moments about the origin follow from the Hermite recurrence
/// `M_t^{e+1} = t M_{t-1}^e + P M_t^e + M_{t+1}^e / 2p` with
/// `M_t^0 = δ_t0 √(π/p)` (Helgaker, Jørgensen and Olsen §9.5.4): the first
/// moment is `(E₁ + P E₀)√(π/p)` as in [`dipole_block`], and the second is
/// `(2E₂ + 2P E₁ + (P² + 1/2p) E₀)√(π/p)`. For `k ≠ l` the block is the
/// product of two first moments and an overlap; for `k = l` one second
/// moment and two overlaps.
pub(crate) fn second_moment_block(
    si: &Shell,
    sj: &Shell,
    axes: (crate::engine::Axis, crate::engine::Axis),
) -> Vec<f64> {
    let (ci, cj) = (components(si.l), components(sj.l));
    let (ni, nj) = (ci.len(), cj.len());
    let mut out = vec![0.0; ni * nj];
    let li = si.l as usize;
    let lj = sj.l as usize;
    let (k, l) = (axes.0.index(), axes.1.index());
    let (ai, bj) = (
        [si.center.x, si.center.y, si.center.z],
        [sj.center.x, sj.center.y, sj.center.z],
    );

    for (ip, &a) in si.exponents.iter().enumerate() {
        for (jp, &b) in sj.exponents.iter().enumerate() {
            let p = a + b;
            // A zero coefficient — the padding of a generally contracted set —
            // makes every term below a signed zero added to an accumulator
            // that starts at `+0`, so skipping it changes no bit; see
            // `pair_data_at`.
            if si.coefficients[ip] == 0.0 || sj.coefficients[jp] == 0.0 {
                continue;
            }
            let weight = si.coefficients[ip] * sj.coefficients[jp];
            let tables = [
                e_table(li, lj, a, b, ai[0] - bj[0]),
                e_table(li, lj, a, b, ai[1] - bj[1]),
                e_table(li, lj, a, b, ai[2] - bj[2]),
            ];
            let centre = [0, 1, 2].map(|d| (a * ai[d] + b * bj[d]) / p);
            let root = (std::f64::consts::PI / p).sqrt();

            for (m, cm) in ci.iter().enumerate() {
                let im = [cm.idx.0, cm.idx.1, cm.idx.2];
                for (n, cn) in cj.iter().enumerate() {
                    let jn = [cn.idx.0, cn.idx.1, cn.idx.2];
                    let mut value = weight;
                    for d in 0..3 {
                        let e = &tables[d];
                        let (i, j) = (im[d], jn[d]);
                        // The power of `r_d` in the operator: 0, 1 or 2.
                        let power = usize::from(d == k) + usize::from(d == l);
                        value *= match power {
                            0 => overlap_1d(e, i, j, p),
                            1 => (e.get(i, j, 1) + centre[d] * e.get(i, j, 0)) * root,
                            _ => {
                                (2.0 * e.get_or_zero(i, j, 2)
                                    + 2.0 * centre[d] * e.get(i, j, 1)
                                    + (centre[d] * centre[d] + 0.5 / p) * e.get(i, j, 0))
                                    * root
                            }
                        };
                    }
                    out[m * nj + n] += value;
                }
            }
        }
    }

    scale_by_component_norms(&mut out, si, sj, &ci, &cj);
    to_pure_2(&out, si, sj)
}

/// The one-dimensional Cartesian moment `⟨i|x^e|j⟩` about the coordinate
/// origin, for any order `e`.
///
/// Helgaker, Jørgensen and Olsen §9.5.4 give the Hermite moments
/// `M_t^0 = δ_t0 √(π/p)` and the recurrence
///
/// ```text
/// M_t^{e+1} = t M_{t-1}^e + P M_t^e + (1/2p) M_{t+1}^e
/// ```
///
/// where `P` is the product centre's coordinate, the operator origin being
/// zero. The integral is then `Σ_t E_t^{ij} M_t^e`.
///
/// [`dipole_block`] and [`second_moment_block`] hard-code `e = 1` and `e = 2`
/// of exactly this, and keep doing so: they are validated against quadrature
/// and against the closed-form engine, and rewriting them to call this would
/// put both moments behind one new piece of arithmetic. A unit test holds this
/// routine equal to each of them instead, which is what makes the general form
/// trustworthy at `e = 3` where there is no hard-coded version to compare with.
fn cartesian_moment_1d(e_table: &ETable, i: usize, j: usize, p: f64, centre: f64, e: usize) -> f64 {
    if e == 0 {
        return overlap_1d(e_table, i, j, p);
    }
    // `M_t^e` is nonzero only for `t ≤ e`, and `E_t^{ij}` only for `t ≤ i + j`,
    // so the table is that small in both directions.
    let width = e + 1;
    let mut moment = vec![0.0; width];
    moment[0] = (std::f64::consts::PI / p).sqrt();
    for order in 0..e {
        let mut next = vec![0.0; width];
        for t in 0..width {
            let mut value = centre * moment[t];
            if t > 0 {
                #[expect(
                    clippy::cast_precision_loss,
                    reason = "t is at most the bounded moment order and never near 2^53"
                )]
                let t_as_f64 = t as f64;
                value += t_as_f64 * moment[t - 1];
            }
            if t + 1 < width {
                value += 0.5 / p * moment[t + 1];
            }
            next[t] = value;
        }
        moment = next;
        debug_assert!(order < e);
    }
    (0..width)
        .map(|t| e_table.get_or_zero(i, j, t) * moment[t])
        .sum()
}

/// `⟨μ|r_k r_l r_m|ν⟩` about the coordinate origin, for one shell pair.
///
/// The three Cartesian directions separate, so each contributes a
/// [`cartesian_moment_1d`] whose order is how many of the three requested axes
/// point along it — zero, one, two or three, summing to three.
pub(crate) fn third_moment_block(
    si: &Shell,
    sj: &Shell,
    axes: (
        crate::engine::Axis,
        crate::engine::Axis,
        crate::engine::Axis,
    ),
) -> Vec<f64> {
    cartesian_moment_block(si, sj, &[axes.0.index(), axes.1.index(), axes.2.index()])
}

/// Shared third/fourth moment contraction; each axis contributes its count.
fn cartesian_moment_block(si: &Shell, sj: &Shell, requested: &[usize]) -> Vec<f64> {
    moment_powers_block(
        si,
        sj,
        [0, 1, 2].map(|d| requested.iter().filter(|&&a| a == d).count()),
    )
}

/// General moments use the same contraction without expanding index tuples.
fn moment_powers_block(si: &Shell, sj: &Shell, powers: [usize; 3]) -> Vec<f64> {
    let (ci, cj) = (components(si.l), components(sj.l));
    let (ni, nj) = (ci.len(), cj.len());
    let mut out = vec![0.0; ni * nj];
    let li = si.l as usize;
    let lj = sj.l as usize;
    let (ai, bj) = (
        [si.center.x, si.center.y, si.center.z],
        [sj.center.x, sj.center.y, sj.center.z],
    );

    for (ip, &a) in si.exponents.iter().enumerate() {
        for (jp, &b) in sj.exponents.iter().enumerate() {
            let p = a + b;
            // A zero coefficient — the padding of a generally contracted set —
            // makes every term below a signed zero added to an accumulator
            // that starts at `+0`, so skipping it changes no bit; see
            // `pair_data_at`.
            if si.coefficients[ip] == 0.0 || sj.coefficients[jp] == 0.0 {
                continue;
            }
            let weight = si.coefficients[ip] * sj.coefficients[jp];
            let tables = [
                e_table(li, lj, a, b, ai[0] - bj[0]),
                e_table(li, lj, a, b, ai[1] - bj[1]),
                e_table(li, lj, a, b, ai[2] - bj[2]),
            ];
            let centre = [0, 1, 2].map(|d| (a * ai[d] + b * bj[d]) / p);

            for (m, cm) in ci.iter().enumerate() {
                let im = [cm.idx.0, cm.idx.1, cm.idx.2];
                for (n, cn) in cj.iter().enumerate() {
                    let jn = [cn.idx.0, cn.idx.1, cn.idx.2];
                    let mut value = weight;
                    for d in 0..3 {
                        value *=
                            cartesian_moment_1d(&tables[d], im[d], jn[d], p, centre[d], powers[d]);
                    }
                    out[m * nj + n] += value;
                }
            }
        }
    }

    scale_by_component_norms(&mut out, si, sj, &ci, &cj);
    to_pure_2(&out, si, sj)
}

pub(crate) fn nuclear_block(si: &Shell, sj: &Shell, mol: &Molecule) -> Vec<f64> {
    let nuclei: Vec<_> = mol
        .atoms
        .iter()
        .map(|atom| (f64::from(atom.z), coordinates(atom.position)))
        .collect();
    nuclear_at(
        si,
        sj,
        coordinates(si.center),
        coordinates(sj.center),
        &nuclei,
    )
}

/// Nuclear attraction with both basis centres and nuclear positions differentiable.
pub(crate) fn nuclear_at<R: Real>(
    si: &Shell,
    sj: &Shell,
    ai: [R; 3],
    bj: [R; 3],
    nuclei: &[(f64, [R; 3])],
) -> Vec<R> {
    let (ci, cj) = (components(si.l), components(sj.l));
    let (ni, nj) = (ci.len(), cj.len());
    let mut out = vec![R::ZERO; ni * nj];

    let li = si.l as usize;
    let lj = sj.l as usize;
    let tmax = li + lj;

    // Hoisted: `tmax` is fixed for the whole shell pair, and the table used to
    // be freshly allocated per primitive pair *per nucleus* — the same
    // allocator-on-the-hot-path mistake the ERI path already fixed with
    // `r_table_into`. Refilled in place, the arithmetic is untouched.
    let mut r = RTable {
        dim: tmax + 1,
        data: vec![R::ZERO; (tmax + 1).pow(4)],
    };
    let mut boys = Vec::new();

    for (ip, &a) in si.exponents.iter().enumerate() {
        for (jp, &b) in sj.exponents.iter().enumerate() {
            let p = a + b;
            // A zero coefficient — the padding of a generally contracted set —
            // makes every term below a signed zero added to an accumulator
            // that starts at `+0`, so skipping it changes no bit; see
            // `pair_data_at`.
            if si.coefficients[ip] == 0.0 || sj.coefficients[jp] == 0.0 {
                continue;
            }
            let weight = si.coefficients[ip] * sj.coefficients[jp];
            let ex = e_table(li, lj, a, b, ai[0] - bj[0]);
            let ey = e_table(li, lj, a, b, ai[1] - bj[1]);
            let ez = e_table(li, lj, a, b, ai[2] - bj[2]);
            let centre = weighted_centre(a, ai, b, bj);

            // Nuclei in a fixed order, so the sum is a pure function of input.
            for &(z, position) in nuclei {
                let pc = [
                    centre[0] - position[0],
                    centre[1] - position[1],
                    centre[2] - position[2],
                ];
                r_table_into(&mut r, &mut boys, tmax, p, pc);
                let charge = -z;

                for (m, cm) in ci.iter().enumerate() {
                    let (ix, iy, iz) = cm.idx;
                    for (n, cn) in cj.iter().enumerate() {
                        let (jx, jy, jz) = cn.idx;
                        let mut acc = R::ZERO;
                        for t in 0..=(ix + jx) {
                            for u in 0..=(iy + jy) {
                                for v in 0..=(iz + jz) {
                                    acc += ex.get(ix, jx, t)
                                        * ey.get(iy, jy, u)
                                        * ez.get(iz, jz, v)
                                        * r.get(0, t, u, v);
                                }
                            }
                        }
                        out[m * nj + n] +=
                            R::from_f64(weight * charge * (2.0 * std::f64::consts::PI / p)) * acc;
                    }
                }
            }
        }
    }

    scale_by_component_norms(&mut out, si, sj, &ci, &cj);
    to_pure_2(&out, si, sj)
}

/// `⟨μ| 1/|r − C| |ν⟩` for one shell pair at many probe points, the blocks
/// written back to back in the order the points are given.
///
/// The same integral [`nuclear_block`] sums over nuclei, without the charge and
/// without the sign — a probe of unit positive charge at each `C`. It is a
/// separate routine rather than a refactor of that one for two reasons. The
/// loops are nested the other way round: a probe grid has thousands of centres
/// against a molecule's handful, so the Hermite expansion has to be built once
/// per primitive pair and reused across every point, where the nuclear kernel
/// can afford to rebuild it. And [`nuclear_block`] is validated arithmetic that
/// the SCF's core Hamiltonian depends on; rewriting it to serve a property
/// would put the energy behind a change made for something else. A test holds
/// the two equal instead — summing this over the nuclei with `−Z` must
/// reproduce the nuclear-attraction matrix exactly.
///
/// The caller is responsible for the block count: this allocates
/// `points.len() × cart_i × cart_j` scratch, so a large grid is passed in
/// chunks (see [`crate::esp`]).
pub(crate) fn potential_blocks(si: &Shell, sj: &Shell, points: &[[f64; 3]]) -> Vec<f64> {
    let (ci, cj) = (components(si.l), components(sj.l));
    let (ni, nj) = (ci.len(), cj.len());
    let stride = ni * nj;

    let li = si.l as usize;
    let lj = sj.l as usize;
    let tmax = li + lj;

    let mut cart = vec![0.0; points.len() * stride];
    let mut r = RTable {
        dim: tmax + 1,
        data: vec![0.0; (tmax + 1).pow(4)],
    };
    let mut boys = Vec::new();

    // Primitive pairs outermost, points innermost: the `E` tables depend only
    // on the pair, the `R` table only on the point through `P − C`.
    for (ip, &a) in si.exponents.iter().enumerate() {
        for (jp, &b) in sj.exponents.iter().enumerate() {
            let p = a + b;
            // A zero coefficient — the padding of a generally contracted set —
            // makes every term below a signed zero added to an accumulator
            // that starts at `+0`, so skipping it changes no bit; see
            // `pair_data_at`.
            if si.coefficients[ip] == 0.0 || sj.coefficients[jp] == 0.0 {
                continue;
            }
            let weight = si.coefficients[ip] * sj.coefficients[jp];
            let ex = e_table(li, lj, a, b, si.center.x - sj.center.x);
            let ey = e_table(li, lj, a, b, si.center.y - sj.center.y);
            let ez = e_table(li, lj, a, b, si.center.z - sj.center.z);
            let centre = si.center.weighted_mean(a, &sj.center, b);
            let scale = weight * (2.0 * std::f64::consts::PI / p);

            for (q, point) in points.iter().enumerate() {
                let pc = [
                    centre.x - point[0],
                    centre.y - point[1],
                    centre.z - point[2],
                ];
                r_table_into(&mut r, &mut boys, tmax, p, pc);
                let block = &mut cart[q * stride..(q + 1) * stride];

                for (m, cm) in ci.iter().enumerate() {
                    let (ix, iy, iz) = cm.idx;
                    for (n, cn) in cj.iter().enumerate() {
                        let (jx, jy, jz) = cn.idx;
                        let mut acc = 0.0;
                        for t in 0..=(ix + jx) {
                            for u in 0..=(iy + jy) {
                                for v in 0..=(iz + jz) {
                                    acc += ex.get(ix, jx, t)
                                        * ey.get(iy, jy, u)
                                        * ez.get(iz, jz, v)
                                        * r.get(0, t, u, v);
                                }
                            }
                        }
                        block[m * nj + n] += scale * acc;
                    }
                }
            }
        }
    }

    let mut out = Vec::with_capacity(points.len() * si.size() * sj.size());
    for q in 0..points.len() {
        let mut block = cart[q * stride..(q + 1) * stride].to_vec();
        scale_by_component_norms(&mut block, si, sj, &ci, &cj);
        out.extend_from_slice(&to_pure_2(&block, si, sj));
    }
    out
}

/// Everything about one primitive pair that the ERI loop needs, computed once.
struct PairData<R = f64> {
    /// Combined exponent `a + b`.
    p: f64,
    /// The **bra** primitive's own exponent, `a`.
    ///
    /// Unused by the value path, which needs only `p`. The derivative path needs
    /// it, because the relation that raises a Gaussian's angular momentum is
    /// `d/dA_x [x^i e^{-a r²}] = 2a·x^{i+1} − i·x^{i-1}` and that `2a` is the
    /// individual exponent, not the pair's sum.
    bra_exponent: f64,
    /// Product of the two contraction coefficients.
    weight: f64,
    /// Gaussian product centre.
    centre: [R; 3],
    /// Hermite expansion coefficients, one table per Cartesian direction.
    x: ETable<R>,
    y: ETable<R>,
    z: ETable<R>,
}

/// The exponent beyond which a primitive pair's Gaussian product prefactor
/// `K = exp(-ab/(a+b)·|A-B|²)` is treated as zero, as libcint's `expcutoff`
/// does (its default is also 60).
///
/// Every integral over the pair carries `K` as a factor (it is `E^{00}_0`, and
/// every other Hermite coefficient is `K` times a polynomial in the
/// displacements), so a dropped pair's contribution is bounded by
/// `e^{-60} ≈ 9e-27` times the remaining factors: normalized contraction
/// coefficients, displacement powers and, for repulsion, `2π^{5/2}/(pq√(p+q))`,
/// which stay many orders of magnitude short of lifting it to the `1e-12`
/// quartet screening threshold. On a 22-atom molecule in cc-pVDZ it removes a
/// quarter of the primitive pairs and close to half the primitive quartets;
/// on a compact one, a few percent.
///
/// The test reads the displacement's plain value, so a dual-number geometry
/// sees the same pair set as the plain one: the dropped terms' derivatives are
/// as negligible as their values.
pub(super) const PRIMITIVE_PAIR_CUTOFF: f64 = 60.0;

/// Whether the primitive pair `(a, b)` at squared centre distance `r2`
/// (bohr²) falls below [`PRIMITIVE_PAIR_CUTOFF`].
pub(super) fn negligible_pair(a: f64, b: f64, r2: f64) -> bool {
    a * b / (a + b) * r2 > PRIMITIVE_PAIR_CUTOFF
}

/// `|A - B|²` of the plain values of two points.
pub(super) fn squared_distance<R: Real>(a: [R; 3], b: [R; 3]) -> f64 {
    (0..3)
        .map(|d| {
            let x = a[d].value() - b[d].value();
            x * x
        })
        .sum()
}

/// Build [`PairData`] for every primitive pair of a shell pair whose
/// contraction weight is not exactly zero.
///
/// The skip changes no bit of any result. Generally contracted sets are
/// stored as segmented shells padded with zero coefficients — cc-pVDZ carbon's
/// third `s` shell lists nine primitives, eight of them zero — and every
/// consumer multiplies a pair's contribution by `weight`, so a zero-weight
/// pair only ever adds a signed zero to an accumulator that starts at `+0.0`.
/// Leaving them in cost ethanol/cc-pVDZ 93M primitive quartets where 21M
/// carry weight.
///
/// A pair whose Gaussian product prefactor `exp(-ab/(a+b)·|A-B|²)` is below
/// `exp(-PRIMITIVE_PAIR_CUTOFF)` is dropped as well; see [`negligible_pair`].
/// That one does change bits, of integrals far below any screening threshold.
fn pair_data_at<R: Real>(
    si: &Shell,
    sj: &Shell,
    li: usize,
    lj: usize,
    ai: [R; 3],
    bj: [R; 3],
) -> Vec<PairData<R>> {
    let r2 = squared_distance(ai, bj);
    let mut out = Vec::with_capacity(si.n_primitives() * sj.n_primitives());
    for (ip, &a) in si.exponents.iter().enumerate() {
        if si.coefficients[ip] == 0.0 {
            continue;
        }
        for (jp, &b) in sj.exponents.iter().enumerate() {
            if sj.coefficients[jp] == 0.0 || negligible_pair(a, b, r2) {
                continue;
            }
            out.push(PairData {
                p: a + b,
                bra_exponent: a,
                weight: si.coefficients[ip] * sj.coefficients[jp],
                centre: weighted_centre(a, ai, b, bj),
                x: e_table(li, lj, a, b, ai[0] - bj[0]),
                y: e_table(li, lj, a, b, ai[1] - bj[1]),
                z: e_table(li, lj, a, b, ai[2] - bj[2]),
            });
        }
    }
    out
}

/// A charge distribution: one shell paired with another, or a shell alone.
///
/// The second case is what makes three- and two-centre integrals possible
/// without a second contraction routine. A shell paired with a unit `s` function
/// of exponent **zero** *is* the shell: the Hermite recursion at `b = 0` has
/// `p = a`, both displacements zero, and `E(0,0,0) = 1`, so it degenerates
/// exactly to the single-Gaussian expansion. Nothing is approximated and no
/// limit is taken — the algebra is the same expression with a term that
/// vanishes.
///
/// That partner cannot be a [`Shell`]: `Shell::new` refuses a non-positive
/// exponent, and rightly, since a Gaussian that does not decay is not a basis
/// function. It is only ever a *bookkeeping* partner, so it exists here and
/// nowhere else.
pub(crate) struct Distribution<'a> {
    /// The shell whose functions are being integrated.
    shell: &'a Shell,
    /// Its partner, or `None` for a lone shell.
    partner: Option<&'a Shell>,
}

impl<'a> Distribution<'a> {
    pub(crate) fn pair(shell: &'a Shell, partner: &'a Shell) -> Self {
        Self {
            shell,
            partner: Some(partner),
        }
    }

    pub(crate) fn single(shell: &'a Shell) -> Self {
        Self {
            shell,
            partner: None,
        }
    }

    /// Angular momentum of the partner: zero when there is none.
    fn partner_l(&self) -> usize {
        self.partner.map_or(0, |s| s.l as usize)
    }

    /// Component list of the partner: the single `s` component when there is
    /// none.
    fn partner_components(&self) -> Vec<Component> {
        self.partner
            .map_or_else(|| components(0), |s| components(s.l))
    }

    /// Per-component normalization of the partner: `1` when there is none, which
    /// is what an `s` function's would be anyway.
    fn partner_norm(&self, component: &Component) -> f64 {
        self.partner.map_or(1.0, |s| {
            s.component_norm(component.powers.0, component.powers.1, component.powers.2)
        })
    }

    /// Primitive data for this distribution.
    fn primitives(&self, li: usize, lj: usize) -> Vec<PairData> {
        self.primitives_at(li, lj, self.centres())
    }

    fn centres(&self) -> [[f64; 3]; 2] {
        [
            coordinates(self.shell.center),
            coordinates(self.partner.unwrap_or(self.shell).center),
        ]
    }

    fn primitives_at<R: Real>(
        &self,
        li: usize,
        lj: usize,
        centres: [[R; 3]; 2],
    ) -> Vec<PairData<R>> {
        match self.partner {
            Some(partner) => pair_data_at(self.shell, partner, li, lj, centres[0], centres[1]),
            None => self
                .shell
                .exponents
                .iter()
                .enumerate()
                // Zero-weight primitives add nothing; see `pair_data_at`.
                .filter(|&(ip, _)| self.shell.coefficients[ip] != 0.0)
                .map(|(ip, &a)| PairData {
                    // b = 0, so p = a, the centre is the shell's own, and both
                    // Gaussian-product displacements vanish.
                    p: a,
                    bra_exponent: a,
                    weight: self.shell.coefficients[ip],
                    centre: centres[0],
                    x: e_table(li, 0, a, 0.0, R::ZERO),
                    y: e_table(li, 0, a, 0.0, R::ZERO),
                    z: e_table(li, 0, a, 0.0, R::ZERO),
                })
                .collect(),
        }
    }
}

/// Derivative of a two-electron block with respect to the **first** centre.
///
/// Returns `[d/dA_x, d/dA_y, d/dA_z]`, each laid out like the value block, where
/// `A` is the centre of `bra.shell`.
///
/// # One centre is enough
///
/// A four-centre integral has four derivatives and this computes one. The other
/// three come from the caller rather than from more code here:
///
/// * `d/dB` is this function on the same quartet with the bra's two shells
///   exchanged — `(ij|kl) = (ji|kl)` with the first two indices transposed.
/// * `d/dC` and `d/dD` are this function with bra and ket exchanged, using
///   `(ij|kl) = (kl|ij)`.
///
/// That is the same reuse `three_centre_block` already makes of
/// [`coulomb_block`], and it is why the expensive path is written once. The
/// fourth derivative is also obtainable from translational invariance —
/// `d/dA + d/dB + d/dC + d/dD = 0` — which a test uses as an independent check
/// rather than as a shortcut.
///
/// # The relation, and the one place it interacts with the sign
///
/// `d/dA_x (ij|kl) = 2a·(i+1,j|kl) − i·(i-1,j|kl)`, the same raise-and-lower as
/// everywhere else, applied to the bra's first index. The `(−1)^(t+u+v)` factor
/// in the inner sum belongs to the **ket** — it comes from differentiating the
/// second charge distribution — so raising a bra index does not touch it. Had
/// the derivative been taken on a ket centre instead, that sign would move with
/// the shifted index, which is exactly why this function does one side and the
/// caller permutes rather than the sign being parameterized.
#[allow(clippy::too_many_lines)]
pub(crate) fn coulomb_derivative_block(
    bra: &Distribution<'_>,
    ket: &Distribution<'_>,
) -> [Vec<f64>; 3] {
    const TWO_PI_POW_2_5: f64 = 34.986_836_655_249_725; // 2 pi^{5/2}

    let (ci, cj) = (components(bra.shell.l), bra.partner_components());
    let (ck, cl) = (components(ket.shell.l), ket.partner_components());
    let (ni, nj, nk, nl) = (ci.len(), cj.len(), ck.len(), cl.len());
    let size = ni * nj * nk * nl;
    let mut out = [vec![0.0; size], vec![0.0; size], vec![0.0; size]];

    let (lia, lja) = (bra.shell.l as usize, bra.partner_l());
    let (lkb, llb) = (ket.shell.l as usize, ket.partner_l());
    // One taller than the value path, because the raise reaches `i + 1` and `t`
    // with it.
    let tmax = lia + 1 + lja + lkb + llb;

    // The bra tables are built one order taller; the ket's are unchanged.
    let ab: Vec<PairData> = bra.primitives(lia + 1, lja);
    let cd: Vec<PairData> = ket.primitives(lkb, llb);

    let mut r = RTable {
        dim: tmax + 1,
        data: vec![0.0; (tmax + 1).pow(4)],
    };
    let mut boys = Vec::with_capacity(tmax + 1);

    // The same two-step contraction as `coulomb_block`, with the bra simplex
    // one order larger because the raised component reaches `l_ab + 1`. Each
    // of the six shifted bra contractions the derivative needs then reads the
    // ket-summed intermediate `g` rather than redoing the ket sum — which is
    // what made the derivative kernel six times the cost of the value kernel
    // per quartet before 2026-09-02, on top of the value kernel's own
    // redundancy.
    let (l_ab, n_ket) = (lia + 1 + lja, nk * nl);
    let g_dim = l_ab + 1;
    let g_index =
        |os: usize, t: usize, u: usize, v: usize| ((os * g_dim + t) * g_dim + u) * g_dim + v;
    let mut g = vec![0.0; n_ket * g_dim * g_dim * g_dim];
    let mut ket_factors: Vec<Vec<(usize, usize, usize, f64)>> = vec![Vec::new(); n_ket];

    for pab in &ab {
        g.fill(0.0);
        for pcd in &cd {
            let alpha = pab.p * pcd.p / (pab.p + pcd.p);
            let pq = [
                pab.centre[0] - pcd.centre[0],
                pab.centre[1] - pcd.centre[1],
                pab.centre[2] - pcd.centre[2],
            ];
            r_table_into(&mut r, &mut boys, tmax, alpha, pq);
            let prefactor =
                TWO_PI_POW_2_5 / (pab.p * pcd.p * (pab.p + pcd.p).sqrt()) * pab.weight * pcd.weight;

            for (o, co) in ck.iter().enumerate() {
                let (kx, ky, kz) = co.idx;
                for (sidx, cs) in cl.iter().enumerate() {
                    let (lx, ly, lz) = cs.idx;
                    let list = &mut ket_factors[o * nl + sidx];
                    list.clear();
                    for tt in 0..=(kx + lx) {
                        let ex = pcd.x.get(kx, lx, tt);
                        if ex == 0.0 {
                            continue;
                        }
                        for uu in 0..=(ky + ly) {
                            let exy = ex * pcd.y.get(ky, ly, uu);
                            if exy == 0.0 {
                                continue;
                            }
                            for vv in 0..=(kz + lz) {
                                let e = exy * pcd.z.get(kz, lz, vv);
                                if e == 0.0 {
                                    continue;
                                }
                                // (-1)^(tt+uu+vv) from differentiating the
                                // second charge cloud. Belongs to the ket, so
                                // a shifted bra index leaves it alone.
                                let signed = if (tt + uu + vv) % 2 == 0 { e } else { -e };
                                list.push((tt, uu, vv, signed));
                            }
                        }
                    }
                }
            }

            for (os, list) in ket_factors.iter().enumerate() {
                for t in 0..=l_ab {
                    for u in 0..=(l_ab - t) {
                        for v in 0..=(l_ab - t - u) {
                            let mut acc = 0.0;
                            for &(tt, uu, vv, f) in list {
                                acc += f * r.get(0, t + tt, u + uu, v + vv);
                            }
                            g[g_index(os, t, u, v)] += prefactor * acc;
                        }
                    }
                }
            }
        }

        // The bra step: the value contraction at arbitrary bra powers, over
        // the ket-summed intermediate. Written as a closure over the ket index
        // and the bra triple, which is all that varies between the six calls.
        let contract =
            |os: usize, jx: usize, jy: usize, jz: usize, bra: (usize, usize, usize)| -> f64 {
                let (bx, by, bz) = bra;
                let mut acc = 0.0;
                for t in 0..=(bx + jx) {
                    let ex = pab.x.get(bx, jx, t);
                    if ex == 0.0 {
                        continue;
                    }
                    for u in 0..=(by + jy) {
                        let exy = ex * pab.y.get(by, jy, u);
                        if exy == 0.0 {
                            continue;
                        }
                        for v in 0..=(bz + jz) {
                            let e_ab = exy * pab.z.get(bz, jz, v);
                            if e_ab == 0.0 {
                                continue;
                            }
                            acc += e_ab * g[g_index(os, t, u, v)];
                        }
                    }
                }
                acc
            };

        let a = pab.bra_exponent;
        for (m, cm) in ci.iter().enumerate() {
            let (ix, iy, iz) = cm.idx;
            for (n, cn) in cj.iter().enumerate() {
                let (jx, jy, jz) = cn.idx;
                let row = (m * nj + n) * n_ket;
                for os in 0..n_ket {
                    let idx = row + os;
                    let dx = 2.0 * a * contract(os, jx, jy, jz, (ix + 1, iy, iz))
                        - if ix > 0 {
                            ix as f64 * contract(os, jx, jy, jz, (ix - 1, iy, iz))
                        } else {
                            0.0
                        };
                    let dy = 2.0 * a * contract(os, jx, jy, jz, (ix, iy + 1, iz))
                        - if iy > 0 {
                            iy as f64 * contract(os, jx, jy, jz, (ix, iy - 1, iz))
                        } else {
                            0.0
                        };
                    let dz = 2.0 * a * contract(os, jx, jy, jz, (ix, iy, iz + 1))
                        - if iz > 0 {
                            iz as f64 * contract(os, jx, jy, jz, (ix, iy, iz - 1))
                        } else {
                            0.0
                        };
                    out[0][idx] += dx;
                    out[1][idx] += dy;
                    out[2][idx] += dz;
                }
            }
        }
    }

    // Per-component normalization, exactly as the value path applies it: the
    // relation is between unnormalized primitives, so the *original*
    // component's norm is the right one. The ket norms are looked up once per
    // block, as there.
    let norm_k: Vec<f64> = ck
        .iter()
        .map(|co| {
            ket.shell
                .component_norm(co.powers.0, co.powers.1, co.powers.2)
        })
        .collect();
    let norm_l: Vec<f64> = cl.iter().map(|cs| ket.partner_norm(cs)).collect();
    for (m, cm) in ci.iter().enumerate() {
        let ni_ = bra
            .shell
            .component_norm(cm.powers.0, cm.powers.1, cm.powers.2);
        for (n, cn) in cj.iter().enumerate() {
            let nj_ = bra.partner_norm(cn);
            for (o, &nk_) in norm_k.iter().enumerate() {
                for (sidx, &nl_) in norm_l.iter().enumerate() {
                    let idx = ((m * nj + n) * nk + o) * nl + sidx;
                    let scale = ni_ * nj_ * nk_ * nl_;
                    for axis in &mut out {
                        axis[idx] *= scale;
                    }
                }
            }
        }
    }
    // As everywhere else: identity in a Cartesian basis, load-bearing in a
    // spherical one.
    let shells = [Some(bra.shell), bra.partner, Some(ket.shell), ket.partner];
    [
        to_pure_4(&out[0], shells),
        to_pure_4(&out[1], shells),
        to_pure_4(&out[2], shells),
    ]
}

/// The Coulomb contraction over two charge distributions.
///
/// Every two-electron entry point goes through here — four-centre, three-centre
/// and two-centre — so the recursions, the sign convention on the ket Hermites
/// and the `2π^{5/2}` prefactor exist once. Duplicating this loop for the
/// reduced cases is the obvious implementation and the one that drifts: a fix to
/// one copy that misses the others is invisible until a specific angular
/// momentum on a specific centre count is exercised.
pub(crate) fn coulomb_block(bra: &Distribution<'_>, ket: &Distribution<'_>) -> Vec<f64> {
    let [a, b] = bra.centres();
    let [c, d] = ket.centres();
    coulomb_at(bra, ket, [a, b, c, d])
}

// Structural-zero elision compares the ENTIRE scalar with zero. For Dual,
// a zero value with a nonzero tangent must survive (e.g. odd functions at a
// symmetric geometry). This is algebraic sparsity, not threshold screening.
pub(crate) fn coulomb_at<R: Real>(
    bra: &Distribution<'_>,
    ket: &Distribution<'_>,
    centres: [[R; 3]; 4],
) -> Vec<R> {
    coulomb_with(Interaction::Coulomb, bra, ket, centres)
}

/// [`coulomb_at`] over any operator of [`Interaction`]: the one contraction,
/// with the Hermite integrals of the chosen operator.
pub(crate) fn coulomb_with<R: Real>(
    interaction: Interaction,
    bra: &Distribution<'_>,
    ket: &Distribution<'_>,
    centres: [[R; 3]; 4],
) -> Vec<R> {
    coulomb_seeded(&interaction, bra, ket, centres)
}

/// How a Coulomb-type contraction fills its Hermite integrals for one
/// primitive quartet: the only thing that differs between the two-electron
/// operators this engine contracts.
///
/// The contraction multiplies every table by `2π^{5/2}/(pq√(p+q))` and the
/// recurrence of [`radial_table_into`] raises indices with the reduced
/// exponent `α = pq/(p+q)`, so an operator whose spherical integral is
/// `G(R²)` hands that recurrence the seeds
/// `(2 d/dR²)ⁿ G / [(−2α)ⁿ · 2π^{5/2}/(pq√(p+q))]`. [`Interaction`] is the
/// Coulomb operator and its two attenuated parts; the Gaussian-geminal
/// operators of explicitly correlated methods are the other implementor.
trait HermiteSeed<R: Real> {
    /// Fill `r` for bra and ket exponents `p`, `q` a vector `pq` apart.
    /// `boys` and `seeds` are caller-owned scratch.
    #[allow(clippy::too_many_arguments)]
    fn fill(
        &self,
        r: &mut RTable<R>,
        boys: &mut Vec<R>,
        seeds: &mut Vec<R>,
        tmax: usize,
        p: f64,
        q: f64,
        pq: [R; 3],
    );
}

impl<R: Real> HermiteSeed<R> for Interaction {
    fn fill(
        &self,
        r: &mut RTable<R>,
        boys: &mut Vec<R>,
        seeds: &mut Vec<R>,
        tmax: usize,
        p: f64,
        q: f64,
        pq: [R; 3],
    ) {
        let alpha = p * q / (p + q);
        if *self == Interaction::Coulomb {
            r_table_into(r, boys, tmax, alpha, pq);
        } else {
            attenuated_r_table_into(r, boys, seeds, tmax, alpha, pq, *self);
        }
    }
}

/// The contraction of [`coulomb_with`] over any [`HermiteSeed`].
fn coulomb_seeded<R: Real, S: HermiteSeed<R>>(
    seed: &S,
    bra: &Distribution<'_>,
    ket: &Distribution<'_>,
    centres: [[R; 3]; 4],
) -> Vec<R> {
    // Precompute every primitive-pair E table once.
    //
    // Previously the `cd` tables were built inside the `ab` primitive loops, so
    // each was rebuilt `n_a * n_b` times — nine-fold redundant for the
    // three-primitive contractions STO-3G uses, and worse for larger sets. The
    // tables depend only on their own pair, so they hoist out entirely.
    let (lia, lja) = (bra.shell.l as usize, bra.partner_l());
    let (lkb, llb) = (ket.shell.l as usize, ket.partner_l());
    let ab = bra.primitives_at(lia, lja, [centres[0], centres[1]]);
    let cd = ket.primitives_at(lkb, llb, [centres[2], centres[3]]);
    coulomb_contracted(seed, bra, ket, &ab, &cd)
}

/// The body of [`coulomb_seeded`] over primitive-pair data the caller built.
///
/// `ab` and `cd` must be what `primitives_at` returns for `bra` and `ket` at
/// their own angular momenta. The dense array builds them once per shell pair
/// and hands the same tables to every quartet the pair takes part in, which
/// is the same arithmetic as building them per quartet, and the same bits.
#[allow(clippy::too_many_lines)]
fn coulomb_contracted<R: Real, S: HermiteSeed<R>>(
    seed: &S,
    bra: &Distribution<'_>,
    ket: &Distribution<'_>,
    ab: &[PairData<R>],
    cd: &[PairData<R>],
) -> Vec<R> {
    const TWO_PI_POW_2_5: f64 = 34.986_836_655_249_725; // 2 pi^{5/2}

    let (ci, cj) = (components(bra.shell.l), bra.partner_components());
    let (ck, cl) = (components(ket.shell.l), ket.partner_components());
    let (ni, nj, nk, nl) = (ci.len(), cj.len(), ck.len(), cl.len());
    let mut out = vec![R::ZERO; ni * nj * nk * nl];

    let (lia, lja) = (bra.shell.l as usize, bra.partner_l());
    let (lkb, llb) = (ket.shell.l as usize, ket.partner_l());
    let tmax = lia + lja + lkb + llb;

    // One R buffer for the whole quartet: `tmax` is constant here, while the
    // table is rebuilt for every primitive quartet.
    let mut r = RTable {
        dim: tmax + 1,
        data: vec![R::ZERO; (tmax + 1).pow(4)],
    };
    let mut boys = Vec::with_capacity(tmax + 1);
    // Scratch of the seeds that are not the plain Boys ladder (attenuated and
    // geminal operators); the Coulomb branch never touches it.
    let mut seeds: Vec<R> = Vec::new();

    // The contraction in two steps rather than one, which is the whole of the
    // McMurchie–Davidson economy and was missing here until 2026-09-02.
    //
    // Written as one nested loop, every bra component pair `(m, n)` re-did the
    // ket sum `Σ_{tt,uu,vv} (−1)^{tt+uu+vv} E_cd R(t+tt, u+uu, v+vv)` for every
    // `(t, u, v)` it needed — the same sum, for the same ket pair `(o, s)`, as
    // many times as there are bra pairs. Done once per ket pair into `g`, the
    // bra step is a short dot product over the bra's own Hermite indices.
    //
    // Two facts bound the intermediate. Only `t + u + v ≤ l_ab` is ever read,
    // because a bra component's powers sum to the shell's angular momentum, so
    // `g` is filled over that simplex and not the cube. And `g` accumulates over
    // the KET primitives for a fixed bra primitive, since the bra factor `E_ab`
    // is common to all of them — the bra step then runs once per bra primitive
    // pair rather than once per primitive quartet.
    let l_ab = lia + lja;
    let (g_dim, n_ket) = (l_ab + 1, nk * nl);
    let g_index =
        |os: usize, t: usize, u: usize, v: usize| ((os * g_dim + t) * g_dim + u) * g_dim + v;
    let mut g = vec![R::ZERO; n_ket * g_dim * g_dim * g_dim];
    // The non-zero ket Hermite factors per ket pair, with the ket sign folded
    // in: a list rather than a cube, because a `p` component has three of them
    // where the cube would hold twenty-seven.
    let mut ket_factors: Vec<Vec<(usize, usize, usize, R)>> = vec![Vec::new(); n_ket];

    for pab in ab {
        g.fill(R::ZERO);
        for pcd in cd {
            let pq = [
                pab.centre[0] - pcd.centre[0],
                pab.centre[1] - pcd.centre[1],
                pab.centre[2] - pcd.centre[2],
            ];
            seed.fill(&mut r, &mut boys, &mut seeds, tmax, pab.p, pcd.p, pq);
            // The ket weight here, the bra weight at the bra step: a family of
            // generally contracted shells (`family`) then shares `g` between
            // its bra members, and every path evaluates an element by the
            // same association — `(e_ab·w_ab)·Σ ((base·w_cd)·acc)`.
            let prefactor = TWO_PI_POW_2_5 / (pab.p * pcd.p * (pab.p + pcd.p).sqrt()) * pcd.weight;

            for (o, co) in ck.iter().enumerate() {
                let (kx, ky, kz) = co.idx;
                for (sidx, cs) in cl.iter().enumerate() {
                    let (lx, ly, lz) = cs.idx;
                    let list = &mut ket_factors[o * nl + sidx];
                    list.clear();
                    for tt in 0..=(kx + lx) {
                        let ex = pcd.x.get(kx, lx, tt);
                        if ex == R::ZERO {
                            continue;
                        }
                        for uu in 0..=(ky + ly) {
                            let exy = ex * pcd.y.get(ky, ly, uu);
                            if exy == R::ZERO {
                                continue;
                            }
                            for vv in 0..=(kz + lz) {
                                let e = exy * pcd.z.get(kz, lz, vv);
                                if e == R::ZERO {
                                    continue;
                                }
                                // (-1)^(tt+uu+vv) from differentiating the
                                // second charge cloud.
                                let signed = if (tt + uu + vv) % 2 == 0 { e } else { -e };
                                list.push((tt, uu, vv, signed));
                            }
                        }
                    }
                }
            }

            for (os, list) in ket_factors.iter().enumerate() {
                for t in 0..=l_ab {
                    for u in 0..=(l_ab - t) {
                        for v in 0..=(l_ab - t - u) {
                            let mut acc = R::ZERO;
                            for &(tt, uu, vv, f) in list {
                                acc += f * r.get(0, t + tt, u + uu, v + vv);
                            }
                            g[g_index(os, t, u, v)] += R::from_f64(prefactor) * acc;
                        }
                    }
                }
            }
        }

        // The bra step, once per bra primitive pair.
        for (m, cm) in ci.iter().enumerate() {
            let (ix, iy, iz) = cm.idx;
            for (n, cn) in cj.iter().enumerate() {
                let (jx, jy, jz) = cn.idx;
                let row = (m * nj + n) * n_ket;
                for t in 0..=(ix + jx) {
                    let ex = pab.x.get(ix, jx, t);
                    if ex == R::ZERO {
                        continue;
                    }
                    for u in 0..=(iy + jy) {
                        let exy = ex * pab.y.get(iy, jy, u);
                        if exy == R::ZERO {
                            continue;
                        }
                        for v in 0..=(iz + jz) {
                            let e_ab = exy * pab.z.get(iz, jz, v);
                            if e_ab == R::ZERO {
                                continue;
                            }
                            let weighted = e_ab * R::from_f64(pab.weight);
                            for os in 0..n_ket {
                                out[row + os] += weighted * g[g_index(os, t, u, v)];
                            }
                        }
                    }
                }
            }
        }
    }

    // Per-component normalization for every index that has one. The ket norms
    // depend only on their own component, so they are looked up once per block
    // and not once per element; the product keeps its order.
    let norm_k: Vec<f64> = ck
        .iter()
        .map(|co| {
            ket.shell
                .component_norm(co.powers.0, co.powers.1, co.powers.2)
        })
        .collect();
    let norm_l: Vec<f64> = cl.iter().map(|cs| ket.partner_norm(cs)).collect();
    for (m, cm) in ci.iter().enumerate() {
        let ni_ = bra
            .shell
            .component_norm(cm.powers.0, cm.powers.1, cm.powers.2);
        for (n, cn) in cj.iter().enumerate() {
            let nj_ = bra.partner_norm(cn);
            for (o, &nk_) in norm_k.iter().enumerate() {
                for (s, &nl_) in norm_l.iter().enumerate() {
                    out[((m * nj + n) * nk + o) * nl + s] *= R::from_f64(ni_ * nj_ * nk_ * nl_);
                }
            }
        }
    }
    out
}

/// One contracted `(ij|kl)` shell-quartet block.
pub(crate) fn eri_block(si: &Shell, sj: &Shell, sk: &Shell, sl: &Shell) -> Vec<f64> {
    let out = coulomb_block(&Distribution::pair(si, sj), &Distribution::pair(sk, sl));
    to_pure_4(&out, [Some(si), Some(sj), Some(sk), Some(sl)])
}

/// One contracted shell-quartet block over any operator of [`Interaction`].
///
/// For [`Interaction::Coulomb`] this is [`eri_block`] to the bit: the same
/// calls in the same order.
pub(crate) fn eri_block_with(
    interaction: Interaction,
    si: &Shell,
    sj: &Shell,
    sk: &Shell,
    sl: &Shell,
) -> Vec<f64> {
    let (bra, ket) = (Distribution::pair(si, sj), Distribution::pair(sk, sl));
    let [a, b] = bra.centres();
    let [c, d] = ket.centres();
    let out = coulomb_with(interaction, &bra, &ket, [a, b, c, d]);
    to_pure_4(&out, [Some(si), Some(sj), Some(sk), Some(sl)])
}

/// Scalar-generic four-centre value kernel, including pure-shell transforms.
pub(crate) fn eri_at<R: Real>(shells: [&Shell; 4], centres: [[R; 3]; 4]) -> Vec<R> {
    let [si, sj, sk, sl] = shells;
    let out = coulomb_at(
        &Distribution::pair(si, sj),
        &Distribution::pair(sk, sl),
        centres,
    );
    to_pure_4(&out, shells.map(Some))
}

fn coordinates(point: Point) -> [f64; 3] {
    [point.x, point.y, point.z]
}

fn weighted_centre<R: Real>(a: f64, ai: [R; 3], b: f64, bj: [R; 3]) -> [R; 3] {
    let total = R::from_f64(a + b);
    [0, 1, 2].map(|d| (R::from_f64(a) * ai[d] + R::from_f64(b) * bj[d]) / total)
}

/// A contracted three-centre block `(ij|P)`, row-major over `i`, `j`, `P`.
///
/// The Coulomb metric between an AO product distribution and a single auxiliary
/// function — the object density fitting is built from.
///
/// The reference route. A fit builds these through [`three_centre`], which
/// prepares each side once; the tests hold that kernel to this one element by
/// element.
#[cfg(test)]
pub(crate) fn three_centre_block(si: &Shell, sj: &Shell, sp: &Shell) -> Vec<f64> {
    let out = coulomb_block(&Distribution::pair(si, sj), &Distribution::single(sp));
    // The fourth index is the absent partner: extent one, nothing to transform.
    to_pure_4(&out, [Some(si), Some(sj), Some(sp), None])
}

/// A contracted two-centre block `(P|Q)`, row-major over `P`, `Q`.
///
/// The fitting metric. Inverting it is what turns three-centre integrals into
/// fitting coefficients.
pub(crate) fn two_centre_block(sp: &Shell, sq: &Shell) -> Vec<f64> {
    let out = coulomb_block(&Distribution::single(sp), &Distribution::single(sq));
    to_pure_4(&out, [Some(sp), None, Some(sq), None])
}

/// Scalar-generic three-centre value kernel `(ij|P)`, row-major over `i`, `j`,
/// `P`, including pure-shell transforms.
///
/// The lone auxiliary shell's bookkeeping partner sits on the shell's own
/// centre, so that centre is passed twice and carries the same tangent.
pub(crate) fn three_centre_at<R: Real>(shells: [&Shell; 3], centres: [[R; 3]; 3]) -> Vec<R> {
    let [si, sj, sp] = shells;
    let [a, b, p] = centres;
    let out = coulomb_at(
        &Distribution::pair(si, sj),
        &Distribution::single(sp),
        [a, b, p, p],
    );
    to_pure_4(&out, [Some(si), Some(sj), Some(sp), None])
}

/// Scalar-generic two-centre value kernel `(P|Q)`, row-major over `P`, `Q`,
/// including pure-shell transforms.
pub(crate) fn two_centre_at<R: Real>(shells: [&Shell; 2], centres: [[R; 3]; 2]) -> Vec<R> {
    let [sp, sq] = shells;
    let [p, q] = centres;
    let out = coulomb_at(
        &Distribution::single(sp),
        &Distribution::single(sq),
        [p, p, q, q],
    );
    to_pure_4(&out, [Some(sp), None, Some(sq), None])
}

fn scale_by_component_norms<R: Real>(
    block: &mut [R],
    si: &Shell,
    sj: &Shell,
    ci: &[Component],
    cj: &[Component],
) {
    let nj = cj.len();
    for (m, cm) in ci.iter().enumerate() {
        let n_i = si.component_norm(cm.powers.0, cm.powers.1, cm.powers.2);
        for (n, cn) in cj.iter().enumerate() {
            let n_j = sj.component_norm(cn.powers.0, cn.powers.1, cn.powers.2);
            block[m * nj + n] *= R::from_f64(n_i * n_j);
        }
    }
}

pub(crate) fn check_angular_momentum(basis: &BasisSet) -> Result<()> {
    if let Some(shell) = basis.shells.iter().find(|s| s.l > MAX_ANGULAR_MOMENTUM) {
        return Err(QError::Unsupported {
            what: format!("angular momentum l = {}", shell.l),
            hint: Some(format!(
                "the McMurchie-Davidson engine is bounded at l = {MAX_ANGULAR_MOMENTUM}"
            )),
        });
    }
    Ok(())
}

fn require_value(derivative: Derivative) -> Result<()> {
    if derivative != Derivative::Value {
        return Err(QError::Unsupported {
            what: format!("{derivative:?} derivative integrals"),
            hint: Some(
                "analytic derivative integrals are not in this engine; numerical \
                 gradients are available"
                    .into(),
            ),
        });
    }
    Ok(())
}

impl IntegralEngine for MdEngine {
    fn name(&self) -> &'static str {
        "native-md"
    }

    fn one_electron(
        &self,
        ctx: &Ctx,
        mol: &Molecule,
        basis: &BasisSet,
        operator: OneElectronOperator,
        derivative: Derivative,
    ) -> Result<Matrix<f64>> {
        operator.validate()?;
        check_angular_momentum(basis)?;
        require_value(derivative)?;
        ctx.check_cancelled()?;

        let n = basis.n_functions();
        let offsets = basis.shell_offsets();
        let mut out = Matrix::zeros_budgeted(ctx, n, n)?;

        for (i, si) in basis.shells.iter().enumerate() {
            ctx.check_cancelled()?;
            for (j, sj) in basis.shells.iter().enumerate().take(i + 1) {
                let block = match operator {
                    OneElectronOperator::Overlap => overlap_kinetic_block(si, sj).0,
                    OneElectronOperator::Kinetic => overlap_kinetic_block(si, sj).1,
                    OneElectronOperator::NuclearAttraction => nuclear_block(si, sj, mol),
                    OneElectronOperator::Dipole(axis) => dipole_block(si, sj, axis),
                    OneElectronOperator::SecondMoment(k, l) => second_moment_block(si, sj, (k, l)),
                    OneElectronOperator::ThirdMoment(k, l, m) => {
                        third_moment_block(si, sj, (k, l, m))
                    }
                    OneElectronOperator::FourthMoment(i, j, k, l) => cartesian_moment_block(
                        si,
                        sj,
                        &[i.index(), j.index(), k.index(), l.index()],
                    ),
                    OneElectronOperator::CartesianMoment(powers) => {
                        moment_powers_block(si, sj, powers.map(usize::from))
                    }
                };
                let nj = sj.size();
                for m in 0..si.size() {
                    for k in 0..nj {
                        let (row, col) = (offsets[i] + m, offsets[j] + k);
                        let value = block[m * nj + k];
                        out.set(row, col, value);
                        out.set(col, row, value); // every operator here is symmetric
                    }
                }
            }
        }
        if matches!(operator, OneElectronOperator::CartesianMoment(_)) && !out.all_finite() {
            return Err(QError::Numeric {
                operation: "native-md::cartesian_moment".into(),
                message: "nonfinite Cartesian moment integral".into(),
            });
        }
        Ok(out)
    }

    fn eri_dense(
        &self,
        ctx: &Ctx,
        basis: &BasisSet,
        screening: Screening,
        derivative: Derivative,
    ) -> Result<Vec<f64>> {
        check_angular_momentum(basis)?;
        require_value(derivative)?;
        eri_dense_with(ctx, basis, screening, Interaction::Coulomb)
    }

    fn eri_packed(
        &self,
        ctx: &Ctx,
        basis: &BasisSet,
        screening: Screening,
        derivative: Derivative,
    ) -> Result<Option<crate::packed::PackedEri>> {
        check_angular_momentum(basis)?;
        require_value(derivative)?;
        eri_packed_with(ctx, basis, screening, Interaction::Coulomb).map(Some)
    }
}

/// The native engine with a chosen four-centre kernel
/// ([`MdEngine::with_kernel`]).
///
/// With [`EriKernel::Scalar`] it is [`MdEngine`] in every respect, name and
/// bits included. With [`EriKernel::Matrix`] the two-electron arrays come
/// from the matrix-form kernel: the same integrals to rounding (not to the
/// bit), under the name `native-md-matrix`, so a record made with it is told
/// apart from one made with the default. One-electron integrals are
/// [`MdEngine`]'s under either choice.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MdKernelEngine {
    kernel: EriKernel,
}

impl MdKernelEngine {
    pub(crate) fn new(kernel: EriKernel) -> Self {
        Self { kernel }
    }

    /// The kernel this engine evaluates four-centre integrals with.
    #[must_use]
    pub fn kernel(&self) -> EriKernel {
        self.kernel
    }
}

impl IntegralEngine for MdKernelEngine {
    fn name(&self) -> &'static str {
        match self.kernel {
            EriKernel::Scalar => MdEngine.name(),
            EriKernel::Matrix => "native-md-matrix",
        }
    }

    fn one_electron(
        &self,
        ctx: &Ctx,
        mol: &Molecule,
        basis: &BasisSet,
        operator: OneElectronOperator,
        derivative: Derivative,
    ) -> Result<Matrix<f64>> {
        MdEngine.one_electron(ctx, mol, basis, operator, derivative)
    }

    /// For [`EriKernel::Matrix`] the packed array unpacked, so the promise
    /// of [`IntegralEngine::eri_packed`] holds by construction.
    fn eri_dense(
        &self,
        ctx: &Ctx,
        basis: &BasisSet,
        screening: Screening,
        derivative: Derivative,
    ) -> Result<Vec<f64>> {
        match self.kernel {
            EriKernel::Scalar => MdEngine.eri_dense(ctx, basis, screening, derivative),
            EriKernel::Matrix => {
                check_angular_momentum(basis)?;
                require_value(derivative)?;
                matrix_form::eri_packed_matrix(ctx, basis, screening)?.unpack(ctx)
            }
        }
    }

    fn eri_packed(
        &self,
        ctx: &Ctx,
        basis: &BasisSet,
        screening: Screening,
        derivative: Derivative,
    ) -> Result<Option<crate::packed::PackedEri>> {
        match self.kernel {
            EriKernel::Scalar => MdEngine.eri_packed(ctx, basis, screening, derivative),
            EriKernel::Matrix => {
                check_angular_momentum(basis)?;
                require_value(derivative)?;
                matrix_form::eri_packed_matrix(ctx, basis, screening).map(Some)
            }
        }
    }

    /// The direct handle with this engine's kernel
    /// ([`crate::Direct::with_kernel`]); the default handle for
    /// [`EriKernel::Scalar`].
    fn direct(&self, ctx: &Ctx, basis: &BasisSet, screening: Screening) -> Result<crate::Direct> {
        crate::Direct::new(ctx, basis, screening)?.with_kernel(ctx, self.kernel)
    }
}

pub(crate) use family::QuartetScratch;

/// The shell-pair data of a basis, built once and held: its shell families
/// and, per pair of families, the primitive pairs that survive
/// [`PRIMITIVE_PAIR_CUTOFF`] with their Hermite tables — what the dense build
/// plans per call (`plan_dense`) and an integral-direct handle keeps for
/// every build it serves.
///
/// A family pair too far apart for any primitive pair to survive holds an
/// empty list: its quartets are still defined (every block is zero, as
/// `eri_block_with` gives), and cost nothing.
pub(crate) struct ShellPairs {
    families: Vec<family::Family>,
    /// The family of each shell.
    family_of: Vec<usize>,
    /// Family pairs `(a, b)`, `b ≤ a`, at `a(a+1)/2 + b`.
    pairs: Vec<family::FamilyPair>,
    /// The same pairs in matrix form, when the opt-in matrix-form kernel
    /// evaluates the Coulomb blocks ([`Self::with_matrix_form`]).
    matrix: Option<Vec<matrix_form::MatrixPair>>,
}

impl std::fmt::Debug for ShellPairs {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ShellPairs")
            .field("families", &self.families.len())
            .field("pairs", &self.pairs.len())
            .finish_non_exhaustive()
    }
}

impl ShellPairs {
    /// Build every family pair's primitive data, in parallel over pairs; each
    /// is a pure function of its two families.
    pub(crate) fn new(ctx: &Ctx, basis: &BasisSet) -> Result<Self> {
        ctx.check_cancelled()?;
        let families = family::families(&basis.shells);
        let nf = families.len();
        let mut family_of = vec![0; basis.shells.len()];
        for (index, members) in families.iter().enumerate() {
            for &shell in members {
                family_of[shell] = index;
            }
        }
        let pairs: Vec<family::FamilyPair> = (0..nf)
            .flat_map(|a| (0..=a).map(move |b| (a, b)))
            .collect::<Vec<_>>()
            .par_iter()
            .map(|&(a, b)| family::FamilyPair::new(&basis.shells, &families[a], &families[b]))
            .collect();
        ctx.check_cancelled()?;
        Ok(Self {
            families,
            family_of,
            pairs,
            matrix: None,
        })
    }

    /// This list with every pair's matrix form beside it, so that
    /// [`Self::blocks_into`] evaluates Coulomb blocks with the matrix-form
    /// kernel ([`crate::EriKernel::Matrix`]) instead of the default one.
    pub(crate) fn with_matrix_form(mut self, ctx: &Ctx, basis: &BasisSet) -> Result<Self> {
        ctx.check_cancelled()?;
        let matrix: Vec<matrix_form::MatrixPair> = self
            .pairs
            .par_iter()
            .map(|pair| matrix_form::MatrixPair::new(&basis.shells, pair))
            .collect();
        ctx.check_cancelled()?;
        self.matrix = Some(matrix);
        Ok(self)
    }

    /// The family holding `shell`.
    pub(crate) fn family_of(&self, shell: usize) -> usize {
        self.family_of[shell]
    }

    /// The shells of family `index`, ascending and consecutive.
    pub(crate) fn family(&self, index: usize) -> &[usize] {
        &self.families[index]
    }

    /// Position of the family pair `(a, b)`, `b ≤ a`.
    pub(crate) fn pair_index(a: usize, b: usize) -> usize {
        a * (a + 1) / 2 + b
    }

    /// Position of the shell pair `(i, j)`, `j ≤ i`, among the member pairs
    /// of the family pair `(a, b)` that holds it: the order
    /// `FamilyPair::new` lists them in, `i` major, `j ≤ i` minor.
    pub(crate) fn member(&self, a: usize, b: usize, i: usize, j: usize) -> usize {
        let (first, second) = (&self.families[a], &self.families[b]);
        let (x, y) = (i - first[0], j - second[0]);
        if a == b {
            x * (x + 1) / 2 + y
        } else {
            x * second.len() + y
        }
    }

    /// The most member shell pairs any family pair has: the square of the
    /// longest family, which pairs with itself or with one as long.
    pub(crate) fn max_members(&self) -> usize {
        let longest = self.families.iter().map(Vec::len).max().unwrap_or(1);
        longest * longest
    }

    /// Primitive quartets the member quartets `combos` of one family quartet
    /// cost: evaluated together, as [`Self::blocks_into`] does, and one shell
    /// quartet at a time. A count for the direct build's profile.
    #[cfg(test)]
    pub(crate) fn primitive_quartets(
        &self,
        bra: usize,
        ket: usize,
        combos: &[(usize, usize)],
    ) -> (u64, u64) {
        let (bra, ket) = (&self.pairs[bra], &self.pairs[ket]);
        let (mut shared, mut separate) = (0u64, 0u64);
        for pab in &bra.primitives {
            for pcd in &ket.primitives {
                let live = combos
                    .iter()
                    .filter(|&&(bm, km)| pab.weights[bm].is_some() && pcd.weights[km].is_some())
                    .count() as u64;
                separate += live;
                // One table serves every combination that carries weight
                // on both sides of this primitive quartet.
                shared += u64::from(live > 0);
            }
        }
        (shared, separate)
    }

    /// Bytes this holds: the primitive data, member lists and family tables.
    pub(crate) fn bytes(&self) -> u64 {
        let pairs: usize = self.pairs.iter().map(family::FamilyPair::bytes).sum();
        let families: usize = self
            .families
            .iter()
            .map(|f| size_of::<family::Family>() + f.len() * size_of::<usize>())
            .sum();
        let matrix: usize = self
            .matrix
            .iter()
            .flatten()
            .map(matrix_form::MatrixPair::bytes)
            .sum();
        (pairs + families + matrix + self.family_of.len() * size_of::<usize>()) as u64
    }

    /// The blocks of the member quartets `combos` — `(bra member, ket
    /// member)` positions, as [`Self::member`] numbers them — of the family
    /// quartet with pairs `bra` and `ket` ([`Self::pair_index`]), appended to
    /// `out` in `combos` order. Each block is `eri_block_with`'s on its own
    /// shell quartet, bit for bit (`family`) — unless the list carries the
    /// matrix form ([`Self::with_matrix_form`]) and the operator is the
    /// Coulomb one, when each block is the matrix-form kernel's: the same
    /// integrals to rounding.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn blocks_into(
        &self,
        interaction: Interaction,
        shells: &[Shell],
        bra: usize,
        ket: usize,
        combos: &[(usize, usize)],
        scratch: &mut QuartetScratch,
        out: &mut Vec<f64>,
    ) {
        if let (Some(matrix), Interaction::Coulomb) = (&self.matrix, interaction) {
            matrix_form::quartet_into(&matrix[bra], &matrix[ket], combos, &mut scratch.matrix, out);
            return;
        }
        family::family_quartet_into(
            &interaction,
            shells,
            &self.pairs[bra],
            &self.pairs[ket],
            combos,
            scratch,
            out,
        );
    }
}

/// One family quartet of the dense build: its bra and ket family pairs, the
/// member combinations that are surviving canonical shell quartets, those
/// quartets, and their Cartesian block bytes.
struct FamilyWork {
    bra: usize,
    ket: usize,
    combos: Vec<(usize, usize)>,
    quartets: Vec<(usize, usize, usize, usize)>,
    bytes: usize,
}

/// The surviving canonical shell quartets of a dense build, grouped by family
/// quartet and packed into batches, with the family pairs' primitive data:
/// everything the dense and the packed writers share.
struct DensePlan {
    families: Vec<family::Family>,
    family_pairs: Vec<family::FamilyPair>,
    work: Vec<FamilyWork>,
    batches: Vec<std::ops::Range<usize>>,
}

/// Enumerate, order and batch the quartets of a dense build.
///
/// Shared by [`eri_dense_with`] and [`eri_packed_with`], so the two compute
/// the same blocks and differ only in where each block's elements are
/// written. The batches are the dense writer's: the packed writer evaluates
/// per leading family instead and holds no batch.
fn plan_dense(
    ctx: &Ctx,
    basis: &BasisSet,
    screening: Screening,
    interaction: Interaction,
) -> Result<DensePlan> {
    let ns = basis.n_shells();

    let bounds = schwarz_bounds_with(ctx, basis, ns, interaction)?;

    // Shells of one generally contracted family — consecutive shells that
    // share an atom, an angular momentum and an exponent list, as cc-pVDZ
    // stores carbon's three `s` shells — are evaluated together, sharing each
    // primitive quartet's Boys ladder and Hermite table between the member
    // combinations that use it; see `family` for why every element keeps the
    // bits of `eri_block_with` on its own quartet. Each family pair's
    // primitive data is built once (priced by `workspace::execution_bytes`);
    // until 2026-10-31 a shell pair's E tables were rebuilt for every quartet
    // it took part in.
    let families = family::families(&basis.shells);
    let nf = families.len();
    let family_pair = |a: usize, b: usize| a * (a + 1) / 2 + b;
    let family_pairs: Vec<family::FamilyPair> = (0..nf)
        .flat_map(|a| (0..=a).map(move |b| (a, b)))
        .collect::<Vec<_>>()
        .par_iter()
        .map(|&(a, b)| family::FamilyPair::new(&basis.shells, &families[a], &families[b]))
        .collect();
    ctx.check_cancelled()?;

    // `cart_size`, not `size`: the kernel builds a Cartesian block and
    // transforms it on the way out, so the Cartesian count is what is
    // actually allocated. Sizing from the pure count would under-estimate
    // the peak by (6/5)^4 at d and (10/7)^4 at f, and quietly defeat the
    // very ceiling this exists to enforce.
    let cart: Vec<usize> = basis.shells.iter().map(Shell::cart_size).collect();
    let block_bytes = |&(i, j, k, l): &(usize, usize, usize, usize)| {
        cart[i] * cart[j] * cart[k] * cart[l] * size_of::<f64>()
    };

    // Enumerate the surviving canonical shell quartets first, in a fixed
    // index order, grouped by family quartet. Materializing the work list is
    // what makes the evaluation parallelizable *without* touching the
    // determinism contract: each quartet is computed independently and writes
    // only to slots no other quartet touches, and the scatter below walks the
    // list in its original order regardless of who finished first.
    // A canonical shell quartet `(i j|k l)` — `j ≤ i`, `l ≤ k`, and
    // `(k, l)` not after `(i, j)` — lies in exactly one family quartet
    // `(F_i F_j|F_k F_l)` with `F_j ≤ F_i`, `F_l ≤ F_k ≤ F_i`; the last
    // condition is checked per member, because a family can hold both `k`
    // and `i`.
    let mut work: Vec<FamilyWork> = Vec::new();
    for fa in 0..nf {
        for fb in 0..=fa {
            let bra = family_pair(fa, fb);
            for fc in 0..=fa {
                for fd in 0..=fc {
                    let ket = family_pair(fc, fd);
                    let (mut combos, mut members, mut bytes) = (Vec::new(), Vec::new(), 0);
                    for (bm, &(i, j)) in family_pairs[bra].members.iter().enumerate() {
                        for (km, &(k, l)) in family_pairs[ket].members.iter().enumerate() {
                            let canonical = k < i || (k == i && l <= j);
                            if canonical
                                && bounds[i * ns + j] * bounds[k * ns + l] >= screening.threshold
                            {
                                combos.push((bm, km));
                                members.push((i, j, k, l));
                                bytes += block_bytes(&(i, j, k, l));
                            }
                        }
                    }
                    if !combos.is_empty() {
                        work.push(FamilyWork {
                            bra,
                            ket,
                            combos,
                            quartets: members,
                            bytes,
                        });
                    }
                }
            }
        }
    }

    // Heaviest family quartets first — a stable sort on their Cartesian block
    // bytes, so the order is a pure function of the list and ties keep
    // canonical order — and batches packed by those bytes, up to the scratch
    // target. The order changes nothing downstream: every slot of the array
    // has exactly one writer whichever quartet order the scatter walks.
    work.sort_by_key(|item| std::cmp::Reverse(item.bytes));
    let mut batches: Vec<std::ops::Range<usize>> = Vec::new();
    let (mut start, mut bytes) = (0, 0);
    for (index, item) in work.iter().enumerate() {
        if bytes + item.bytes > QUARTET_SCRATCH_BYTES && index > start {
            batches.push(start..index);
            start = index;
            bytes = 0;
        }
        bytes += item.bytes;
    }
    if start < work.len() {
        batches.push(start..work.len());
    }
    Ok(DensePlan {
        families,
        family_pairs,
        work,
        batches,
    })
}

/// Evaluate one batch of the plan in parallel: the batch's shell quartets in
/// list order, and their blocks in the same order.
#[allow(
    clippy::type_complexity,
    reason = "the quartets and their blocks, index-aligned"
)]
fn evaluate_batch(
    plan: &DensePlan,
    range: &std::ops::Range<usize>,
    basis: &BasisSet,
    interaction: Interaction,
) -> (Vec<(usize, usize, usize, usize)>, Vec<Vec<f64>>) {
    let computed: Vec<Vec<Vec<f64>>> = plan.work[range.clone()]
        .par_iter()
        .map(|item| {
            family::family_quartet(
                &interaction,
                &basis.shells,
                &plan.family_pairs[item.bra],
                &plan.family_pairs[item.ket],
                &item.combos,
            )
        })
        .collect();
    let chunk: Vec<(usize, usize, usize, usize)> = plan.work[range.clone()]
        .iter()
        .flat_map(|item| item.quartets.iter().copied())
        .collect();
    let blocks: Vec<Vec<f64>> = computed.into_iter().flatten().collect();
    (chunk, blocks)
}

/// Check a returned array of `elements` values against the budget.
///
/// Checked, not reserved: the array is returned to the caller, so this
/// function cannot release it and a reservation here would leak.
///
/// No caller currently holds a matching `Reservation` — this comment used
/// to claim `rhf::run` did, and it never has. The budget therefore bounds
/// each single allocation rather than the live total; see
/// `MemoryBudget::check`.
fn check_array(ctx: &Ctx, operation: &str, elements: usize, n: usize) -> Result<()> {
    let bytes = elements
        .checked_mul(size_of::<f64>())
        .ok_or_else(|| QError::Numeric {
            operation: operation.into(),
            message: format!("the array's byte count overflows for n = {n}"),
        })? as u64;
    if bytes >= qemicore_common::ctx::MemoryBudget::THRESHOLD {
        ctx.memory().check(bytes)?;
    }
    Ok(())
}

/// The dense two-electron array over any operator of [`Interaction`]: the body
/// of [`MdEngine::eri_dense`], which calls it with [`Interaction::Coulomb`].
///
/// The caller has checked the angular momentum and the derivative order.
#[allow(
    clippy::too_many_lines,
    reason = "the parallel evaluation and the owned-slice scatter are one determinism \
              argument, read together"
)]
pub(crate) fn eri_dense_with(
    ctx: &Ctx,
    basis: &BasisSet,
    screening: Screening,
    interaction: Interaction,
) -> Result<Vec<f64>> {
    let n = basis.n_functions();
    let total = n.checked_pow(4).ok_or_else(|| QError::Numeric {
        operation: "eri_dense".into(),
        message: format!("n^4 overflows for n = {n}"),
    })?;
    check_array(ctx, "eri_dense", total, n)?;

    let offsets = basis.shell_offsets();
    let ns = basis.n_shells();
    let plan = plan_dense(ctx, basis, screening, interaction)?;
    let scratch_bytes = plan
        .batches
        .iter()
        .map(|range| {
            plan.work[range.clone()]
                .iter()
                .map(|item| item.bytes)
                .sum::<usize>()
        })
        .max()
        .unwrap_or(0) as u64;
    if scratch_bytes >= qemicore_common::ctx::MemoryBudget::THRESHOLD {
        ctx.memory().check(scratch_bytes)?;
    }

    let nbf3 = n * n * n;
    let mut eri = vec![0.0; total];
    {
        // The array split into one contiguous row slice per shell — rows
        // `offsets[s]..offsets[s]+size(s)` of the leading index — so the
        // scatter runs in parallel with every slot owned by exactly one
        // task. A task writes only the permutations whose LEADING shell is
        // its own, in quartet order, which keeps the result a pure
        // function of the quartet list. Until 2026-09-02 the
        // scatter was serial and the worker pool idled through it for a
        // sixth of a cc-pVTZ job.
        let mut row_slices: Vec<&mut [f64]> = Vec::with_capacity(ns);
        let mut rest = &mut eri[..];
        for shell in &basis.shells {
            let (head, tail) = rest.split_at_mut(shell.size() * nbf3);
            row_slices.push(head);
            rest = tail;
        }
        // Which blocks of the current chunk touch each shell, in any of the
        // four positions; rebuilt per chunk.
        let mut touching: Vec<Vec<usize>> = vec![Vec::new(); ns];

        for range in &plan.batches {
            ctx.check_cancelled()?;
            let (chunk, blocks) = evaluate_batch(&plan, range, basis, interaction);

            for list in &mut touching {
                list.clear();
            }
            for (b, &(i, j, k, l)) in chunk.iter().enumerate() {
                for shell in [i, j, k, l] {
                    if touching[shell].last() != Some(&b) {
                        touching[shell].push(b);
                    }
                }
            }

            row_slices
                .par_iter_mut()
                .enumerate()
                .for_each(|(shell, rows)| {
                    let base = offsets[shell] * nbf3;
                    for &b in &touching[shell] {
                        let (i, j, k, l) = chunk[b];
                        let block = &blocks[b];
                        let (si, sj, sk, sl) = (
                            basis.shells[i].size(),
                            basis.shells[j].size(),
                            basis.shells[k].size(),
                            basis.shells[l].size(),
                        );
                        let (as_i, as_j, as_k, as_l) =
                            (shell == i, shell == j, shell == k, shell == l);
                        for a in 0..si {
                            for bb in 0..sj {
                                for c in 0..sk {
                                    for d in 0..sl {
                                        let value = block[((a * sj + bb) * sk + c) * sl + d];
                                        let (p, q, r, t) = (
                                            offsets[i] + a,
                                            offsets[j] + bb,
                                            offsets[k] + c,
                                            offsets[l] + d,
                                        );
                                        // Each permutation is written by
                                        // the task owning its leading
                                        // index; coincident shells write
                                        // the same value twice, which is
                                        // idempotent.
                                        if as_i {
                                            rows[eri_index(n, p, q, r, t) - base] = value;
                                            rows[eri_index(n, p, q, t, r) - base] = value;
                                        }
                                        if as_j {
                                            rows[eri_index(n, q, p, r, t) - base] = value;
                                            rows[eri_index(n, q, p, t, r) - base] = value;
                                        }
                                        if as_k {
                                            rows[eri_index(n, r, t, p, q) - base] = value;
                                            rows[eri_index(n, r, t, q, p) - base] = value;
                                        }
                                        if as_l {
                                            rows[eri_index(n, t, r, p, q) - base] = value;
                                            rows[eri_index(n, t, r, q, p) - base] = value;
                                        }
                                    }
                                }
                            }
                        }
                    }
                });
        }
    }

    Ok(eri)
}

/// The 8-fold-packed two-electron integrals over any operator of
/// [`Interaction`]: the body of [`MdEngine::eri_packed`].
///
/// The same quartet list and the same blocks as [`eri_dense_with`]; only the
/// writer differs. Where the dense scatter writes every element of a block to
/// its eight images, this writes it once, to its class's packed slot. Inside
/// one block, elements that are images of each other (coincident shells) land
/// in the same slot in both writers, and both walk the block in the same
/// order, so the slot ends with the same last-written value: unpacking the
/// result gives the dense array to the bit (`crate::packed::tests`).
///
/// Every element of a canonical shell quartet `(i j|k l)` has its largest
/// function index in shell `i` (`j, k ≤ i`, `l ≤ k`), so its packed slot lies
/// in the contiguous stretch whose bra pair leads with a function of shell
/// `i` — and a family quartet's blocks all lead with a shell of its first
/// family. So one task per family owns that family's stretch, evaluates the
/// family quartets that lead with it one at a time, and writes each block
/// straight into its own stretch. Nothing beyond one family quartet's blocks
/// per worker is ever held: the dense path's batch scratch (up to
/// `QUARTET_SCRATCH_BYTES` of retained blocks) does not exist here. Every
/// slot has one writer, and a block's bits do not depend on when or beside
/// what it is evaluated, so the result is a pure function of the basis for
/// any thread count.
///
/// The caller has checked the angular momentum and the derivative order.
pub(crate) fn eri_packed_with(
    ctx: &Ctx,
    basis: &BasisSet,
    screening: Screening,
    interaction: Interaction,
) -> Result<crate::packed::PackedEri> {
    use crate::packed::{packed_len, pair_index};

    let n = basis.n_functions();
    let total = packed_len(n).ok_or_else(|| QError::Numeric {
        operation: "eri_packed".into(),
        message: format!("the packed length overflows for n = {n}"),
    })?;
    check_array(ctx, "eri_packed", total, n)?;

    let offsets = basis.shell_offsets();
    let plan = plan_dense(ctx, basis, screening, interaction)?;
    let nf = plan.families.len();

    // The first stored element whose bra pair leads with function `f`.
    let lead = |f: usize| {
        let pair = f * (f + 1) / 2;
        pair * (pair + 1) / 2
    };
    // The first function of each family, and one past its last.
    let span = |family: &[usize]| {
        let (first, last) = (family[0], family[family.len() - 1]);
        (offsets[first], offsets[last] + basis.shells[last].size())
    };
    // The work items whose bra pair leads with each family, in list order.
    let mut owned: Vec<Vec<usize>> = vec![Vec::new(); nf];
    for (index, item) in plan.work.iter().enumerate() {
        let leading = ((8 * item.bra + 1).isqrt() - 1) / 2;
        owned[leading].push(index);
    }

    let mut packed = vec![0.0; total];
    let mut slices: Vec<&mut [f64]> = Vec::with_capacity(nf);
    let mut rest = &mut packed[..];
    for family in &plan.families {
        let (start, end) = span(family);
        let (head, tail) = rest.split_at_mut(lead(end) - lead(start));
        slices.push(head);
        rest = tail;
    }
    slices.par_iter_mut().zip(&owned).enumerate().try_for_each(
        |(family, (out, items))| -> Result<()> {
            let base = lead(span(&plan.families[family]).0);
            for &index in items {
                ctx.check_cancelled()?;
                let item = &plan.work[index];
                let blocks = family::family_quartet(
                    &interaction,
                    &basis.shells,
                    &plan.family_pairs[item.bra],
                    &plan.family_pairs[item.ket],
                    &item.combos,
                );
                for (block, &(i, j, k, l)) in blocks.iter().zip(&item.quartets) {
                    let (si, sj, sk, sl) = (
                        basis.shells[i].size(),
                        basis.shells[j].size(),
                        basis.shells[k].size(),
                        basis.shells[l].size(),
                    );
                    for a in 0..si {
                        for bb in 0..sj {
                            let bra = pair_index(offsets[i] + a, offsets[j] + bb);
                            for c in 0..sk {
                                for d in 0..sl {
                                    let ket = pair_index(offsets[k] + c, offsets[l] + d);
                                    out[pair_index(bra, ket) - base] =
                                        block[((a * sj + bb) * sk + c) * sl + d];
                                }
                            }
                        }
                    }
                }
            }
            Ok(())
        },
    )?;
    crate::packed::PackedEri::from_values(n, packed)
}

#[cfg(test)]
mod tests {

    #[test]
    fn nested_duals_carry_native_spd_integral_mixed_second_derivatives() {
        use super::*;
        use qemicore_tensor::dual::{Dual, HyperDual};
        fn blocks<R: Real>(shells: &[Shell; 4], p: [[R; 3]; 6]) -> Vec<R> {
            let (mut out, kinetic) = overlap_kinetic_at(&shells[0], &shells[1], p[0], p[1]);
            out.extend(kinetic);
            out.extend(nuclear_at(
                &shells[0],
                &shells[1],
                p[0],
                p[1],
                &[(1., p[4]), (2., p[5])],
            ));
            out.extend(eri_at(
                [&shells[0], &shells[1], &shells[2], &shells[3]],
                [p[0], p[1], p[2], p[3]],
            ));
            out
        }
        // Predeclared gate against differences of native first derivatives:
        // 5e-7 absolute + 1e-6 relative, at two independent displacement steps.
        // All basis and operator centers move; this is not an SCF Hessian.
        let positions = [
            [0.1, 0.2, -0.3],
            [0.5, -0.7, 0.2],
            [-0.4, 0.3, 0.8],
            [0.9, 0.6, -0.5],
            [0.2, -0.1, 0.4],
            [-0.3, 0.8, -0.2],
        ];
        let first = [
            [0.2, -0.1, 0.3],
            [-0.4, 0.1, 0.2],
            [0.3, 0.4, -0.1],
            [-0.2, 0.3, 0.1],
            [0.1, -0.2, 0.4],
            [0.3, 0.1, -0.2],
        ];
        let second = [
            [-0.3, 0.2, 0.1],
            [0.1, 0.4, -0.2],
            [-0.1, 0.2, 0.4],
            [0.4, -0.1, 0.2],
            [-0.2, 0.3, 0.1],
            [0.1, -0.4, 0.2],
        ];
        for angular in [[0, 0, 0, 0], [1, 0, 1, 0], [2, 1, 0, 1]] {
            for pure in [false, true] {
                let shells: [Shell; 4] = std::array::from_fn(|i| {
                    let p = positions[i];
                    let mut s = Shell::new(
                        angular[i],
                        vec![0.8, 0.3],
                        &[0.6, 0.4],
                        Point::bohr(p[0], p[1], p[2]),
                        i,
                    )
                    .unwrap();
                    s.pure = pure;
                    s
                });
                let seed = |a: [[f64; 3]; 6], b: [[f64; 3]; 6]| {
                    std::array::from_fn(|i| {
                        std::array::from_fn(|j| {
                            HyperDual::directions(positions[i][j], a[i][j], b[i][j])
                        })
                    })
                };
                let actual = blocks(&shells, seed(first, second));
                let swapped = blocks(&shells, seed(second, first));
                let values = blocks(&shells, positions);
                for (v, (a, b)) in values.iter().zip(actual.iter().zip(&swapped)) {
                    assert_eq!(v.to_bits(), a.value.value.to_bits());
                    assert!((a.derivative.derivative - b.derivative.derivative).abs() < 1e-11);
                }
                for h in [1e-5, 5e-6] {
                    let side = |h: f64| {
                        blocks(
                            &shells,
                            std::array::from_fn(|i| {
                                std::array::from_fn(|j| Dual {
                                    value: positions[i][j] + h * second[i][j],
                                    derivative: first[i][j],
                                })
                            }),
                        )
                    };
                    for (a, (p, m)) in actual.iter().zip(side(h).iter().zip(side(-h))) {
                        let fd = (p.derivative - m.derivative) / (2. * h);
                        assert!(
                            (a.derivative.derivative - fd).abs() <= 5e-7 + 1e-6 * fd.abs(),
                            "{angular:?}, pure={pure}: {} vs {fd}",
                            a.derivative.derivative
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn one_center_projector_channels_sum_to_local_for_every_supported_power_and_shell() {
        use super::*;
        use qemicore_basis::ecp::GaussianTerm;
        for li in 0..=2 {
            for lj in 0..=2 {
                for pure in [false, true] {
                    let mut a = Shell::new(
                        li,
                        vec![0.8, 0.3],
                        &[0.6, 0.4],
                        Point::bohr(0.0, 0.0, 0.0),
                        0,
                    )
                    .unwrap();
                    let mut b = Shell::new(lj, vec![0.5], &[1.0], a.center, 0).unwrap();
                    a.pure = pure;
                    b.pure = pure;
                    for power in [-2, -1, 0, 2] {
                        let term = GaussianTerm::new(power, 0.6, -0.4).unwrap();
                        let want = local_gaussian_at(&a, &b, [[0.0; 3]; 3], term);
                        let mut got = vec![0.0; want.len()];
                        for l in 0..=2 {
                            let block = one_center_projector(&a, &b, l, power, 0.6, -0.4);
                            for (value, delta) in got.iter_mut().zip(block) {
                                *value += delta;
                            }
                        }
                        for (got, want) in got.iter().zip(want) {
                            assert!(
                                (got - want).abs() < 1e-12,
                                "{li}/{lj}/{power}: {got} != {want}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn one_center_projectors_separate_the_cartesian_d_trace() {
        use super::*;
        let a = Shell::new(2, vec![0.8], &[1.0], Point::bohr(0.0, 0.0, 0.0), 0).unwrap();
        let scalar = one_center_projector(&a, &a, 0, 0, 0.6, 1.0);
        let d = one_center_projector(&a, &a, 2, 0, 0.6, 1.0);
        assert!(scalar[0] > 1e-3);
        assert!(d[0] > 1e-3);
        for row in 0..6 {
            assert!((d[row * 6] + d[row * 6 + 3] + d[row * 6 + 5]).abs() < 1e-13);
        }
        let mut pure = a.clone();
        pure.pure = true;
        let scalar = one_center_projector(&pure, &pure, 0, 0, 0.6, 1.0);
        assert!(scalar.iter().all(|x| x.abs() < 1e-13));
        let d = one_center_projector(&pure, &pure, 2, 0, 0.6, 1.0);
        for i in 0..5 {
            for j in 0..5 {
                let want = if i == j { d[0] } else { 0.0 };
                assert!((d[i * 5 + j] - want).abs() < 1e-13);
            }
        }
    }

    #[test]
    fn one_center_projector_radial_duals_match_finite_differences() {
        use super::*;
        use qemicore_tensor::dual::Dual;
        let a = Shell::new_pure(
            2,
            vec![0.8, 0.3],
            &[0.6, 0.4],
            Point::bohr(0.0, 0.0, 0.0),
            0,
        )
        .unwrap();
        for power in [-2, -1, 0, 2] {
            let run = |alpha| one_center_projector(&a, &a, 2, power, alpha, -0.4);
            let values = run(0.6);
            let dual =
                one_center_projector(&a, &a, 2, power, Dual::variable(0.6), Dual::constant(-0.4));
            let plus = run(0.60001);
            let minus = run(0.59999);
            for i in 0..values.len() {
                assert_eq!(dual[i].value.to_bits(), values[i].to_bits());
                assert!((dual[i].derivative - (plus[i] - minus[i]) / 2e-5).abs() < 1e-9);
            }
        }
    }

    /// Explicit normalized real spherical harmonics, independent of the
    /// monomial angular moments used by the projector implementation.
    fn reference_projector_harmonics(l: u32, [x, y, z]: [f64; 3]) -> Vec<f64> {
        let pi = std::f64::consts::PI;
        match l {
            0 => vec![1.0 / (4.0 * pi).sqrt()],
            1 => vec![x, y, z]
                .into_iter()
                .map(|v| v * (3.0 / (4.0 * pi)).sqrt())
                .collect(),
            2 => vec![
                x * y,
                y * z,
                (3.0 * z * z - 1.0) / (2.0 * 3.0_f64.sqrt()),
                x * z,
                (x * x - y * y) / 2.0,
            ]
            .into_iter()
            .map(|v| v * (15.0 / (4.0 * pi)).sqrt())
            .collect(),
            _ => unreachable!(),
        }
    }

    #[test]
    fn one_center_projectors_match_independent_angular_and_radial_quadrature() {
        use super::*;
        let origin = Point::bohr(0.0, 0.0, 0.0);
        for (li, lj) in [(0, 0), (0, 2), (1, 1), (2, 2)] {
            let a = Shell::new(li, vec![0.8], &[1.0], origin, 0).unwrap();
            let b = Shell::new(lj, vec![0.5], &[1.0], origin, 0).unwrap();
            let angular_projection = |shell: &Shell, l| {
                let size = (2 * l + 1) as usize;
                let mut out = vec![0.0; shell.size() * size];
                for (z, weight) in local_reference_legendre(16) {
                    let rho = (1.0 - z * z).sqrt();
                    for index in 0..32 {
                        let phi = std::f64::consts::TAU * f64::from(index) / 32.0;
                        let xyz = [rho * phi.cos(), rho * phi.sin(), z];
                        let harmonics = reference_projector_harmonics(l, xyz);
                        for (i, component) in components(shell.l).iter().enumerate() {
                            let (x, y, z) = component.powers;
                            let value = xyz[0].powi(i32::try_from(x).unwrap())
                                * xyz[1].powi(i32::try_from(y).unwrap())
                                * xyz[2].powi(i32::try_from(z).unwrap())
                                * shell.component_norm(x, y, z);
                            for m in 0..size {
                                out[i * size + m] +=
                                    weight * std::f64::consts::TAU / 32.0 * value * harmonics[m];
                            }
                        }
                    }
                }
                out
            };
            for l in 0..=2 {
                let pa = angular_projection(&a, l);
                let pb = angular_projection(&b, l);
                let size = (2 * l + 1) as usize;
                for power in [-2, -1, 0, 2] {
                    let degree = i32::try_from(li + lj).unwrap() + power + 2;
                    let radial: f64 = local_reference_legendre(64)
                        .iter()
                        .map(|&(x, w)| {
                            let r = 5.0 * (x + 1.0);
                            5.0 * w * r.powi(degree) * (-1.9 * r * r).exp()
                        })
                        .sum();
                    let got = one_center_projector(&a, &b, l, power, 0.6, -0.4);
                    for i in 0..a.size() {
                        for j in 0..b.size() {
                            let angular: f64 =
                                (0..size).map(|m| pa[i * size + m] * pb[j * size + m]).sum();
                            let want =
                                -0.4 * a.coefficients[0] * b.coefficients[0] * radial * angular;
                            assert!((got[i * b.size() + j] - want).abs() < 1e-11);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn local_gaussians_match_closed_form_s_integrals_and_exponent_derivatives() {
        use super::*;
        use qemicore_basis::ecp::GaussianTerm;
        let a = Shell::new(0, vec![0.8], &[1.0], Point::bohr(0.0, 0.0, 0.0), 0).unwrap();
        let b = Shell::new(0, vec![0.5], &[1.0], Point::bohr(0.3, -0.2, 0.7), 1).unwrap();
        let centre = [0.2, 0.4, -0.1];
        let centres = [coordinates(a.center), coordinates(b.center), centre];
        let q = 0.8 + 0.5 + 0.6;
        let product =
            [0, 1, 2].map(|d| (0.8 * centres[0][d] + 0.5 * centres[1][d] + 0.6 * centre[d]) / q);
        let exponent: f64 = [0, 1, 2]
            .into_iter()
            .map(|d| {
                0.8 * (product[d] - centres[0][d]).powi(2)
                    + 0.5 * (product[d] - centres[1][d]).powi(2)
                    + 0.6 * (product[d] - centre[d]).powi(2)
            })
            .sum();
        let expected = a.coefficients[0]
            * b.coefficients[0]
            * (-exponent).exp()
            * (std::f64::consts::PI / q).powf(1.5);
        let run = |power, alpha| {
            local_gaussian_at(
                &a,
                &b,
                centres,
                GaussianTerm::new(power, alpha, 1.0).unwrap(),
            )[0]
        };
        assert!((run(0, 0.6) - expected).abs() < 1e-13);
        let r2 = product
            .iter()
            .zip(centre)
            .map(|(p, c)| (p - c).powi(2))
            .sum::<f64>()
            + 1.5 / q;
        assert!((run(2, 0.6) - expected * r2).abs() < 1e-13);
        assert!((run(2, 0.6) + (run(0, 0.60001) - run(0, 0.59999)) / 0.00002).abs() < 1e-9);
    }

    #[test]
    fn local_gaussian_pd_blocks_match_independent_cartesian_quadrature() {
        use super::*;
        use qemicore_basis::ecp::GaussianTerm;
        // Independent composite Simpson quadrature of the original product,
        // not the combined-centre polynomial recurrence used by the kernel.
        let a = Shell::new(2, vec![0.8], &[1.0], Point::bohr(0.1, -0.2, 0.0), 0).unwrap();
        let b = Shell::new(1, vec![0.5], &[1.0], Point::bohr(0.3, 0.2, 0.5), 1).unwrap();
        let centres = [
            coordinates(a.center),
            coordinates(b.center),
            [0.2, -0.3, 0.4],
        ];
        let integrate = |i: u32, j: u32, k: i32, d: usize| {
            let h = 20.0 / 4096.0;
            let mut acc = 0.0;
            for n in 0..=4096 {
                let x = -10.0 + f64::from(n) * h;
                let [a, b, c] = centres.map(|p| x - p[d]);
                let y = a.powi(i32::try_from(i).unwrap())
                    * b.powi(i32::try_from(j).unwrap())
                    * c.powi(k)
                    * (-0.8 * a * a - 0.5 * b * b - 0.6 * c * c).exp();
                acc += y * if n == 0 || n == 4096 {
                    1.0
                } else if n % 2 == 0 {
                    2.0
                } else {
                    4.0
                };
            }
            acc * h / 3.0
        };
        for power in [0, 2] {
            let block = local_gaussian_at(
                &a,
                &b,
                centres,
                GaussianTerm::new(power, 0.6, -0.4).unwrap(),
            );
            for (i, ci) in components(2).iter().enumerate() {
                for (j, cj) in components(1).iter().enumerate() {
                    let ii = [ci.powers.0, ci.powers.1, ci.powers.2];
                    let jj = [cj.powers.0, cj.powers.1, cj.powers.2];
                    let m = |d: usize, k| integrate(ii[d], jj[d], k, d);
                    let want = if power == 0 {
                        m(0, 0) * m(1, 0) * m(2, 0)
                    } else {
                        m(0, 2) * m(1, 0) * m(2, 0)
                            + m(0, 0) * m(1, 2) * m(2, 0)
                            + m(0, 0) * m(1, 0) * m(2, 2)
                    } * a.coefficients[0]
                        * b.coefficients[0]
                        * (-0.4)
                        * a.component_norm(ci.powers.0, ci.powers.1, ci.powers.2);
                    assert!((block[i * 3 + j] - want).abs() < 1e-11);
                }
            }
            let mut pure = a.clone();
            pure.pure = true;
            let transformed = local_gaussian_at(
                &pure,
                &b,
                centres,
                GaussianTerm::new(power, 0.6, -0.4).unwrap(),
            );
            let expected = to_pure_2(&block, &pure, &b);
            assert_eq!(transformed, expected);
        }
    }

    #[test]
    fn local_gaussian_dual_derivatives_match_displacements_and_translate_together() {
        use super::*;
        use qemicore_basis::ecp::GaussianTerm;
        use qemicore_tensor::dual::Dual;
        let a = Shell::new_pure(
            2,
            vec![0.8, 0.3],
            &[0.6, 0.4],
            Point::bohr(0.1, 0.0, 0.2),
            0,
        )
        .unwrap();
        let b = Shell::new(1, vec![0.5], &[1.0], Point::bohr(0.3, 0.1, -0.2), 1).unwrap();
        let centres = [
            coordinates(a.center),
            coordinates(b.center),
            [0.2, -0.3, 0.4],
        ];
        for power in [-2, -1, 0, 2] {
            let term = GaussianTerm::new(power, 0.6, -0.4).unwrap();
            let values = local_gaussian_at(&a, &b, centres, term);
            for axis in 0..3 {
                let mut total = vec![0.0; values.len()];
                for site in 0..3 {
                    let mut dual = centres.map(|p| p.map(Dual::constant));
                    dual[site][axis].derivative = 1.0;
                    let actual = local_gaussian_at(&a, &b, dual, term);
                    let mut plus = centres;
                    plus[site][axis] += 1e-5;
                    let mut minus = centres;
                    minus[site][axis] -= 1e-5;
                    let plus = local_gaussian_at(&a, &b, plus, term);
                    let minus = local_gaussian_at(&a, &b, minus, term);
                    for i in 0..values.len() {
                        assert_eq!(actual[i].value.to_bits(), values[i].to_bits());
                        assert!((actual[i].derivative - (plus[i] - minus[i]) / 2e-5).abs() < 1e-9);
                        total[i] += actual[i].derivative;
                    }
                }
                assert!(total.iter().all(|x| x.abs() < 1e-12));
            }
        }
    }

    #[test]
    fn screened_coulomb_matches_s_formula_and_unscreened_limit() {
        use super::*;
        use qemicore_basis::ecp::GaussianTerm;
        let origin = Point::bohr(0.0, 0.0, 0.0);
        let a = Shell::new(0, vec![0.8], &[1.0], origin, 0).unwrap();
        let b = Shell::new(0, vec![0.5], &[1.0], origin, 0).unwrap();
        for alpha in [1e-12, 0.6, 100.0] {
            let value = local_gaussian_at(
                &a,
                &b,
                [[0.0; 3]; 3],
                GaussianTerm::new(-1, alpha, -0.4).unwrap(),
            )[0];
            let expected =
                -0.4 * a.coefficients[0] * b.coefficients[0] * 2.0 * std::f64::consts::PI
                    / (0.8 + 0.5 + alpha);
            assert!((value - expected).abs() < 1e-13);
        }
        // In the positive-exponent limit alpha -> 0 this is ordinary Coulomb
        // attraction with charge -coefficient, including contraction and d AOs.
        for pure in [false, true] {
            let mut a = Shell::new(
                2,
                vec![0.8, 0.3],
                &[0.6, 0.4],
                Point::bohr(0.1, -0.2, 0.3),
                0,
            )
            .unwrap();
            a.pure = pure;
            let b = Shell::new(1, vec![0.5], &[1.0], Point::bohr(-0.3, 0.2, -0.1), 1).unwrap();
            let centre = [0.2, 0.1, -0.2];
            let got = local_gaussian_at(
                &a,
                &b,
                [coordinates(a.center), coordinates(b.center), centre],
                GaussianTerm::new(-1, 1e-12, -0.4).unwrap(),
            );
            let want = nuclear_at(
                &a,
                &b,
                coordinates(a.center),
                coordinates(b.center),
                &[(0.4, centre)],
            );
            for (got, want) in got.iter().zip(want) {
                assert!((got - want).abs() < 1e-11);
            }
        }
    }

    #[test]
    fn screened_coulomb_coincident_centres_keep_nonzero_dual_tangents() {
        singular_coincident_centres_keep_tangents(-1);
    }

    #[test]
    fn inverse_square_coincident_centres_keep_nonzero_dual_tangents() {
        singular_coincident_centres_keep_tangents(-2);
    }

    fn singular_coincident_centres_keep_tangents(power: i32) {
        use super::*;
        use qemicore_basis::ecp::GaussianTerm;
        use qemicore_tensor::dual::Dual;
        let origin = Point::bohr(0.0, 0.0, 0.0);
        let a = Shell::new(1, vec![0.8], &[1.0], origin, 0).unwrap();
        let b = Shell::new(0, vec![0.5], &[1.0], origin, 0).unwrap();
        let term = GaussianTerm::new(power, 0.6, -0.4).unwrap();
        let mut derivative_sum = 0.0;
        for site in 0..3 {
            let mut centres = [[Dual::constant(0.0); 3]; 3];
            centres[site][0].derivative = 1.0;
            let actual = local_gaussian_at(&a, &b, centres, term);
            assert_eq!(actual[0].value.abs().to_bits(), 0);
            assert!(actual[0].derivative.abs() > 1e-3);
            let mut plus = [[0.0; 3]; 3];
            let mut minus = plus;
            plus[site][0] = 1e-5;
            minus[site][0] = -1e-5;
            let fd = (local_gaussian_at(&a, &b, plus, term)[0]
                - local_gaussian_at(&a, &b, minus, term)[0])
                / 2e-5;
            assert!((actual[0].derivative - fd).abs() < 1e-9);
            derivative_sum += actual[0].derivative;
        }
        assert!(derivative_sum.abs() < 1e-13);
    }

    /// Test-only Gauss–Legendre rule on [-1,1]. Independent of Hermite/Boys
    /// machinery; used for direct spherical integration of the original AOs.
    fn local_reference_legendre(n: usize) -> Vec<(f64, f64)> {
        (0..n)
            .map(|i| {
                let mut x = (std::f64::consts::PI * (i as f64 + 0.75) / (n as f64 + 0.5)).cos();
                for _ in 0..30 {
                    let (mut previous, mut current) = (1.0, x);
                    for l in 2..=n {
                        let next = ((2 * l - 1) as f64 * x * current - (l - 1) as f64 * previous)
                            / l as f64;
                        previous = current;
                        current = next;
                    }
                    let derivative = n as f64 * (x * current - previous) / (x * x - 1.0);
                    let next = x - current / derivative;
                    if (next - x).abs() < 1e-15 {
                        return (next, 2.0 / ((1.0 - x * x) * derivative * derivative));
                    }
                    x = next;
                }
                panic!("reference Legendre root did not converge");
            })
            .collect()
    }

    #[test]
    fn screened_coulomb_dd_block_matches_direct_spherical_quadrature() {
        singular_dd_block_matches_direct_spherical_quadrature(-1);
    }

    #[test]
    fn inverse_square_dd_block_matches_direct_spherical_quadrature() {
        singular_dd_block_matches_direct_spherical_quadrature(-2);
    }

    fn singular_dd_block_matches_direct_spherical_quadrature(power: i32) {
        use super::*;
        use qemicore_basis::ecp::GaussianTerm;
        let a = Shell::new(2, vec![0.8], &[1.0], Point::bohr(0.1, -0.2, 0.0), 0).unwrap();
        let b = Shell::new(2, vec![0.5], &[1.0], Point::bohr(0.3, 0.2, 0.5), 1).unwrap();
        let centre = [0.2, -0.3, 0.4];
        let centres = [coordinates(a.center), coordinates(b.center), centre];
        let term = GaussianTerm::new(power, 0.6, -0.4).unwrap();
        let block = local_gaussian_at(&a, &b, centres, term);
        let angular = local_reference_legendre(20);
        let radial = local_reference_legendre(64);
        let components = components(2);
        let mut reference = vec![0.0; 36];
        // d³r r^power = r^(power+2) dr d(cos theta) dphi: no 1/0 or cutoff.
        // At r=10 the Gaussian tail for these exponents/centres is negligible.
        for (node, radial_weight) in radial {
            let radius = 5.0 * (node + 1.0);
            for &(cos_theta, angular_weight) in &angular {
                let sin_theta = (1.0 - cos_theta * cos_theta).sqrt();
                for phi_index in 0..32 {
                    let phi = std::f64::consts::TAU * f64::from(phi_index) / 32.0;
                    let point = [
                        centre[0] + radius * sin_theta * phi.cos(),
                        centre[1] + radius * sin_theta * phi.sin(),
                        centre[2] + radius * cos_theta,
                    ];
                    let da = [0, 1, 2].map(|d| point[d] - centres[0][d]);
                    let db = [0, 1, 2].map(|d| point[d] - centres[1][d]);
                    let exponent = -0.8 * da.iter().map(|x| x * x).sum::<f64>()
                        - 0.5 * db.iter().map(|x| x * x).sum::<f64>()
                        - 0.6 * radius * radius;
                    let weight = 5.0 * radial_weight * angular_weight * std::f64::consts::TAU
                        / 32.0
                        * radius.powi(power + 2)
                        * exponent.exp()
                        * (-0.4)
                        * a.coefficients[0]
                        * b.coefficients[0];
                    let polynomial = |shell: &Shell, displacement: [f64; 3]| {
                        components
                            .iter()
                            .map(|c| {
                                let (x, y, z) = c.powers;
                                displacement[0].powi(i32::try_from(x).unwrap())
                                    * displacement[1].powi(i32::try_from(y).unwrap())
                                    * displacement[2].powi(i32::try_from(z).unwrap())
                                    * shell.component_norm(x, y, z)
                            })
                            .collect::<Vec<_>>()
                    };
                    let va = polynomial(&a, da);
                    let vb = polynomial(&b, db);
                    for i in 0..6 {
                        for j in 0..6 {
                            reference[i * 6 + j] += weight * va[i] * vb[j];
                        }
                    }
                }
            }
        }
        for (got, want) in block.iter().zip(&reference) {
            assert!((got - want).abs() < 1e-11, "{got} != {want}");
        }
        let mut pure_a = a.clone();
        pure_a.pure = true;
        let mut pure_b = b.clone();
        pure_b.pure = true;
        let pure = local_gaussian_at(&pure_a, &pure_b, centres, term);
        for (got, want) in pure.iter().zip(to_pure_2(&reference, &pure_a, &pure_b)) {
            assert!((got - want).abs() < 1e-11);
        }
        let reverse = local_gaussian_at(&b, &a, [centres[1], centres[0], centres[2]], term);
        for i in 0..6 {
            for j in 0..6 {
                assert!((block[i * 6 + j] - reverse[j * 6 + i]).abs() < 1e-13);
            }
        }
    }

    #[test]
    fn inverse_square_ladder_matches_quadrature_and_dual_derivatives_in_both_regimes() {
        use super::*;
        use qemicore_tensor::dual::Dual;
        let rule = local_reference_legendre(128);
        for x in (0..=256).map(|i| 0.5 * f64::from(i)).chain([
            0.0, 1e-12, 0.1, 1.0, 10.0, 63.999_999, 64.0, 64.000_001, 80.0, 128.0, 200.0, 1e4,
        ]) {
            let mut values = Vec::new();
            let mut duals = Vec::new();
            inverse_square_ladder_into(&mut values, 5, x);
            inverse_square_ladder_into(&mut duals, 4, Dual::variable(x));
            for n in 0..=5 {
                let reference: f64 = rule
                    .iter()
                    .map(|&(node, weight)| {
                        if x <= 128.0 {
                            let t = 0.5 * (node + 1.0);
                            let u = 1.0 - t * t;
                            0.5 * weight * u.powi(i32::try_from(n).unwrap()) * (-x * u).exp()
                        } else {
                            // y=T(1-t²) resolves the narrowing endpoint layer.
                            // The omitted y>64 tail is negligible for n<=5.
                            let y = 32.0 * (node + 1.0);
                            16.0 * weight / x * (y / x).powi(i32::try_from(n).unwrap()) * (-y).exp()
                                / (1.0 - y / x).sqrt()
                        }
                    })
                    .sum();
                assert!(
                    (values[n] - reference).abs() < 2e-13 * reference.abs(),
                    "G{n}({x})={} != {reference}",
                    values[n]
                );
                if n < 5 {
                    assert_eq!(duals[n].value.to_bits(), values[n].to_bits());
                    assert!(
                        (duals[n].derivative + values[n + 1]).abs() < 5e-12 * values[n + 1],
                        "G{n}'({x})={} != {}",
                        duals[n].derivative,
                        -values[n + 1]
                    );
                }
            }
        }
        // No exp(T) overflow in the large-argument branch, even at huge T.
        let mut values = Vec::new();
        inverse_square_ladder_into(&mut values, 5, 1e150);
        assert!((values[0] / 5e-151 - 1.0).abs() < 1e-14);
        assert!(values.iter().all(|x| x.is_finite() && *x >= 0.0));
    }

    /// Independent reference for the inverse-square ladder: `G_m(T)` for
    /// `m = 0..=top` by thirty-two Gauss–Legendre panels of thirty-two nodes,
    /// summed with compensation. Up to `T = 128` the panels divide `t` on
    /// `[0, 1]`; above it they divide `y = T(1 − t²)` on `[0, 64]`, which
    /// resolves the endpoint layer and drops a tail below `exp(−64)`.
    fn inverse_square_reference(top: usize, x: f64) -> Vec<f64> {
        let rule = local_reference_legendre(32);
        let mut sums = vec![0.0_f64; top + 1];
        let mut carry = vec![0.0_f64; top + 1];
        for panel in 0..32 {
            for &(node, weight) in &rule {
                let (u, mut term) = if x <= 128. {
                    let t = (f64::from(panel) + 0.5 * (node + 1.)) / 32.;
                    let u = 1. - t * t;
                    (u, weight / 64. * (-x * u).exp())
                } else {
                    let y = 2. * f64::from(panel) + (node + 1.);
                    let u = y / x;
                    (u, weight * (-y).exp() / (2. * x * (1. - u).sqrt()))
                };
                for m in 0..=top {
                    let addend = term - carry[m];
                    let total = sums[m] + addend;
                    carry[m] = (total - sums[m]) - addend;
                    sums[m] = total;
                    term *= u;
                }
            }
        }
        sums
    }

    /// The `order`-th derivative of every entry of the full inverse-square
    /// ladder, at orders zero to three. Orders the certificate covers go
    /// through the gated kernel; the third goes around it, to be measured.
    fn inverse_square_derivative(order: u32, x: f64) -> Vec<f64> {
        use super::*;
        use qemicore_tensor::dual::{Dual, HyperDual};
        match order {
            0 => {
                let mut g = Vec::new();
                inverse_square_ladder_into(&mut g, 5, x);
                g
            }
            1 => {
                let mut g = Vec::new();
                inverse_square_ladder_into(&mut g, 5, Dual::variable(x));
                g.iter().map(|v| v.derivative).collect()
            }
            2 => {
                let mut g = Vec::new();
                inverse_square_ladder_into(&mut g, 5, HyperDual::directions(x, 1., 1.));
                g.iter().map(|v| v.derivative.derivative).collect()
            }
            _ => {
                let mut g = Vec::new();
                let seed = Dual {
                    value: HyperDual::directions(x, 1., 1.),
                    derivative: HyperDual::from_f64(1.),
                };
                inverse_square_series_into(&mut g, 5, seed);
                g.iter()
                    .map(|v| v.derivative.derivative.derivative)
                    .collect()
            }
        }
    }

    /// Value accuracy the difference test leans on, relative; the bound the
    /// quadrature test above already holds the values to.
    const INVERSE_SQUARE_VALUE_TOLERANCE: f64 = 2e-13;

    /// The argument from which the second order is past the window that
    /// `INVERSE_SQUARE_CERTIFICATE` describes, and its bound from there up.
    const INVERSE_SQUARE_SETTLED_FROM: f64 = 1e-3;
    const INVERSE_SQUARE_SETTLED_SECOND_ORDER: f64 = 3e-11;

    #[test]
    fn inverse_square_derivatives_match_independent_quadrature_at_every_certified_order() {
        use super::*;
        assert_eq!(INVERSE_SQUARE_CERTIFICATE.order(), 2);
        let points = [0., 63.999_999, 64., 64.000_001, 128., 128.5, 1e3, 1e4]
            .into_iter()
            .chain((0..280).map(|i| 0.74 * f64::from(i) + 1e-3))
            .chain((0..560).map(|i| 1e-12 * 10_f64.powf(f64::from(i) / 40.)));
        for x in points {
            let reference = inverse_square_reference(7, x);
            for order in 0..=2_u32 {
                let got = inverse_square_derivative(order, x);
                for (n, &got) in got.iter().enumerate() {
                    let m = n + order as usize;
                    let want = if order.is_multiple_of(2) {
                        reference[m]
                    } else {
                        -reference[m]
                    };
                    let allowed = if order == 0 {
                        INVERSE_SQUARE_VALUE_TOLERANCE
                    } else if order == 2 && x >= INVERSE_SQUARE_SETTLED_FROM {
                        INVERSE_SQUARE_SETTLED_SECOND_ORDER
                    } else {
                        INVERSE_SQUARE_CERTIFICATE.tolerance(order)
                    };
                    assert!(
                        (got - want).abs() <= allowed * want.abs(),
                        "order {order} of G_{n}({x}): {got} != {want}"
                    );
                }
            }
        }
    }

    /// Each certified order against a central difference of the order below
    /// it. `G_m` decreases in `T`, so on the stencil every derivative is
    /// bounded by the independent reference at its left end: the truncation is
    /// at most `h²/6 · G_{n+k+2}(T − h)`, and the two lower-order samples each
    /// carry at most their certified relative error of `G_{n+k−1}(T − h)`,
    /// divided by `h`. Two of the points straddle the switch at 64.
    #[test]
    fn inverse_square_derivatives_match_a_finite_difference_of_the_next_lower_order() {
        use super::*;
        let h = 1e-3;
        for order in 1..=INVERSE_SQUARE_CERTIFICATE.order() {
            for x in [0.1, 1., 5., 20., 63.999_5, 64.000_5, 100., 200.] {
                let left = inverse_square_reference(9, x - h);
                let got = inverse_square_derivative(order, x);
                let plus = inverse_square_derivative(order - 1, x + h);
                let minus = inverse_square_derivative(order - 1, x - h);
                for n in 0..=5 {
                    let m = n + order as usize;
                    let lower_relative = if order == 1 {
                        INVERSE_SQUARE_VALUE_TOLERANCE
                    } else {
                        INVERSE_SQUARE_CERTIFICATE.tolerance(order - 1)
                    };
                    let allowed = h * h * left[m + 2] / 6. + lower_relative * left[m - 1] / h;
                    assert!(
                        allowed < 1e-5 * left[m],
                        "the step leaves a vacuous test: {allowed:e} of {:e}",
                        left[m]
                    );
                    let want = (plus[n] - minus[n]) / (2. * h);
                    assert!(
                        (got[n] - want).abs() <= allowed,
                        "order {order} of G_{n}({x}): {} != {want} ({allowed:e})",
                        got[n]
                    );
                }
            }
        }
    }

    #[test]
    #[should_panic(expected = "inverse_square_ladder_into is certified through derivative order 2")]
    fn the_inverse_square_ladder_refuses_a_third_derivative() {
        use super::*;
        use qemicore_tensor::dual::{Dual, HyperDual};
        let seed = Dual {
            value: HyperDual::directions(0., 1., 1.),
            derivative: HyperDual::from_f64(1.),
        };
        let mut g = Vec::new();
        inverse_square_ladder_into(&mut g, 2, seed);
    }

    /// Why the ceiling is two. The Kummer series stops when its value term is
    /// negligible, and at `T = 0` that is after the quadratic term: the cubic
    /// one, whose third derivative is the constant `6 c₃`, is never added. The
    /// third derivative of `G_n` is then short by exactly
    /// `G_n(0) · (15/8)/((n+3/2)(n+5/2)(n+7/2))`, which is a third of the
    /// whole for `n = 0`. `G_m(0) = (2m)!!/(2m+1)!!` in closed form.
    #[test]
    fn the_inverse_square_third_order_at_the_origin_is_missing_its_cubic_term() {
        let at_zero = [1., 2. / 3., 8. / 15., 16. / 35., 128. / 315., 256. / 693.];
        let second = inverse_square_derivative(2, 0.);
        let third = inverse_square_derivative(3, 0.);
        for n in 0..=2 {
            let shift = n as f64;
            let missing = at_zero[n] * 1.875 / ((shift + 1.5) * (shift + 2.5) * (shift + 3.5));
            let error = third[n] + at_zero[n + 3];
            assert!(
                (error + missing).abs() < 1e-14,
                "third derivative of G_{n}(0): error {error}, missing term {missing}"
            );
            assert!(missing > 0.03 * at_zero[n + 3]);
            // The second derivative at the same point has every term it needs.
            assert!((second[n] - at_zero[n + 2]).abs() < 1e-15);
        }
        assert!(third[0] + at_zero[3] < -0.3 * at_zero[3]);
    }

    /// The second order pays for the same stopping rule, far more gently. In
    /// a window around `T ≈ 5e-8` the series stops one term before the second
    /// derivative has converged, and the error there is the size the
    /// certificate states, not the 3e-11 that holds from `T = 1e-3` up.
    /// Between the two the same thing happens once more, a term later and a
    /// few hundred times smaller, near `T ≈ 2e-5`. This records both: a
    /// stopping rule that looked at every carried channel would close them,
    /// and should then tighten the certificate.
    #[test]
    fn the_inverse_square_second_order_is_limited_in_a_window_near_the_origin() {
        use super::*;
        // Worst relative second-order error over a decade range of `T`.
        let worst = |from: f64, decades: u32| {
            let mut worst: f64 = 0.;
            let mut at = 0.;
            for i in 0..=200 * decades {
                let x = from * 10_f64.powf(f64::from(i) / 200.);
                let reference = inverse_square_reference(7, x);
                let got = inverse_square_derivative(2, x);
                for n in 0..=5 {
                    let error = (got[n] - reference[n + 2]).abs() / reference[n + 2];
                    if error > worst {
                        (worst, at) = (error, x);
                    }
                }
            }
            (worst, at)
        };
        let (window, at) = worst(1e-9, 3);
        assert!(
            window > 100. * INVERSE_SQUARE_SETTLED_SECOND_ORDER,
            "the window has closed: {window:e}"
        );
        assert!(window <= INVERSE_SQUARE_CERTIFICATE.tolerance(2));
        assert!((2e-8..2e-7).contains(&at), "the window has moved to {at:e}");
        let (step, at) = worst(1e-6, 3);
        assert!(
            step > INVERSE_SQUARE_SETTLED_SECOND_ORDER && step < 1e-10,
            "the second step is now {step:e}"
        );
        assert!((1e-5..5e-5).contains(&at), "the step has moved to {at:e}");
    }

    /// What the window does to a geometric second derivative, against a
    /// closed form. Two s shells at the origin and the `1/r²` centre at `c`
    /// give `N F(c²)` with `F(u) = exp(−κu) G_0(βu)`, `κ = pα/q` and
    /// `β = p²/q`, so
    /// `∂²/∂c_x² = N (2F′ + 4c_x² F″)` and `∂²/∂c_x∂c_y = 4N c_x c_y F″`,
    /// where `F′ = −e^{−κu}(κG_0 + βG_1)` and
    /// `F″ = e^{−κu}(κ²G_0 + 2κβG_1 + β²G_2)`. The ladder's own second
    /// derivative enters through `G_2` alone. The diagonal element is carried
    /// by `2F′`, which has no window, and stays at rounding. The off-diagonal
    /// one is all `F″`: it shows the window at a good part of its relative
    /// size, and is itself so small there that the error is rounding against
    /// the diagonal. `G_0`, `G_1` and `G_2` come from the independent
    /// quadrature.
    #[test]
    fn the_inverse_square_window_reaches_a_hessian_only_through_its_small_term() {
        use super::*;
        use qemicore_basis::ecp::GaussianTerm;
        use qemicore_tensor::dual::HyperDual;
        let origin = Point::bohr(0.0, 0.0, 0.0);
        let (a, b, alpha, coefficient) = (0.8, 0.5, 0.6, -0.4);
        let si = Shell::new(0, vec![a], &[1.0], origin, 0).unwrap();
        let sj = Shell::new(0, vec![b], &[1.0], origin, 0).unwrap();
        let term = GaussianTerm::new(-2, alpha, coefficient).unwrap();
        let (p, q) = (a + b, a + b + alpha);
        let (kappa, beta) = (p * alpha / q, p * p / q);
        let scale = coefficient
            * si.coefficients[0]
            * sj.coefficients[0]
            * 2.0
            * std::f64::consts::PI.powf(1.5)
            / q.sqrt();
        let fixed = |x: f64| HyperDual::directions(x, 0.0, 0.0);
        let (mut diagonal_worst, mut mixed_worst, mut mixed_against_diagonal) =
            (0.0_f64, 0.0_f64, 0.0_f64);
        // Ladder arguments from 1e-9 to 1e-4, across the window and the step.
        for i in 0..=250 {
            let t = 1e-9 * 10_f64.powf(f64::from(i) / 50.);
            let component = (t / beta / 2.0).sqrt();
            let u = 2.0 * component * component;
            let g = inverse_square_reference(2, beta * u);
            let damping = (-kappa * u).exp();
            let first = -damping * (kappa * g[0] + beta * g[1]);
            let second =
                damping * (kappa * kappa * g[0] + 2.0 * kappa * beta * g[1] + beta * beta * g[2]);
            let want_diagonal = scale * (2.0 * first + 4.0 * component * component * second);
            let want_mixed = scale * 4.0 * component * component * second;
            let centre =
                |x: HyperDual, y: HyperDual| [[fixed(0.0); 3], [fixed(0.0); 3], [x, y, fixed(0.0)]];
            let diagonal = local_gaussian_at(
                &si,
                &sj,
                centre(HyperDual::directions(component, 1.0, 1.0), fixed(component)),
                term,
            )[0]
            .derivative
            .derivative;
            let mixed = local_gaussian_at(
                &si,
                &sj,
                centre(
                    HyperDual::directions(component, 1.0, 0.0),
                    HyperDual::directions(component, 0.0, 1.0),
                ),
                term,
            )[0]
            .derivative
            .derivative;
            diagonal_worst = diagonal_worst.max(((diagonal - want_diagonal) / want_diagonal).abs());
            mixed_worst = mixed_worst.max(((mixed - want_mixed) / want_mixed).abs());
            mixed_against_diagonal =
                mixed_against_diagonal.max(((mixed - want_mixed) / want_diagonal).abs());
        }
        assert!(
            diagonal_worst < 1e-13,
            "the window reaches the diagonal element: {diagonal_worst:e}"
        );
        assert!(
            mixed_worst > 1e-9,
            "the window no longer shows in the off-diagonal element: {mixed_worst:e}"
        );
        assert!(mixed_worst <= INVERSE_SQUARE_CERTIFICATE.tolerance(2));
        assert!(
            mixed_against_diagonal < 1e-14,
            "the off-diagonal error is {mixed_against_diagonal:e} of the diagonal element"
        );
    }

    #[test]
    fn inverse_square_matches_s_formula_and_exponent_derivative() {
        use super::*;
        use qemicore_basis::ecp::GaussianTerm;
        let origin = Point::bohr(0.0, 0.0, 0.0);
        let a = Shell::new(0, vec![0.8], &[1.0], origin, 0).unwrap();
        let b = Shell::new(0, vec![0.5], &[1.0], origin, 0).unwrap();
        for alpha in [1e-12, 0.6, 100.0] {
            let got = local_gaussian_at(
                &a,
                &b,
                [[0.0; 3]; 3],
                GaussianTerm::new(-2, alpha, -0.4).unwrap(),
            )[0];
            let want =
                -0.4 * a.coefficients[0] * b.coefficients[0] * 2.0 * std::f64::consts::PI.powf(1.5)
                    / (0.8 + 0.5 + alpha).sqrt();
            assert!((got - want).abs() < 1e-13);
        }
        let a = Shell::new_pure(
            2,
            vec![0.8, 0.3],
            &[0.6, 0.4],
            Point::bohr(0.1, -0.2, 0.3),
            0,
        )
        .unwrap();
        let b = Shell::new(1, vec![0.5], &[1.0], Point::bohr(-0.3, 0.2, -0.1), 1).unwrap();
        let centres = [
            coordinates(a.center),
            coordinates(b.center),
            [0.2, 0.1, -0.2],
        ];
        let run = |power, alpha| {
            local_gaussian_at(
                &a,
                &b,
                centres,
                GaussianTerm::new(power, alpha, -0.4).unwrap(),
            )
        };
        // −d/dalpha [exp(−alpha r²)/r²] = exp(−alpha r²).
        let plus = run(-2, 0.60001);
        let minus = run(-2, 0.59999);
        let expected = run(0, 0.6);
        for i in 0..expected.len() {
            assert!((expected[i] + (plus[i] - minus[i]) / 2e-5).abs() < 1e-9);
        }
    }

    #[test]
    fn dual_shell_blocks_match_analytic_derivatives_including_pure_d() {
        use super::*;
        use qemicore_tensor::dual::Dual;
        // Shared centres exercise structural zeros carrying nonzero tangents.
        for (ls, shared, pure) in [
            ([1, 0, 0, 0], true, false),
            ([1, 1, 1, 1], true, false),
            ([2, 1, 0, 1], false, true),
        ] {
            let shells: Vec<_> = ls
                .iter()
                .enumerate()
                .map(|(i, &l)| {
                    let x = if shared { 0.0 } else { i as f64 };
                    let mut s = Shell::new(
                        l,
                        vec![0.7, 0.2],
                        &[0.6, 0.4],
                        Point::bohr(0.3 * x, -0.2 * x, 0.1 * x * x),
                        i,
                    )
                    .unwrap();
                    s.pure = pure;
                    s
                })
                .collect();
            let q = [&shells[0], &shells[1], &shells[2], &shells[3]];
            let values = eri_block(q[0], q[1], q[2], q[3]);
            let derivative = coulomb_derivative_block(
                &Distribution::pair(q[0], q[1]),
                &Distribution::pair(q[2], q[3]),
            );
            let (ds, dt) = overlap_kinetic_derivative_block(q[0], q[1]);
            let (sv, tv) = overlap_kinetic_block(q[0], q[1]);
            for axis in 0..3 {
                let mut centres = q.map(|s| coordinates(s.center).map(Dual::constant));
                centres[0][axis].derivative = 1.0;
                let actual = eri_at(q, centres);
                // Analytic derivative blocks already use the shells' pure layout.
                for ((a, v), d) in actual.iter().zip(&values).zip(&derivative[axis]) {
                    assert_eq!(a.value.to_bits(), v.to_bits());
                    assert!((a.derivative - d).abs() < 1e-10, "ERI {a:?} versus {d}");
                }
                let (s, t) = overlap_kinetic_at(q[0], q[1], centres[0], centres[1]);
                for (actual, values, expected) in [(&s, &sv, &ds[axis]), (&t, &tv, &dt[axis])] {
                    for ((a, v), d) in actual.iter().zip(values).zip(expected) {
                        assert_eq!(a.value.to_bits(), v.to_bits());
                        assert!((a.derivative - d).abs() < 1e-10);
                    }
                }
            }
        }
    }

    /// **The general moment recurrence reproduces the hard-coded orders.**
    ///
    /// [`cartesian_moment_1d`] is the only route to the third moment, and there
    /// is no second implementation of it to compare against — quadrature over a
    /// grid checks the assembled matrix, not this scalar. What *does* exist is
    /// two hard-coded lower orders that quadrature and the closed-form engine
    /// have already validated, so this pins the general form to them: if the
    /// recurrence is right at `e = 1` and `e = 2` for every angular momentum and
    /// separation here, the arithmetic that carries it to `e = 3` is one more
    /// turn of the same loop.
    ///
    /// Order zero is included because it is the case with a different closed
    /// form entirely, and a recurrence that silently disagreed with the overlap
    /// would make every mixed-axis third moment wrong by a factor.
    #[test]
    fn the_general_moment_recurrence_reproduces_the_hard_coded_orders() {
        let root = |p: f64| (std::f64::consts::PI / p).sqrt();
        // Deliberately asymmetric: equal exponents put the product centre at the
        // midpoint and a centre-of-zero would make the `P` terms vanish.
        for (a, b, ax, bx) in [
            (1.3_f64, 0.7_f64, 0.0_f64, 0.9_f64),
            (0.4, 2.1, -0.6, 0.35),
            (1.0, 1.0, 0.2, -0.8),
        ] {
            let p = a + b;
            let centre = (a * ax + b * bx) / p;
            for (li, lj) in [(0, 0), (1, 0), (0, 2), (2, 1), (3, 3)] {
                let table = e_table(li, lj, a, b, ax - bx);
                for i in 0..=li {
                    for j in 0..=lj {
                        let zeroth = cartesian_moment_1d(&table, i, j, p, centre, 0);
                        assert!(
                            (zeroth - overlap_1d(&table, i, j, p)).abs() < 1e-14,
                            "order 0 must be the overlap at ({li},{lj},{i},{j})"
                        );

                        let first = cartesian_moment_1d(&table, i, j, p, centre, 1);
                        let expected = (table.get(i, j, 1) + centre * table.get(i, j, 0)) * root(p);
                        assert!(
                            (first - expected).abs() < 1e-14 * expected.abs().max(1.0),
                            "order 1 must be the dipole kernel at ({li},{lj},{i},{j}): \
                             {first} vs {expected}"
                        );

                        let second = cartesian_moment_1d(&table, i, j, p, centre, 2);
                        let expected = (2.0 * table.get_or_zero(i, j, 2)
                            + 2.0 * centre * table.get(i, j, 1)
                            + (centre * centre + 0.5 / p) * table.get(i, j, 0))
                            * root(p);
                        assert!(
                            (second - expected).abs() < 1e-14 * expected.abs().max(1.0),
                            "order 2 must be the second-moment kernel at \
                             ({li},{lj},{i},{j}): {second} vs {expected}"
                        );
                    }
                }
            }
        }
    }

    /// **The third moment of a single `s` pair, in closed form.**
    ///
    /// For two `s` primitives the product is one Gaussian at `P` with variance
    /// `1/2p`, so `⟨x³⟩ = (P³ + 3P/2p) S` — the mean cubed plus the three ways
    /// one factor pairs with another. This is the one order with no validated
    /// predecessor, and it is the arithmetic the `s`-only backend states
    /// independently, so the two must agree.
    #[test]
    fn the_third_moment_of_an_s_pair_is_the_gaussian_closed_form() {
        let (a, b, ax, bx) = (1.3_f64, 0.7_f64, 0.0_f64, 0.9_f64);
        let p = a + b;
        let centre = (a * ax + b * bx) / p;
        let table = e_table(0, 0, a, b, ax - bx);
        let overlap = overlap_1d(&table, 0, 0, p);
        let third = cartesian_moment_1d(&table, 0, 0, p, centre, 3);
        let expected = (centre.powi(3) + 1.5 * centre / p) * overlap;
        assert!(
            (third - expected).abs() < 1e-14 * expected.abs(),
            "{third} vs {expected}"
        );
    }

    /// **The derivative overlap, against a finite difference of the value.**
    ///
    /// The oracle is the value kernel this file already validates, displaced —
    /// so the test compares two independent routes to the same quantity rather
    /// than comparing the derivative code to itself. Numerical differentiation
    /// is the correctness oracle every analytic gradient is validated against,
    /// and this is that, one block at a time.
    ///
    /// Central differences at `h = 10⁻⁵` bohr are good to roughly `10⁻⁹` here:
    /// the `O(h²)` truncation is about `10⁻¹⁰` and cancellation costs a few more
    /// digits, so `2×10⁻⁸` is a tolerance that a real error clears easily and
    /// finite-difference noise does not.
    #[test]
    fn the_overlap_derivative_matches_a_finite_difference() {
        const H: f64 = 1e-5;

        let displaced = |shell: &Shell, axis: usize, delta: f64| -> Shell {
            let mut moved = shell.clone();
            let c = &mut moved.center;
            match axis {
                0 => c.x += delta,
                1 => c.y += delta,
                _ => c.z += delta,
            }
            moved
        };

        // s, p and d on both sides, at genuinely different centres and
        // exponents: a coincident-centre pair makes several terms vanish and
        // would hide a sign error in the lowering term.
        let cases = [
            (
                Shell::new(0, vec![1.3], &[1.0], Point::bohr(0.0, 0.0, 0.0), 0).expect("s"),
                Shell::new(0, vec![0.7], &[1.0], Point::bohr(0.9, 0.3, -0.4), 1).expect("s"),
            ),
            (
                Shell::new(1, vec![1.1], &[1.0], Point::bohr(0.1, -0.2, 0.3), 0).expect("p"),
                Shell::new(0, vec![0.6], &[1.0], Point::bohr(-0.7, 0.5, 0.2), 1).expect("s"),
            ),
            (
                Shell::new(1, vec![0.8], &[1.0], Point::bohr(0.2, 0.4, -0.1), 0).expect("p"),
                Shell::new(1, vec![1.4], &[1.0], Point::bohr(-0.3, 0.1, 0.6), 1).expect("p"),
            ),
            (
                Shell::new(2, vec![0.9], &[1.0], Point::bohr(0.0, 0.3, 0.2), 0).expect("d"),
                Shell::new(1, vec![1.2], &[1.0], Point::bohr(0.5, -0.4, 0.1), 1).expect("p"),
            ),
            // A real contraction, because a single primitive would not exercise
            // the per-primitive weighting the derivative has to carry through.
            (
                Shell::new(
                    1,
                    vec![3.0, 0.6],
                    &[0.4, 0.7],
                    Point::bohr(0.1, 0.1, 0.1),
                    0,
                )
                .expect("contracted p"),
                Shell::new(
                    2,
                    vec![1.7, 0.5],
                    &[0.6, 0.5],
                    Point::bohr(-0.2, 0.4, 0.3),
                    1,
                )
                .expect("contracted d"),
            ),
        ];

        for (case, (si, sj)) in cases.iter().enumerate() {
            let (d_overlap, d_kinetic) = overlap_kinetic_derivative_block(si, sj);
            for axis in 0..3 {
                let plus = overlap_kinetic_block(&displaced(si, axis, H), sj);
                let minus = overlap_kinetic_block(&displaced(si, axis, -H), sj);
                // Overlap and kinetic in one pass: they share the raise-and-lower
                // relation and a bug in the shared part would move both, so
                // checking only one would leave half the surface untested.
                for (what, analytic, up_block, down_block) in [
                    ("overlap", &d_overlap, &plus.0, &minus.0),
                    ("kinetic", &d_kinetic, &plus.1, &minus.1),
                ] {
                    for (index, (up, down)) in up_block.iter().zip(down_block).enumerate() {
                        let numerical = (up - down) / (2.0 * H);
                        let got = analytic[axis][index];
                        assert!(
                            (got - numerical).abs() < 2e-8,
                            "{what} case {case} axis {axis} element {index}: analytic \
                             {got:.12e} vs finite difference {numerical:.12e}"
                        );
                    }
                }
            }
        }
    }

    /// **Translational invariance: `d/dB = −d/dA`.**
    ///
    /// An overlap depends on the centres only through `A − B`, so moving both
    /// together changes nothing and the two derivatives must be exact negatives.
    /// This is a property of the integral rather than of the implementation,
    /// which is what makes it worth asserting — and it is the identity the
    /// gradient assembly will use to avoid computing the ket derivative at all.
    #[test]
    fn the_bra_and_ket_overlap_derivatives_are_exact_negatives() {
        let si = Shell::new(
            1,
            vec![1.1, 0.4],
            &[0.5, 0.6],
            Point::bohr(0.1, -0.2, 0.3),
            0,
        )
        .expect("p");
        let sj = Shell::new(2, vec![0.9], &[1.0], Point::bohr(-0.3, 0.5, 0.2), 1).expect("d");

        let (bra, _) = overlap_kinetic_derivative_block(&si, &sj);
        // The ket derivative of <i|j> is the transpose of the bra derivative of
        // <j|i>, since the overlap matrix is symmetric.
        let (ket, _) = overlap_kinetic_derivative_block(&sj, &si);

        let (ni, nj) = (si.size(), sj.size());
        for axis in 0..3 {
            for m in 0..ni {
                for n in 0..nj {
                    let a = bra[axis][m * nj + n];
                    let b = ket[axis][n * ni + m];
                    assert!(
                        (a + b).abs() < 1e-12,
                        "axis {axis} ({m},{n}): d/dA = {a:.12e} and d/dB = {b:.12e}, \
                         which are not negatives"
                    );
                }
            }
        }
    }

    /// A derivative with respect to a centre the function does not sit on is
    /// zero — checked through the identity above at coincident centres.
    ///
    /// Two shells on the *same* centre give an overlap that cannot depend on
    /// where that centre is, so `d/dA + d/dB = 0` collapses to each being the
    /// negative of the other and their sum vanishing identically.
    #[test]
    fn coincident_centres_give_derivatives_that_cancel() {
        let here = Point::bohr(0.3, -0.1, 0.7);
        let si = Shell::new(1, vec![1.2], &[1.0], here, 0).expect("p");
        let sj = Shell::new(1, vec![0.5], &[1.0], here, 0).expect("p");

        let (bra, _) = overlap_kinetic_derivative_block(&si, &sj);
        let (ket, _) = overlap_kinetic_derivative_block(&sj, &si);
        let n = si.size();
        for axis in 0..3 {
            for m in 0..n {
                for k in 0..n {
                    let total = bra[axis][m * n + k] + ket[axis][k * n + m];
                    assert!(
                        total.abs() < 1e-13,
                        "axis {axis} ({m},{k}): the sum is {total:.3e}, not zero"
                    );
                }
            }
        }
    }

    /// Two shells and two nuclei, none of them coincident.
    ///
    /// Coincident centres make several terms vanish and would hide a sign error
    /// in the lowering term or the Hellmann–Feynman shift.
    fn nuclear_fixture() -> (Vec<(Shell, Shell)>, Molecule) {
        // OH, which is open-shell, so the charge makes it a closed-shell anion
        // — `Molecule::new` validates the electron count against the
        // multiplicity and these integrals do not care either way.
        let mol = Molecule::new(
            vec![
                Atom::new("O", Point::bohr(0.0, 0.0, 0.0)).expect("O"),
                Atom::new("H", Point::bohr(1.2, 0.4, -0.3)).expect("H"),
            ],
            -1,
            1,
        )
        .expect("molecule");

        let pairs = vec![
            (
                Shell::new(0, vec![1.3], &[1.0], Point::bohr(0.1, 0.0, 0.0), 0).expect("s"),
                Shell::new(0, vec![0.7], &[1.0], Point::bohr(0.9, 0.3, -0.4), 1).expect("s"),
            ),
            (
                Shell::new(1, vec![1.1], &[1.0], Point::bohr(0.2, -0.2, 0.3), 0).expect("p"),
                Shell::new(0, vec![0.6], &[1.0], Point::bohr(-0.5, 0.5, 0.2), 1).expect("s"),
            ),
            (
                Shell::new(1, vec![0.8], &[1.0], Point::bohr(0.2, 0.4, -0.1), 0).expect("p"),
                Shell::new(1, vec![1.4], &[1.0], Point::bohr(-0.3, 0.1, 0.6), 1).expect("p"),
            ),
            (
                Shell::new(2, vec![0.9], &[1.0], Point::bohr(0.0, 0.3, 0.2), 0).expect("d"),
                Shell::new(1, vec![1.2], &[1.0], Point::bohr(0.5, -0.4, 0.1), 1).expect("p"),
            ),
            (
                Shell::new(
                    1,
                    vec![3.0, 0.6],
                    &[0.4, 0.7],
                    Point::bohr(0.1, 0.1, 0.1),
                    0,
                )
                .expect("contracted p"),
                Shell::new(
                    2,
                    vec![1.7, 0.5],
                    &[0.6, 0.5],
                    Point::bohr(-0.2, 0.4, 0.3),
                    1,
                )
                .expect("contracted d"),
            ),
        ];
        (pairs, mol)
    }

    /// **The basis-centre derivative of nuclear attraction, against a finite
    /// difference of the value.**
    ///
    /// The shell moves and the nuclei stay put, which isolates the term the
    /// raise-and-lower relation produces. Physically this is not a motion any
    /// atom makes — moving an atom takes its basis functions *and* its charge —
    /// but it is exactly the derivative the gradient assembly needs separately,
    /// and testing the two terms apart is what makes a failure diagnosable.
    #[test]
    fn the_nuclear_basis_centre_derivative_matches_a_finite_difference() {
        const H: f64 = 1e-5;
        let (pairs, mol) = nuclear_fixture();

        let displaced = |shell: &Shell, axis: usize, delta: f64| -> Shell {
            let mut moved = shell.clone();
            let c = &mut moved.center;
            match axis {
                0 => c.x += delta,
                1 => c.y += delta,
                _ => c.z += delta,
            }
            moved
        };

        for (case, (si, sj)) in pairs.iter().enumerate() {
            let (bra, _) = nuclear_derivative_block(si, sj, &mol);
            for (axis, analytic) in bra.iter().enumerate() {
                let plus = nuclear_block(&displaced(si, axis, H), sj, &mol);
                let minus = nuclear_block(&displaced(si, axis, -H), sj, &mol);
                for (index, (up, down)) in plus.iter().zip(&minus).enumerate() {
                    let numerical = (up - down) / (2.0 * H);
                    let got = analytic[index];
                    assert!(
                        (got - numerical).abs() < 2e-7,
                        "case {case} axis {axis} element {index}: analytic {got:.12e} \
                         vs finite difference {numerical:.12e}"
                    );
                }
            }
        }
    }

    /// **The Hellmann–Feynman term, against a finite difference in the nucleus.**
    ///
    /// The nucleus moves and the basis stays put. This is the term that exists
    /// for no other operator in this file, and the one an implementation omits
    /// while everything still looks dimensionally correct — the gradient would
    /// simply be wrong, smoothly, by an amount no unit check would catch.
    #[test]
    fn the_hellmann_feynman_term_matches_a_finite_difference() {
        const H: f64 = 1e-5;
        let (pairs, mol) = nuclear_fixture();

        let moved_nucleus = |which: usize, axis: usize, delta: f64| -> Molecule {
            let mut atoms = mol.atoms.clone();
            let position = &mut atoms[which].position;
            match axis {
                0 => position.x += delta,
                1 => position.y += delta,
                _ => position.z += delta,
            }
            Molecule::new(atoms, mol.charge, mol.multiplicity).expect("molecule")
        };

        for (case, (si, sj)) in pairs.iter().enumerate() {
            let (_, hellmann) = nuclear_derivative_block(si, sj, &mol);
            assert_eq!(hellmann.len(), mol.atoms.len());

            for (which, atom_terms) in hellmann.iter().enumerate() {
                for (axis, analytic) in atom_terms.iter().enumerate() {
                    let plus = nuclear_block(si, sj, &moved_nucleus(which, axis, H));
                    let minus = nuclear_block(si, sj, &moved_nucleus(which, axis, -H));
                    for (index, (up, down)) in plus.iter().zip(&minus).enumerate() {
                        let numerical = (up - down) / (2.0 * H);
                        let got = analytic[index];
                        assert!(
                            (got - numerical).abs() < 2e-7,
                            "case {case} nucleus {which} axis {axis} element {index}: \
                             analytic {got:.12e} vs finite difference {numerical:.12e}"
                        );
                    }
                }
            }
        }
    }

    /// **Translational invariance ties the three terms together.**
    ///
    /// Sliding the whole system — both basis centres and every nucleus — cannot
    /// change an integral, so
    ///
    /// ```text
    /// d/dA + d/dB + Σ_C d/dC = 0
    /// ```
    ///
    /// This is the check that the Hellmann–Feynman term has the right *sign* and
    /// *scale* relative to the basis-centre ones. Each term separately agrees
    /// with its own finite difference; only this says they compose into a
    /// gradient. A sign error in the nuclear term would pass both tests above
    /// and fail here, which is precisely the bug worth catching before the
    /// assembly is written on top.
    #[test]
    fn the_nuclear_derivative_terms_sum_to_zero_under_translation() {
        let (pairs, mol) = nuclear_fixture();
        for (case, (si, sj)) in pairs.iter().enumerate() {
            let (bra, hellmann) = nuclear_derivative_block(si, sj, &mol);
            // d/dB of ⟨i|V|j⟩ is the transpose of d/dA of ⟨j|V|i⟩, since the
            // matrix is symmetric in the two functions.
            let (ket, _) = nuclear_derivative_block(sj, si, &mol);

            let (ni, nj) = (si.size(), sj.size());
            for axis in 0..3 {
                for m in 0..ni {
                    for n in 0..nj {
                        let mut total = bra[axis][m * nj + n] + ket[axis][n * ni + m];
                        for atom in &hellmann {
                            total += atom[axis][m * nj + n];
                        }
                        assert!(
                            total.abs() < 1e-9,
                            "case {case} axis {axis} ({m},{n}): the three terms sum \
                             to {total:.3e}, so the system is not translationally \
                             invariant"
                        );
                    }
                }
            }
        }
    }

    /// Four shells at four distinct centres, spanning `s`, `p` and `d`.
    fn eri_quartet() -> Vec<[Shell; 4]> {
        vec![
            [
                Shell::new(0, vec![1.3], &[1.0], Point::bohr(0.0, 0.0, 0.0), 0).expect("s"),
                Shell::new(0, vec![0.7], &[1.0], Point::bohr(0.9, 0.3, -0.4), 1).expect("s"),
                Shell::new(0, vec![1.1], &[1.0], Point::bohr(-0.5, 0.8, 0.2), 2).expect("s"),
                Shell::new(0, vec![0.5], &[1.0], Point::bohr(0.4, -0.6, 0.7), 3).expect("s"),
            ],
            [
                Shell::new(1, vec![1.2], &[1.0], Point::bohr(0.1, 0.0, 0.2), 0).expect("p"),
                Shell::new(0, vec![0.8], &[1.0], Point::bohr(0.7, 0.4, -0.3), 1).expect("s"),
                Shell::new(0, vec![0.9], &[1.0], Point::bohr(-0.4, 0.6, 0.1), 2).expect("s"),
                Shell::new(0, vec![0.6], &[1.0], Point::bohr(0.3, -0.5, 0.8), 3).expect("s"),
            ],
            [
                Shell::new(1, vec![1.0], &[1.0], Point::bohr(0.2, 0.1, -0.1), 0).expect("p"),
                Shell::new(1, vec![0.7], &[1.0], Point::bohr(0.8, 0.2, 0.5), 1).expect("p"),
                Shell::new(1, vec![1.3], &[1.0], Point::bohr(-0.3, 0.7, 0.0), 2).expect("p"),
                Shell::new(0, vec![0.4], &[1.0], Point::bohr(0.5, -0.4, 0.6), 3).expect("s"),
            ],
            [
                Shell::new(2, vec![0.9], &[1.0], Point::bohr(0.0, 0.2, 0.3), 0).expect("d"),
                Shell::new(1, vec![1.1], &[1.0], Point::bohr(0.6, -0.3, 0.1), 1).expect("p"),
                Shell::new(0, vec![0.8], &[1.0], Point::bohr(-0.2, 0.5, -0.4), 2).expect("s"),
                Shell::new(1, vec![0.5], &[1.0], Point::bohr(0.7, 0.1, 0.9), 3).expect("p"),
            ],
            // A contraction on the differentiated shell, so the per-primitive
            // `2a` weighting is exercised rather than a single exponent.
            [
                Shell::new(
                    1,
                    vec![2.8, 0.5],
                    &[0.4, 0.7],
                    Point::bohr(0.1, 0.1, 0.0),
                    0,
                )
                .expect("contracted p"),
                Shell::new(
                    0,
                    vec![1.4, 0.3],
                    &[0.6, 0.5],
                    Point::bohr(0.5, 0.4, 0.2),
                    1,
                )
                .expect("contracted s"),
                Shell::new(1, vec![0.9], &[1.0], Point::bohr(-0.4, 0.2, 0.6), 2).expect("p"),
                Shell::new(0, vec![0.7], &[1.0], Point::bohr(0.2, -0.7, 0.3), 3).expect("s"),
            ],
        ]
    }

    /// **The two-electron derivative, against a finite difference of the value.**
    ///
    /// The oracle is `coulomb_block` — the kernel the golden energies already
    /// validate — with the first shell displaced. Two independent routes to one
    /// quantity, which is the only kind of check worth making here: a four-centre
    /// derivative has enough index bookkeeping that a self-consistent bug is
    /// entirely plausible.
    #[test]
    fn the_two_electron_derivative_matches_a_finite_difference() {
        const H: f64 = 1e-5;

        let displaced = |shell: &Shell, axis: usize, delta: f64| -> Shell {
            let mut moved = shell.clone();
            let c = &mut moved.center;
            match axis {
                0 => c.x += delta,
                1 => c.y += delta,
                _ => c.z += delta,
            }
            moved
        };

        for (case, quartet) in eri_quartet().iter().enumerate() {
            let [si, sj, sk, sl] = quartet;
            let bra = Distribution::pair(si, sj);
            let ket = Distribution::pair(sk, sl);
            let analytic = coulomb_derivative_block(&bra, &ket);

            for (axis, block) in analytic.iter().enumerate() {
                let moved_plus = displaced(si, axis, H);
                let moved_minus = displaced(si, axis, -H);
                let plus = coulomb_block(&Distribution::pair(&moved_plus, sj), &ket);
                let minus = coulomb_block(&Distribution::pair(&moved_minus, sj), &ket);

                for (index, (up, down)) in plus.iter().zip(&minus).enumerate() {
                    let numerical = (up - down) / (2.0 * H);
                    let got = block[index];
                    assert!(
                        (got - numerical).abs() < 5e-7,
                        "case {case} axis {axis} element {index}: analytic {got:.12e} \
                         vs finite difference {numerical:.12e}"
                    );
                }
            }
        }
    }

    /// **All four centre derivatives sum to zero.**
    ///
    /// Sliding the whole quartet cannot change the integral, so
    /// `d/dA + d/dB + d/dC + d/dD = 0`. This is the check that the *permutations*
    /// the assembly will use are the right ones — each of the four is this same
    /// function with its arguments reordered, and the layouts they produce differ.
    /// Getting a transpose wrong there would leave every individual derivative
    /// correct and the gradient wrong, which is precisely the failure a
    /// per-derivative test cannot see.
    #[test]
    fn the_four_centre_derivatives_sum_to_zero_under_translation() {
        for (case, quartet) in eri_quartet().iter().enumerate() {
            let [si, sj, sk, sl] = quartet;
            let (ni, nj, nk, nl) = (si.size(), sj.size(), sk.size(), sl.size());

            // d/dA: (ij|kl) as given.
            let d_a =
                coulomb_derivative_block(&Distribution::pair(si, sj), &Distribution::pair(sk, sl));
            // d/dB: (ji|kl), so the first two indices come back transposed.
            let d_b =
                coulomb_derivative_block(&Distribution::pair(sj, si), &Distribution::pair(sk, sl));
            // d/dC: (kl|ij), bra and ket exchanged.
            let d_c =
                coulomb_derivative_block(&Distribution::pair(sk, sl), &Distribution::pair(si, sj));
            // d/dD: (lk|ij).
            let d_d =
                coulomb_derivative_block(&Distribution::pair(sl, sk), &Distribution::pair(si, sj));

            for axis in 0..3 {
                for m in 0..ni {
                    for n in 0..nj {
                        for o in 0..nk {
                            for s in 0..nl {
                                let a = d_a[axis][((m * nj + n) * nk + o) * nl + s];
                                let b = d_b[axis][((n * ni + m) * nk + o) * nl + s];
                                let c = d_c[axis][((o * nl + s) * ni + m) * nj + n];
                                let d = d_d[axis][((s * nk + o) * ni + m) * nj + n];
                                let total = a + b + c + d;
                                let scale = a.abs().max(b.abs()).max(c.abs()).max(d.abs());
                                assert!(
                                    total.abs() < 1e-10 * scale.max(1.0),
                                    "case {case} axis {axis} ({m}{n}|{o}{s}): the four \
                                     derivatives sum to {total:.3e}, so the quartet is \
                                     not translationally invariant"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    /// **The derivatives transform onto spherical functions too.**
    ///
    /// Every other derivative test in this file uses Cartesian shells, where the
    /// Cartesian-to-pure transform is the identity — so all of them passed while
    /// the derivative blocks skipped it entirely. A `d` shell is the smallest
    /// case where six Cartesian components become five spherical ones and the
    /// transform is real work.
    ///
    /// The bug this pins would have been invisible until someone ran a gradient
    /// in cc-pVDZ, which is the default correlation-consistent basis and the one
    /// every MP2 job in this workspace uses.
    #[test]
    fn the_derivatives_are_transformed_for_spherical_shells() {
        const H: f64 = 1e-5;
        let mol = Molecule::new(
            vec![
                Atom::new("O", Point::bohr(0.0, 0.0, 0.0)).expect("O"),
                Atom::new("H", Point::bohr(1.2, 0.4, -0.3)).expect("H"),
            ],
            -1,
            1,
        )
        .expect("molecule");

        let si = Shell::new_pure(2, vec![0.9], &[1.0], Point::bohr(0.1, 0.2, 0.3), 0).expect("d");
        let sj = Shell::new_pure(1, vec![1.2], &[1.0], Point::bohr(0.6, -0.4, 0.1), 1).expect("p");
        assert_eq!(si.size(), 5, "a pure d shell has five functions, not six");

        let displaced = |shell: &Shell, axis: usize, delta: f64| -> Shell {
            let mut moved = shell.clone();
            let c = &mut moved.center;
            match axis {
                0 => c.x += delta,
                1 => c.y += delta,
                _ => c.z += delta,
            }
            moved
        };

        let (d_overlap, d_kinetic) = overlap_kinetic_derivative_block(&si, &sj);
        let (d_nuclear, _) = nuclear_derivative_block(&si, &sj, &mol);
        assert_eq!(
            d_overlap[0].len(),
            si.size() * sj.size(),
            "the derivative block must be sized in spherical functions"
        );

        for axis in 0..3 {
            let plus_shell = displaced(&si, axis, H);
            let minus_shell = displaced(&si, axis, -H);
            let plus = overlap_kinetic_block(&plus_shell, &sj);
            let minus = overlap_kinetic_block(&minus_shell, &sj);
            let plus_v = nuclear_block(&plus_shell, &sj, &mol);
            let minus_v = nuclear_block(&minus_shell, &sj, &mol);

            for (what, analytic, up, down) in [
                ("overlap", &d_overlap[axis], &plus.0, &minus.0),
                ("kinetic", &d_kinetic[axis], &plus.1, &minus.1),
                ("nuclear", &d_nuclear[axis], &plus_v, &minus_v),
            ] {
                for (index, (u, d)) in up.iter().zip(down).enumerate() {
                    let numerical = (u - d) / (2.0 * H);
                    let got = analytic[index];
                    assert!(
                        (got - numerical).abs() < 2e-7,
                        "{what} axis {axis} element {index}: analytic {got:.12e} vs \
                         finite difference {numerical:.12e}"
                    );
                }
            }
        }
    }

    /// Analytic `(s s | s)` and `(s | s)`, derived independently of the engine.
    ///
    /// For normalized primitive `s` Gaussians the Coulomb integrals have closed
    /// forms, and writing them out is the only oracle here that does not go
    /// through the same Hermite recursion the kernels do. Everything above
    /// `l = 0` then rests on the recursion being shared with the four-centre
    /// path, which the golden energies validate.
    mod analytic {
        /// `N(a) = (2a/π)^{3/4}`, the normalization of a primitive `s`.
        pub(super) fn s_norm(a: f64) -> f64 {
            (2.0 * a / std::f64::consts::PI).powf(0.75)
        }

        /// `F₀(x) = √(π/4x)·erf(√x)`, with the `x → 0` limit taken exactly.
        pub(super) fn boys0(x: f64) -> f64 {
            if x < 1e-12 {
                // The series, so a coincident-centre case is exact rather than
                // a ratio of two things going to zero.
                1.0 - x / 3.0
            } else {
                (std::f64::consts::PI / (4.0 * x)).sqrt() * libm_erf(x.sqrt())
            }
        }

        /// `erf` by its series and continued fraction — std has none, and
        /// pulling in a crate for one test would put a dependency on the oracle.
        fn libm_erf(x: f64) -> f64 {
            // Abramowitz & Stegun 7.1.26, |ε| < 1.5e-7 — ample for a test whose
            // tolerance is 1e-6 and whose purpose is to catch a factor, not a
            // rounding.
            let t = 1.0 / (1.0 + 0.327_591_1 * x.abs());
            let poly = t
                * (0.254_829_592
                    + t * (-0.284_496_736
                        + t * (1.421_413_741 + t * (-1.453_152_027 + t * 1.061_405_429))));
            let value = 1.0 - poly * (-x * x).exp();
            if x < 0.0 { -value } else { value }
        }

        /// `(P|Q)` for two normalized primitive `s` functions at distance `r`.
        pub(super) fn two_centre(a: f64, b: f64, r: f64) -> f64 {
            const TWO_PI_POW_2_5: f64 = 34.986_836_655_249_725;
            let alpha = a * b / (a + b);
            s_norm(a) * s_norm(b) * TWO_PI_POW_2_5 / (a * b * (a + b).sqrt()) * boys0(alpha * r * r)
        }
    }

    /// **The two-centre metric matches the closed form.**
    ///
    /// `(P|Q)` between primitive `s` functions, against a formula written from
    /// the definition rather than from this engine's recursion. The coincident
    /// case is included deliberately: it is where the Boys function's argument
    /// vanishes and a naive implementation divides zero by zero.
    #[test]
    fn the_two_centre_metric_matches_the_analytic_s_case() {
        use qemicore_mol::Point;
        for (a, b, r) in [(0.8, 1.3, 0.0), (0.8, 1.3, 1.7), (2.5, 0.4, 3.1)] {
            let sp = Shell::new(0, vec![a], &[1.0], Point::bohr(0.0, 0.0, 0.0), 0).expect("P");
            let sq = Shell::new(0, vec![b], &[1.0], Point::bohr(0.0, 0.0, r), 1).expect("Q");
            let got = two_centre_block(&sp, &sq)[0];
            let want = analytic::two_centre(a, b, r);
            assert!(
                (got - want).abs() < 1e-6 * want.abs().max(1.0),
                "(P|Q) at a={a}, b={b}, r={r}: got {got:.10}, analytic {want:.10}"
            );
        }
    }

    /// **A three-centre integral is a four-centre one with a lone ket.**
    ///
    /// The check that the degenerate partner really is a no-op rather than an
    /// approximation. `(μν|P)` computed by the three-centre path must equal
    /// `(μν|PQ)` computed by the four-centre path when `Q` is an `s` function so
    /// diffuse that it is effectively the constant 1 over the region where
    /// everything else lives — which is what the zero-exponent partner *is*,
    /// exactly, rather than in a limit.
    ///
    /// The four-centre path cannot take a zero exponent (`Shell::new` refuses
    /// one, and should), so this approaches it: at `1e-6` the agreement is
    /// already six digits, and tightening the exponent tightens the agreement,
    /// which is the signature of a limit being approached rather than a
    /// coincidence.
    #[test]
    fn a_three_centre_integral_is_the_limit_of_a_four_centre_one() {
        use qemicore_mol::Point;
        let si = Shell::new(
            1,
            vec![1.1, 0.4],
            &[0.6, 0.5],
            Point::bohr(0.0, 0.0, 0.0),
            0,
        )
        .expect("i");
        let sj = Shell::new(0, vec![0.9], &[1.0], Point::bohr(0.0, 0.7, 0.3), 1).expect("j");
        let sp = Shell::new(2, vec![1.4], &[1.0], Point::bohr(0.4, 0.0, 1.1), 2).expect("P");

        let three = three_centre_block(&si, &sj, &sp);
        assert_eq!(three.len(), si.size() * sj.size() * sp.size());

        let mut previous = f64::INFINITY;
        for exponent in [1e-4, 1e-5, 1e-6] {
            // The partner carries no normalization: a unit s function, not a
            // normalized one, which is what the degenerate case means.
            let raw = Shell::new(0, vec![exponent], &[1.0], sp.center, 2).expect("Q");
            let unit = 1.0 / analytic::s_norm(exponent);
            let four = eri_block(&si, &sj, &sp, &raw);

            let mut worst = 0.0_f64;
            for index in 0..three.len() {
                worst = worst.max((three[index] - four[index] * unit).abs());
            }
            assert!(
                worst < previous,
                "agreement must tighten as the partner's exponent falls: \
                 {worst:.3e} at {exponent:e} against {previous:.3e} before"
            );
            previous = worst;
        }
        assert!(
            previous < 1e-5,
            "the limit is not being approached: worst deviation {previous:.3e}"
        );
    }

    /// The metric is symmetric and positive on its diagonal.
    ///
    /// `(P|Q) = (Q|P)` because the Coulomb operator is, and `(P|P)` is a
    /// self-repulsion. Both are cheap, and together they catch an index
    /// transposition that the `s`-only analytic check cannot see.
    #[test]
    fn the_metric_is_symmetric_with_a_positive_diagonal() {
        use qemicore_mol::Point;
        let shells = [
            Shell::new(
                0,
                vec![1.2, 0.3],
                &[0.7, 0.4],
                Point::bohr(0.0, 0.0, 0.0),
                0,
            )
            .expect("s"),
            Shell::new(1, vec![0.9], &[1.0], Point::bohr(0.5, 0.2, 0.0), 1).expect("p"),
            Shell::new(2, vec![1.5], &[1.0], Point::bohr(0.0, 0.8, 0.6), 2).expect("d"),
        ];
        for p in &shells {
            for q in &shells {
                let pq = two_centre_block(p, q);
                let qp = two_centre_block(q, p);
                assert_eq!(pq.len(), p.size() * q.size());
                for a in 0..p.size() {
                    for b in 0..q.size() {
                        let (x, y) = (pq[a * q.size() + b], qp[b * p.size() + a]);
                        assert!((x - y).abs() < 1e-12, "(P|Q) != (Q|P): {x} vs {y}");
                    }
                }
            }
            let diagonal = two_centre_block(p, p);
            for a in 0..p.size() {
                let value = diagonal[a * p.size() + a];
                assert!(
                    value > 0.0,
                    "(P|P) must be a positive self-repulsion, got {value}"
                );
            }
        }
    }

    /// **A pure `d` shell is orthonormal to itself; a Cartesian one is not.**
    ///
    /// This is the kernel-level counterpart of `ordering`'s `Tᵀ S T = I`. That
    /// test checks the *matrix*; this one checks that the integral path actually
    /// applies it — to a real contracted shell, through `e_table`, the
    /// per-component normalization and `to_pure_2`.
    ///
    /// The Cartesian half is the control, and it is what makes the pure half
    /// mean something: six Cartesian `d` functions are individually normalized
    /// but **not mutually orthogonal**, with `⟨d_xx|d_yy⟩ = 1/3`. If the
    /// transform were skipped or applied as an identity, the pure block would
    /// show that 1/3 too.
    #[test]
    fn a_pure_shell_is_orthonormal_where_a_cartesian_one_is_not() {
        use qemicore_common::ctx::Ctx;
        use qemicore_mol::{Atom, Molecule, Point};

        let mol = Molecule::new(
            vec![Atom::new("He", Point::bohr(0.0, 0.0, 0.0)).expect("He")],
            0,
            1,
        )
        .expect("molecule");

        let overlap = |pure: bool| {
            let build = if pure { Shell::new_pure } else { Shell::new };
            let basis = BasisSet {
                shells: vec![
                    build(2, vec![1.3, 0.4], &[0.6, 0.5], mol.atoms[0].position, 0).expect("shell"),
                ],
                name: "d probe".to_string(),
            };
            let n = basis.n_functions();
            let s = MdEngine::new()
                .one_electron(
                    &Ctx::new(),
                    &mol,
                    &basis,
                    OneElectronOperator::Overlap,
                    Derivative::Value,
                )
                .expect("overlap");
            (n, s)
        };

        let (ncart, cartesian) = overlap(false);
        assert_eq!(ncart, 6, "a Cartesian d shell has six functions");
        // Cartesian order is xx, xy, xz, yy, yz, zz: (0,3) is ⟨xx|yy⟩.
        assert!(
            (cartesian.get(0, 3) - 1.0 / 3.0).abs() < 1e-10,
            "the control has failed: ⟨d_xx|d_yy⟩ is {}, expected 1/3",
            cartesian.get(0, 3)
        );

        let (npure, pure) = overlap(true);
        assert_eq!(npure, 5, "a pure d shell has five functions");
        for a in 0..npure {
            for b in 0..npure {
                let want = f64::from(u8::from(a == b));
                assert!(
                    (pure.get(a, b) - want).abs() < 1e-10,
                    "pure overlap[{a},{b}] = {}, expected {want}",
                    pure.get(a, b)
                );
            }
        }
    }

    /// A pure shell's kinetic and nuclear blocks are the right *shape*, and
    /// symmetric.
    ///
    /// Cheap, but it is the check that catches a transform applied to one
    /// operator and not another — the overlap test above would still pass.
    #[test]
    fn every_one_electron_operator_transforms_together() {
        use qemicore_common::ctx::Ctx;
        use qemicore_mol::{Atom, Molecule, Point};

        let mol = Molecule::new(
            vec![
                Atom::new("He", Point::bohr(0.0, 0.0, 0.0)).expect("He"),
                Atom::new("He", Point::bohr(0.0, 0.0, 1.8)).expect("He"),
            ],
            0,
            1,
        )
        .expect("molecule");
        let basis = BasisSet {
            shells: mol
                .atoms
                .iter()
                .enumerate()
                .map(|(i, a)| {
                    Shell::new_pure(2, vec![1.3, 0.4], &[0.6, 0.5], a.position, i).expect("shell")
                })
                .collect(),
            name: "pure d pair".to_string(),
        };
        assert_eq!(
            basis.n_functions(),
            10,
            "two pure d shells give ten functions"
        );

        for operator in [
            OneElectronOperator::Overlap,
            OneElectronOperator::Kinetic,
            OneElectronOperator::NuclearAttraction,
        ] {
            let m = MdEngine::new()
                .one_electron(&Ctx::new(), &mol, &basis, operator, Derivative::Value)
                .expect("operator");
            assert_eq!(m.rows(), 10, "{operator:?} has the wrong dimension");
            assert!(m.is_symmetric(1e-12), "{operator:?} is not symmetric");
            assert!(m.all_finite(), "{operator:?} is not finite");
        }
    }
    use super::*;
    use crate::backend::native::SOnlyEngine;
    use qemicore_mol::{Atom, Molecule};

    fn system(atoms: &[(&str, [f64; 3])], charge: i32, mult: u32) -> (Molecule, BasisSet) {
        let mol = Molecule::new(
            atoms
                .iter()
                .map(|(sym, p)| Atom::new(sym, Point::bohr(p[0], p[1], p[2])).expect("atom"))
                .collect(),
            charge,
            mult,
        )
        .expect("molecule");
        let basis = BasisSet::build("STO-3G", &mol).expect("basis");
        (mol, basis)
    }

    fn h2() -> (Molecule, BasisSet) {
        system(&[("H", [0.0, 0.0, 0.0]), ("H", [0.0, 0.0, 1.4])], 0, 1)
    }

    fn water() -> (Molecule, BasisSet) {
        // O-H = 1.809 bohr, HOH = 104.52 degrees, in the yz plane.
        system(
            &[
                ("O", [0.0, 0.0, 0.0]),
                ("H", [0.0, 1.430_43, 1.107_16]),
                ("H", [0.0, -1.430_43, 1.107_16]),
            ],
            0,
            1,
        )
    }

    /// The load-bearing test: McMurchie-Davidson must reproduce, to machine
    /// precision, what the independent closed-form s-only engine computes.
    /// Two different derivations landing on the same numbers is evidence;
    /// one implementation agreeing with itself is not.
    #[test]
    fn agrees_with_the_s_only_engine() {
        let ctx = Ctx::new();
        let (mol, basis) = h2();
        let (md, s_only) = (MdEngine::new(), SOnlyEngine::new());

        for operator in [
            OneElectronOperator::Overlap,
            OneElectronOperator::Kinetic,
            OneElectronOperator::NuclearAttraction,
        ] {
            let a = md
                .one_electron(&ctx, &mol, &basis, operator, Derivative::Value)
                .expect("md");
            let b = s_only
                .one_electron(&ctx, &mol, &basis, operator, Derivative::Value)
                .expect("s-only");
            for i in 0..basis.n_functions() {
                for j in 0..basis.n_functions() {
                    assert!(
                        (a.get(i, j) - b.get(i, j)).abs() < 1e-13,
                        "{operator:?}[{i}][{j}]: md {} vs s-only {}",
                        a.get(i, j),
                        b.get(i, j)
                    );
                }
            }
        }

        let a = md
            .eri_dense(&ctx, &basis, Screening::default(), Derivative::Value)
            .expect("md eri");
        let b = s_only
            .eri_dense(&ctx, &basis, Screening::default(), Derivative::Value)
            .expect("s-only eri");
        for (idx, (x, y)) in a.iter().zip(&b).enumerate() {
            assert!((x - y).abs() < 1e-13, "eri[{idx}]: md {x} vs s-only {y}");
        }
    }

    /// Basis functions are normalized, so the overlap diagonal is exactly one —
    /// for every angular momentum present. This is the check that catches a
    /// wrong general-`l` normalization, which is otherwise invisible until the
    /// energy comes out slightly off.
    #[test]
    fn overlap_diagonal_is_unity_for_every_shell() {
        let ctx = Ctx::new();
        let (mol, basis) = water();
        let s = MdEngine::new()
            .one_electron(
                &ctx,
                &mol,
                &basis,
                OneElectronOperator::Overlap,
                Derivative::Value,
            )
            .expect("overlap");
        assert_eq!(basis.n_functions(), 7, "water/STO-3G has 7 basis functions");
        for i in 0..basis.n_functions() {
            assert!(
                (s.get(i, i) - 1.0).abs() < 1e-12,
                "S[{i}][{i}] = {}, expected 1",
                s.get(i, i)
            );
        }
    }

    #[test]
    fn overlap_is_symmetric_and_bounded() {
        let ctx = Ctx::new();
        let (mol, basis) = water();
        let s = MdEngine::new()
            .one_electron(
                &ctx,
                &mol,
                &basis,
                OneElectronOperator::Overlap,
                Derivative::Value,
            )
            .expect("overlap");
        for i in 0..basis.n_functions() {
            for j in 0..basis.n_functions() {
                assert!((s.get(i, j) - s.get(j, i)).abs() < 1e-15, "not symmetric");
                // Cauchy-Schwarz on normalized functions.
                assert!(s.get(i, j).abs() <= 1.0 + 1e-12, "|S| > 1 at ({i},{j})");
            }
        }
    }

    /// p functions on the same centre are orthogonal to each other and to s.
    /// Pure geometry, no reference value needed — and it fails immediately if
    /// the Cartesian component ordering is inconsistent between modules.
    #[test]
    fn same_centre_shells_are_orthogonal_by_symmetry() {
        let ctx = Ctx::new();
        let (mol, basis) = system(&[("Ne", [0.0, 0.0, 0.0])], 0, 1);
        let s = MdEngine::new()
            .one_electron(
                &ctx,
                &mol,
                &basis,
                OneElectronOperator::Overlap,
                Derivative::Value,
            )
            .expect("overlap");
        // Ne/STO-3G: 1s, 2s, 2p(x,y,z) = 5 functions. 1s-2s overlap is nonzero
        // (both are s), but every s-p and p-p' overlap vanishes by parity.
        assert_eq!(basis.n_functions(), 5);
        for i in 0..2 {
            for j in 2..5 {
                assert!(
                    s.get(i, j).abs() < 1e-14,
                    "s-p overlap at ({i},{j}) = {}",
                    s.get(i, j)
                );
            }
        }
        for i in 2..5 {
            for j in 2..5 {
                if i != j {
                    assert!(s.get(i, j).abs() < 1e-14, "p-p' overlap at ({i},{j})");
                }
            }
        }
    }

    #[test]
    fn eri_respects_the_eightfold_symmetry() {
        let ctx = Ctx::new();
        let (_, basis) = water();
        let n = basis.n_functions();
        let eri = MdEngine::new()
            .eri_dense(&ctx, &basis, Screening::default(), Derivative::Value)
            .expect("eri");
        for i in 0..n {
            for j in 0..n {
                for k in 0..n {
                    for l in 0..n {
                        let v = eri[eri_index(n, i, j, k, l)];
                        for (a, b, c, d) in [(j, i, k, l), (i, j, l, k), (k, l, i, j), (l, k, j, i)]
                        {
                            assert!(
                                (v - eri[eri_index(n, a, b, c, d)]).abs() < 1e-13,
                                "({i}{j}|{k}{l}) != ({a}{b}|{c}{d})"
                            );
                        }
                    }
                }
            }
        }
    }

    /// A contraction padded with zero coefficients — how generally contracted
    /// sets such as cc-pVDZ are stored — gives the same integrals, to the bit,
    /// as the same contraction without the padding: the per-quartet kernel,
    /// the dense array with its shared pair data, and the derivative kernel.
    #[test]
    fn zero_padded_contractions_change_no_bit() {
        let exponents = vec![6.665, 1.0, 0.228, 0.06471];
        let (padded_s, plain_s) = (
            Shell::new(
                0,
                exponents.clone(),
                &[0.0, 0.3, 0.0, 0.7],
                Point::bohr(0., 0., 0.),
                0,
            ),
            Shell::new(
                0,
                vec![1.0, 0.06471],
                &[0.3, 0.7],
                Point::bohr(0., 0., 0.),
                0,
            ),
        );
        let (padded_p, plain_p) = (
            Shell::new_pure(
                1,
                exponents,
                &[0.0, 0.0, 0.0, 1.0],
                Point::bohr(0.3, -0.2, 1.4),
                1,
            ),
            Shell::new_pure(1, vec![0.06471], &[1.0], Point::bohr(0.3, -0.2, 1.4), 1),
        );
        let d = Shell::new_pure(2, vec![0.55], &[1.0], Point::bohr(-1.1, 0.4, 0.2), 2).unwrap();
        let padded = [padded_s.unwrap(), padded_p.unwrap(), d.clone()];
        let plain = [plain_s.unwrap(), plain_p.unwrap(), d];
        for (a, b) in padded.iter().zip(&plain) {
            assert_eq!(
                a.coefficients.iter().filter(|c| **c != 0.0).count(),
                b.n_primitives()
            );
        }
        let bits = |values: &[f64]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();

        let quartet = |s: &[Shell; 3]| eri_block(&s[0], &s[1], &s[2], &s[1]);
        assert_eq!(bits(&quartet(&padded)), bits(&quartet(&plain)));

        let dense = |shells: &[Shell; 3]| {
            let basis = BasisSet {
                name: "zero-padded fixture".into(),
                shells: shells.to_vec(),
            };
            MdEngine::new()
                .eri_dense(&Ctx::new(), &basis, Screening::default(), Derivative::Value)
                .unwrap()
        };
        assert_eq!(bits(&dense(&padded)), bits(&dense(&plain)));

        let derivative = |s: &[Shell; 3]| {
            coulomb_derivative_block(
                &Distribution::pair(&s[0], &s[1]),
                &Distribution::pair(&s[2], &s[0]),
            )
        };
        for (axis, (a, b)) in derivative(&padded)
            .iter()
            .zip(&derivative(&plain))
            .enumerate()
        {
            assert_eq!(bits(a), bits(b), "axis {axis}");
        }
    }

    /// Every diagonal Coulomb integral (ii|ii) is positive: it is the repulsion
    /// of a charge distribution with itself.
    #[test]
    fn diagonal_coulomb_integrals_are_positive() {
        let ctx = Ctx::new();
        let (_, basis) = water();
        let n = basis.n_functions();
        let eri = MdEngine::new()
            .eri_dense(&ctx, &basis, Screening::default(), Derivative::Value)
            .expect("eri");
        for i in 0..n {
            let v = eri[eri_index(n, i, i, i, i)];
            assert!(v > 0.0, "(ii|ii) must be positive, got {v} at i = {i}");
        }
    }

    #[test]
    fn kinetic_is_positive_definite_on_the_diagonal() {
        let ctx = Ctx::new();
        let (mol, basis) = water();
        let t = MdEngine::new()
            .one_electron(
                &ctx,
                &mol,
                &basis,
                OneElectronOperator::Kinetic,
                Derivative::Value,
            )
            .expect("kinetic");
        for i in 0..basis.n_functions() {
            assert!(
                t.get(i, i) > 0.0,
                "T[{i}][{i}] = {} must be positive",
                t.get(i, i)
            );
        }
    }

    #[test]
    fn nuclear_attraction_is_negative_on_the_diagonal() {
        let ctx = Ctx::new();
        let (mol, basis) = water();
        let v = MdEngine::new()
            .one_electron(
                &ctx,
                &mol,
                &basis,
                OneElectronOperator::NuclearAttraction,
                Derivative::Value,
            )
            .expect("nuclear");
        for i in 0..basis.n_functions() {
            assert!(
                v.get(i, i) < 0.0,
                "V[{i}][{i}] = {} must be negative",
                v.get(i, i)
            );
        }
    }

    /// Translating the whole molecule cannot change any integral. This catches
    /// a whole class of centre/offset errors in the E and R recurrences that a
    /// single-geometry test would miss.
    #[test]
    fn integrals_are_translation_invariant() {
        let ctx = Ctx::new();
        let (mol_a, basis_a) = water();
        let shift = 3.7;
        let (mol_b, basis_b) = system(
            &[
                ("O", [shift, 0.0, 0.0]),
                ("H", [shift, 1.430_43, 1.107_16]),
                ("H", [shift, -1.430_43, 1.107_16]),
            ],
            0,
            1,
        );
        let md = MdEngine::new();
        for operator in [
            OneElectronOperator::Overlap,
            OneElectronOperator::Kinetic,
            OneElectronOperator::NuclearAttraction,
        ] {
            let a = md
                .one_electron(&ctx, &mol_a, &basis_a, operator, Derivative::Value)
                .expect("a");
            let b = md
                .one_electron(&ctx, &mol_b, &basis_b, operator, Derivative::Value)
                .expect("b");
            for i in 0..basis_a.n_functions() {
                for j in 0..basis_a.n_functions() {
                    assert!(
                        (a.get(i, j) - b.get(i, j)).abs() < 1e-11,
                        "{operator:?} changed under translation at ({i},{j})"
                    );
                }
            }
        }
    }

    #[test]
    fn excessive_angular_momentum_is_refused() {
        let (_, mut basis) = h2();
        basis.shells[0].l = MAX_ANGULAR_MOMENTUM + 1;
        let err = check_angular_momentum(&basis).expect_err("must refuse");
        assert_eq!(err.code(), "UNSUPPORTED");
    }
}
