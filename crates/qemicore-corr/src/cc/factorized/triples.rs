//! The perturbative triples correction `(T)` from three-index factors.
//!
//! The formula, its restriction to `i ≤ j ≤ k` and the function that
//! evaluates one occupied triple are those of [`crate::cc::triples`]. That
//! function reads the `(ia|bc)` integrals one occupied orbital at a time —
//! a `v³` slab `(pa|bd)` for `p = i`, `j` or `k` — and the dense module
//! hands it slices of a stored `o·v³` block. Here the block is never
//! stored: each slab is built when a triple needs it,
//!
//! ```text
//! (pa|bd) = Σ_Q B^Q_pa B^Q_bd
//! ```
//!
//! and kept only as long as the thread that built it is working on triples
//! with that `p`. The `(ia|jk)` and `(ia|jb)` blocks are small and are
//! assembled once.
//!
//! # What is stored
//!
//! `B^Q_ia` (`N·o·v`), `B^Q_bd` for `b ≥ d` (`N·v(v+1)/2`), `(ia|jk)`
//! (`o³v`), `(ia|jb)` (`o²v²`), and per thread three slabs and the two work
//! arrays of the dense method: `5 v³`. Nothing grows as `o·v³`, `v⁴` or
//! `nbf⁴`. The per-thread term is the trade: on a machine with more than a
//! third as many threads as there are correlated occupied orbitals it is
//! larger than the stored block would have been, and the thread count is the
//! caller's to choose.
//!
//! # Cost
//!
//! A slab costs `½ N v³`, built along the packed `b ≥ d` index as one
//! product of the tensor crate's blocked kernel
//! ([`qemicore_tensor::gemm`]): `B^Q_pa` for the slab's `p` as `v × N`
//! times the packed factors as `N × v(v+1)/2`, written into the slab itself
//! and unpacked there. Triples are visited in an order in which `i` changes
//! slowest, so a thread working through a run of them rebuilds a slab or
//! two per triple, against the triple's own six `v⁴` contractions. Measured
//! on ethane in cc-pVTZ (`v = 135`) while both were scalar loops, from the
//! growth of the time with the number of vectors, the slabs were about a
//! third of it at 342 vectors and two thirds at 1333: a fraction of the
//! dense time on top of it while `N` is a few times `v`, a multiple once
//! `N` is ten times `v`. The split has not been measured again since both
//! moved onto the blocked kernel.
//!
//! # Determinism
//!
//! A slab is a serial function of its occupied index — every element one
//! chain over the vector index ascending, in the order every
//! coupled-cluster product uses — the same numbers whichever thread builds
//! it and whenever; the cache decides only whether it is rebuilt. Each
//! triple's energy is one number in an indexed list, summed serially in
//! triple order, as in the dense method.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_tensor::gemm::{self, MatMut, MatRef, Mode, Op};
use qemicore_tensor::workspace::Reservation;
use rayon::prelude::*;

use super::super::ccsd::CcsdResult;
use super::super::tensor::ORDER;
use super::super::triples::{self as dense, AMPLITUDE_CONSISTENCY, TriplesResult};
use super::super::{CANONICAL_TOLERANCE, system};
use super::{Dimensions, Factorization, FactorizationKind, Reference};

/// A `(T)` result and what its factors say about themselves.
#[derive(Debug, Clone)]
pub struct FactorizedTriples {
    /// The `(T)` result, in the dense module's own type; its budget carries
    /// the factorisation term beside the method and convergence terms.
    pub triples: TriplesResult,
    /// The factors' own error measure for the CCSD(T) correlation energy.
    pub factorization: Factorization,
}

/// The factors the `(pa|bd)` slabs are built from.
#[derive(Debug)]
pub(super) struct SlabFactors {
    /// Virtual orbitals.
    v: usize,
    /// Vectors.
    vectors: usize,
    /// `B^Q_ia`, layout `[i][a][Q]`.
    ov: Vec<f64>,
    /// `B^Q_bd` for `b ≥ d`, layout `[Q][b(b+1)/2 + d]`.
    vv: Vec<f64>,
}

impl SlabFactors {
    /// From the vector-major `B^Q_ia` block, `[Q][i][a]`, and the factors
    /// over every orbital, `[Q][p][q]`, whose virtual orbitals start at
    /// `first_virtual`.
    pub(super) fn new(
        o: usize,
        v: usize,
        vectors: usize,
        ov_vector_major: &[f64],
        three: &[f64],
        nmo: usize,
        first_virtual: usize,
    ) -> Self {
        let mut ov = vec![0.0; o * v * vectors];
        for (q, block) in ov_vector_major.chunks((o * v).max(1)).enumerate() {
            for (ia, value) in block.iter().enumerate() {
                ov[ia * vectors + q] = *value;
            }
        }
        let packed = v * (v + 1) / 2;
        let mut vv = Vec::with_capacity(vectors * packed);
        for vector in three.chunks(nmo * nmo).take(vectors) {
            for b in 0..v {
                let row = (first_virtual + b) * nmo + first_virtual;
                vv.extend_from_slice(&vector[row..=row + b]);
            }
        }
        Self { v, vectors, ov, vv }
    }

    /// `(pa|bd)` for one occupied `p`, into `slab` as `[a][b][d]`.
    ///
    /// The product over the vectors lands in the first `v(v+1)/2` places of
    /// each `a`'s `v²`, packed over `b ≥ d`, and is unpacked where it lies.
    fn build(&self, p: usize, slab: &mut [f64]) -> Result<()> {
        let (v, n) = (self.v, self.vectors);
        let pairs = v * (v + 1) / 2;
        if v == 0 {
            return Ok(());
        }
        let weights = &self.ov[p * v * n..(p + 1) * v * n];
        #[cfg(test)]
        {
            if super::super::tensor::reference::active() {
                reference::build(v, n, weights, &self.vv, slab);
                return Ok(());
            }
        }
        gemm::gemm(
            ORDER,
            Mode::Overwrite,
            Op::N,
            MatRef::new(weights, v, n, n)?,
            Op::N,
            MatRef::new(&self.vv, n, pairs, pairs)?,
            MatMut::new(slab, v, pairs, v * v)?,
        )?;
        for rows in slab.chunks_mut(v * v) {
            // The lower triangle to its place, last element first: a target
            // `b·v + d` is never below its source `b(b+1)/2 + d`, and lies
            // above every source not yet read.
            for b in (0..v).rev() {
                for d in (0..=b).rev() {
                    rows[b * v + d] = rows[b * (b + 1) / 2 + d];
                }
            }
            for b in 0..v {
                for d in 0..b {
                    rows[d * v + b] = rows[b * v + d];
                }
            }
        }
        Ok(())
    }
}

/// The slab build as it was before it moved onto the blocked product.
#[cfg(test)]
pub(in crate::cc) mod reference {
    /// `(pa|bd)` into `slab` as `[a][b][d]`, for `weights` = `B^Q_pa` as
    /// `[a][Q]` and `vv` = `B^Q_bd` packed over `b ≥ d` as `[Q][pair]`: one
    /// scaled row of `vv` added per vector, a separate multiply and add.
    /// The build `(T)` used until 2026-11.
    pub(in crate::cc) fn build(v: usize, n: usize, weights: &[f64], vv: &[f64], slab: &mut [f64]) {
        let pairs = v * (v + 1) / 2;
        let mut packed = vec![0.0; pairs];
        for (a, rows) in slab.chunks_mut(v * v).enumerate() {
            packed.fill(0.0);
            for (q, &x) in weights[a * n..(a + 1) * n].iter().enumerate() {
                for (acc, y) in packed.iter_mut().zip(&vv[q * pairs..(q + 1) * pairs]) {
                    *acc += x * y;
                }
            }
            for b in 0..v {
                for d in 0..=b {
                    let value = packed[b * (b + 1) / 2 + d];
                    rows[b * v + d] = value;
                    rows[d * v + b] = value;
                }
            }
        }
    }
}

/// One thread's slabs and work arrays.
struct Cache {
    /// The occupied orbital each slab is for; `usize::MAX` for none yet.
    held: [usize; 3],
    /// Three `v³` slabs.
    slabs: [Vec<f64>; 3],
    /// The dense method's two work arrays.
    work: dense::Work,
}

impl Cache {
    fn new(v: usize) -> Self {
        let slab = || vec![0.0; v * v * v];
        Self {
            held: [usize::MAX; 3],
            slabs: [slab(), slab(), slab()],
            work: dense::Work::new(v),
        }
    }

    /// Make sure the slabs of `i`, `j` and `k` are held, and say which of
    /// the three places each is in.
    ///
    /// A slab already held is kept; one that is missing replaces a slab the
    /// triple does not need. With three places and at most three distinct
    /// orbitals wanted there is always such a place.
    fn load(&mut self, factors: &SlabFactors, wanted: [usize; 3]) -> Result<[usize; 3]> {
        let mut places = [0_usize; 3];
        for (slot, &p) in places.iter_mut().zip(&wanted) {
            if let Some(place) = self.held.iter().position(|&h| h == p) {
                *slot = place;
                continue;
            }
            let place = self
                .held
                .iter()
                .position(|h| !wanted.contains(h))
                .ok_or_else(|| QError::Internal {
                    location: "corr/cc/factorized/triples".into(),
                    message: format!(
                        "no place for the slab of orbital {p} among {:?} for the triple \
                         {wanted:?}",
                        self.held
                    ),
                })?;
            factors.build(p, &mut self.slabs[place])?;
            self.held[place] = p;
            *slot = place;
        }
        Ok(places)
    }
}

/// Peak storage a factorised `(T)` evaluation is admitted for, in bytes.
///
/// In doubles, for `o` correlated occupied and `v` virtual orbitals, `N`
/// vectors and `t` threads:
///
/// - kept throughout: `o²v² + o³v`, the factors `N·o·v + N·v(v+1)/2`, per
///   thread three slabs and two work arrays with `v(v+1)/2` to spare
///   (`5v³ + v(v+1)/2`; the spare was a packing buffer until a slab was
///   packed in its own storage, and is still counted), and one number per
///   occupied triple;
/// - while preparing: the transformed factors `N·nmo²`, the two blocks
///   copied out of them `N·(o² + o·v)`, and `t·nbf·nmo` of scratch.
///
/// Rounded up to a mebibyte. The caller's factors and amplitudes are
/// additional.
///
/// # Errors
/// Returns [`QError::InvalidInput`] if the count overflows.
pub fn workspace_bytes(dimensions: Dimensions, threads: usize) -> Result<u64> {
    let (o, v, n) = (
        dimensions.active_occupied as u128,
        dimensions.virtuals as u128,
        dimensions.vectors as u128,
    );
    let (nbf, nmo) = (
        dimensions.basis_functions as u128,
        dimensions.orbitals as u128,
    );
    let t = threads as u128;
    let count = || -> Option<u128> {
        let (o2, v2) = (o.checked_mul(o)?, v.checked_mul(v)?);
        let ov = o.checked_mul(v)?;
        let v3 = v2.checked_mul(v)?;
        let packed = v.checked_mul(v.checked_add(1)?)? / 2;
        let kept = o2
            .checked_mul(v2)?
            .checked_add(o2.checked_mul(ov)?)?
            .checked_add(n.checked_mul(ov.checked_add(packed)?)?)?
            .checked_add(t.checked_mul(v3.checked_mul(5)?.checked_add(packed)?)?)?
            .checked_add(dense::triple_count(o)?)?;
        let preparing = n
            .checked_mul(nmo.checked_mul(nmo)?)?
            .checked_add(n.checked_mul(o2.checked_add(ov)?)?)?
            .checked_add(t.checked_mul(nbf.checked_mul(nmo)?)?)?;
        kept.checked_add(preparing)
    };
    count()
        .and_then(system::mebibytes)
        .ok_or_else(|| dense::invalid("workspace byte count overflow".into()))
}

/// The factors' error measure for the CCSD(T) correlation energy.
///
/// The measure at the CCSD amplitudes, with the Cholesky estimate enlarged
/// for the correction: `(T)` is of fourth order in the integrals where the
/// CCSD energy is of second, so the same relative integral error moves it
/// twice as far in relative terms. A heuristic on a heuristic, labelled as
/// the term it joins is. A fit's per-atom figure is for the correlation
/// energy as a whole and is left as it is.
fn measure_with_triples(mut measured: Factorization, ccsd: f64, correction: f64) -> Factorization {
    if matches!(measured.kind, FactorizationKind::Cholesky { .. }) && ccsd != 0.0 {
        measured.error_estimate *= 1.0 + 2.0 * (correction / ccsd).abs();
    }
    measured
}

/// The `(T)` correction for converged CCSD amplitudes on `reference`, from
/// its three-index factors.
///
/// `ccsd` must be the amplitudes of this same reference and these same
/// factors — [`super::ccsd::run`]'s result — and is checked as the dense
/// method checks it: its CCSD energy is recomputed here.
///
/// # Errors
/// Returns [`QError::Unsupported`] for an open-shell reference, for factors
/// that are linearly dependent by count, for a problem whose
/// [`workspace_bytes`] is above [`super::MAX_WORKSPACE_BYTES`], and for a
/// reference that is not canonical Hartree–Fock — which orbitals converged
/// in the exact Hamiltonian are not, when the mean field is rebuilt from
/// coarse factors; [`QError::InvalidInput`] for everything
/// [`super::ccsd::run`] refuses about the reference and its factors, and
/// for amplitudes that do not match the reference in shape or in energy;
/// [`QError::MemoryExceeded`] when the workspace does not fit the budget;
/// [`QError::Numeric`] for a non-finite result; and [`QError::Cancelled`]
/// on cancellation.
pub fn run(ctx: &Ctx, reference: &Reference<'_>, ccsd: &CcsdResult) -> Result<FactorizedTriples> {
    let ctx = ctx.child("corr/ccsd(t)/factorized");
    ctx.check_cancelled()?;
    let shape = super::shape(reference, Some(ccsd.frozen_core))?;
    let (o, v) = (shape.o, shape.v);
    dense::check_amplitudes(ccsd, o, v)?;
    let bytes = workspace_bytes(
        Dimensions::of(&shape, &reference.factors),
        rayon::current_num_threads(),
    )?;
    super::check_ceiling("(T)", &shape, reference.factors.vectors, bytes)?;
    let _workspace = Reservation::new(&ctx, bytes)?;
    let (sys, factors) = super::prepare_triples(&ctx, reference, shape)?;

    if !sys.is_canonical(CANONICAL_TOLERANCE) {
        return Err(QError::Unsupported {
            what: format!(
                "(T) on a reference that is not canonical Hartree-Fock in the factorised \
                 Hamiltonian: largest |f_ia| is {:.3e} Eh and the largest off-diagonal \
                 occupied or virtual Fock element {:.3e} Eh, against a tolerance of \
                 {CANONICAL_TOLERANCE:e}",
                sys.brillouin, sys.off_diagonal
            ),
            hint: Some(
                "the non-iterative formula assumes a diagonal Fock matrix with no \
                 occupied-virtual block; converge the SCF in the Hamiltonian the factors \
                 describe, tighten the factorisation, or assert the SCF's own canonical \
                 orbital energies as the mean field"
                    .into(),
            ),
        });
    }
    let recomputed = system::correlation_energy(&sys, &ccsd.t1, &ccsd.t2);
    let mismatch = (recomputed - ccsd.correlation).abs();
    if mismatch.is_nan() || mismatch > AMPLITUDE_CONSISTENCY {
        return Err(dense::invalid(format!(
            "the amplitudes give a CCSD correlation energy of {recomputed:.12} Eh on this \
             reference and these factors, not the {:.12} Eh recorded with them; they \
             belong to another calculation",
            ccsd.correlation
        )));
    }

    let mut triples = Vec::new();
    for i in 0..o {
        for j in i..o {
            for k in j..o {
                if i != k {
                    triples.push([i, j, k]);
                }
            }
        }
    }
    let energies = triples
        .par_iter()
        .map_init(
            || Cache::new(v),
            |cache, &triple| -> Result<f64> {
                ctx.check_cancelled()?;
                let [pi, pj, pk] = cache.load(&factors, triple)?;
                let Cache { slabs, work, .. } = cache;
                dense::triple_energy(
                    &sys,
                    &ccsd.t1,
                    &ccsd.t2,
                    triple,
                    [&slabs[pi], &slabs[pj], &slabs[pk]],
                    work,
                )
            },
        )
        .collect::<Result<Vec<f64>>>()?;

    // Serial, in triple order: the one place the parallel work is combined.
    let mut correction = 0.0;
    for (energy, [i, j, k]) in energies.iter().zip(&triples) {
        let orderings = if i == j || j == k { 3.0 } else { 6.0 };
        correction += orderings * energy;
    }
    if !correction.is_finite() {
        return Err(QError::Numeric {
            operation: "ccsd(t)".into(),
            message: "the triples correction is not finite".into(),
        });
    }

    let factorization = measure_with_triples(
        super::measure(reference, &shape, &ccsd.t1, &ccsd.t2),
        ccsd.correlation,
        correction,
    );
    let mut budget = dense::budget_for(correction, ccsd);
    if o > 0 {
        budget.push(factorization.error_term());
    }
    Ok(FactorizedTriples {
        triples: TriplesResult {
            correction,
            ccsd_correlation: ccsd.correlation,
            correlation: ccsd.correlation + correction,
            frozen_core: shape.frozen,
            triples: triples.len(),
            budget,
        },
        factorization,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dimensions(o: usize, v: usize) -> Dimensions {
        Dimensions {
            basis_functions: o + v,
            orbitals: o + v,
            active_occupied: o,
            virtuals: v,
            vectors: 4 * (o + v),
        }
    }

    #[test]
    fn the_workspace_counts_five_cubic_arrays_per_thread_and_no_stored_block() {
        let one = workspace_bytes(dimensions(8, 60), 1).expect("one thread");
        let eight = workspace_bytes(dimensions(8, 60), 8).expect("eight threads");
        assert_eq!(one % (1 << 20), 0);
        let per_thread = (5 * 60_u64.pow(3) + 60 * 61 / 2 + 68 * 68) * 8;
        let extra = 7 * per_thread;
        assert!(eight - one >= extra - (1 << 20) && eight - one <= extra + (1 << 20));
        // One more occupied orbital adds nothing cubic in v: there is no
        // o·v³ term. Everything else held fixed, v = 200.
        let with = |o: usize| {
            workspace_bytes(
                Dimensions {
                    basis_functions: 300,
                    orbitals: 300,
                    active_occupied: o,
                    virtuals: 200,
                    vectors: 1000,
                },
                1,
            )
            .expect("count")
        };
        assert!(
            with(9) - with(8) < 8 * 200_u64.pow(3) / 4,
            "{} -> {}",
            with(8),
            with(9)
        );
        assert_eq!(
            workspace_bytes(dimensions(usize::MAX / 8, usize::MAX / 8), 1)
                .expect_err("overflow")
                .code(),
            "INVALID_INPUT"
        );
    }

    /// A slab from the blocked product, packed and unpacked in its own
    /// storage, against the loop that packed into a buffer beside it.
    #[test]
    fn the_blocked_slab_agrees_with_the_loop_it_replaced() {
        use crate::cc::tensor::reference::{KERNEL_AGREEMENT, draw, gap, noise};
        let mut next = noise(13);
        for (o, v, vectors) in [(1, 1, 1), (2, 3, 5), (3, 6, 17), (2, 9, 4)] {
            let pairs = v * (v + 1) / 2;
            let factors = SlabFactors {
                v,
                vectors,
                ov: draw(&mut next, o * v * vectors),
                vv: draw(&mut next, vectors * pairs),
            };
            for p in 0..o {
                // Whatever the slab held before must not survive.
                let mut blocked = vec![f64::NAN; v * v * v];
                factors.build(p, &mut blocked).expect("blocked");
                let mut former = vec![f64::NAN; v * v * v];
                let weights = &factors.ov[p * v * vectors..(p + 1) * v * vectors];
                reference::build(v, vectors, weights, &factors.vv, &mut former);
                let gap = gap(&blocked, &former);
                assert!(gap <= KERNEL_AGREEMENT, "o={o} v={v} p={p}: {gap:e}");
                // (pa|bd) = (pa|db), to the bit: one number written twice.
                for a in 0..v {
                    for b in 0..v {
                        for d in 0..v {
                            assert_eq!(
                                blocked[(a * v + b) * v + d].to_bits(),
                                blocked[(a * v + d) * v + b].to_bits()
                            );
                        }
                    }
                }
            }
        }
    }

    /// The cache holds what a triple needs whatever it held before, and
    /// rebuilds only what is missing.
    #[test]
    fn the_cache_places_each_wanted_slab_and_keeps_the_ones_it_has() {
        let (o, v, vectors) = (5, 2, 3);
        let nmo = o + v;
        let ov: Vec<f64> = (0..vectors * o * v)
            .map(|n| (0.3 + n as f64).sin())
            .collect();
        let three: Vec<f64> = (0..vectors * nmo * nmo)
            .map(|n| (1.1 + 0.7 * n as f64).cos())
            .collect();
        let factors = SlabFactors::new(o, v, vectors, &ov, &three, nmo, o);
        let mut cache = Cache::new(v);
        for wanted in [
            [0, 1, 2],
            [0, 1, 3],
            [0, 0, 4],
            [1, 4, 4],
            [2, 3, 4],
            [4, 4, 0],
        ] {
            let before = cache.held;
            let places = cache.load(&factors, wanted).expect("placed");
            for (&p, &place) in wanted.iter().zip(&places) {
                assert_eq!(cache.held[place], p, "{wanted:?}");
                // The slab is the one a fresh build gives: (pa|bd) from the
                // factors, summed over the vectors by hand.
                for a in 0..v {
                    for b in 0..v {
                        for d in 0..v {
                            let mut want = 0.0;
                            for q in 0..vectors {
                                let (hi, lo) = (b.max(d), b.min(d));
                                want += ov[(q * o + p) * v + a]
                                    * three[q * nmo * nmo + (o + hi) * nmo + o + lo];
                            }
                            let got = cache.slabs[place][(a * v + b) * v + d];
                            assert!((got - want).abs() < 1e-14, "{wanted:?} p={p}");
                        }
                    }
                }
            }
            for (place, &p) in before.iter().enumerate() {
                if wanted.contains(&p) {
                    assert_eq!(cache.held[place], p, "a held slab was moved");
                }
            }
        }
    }
}
