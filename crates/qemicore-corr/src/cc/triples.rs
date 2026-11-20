//! The perturbative triples correction `(T)`, closed shell.
//!
//! CCSD leaves out connected triple excitations. `(T)` estimates what they
//! would contribute without solving for them: the leading triples amplitudes
//! are built once from the converged doubles, and their energy is evaluated
//! with one more term, from the converged singles, that is formally of higher
//! order and in practice is what makes the estimate reliable (Raghavachari,
//! Trucks, Pople and Head-Gordon). The sum CCSD + `(T)` is CCSD(T).
//!
//! # The expression
//!
//! For canonical closed-shell orbitals, in chemists' notation (the
//! spin-adapted form of Rendell, Lee and Komornicki):
//!
//! ```text
//! W_ijk^abc = P [ Σ_d (ia|bd) t_kj^cd − Σ_l (ia|jl) t_lk^bc ]
//! V_ijk^abc = W_ijk^abc + (ia|jb) t_k^c + (ia|kc) t_j^b + (jb|kc) t_i^a
//! Z_ijk^abc = 4 W^abc + W^bca + W^cab − 2 (W^cba + W^acb + W^bac)
//! E_(T)     = Σ_ijk Σ_abc  Z_ijk^abc V_ijk^abc / (3 D_ijk^abc)
//! D_ijk^abc = ε_i + ε_j + ε_k − ε_a − ε_b − ε_c
//! ```
//!
//! where `P` sums the six simultaneous permutations of the pairs `(ia)`,
//! `(jb)`, `(kc)`. `Z` is `W` projected onto the combination of its six
//! virtual-index permutations that the spin summation leaves; written this
//! way the summand is symmetric under those same simultaneous permutations,
//! which is what allows the restriction below.
//!
//! # How it is evaluated
//!
//! The summand's symmetry means only `i ≤ j ≤ k` need be visited, each
//! weighted by its number of distinct orderings. A triple with `i = j = k`
//! is identically zero — a spatial orbital holds two electrons, not three —
//! and is skipped, so a two-electron system gets exactly `0.0`. For each
//! triple, `W` is built in a `v³` work array and contracted at once; no
//! `o³v³` quantity is ever stored. The cost is the `Σ_d` term: `v⁴` per
//! permutation per triple, `o³v⁴` in all. It is one matrix product,
//! `(pa|bd)` as `v² × v` times one occupied pair's amplitudes as `v × v`,
//! and goes to the tensor crate's blocked kernel
//! ([`qemicore_tensor::gemm`]) in the order every coupled-cluster product
//! uses. The `Σ_l` term has only `o` terms per element and stays the loop it
//! was: a product that short is all packing.
//!
//! # Determinism
//!
//! One task per occupied triple, each a serial computation that writes one
//! number into an indexed list; the list is then summed serially in triple
//! order. The kernel runs on the task's own thread and every
//! element of its product is one chain over `d` ascending. The result is
//! bitwise independent of the thread count.
//!
//! # What it refuses
//!
//! The closed formula assumes the Fock matrix is diagonal in the occupied
//! and in the virtual block and zero between them. A reference that is not
//! canonical Hartree–Fock within [`CANONICAL_TOLERANCE`] is refused rather
//! than evaluated with terms missing; so are amplitudes whose CCSD energy,
//! recomputed here, is not the one they came with.

use qemicore_common::ctx::Ctx;
use qemicore_common::schema::error_term::{Budget, ConfidenceBasis, ErrorTerm, TermKind};
use qemicore_common::{QError, Result};
use qemicore_tensor::gemm::{self, MatMut, MatRef, Mode, Op};
use qemicore_tensor::workspace::Reservation;
use rayon::prelude::*;

use super::ccsd::CcsdResult;
use super::system::{self, System};
use super::tensor::ORDER;
use super::{CANONICAL_TOLERANCE, Reference};

/// Largest difference, in Hartree, between the CCSD correlation energy
/// recomputed from the supplied amplitudes and the one recorded with them.
///
/// The recomputation is the same deterministic sum CCSD performed, so
/// amplitudes that belong to the reference agree to the last bit; this only
/// has to be loose enough for amplitudes that were written out and read
/// back.
pub const AMPLITUDE_CONSISTENCY: f64 = 1e-10;

/// Fraction of the triples correction budgeted as CCSD(T)'s method error.
///
/// A heuristic, labelled as one on the term. What remains beyond `(T)` —
/// the difference to full triples, and connected quadruples — is for
/// single-reference molecules near equilibrium around a tenth of the
/// correction itself; a fifth covers that with margin and is not a bound.
pub const METHOD_ERROR_FRACTION: f64 = 0.2;

/// What a `(T)` evaluation produced.
#[derive(Debug, Clone)]
pub struct TriplesResult {
    /// The `(T)` energy correction, in Hartree.
    pub correction: f64,
    /// The CCSD correlation energy the amplitudes carry.
    pub ccsd_correlation: f64,
    /// CCSD(T) correlation energy: `ccsd_correlation + correction`.
    pub correlation: f64,
    /// Occupied orbitals excluded from the correlation treatment, taken from
    /// the CCSD calculation.
    pub frozen_core: usize,
    /// Occupied triples `i ≤ j ≤ k` evaluated; those with `i = j = k` vanish
    /// identically and are not counted.
    pub triples: usize,
    /// Error budget contribution for the CCSD(T) energy.
    pub budget: Budget,
}

pub(super) fn invalid(message: String) -> QError {
    QError::InvalidInput {
        field: "corr.ccsd_t".into(),
        message,
    }
}

/// Number of occupied triples `i ≤ j ≤ k` that are not `i = j = k`.
pub(super) fn triple_count(o: u128) -> Option<u128> {
    // C(o + 2, 3) multisets of size three, less the `o` with all equal.
    let multisets = o.checked_mul(o + 1)?.checked_mul(o + 2)? / 6;
    multisets.checked_sub(o)
}

/// Peak storage a `(T)` evaluation is admitted for, in bytes.
///
/// For `o` correlated occupied and `v` virtual orbitals, in doubles: the
/// integral blocks it reads, `o²v² + o³v + ov³`; the `(o+v)⁴` array they are
/// sorted from; two `v³` work arrays per thread; and one number per occupied
/// triple. Rounded up to a mebibyte. The caller's atomic-orbital integrals
/// and amplitudes are additional, and the integral transformation admits its
/// own intermediates on top.
///
/// # Errors
/// Returns [`QError::InvalidInput`] if the count overflows.
pub fn workspace_bytes(active_occupied: usize, virtuals: usize, threads: usize) -> Result<u64> {
    let (o, v, t) = (active_occupied as u128, virtuals as u128, threads as u128);
    let count = || -> Option<u128> {
        let (o2, v2) = (o.checked_mul(o)?, v.checked_mul(v)?);
        let v3 = v2.checked_mul(v)?;
        let n = o.checked_add(v)?;
        let n4 = n.checked_mul(n)?.checked_mul(n)?.checked_mul(n)?;
        o2.checked_mul(v2)?
            .checked_add(o2.checked_mul(o)?.checked_mul(v)?)?
            .checked_add(o.checked_mul(v3)?)?
            .checked_add(n4)?
            .checked_add(t.checked_mul(2)?.checked_mul(v3)?)?
            .checked_add(triple_count(o)?)
    };
    count()
        .and_then(system::mebibytes)
        .ok_or_else(|| invalid("workspace byte count overflow".into()))
}

/// The amplitudes have the reference's shape and are finite.
pub(super) fn check_amplitudes(ccsd: &CcsdResult, o: usize, v: usize) -> Result<()> {
    if ccsd.active_occupied != o
        || ccsd.virtuals != v
        || ccsd.t1.len() != o * v
        || ccsd.t2.len() != o * o * v * v
    {
        return Err(invalid(format!(
            "the CCSD amplitudes are for {} correlated occupied and {} virtual orbitals \
             ({} singles, {} doubles); the reference has {o} and {v}",
            ccsd.active_occupied,
            ccsd.virtuals,
            ccsd.t1.len(),
            ccsd.t2.len()
        )));
    }
    if !(ccsd.correlation.is_finite() && ccsd.t1.iter().chain(&ccsd.t2).all(|t| t.is_finite())) {
        return Err(invalid(
            "the CCSD amplitudes or their energy are not finite".into(),
        ));
    }
    Ok(())
}

/// The `(T)` correction for converged CCSD amplitudes on `reference`.
///
/// `ccsd` must be the result of [`super::ccsd::run`] on this same reference;
/// its frozen-core count is used, and its amplitudes are checked against the
/// reference before anything is computed from them.
///
/// # Errors
/// Returns [`QError::Unsupported`] for an open-shell reference, one above
/// [`super::MAX_ACTIVE_ORBITALS`], or one that is not canonical
/// Hartree–Fock; [`QError::InvalidInput`] for amplitudes that do not match
/// the reference in shape or in energy; [`QError::MemoryExceeded`] when
/// [`workspace_bytes`] does not fit the budget; [`QError::Numeric`] for a
/// non-finite result; and [`QError::Cancelled`] on cancellation.
pub fn run(ctx: &Ctx, reference: &Reference<'_>, ccsd: &CcsdResult) -> Result<TriplesResult> {
    let ctx = ctx.child("corr/ccsd(t)");
    ctx.check_cancelled()?;
    let shape = system::shape(reference, Some(ccsd.frozen_core))?;
    let (o, v) = (shape.o, shape.v);
    check_amplitudes(ccsd, o, v)?;
    let threads = rayon::current_num_threads();
    let _workspace = Reservation::new(&ctx, workspace_bytes(o, v, threads)?)?;
    let sys = system::prepare(&ctx, reference, shape, false)?;

    if !sys.is_canonical(CANONICAL_TOLERANCE) {
        return Err(QError::Unsupported {
            what: format!(
                "(T) on a reference that is not canonical Hartree-Fock: largest |f_ia| is \
                 {:.3e} Eh and the largest off-diagonal occupied or virtual Fock element \
                 {:.3e} Eh, against a tolerance of {CANONICAL_TOLERANCE:e}",
                sys.brillouin, sys.off_diagonal
            ),
            hint: Some(
                "the non-iterative formula assumes a diagonal Fock matrix with no \
                 occupied-virtual block; semicanonicalise the orbitals, or converge the \
                 SCF in the exact Hamiltonian the integrals describe"
                    .into(),
            ),
        });
    }
    let recomputed = system::correlation_energy(&sys, &ccsd.t1, &ccsd.t2);
    let mismatch = (recomputed - ccsd.correlation).abs();
    if mismatch.is_nan() || mismatch > AMPLITUDE_CONSISTENCY {
        return Err(invalid(format!(
            "the amplitudes give a CCSD correlation energy of {recomputed:.12} Eh on this \
             reference, not the {:.12} Eh recorded with them; they belong to another \
             calculation",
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
    let v3 = v * v * v;
    let slab = |p: usize| &sys.ovvv.data()[p * v3..(p + 1) * v3];
    let energies = triples
        .par_iter()
        .map_init(
            || Work::new(v),
            |work, &[i, j, k]| -> Result<f64> {
                ctx.check_cancelled()?;
                triple_energy(
                    &sys,
                    &ccsd.t1,
                    &ccsd.t2,
                    [i, j, k],
                    [slab(i), slab(j), slab(k)],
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

    Ok(TriplesResult {
        correction,
        ccsd_correlation: ccsd.correlation,
        correlation: ccsd.correlation + correction,
        frozen_core: shape.frozen,
        triples: triples.len(),
        budget: budget_for(correction, ccsd),
    })
}

/// The CCSD(T) budget: a heuristic method term scaled by the correction,
/// and the convergence term of the CCSD amplitudes it was built from.
pub(super) fn budget_for(correction: f64, ccsd: &CcsdResult) -> Budget {
    let mut budget = Budget::new();
    budget.push(ErrorTerm {
        kind: TermKind::Method,
        minus: METHOD_ERROR_FRACTION * correction.abs(),
        plus: METHOD_ERROR_FRACTION * correction.abs(),
        basis: ConfidenceBasis::Heuristic,
        coverage: None,
        calibration: None,
        source: Some(format!(
            "CCSD(T) omits the rest of the triples and connected quadruples; \
             {METHOD_ERROR_FRACTION} of the (T) correction, uncalibrated"
        )),
    });
    for term in &ccsd.budget.terms {
        if term.kind == TermKind::Numeric {
            budget.push(term.clone());
        }
    }
    budget
}

/// One thread's scratch space: two `v³` arrays.
pub(super) struct Work {
    /// One permutation's contribution, layout `[x, y, z]`.
    x: Vec<f64>,
    /// `W_ijk^abc` for the current triple, layout `[a, b, c]`.
    w: Vec<f64>,
}

impl Work {
    /// Scratch for `v` virtual orbitals.
    pub(super) fn new(v: usize) -> Self {
        Self {
            x: vec![0.0; v * v * v],
            w: vec![0.0; v * v * v],
        }
    }
}

/// One of the six terms of `W`, for the occupied orbitals in the order
/// `[p, q, r]`:
///
/// ```text
/// x[a, b, c] = Σ_d (pa|bd) t_rq^cd − Σ_l (pa|ql) t_lr^bc
/// ```
///
/// `integrals` is `(pa|bd)` for this `p`, layout `[a, b, d]`: one occupied
/// orbital's slab of the `(ia|bc)` block, wherever the caller keeps it. The
/// first sum is the product of that slab, `[(a, b)][d]`, with the transpose
/// of the amplitudes `[c][d]`.
fn connected(
    sys: &System,
    t2: &[f64],
    [p, q, r]: [usize; 3],
    integrals: &[f64],
    x: &mut [f64],
) -> Result<()> {
    let (o, v) = (sys.shape.o, sys.shape.v);
    let v2 = v * v;
    let amplitudes = &t2[(r * o + q) * v2..(r * o + q + 1) * v2];
    #[cfg(test)]
    {
        if super::tensor::reference::active() {
            reference::particle(v, integrals, amplitudes, x);
            hole(sys, t2, [p, q, r], x);
            return Ok(());
        }
    }
    particle(v, integrals, amplitudes, x)?;
    hole(sys, t2, [p, q, r], x);
    Ok(())
}

/// `x[a, b, c] = Σ_d (pa|bd) t^cd` for `integrals` as `[a, b, d]` and one
/// occupied pair's `amplitudes` as `[c, d]`: one blocked product.
pub(super) fn particle(
    v: usize,
    integrals: &[f64],
    amplitudes: &[f64],
    x: &mut [f64],
) -> Result<()> {
    gemm::gemm(
        ORDER,
        Mode::Overwrite,
        Op::N,
        MatRef::new(integrals, v * v, v, v)?,
        Op::T,
        MatRef::new(amplitudes, v, v, v)?,
        MatMut::new(x, v * v, v, v)?,
    )
}

/// `x[a, b, c] −= Σ_l (pa|ql) t_lr^bc`, `l` ascending for each element.
fn hole(sys: &System, t2: &[f64], [p, q, r]: [usize; 3], x: &mut [f64]) {
    let (o, v) = (sys.shape.o, sys.shape.v);
    let v2 = v * v;
    for (a, out) in x.chunks_mut(v2).enumerate() {
        for l in 0..o {
            let g = sys.ovoo.at4(p, a, q, l);
            let amplitudes = &t2[(l * o + r) * v2..(l * o + r + 1) * v2];
            for (slot, t) in out.iter_mut().zip(amplitudes) {
                *slot -= g * t;
            }
        }
    }
}

/// The particle term as it was before it moved onto the blocked product.
#[cfg(test)]
pub(in crate::cc) mod reference {
    /// `x[a, b, c] = Σ_d (pa|bd) t^cd`, one dot product per element with a
    /// separate multiply and add: the kernel `(T)` used until 2026-11.
    pub(in crate::cc) fn particle(v: usize, integrals: &[f64], amplitudes: &[f64], x: &mut [f64]) {
        for (ab, out) in x.chunks_mut(v).enumerate() {
            let row = &integrals[ab * v..(ab + 1) * v];
            for (c, slot) in out.iter_mut().enumerate() {
                let mut acc = 0.0;
                for (g, t) in row.iter().zip(&amplitudes[c * v..(c + 1) * v]) {
                    acc += g * t;
                }
                *slot = acc;
            }
        }
    }
}

/// `Σ_abc Z_ijk^abc V_ijk^abc / (3 D_ijk^abc)` for one occupied triple.
///
/// `slabs` are the `(pa|bd)` integrals of `p = i`, `j` and `k` in that
/// order, each `[a, b, d]`; the `(ia|bc)` block of `sys` is not read.
///
/// # Errors
/// Returns [`QError::Numeric`] if a slab or the work arrays are not `v³`.
pub(super) fn triple_energy(
    sys: &System,
    t1: &[f64],
    t2: &[f64],
    [i, j, k]: [usize; 3],
    slabs: [&[f64]; 3],
    work: &mut Work,
) -> Result<f64> {
    let v = sys.shape.v;
    let v2 = v * v;
    // The six simultaneous permutations of (ia), (jb), (kc). Each entry is
    // the occupied order handed to `connected` and, for its result
    // `x[x0, x1, x2]`, the strides of `a`, `b`, `c` in that array — so the
    // second entry reads `x[a, c, b]`, the third `x[b, a, c]`, and so on.
    let permutations = [
        ([i, j, k], slabs[0], [v2, v, 1]),
        ([i, k, j], slabs[0], [v2, 1, v]),
        ([j, i, k], slabs[1], [v, v2, 1]),
        ([j, k, i], slabs[1], [1, v2, v]),
        ([k, i, j], slabs[2], [v, 1, v2]),
        ([k, j, i], slabs[2], [1, v, v2]),
    ];
    work.w.fill(0.0);
    for (occupied, integrals, [sa, sb, sc]) in permutations {
        connected(sys, t2, occupied, integrals, &mut work.x)?;
        for a in 0..v {
            for b in 0..v {
                let base = a * sa + b * sb;
                for (c, slot) in work.w[(a * v + b) * v..(a * v + b + 1) * v]
                    .iter_mut()
                    .enumerate()
                {
                    *slot += work.x[base + c * sc];
                }
            }
        }
    }

    let w = |a: usize, b: usize, c: usize| work.w[(a * v + b) * v + c];
    let occupied_energy = sys.eo[i] + sys.eo[j] + sys.eo[k];
    let mut energy = 0.0;
    for a in 0..v {
        for b in 0..v {
            for c in 0..v {
                let z = 4.0 * w(a, b, c) + w(b, c, a) + w(c, a, b)
                    - 2.0 * (w(c, b, a) + w(a, c, b) + w(b, a, c));
                let disconnected = sys.ovov.at4(i, a, j, b) * t1[k * v + c]
                    + sys.ovov.at4(i, a, k, c) * t1[j * v + b]
                    + sys.ovov.at4(j, b, k, c) * t1[i * v + a];
                let denominator = occupied_energy - sys.ev[a] - sys.ev[b] - sys.ev[c];
                energy += z * (w(a, b, c) + disconnected) / denominator;
            }
        }
    }
    Ok(energy / 3.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn triples_are_counted_without_the_all_equal_ones() {
        for o in 0..8_usize {
            let mut listed = 0;
            for i in 0..o {
                for j in i..o {
                    for k in j..o {
                        listed += u128::from(i != k);
                    }
                }
            }
            assert_eq!(triple_count(o as u128), Some(listed), "o={o}");
        }
    }

    /// The particle term against the dot-product loop it replaced, for the
    /// integrals of one occupied orbital and the amplitudes of one pair.
    #[test]
    fn the_blocked_particle_term_agrees_with_the_loop_it_replaced() {
        use crate::cc::tensor::reference::{KERNEL_AGREEMENT, draw, gap, noise};
        let mut next = noise(3);
        for v in [1, 2, 5, 9, 14] {
            let integrals = draw(&mut next, v * v * v);
            let amplitudes = draw(&mut next, v * v);
            let mut blocked = vec![f64::NAN; v * v * v];
            let mut former = vec![f64::NAN; v * v * v];
            particle(v, &integrals, &amplitudes, &mut blocked).expect("blocked");
            reference::particle(v, &integrals, &amplitudes, &mut former);
            let gap = gap(&blocked, &former);
            assert!(gap <= KERNEL_AGREEMENT, "v={v}: {gap:e}");
            // The element the formula names, written out.
            let (a, b, c) = (v - 1, 0, v / 2);
            let mut want = 0.0;
            for d in 0..v {
                want += integrals[(a * v + b) * v + d] * amplitudes[c * v + d];
            }
            assert!((blocked[(a * v + b) * v + c] - want).abs() < 1e-13);
        }
    }

    #[test]
    fn the_workspace_counts_two_work_arrays_per_thread() {
        let one = workspace_bytes(5, 40, 1).expect("one thread");
        let eight = workspace_bytes(5, 40, 8).expect("eight threads");
        assert_eq!(one % (1 << 20), 0);
        // Seven more threads, two v³ arrays of doubles each, to the mebibyte.
        let extra = 7 * 2 * 40_u64.pow(3) * 8;
        assert!(eight - one >= extra - (1 << 20) && eight - one <= extra + (1 << 20));
        assert_eq!(
            workspace_bytes(usize::MAX, usize::MAX, 1)
                .expect_err("overflow")
                .code(),
            "INVALID_INPUT"
        );
    }
}
