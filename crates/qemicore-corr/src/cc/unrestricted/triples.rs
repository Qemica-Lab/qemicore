//! The perturbative triples correction `(T)` on an unrestricted reference.
//!
//! As for the closed shell, `(T)` estimates what connected triple
//! excitations would contribute without solving for them (Raghavachari,
//! Trucks, Pople and Head-Gordon). The sum UCCSD + `(T)` is UCCSD(T).
//!
//! # The expression
//!
//! Over spin orbitals, for canonical orbitals with a vanishing
//! occupied–virtual Fock block, with antisymmetrised integrals and
//! `D_ijk^abc = ε_i + ε_j + ε_k − ε_a − ε_b − ε_c`:
//!
//! ```text
//! W_ijk^abc = P(i/jk) P(a/bc) [ Σ_e t_jk^ae ⟨ei‖bc⟩ − Σ_m t_im^bc ⟨ma‖jk⟩ ]
//! V_ijk^abc = P(i/jk) P(a/bc) t_i^a ⟨jk‖bc⟩
//! E_(T)     = (1/36) Σ_ijk Σ_abc W_ijk^abc (W_ijk^abc + V_ijk^abc) / D_ijk^abc
//! ```
//!
//! where `P(i/jk) f(ijk) = f(ijk) − f(jik) − f(kji)`: nine terms for each of
//! `W` and `V`. This is the expression the closed-shell implementation is
//! tested against in `tests/cc_triples_spin_orbital.rs`; here it is the
//! implementation.
//!
//! # The four spin cases
//!
//! `W` is antisymmetric in its occupied and in its virtual indices, so the
//! sum over spin orbitals reduces to occupied triples in one order of spin —
//! ααα, ααβ, αββ and βββ, with `i < j` or `j < k` wherever two indices share
//! a spin — and, for each, virtual triples `a b c` carrying the same spins in
//! the same positions. The virtual sum is taken over every value of each
//! index and divided by the number of orderings of the like-spin ones: six
//! for ααα and βββ, two for the mixed cases.
//!
//! No spin case is derived separately. For each of the nine terms the spins
//! of its summed index and of the amplitude and integral blocks it reads
//! follow from the spins of the triple, and a term whose blocks do not
//! conserve `S_z` is skipped — eight of the nine survive in a mixed case.
//!
//! # How it is evaluated
//!
//! For each occupied triple, `W` and `V` are built in `v³` work arrays and
//! contracted at once; no `o³v³` quantity is stored. The cost is the `Σ_e`
//! term: `v⁴` per surviving term per triple, over
//! `C(o_α + o_β, 3)` triples — for equal α and β counts eight times the
//! closed-shell method's triples at one and a half times the terms each.
//!
//! # Determinism
//!
//! One task per occupied triple, each a serial computation that writes one
//! number into an indexed list; the list is then summed serially in triple
//! order into the four spin-case parts, and those are added in their order.
//! The result is bitwise independent of the thread count.
//!
//! # What it refuses
//!
//! The formula assumes that both Fock matrices are diagonal in their
//! occupied and virtual blocks and vanish between them. A reference that is
//! not canonical UHF within [`CANONICAL_TOLERANCE`] is refused rather than
//! evaluated with terms missing: that includes ROHF orbitals, whose
//! occupied–virtual Fock block does not vanish and for which the correction
//! needs semicanonical orbitals and a further term in that block (Watts,
//! Gauss and Bartlett): [`run_semicanonical`] is that, on orbitals from
//! [`super::semicanonical`], and [`run`] stays the canonical formula. So are
//! amplitudes whose UCCSD energy, recomputed here, is not the one they came
//! with.

use qemicore_common::ctx::Ctx;
use qemicore_common::schema::error_term::{Budget, ConfidenceBasis, ErrorTerm, TermKind};
use qemicore_common::{QError, Result};
use qemicore_tensor::gemm::{self, MatMut, MatRef, Mode, Op};
use qemicore_tensor::workspace::Reservation;
use rayon::prelude::*;

use super::Reference;
use super::blocks::{ALPHA, BETA, Blocked, Spaces, completed, key_of};
use super::ccsd::{UccsdResult, six_blocks, transformed_elements};
use super::factorized::slabs::{Cache, SlabFactors};
use super::system::{self, System};
use crate::cc::CANONICAL_TOLERANCE;
use crate::cc::system::mebibytes;
use crate::cc::tensor::{ORDER, Tensor};
use crate::cc::triples::{AMPLITUDE_CONSISTENCY, METHOD_ERROR_FRACTION};

/// The spins of the four cases, in the order results report them: ααα, ααβ,
/// αββ, βββ.
pub const SPIN_CASES: [[usize; 3]; 4] = [
    [ALPHA, ALPHA, ALPHA],
    [ALPHA, ALPHA, BETA],
    [ALPHA, BETA, BETA],
    [BETA, BETA, BETA],
];

/// What an unrestricted `(T)` evaluation produced.
#[derive(Debug, Clone)]
pub struct UtriplesResult {
    /// The `(T)` energy correction, in Hartree.
    pub correction: f64,
    /// Its parts by spin case, in the order of [`SPIN_CASES`]: ααα, ααβ,
    /// αββ, βββ. They sum to [`Self::correction`].
    pub by_spin_case: [f64; 4],
    /// The UCCSD correlation energy the amplitudes carry.
    pub ccsd_correlation: f64,
    /// UCCSD(T) correlation energy: `ccsd_correlation + correction`.
    pub correlation: f64,
    /// Occupied orbitals of each spin excluded from the correlation
    /// treatment, taken from the UCCSD calculation.
    pub frozen_core: usize,
    /// Occupied triples evaluated per spin case, in the order of
    /// [`SPIN_CASES`].
    pub triples: [usize; 4],
    /// Error budget contribution for the UCCSD(T) energy.
    pub budget: Budget,
}

fn invalid(message: String) -> QError {
    QError::InvalidInput {
        field: "corr.uccsd_t".into(),
        message,
    }
}

/// `C(n, k)` for `k ≤ 3`.
fn choose(n: u128, k: usize) -> Option<u128> {
    match k {
        0 => Some(1),
        1 => Some(n),
        2 => Some(n.checked_mul(n.saturating_sub(1))? / 2),
        _ => Some(
            n.checked_mul(n.saturating_sub(1))?
                .checked_mul(n.saturating_sub(2))?
                / 6,
        ),
    }
}

/// Occupied triples of the spin case `spins`: unordered within a spin.
fn triple_count(occupied: [u128; 2], spins: [usize; 3]) -> Option<u128> {
    let betas = spins.iter().filter(|spin| **spin == BETA).count();
    choose(occupied[ALPHA], 3 - betas)?.checked_mul(choose(occupied[BETA], betas)?)
}

/// Occupied triples of all four spin cases.
pub(super) fn triple_total(occupied: [u128; 2]) -> Option<u128> {
    let mut triples = 0_u128;
    for spins in SPIN_CASES {
        triples = triples.checked_add(triple_count(occupied, spins)?)?;
    }
    Some(triples)
}

/// Peak storage an unrestricted `(T)` evaluation is admitted for, in bytes.
///
/// For the correlated occupied and virtual counts per spin, in doubles: all
/// six spin blocks of the integrals it reads — `⟨oo‖vv⟩`, `⟨oo‖ov⟩`,
/// `⟨ov‖vv⟩` — and of the doubles amplitudes; the three `n⁴`
/// molecular-orbital arrays the integrals are sorted from; three `v³` work
/// arrays per thread, `v` the larger virtual count; and one number per
/// occupied triple. Rounded up to a mebibyte. The caller's atomic-orbital
/// integrals and amplitudes are additional, and the integral transformation
/// admits its own intermediates on top.
///
/// # Errors
/// Returns [`QError::InvalidInput`] if the count overflows.
pub fn workspace_bytes(
    active_occupied: [usize; 2],
    virtuals: [usize; 2],
    threads: usize,
) -> Result<u64> {
    let o = active_occupied.map(|n| n as u128);
    let v = virtuals.map(|n| n as u128);
    let t = threads as u128;
    let count = || -> Option<u128> {
        let largest = v[ALPHA].max(v[BETA]);
        let v3 = largest.checked_mul(largest)?.checked_mul(largest)?;
        let mut triples = 0_u128;
        for spins in SPIN_CASES {
            triples = triples.checked_add(triple_count(o, spins)?)?;
        }
        six_blocks(o, v, *b"oovv")?
            .checked_mul(2)?
            .checked_add(six_blocks(o, v, *b"ooov")?)?
            .checked_add(six_blocks(o, v, *b"ovvv")?)?
            .checked_add(transformed_elements(o, v)?)?
            .checked_add(t.checked_mul(3)?.checked_mul(v3)?)?
            .checked_add(triples)
    };
    count()
        .and_then(mebibytes)
        .ok_or_else(|| invalid("workspace byte count overflow".into()))
}

/// The amplitudes have the reference's shape and are finite.
pub(super) fn check_amplitudes(ccsd: &UccsdResult, spaces: &Spaces) -> Result<()> {
    let singles = |spin: usize| spaces.o[spin] * spaces.v[spin];
    let shaped = ccsd.active_occupied == spaces.o
        && ccsd.virtuals == spaces.v
        && [ALPHA, BETA].iter().all(|&spin| {
            ccsd.t1[spin].len() == singles(spin)
                && ccsd.t2_same_spin[spin].len() == singles(spin) * singles(spin)
        })
        && ccsd.t2_opposite_spin.len() == singles(ALPHA) * singles(BETA);
    if !shaped {
        return Err(invalid(format!(
            "the UCCSD amplitudes are for {:?} correlated occupied and {:?} virtual orbitals \
             (alpha, beta), with {} + {} singles and {} + {} + {} doubles; the reference has \
             {:?} and {:?}",
            ccsd.active_occupied,
            ccsd.virtuals,
            ccsd.t1[ALPHA].len(),
            ccsd.t1[BETA].len(),
            ccsd.t2_same_spin[ALPHA].len(),
            ccsd.t2_same_spin[BETA].len(),
            ccsd.t2_opposite_spin.len(),
            spaces.o,
            spaces.v
        )));
    }
    let finite = ccsd.correlation.is_finite()
        && ccsd
            .t1
            .iter()
            .chain(&ccsd.t2_same_spin)
            .flatten()
            .chain(&ccsd.t2_opposite_spin)
            .all(|t| t.is_finite());
    if !finite {
        return Err(invalid(
            "the UCCSD amplitudes or their energy are not finite".into(),
        ));
    }
    Ok(())
}

/// The `(T)` correction for converged UCCSD amplitudes on `reference`.
///
/// `ccsd` must be the result of [`super::ccsd::run`] on this same reference;
/// its frozen-core count is used, and its amplitudes are checked against the
/// reference before anything is computed from them.
///
/// # Errors
/// Returns [`QError::Unsupported`] for a reference above
/// [`super::MAX_ACTIVE_ORBITALS`] or one that is not canonical UHF — ROHF
/// orbitals included; [`QError::InvalidInput`] for amplitudes that do not
/// match the reference in shape or in energy, and for everything
/// [`super::ccsd::run`] refuses about the reference;
/// [`QError::MemoryExceeded`] when [`workspace_bytes`] does not fit the
/// budget; [`QError::Numeric`] for a non-finite result; and
/// [`QError::Cancelled`] on cancellation.
pub fn run(ctx: &Ctx, reference: &Reference<'_>, ccsd: &UccsdResult) -> Result<UtriplesResult> {
    let ctx = ctx.child("corr/uccsd(t)");
    ctx.check_cancelled()?;
    let shape = system::shape(reference, Some(ccsd.frozen_core))?;
    let spaces = shape.spaces;
    check_amplitudes(ccsd, &spaces)?;
    let threads = rayon::current_num_threads();
    let _workspace = Reservation::new(&ctx, workspace_bytes(spaces.o, spaces.v, threads)?)?;
    let sys = system::prepare(&ctx, reference, shape, false)?;

    if !sys.is_canonical(CANONICAL_TOLERANCE) {
        return Err(QError::Unsupported {
            what: format!(
                "(T) on a reference that is not canonical unrestricted Hartree-Fock: largest \
                 |f_ia| is {:.3e} Eh and the largest off-diagonal occupied or virtual Fock \
                 element {:.3e} Eh, against a tolerance of {CANONICAL_TOLERANCE:e}",
                sys.brillouin, sys.off_diagonal
            ),
            hint: Some(
                "the non-iterative formula assumes diagonal alpha and beta Fock matrices with \
                 no occupied-virtual block; ROHF orbitals do not have that: semicanonicalise \
                 them (cc::unrestricted::semicanonical) and use run_semicanonical, use a UHF \
                 reference, or converge the SCF in the exact Hamiltonian the integrals \
                 describe"
                    .into(),
            ),
        });
    }
    let recomputed = system::correlation_energy(&sys, ccsd.amplitudes());
    let mismatch = (recomputed - ccsd.correlation).abs();
    if mismatch.is_nan() || mismatch > AMPLITUDE_CONSISTENCY {
        return Err(invalid(format!(
            "the amplitudes give a UCCSD correlation energy of {recomputed:.12} Eh on this \
             reference, not the {:.12} Eh recorded with them; they belong to another \
             calculation",
            ccsd.correlation
        )));
    }

    let evaluated = evaluate(&ctx, &sys, ccsd, Particle::Stored, false)?;
    Ok(evaluated.into_result(ccsd, shape.frozen))
}

/// The refusal of orbitals that are not semicanonical: an occupied or
/// virtual Fock block of either spin with off-diagonal elements above
/// [`CANONICAL_TOLERANCE`].
pub(super) fn not_semicanonical(sys: &System) -> QError {
    QError::Unsupported {
        what: format!(
            "(T) on orbitals that are not semicanonical: the largest off-diagonal occupied or \
             virtual Fock element of either spin is {:.3e} Eh, against a tolerance of \
             {CANONICAL_TOLERANCE:e}",
            sys.off_diagonal
        ),
        hint: Some(
            "the non-iterative formula needs each spin's Fock matrix diagonal within the \
             correlated occupied and within the virtual orbitals; rotate the orbitals with \
             cc::unrestricted::semicanonical at the frozen-core count the amplitudes were \
             solved with, and solve the amplitudes in them"
                .into(),
        ),
    }
}

/// The `(T)` correction for converged UCCSD amplitudes on a determinant in
/// semicanonical orbitals: ROHF-CCSD(T) in the formulation of Watts, Gauss
/// and Bartlett, and `(T)` for any other single determinant that is not a
/// canonical UHF solution.
///
/// `reference` must be in orbitals that make each spin's Fock matrix
/// diagonal within the correlated occupied and within the virtual space —
/// [`super::semicanonical::orbitals`] gives them — and `ccsd` the result of
/// [`super::ccsd::run`] on that same reference. The occupied–virtual Fock
/// block is not required to vanish: the disconnected intermediate carries
/// the term it calls for,
///
/// ```text
/// V_ijk^abc = P(i/jk) P(a/bc) [ t_i^a ⟨jk‖bc⟩ + f_ia t_jk^bc ]
/// ```
///
/// with everything else as in [`run`]. On a canonical UHF reference the
/// added term vanishes with `f_ia` and this is [`run`].
///
/// # Errors
/// As [`run`], except that the reference is refused with
/// [`QError::Unsupported`] only when an occupied or virtual Fock block of
/// either spin is not diagonal within [`CANONICAL_TOLERANCE`].
pub fn run_semicanonical(
    ctx: &Ctx,
    reference: &Reference<'_>,
    ccsd: &UccsdResult,
) -> Result<UtriplesResult> {
    let ctx = ctx.child("corr/uccsd(t)/semicanonical");
    ctx.check_cancelled()?;
    let shape = system::shape(reference, Some(ccsd.frozen_core))?;
    let spaces = shape.spaces;
    check_amplitudes(ccsd, &spaces)?;
    let threads = rayon::current_num_threads();
    let _workspace = Reservation::new(&ctx, workspace_bytes(spaces.o, spaces.v, threads)?)?;
    let sys = system::prepare(&ctx, reference, shape, false)?;
    if sys.off_diagonal.is_nan() || sys.off_diagonal > CANONICAL_TOLERANCE {
        return Err(not_semicanonical(&sys));
    }
    check_energy(&sys, ccsd, "this reference")?;
    let evaluated = evaluate(&ctx, &sys, ccsd, Particle::Stored, true)?;
    Ok(evaluated.into_result(ccsd, shape.frozen))
}

/// Where the connected term reads `⟨pe‖x₁x₂⟩` from.
#[derive(Debug, Clone, Copy)]
pub(super) enum Particle<'a> {
    /// The six `⟨ov‖vv⟩` blocks stored on the system.
    Stored,
    /// Slabs built from three-index factors, an occupied spin orbital at a
    /// time (`super::factorized::slabs`).
    Factored(&'a SlabFactors),
}

/// The correction, its parts and the triples counted.
#[derive(Debug, Clone, Copy)]
pub(super) struct Evaluated {
    correction: f64,
    by_spin_case: [f64; 4],
    counts: [usize; 4],
}

impl Evaluated {
    /// The correction alone.
    pub(super) fn correction(&self) -> f64 {
        self.correction
    }

    /// The result for the amplitudes `ccsd` at `frozen_core`, with the
    /// method and convergence terms in its budget.
    pub(super) fn into_result(self, ccsd: &UccsdResult, frozen_core: usize) -> UtriplesResult {
        UtriplesResult {
            correction: self.correction,
            by_spin_case: self.by_spin_case,
            ccsd_correlation: ccsd.correlation,
            correlation: ccsd.correlation + self.correction,
            frozen_core,
            triples: self.counts,
            budget: budget_for(self.correction, ccsd),
        }
    }
}

/// The amplitudes give, on `sys`, the UCCSD energy recorded with them.
///
/// # Errors
/// Returns [`QError::InvalidInput`] when they do not, within
/// [`AMPLITUDE_CONSISTENCY`].
pub(super) fn check_energy(sys: &System, ccsd: &UccsdResult, on: &str) -> Result<()> {
    let recomputed = system::correlation_energy(sys, ccsd.amplitudes());
    let mismatch = (recomputed - ccsd.correlation).abs();
    if mismatch.is_nan() || mismatch > AMPLITUDE_CONSISTENCY {
        return Err(invalid(format!(
            "the amplitudes give a UCCSD correlation energy of {recomputed:.12} Eh on {on}, not \
             the {:.12} Eh recorded with them; they belong to another calculation",
            ccsd.correlation
        )));
    }
    Ok(())
}

/// Every occupied triple of a prepared system, summed.
///
/// `fock_singles` adds the term in the occupied–virtual Fock block,
/// `f_ia t_jk^bc`, to the disconnected intermediate: what a reference with
/// diagonal occupied and virtual Fock blocks but a non-vanishing
/// occupied–virtual one — semicanonical ROHF orbitals — needs.
///
/// # Errors
/// Returns [`QError::Numeric`] for a non-finite result and propagates
/// cancellation.
pub(super) fn evaluate(
    ctx: &Ctx,
    sys: &System,
    ccsd: &UccsdResult,
    particle: Particle<'_>,
    fock_singles: bool,
) -> Result<Evaluated> {
    let spaces = sys.shape.spaces;
    let doubles = |spin: usize| -> Result<Tensor> {
        let (o, v) = (spaces.o[spin], spaces.v[spin]);
        Tensor::from_data(&[o, o, v, v], ccsd.t2_same_spin[spin].clone())
    };
    let mixed = Tensor::from_data(
        &[
            spaces.o[ALPHA],
            spaces.o[BETA],
            spaces.v[ALPHA],
            spaces.v[BETA],
        ],
        ccsd.t2_opposite_spin.clone(),
    )?;
    let kernel = Kernel {
        sys,
        t1: [&ccsd.t1[ALPHA], &ccsd.t1[BETA]],
        t2: completed(&doubles(ALPHA)?, &doubles(BETA)?, &mixed)?,
        fock_singles,
    };

    let triples = occupied_triples(&spaces);
    let largest = spaces.v[ALPHA].max(spaces.v[BETA]);
    let energies = triples
        .par_iter()
        .map_init(
            || {
                let cache = match particle {
                    Particle::Stored => None,
                    Particle::Factored(factors) => Some(Cache::new(factors)),
                };
                (Work::new(largest), cache)
            },
            |(work, cache), triple| -> Result<f64> {
                ctx.check_cancelled()?;
                if let (Particle::Factored(factors), Some(cache)) = (particle, cache.as_mut()) {
                    let spins = SPIN_CASES[triple.case];
                    cache.load(
                        factors,
                        [0, 1, 2].map(|slot| (triple.occupied[slot], spins[slot])),
                    )?;
                }
                kernel.triple_energy(triple, work, cache.as_ref())
            },
        )
        .collect::<Result<Vec<f64>>>()?;

    // Serial, in triple order: the one place the parallel work is combined.
    let mut by_spin_case = [0.0; 4];
    let mut counts = [0; 4];
    for (energy, triple) in energies.iter().zip(&triples) {
        by_spin_case[triple.case] += energy;
        counts[triple.case] += 1;
    }
    let mut correction = 0.0;
    for part in by_spin_case {
        correction += part;
    }
    if !correction.is_finite() {
        return Err(QError::Numeric {
            operation: "uccsd(t)".into(),
            message: "the triples correction is not finite".into(),
        });
    }

    Ok(Evaluated {
        correction,
        by_spin_case,
        counts,
    })
}

/// The UCCSD(T) budget: a heuristic method term scaled by the correction,
/// and the convergence term of the UCCSD amplitudes it was built from.
fn budget_for(correction: f64, ccsd: &UccsdResult) -> Budget {
    let mut budget = Budget::new();
    budget.push(ErrorTerm {
        kind: TermKind::Method,
        minus: METHOD_ERROR_FRACTION * correction.abs(),
        plus: METHOD_ERROR_FRACTION * correction.abs(),
        basis: ConfidenceBasis::Heuristic,
        coverage: None,
        calibration: None,
        source: Some(format!(
            "UCCSD(T) omits the rest of the triples and connected quadruples; \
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

/// One occupied triple: its spin case and its orbitals, each an index among
/// the correlated occupied orbitals of its spin.
#[derive(Debug, Clone, Copy)]
struct Triple {
    /// Index into [`SPIN_CASES`].
    case: usize,
    occupied: [usize; 3],
}

/// Every occupied triple that can carry a triple excitation, by spin case
/// and then in index order: `i < j` and `j < k` wherever the two share a
/// spin, and a virtual orbital of each of the three spins.
fn occupied_triples(spaces: &Spaces) -> Vec<Triple> {
    let mut triples = Vec::new();
    for (case, [s1, s2, s3]) in SPIN_CASES.into_iter().enumerate() {
        if [s1, s2, s3].iter().any(|&spin| spaces.v[spin] == 0) {
            continue;
        }
        for i in 0..spaces.o[s1] {
            for j in (if s2 == s1 { i + 1 } else { 0 })..spaces.o[s2] {
                for k in (if s3 == s2 { j + 1 } else { 0 })..spaces.o[s3] {
                    triples.push(Triple {
                        case,
                        occupied: [i, j, k],
                    });
                }
            }
        }
    }
    triples
}

/// One thread's scratch space: three `v³` arrays, `v` the larger virtual
/// count.
struct Work {
    /// One term's contribution, layout `[x0, x1, x2]`.
    x: Vec<f64>,
    /// `W_ijk^abc` for the current triple, layout `[a, b, c]`.
    w: Vec<f64>,
    /// `V_ijk^abc` for the current triple, layout `[a, b, c]`.
    v: Vec<f64>,
}

impl Work {
    fn new(virtuals: usize) -> Self {
        let cube = virtuals * virtuals * virtuals;
        Self {
            x: vec![0.0; cube],
            w: vec![0.0; cube],
            v: vec![0.0; cube],
        }
    }
}

/// The three terms of `P(p/qr)`: the sign, and which of the three labels
/// each slot holds. Slot 0 is the singled-out index.
const PERMUTATIONS: [(f64, [usize; 3]); 3] =
    [(1.0, [0, 1, 2]), (-1.0, [1, 0, 2]), (-1.0, [2, 1, 0])];

/// The spin a summed index is left with when the spins of the other indices
/// of its block add up to `sum` on one side and `less` on the other, or
/// `None` when that is not a spin.
fn spin_of(sum: usize, less: usize) -> Option<usize> {
    sum.checked_sub(less).filter(|spin| *spin <= BETA)
}

/// What the per-triple evaluation reads.
struct Kernel<'a> {
    sys: &'a System,
    /// `t_i^a` per spin, `[i·v + a]`.
    t1: [&'a [f64]; 2],
    /// `t_ij^ab` in all six spin blocks, `[i, j, a, b]`.
    t2: Blocked,
    /// Whether the disconnected intermediate carries `f_ia t_jk^bc`.
    fock_singles: bool,
}

impl Kernel<'_> {
    /// `⟨pe‖x₁x₂⟩` for the occupied spin orbital `(p, sp)` as
    /// `[e][(x₁, x₂)]`, from its first element on, with `e`, `x₁`, `x₂` of
    /// the spins given: a slice of the stored block, or the slab the thread
    /// holds for that orbital. `None` where the block has no element.
    fn particle_integrals<'s>(
        &'s self,
        slabs: Option<&'s Cache>,
        (p, sp): (usize, usize),
        [se, s1, s2]: [usize; 3],
    ) -> Option<&'s [f64]> {
        if let Some(cache) = slabs {
            return cache.block((p, sp), [se, s1, s2]);
        }
        let v = self.sys.shape.spaces.v;
        let block = self.sys.ovvv.get(key_of(&[sp, se, s1, s2]))?;
        Some(&block.data()[p * v[se] * v[s1] * v[s2]..])
    }

    /// One term of `W` before the virtual permutation is applied, for the
    /// occupied orbitals `p, q, r` (index and spin each) and virtual slots
    /// of spins `slots`:
    ///
    /// ```text
    /// x[x0, x1, x2] = Σ_e t_qr^{x0 e} ⟨e p‖x1 x2⟩ − Σ_m t_pm^{x1 x2} ⟨m x0‖q r⟩
    ///               = −Σ_e t_qr^{x0 e} ⟨p e‖x1 x2⟩ − Σ_m ⟨q r‖m x0⟩ t_pm^{x1 x2}
    /// ```
    ///
    /// The spin of `e` is what `t_qr^{x0 e}` leaves it, and of `m` likewise;
    /// a sum whose index would need a spin that does not exist, or whose
    /// block is empty, contributes nothing. Returns whether either did.
    ///
    /// The first sum is one product of the tensor crate's blocked kernel,
    /// the amplitudes as `[x0][e]` times the integrals as `[e][(x1, x2)]`,
    /// on the task's own thread; the second has only an occupied count of
    /// terms per element and stays a loop.
    fn connected(
        &self,
        [(p, sp), (q, sq), (r, sr)]: [(usize, usize); 3],
        slots: [usize; 3],
        x: &mut [f64],
        slabs: Option<&Cache>,
    ) -> Result<bool> {
        let spaces = self.sys.shape.spaces;
        let (o, v) = (spaces.o, spaces.v);
        let [d0, d1, d2] = slots.map(|spin| v[spin]);
        let plane = d1 * d2;
        x[..d0 * plane].fill(0.0);
        let mut any = false;

        if let Some(se) = spin_of(sq + sr, slots[0])
            && let Some(amplitudes) = self.t2.get(key_of(&[sq, sr, slots[0], se]))
            && let Some(integrals) =
                self.particle_integrals(slabs, (p, sp), [se, slots[1], slots[2]])
        {
            any = true;
            let ve = v[se];
            let amplitudes = &amplitudes.data()[(q * o[sr] + r) * d0 * ve..];
            particle([d0, ve, plane], amplitudes, integrals, &mut x[..d0 * plane])?;
        }

        if let Some(sm) = spin_of(slots[1] + slots[2], sp)
            && let Some(amplitudes) = self.t2.get(key_of(&[sp, sm, slots[1], slots[2]]))
            && let Some(integrals) = self.sys.ooov.get(key_of(&[sq, sr, sm, slots[0]]))
        {
            any = true;
            let om = o[sm];
            for (x0, out) in x[..d0 * plane].chunks_mut(plane).enumerate() {
                for m in 0..om {
                    let g = integrals.at4(q, r, m, x0);
                    let amplitudes =
                        &amplitudes.data()[(p * om + m) * plane..(p * om + m + 1) * plane];
                    for (slot, t) in out.iter_mut().zip(amplitudes) {
                        *slot -= g * t;
                    }
                }
            }
        }
        Ok(any)
    }

    /// One term of `V` before the virtual permutation is applied:
    /// `x[x0, x1, x2] = t_p^{x0} ⟨q r‖x1 x2⟩`. Returns whether it is there.
    fn disconnected(
        &self,
        [(p, sp), (q, sq), (r, sr)]: [(usize, usize); 3],
        slots: [usize; 3],
        x: &mut [f64],
    ) -> bool {
        let spaces = self.sys.shape.spaces;
        let [d0, d1, d2] = slots.map(|spin| spaces.v[spin]);
        let plane = d1 * d2;
        if sp != slots[0] {
            return false;
        }
        if self.fock_singles {
            return self.disconnected_with_fock((p, sp), (q, sq), (r, sr), slots, x);
        }
        let Some(integrals) = self.sys.oovv.get(key_of(&[sq, sr, slots[1], slots[2]])) else {
            return false;
        };
        let row = (q * spaces.o[sr] + r) * plane;
        let integrals = &integrals.data()[row..row + plane];
        for (x0, out) in x[..d0 * plane].chunks_mut(plane).enumerate() {
            let t = self.t1[sp][p * d0 + x0];
            for (slot, g) in out.iter_mut().zip(integrals) {
                *slot = t * g;
            }
        }
        true
    }

    /// One term of `V` for a reference whose occupied–virtual Fock block
    /// does not vanish, before the virtual permutation is applied:
    ///
    /// ```text
    /// x[x0, x1, x2] = t_p^{x0} ⟨q r‖x1 x2⟩ + f_{p x0} t_qr^{x1 x2}
    /// ```
    ///
    /// for `p` of the spin of slot 0. The integral block and the amplitude
    /// block carry one spin pattern and are there or absent together.
    /// Returns whether the term is there.
    fn disconnected_with_fock(
        &self,
        (p, sp): (usize, usize),
        (q, sq): (usize, usize),
        (r, sr): (usize, usize),
        slots: [usize; 3],
        x: &mut [f64],
    ) -> bool {
        let spaces = self.sys.shape.spaces;
        let [d0, d1, d2] = slots.map(|spin| spaces.v[spin]);
        let plane = d1 * d2;
        let key = key_of(&[sq, sr, slots[1], slots[2]]);
        let (Some(integrals), Some(amplitudes)) = (self.sys.oovv.get(key), self.t2.get(key)) else {
            return false;
        };
        let row = (q * spaces.o[sr] + r) * plane;
        let integrals = &integrals.data()[row..row + plane];
        let amplitudes = &amplitudes.data()[row..row + plane];
        let fock = self
            .sys
            .f_ov
            .get(key_of(&[sp, sp]))
            .map(|block| &block.data()[p * d0..(p + 1) * d0]);
        for (x0, out) in x[..d0 * plane].chunks_mut(plane).enumerate() {
            let t = self.t1[sp][p * d0 + x0];
            let f = fock.map_or(0.0, |row| row[x0]);
            for ((slot, g), t2) in out.iter_mut().zip(integrals).zip(amplitudes) {
                *slot = t * g + f * t2;
            }
        }
        true
    }

    /// `Σ_abc W_ijk^abc (W_ijk^abc + V_ijk^abc) / D_ijk^abc` for one occupied
    /// triple, over every `a, b, c` of the triple's spins and divided by the
    /// number of orderings of the like-spin ones.
    fn triple_energy(
        &self,
        triple: &Triple,
        work: &mut Work,
        slabs: Option<&Cache>,
    ) -> Result<f64> {
        let spaces = self.sys.shape.spaces;
        let spins = SPIN_CASES[triple.case];
        let n = spins.map(|spin| spaces.v[spin]);
        let size = n[0] * n[1] * n[2];
        work.w[..size].fill(0.0);
        work.v[..size].fill(0.0);

        for (occupied_sign, held) in PERMUTATIONS {
            let occupied = held.map(|label| (triple.occupied[label], spins[label]));
            for (virtual_sign, labels) in PERMUTATIONS {
                let sign = occupied_sign * virtual_sign;
                let slots = labels.map(|label| spins[label]);
                if self.connected(occupied, slots, &mut work.x, slabs)? {
                    accumulate(&mut work.w, n, &work.x, labels, sign);
                }
                if self.disconnected(occupied, slots, &mut work.x) {
                    accumulate(&mut work.v, n, &work.x, labels, sign);
                }
            }
        }

        let (eo, ev) = (&self.sys.eo, &self.sys.ev);
        let [i, j, k] = triple.occupied;
        let occupied_energy = eo[spins[0]][i] + eo[spins[1]][j] + eo[spins[2]][k];
        let mut energy = 0.0;
        for a in 0..n[0] {
            for b in 0..n[1] {
                let partial = occupied_energy - ev[spins[0]][a] - ev[spins[1]][b];
                let row = (a * n[1] + b) * n[2];
                let connected = &work.w[row..row + n[2]];
                let disconnected = &work.v[row..row + n[2]];
                for ((w, v), e) in connected.iter().zip(disconnected).zip(&ev[spins[2]]) {
                    energy += w * (w + v) / (partial - e);
                }
            }
        }
        // Orderings of the like-spin virtual indices.
        let orderings = if spins[0] == spins[2] { 6.0 } else { 2.0 };
        Ok(energy / orderings)
    }
}

/// `x[x0, (x1, x2)] = −Σ_e t[x0, e] g[e, (x1, x2)]` for extents
/// `[d0, ve, plane]`: one blocked product, then the sign.
///
/// The sign is applied to the finished sum, which is the same number as
/// subtracting each term: negation is exact.
fn particle(
    [d0, ve, plane]: [usize; 3],
    amplitudes: &[f64],
    integrals: &[f64],
    x: &mut [f64],
) -> Result<()> {
    #[cfg(test)]
    {
        if crate::cc::tensor::reference::active() {
            reference::particle([d0, ve, plane], amplitudes, integrals, x);
            return Ok(());
        }
    }
    gemm::gemm(
        ORDER,
        Mode::Overwrite,
        Op::N,
        MatRef::new(amplitudes, d0, ve, ve)?,
        Op::N,
        MatRef::new(integrals, ve, plane, plane)?,
        MatMut::new(x, d0, plane, plane)?,
    )?;
    for slot in x {
        *slot = -*slot;
    }
    Ok(())
}

/// The particle term as it was before it moved onto the blocked product.
#[cfg(test)]
mod reference {
    /// `x[x0, (x1, x2)] −= Σ_e t[x0, e] g[e, (x1, x2)]` into a zeroed `x`,
    /// one scaled row subtracted per `e` with a separate multiply and
    /// subtract: the kernel the unrestricted `(T)` used until 2026-11.
    pub(super) fn particle(
        [_, ve, plane]: [usize; 3],
        amplitudes: &[f64],
        integrals: &[f64],
        x: &mut [f64],
    ) {
        for (x0, out) in x.chunks_mut(plane).enumerate() {
            for e in 0..ve {
                let t = amplitudes[x0 * ve + e];
                for (slot, g) in out.iter_mut().zip(&integrals[e * plane..(e + 1) * plane]) {
                    *slot -= t * g;
                }
            }
        }
    }
}

/// `target[a, b, c] += sign · x[…]`, where `x` is laid out `[x0, x1, x2]`
/// and slot `s` holds the label `labels[s]` (0 for `a`, 1 for `b`, 2 for
/// `c`); `n` are the extents of `a, b, c`.
fn accumulate(target: &mut [f64], n: [usize; 3], x: &[f64], labels: [usize; 3], sign: f64) {
    // The extent of each slot, then the stride of each *label* through `x`.
    let extents = labels.map(|label| n[label]);
    let slot_strides = [extents[1] * extents[2], extents[2], 1];
    let mut strides = [0; 3];
    for (slot, label) in labels.into_iter().enumerate() {
        strides[label] = slot_strides[slot];
    }
    for a in 0..n[0] {
        for b in 0..n[1] {
            let base = a * strides[0] + b * strides[1];
            let row = (a * n[1] + b) * n[2];
            for (c, slot) in target[row..row + n[2]].iter_mut().enumerate() {
                *slot += sign * x[base + c * strides[2]];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The particle term against the loop it replaced, for unequal extents
    /// of the three virtual slots and the summed index.
    #[test]
    fn the_blocked_particle_term_agrees_with_the_loop_it_replaced() {
        use crate::cc::tensor::reference::{KERNEL_AGREEMENT, draw, gap, noise};
        let mut next = noise(5);
        for [d0, ve, plane] in [[1, 1, 1], [3, 2, 12], [6, 7, 35], [11, 9, 110]] {
            let amplitudes = draw(&mut next, d0 * ve);
            let integrals = draw(&mut next, ve * plane);
            let mut blocked = vec![0.0; d0 * plane];
            let mut former = vec![0.0; d0 * plane];
            particle([d0, ve, plane], &amplitudes, &integrals, &mut blocked).expect("blocked");
            reference::particle([d0, ve, plane], &amplitudes, &integrals, &mut former);
            let gap = gap(&blocked, &former);
            assert!(gap <= KERNEL_AGREEMENT, "{d0}x{ve}x{plane}: {gap:e}");
            // The sign: the last element, written out.
            let mut want = 0.0;
            for e in 0..ve {
                want -= amplitudes[(d0 - 1) * ve + e] * integrals[e * plane + plane - 1];
            }
            assert!((blocked[d0 * plane - 1] - want).abs() < 1e-13);
        }
    }

    #[test]
    fn triples_are_counted_by_spin_case() {
        for (oa, ob) in [(0, 0), (1, 0), (3, 2), (2, 3), (5, 4), (4, 4)] {
            let spaces = Spaces {
                o: [oa, ob],
                v: [2, 2],
            };
            let listed = occupied_triples(&spaces);
            for (case, spins) in SPIN_CASES.into_iter().enumerate() {
                let want = triple_count([oa as u128, ob as u128], spins).expect("count");
                let got = listed.iter().filter(|t| t.case == case).count();
                assert_eq!(got as u128, want, "o=({oa},{ob}) case {case}");
            }
            // Together: every unordered triple of the occupied spin orbitals.
            let all = (oa + ob) as u128;
            assert_eq!(listed.len() as u128, choose(all, 3).expect("count"));
        }
        // A spin with no virtual orbital carries no triple excitation.
        let spaces = Spaces {
            o: [3, 3],
            v: [2, 0],
        };
        assert!(occupied_triples(&spaces).iter().all(|t| t.case == 0));
    }

    /// A permuted term lands where the permutation says, for three unequal
    /// extents so that a transposed stride cannot hide.
    #[test]
    fn a_permuted_term_is_accumulated_at_the_permuted_index() {
        let n = [2, 3, 4];
        for (_, labels) in PERMUTATIONS {
            let extents = labels.map(|label| n[label]);
            let mut x = vec![0.0; 24];
            for (flat, value) in x.iter_mut().enumerate() {
                *value = (0.3 + flat as f64).sin();
            }
            let mut target = vec![0.0; 24];
            accumulate(&mut target, n, &x, labels, -2.0);
            for a in 0..n[0] {
                for b in 0..n[1] {
                    for c in 0..n[2] {
                        let index = [a, b, c];
                        let slots = labels.map(|label| index[label]);
                        let want =
                            -2.0 * x[(slots[0] * extents[1] + slots[1]) * extents[2] + slots[2]];
                        let got = target[(a * n[1] + b) * n[2] + c];
                        assert_eq!(got.to_bits(), want.to_bits(), "{labels:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn the_workspace_counts_three_work_arrays_per_thread() {
        let one = workspace_bytes([5, 4], [38, 40], 1).expect("one thread");
        let eight = workspace_bytes([5, 4], [38, 40], 8).expect("eight threads");
        assert_eq!(one % (1 << 20), 0);
        // Seven more threads, three v³ arrays of doubles each over the
        // larger virtual count, to the mebibyte.
        let extra = 7 * 3 * 40_u64.pow(3) * 8;
        assert!(eight - one >= extra - (1 << 20) && eight - one <= extra + (1 << 20));
        assert_eq!(
            workspace_bytes([usize::MAX, 1], [usize::MAX, 1], 1)
                .expect_err("overflow")
                .code(),
            "INVALID_INPUT"
        );
    }

    #[test]
    fn a_summed_index_takes_the_spin_its_block_leaves_it() {
        assert_eq!(spin_of(ALPHA + BETA, ALPHA), Some(BETA));
        assert_eq!(spin_of(ALPHA + ALPHA, ALPHA), Some(ALPHA));
        // Two α electrons cannot go to a β orbital and anything.
        assert_eq!(spin_of(ALPHA + ALPHA, BETA), None);
        // Two β electrons cannot go to an α orbital and anything.
        assert_eq!(spin_of(BETA + BETA, ALPHA), None);
    }
}
