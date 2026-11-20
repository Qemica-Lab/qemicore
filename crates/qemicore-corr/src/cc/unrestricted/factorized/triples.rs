//! The unrestricted perturbative triples correction `(T)` from three-index
//! factors.
//!
//! The formula, its four spin cases and the function that evaluates one
//! occupied triple are those of [`crate::cc::unrestricted::triples`]. That
//! function reads the `⟨pe‖bc⟩` integrals one occupied spin orbital at a
//! time, and the dense module hands it slices of six stored `o·v³` blocks.
//! Here those blocks are never stored: each thread builds the integrals of
//! the three occupied spin orbitals of the triple it is working on (the
//! private `slabs` module),
//!
//! ```text
//! ⟨pe‖bc⟩ = Σ_Q [ B^Q_pb B^Q_ec − B^Q_pc B^Q_eb ]
//! ```
//!
//! and keeps them only while consecutive triples share an orbital. The
//! `⟨mn‖ef⟩` and `⟨mn‖ie⟩` blocks are small and are assembled once.
//!
//! # What is stored
//!
//! `B^Q_ia` and `B^Q_bd` per spin (`N·Σ(o·v + v²)`), `⟨oo‖vv⟩` and `⟨oo‖ov⟩`
//! and the doubles amplitudes in six spin blocks, and per thread three slabs
//! of three arrays and the three work arrays of the dense method: `12 v³`,
//! `v` the larger virtual count. Nothing grows as `o·v³`, `v⁴` or `n⁴`.
//!
//! # Cost
//!
//! A slab costs `2 N v³` for equal α and β counts. Triples are visited by
//! spin case and then in index order, the first index slowest, so a thread
//! working through a run of them rebuilds a slab or two per triple, against
//! the triple's own eight or nine `v⁴` contractions.
//!
//! # Determinism
//!
//! A slab is a serial function of its occupied spin orbital; each triple's
//! energy is one number in an indexed list, summed serially in triple order
//! into the four spin-case parts, as in the dense method.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_tensor::workspace::Reservation;

use super::super::blocks::{ALPHA, BETA};
use super::super::ccsd::{UccsdResult, six_blocks};
use super::super::system::{Shape, System};
use super::super::triples::{
    self as dense, Particle, UtriplesResult, check_amplitudes, check_energy, triple_total,
};
use super::slabs::SlabFactors;
use super::{Dimensions, Reference};
use crate::cc::CANONICAL_TOLERANCE;
use crate::cc::factorized::{Factorization, FactorizationKind};
use crate::cc::system::mebibytes;

/// An unrestricted `(T)` result and what its factors say about themselves.
#[derive(Debug, Clone)]
pub struct FactorizedUtriples {
    /// The `(T)` result, in the dense module's own type; its budget carries
    /// the factorisation term beside the method and convergence terms.
    pub triples: UtriplesResult,
    /// The factors' own error measure for the UCCSD(T) correlation energy.
    pub factorization: Factorization,
}

/// Peak storage a factorised unrestricted `(T)` evaluation is admitted for,
/// in bytes.
///
/// In doubles, for `o_σ` correlated occupied and `v_σ` virtual orbitals per
/// spin, `N` vectors and `t` threads, with `[x]₆` the six spin blocks of a
/// four-index quantity and `v` the larger virtual count:
///
/// - kept throughout: `2 [oovv]₆ + [ooov]₆` (the integrals and the doubles
///   amplitudes), the factors `N·Σ_σ (o_σ v_σ + v_σ²)`, per thread three
///   slabs of three arrays and three work arrays, `12 v³`, and one number
///   per occupied triple;
/// - while preparing: one spin's transformed factors `N·nmo²`, the blocks
///   copied out of both `2 N·Σ_σ (o_σ² + o_σ v_σ)`, `t·nbf·nmo` of scratch,
///   and three `[oovv]₆` of temporaries while the blocks are assembled.
///
/// Rounded up to a mebibyte. The caller's factors and amplitudes are
/// additional.
///
/// # Errors
/// Returns [`QError::InvalidInput`] if the count overflows.
pub fn workspace_bytes(dimensions: Dimensions, threads: usize) -> Result<u64> {
    let o = dimensions.active_occupied.map(|n| n as u128);
    let v = dimensions.virtuals.map(|n| n as u128);
    let n = dimensions.vectors as u128;
    let (nbf, nmo) = (
        dimensions.basis_functions as u128,
        dimensions.orbitals as u128,
    );
    let t = threads as u128;
    let count = || -> Option<u128> {
        let oovv = six_blocks(o, v, *b"oovv")?;
        let ooov = six_blocks(o, v, *b"ooov")?;
        let per_spin = |f: &dyn Fn(u128, u128) -> Option<u128>| -> Option<u128> {
            f(o[ALPHA], v[ALPHA])?.checked_add(f(o[BETA], v[BETA])?)
        };
        let ov = per_spin(&|o, v| o.checked_mul(v))?;
        let oo = per_spin(&|o, _| o.checked_mul(o))?;
        let vv = per_spin(&|_, v| v.checked_mul(v))?;
        let largest = v[ALPHA].max(v[BETA]);
        let v3 = largest.checked_mul(largest)?.checked_mul(largest)?;
        let kept = oovv
            .checked_mul(2)?
            .checked_add(ooov)?
            .checked_add(n.checked_mul(ov.checked_add(vv)?)?)?
            .checked_add(t.checked_mul(12)?.checked_mul(v3)?)?
            .checked_add(triple_total(o)?)?;
        let preparing = n
            .checked_mul(nmo.checked_mul(nmo)?)?
            .checked_add(n.checked_mul(oo.checked_add(ov)?)?.checked_mul(2)?)?
            .checked_add(t.checked_mul(nbf.checked_mul(nmo)?)?)?
            .checked_add(oovv.checked_mul(3)?)?;
        kept.checked_add(preparing)
    };
    count()
        .and_then(mebibytes)
        .ok_or_else(|| QError::InvalidInput {
            field: "corr.uccsd_t".into(),
            message: "workspace byte count overflow".into(),
        })
}

/// The factors' error measure for the UCCSD(T) correlation energy: the
/// measure at the UCCSD amplitudes, with the Cholesky estimate enlarged for
/// the correction as the closed-shell method enlarges it — `(T)` is of
/// fourth order in the integrals where the CCSD energy is of second. A
/// heuristic on a heuristic. A fit's per-atom figure is left as it is.
fn measure_with_triples(mut measured: Factorization, ccsd: f64, correction: f64) -> Factorization {
    if matches!(measured.kind, FactorizationKind::Cholesky { .. }) && ccsd != 0.0 {
        measured.error_estimate *= 1.0 + 2.0 * (correction / ccsd).abs();
    }
    measured
}

/// The `(T)` correction for converged UCCSD amplitudes on `reference`, from
/// its three-index factors.
///
/// `ccsd` must be the amplitudes of this same reference and these same
/// factors — [`super::ccsd::run`]'s result — and is checked as the dense
/// method checks it: its UCCSD energy is recomputed here.
///
/// # Errors
/// Returns [`QError::Unsupported`] for factors that are linearly dependent
/// by count, for a problem whose [`workspace_bytes`] is above
/// [`crate::cc::factorized::MAX_WORKSPACE_BYTES`], and for a reference that
/// is not canonical UHF — which orbitals converged in the exact Hamiltonian
/// are not, when the mean field is rebuilt from coarse factors, and which
/// ROHF orbitals never are; [`QError::InvalidInput`] for everything
/// [`super::ccsd::run`] refuses about the reference and its factors, and for
/// amplitudes that do not match the reference in shape or in energy;
/// [`QError::MemoryExceeded`] when the workspace does not fit the budget;
/// [`QError::Numeric`] for a non-finite result; and [`QError::Cancelled`] on
/// cancellation.
pub fn run(ctx: &Ctx, reference: &Reference<'_>, ccsd: &UccsdResult) -> Result<FactorizedUtriples> {
    let ctx = ctx.child("corr/uccsd(t)/factorized");
    ctx.check_cancelled()?;
    let shape = super::shape(reference, Some(ccsd.frozen_core))?;
    check_amplitudes(ccsd, &shape.spaces)?;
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
                "(T) on a reference that is not canonical unrestricted Hartree-Fock in the \
                 factorised Hamiltonian: largest |f_ia| is {:.3e} Eh and the largest \
                 off-diagonal occupied or virtual Fock element {:.3e} Eh, against a tolerance \
                 of {CANONICAL_TOLERANCE:e}",
                sys.brillouin, sys.off_diagonal
            ),
            hint: Some(
                "the non-iterative formula assumes diagonal alpha and beta Fock matrices with \
                 no occupied-virtual block; converge the SCF in the Hamiltonian the factors \
                 describe, tighten the factorisation, assert the SCF's own canonical orbital \
                 energies as the mean field, or, for ROHF orbitals, use the semicanonical \
                 entry point"
                    .into(),
            ),
        });
    }
    finish(&ctx, reference, &shape, &sys, &factors, ccsd, false)
}

/// The `(T)` correction for converged UCCSD amplitudes on a determinant in
/// semicanonical orbitals, from its three-index factors: the factorised
/// counterpart of [`crate::cc::unrestricted::triples::run_semicanonical`],
/// with the same added term in the occupied–virtual Fock block.
///
/// `reference` must be in semicanonical orbitals — [`super::semicanonical`]
/// gives them for this reference's own mean field — and `ccsd` the result of
/// [`super::ccsd::run`] on that same reference.
///
/// # Errors
/// As [`run`], except that the reference is refused with
/// [`QError::Unsupported`] only when an occupied or virtual Fock block of
/// either spin is not diagonal within [`CANONICAL_TOLERANCE`].
pub fn run_semicanonical(
    ctx: &Ctx,
    reference: &Reference<'_>,
    ccsd: &UccsdResult,
) -> Result<FactorizedUtriples> {
    let ctx = ctx.child("corr/uccsd(t)/factorized/semicanonical");
    ctx.check_cancelled()?;
    let shape = super::shape(reference, Some(ccsd.frozen_core))?;
    check_amplitudes(ccsd, &shape.spaces)?;
    let bytes = workspace_bytes(
        Dimensions::of(&shape, &reference.factors),
        rayon::current_num_threads(),
    )?;
    super::check_ceiling("(T)", &shape, reference.factors.vectors, bytes)?;
    let _workspace = Reservation::new(&ctx, bytes)?;
    let (sys, factors) = super::prepare_triples(&ctx, reference, shape)?;
    if sys.off_diagonal.is_nan() || sys.off_diagonal > CANONICAL_TOLERANCE {
        return Err(dense::not_semicanonical(&sys));
    }
    finish(&ctx, reference, &shape, &sys, &factors, ccsd, true)
}

/// Check the amplitudes' energy, sum the triples, and attach the factors'
/// measure.
fn finish(
    ctx: &Ctx,
    reference: &Reference<'_>,
    shape: &Shape,
    sys: &System,
    factors: &SlabFactors,
    ccsd: &UccsdResult,
    fock_singles: bool,
) -> Result<FactorizedUtriples> {
    check_energy(sys, ccsd, "this reference and these factors")?;
    let evaluated = dense::evaluate(ctx, sys, ccsd, Particle::Factored(factors), fock_singles)?;

    let factorization = measure_with_triples(
        super::measure(reference, shape, ccsd.amplitudes()),
        ccsd.correlation,
        evaluated.correction(),
    );
    let mut triples = evaluated.into_result(ccsd, shape.frozen);
    if shape.correlates() {
        triples.budget.push(factorization.error_term());
    }
    Ok(FactorizedUtriples {
        triples,
        factorization,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dimensions(o: [usize; 2], v: [usize; 2]) -> Dimensions {
        let n = o[0] + v[0];
        Dimensions {
            basis_functions: n,
            orbitals: n,
            active_occupied: o,
            virtuals: v,
            vectors: 4 * n,
        }
    }

    #[test]
    fn the_workspace_counts_twelve_cubic_arrays_per_thread_and_no_stored_block() {
        let shape = dimensions([8, 7], [60, 61]);
        let one = workspace_bytes(shape, 1).expect("one thread");
        let eight = workspace_bytes(shape, 8).expect("eight threads");
        assert_eq!(one % (1 << 20), 0);
        let per_thread = (12 * 61_u64.pow(3) + 68 * 68) * 8;
        let extra = 7 * per_thread;
        assert!(eight - one >= extra - (1 << 20) && eight - one <= extra + (1 << 20));
        // One more occupied orbital of each spin adds less than half of what
        // it would add to six stored ⟨ov‖vv⟩ blocks, 6 v³: there is no o·v³
        // term. Everything else held fixed, v = 200.
        let with = |o: usize| {
            workspace_bytes(
                Dimensions {
                    basis_functions: 300,
                    orbitals: 300,
                    active_occupied: [o, o],
                    virtuals: [200, 200],
                    vectors: 1000,
                },
                1,
            )
            .expect("count")
        };
        assert!(
            with(9) - with(8) < 8 * 6 * 200_u64.pow(3) / 2,
            "{} -> {}",
            with(8),
            with(9)
        );
        assert_eq!(
            workspace_bytes(dimensions([usize::MAX / 8, 1], [usize::MAX / 8, 1]), 1)
                .expect_err("overflow")
                .code(),
            "INVALID_INPUT"
        );
    }
}
