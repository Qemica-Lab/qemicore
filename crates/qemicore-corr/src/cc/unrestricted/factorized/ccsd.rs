//! Unrestricted CCSD from three-index factors.
//!
//! The amplitude equations are those of [`crate::cc::unrestricted::ccsd`],
//! and not a copy of them: the same function evaluates the right-hand
//! sides, term for term, and the same loop converges them. What differs is
//! where the integrals come from. Every antisymmetrised block with at most
//! two virtual indices is assembled once from the factors and stored, in
//! its six spin blocks. The terms that read a block with more are evaluated
//! from the factors themselves (the private `virtuals` module): the
//! particle–particle ladder from `B^Q_ac` a virtual pair at a time, for the
//! αα, ββ and αβ blocks, and the five terms that read `⟨ma‖ef⟩` through
//! singles-dressed three-index intermediates. Neither `⟨ab‖ef⟩` nor
//! `⟨ma‖ef⟩` exists in any spin block, nor any `n⁴` molecular-orbital array,
//! nor the `nbf⁴` atomic-orbital array.
//!
//! With factors that reproduce the integrals to rounding this is the dense
//! unrestricted result, which is tested to `1e-9` Eh in the energy and
//! `1e-8` in every amplitude. On a closed shell it is the closed-shell
//! factorised result. With coarser factors it is UCCSD of the Hamiltonian
//! they describe.
//!
//! # Cost
//!
//! For `o` correlated occupied and `v` virtual orbitals of each spin over
//! `N` vectors:
//!
//! - once: two transformations `O(N·nbf²·nmo)` and the blocks, `O(N·o²v²)`;
//! - per iteration: the ladder, `N·v⁴ + o²·v⁴` — four times the
//!   closed-shell ladder, the mixed block having no pair symmetry; the
//!   `⟨ma‖ef⟩ τ` term, `O(N·o³·v²)`; the other singles-dressed terms,
//!   `O(N·o²v²)`; and everything else the dense iteration does, `O(o³v³)`
//!   in every spin block.
//!
//! While `N` is several times `v` the assembly of the ladder slices is the
//! larger part of an iteration, and the iteration is slower than the dense
//! one; what the dense form pays instead is three `O(n⁵)` transformations
//! and the storage.
//!
//! # Memory
//!
//! [`workspace_bytes`] is what is reserved, and
//! [`crate::cc::factorized::MAX_WORKSPACE_BYTES`] is the most it may be.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_tensor::workspace::Reservation;

use super::super::blocks::{ALPHA, BETA};
use super::super::ccsd::{self as dense, UccsdResult, Virtuals, six_blocks};
use super::{Dimensions, Reference};
use crate::cc::ccsd::{CcsdSettings, check_settings};
use crate::cc::factorized::Factorization;
use crate::cc::system::mebibytes;

/// A UCCSD result and what its factors say about themselves.
#[derive(Debug, Clone)]
pub struct FactorizedUccsd {
    /// The UCCSD result, in the dense module's own type; its budget carries
    /// the factorisation term beside the method and convergence terms.
    pub ccsd: UccsdResult,
    /// The factors' own error measure, evaluated at the converged
    /// amplitudes.
    pub factorization: Factorization,
}

/// Peak storage a factorised UCCSD calculation is admitted for, in bytes.
///
/// In doubles, for `o_σ` correlated occupied and `v_σ` virtual orbitals per
/// spin, `N` vectors and `t` threads, with `[x]₆` the six spin blocks of a
/// four-index quantity and `o`, `v` the larger count of the two spins:
///
/// - kept throughout: the blocks `[oooo]₆ + [ooov]₆ + 2 [oovv]₆` and the
///   factors the virtual-heavy terms read, `N·Σ_σ (v_σ² + o_σ v_σ)`;
/// - while preparing: one spin's transformed factors `N·nmo²`, the blocks
///   copied out of both `N·Σ_σ (o_σ² + o_σ v_σ + v_σ²)`, `t·nbf·nmo` of
///   scratch, and three `[oovv]₆` of temporaries while the blocks are
///   assembled;
/// - while iterating: one evaluation of the residual — the iteration's
///   arrays and contraction temporaries `16 [oovv]₆ + 4 [ooov]₆ +
///   3 [oooo]₆`, the singles-dressed factors and their temporaries
///   `N·Σ_σ (4 o_σ v_σ + 2 o_σ²) + N`, two copies of one occupied orbital's
///   `⟨ma‖ef⟩ τ` intermediate `2 N·v·(o_α + o_β)²`, and per thread a batch
///   of ladder slices `t (o + 1)·v²` — and the DIIS history, `2 (diis_space
///   + 1)` vectors of the five stored amplitude blocks.
///
/// The larger of the last two is added to the first and rounded up to a
/// mebibyte. The caller's factors are additional.
///
/// # Errors
/// Returns [`QError::InvalidInput`] if the count overflows.
pub fn workspace_bytes(dimensions: Dimensions, diis_space: usize, threads: usize) -> Result<u64> {
    let o = dimensions.active_occupied.map(|n| n as u128);
    let v = dimensions.virtuals.map(|n| n as u128);
    let n = dimensions.vectors as u128;
    let (nbf, nmo) = (
        dimensions.basis_functions as u128,
        dimensions.orbitals as u128,
    );
    let t = threads as u128;
    let count = || -> Option<u128> {
        let oooo = six_blocks(o, v, *b"oooo")?;
        let ooov = six_blocks(o, v, *b"ooov")?;
        let oovv = six_blocks(o, v, *b"oovv")?;
        let per_spin = |f: &dyn Fn(u128, u128) -> Option<u128>| -> Option<u128> {
            f(o[ALPHA], v[ALPHA])?.checked_add(f(o[BETA], v[BETA])?)
        };
        let ov = per_spin(&|o, v| o.checked_mul(v))?;
        let oo = per_spin(&|o, _| o.checked_mul(o))?;
        let vv = per_spin(&|_, v| v.checked_mul(v))?;
        let (o_max, v_max) = (o[ALPHA].max(o[BETA]), v[ALPHA].max(v[BETA]));
        let o_all = o[ALPHA].checked_add(o[BETA])?;

        let kept = oooo
            .checked_add(ooov)?
            .checked_add(oovv.checked_mul(2)?)?
            .checked_add(n.checked_mul(vv.checked_add(ov)?)?)?;
        let preparing = n
            .checked_mul(nmo.checked_mul(nmo)?)?
            .checked_add(n.checked_mul(oo.checked_add(ov)?.checked_add(vv)?)?)?
            .checked_add(t.checked_mul(nbf.checked_mul(nmo)?)?)?
            .checked_add(oovv.checked_mul(3)?)?;
        let residual = oovv
            .checked_mul(16)?
            .checked_add(ooov.checked_mul(4)?)?
            .checked_add(oooo.checked_mul(3)?)?
            .checked_add(n.checked_mul(ov.checked_mul(4)?.checked_add(oo.checked_mul(2)?)?)?)?
            .checked_add(n)?
            .checked_add(
                n.checked_mul(v_max)?
                    .checked_mul(o_all.checked_mul(o_all)?)?
                    .checked_mul(2)?,
            )?
            .checked_add(
                t.checked_mul(o_max.checked_add(1)?)?
                    .checked_mul(v_max.checked_mul(v_max)?)?,
            )?;
        let same = |spin: usize| -> Option<u128> {
            let singles = o[spin].checked_mul(v[spin])?;
            singles.checked_mul(singles)?.checked_add(singles)
        };
        let stored = same(ALPHA)?.checked_add(same(BETA)?)?.checked_add(
            o[ALPHA]
                .checked_mul(v[ALPHA])?
                .checked_mul(o[BETA].checked_mul(v[BETA])?)?,
        )?;
        let diis = (diis_space as u128)
            .checked_add(1)?
            .checked_mul(2)?
            .checked_mul(stored)?;
        kept.checked_add(preparing.max(residual.checked_add(diis)?))
    };
    count()
        .and_then(mebibytes)
        .ok_or_else(|| QError::InvalidInput {
            field: "corr.uccsd".into(),
            message: "workspace byte count overflow".into(),
        })
}

/// UCCSD on the determinant `reference` describes, from its three-index
/// factors.
///
/// As [`crate::cc::unrestricted::ccsd::run`], the reference need not be a
/// UHF solution: both Fock matrices are kept whole, whether they were built
/// from the factors or supplied, and the result reports how far from
/// canonical UHF the reference was. A mean field asserted canonical is taken
/// on the caller's word. The settings and the result are the dense
/// module's.
///
/// # Errors
/// Returns [`QError::Unsupported`] for factors that are linearly dependent
/// by count and for a problem whose [`workspace_bytes`] is above
/// [`crate::cc::factorized::MAX_WORKSPACE_BYTES`]; [`QError::InvalidInput`]
/// for α and β orbital sets of different shape, inconsistent arrays,
/// orbitals that are not orthonormal, a frozen-core count above either
/// spin's occupation, factors that are not finite, not symmetric, or do not
/// match the basis or their stated origin, a Cholesky threshold out of
/// range, a mean field of the wrong shape, or settings out of range;
/// [`QError::MemoryExceeded`] when the workspace does not fit the budget;
/// [`QError::Numeric`] for a reference that is not an aufbau ground state,
/// for amplitudes that diverge, and for amplitudes that do not converge
/// within `max_iterations`; and [`QError::Cancelled`] on cancellation.
pub fn run(
    ctx: &Ctx,
    reference: &Reference<'_>,
    settings: CcsdSettings,
) -> Result<FactorizedUccsd> {
    let ctx = ctx.child("corr/uccsd/factorized");
    ctx.check_cancelled()?;
    check_settings(settings)?;
    let shape = super::shape(reference, settings.frozen_core)?;
    let bytes = workspace_bytes(
        Dimensions::of(&shape, &reference.factors),
        settings.diis_space,
        rayon::current_num_threads(),
    )?;
    super::check_ceiling("CCSD", &shape, reference.factors.vectors, bytes)?;
    let _workspace = Reservation::new(&ctx, bytes)?;
    let (sys, factored) = super::prepare_ccsd(&ctx, reference, shape)?;
    let Some(factored) = factored else {
        let ccsd = dense::uncorrelated(&sys);
        let factorization = super::measure(reference, &shape, ccsd.amplitudes());
        return Ok(FactorizedUccsd {
            ccsd,
            factorization,
        });
    };
    let mut ccsd = dense::iterate(&ctx, &sys, settings, Virtuals::Factored(&factored))?;
    let factorization = super::measure(reference, &shape, ccsd.amplitudes());
    ccsd.budget.push(factorization.error_term());
    Ok(FactorizedUccsd {
        ccsd,
        factorization,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cc::factorized::MAX_WORKSPACE_BYTES;
    use crate::cc::unrestricted::ccsd as dense_ccsd;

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
    fn the_workspace_is_a_whole_number_of_mebibytes_and_has_no_quartic_virtual_term() {
        let small = workspace_bytes(dimensions([1, 1], [1, 1]), 8, 1).expect("small");
        assert_eq!(small, 1 << 20);
        // With the vector count held fixed nothing is cubic in v — no
        // ⟨ma‖ef⟩ block, no v⁴ block — so doubling v at most quadruples the
        // count.
        let fixed = |v: usize| Dimensions {
            vectors: 100,
            ..dimensions([5, 4], [v, v + 1])
        };
        let one = workspace_bytes(fixed(200), 8, 1).expect("v = 200");
        let two = workspace_bytes(fixed(400), 8, 1).expect("v = 400");
        assert!(two <= 4 * one + (1 << 20), "{one} -> {two}");
        assert!(two < 8 * 400_u64.pow(4));
        assert_eq!(
            workspace_bytes(dimensions([usize::MAX / 8, 1], [usize::MAX / 8, 1]), 8, 1)
                .expect_err("overflow")
                .code(),
            "INVALID_INPUT"
        );
    }

    /// Where the dense unrestricted form stops, at 96 orbitals per spin,
    /// this one needs less; and the ceiling admits what the documentation of
    /// the method card states.
    #[test]
    fn the_ceiling_is_above_the_dense_one() {
        for (o, v) in [([5, 4], [91, 92]), ([9, 8], [87, 88]), ([17, 16], [79, 80])] {
            let dense = dense_ccsd::workspace_bytes(o, v, 8).expect("dense");
            let here = workspace_bytes(dimensions(o, v), 8, 8).expect("factorised");
            assert!(here < dense, "{o:?}: {here} against {dense}");
        }
        let largest = |o: usize| {
            (1..2000)
                .take_while(|&v| {
                    workspace_bytes(dimensions([o + 1, o], [v, v + 1]), 8, 8).expect("count")
                        <= MAX_WORKSPACE_BYTES
                })
                .last()
                .expect("one virtual fits")
        };
        // With N = 4 nmo, eight DIIS vectors and eight threads; the dense
        // form's 96 orbitals leave 91, 87 and 79 virtuals beside these.
        let found: Vec<usize> = [4, 8, 16].into_iter().map(largest).collect();
        println!("largest admitted alpha v for beta o = 4, 8, 16: {found:?}");
        assert_eq!(found, [285, 181, 95]);
    }
}
