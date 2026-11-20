//! Closed-shell CCSD from three-index factors.
//!
//! The amplitude equations are those of [`crate::cc::ccsd`], and not a copy
//! of them: the same function evaluates the right-hand sides, term for term,
//! and the same loop converges them. What differs is where the integrals
//! come from. Every block with at most two virtual indices is assembled
//! once from the factors, `(pq|rs) = Σ_Q B^Q_pq B^Q_rs`, and stored. The
//! terms that read a block with more are evaluated from the factors
//! themselves, in private helper modules: the particle–particle ladder from
//! `B^Q_ac` a virtual pair at a time, and the six terms that read `(ia|bc)`
//! through singles-dressed three-index intermediates, one of them a `(kc|bd)`
//! slab per virtual `b`. Neither the `v⁴` block nor the `o·v³` block exists,
//! and nor does the `nbf⁴` atomic-orbital array: the factors are transformed
//! directly.
//!
//! With factors that reproduce the integrals to rounding this is the dense
//! result — tested to `1e-9` Eh in the energy and `1e-8` in every amplitude,
//! and measured at `1e-15` and `6e-14`. With coarser factors it is CCSD of
//! the Hamiltonian they describe.
//!
//! # Cost
//!
//! For `o` correlated occupied and `v` virtual orbitals over `N` vectors:
//!
//! - once: the transformation `O(N·nbf²·nmo)` and the blocks, the largest
//!   `(ij|ab)` and `(ia|jb)` at `O(N·o²v²)`;
//! - per iteration: the ladder, `½ N v⁴ + ½ o² v⁴`; the `(kc|bd)` slabs,
//!   `N·o·v³ + o³v³`, which is the `(ia|bc)` assembly repeated; the other
//!   singles-dressed terms, `O(N·o²v²)`; and everything else the dense
//!   iteration does, `O(o³v³)`.
//!
//! # Memory, and the ceiling it sets
//!
//! [`workspace_bytes`] is what is reserved, and [`MAX_WORKSPACE_BYTES`] is
//! the most it may be. Nothing with three or four virtual indices is held:
//! the large terms are the thirty-eight arrays of `o²v²` the shared
//! iteration and its DIIS history hold, the factors `N·v²` and `N·o·v`, and
//! `N·nmo²` while the factors are transformed. With `N = 4·nmo`, eight DIIS
//! vectors and eight threads the ceiling admits `v` up to 350 virtual
//! orbitals beside 4 correlated occupied ones, 345 beside 8, 213 beside 16
//! and 109 beside 32 — against 289, 225, 160 and 99 while the `(ia|bc)`
//! block was stored, and 124, 120, 112 and 96 for the dense form's 128
//! orbitals. With few occupied orbitals the transformed factors, `N·nmo²`,
//! now bind first; with many, the `o²v²` arrays do.
//!
//! The `o²v²` arrays are the size of the unknowns: `t_ij^ab` itself, the
//! residual it is updated from, and the integrals `(ia|jb)` and `(ij|ab)`
//! that enter linearly beside it. A four-index array in its indices, but not
//! the `n⁴` of the default-path rule, which is about arrays larger
//! than the amplitudes — `nbf⁴`, `v⁴`, `o·v³`: no canonical CCSD holds
//! less than its amplitudes, and storing fewer of them is what a local
//! (pair-natural-orbital) treatment is for.
//!
//! [`MAX_WORKSPACE_BYTES`]: super::MAX_WORKSPACE_BYTES

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_tensor::workspace::Reservation;

use super::super::ccsd::{self as dense, CcsdResult, CcsdSettings, Virtuals};
use super::super::system;
use super::{Dimensions, Factorization, Reference};

/// A CCSD result and what its factors say about themselves.
#[derive(Debug, Clone)]
pub struct FactorizedCcsd {
    /// The CCSD result, in the dense module's own type; its budget carries
    /// the factorisation term beside the method and convergence terms.
    pub ccsd: CcsdResult,
    /// The factors' own error measure, evaluated at the converged
    /// amplitudes.
    pub factorization: Factorization,
}

/// Peak storage a factorised CCSD calculation is admitted for, in bytes.
///
/// In doubles, for `o` correlated occupied and `v` virtual orbitals, `N`
/// vectors and `t` threads:
///
/// - kept throughout: the blocks `o⁴ + o³v + 2o²v²` and the factors the
///   virtual-heavy terms read, `N·v² + N·o·v`;
/// - while preparing: the transformed factors `N·nmo²`, the three blocks
///   copied out of them `N·(o² + o·v + v²)`, and `t·nbf·nmo` of scratch;
/// - while iterating: one evaluation of the residual — the iteration's
///   arrays and contraction temporaries `20 o²v² + 6 o³v + 3 o⁴`, the
///   singles-dressed factors and their temporaries `4 N·o·v + N·o² + N`,
///   and per thread a ladder slice and a `(kc|bd)` slab, `t (v² + o·v²)` —
///   and the DIIS history (`2 (diis_space + 1)(o·v + o²v²)`).
///
/// The larger of the last two is added to the first and rounded up to a
/// mebibyte. The caller's factors are additional.
///
/// # Errors
/// Returns [`QError::InvalidInput`] if the count overflows.
pub fn workspace_bytes(dimensions: Dimensions, diis_space: usize, threads: usize) -> Result<u64> {
    let count = || -> Option<u128> {
        let parts = parts(dimensions, threads)?;
        let (o, v) = (
            dimensions.active_occupied as u128,
            dimensions.virtuals as u128,
        );
        let amplitudes = o
            .checked_mul(v)?
            .checked_add(o.checked_mul(o)?.checked_mul(v.checked_mul(v)?)?)?;
        let diis = (diis_space as u128)
            .checked_add(1)?
            .checked_mul(2)?
            .checked_mul(amplitudes)?;
        parts
            .kept
            .checked_add(parts.preparing.max(parts.residual.checked_add(diis)?))
    };
    count()
        .and_then(system::mebibytes)
        .ok_or_else(|| QError::InvalidInput {
            field: "corr.ccsd".into(),
            message: "workspace byte count overflow".into(),
        })
}

/// The three parts of the factorised CCSD workspace, in doubles, before
/// the DIIS history: what is kept throughout, what preparing the blocks
/// holds, and what one evaluation of the residual holds. Shared with the
/// factorised excited states, which evaluate the same residual.
pub(in crate::cc) struct Parts {
    /// The blocks and the factors the virtual-heavy terms read.
    pub(in crate::cc) kept: u128,
    /// The transformed factors, the blocks copied out of them, and scratch.
    pub(in crate::cc) preparing: u128,
    /// One residual evaluation.
    pub(in crate::cc) residual: u128,
}

/// [`Parts`] for `dimensions` on `threads` threads, or `None` on overflow.
pub(in crate::cc) fn parts(dimensions: Dimensions, threads: usize) -> Option<Parts> {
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
    let (o2, v2) = (o.checked_mul(o)?, v.checked_mul(v)?);
    let o2v2 = o2.checked_mul(v2)?;
    let ov = o.checked_mul(v)?;
    let o3v = o2.checked_mul(ov)?;
    let o4 = o2.checked_mul(o2)?;
    let nov = n.checked_mul(ov)?;
    let kept = o4
        .checked_add(o3v)?
        .checked_add(o2v2.checked_mul(2)?)?
        .checked_add(n.checked_mul(v2)?)?
        .checked_add(nov)?;
    let preparing = n
        .checked_mul(nmo.checked_mul(nmo)?)?
        .checked_add(n.checked_mul(o2.checked_add(ov)?.checked_add(v2)?)?)?
        .checked_add(t.checked_mul(nbf.checked_mul(nmo)?)?)?;
    let residual = o2v2
        .checked_mul(20)?
        .checked_add(o3v.checked_mul(6)?)?
        .checked_add(o4.checked_mul(3)?)?
        .checked_add(nov.checked_mul(4)?)?
        .checked_add(n.checked_mul(o2)?)?
        .checked_add(n)?
        .checked_add(t.checked_mul(v2.checked_add(ov.checked_mul(v)?)?)?)?;
    Some(Parts {
        kept,
        preparing,
        residual,
    })
}

/// Closed-shell CCSD on the determinant `reference` describes, from its
/// three-index factors.
///
/// As [`crate::cc::ccsd::run`], the reference need not be canonical nor
/// satisfy the Brillouin condition when its mean field is built from the
/// factors; when it is asserted canonical, that is taken on the caller's
/// word. The settings and the result are the dense module's.
///
/// # Errors
/// Returns [`QError::Unsupported`] for an open-shell reference, for factors
/// that are linearly dependent by count, and for a problem whose
/// [`workspace_bytes`] is above [`super::MAX_WORKSPACE_BYTES`];
/// [`QError::InvalidInput`] for inconsistent arrays, orbitals that are not
/// orthonormal, factors that are not finite, not symmetric, or do not match
/// the basis or their stated origin, a Cholesky threshold out of range, or
/// settings out of range; [`QError::MemoryExceeded`] when the workspace does
/// not fit the budget; [`QError::Numeric`] for a reference that is not an
/// aufbau ground state, for amplitudes that diverge, and for amplitudes that
/// do not converge within `max_iterations` — the message then carries the
/// iteration history; and [`QError::Cancelled`] on cancellation.
pub fn run(ctx: &Ctx, reference: &Reference<'_>, settings: CcsdSettings) -> Result<FactorizedCcsd> {
    let ctx = ctx.child("corr/ccsd/factorized");
    ctx.check_cancelled()?;
    dense::check_settings(settings)?;
    let shape = super::shape(reference, settings.frozen_core)?;
    let bytes = workspace_bytes(
        Dimensions::of(&shape, &reference.factors),
        settings.diis_space,
        rayon::current_num_threads(),
    )?;
    super::check_ceiling("CCSD", &shape, reference.factors.vectors, bytes)?;
    let _workspace = Reservation::new(&ctx, bytes)?;
    let (sys, factored) = super::prepare_ccsd(&ctx, reference, shape)?;
    let mut ccsd = if shape.o == 0 {
        dense::uncorrelated(&sys)
    } else {
        dense::iterate(&ctx, &sys, settings, Virtuals::Factored(&factored))?
    };
    let factorization = super::measure(reference, &shape, &ccsd.t1, &ccsd.t2);
    if shape.o > 0 {
        ccsd.budget.push(factorization.error_term());
    }
    Ok(FactorizedCcsd {
        ccsd,
        factorization,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cc::ccsd as dense_ccsd;
    use crate::cc::factorized::MAX_WORKSPACE_BYTES;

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
    fn the_workspace_is_a_whole_number_of_mebibytes_and_has_no_quartic_virtual_term() {
        let small = workspace_bytes(dimensions(1, 1), 8, 1).expect("small");
        assert_eq!(small, 1 << 20);
        // Doubling the virtual space multiplies a v⁴ term by sixteen; the
        // largest term here is cubic in v.
        let one = workspace_bytes(dimensions(4, 100), 8, 1).expect("v = 100");
        let two = workspace_bytes(dimensions(4, 200), 8, 1).expect("v = 200");
        assert!(two < 9 * one, "{one} -> {two}");
        assert!(two < 8 * 200_u64.pow(4));
        // With the vector count held fixed nothing is cubic in v either — no
        // (ia|bc) block, no o·v³ temporary — so doubling v at most quadruples
        // the count; the o·v³ terms charged while that block was stored made
        // the same step a factor of 7.3.
        let fixed = |v: usize| Dimensions {
            vectors: 100,
            ..dimensions(4, v)
        };
        let one = workspace_bytes(fixed(200), 8, 1).expect("v = 200");
        let two = workspace_bytes(fixed(400), 8, 1).expect("v = 400");
        assert!(two <= 4 * one, "{one} -> {two}");
        assert_eq!(
            workspace_bytes(dimensions(usize::MAX / 8, usize::MAX / 8), 8, 1)
                .expect_err("overflow")
                .code(),
            "INVALID_INPUT"
        );
    }

    /// The figures the module documentation states for the ceiling, and the
    /// dense form's for comparison.
    #[test]
    fn the_ceiling_admits_the_virtual_spaces_the_documentation_states() {
        let largest = |o: usize| {
            (1..2000)
                .take_while(|&v| {
                    workspace_bytes(dimensions(o, v), 8, 8).expect("count") <= MAX_WORKSPACE_BYTES
                })
                .last()
                .expect("one virtual fits")
        };
        let found: Vec<usize> = [4, 8, 16, 32].into_iter().map(largest).collect();
        println!("largest admitted v for o = 4, 8, 16, 32: {found:?}");
        assert_eq!(found, [350, 345, 213, 109]);
        // At the dense ceiling of 128 orbitals the dense form needs more than
        // this one does for the same problem.
        for o in [4, 8, 16, 32] {
            let v = 128 - o;
            let dense = dense_ccsd::workspace_bytes(o, v, 8).expect("dense");
            let here = workspace_bytes(dimensions(o, v), 8, 8).expect("factorised");
            assert!(here < dense, "o={o}: {here} against {dense}");
        }
    }
}
