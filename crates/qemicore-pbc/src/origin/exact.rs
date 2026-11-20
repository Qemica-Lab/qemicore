//! Exact same-basis origin congruences for rational affine-operation sets.
//!
//! Unlike the floating matcher, completed absence proves non-equivalence of the
//! supplied exact sets. This does not establish physical symmetry, group closure,
//! fitting infeasibility, a unique origin, or equivalence under a basis change.

pub mod inclusion;
mod math;
mod search;
#[cfg(test)]
mod tests;

use super::linear::System;
use crate::{crystal::admit, lattice::invalid, symmetry::Operation};
use qemicore_common::{QError, Result, ctx::Ctx};
use search::Work;

/// Borrowed exact affine operations in one fully periodic fractional basis.
#[derive(Debug, Clone, Copy)]
pub struct Operations<'a> {
    /// Integer unimodular rotations, with coefficients of magnitude at most 1024.
    pub rotations: &'a [[[i32; 3]; 3]],
    /// Translation numerators; one triple per rotation. Integer images are allowed.
    pub numerators: &'a [[i64; 3]],
    /// Positive common denominator of this input set.
    pub denominator: u32,
}

/// Explicit positive whole-search ceilings. Exhaustion never means non-equivalence.
#[derive(Debug, Clone, Copy)]
pub struct Limits {
    /// Complete candidate tests, including zero and repeated candidates.
    pub max_candidates: u64,
    /// Input separation and matching pair visits, including already-used targets.
    pub max_pair_tests: u64,
}

/// Reduced exact origin in `[0,1)^3`, with a positive common denominator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Origin {
    /// Nonnegative numerators smaller than `denominator`.
    pub numerators: [i128; 3],
    /// Jointly coprime with the three numerators; one for the zero origin.
    pub denominator: i128,
}

/// Completed exact comparison, with actual work rather than requested ceilings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Search {
    /// First verified origin, or exact non-equivalence after complete search.
    pub matched: Option<Origin>,
    /// Rank of all source `R-I` rows; the remaining directions are free.
    pub constraint_rank: usize,
    /// Number of complete candidate origins tested.
    pub candidates: u64,
    /// Number of validation and matching pair visits.
    pub pair_tests: u64,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Op {
    rotation: [[i32; 3]; 3],
    translation: [i128; 3],
}

/// Compare rational operation sets under a common change of origin only.
///
/// Subtract the returned origin from source coordinates:
/// `t_target = t_source + (R-I)*origin` modulo integers. Inputs contain 1--384
/// operations each. They need not be groups; their physical validity and closure
/// are caller responsibilities. Input storage is unchanged. No floating-point
/// translation arithmetic, tolerance, external runtime, or database is used.
///
/// Independent integer rows select candidate origins; all same-rotation target
/// translations and bounded integer images are enumerated. Checked integer
/// Cramer solves set free coordinates to zero. Every candidate is verified by a
/// full exact bijection. Completed enumeration therefore proves absence, while
/// reaching a work ceiling does not. The returned origin need not be unique.
/// Scratch admission is `192*(source_count+target_count)+4096` bytes, below the
/// shared small-reservation threshold. Output owns no dynamic storage.
///
/// # Errors
/// Malformed or duplicate operations and zero controls are invalid input.
/// Arithmetic overflow and work exhaustion are `UNSUPPORTED`; cancellation and
/// workspace admission errors propagate. None of these returns a partial result.
pub fn run(
    ctx: &Ctx,
    source: Operations<'_>,
    target: Operations<'_>,
    limits: Limits,
) -> Result<Search> {
    let child = ctx.child("origin/exact");
    child.check_cancelled()?;
    if limits.max_candidates == 0 || limits.max_pair_tests == 0 {
        return Err(invalid("origin.exact.limits", "zero work ceiling"));
    }
    for input in [source, target] {
        if input.rotations.is_empty()
            || input.rotations.len() > 384
            || input.rotations.len() != input.numerators.len()
            || input.denominator == 0
        {
            return Err(invalid(
                "origin.exact.operations",
                "expected 1 through 384 paired operations and a positive denominator",
            ));
        }
    }
    let _storage = admit(&child, source.rotations.len() + target.rotations.len(), 192)?;
    let denominator = math::lcm(
        i128::from(source.denominator),
        i128::from(target.denominator),
    )?;
    let mut work = Work::new(&child, limits, denominator);
    let source = canonical(source, &mut work)?;
    let target = canonical(target, &mut work)?;
    let system = select(&child, &source)?;
    let mut matched = None;
    if source.len() == target.len()
        && source
            .iter()
            .zip(&target)
            .all(|(a, b)| a.rotation == b.rotation)
    {
        matched = work.test(&source, &target, [0; 3], 1)?;
        if matched.is_none() && system.rank() != 0 {
            matched = work.enumerate(&source, &target, &system, &mut [0; 3], 0)?;
        }
    }
    let out = Search {
        matched,
        constraint_rank: system.rank(),
        candidates: work.candidates,
        pair_tests: work.pair_tests,
    };
    child.progress(None, None, Some(1.));
    child.check_cancelled()?;
    Ok(out)
}

fn select(ctx: &Ctx, source: &[Op]) -> Result<System> {
    // The selector reads only rotations. Rational translations never enter
    // these constant, unused floating-point adapter fields.
    let mut adapters = Vec::with_capacity(source.len());
    for op in source {
        ctx.check_cancelled()?;
        adapters.push(Operation {
            rotation: op.rotation,
            translation: [0.; 3],
        });
    }
    ctx.check_cancelled()?;
    let system = System::select(&adapters);
    ctx.check_cancelled()?;
    Ok(system)
}

fn canonical(input: Operations<'_>, work: &mut Work<'_>) -> Result<Vec<Op>> {
    let mut out = Vec::with_capacity(input.rotations.len());
    let denominator = i128::from(input.denominator);
    let scale = work.denominator / denominator;
    for (&rotation, &numerators) in input.rotations.iter().zip(input.numerators) {
        work.ctx.check_cancelled()?;
        if rotation.iter().flatten().any(|v| v.unsigned_abs() > 1024)
            || super::linear::determinant(rotation.map(|r| r.map(i64::from))).abs() != 1
        {
            return Err(invalid("origin.exact.operations", "invalid rotation"));
        }
        let mut translation = [0; 3];
        for (t, n) in translation.iter_mut().zip(numerators) {
            *t = math::mul(i128::from(n).rem_euclid(denominator), scale)?;
        }
        let op = Op {
            rotation,
            translation,
        };
        for old in &out {
            work.pair()?;
            if *old == op {
                return Err(invalid(
                    "origin.exact.operations",
                    "duplicate affine operations",
                ));
            }
        }
        out.push(op);
    }
    // In-place heapsort/quicksort needs no additional O(n) allocation.
    out.sort_unstable();
    work.ctx.check_cancelled()?;
    Ok(out)
}

fn unresolved(message: &str) -> QError {
    QError::Unsupported {
        what: format!("exact native origin matching: {message}"),
        hint: None,
    }
}
