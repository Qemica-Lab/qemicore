//! Exact directional origin inclusion, separate from equality and physical fitting.
#[cfg(test)]
mod tests;

use super::{Operations, Origin, Work, canonical, math, select, unresolved};
use crate::{crystal::admit, lattice::invalid};
use qemicore_common::{Result, ctx::Ctx};

/// Native exact directional operation-set inclusion policy.
pub const METHOD: &str = "native-exact-origin-inclusion/1";

/// Positive explicit ceilings; no implicit operation-count or search defaults.
#[derive(Debug, Clone, Copy)]
pub struct Limits {
    /// Maximum supplied source operation count.
    pub max_source_operations: usize,
    /// Maximum supplied target operation count, including all extra alternatives.
    pub max_target_operations: usize,
    /// Complete candidate tests, including zero and repeated origins.
    pub max_candidates: u64,
    /// All duplicate-validation and matching pair visits, globally shared.
    pub max_pair_tests: u64,
}

/// Completed exact inclusion search, not physical validity or group maximality.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Search {
    /// First verified origin, or absence after complete exact search.
    pub included_at: Option<Origin>,
    /// Rank of source `R-I` rows; remaining directions are free.
    pub constraint_rank: usize,
    /// Complete candidate origins tested, including zero and repeated candidates.
    pub candidates: u64,
    /// Actual input-separation and matching pair visits.
    pub pair_tests: u64,
}

/// Find an origin making every source operation a member of the target set.
///
/// Subtract the returned origin from source coordinates, so
/// `t_target = t_source + (R-I)*origin` modulo integers. Extra target operations
/// are allowed. The sets must be nonempty and individually duplicate-free, in
/// one common periodic basis. Group closure and physical validity are not inferred.
/// Explicit size ceilings permit expanded sets larger than the equality API's
/// 384-operation domain. Unimodular rotation coefficients remain bounded by 1024.
///
/// Reuse canonical rational copies, source independent rows, complete same-rotation
/// target/image enumeration and checked integer Cramer solves. Test every source
/// operation for every proposed origin. Origin conjugation preserves distinct
/// affine operations, so these memberships establish injection without a greedy
/// assignment or a target-sized used mask. No floating translation arithmetic.
/// Scratch admits `192*(source_count+target_count)+4096` bytes, separately from
/// borrowed input storage. Output is fixed-size metadata without retained storage.
///
/// # Errors
/// Zero controls, malformed/duplicate operations and invalid rotations are input
/// errors. Size/work ceilings and integer overflow are unresolved outer errors,
/// as are memory admission and cancellation. Completed absence means only exact
/// origin non-inclusion, not physical infeasibility or a basis-change exclusion.
pub fn run(
    ctx: &Ctx,
    source: Operations<'_>,
    target: Operations<'_>,
    limits: Limits,
) -> Result<Search> {
    let child = ctx.child("origin/exact_inclusion");
    child.check_cancelled()?;
    let count = validate(source, target, limits)?;
    let _storage = admit(&child, count, 192)?;
    let denominator = math::lcm(
        i128::from(source.denominator),
        i128::from(target.denominator),
    )?;
    let mut work = Work::for_inclusion(
        &child,
        super::Limits {
            max_candidates: limits.max_candidates,
            max_pair_tests: limits.max_pair_tests,
        },
        denominator,
    );
    let source = canonical(source, &mut work)?;
    let target = canonical(target, &mut work)?;
    let system = select(&child, &source)?;
    let mut included_at = None;
    if source.len() <= target.len() {
        included_at = work.test(&source, &target, [0; 3], 1)?;
        if included_at.is_none() && system.rank() != 0 {
            included_at = work.enumerate(&source, &target, &system, &mut [0; 3], 0)?;
        }
    }
    let out = Search {
        included_at,
        constraint_rank: system.rank(),
        candidates: work.candidates,
        pair_tests: work.pair_tests,
    };
    child.progress(None, None, Some(1.));
    child.check_cancelled()?;
    Ok(out)
}

fn validate(source: Operations<'_>, target: Operations<'_>, limits: Limits) -> Result<usize> {
    if limits.max_source_operations == 0
        || limits.max_target_operations == 0
        || limits.max_candidates == 0
        || limits.max_pair_tests == 0
    {
        return Err(invalid(
            "origin.exact_inclusion",
            "all original ceilings must be positive",
        ));
    }
    for (input, ceiling) in [
        (source, limits.max_source_operations),
        (target, limits.max_target_operations),
    ] {
        if input.rotations.is_empty()
            || input.rotations.len() != input.numerators.len()
            || input.denominator == 0
        {
            return Err(invalid(
                "origin.exact_inclusion",
                "expected nonempty paired operations and positive denominator",
            ));
        }
        if input.rotations.len() > ceiling {
            return Err(unresolved("inclusion operation-count ceiling"));
        }
    }
    source
        .rotations
        .len()
        .checked_add(target.rotations.len())
        .ok_or_else(|| unresolved("inclusion scratch size overflow"))
}
