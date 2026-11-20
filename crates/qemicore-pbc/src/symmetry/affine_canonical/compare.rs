//! Exact origin equivalence of source-bound groups across supplied frames.
mod expand;
#[cfg(test)]
mod tests;

use super::Form;
use crate::{lattice::invalid, origin::exact};
use qemicore_common::{QError, Result, ctx::Ctx};

/// Version of the native full-lattice/pullback comparison policy.
pub const METHOD: &str = "native-source-bound-affine-comparison/1";

/// Positive explicit controls, also required for immediate exact exclusions.
#[derive(Debug, Clone, Copy)]
pub struct Limits {
    /// Visited sorted canonical rotation pairs, including a first unequal pair.
    pub max_rotation_tests: u64,
    /// Complete target expansion in the source supplied primitive basis.
    pub max_expanded_operations: u64,
    /// Unchanged whole-search limits for the native exact origin matcher.
    pub origin: exact::Limits,
}

/// Completed algebraic outcome, never a physical fitting or selection result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Outcome {
    /// Different full source-relative translation lattices, not just indices.
    DifferentLattice,
    /// Different point-rotation sets in the same full primitive basis.
    DifferentRotations,
    /// Exact search in the source form's supplied primitive coordinates.
    /// `None` means exhaustive absence; errors never produce this outcome.
    OriginSearch(exact::Search),
}

/// Actual comparison work; creating the borrowed forms is separately accounted.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Work {
    /// Sorted canonical rotation pairs visited.
    pub rotation_tests: u64,
    /// Target point/kernel cosets constructed, zero for early exclusions.
    pub expanded_operations: u64,
    /// Actual nested origin candidates, zero if no origin search was needed.
    pub origin_candidates: u64,
    /// Actual nested validation/matching visits, zero without an origin search.
    pub origin_pair_tests: u64,
}

/// Fixed-size comparison retaining both original candidate/group lineages.
#[derive(Debug)]
pub struct Comparison<'forms, 'input, 'storage> {
    source: &'forms Form<'input, 'storage>,
    target: &'forms Form<'input, 'storage>,
    outcome: Outcome,
    work: Work,
}

impl Comparison<'_, '_, '_> {
    /// Original source form; any returned origin uses its supplied frame.
    pub fn source(&self) -> &Form<'_, '_> {
        self.source
    }
    /// Original target form, including all source observations and group identity.
    pub fn target(&self) -> &Form<'_, '_> {
        self.target
    }
    /// Completed exact group comparison, not site-action/geometry equivalence.
    pub fn outcome(&self) -> Outcome {
        self.outcome
    }
    /// Actual work, excluding prior form construction and fixed-size preparation.
    pub fn work(&self) -> Work {
        self.work
    }
}

/// Compare canonical forms with the same unchanged original source identity.
///
/// Compare full lattices and canonical rotations exactly. For equal sets,
/// pull the target point quotient into the source's supplied primitive basis
/// and add the source translation kernel, then reuse the exact origin matcher.
/// This avoids narrowing canonical rotations that exceed the input bound 1024.
/// Subtract a returned origin from source supplied-primitive coordinates;
/// it is not expressed in original-source or full-canonical coordinates.
///
/// Expansion admits `128*(m_source+1)+4096` scratch bytes, plus the nested
/// matcher's independent admission. Output only borrows existing forms, without
/// a retained allocation. Their preparation costs/storage are additional;
/// hashing, resolution and canonicalization are not repeated here. Fixed-size
/// identity/denominator checks are additional to the declared work counters.
/// No physical winner, site-action equivalence, fitting-feasibility certificate
/// or permission to discard unresolved competitors follows from this result.
///
/// # Errors
/// Invalid source binding/controls, inconsistent exact identities, nonexact
/// division, overflow, work/memory exhaustion and cancellation return no partial
/// comparison. Neither those errors nor input refusal mean non-equivalence.
pub fn run<'forms, 'input, 'storage>(
    ctx: &Ctx,
    source: &'forms Form<'input, 'storage>,
    target: &'forms Form<'input, 'storage>,
    limits: Limits,
) -> Result<Comparison<'forms, 'input, 'storage>> {
    let child = ctx.child("symmetry/affine_compare");
    child.check_cancelled()?;
    if limits.max_rotation_tests == 0
        || limits.max_expanded_operations == 0
        || limits.origin.max_candidates == 0
        || limits.origin.max_pair_tests == 0
    {
        return Err(failure("work ceilings must be positive"));
    }
    if source.source_hash() != target.source_hash() {
        return Err(failure("forms must have the same original source identity"));
    }
    let mut work = Work::default();
    let outcome = if source.index() != target.index() || source.numerator() != target.numerator() {
        Outcome::DifferentLattice
    } else if !same_rotations(&child, source, target, limits.max_rotation_tests, &mut work)? {
        Outcome::DifferentRotations
    } else {
        let expanded = expand::run(
            &child,
            expand::Input::of_form(source),
            expand::Input::of_form(target),
            limits.max_expanded_operations,
        )?;
        work.expanded_operations = expanded.operations;
        let search = exact::run(
            &child,
            exact::Operations {
                rotations: source.rotations(),
                numerators: source.translation_numerators(),
                denominator: source.denominator(),
            },
            exact::Operations {
                rotations: &expanded.rotations,
                numerators: &expanded.numerators,
                denominator: expanded.denominator,
            },
            limits.origin,
        )?;
        work.origin_candidates = search.candidates;
        work.origin_pair_tests = search.pair_tests;
        Outcome::OriginSearch(search)
    };
    let out = Comparison {
        source,
        target,
        outcome,
        work,
    };
    child.progress(None, None, Some(1.));
    child.check_cancelled()?;
    Ok(out)
}

fn same_rotations(
    ctx: &Ctx,
    source: &Form<'_, '_>,
    target: &Form<'_, '_>,
    ceiling: u64,
    work: &mut Work,
) -> Result<bool> {
    let child = ctx.child("rotations");
    if source.point_operations().len() != target.point_operations().len() {
        return Ok(false);
    }
    for (a, b) in source
        .point_operations()
        .iter()
        .zip(target.point_operations())
    {
        child.check_cancelled()?;
        if work.rotation_tests == ceiling {
            return Err(exhausted("rotation comparison ceiling exceeded"));
        }
        work.rotation_tests += 1;
        child.progress(Some(work.rotation_tests), None, None);
        child.check_cancelled()?;
        if a.rotation != b.rotation {
            return Ok(false);
        }
    }
    Ok(true)
}

fn failure(message: &str) -> QError {
    invalid("symmetry.affine_compare", message)
}
fn exhausted(message: &str) -> QError {
    QError::Unsupported {
        what: format!("native affine comparison: {message}"),
        hint: None,
    }
}
