//! Exact source-bound infinite-group inclusion under an origin shift only.
#[cfg(test)]
mod tests;
mod transport;

use super::{Form, math};
use crate::{lattice::invalid, origin::exact::inclusion};
use qemicore_common::{QError, Result, ctx::Ctx};

/// Native full-lattice, supplied-basis directional-containment policy.
pub const METHOD: &str = "native-source-bound-affine-containment/1";

/// Positive explicit whole-comparison ceilings, including nested origin work.
#[derive(Debug, Clone, Copy)]
pub struct Limits {
    /// Visited source/target point-rotation pairs, including matching pairs.
    pub max_rotation_tests: u64,
    /// Complete target translation quotient in the source supplied lattice.
    pub max_cosets: u64,
    /// Existing-coset comparisons in the complete integer-generator closure.
    pub max_coset_pair_tests: u64,
    /// All matched-point/coset operations emitted for exact inclusion.
    pub max_expanded_operations: u64,
    /// Whole-call input, origin-candidate and exact matching pair ceilings.
    pub origin: inclusion::Limits,
}

/// Actual work; no fitting iterations, classification or resolver work is repeated.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Work {
    /// Source/target point-rotation comparisons visited.
    pub rotation_tests: u64,
    /// Exactly three generated candidates per coset after completed closure.
    pub coset_generations: u64,
    /// Existing-coset equality comparisons, including found members.
    pub coset_pair_tests: u64,
    /// Complete emitted matched-point/coset operations.
    pub expanded_operations: u64,
    /// Nested exact origin candidates, zero for earlier exclusions.
    pub origin_candidates: u64,
    /// Nested input-separation and exact matching pairs.
    pub origin_pair_tests: u64,
}

/// Completed algebraic result, never physical fitting or site-action equivalence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Outcome {
    /// A source full-translation generator is not in the target lattice.
    LatticeNotIncluded,
    /// A source point rotation is absent from the target in the shared coordinates.
    RotationNotIncluded,
    /// Complete directional inclusion search in source supplied coordinates.
    /// `included_at: None` means exact absence, never a resource failure.
    OriginSearch(inclusion::Search),
}

/// Fixed-size comparison retaining both immutable original candidate lineages.
#[derive(Debug)]
pub struct Containment<'forms, 'input, 'storage> {
    source: &'forms Form<'input, 'storage>,
    target: &'forms Form<'input, 'storage>,
    outcome: Outcome,
    group_index: Option<u64>,
    work: Work,
}
impl Containment<'_, '_, '_> {
    /// Original source form; returned origins use its supplied primitive basis.
    pub fn source(&self) -> &Form<'_, '_> {
        self.source
    }
    /// Original target form with all source-observation and group lineage.
    pub fn target(&self) -> &Form<'_, '_> {
        self.target
    }
    /// Completed algebraic relation, not a physical winner.
    pub fn outcome(&self) -> Outcome {
        self.outcome
    }
    /// Exact target/source infinite-group index, only for verified inclusion.
    /// One means origin-conjugate equality; greater than one means proper inclusion.
    pub fn group_index(&self) -> Option<u64> {
        self.group_index
    }
    /// Actual comparison work, excluding construction of the borrowed forms.
    pub fn work(&self) -> Work {
        self.work
    }
}

/// Decide source-to-target infinite affine-group inclusion up to an origin shift.
///
/// Recheck common source identity. Test full translation-lattice inclusion, then
/// compare target canonical Q to bounded source-supplied R using `Q*M=M*R`.
/// Generate the complete target translation quotient modulo the source supplied
/// lattice, pull every matching point/coset into that basis, and run exact origin
/// inclusion. Subtract a returned origin from source supplied coordinates.
/// Large canonical rotations are never narrowed into the origin matcher.
///
/// Scratch admits `128*(q+source_point_count+expanded_operations+1)+4096` bytes,
/// plus independent nested inclusion admission. Inputs are borrowed separately.
/// Output retains no dynamic storage. Fixed-size matrix and identity checks,
/// sorting and original form preparation are additional to reported work.
///
/// # Errors
/// Invalid positive controls/source binding, inconsistent identities, unsupported
/// integer/denominator domains, work/memory exhaustion and cancellation return no
/// partial relation. Exact non-inclusion is not physical infeasibility. Inclusion
/// alone does not equate site actions, reuse a fit or discard unresolved competitors.
pub fn run<'forms, 'input, 'storage>(
    ctx: &Ctx,
    source: &'forms Form<'input, 'storage>,
    target: &'forms Form<'input, 'storage>,
    limits: Limits,
) -> Result<Containment<'forms, 'input, 'storage>> {
    let child = ctx.child("symmetry/affine_containment");
    child.check_cancelled()?;
    validate(limits)?;
    if source.source_hash() != target.source_hash() {
        return Err(failure("forms must bind the same original source"));
    }
    if source.rotations().len() > limits.origin.max_source_operations {
        return Err(exhausted("source operation ceiling"));
    }
    let a = transport::Input::of_form(source);
    let b = transport::Input::of_form(target);
    let mut work = Work::default();
    let mut group_index = None;
    let outcome = if let Some(frame) = transport::Frame::new(a, b)? {
        if let Some(expanded) = transport::run(&child, a, b, &frame, limits, &mut work)? {
            let search = inclusion::run(
                &child,
                crate::origin::exact::Operations {
                    rotations: source.rotations(),
                    numerators: source.translation_numerators(),
                    denominator: source.denominator(),
                },
                crate::origin::exact::Operations {
                    rotations: &expanded.rotations,
                    numerators: &expanded.numerators,
                    denominator: expanded.denominator,
                },
                limits.origin,
            )?;
            work.origin_candidates = search.candidates;
            work.origin_pair_tests = search.pair_tests;
            if search.included_at.is_some() {
                group_index = Some(expanded.group_index);
            }
            Outcome::OriginSearch(search)
        } else {
            Outcome::RotationNotIncluded
        }
    } else {
        Outcome::LatticeNotIncluded
    };
    let out = Containment {
        source,
        target,
        outcome,
        group_index,
        work,
    };
    child.progress(None, None, Some(1.));
    child.check_cancelled()?;
    Ok(out)
}

pub(in crate::symmetry) fn validate(l: Limits) -> Result<()> {
    if l.max_rotation_tests == 0
        || l.max_cosets == 0
        || l.max_coset_pair_tests == 0
        || l.max_expanded_operations == 0
        || l.origin.max_source_operations == 0
        || l.origin.max_target_operations == 0
        || l.origin.max_candidates == 0
        || l.origin.max_pair_tests == 0
    {
        return Err(failure("all original ceilings must be positive"));
    }
    Ok(())
}
fn charge(counter: &mut u64, ceiling: u64) -> Result<()> {
    if *counter >= ceiling {
        return Err(exhausted("comparison work ceiling"));
    }
    *counter += 1;
    Ok(())
}
fn failure(message: &str) -> QError {
    invalid("symmetry.affine_containment", message)
}
fn exhausted(message: &str) -> QError {
    QError::Unsupported {
        what: format!("source-bound affine containment: {message}"),
        hint: None,
    }
}
