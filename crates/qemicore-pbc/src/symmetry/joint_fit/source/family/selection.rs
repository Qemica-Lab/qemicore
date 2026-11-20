//! Witness-backed symmetry maximality within a complete original candidate family.
mod engine;
mod policy;
#[cfg(test)]
mod tests;

use super::cross::{self, Evidence, Index};
use crate::{Crystal, crystal::admit, lattice::invalid, symmetry::affine_canonical};
use affine_canonical::containment;
use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_tensor::workspace::Reservation;

/// Native strict-containment and common-physical-witness selection policy.
pub const METHOD: &str = "native-witness-backed-symmetry-selection/1";

/// Explicit preparation, matrix and per-comparison limits; no implicit defaults.
#[derive(Debug, Clone, Copy)]
pub struct Limits {
    /// Original frames, including exact rejections.
    pub max_frames: usize,
    /// Original groups, including exact affine collisions.
    pub max_groups: usize,
    /// Aggregate canonical resolver products, not reset between candidates.
    pub max_products: u64,
    /// Aggregate canonical operation-separation pairs.
    pub max_pair_tests: u64,
    /// Complete ordered comparisons, including the diagonal.
    pub max_comparisons: u64,
    /// Explicit limits for EACH comparison, not an aggregate nested-work ceiling.
    pub per_comparison: containment::Limits,
}

/// Actual preparation and nested work, excluding previously constructed evidence.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Work {
    /// Canonical resolver products.
    pub products: u64,
    /// Canonical separation pairs.
    pub pair_tests: u64,
    /// Every ordered comparison, including diagonal self-comparisons.
    pub comparisons: u64,
    /// Sum of actual work from every complete containment call.
    pub containment: containment::Work,
}

/// One exact relation; this alone supplies no physical evidence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Relation {
    /// Exact lattice/rotation/origin outcome.
    pub outcome: containment::Outcome,
    /// Target/source group index only when a common origin was verified.
    pub group_index: Option<u64>,
    /// Actual work of this comparison, included in the aggregate.
    pub work: containment::Work,
}

/// One faithful candidate; rejected entries remain in the borrowed Evidence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Candidate {
    /// Original frame/group position, never a rank.
    pub index: Index,
    /// At least one unchanged donor has a positive target-validation receipt.
    pub witnessed: bool,
    /// First witnessed strict supergroup, if any; not a physical rejection.
    pub dominated_by: Option<Index>,
}

/// Complete selection policy outcome, distinct from outer computational errors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Decision {
    /// No faithful candidates; not a physical infeasibility certificate.
    NoCandidates,
    /// An undominated candidate still has no positive physical receipt.
    Unresolved,
    /// Witnessed undominated candidates have inequivalent affine groups.
    AmbiguousGroups,
    /// Equivalent groups, but no one stored donor validates every frontier member.
    AmbiguousWitnesses,
    /// Deterministic representative of the one witnessed maximal group class.
    /// No nearest/unique-geometry or equivalent-site-action claim is made.
    Selected {
        /// First undominated representation in original order.
        target: Index,
        /// First original donor independently validated against the whole frontier.
        donor: Index,
    },
}

/// Complete matrix and selection retaining every upstream physical branch.
#[derive(Debug)]
pub struct Selection<'e, 'family, 'input, 'fitctx, 'evidctx, 'ctx> {
    evidence: &'e Evidence<'family, 'input, 'fitctx, 'evidctx>,
    candidates: Vec<Candidate>,
    relations: Vec<Relation>,
    frontier: Vec<usize>,
    decision: Decision,
    work: Work,
    _storage: Reservation<'ctx>,
}
impl<'e, 'family, 'input, 'fitctx, 'evidctx> Selection<'e, 'family, 'input, 'fitctx, 'evidctx, '_> {
    /// All original attempts, exact rejections and independent physical receipts.
    pub fn evidence(&self) -> &'e Evidence<'family, 'input, 'fitctx, 'evidctx> {
        self.evidence
    }
    /// Faithful candidates in unchanged frame/group order.
    pub fn candidates(&self) -> &[Candidate] {
        &self.candidates
    }
    /// Every undominated candidate position in [`Self::candidates`].
    pub fn frontier(&self) -> &[usize] {
        &self.frontier
    }
    /// Ordered relation by faithful candidate positions, not frame/group indices.
    pub fn relation(&self, source: usize, target: usize) -> Option<&Relation> {
        let n = self.candidates.len();
        if source >= n || target >= n {
            return None;
        }
        self.relations
            .get(source.checked_mul(n)?.checked_add(target)?)
    }
    /// Complete policy outcome; no geometry is modified.
    pub fn decision(&self) -> Decision {
        self.decision
    }
    /// Existing positive receipt for the chosen representation and common donor.
    pub fn selected_witness(&self) -> Option<&cross::Witness<'_, '_>> {
        let Decision::Selected { target, donor } = self.decision else {
            return None;
        };
        engine::checks(self.evidence, target)
            .ok()?
            .iter()
            .find_map(|check| {
                if let cross::Check::Validated(w) = check {
                    (w.donor() == donor).then_some(w.as_ref())
                } else {
                    None
                }
            })
    }
    /// Actual work, excluding upstream fitting and cross-validation work.
    pub fn work(&self) -> Work {
        self.work
    }
}

/// Select a witnessed symmetry-maximal representative within the supplied family.
///
/// Compare every faithful ordered pair exactly. Only a witnessed strict
/// supergroup can dominate a candidate. Retain unresolved attempts through the
/// Evidence borrow; do not mistake failed validation for infeasibility. Equal
/// groups do not equate site actions: a selected donor must independently validate
/// EVERY undominated representation. First common donor/first representation is
/// deterministic, not a minimum-displacement or unique-geometry optimization.
///
/// Metadata admits `1024*(max_frames+max_groups+max_comparisons+1)+4096` bytes.
/// Canonical storage and nested containment scratch are independently admitted.
/// Temporary forms drop before return. No crystal is cloned or transformed.
/// Each comparison has its own explicit `per_comparison` limits; actual summed
/// work is reported, not mislabelled as using one shared nested-work allowance.
/// Evidence and dominance/common-donor scans are extra size-bounded work.
///
/// # Errors
/// Invalid controls/lineage, changed original source, numerical/integer/domain or
/// work/memory failure and cancellation return no partial matrix or selection.
/// This is not a Hall assignment or ordinary-job automatic fitting adapter.
pub fn run<'e, 'family, 'input, 'fitctx, 'evidctx, 'ctx>(
    ctx: &'ctx Ctx,
    original: &Crystal,
    evidence: &'e Evidence<'family, 'input, 'fitctx, 'evidctx>,
    limits: Limits,
) -> Result<Selection<'e, 'family, 'input, 'fitctx, 'evidctx, 'ctx>> {
    let child = ctx.child("symmetry/source_selection");
    child.check_cancelled()?;
    let units = engine::metadata(limits)?;
    if original.periodic() != [true; 3]
        || original.content_hash(&child)? != evidence.fits().source_hash()
    {
        return Err(failure("requires the unchanged original bulk source"));
    }
    let storage = admit(ctx, units, 1024)?;
    let (mut candidates, expected) = engine::preflight(&child, evidence, limits)?;
    let (relations, work) =
        engine::compare(&child, original, evidence, &candidates, expected, limits)?;
    let (frontier, decision) = policy::run(
        &child,
        &mut candidates,
        &relations,
        evidence.donors(),
        |target, donor| {
            Ok(matches!(
                engine::checks(evidence, target)?.get(donor),
                Some(cross::Check::Validated(_))
            ))
        },
    )?;
    let out = Selection {
        evidence,
        candidates,
        relations,
        frontier,
        decision,
        work,
        _storage: storage,
    };
    child.progress(None, None, Some(1.));
    child.check_cancelled()?;
    Ok(out)
}

pub(in crate::symmetry) fn validate_limits(limits: Limits) -> Result<()> {
    engine::metadata(limits).map(|_| ())
}

fn failure(message: &str) -> QError {
    invalid("symmetry.source_selection", message)
}
fn exhausted(message: &str) -> QError {
    QError::Unsupported {
        what: format!("witness-backed symmetry selection: {message}"),
        hint: None,
    }
}
