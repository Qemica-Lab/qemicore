//! Source-bound primitive candidates across every exact translation-frame outcome.
//! This composes necessary searches, not physical fitting or symmetry selection.
#[cfg(test)]
mod tests;

use super::{action_groups, primitive_search, translation_frame, translation_frames};
use crate::{Crystal, crystal::admit, lattice::invalid};
use qemicore_common::{QError, Result, ctx::Ctx, hash::ContentHash};
use qemicore_tensor::workspace::Reservation;

/// Native all-frame search composition with componentwise aggregate ceilings.
pub const METHOD: &str = "native-source-bound-primitive-searches/1";

/// Aggregate ceilings; none is reset between accepted frames.
#[derive(Debug, Clone, Copy)]
pub struct Limits {
    /// Maximum entries, including exact rejected frames; also bounds metadata.
    pub max_frames: usize,
    /// Total search work, actions and groups over all accepted frames.
    pub search: action_groups::Limits,
}

/// One outcome for one original translation group, in original family order.
#[derive(Debug)]
pub enum Outcome<'ctx> {
    /// Complete necessary candidates; physical feasibility remains unresolved.
    Candidates(Box<primitive_search::Candidates<'ctx>>),
    /// Exact input-frame rejection, without running a primitive search.
    Rejected(translation_frame::Rejection),
}

/// Every outcome, bound by borrow to its original frames and translation actions.
#[derive(Debug)]
pub struct Searches<'input, 'ctx> {
    frames: &'input translation_frames::Frames<'input, 'input>,
    outcomes: Vec<Outcome<'ctx>>,
    work: action_groups::Work,
    actions: usize,
    groups: usize,
    _storage: Reservation<'ctx>,
}

impl Searches<'_, '_> {
    /// Original immutable family, including the precise rejected action groups.
    pub fn frames(&self) -> &translation_frames::Frames<'_, '_> {
        self.frames
    }
    /// Original ordered/unwrapped source identity, not a fitted primitive cell.
    pub fn source_hash(&self) -> ContentHash {
        self.frames.source_hash()
    }
    /// Number of entries, including exact rejections.
    pub fn frame_count(&self) -> usize {
        self.outcomes.len()
    }
    /// Outcome in the unchanged frame order; no ranking or deduplication.
    pub fn outcome(&self, index: usize) -> Option<&Outcome<'_>> {
        self.outcomes.get(index)
    }
    /// Sum of actual search work; preparation, hashing and comparisons are extra.
    pub fn work(&self) -> action_groups::Work {
        self.work
    }
    /// Total retained primitive actions, without deduplication across frames.
    pub fn action_count(&self) -> usize {
        self.actions
    }
    /// Total retained primitive groups, including every nonmaximal group.
    pub fn group_count(&self) -> usize {
        self.groups
    }
}

/// Search every accepted source-bound frame under the original necessary bounds.
///
/// Recheck source identity and inherit settings from the translation search.
/// Pass componentwise remaining ceilings to each primitive search. Retain exact
/// frame rejections in place, charging no search work for them. All unresolved
/// errors propagate; never return a prefix, choose a physical group or infer
/// infeasibility from resource/numerical failure. No geometry or job flag changes.
///
/// Ordinary source hashing precedes retained outer `128*(max_frames+1)+4096`
/// admission. Nested searches retain their existing reservations, based on each
/// remaining action/group ceiling rather than actual counts; their sum can exceed
/// storage estimated from aggregate actual counts. Boxed candidate headers fit
/// the nested 4096-byte lineage allowance. Borrowed inputs keep separate storage.
/// Existing small-reservation exemptions and nested hashing policies apply.
///
/// # Errors
/// Refuses changed/nonbulk sources, invalid original ceilings, checked size
/// overflow, aggregate work/output or memory exhaustion, cancellation and every
/// nested search failure. Positive ceiling exhaustion is `UNSUPPORTED`, not an
/// exact candidate rejection. Cancellation after output construction drops all
/// new storage without releasing the independently borrowed input storage.
pub fn run<'input, 'ctx>(
    ctx: &'ctx Ctx,
    source: &Crystal,
    frames: &'input translation_frames::Frames<'input, 'input>,
    limits: Limits,
) -> Result<Searches<'input, 'ctx>> {
    let child = ctx.child("symmetry/primitive_searches");
    child.check_cancelled()?;
    if limits.max_frames == 0 || !positive(limits.search) {
        return Err(failure("all original ceilings must be positive"));
    }
    if source.periodic() != [true; 3] {
        return Err(failure("requires bulk periodicity"));
    }
    if source.content_hash(&child)? != frames.source_hash() {
        return Err(failure("frame source identity does not match"));
    }
    if frames.group_count() > limits.max_frames {
        return Err(exhausted("aggregate frame ceiling exceeded"));
    }
    let count = limits
        .max_frames
        .checked_add(1)
        .ok_or_else(|| failure("output size overflow"))?;
    let storage = admit(ctx, count, 128)?;
    let mut outcomes = Vec::with_capacity(frames.group_count());
    let mut remaining = limits.search;
    let settings = frames.candidates().groups().settings();
    for index in 0..frames.group_count() {
        child.check_cancelled()?;
        let outcome = match frames
            .outcome(index)
            .ok_or_else(|| failure("frame index is absent"))?
        {
            translation_frame::Candidate::Rejected(reason) => Outcome::Rejected(*reason),
            translation_frame::Candidate::Frame(frame) => {
                if !positive(remaining) {
                    return Err(exhausted(
                        "aggregate search ceiling exhausted before next frame",
                    ));
                }
                let candidates = primitive_search::run(ctx, source, frame, settings, remaining)?;
                debit(&mut remaining, candidates.groups())?;
                Outcome::Candidates(Box::new(candidates))
            }
        };
        outcomes.push(outcome);
        let iteration = u64::try_from(index)
            .ok()
            .and_then(|i| i.checked_add(1))
            .ok_or_else(|| failure("progress count overflow"))?;
        child.progress(Some(iteration), None, None);
        child.check_cancelled()?;
    }
    let out = Searches {
        frames,
        outcomes,
        work: consumed(limits.search, remaining),
        actions: limits.search.actions - remaining.actions,
        groups: limits.search.groups - remaining.groups,
        _storage: storage,
    };
    child.progress(None, None, Some(1.));
    child.check_cancelled()?;
    Ok(out)
}

fn positive(limits: action_groups::Limits) -> bool {
    [
        limits.rotations.vector_trials,
        limits.rotations.rotation_trials,
        limits.site_pairs,
        limits.image_trials,
        limits.bijection_trials,
        limits.extension_trials,
        limits.product_work,
    ]
    .into_iter()
    .all(|value| value > 0)
        && limits.actions > 0
        && limits.groups > 0
}

fn debit(remaining: &mut action_groups::Limits, groups: &action_groups::Groups<'_>) -> Result<()> {
    let work = groups.work();
    for (available, used) in [
        (&mut remaining.rotations.vector_trials, work.vector_trials),
        (
            &mut remaining.rotations.rotation_trials,
            work.rotation_trials,
        ),
        (&mut remaining.site_pairs, work.site_pairs),
        (&mut remaining.image_trials, work.image_trials),
        (&mut remaining.bijection_trials, work.bijection_trials),
        (&mut remaining.extension_trials, work.extension_trials),
        (&mut remaining.product_work, work.product_work),
    ] {
        *available = available
            .checked_sub(used)
            .ok_or_else(|| exhausted("nested work exceeds aggregate remaining ceiling"))?;
    }
    remaining.actions = remaining
        .actions
        .checked_sub(groups.action_count())
        .ok_or_else(|| exhausted("nested actions exceed aggregate remaining ceiling"))?;
    remaining.groups = remaining
        .groups
        .checked_sub(groups.group_count())
        .ok_or_else(|| exhausted("nested groups exceed aggregate remaining ceiling"))?;
    Ok(())
}

// Every remainder starts at the original limit and changes only by checked_sub.
// Differences therefore cannot underflow or overflow, even at u64::MAX.
fn consumed(
    original: action_groups::Limits,
    remaining: action_groups::Limits,
) -> action_groups::Work {
    action_groups::Work {
        vector_trials: original.rotations.vector_trials - remaining.rotations.vector_trials,
        rotation_trials: original.rotations.rotation_trials - remaining.rotations.rotation_trials,
        site_pairs: original.site_pairs - remaining.site_pairs,
        image_trials: original.image_trials - remaining.image_trials,
        bijection_trials: original.bijection_trials - remaining.bijection_trials,
        extension_trials: original.extension_trials - remaining.extension_trials,
        product_work: original.product_work - remaining.product_work,
    }
}

fn failure(message: &str) -> QError {
    invalid("symmetry.primitive_searches", message)
}

fn exhausted(message: &str) -> QError {
    QError::Unsupported {
        what: format!("symmetry.primitive_searches: {message}"),
        hint: Some("supply adequate aggregate ceilings; no partial family is returned".into()),
    }
}
