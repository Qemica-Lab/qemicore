//! Typed loop exhaustion, never an infeasibility certificate or partial witness.
#[cfg(test)]
mod tests;

use super::{Fitted, Limits, Observation, Settings, evaluate, unresolved};
use crate::{Crystal, symmetry::lifted::SiteImage};
use qemicore_common::{QError, Result, ctx::Ctx};

/// Completed bounded numerical attempt, distinct from an outer execution error.
#[derive(Debug)]
pub enum Attempt<'ctx> {
    /// Existing independently validated witness; not nearest-fit or certified.
    Fitted(Box<Fitted<'ctx>>),
    /// The iteration loop ended without a witness; feasibility remains unknown.
    Unresolved(IterationExhaustion),
}

/// Actual work at loop exhaustion, without best-so-far geometry or certification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IterationExhaustion {
    /// Number of affine candidates checked; equal to the positive iteration limit.
    pub iterations: u32,
    /// Actual initial lifted resolver work, not the caller's product ceiling.
    pub products: u64,
}

// Preserve the legacy text: actual counters are exposed only by the new outcome.
pub(super) fn legacy_error(_: IterationExhaustion) -> QError {
    unresolved("iteration ceiling reached without a validated witness; feasibility unresolved")
}

/// Attempt fitting with every original/additional observation separately bounded.
///
/// Uses the unchanged evaluator of [`super::run_observed`]. Successful witness
/// arithmetic, empty-list behavior, interior-search policy, source ordering and
/// resource admissions remain unchanged. The new enum boxes only the fitted
/// header, within the existing retained 4096-byte allowance. Exhaustion retains
/// only two counters and releases all large storage. A final attempt-stage
/// progress event/check follows construction of either outcome; it signifies
/// completed execution, not a physical feasibility or accuracy certificate.
///
/// # Errors
/// As for [`super::attempt`], every error except exact iteration-loop exhaustion remains
/// an outer error. No string matching, broad error filtering, hidden retry,
/// per-observation tolerance inflation or partial result is used.
pub(super) fn run<'ctx>(
    ctx: &'ctx Ctx,
    crystal: &Crystal,
    rotations: &[[[i32; 3]; 3]],
    images: &[SiteImage],
    observations: &[Observation],
    settings: Settings,
    limits: Limits,
) -> Result<Attempt<'ctx>> {
    let child = ctx.child("symmetry/joint_fit/attempt");
    child.check_cancelled()?;
    let out = match evaluate(
        ctx,
        crystal,
        rotations,
        images,
        observations,
        settings,
        limits,
    )? {
        Ok(fitted) => Attempt::Fitted(Box::new(fitted)),
        Err(exhausted) => Attempt::Unresolved(exhausted),
    };
    child.progress(None, None, Some(1.));
    child.check_cancelled()?;
    Ok(out)
}
