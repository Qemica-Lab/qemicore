//! Typed primitive iteration exhaustion with independent source acceptance.
use super::{Fitted, Limits, Settings, evaluate};
use crate::{
    Crystal,
    symmetry::{lifted::SiteImage, translation_frame::Frame},
};
use qemicore_common::{Result, ctx::Ctx};

/// A completed bounded attempt, not an infeasibility or optimality certificate.
#[derive(Debug)]
pub enum Attempt<'ctx> {
    /// Both the primitive witness and independent original-source checks passed.
    Fitted(Box<Fitted<'ctx>>),
    /// Only the primitive solver's iteration loop exhausted; no partial geometry.
    Unresolved(super::super::IterationExhaustion),
}

pub(super) fn run<'ctx>(
    ctx: &'ctx Ctx,
    source: &Crystal,
    frame: &Frame<'_>,
    rotations: &[[[i32; 3]; 3]],
    images: &[SiteImage],
    settings: Settings,
    limits: Limits,
) -> Result<Attempt<'ctx>> {
    let child = ctx.child("symmetry/joint_fit/primitive/attempt");
    child.check_cancelled()?;
    let out = match evaluate(ctx, source, frame, rotations, images, settings, limits)? {
        Ok(fitted) => Attempt::Fitted(Box::new(fitted)),
        Err(exhausted) => Attempt::Unresolved(exhausted),
    };
    child.progress(None, None, Some(1.));
    child.check_cancelled()?;
    Ok(out)
}
