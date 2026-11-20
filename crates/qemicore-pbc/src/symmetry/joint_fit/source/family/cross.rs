//! Complete donor-by-target physical evidence, preserving every original attempt.
mod engine;
#[cfg(test)]
mod tests;

use super::{Fits, affine_canonical, translation_frame};
use crate::symmetry::{joint_fit::source::validation, primitive_fits::AffineCollision};
use crate::{Crystal, crystal::admit, lattice::invalid};
use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_tensor::workspace::Reservation;

/// Native complete-family physical cross-validation policy.
pub const METHOD: &str = "native-source-family-cross-validation/1";

/// Original frame/group position; never a rank or canonical winner.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Index {
    /// Original frame position.
    pub frame: usize,
    /// Original local group position.
    pub group: usize,
}

/// Positive original ceilings, including retained matrix entries.
#[derive(Debug, Clone, Copy)]
pub struct Limits {
    /// All frames, including exact rejections.
    pub max_frames: usize,
    /// All groups, including exact affine collisions.
    pub max_groups: usize,
    /// All original fitted donor geometries.
    pub max_donors: usize,
    /// All donor-by-faithful-target checks.
    pub max_checks: u64,
    /// Canonical plus validation resolver products.
    pub max_products: u64,
    /// Canonical operation-pair comparisons over targets.
    pub max_pair_tests: u64,
}

/// Actual work; product subsets are included in the total, not extra work.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Work {
    /// Every attempted donor-target physical check, including non-validation.
    pub checks: u64,
    /// Total resolver work.
    pub products: u64,
    /// One canonical resolver pass per target when donors exist.
    pub canonical_products: u64,
    /// One validator resolver pass per donor-target pair.
    pub validation_products: u64,
    /// Canonical pair checks over targets.
    pub pair_tests: u64,
}

/// Checked target representation with an unchanged externally borrowed donor.
#[derive(Debug)]
pub struct Witness<'family, 'ctx> {
    source: &'family Crystal,
    donor: Index,
    target: Index,
    owned: validation::Owned<'ctx>,
}
impl Witness<'_, '_> {
    /// Exact donor geometry, without cloning, wrapping or refitting.
    pub fn crystal(&self) -> &Crystal {
        self.source
    }
    /// Original donor position in the borrowed family.
    pub fn donor(&self) -> Index {
        self.donor
    }
    /// Original target position in the borrowed family.
    pub fn target(&self) -> Index {
        self.target
    }
    /// Independently validated target primitive representation.
    pub fn primitive(&self) -> &Crystal {
        &self.owned.primitive
    }
    /// Original-source fractional corrections, without wrapping.
    pub fn fractional_corrections(&self) -> &[[f64; 3]] {
        &self.owned.corrections
    }
    /// Target translations in its original operation order.
    pub fn translations(&self) -> &[[f64; 3]] {
        &self.owned.translations
    }
    /// Origin relative to the target's unwrapped cochain.
    pub fn origin(&self) -> [f64; 3] {
        self.owned.origin
    }
    /// Physical diagnostics with no invented fitting iterations.
    pub fn diagnostics(&self) -> validation::Diagnostics {
        self.owned.diagnostics
    }
}

/// One donor's evidence for this target, never target infeasibility.
#[derive(Debug)]
pub enum Check<'family, 'ctx> {
    /// All physical checks passed for this unchanged donor.
    Validated(Box<Witness<'family, 'ctx>>),
    /// This donor geometry failed validation; other geometries may succeed.
    NotValidated {
        /// Original donor position.
        donor: Index,
        /// Actual validation resolver work.
        products: u64,
    },
}

/// One original target group, preserving exact collisions and empty donor sets.
#[derive(Debug)]
pub enum Group<'family, 'ctx> {
    /// Complete donor sequence; canonical work is absent exactly when empty.
    Checks {
        /// Target canonicalizer work, performed once, not once per donor.
        canonical_work: Option<affine_canonical::Work>,
        /// Every donor, in original frame/group order.
        checks: Vec<Check<'family, 'ctx>>,
    },
    /// Original exact affine collision, not physical infeasibility.
    Rejected(AffineCollision),
}

/// One frame in unchanged input order.
#[derive(Debug)]
pub enum Outcome<'family, 'ctx> {
    /// All original groups in order.
    Groups(Vec<Group<'family, 'ctx>>),
    /// Original exact translation-frame rejection.
    Rejected(translation_frame::Rejection),
}

/// Complete matrix borrowing all original fitting outcomes and candidate lineage.
#[derive(Debug)]
pub struct Evidence<'family, 'input, 'fitctx, 'ctx> {
    fits: &'family Fits<'input, 'fitctx>,
    donors: Vec<Index>,
    outcomes: Vec<Outcome<'family, 'ctx>>,
    work: Work,
    _storage: Reservation<'ctx>,
}
impl<'family, 'input, 'fitctx> Evidence<'family, 'input, 'fitctx, '_> {
    /// Original outcomes, including every unchanged iteration-unresolved attempt.
    pub fn fits(&self) -> &'family Fits<'input, 'fitctx> {
        self.fits
    }
    /// Original fitted donors, in frame/group order.
    pub fn donors(&self) -> &[Index] {
        &self.donors
    }
    /// Evidence at the original frame index.
    pub fn outcome(&self, frame: usize) -> Option<&Outcome<'_, '_>> {
        self.outcomes.get(frame)
    }
    /// Actual complete matrix work, excluding the original fitting work.
    pub fn work(&self) -> Work {
        self.work
    }
}

/// Validate every original fitted donor against every faithful target.
///
/// Inherit the family's exact physical settings. Preserve all original attempts;
/// do not rank, deduplicate, discard unresolved competitors or refit a donor.
/// No donors produces empty check lists and zero canonical/validation work.
/// With D donors, resolver work is `(D+1)*sum_target(m*m*(2*P+1))`.
/// Metadata admits `256*(max_frames+max_groups+max_donors+max_checks+1)+4096`
/// bytes, separate from all nested admissions and moved output reservations.
///
/// # Errors
/// Invalid controls, changed original source or inconsistent lineage, checked
/// arithmetic/domain/numerical/resource failures and cancellation abort without
/// a partial matrix. Non-validation of one donor is not target infeasibility.
pub fn run<'family, 'input, 'fitctx, 'ctx>(
    ctx: &'ctx Ctx,
    original: &Crystal,
    fits: &'family Fits<'input, 'fitctx>,
    limits: Limits,
) -> Result<Evidence<'family, 'input, 'fitctx, 'ctx>> {
    let child = ctx.child("symmetry/source_family_cross");
    child.check_cancelled()?;
    let count = engine::metadata_count(limits)?;
    if original.periodic() != [true; 3] || original.content_hash(&child)? != fits.source_hash() {
        return Err(failure("requires the unchanged original bulk source"));
    }
    let storage = admit(ctx, count, 256)?;
    let (donors, expected) = engine::preflight(&child, fits, limits)?;
    let (outcomes, work) = engine::check(ctx, original, fits, &donors, expected)?;
    let out = Evidence {
        fits,
        donors,
        outcomes,
        work,
        _storage: storage,
    };
    child.progress(None, None, Some(1.));
    child.check_cancelled()?;
    Ok(out)
}

pub(in crate::symmetry) fn validate_limits(limits: Limits) -> Result<()> {
    engine::metadata_count(limits).map(|_| ())
}

fn failure(message: &str) -> QError {
    invalid("symmetry.source_family_cross", message)
}
fn exhausted(message: &str) -> QError {
    QError::Unsupported {
        what: format!("source-family cross-validation: {message}"),
        hint: None,
    }
}
