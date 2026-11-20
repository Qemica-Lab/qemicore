//! Complete original-source fitting outcomes, without physical winner selection.
pub mod cross;
mod engine;
pub mod selection;
#[cfg(test)]
mod tests;

use super::{Diagnostics, IterationExhaustion};
use crate::{
    Crystal,
    crystal::admit,
    lattice::invalid,
    symmetry::{
        affine_canonical,
        primitive_fits::{self, AffineCollision},
        primitive_searches, translation_frame,
    },
};
use qemicore_common::{QError, Result, ctx::Ctx, hash::ContentHash, units::Length};
use qemicore_tensor::workspace::Reservation;

/// Native complete-family original-source fitting policy.
pub const METHOD: &str = "native-original-source-fit-family/1";

/// Positive original ceilings; aggregate allowances are never reset per group.
#[derive(Debug, Clone, Copy)]
pub struct Limits {
    /// Maximum frame entries, including exact rejected frames.
    pub max_frames: usize,
    /// Maximum total candidate groups, including exact affine collisions.
    pub max_groups: usize,
    /// Maximum affine candidates for any single group attempt.
    pub iterations_per_group: u32,
    /// Sum of actual checked affine candidates over the family.
    pub max_iterations: u64,
    /// All resolver products: classification plus canonicalization plus fitting.
    pub max_products: u64,
    /// Sum of canonical operation-pair checks over faithful groups.
    pub max_pair_tests: u64,
    /// Sum of generated scalar source-site equations, including zero rows.
    pub max_rows: u64,
    /// Sum of actual nonzero forward/backward row eliminations.
    pub max_reductions: u64,
    /// Coordinate and full-rank ceilings for every individual projector.
    pub projector: super::projector::Limits,
}

/// Actual work; the three product subsets sum to products, not additional work.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Work {
    /// All lifted resolver work over the family.
    pub products: u64,
    /// One initial resolver pass per candidate, included in products.
    pub classification_products: u64,
    /// One canonical resolver pass per faithful group, included in products.
    pub canonical_products: u64,
    /// One numerical-attempt resolver pass per faithful group, included in products.
    pub fitting_products: u64,
    /// Canonical pair checks; classification comparisons are additional bounded work.
    pub pair_tests: u64,
    /// Exact generated scalar rows, including zero and dependent equations.
    pub rows: u64,
    /// Nonzero exact pivot eliminations.
    pub reductions: u64,
    /// Affine candidates checked, including iteration-exhausted attempts.
    pub iterations: u64,
}

/// Owned geometry moved from a validated attempt, with original search indices.
#[derive(Debug)]
pub struct Witness<'ctx> {
    source_hash: ContentHash,
    frame_index: usize,
    group_index: usize,
    source: Crystal,
    primitive: Crystal,
    corrections: Vec<[f64; 3]>,
    translations: Vec<[f64; 3]>,
    origin: [f64; 3],
    diagnostics: Diagnostics,
    _storage: Reservation<'ctx>,
}

impl Witness<'_> {
    /// Original ordered source identity, not the fitted geometry hash.
    pub fn source_hash(&self) -> ContentHash {
        self.source_hash
    }
    /// Original frame index in the borrowed search family.
    pub fn frame_index(&self) -> usize {
        self.frame_index
    }
    /// Original local group index in that frame's candidates.
    pub fn group_index(&self) -> usize {
        self.group_index
    }
    /// Stored fitted original source, including every original observation.
    pub fn crystal(&self) -> &Crystal {
        &self.source
    }
    /// Separately validated supplied-primitive witness.
    pub fn primitive(&self) -> &Crystal {
        &self.primitive
    }
    /// Actual original-source fractional output-minus-input corrections.
    pub fn fractional_corrections(&self) -> &[[f64; 3]] {
        &self.corrections
    }
    /// Unwrapped supplied-primitive translations in original group order.
    pub fn translations(&self) -> &[[f64; 3]] {
        &self.translations
    }
    /// Supplied-primitive origin relative to the original lifted cochain.
    pub fn origin(&self) -> [f64; 3] {
        self.origin
    }
    /// Independent physical diagnostics and actual attempt work.
    pub fn diagnostics(&self) -> Diagnostics {
        self.diagnostics
    }
}

/// One candidate's outcome, not a physical rank or infeasibility decision.
#[derive(Debug)]
pub enum GroupOutcome<'ctx> {
    /// Independently checked source/primitive geometry, never implicitly reused.
    Fitted(Box<Witness<'ctx>>),
    /// Exactly the bounded iteration loop ended without a witness.
    Unresolved(IterationExhaustion),
    /// Exact duplicate affine operations, not physical infeasibility.
    Rejected(AffineCollision),
}

/// Original group outcome with its actual temporary algebra work retained.
#[derive(Debug)]
pub struct Group<'ctx> {
    outcome: GroupOutcome<'ctx>,
    canonical_work: Option<affine_canonical::Work>,
    constraint_work: Option<affine_canonical::constraints::Work>,
}
impl Group<'_> {
    /// Fitted, iteration-unresolved or exactly rejected outcome in input order.
    pub fn outcome(&self) -> &GroupOutcome<'_> {
        &self.outcome
    }
    /// Absent only when exact affine classification rejected the group first.
    pub fn canonical_work(&self) -> Option<affine_canonical::Work> {
        self.canonical_work
    }
    /// Absent only for an exactly rejected group.
    pub fn constraint_work(&self) -> Option<affine_canonical::constraints::Work> {
        self.constraint_work
    }
}

/// One original frame entry; exact rejections are never silently skipped.
#[derive(Debug)]
pub enum Outcome<'ctx> {
    /// Every group in original candidate order, including unresolved attempts.
    Groups(Vec<Group<'ctx>>),
    /// Existing exact translation-frame rejection, with no numerical fit.
    Rejected(translation_frame::Rejection),
}

/// Complete outcome family borrowing the immutable original search universe.
#[derive(Debug)]
pub struct Fits<'input, 'ctx> {
    searches: &'input primitive_searches::Searches<'input, 'input>,
    settings: super::Settings,
    outcomes: Vec<Outcome<'ctx>>,
    work: Work,
    _storage: Reservation<'ctx>,
}
impl Fits<'_, '_> {
    /// Exact physical bounds and tolerance used for every original attempt.
    pub fn settings(&self) -> super::Settings {
        self.settings
    }
    /// Complete original search/translation-frame/group/site lineage.
    pub fn searches(&self) -> &primitive_searches::Searches<'_, '_> {
        self.searches
    }
    /// Unchanged original ordered source identity.
    pub fn source_hash(&self) -> ContentHash {
        self.searches.source_hash()
    }
    /// Number of frame entries, including exact rejections.
    pub fn frame_count(&self) -> usize {
        self.outcomes.len()
    }
    /// Number of all original candidate groups, including exact collisions.
    pub fn group_count(&self) -> usize {
        self.searches.group_count()
    }
    /// Outcome at the unchanged input frame index.
    pub fn outcome(&self, index: usize) -> Option<&Outcome<'_>> {
        self.outcomes.get(index)
    }
    /// Actual aggregate work, not physical feasibility evidence.
    pub fn work(&self) -> Work {
        self.work
    }
}

/// Attempt every source-bound candidate with unchanged inherited physical bounds.
///
/// Classify exact affine collisions, then canonicalize/build exact rows/fit every
/// faithful group. Charge all three resolver passes and every actual canonical
/// pair, generated row, reduction and iteration against aggregate ceilings.
/// Preserve original frame/group order and every unresolved outcome. Success
/// moves owned geometry and its reservation without retaining temporary-row
/// references, cloning geometry, selecting a winner or claiming equivalence.
///
/// Outer metadata admits `256*(max_frames+max_groups+1)+4096` bytes. Classification
/// packing admits `64*max_g(m_g*(P_g+2))+4096`, released after classification.
/// All nested admissions remain separate; fitted output reservations are moved
/// intact. Source hashing, scans and classification comparisons are extra work.
///
/// # Errors
/// Invalid bounds/controls, source or lineage mismatch, arithmetic/domain/resource
/// failure and cancellation abort without a partial family. Exact frame/affine
/// rejections and typed iteration exhaustion are outcomes, never broad error
/// catches or physical infeasibility certificates.
pub fn run<'input, 'ctx>(
    ctx: &'ctx Ctx,
    source: &Crystal,
    searches: &'input primitive_searches::Searches<'input, 'input>,
    validation_tolerance: Length,
    limits: Limits,
) -> Result<Fits<'input, 'ctx>> {
    let child = ctx.child("symmetry/source_fit_family");
    child.check_cancelled()?;
    validate(limits, validation_tolerance)?;
    if source.periodic() != [true; 3] || source.content_hash(&child)? != searches.source_hash() {
        return Err(failure(
            "requires the unchanged bulk source of the search family",
        ));
    }
    let count = limits
        .max_frames
        .checked_add(limits.max_groups)
        .and_then(|v| v.checked_add(1))
        .ok_or_else(|| exhausted("metadata size overflow"))?;
    let storage = admit(ctx, count, 256)?;
    let (classified, expected) = engine::classify(&child, searches, limits)?;
    let inherited = searches.frames().candidates().groups().settings();
    let settings = super::Settings {
        max_principal_strain: inherited.max_principal_strain,
        max_site_displacement: inherited.max_site_displacement,
        validation_tolerance,
    };
    let (outcomes, work) = engine::fit(
        ctx,
        source,
        searches,
        &classified,
        &expected,
        settings,
        limits,
    )?;
    let out = Fits {
        searches,
        settings,
        outcomes,
        work,
        _storage: storage,
    };
    child.progress(None, None, Some(1.));
    child.check_cancelled()?;
    Ok(out)
}

pub(in crate::symmetry) fn validate(limits: Limits, tolerance: Length) -> Result<()> {
    if limits.max_frames == 0
        || limits.max_groups == 0
        || limits.iterations_per_group == 0
        || limits.max_iterations == 0
        || limits.max_products == 0
        || limits.max_pair_tests == 0
        || limits.max_rows == 0
        || limits.max_reductions == 0
        || limits.projector.max_coordinates == 0
        || limits.projector.max_rank == 0
        || !tolerance.as_bohr().is_finite()
        || tolerance.as_bohr() <= 0.
    {
        return Err(failure(
            "all original limits and validation tolerance must be positive",
        ));
    }
    Ok(())
}
fn legacy_limits(limits: Limits) -> primitive_fits::Limits {
    primitive_fits::Limits {
        max_frames: limits.max_frames,
        max_groups: limits.max_groups,
        iterations_per_group: limits.iterations_per_group,
        max_iterations: limits.max_iterations,
        max_products: limits.max_products,
    }
}
fn failure(message: &str) -> QError {
    invalid("symmetry.source_fit_family", message)
}
fn exhausted(message: &str) -> QError {
    QError::Unsupported {
        what: format!("source-fit family: {message}"),
        hint: None,
    }
}
