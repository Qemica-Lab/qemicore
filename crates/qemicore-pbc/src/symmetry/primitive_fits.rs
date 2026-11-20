//! All source-bound primitive candidates, without physical winner selection.
pub(in crate::symmetry) mod packing;
#[cfg(test)]
mod tests;

use super::{joint_fit, primitive_searches, translation_frame};
use crate::{Crystal, crystal::admit, lattice::invalid};
use qemicore_common::{QError, Result, ctx::Ctx, hash::ContentHash, units::Length};
use qemicore_tensor::workspace::Reservation;

/// Native all-candidate fitting policy with inherited physical bounds.
pub const METHOD: &str = "native-source-bound-primitive-fits/1";

/// Positive aggregate ceilings, never reset between groups or frames.
#[derive(Debug, Clone, Copy)]
pub struct Limits {
    /// Frame entries, including exact rejections; also bounds outcome metadata.
    pub max_frames: usize,
    /// Sum of primitive groups over all frames; also bounds outcome metadata.
    pub max_groups: usize,
    /// Maximum affine candidates checked by any individual group attempt.
    pub iterations_per_group: u32,
    /// Sum of actual accepted/exhausted iteration counts over the whole family.
    pub max_iterations: u64,
    /// Total exact resolver work: one classification pass and another per fit.
    pub max_products: u64,
}

/// Actual fitting work; hashes, packing, preparation and comparisons are extra.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Work {
    /// Total affine candidates checked, including exhausted attempts.
    pub iterations: u64,
    /// Total primitive lifted resolver work, not the original source site count.
    pub products: u64,
    /// Classification resolver work, included in `products`, not additional.
    pub classification_products: u64,
}

/// Exact origin-independent collision of two proposed primitive operations.
/// This excludes a distinct-operation representation, not all point fits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AffineCollision {
    /// Earlier local operation index in this group's member order.
    pub first: usize,
    /// Later local operation index; its integer rotation equals the earlier one.
    pub second: usize,
    /// Common translation numerator residue, componentwise in `0..denominator`.
    pub residue: [i64; 3],
    /// Positive denominator of the exact carry-average translations.
    pub denominator: u32,
}

/// One ordered group's attempt or exact distinct-operation rejection.
#[derive(Debug)]
pub enum GroupOutcome<'ctx> {
    /// Source-relative fitted witness or typed iteration exhaustion.
    Attempt(joint_fit::primitive::Attempt<'ctx>),
    /// Distinct permutations give the same exact affine operation modulo lattice.
    Rejected(AffineCollision),
}

/// One outcome per original frame, with no ranking, deduplication or fallback.
#[derive(Debug)]
pub enum Outcome<'ctx> {
    /// Every primitive group in original order, including unresolved attempts.
    Attempts(Vec<GroupOutcome<'ctx>>),
    /// Existing exact frame rejection; no group fitting work was performed.
    Rejected(translation_frame::Rejection),
}

/// Complete attempt family borrowed from the exact original candidate universe.
#[derive(Debug)]
pub struct Fits<'input, 'ctx> {
    searches: &'input primitive_searches::Searches<'input, 'input>,
    outcomes: Vec<Outcome<'ctx>>,
    groups: usize,
    work: Work,
    _storage: Reservation<'ctx>,
}

impl Fits<'_, '_> {
    /// Immutable source-bound search family and exact local group/action indices.
    pub fn searches(&self) -> &primitive_searches::Searches<'_, '_> {
        self.searches
    }
    /// Identity of the unchanged original source, not any fitted geometry.
    pub fn source_hash(&self) -> ContentHash {
        self.searches.source_hash()
    }
    /// Number of frame entries, including exact rejected frames.
    pub fn frame_count(&self) -> usize {
        self.outcomes.len()
    }
    /// Number of primitive groups, including unresolved and exactly rejected ones.
    pub fn group_count(&self) -> usize {
        self.groups
    }
    /// Outcome at the unchanged input frame index.
    pub fn outcome(&self, index: usize) -> Option<&Outcome<'_>> {
        self.outcomes.get(index)
    }
    /// Actual aggregate fitting counts, not physical feasibility evidence.
    pub fn work(&self) -> Work {
        self.work
    }
}

/// Attempt every candidate group against the unchanged original source bounds.
///
/// Recheck source identity, inherit strain/displacement from the translation
/// search, and preflight aggregate group/product counts. Exactly classify
/// repeated affine operations before numerical fitting, retaining local-index
/// rational witnesses. This costs one resolver pass for every group, plus the
/// existing resolver pass for each faithful group that is numerically attempted.
/// Both are charged; classification products are a subset of total products.
/// A faithful group receives the
/// lesser of its per-group iteration ceiling and the remaining aggregate count;
/// actual iterations are debited. Zero remaining before another group refuses
/// the family, but trailing exact group/frame rejections require no iterations.
/// Keep every fitted or iteration-unresolved outcome in original order. No
/// unresolved competitor is discarded, and no physical winner or job is selected.
///
/// Ordinary source hashing precedes outer retained metadata admission of
/// `128*(max_frames+max_groups+1)+4096` bytes. Reused packing scratch admits
/// `64*max_g(m_g*(P_g+2))+4096`. Nested successful attempts retain their existing
/// reservations; exhausted ones retain only counters. Borrowed searches and
/// frames keep independent storage. Small-reservation exemptions are unchanged.
///
/// # Errors
/// Refuses invalid controls, changed/nonbulk sources, invalid binding/dimensions,
/// checked size/work overflow, aggregate work/output or memory exhaustion and
/// cancellation. Every nested error other than exact typed iteration exhaustion
/// aborts without a partial family; source-composition failure is not infeasibility.
pub fn run<'input, 'ctx>(
    ctx: &'ctx Ctx,
    source: &Crystal,
    searches: &'input primitive_searches::Searches<'input, 'input>,
    validation_tolerance: Length,
    limits: Limits,
) -> Result<Fits<'input, 'ctx>> {
    let child = ctx.child("symmetry/primitive_fits");
    child.check_cancelled()?;
    validate(limits, validation_tolerance)?;
    if source.periodic() != [true; 3] || source.content_hash(&child)? != searches.source_hash() {
        return Err(failure(
            "requires the unchanged bulk source of the candidate family",
        ));
    }
    let mut plan = packing::preflight(&child, searches, limits)?;
    let output_count = limits
        .max_frames
        .checked_add(limits.max_groups)
        .and_then(|n| n.checked_add(1))
        .ok_or_else(|| failure("output size overflow"))?;
    let storage = admit(ctx, output_count, 128)?;
    let _scratch = admit(ctx, plan.packing, 64)?;
    let mut packing = packing::Packing::new(&plan);
    let classification_products = plan.products;
    let classifications = packing.classify(&child, searches, limits, &mut plan)?;
    if classifications.len() != searches.frame_count() {
        return Err(failure("incomplete frame classification"));
    }
    let inherited = searches.frames().candidates().groups().settings();
    let settings = joint_fit::Settings {
        max_principal_strain: inherited.max_principal_strain,
        max_site_displacement: inherited.max_site_displacement,
        validation_tolerance,
    };
    let mut budget = Budget {
        limits,
        work: Work {
            products: classification_products,
            classification_products,
            ..Work::default()
        },
    };
    let mut outcomes = Vec::with_capacity(searches.frame_count());
    for (index, classification) in classifications.iter().enumerate() {
        child.check_cancelled()?;
        let outcome = match (searches.outcome(index), searches.frames().outcome(index)) {
            (
                Some(primitive_searches::Outcome::Rejected(reason)),
                Some(translation_frame::Candidate::Rejected(original)),
            ) if reason == original => Outcome::Rejected(*reason),
            (
                Some(primitive_searches::Outcome::Candidates(candidates)),
                Some(translation_frame::Candidate::Frame(frame)),
            ) => Outcome::Attempts(fit_groups(
                ctx,
                source,
                frame,
                candidates.groups(),
                settings,
                &mut GroupRun {
                    packing: &mut packing,
                    budget: &mut budget,
                    classifications: classification,
                },
            )?),
            _ => return Err(failure("inconsistent frame/search binding")),
        };
        outcomes.push(outcome);
        let iteration = u64::try_from(index)
            .ok()
            .and_then(|v| v.checked_add(1))
            .ok_or_else(|| failure("progress overflow"))?;
        child.progress(Some(iteration), None, None);
        child.check_cancelled()?;
    }
    if budget.work.products != plan.products {
        return Err(failure("actual resolver counts differ from preflight"));
    }
    let out = Fits {
        searches,
        outcomes,
        groups: plan.groups,
        work: budget.work,
        _storage: storage,
    };
    child.progress(None, None, Some(1.));
    child.check_cancelled()?;
    Ok(out)
}

struct Budget {
    limits: Limits,
    work: Work,
}

struct GroupRun<'a> {
    packing: &'a mut packing::Packing,
    budget: &'a mut Budget,
    classifications: &'a [Option<AffineCollision>],
}

fn fit_groups<'ctx>(
    ctx: &'ctx Ctx,
    source: &Crystal,
    frame: &translation_frame::Frame<'_>,
    groups: &super::action_groups::Groups<'_>,
    settings: joint_fit::Settings,
    running: &mut GroupRun<'_>,
) -> Result<Vec<GroupOutcome<'ctx>>> {
    let limits = running.budget.limits;
    let work = &mut running.budget.work;
    let child = ctx.child("symmetry/primitive_fits/group");
    let n = frame.representatives().len();
    let mut attempts = Vec::with_capacity(groups.group_count());
    for index in 0..groups.group_count() {
        child.check_cancelled()?;
        if let Some(reason) = running
            .classifications
            .get(index)
            .ok_or_else(|| failure("missing group classification"))?
        {
            attempts.push(GroupOutcome::Rejected(*reason));
            child.progress(None, None, None);
            child.check_cancelled()?;
            continue;
        }
        let remaining = limits
            .max_iterations
            .checked_sub(work.iterations)
            .ok_or_else(|| exhausted("aggregate iteration accounting exceeded"))?;
        let iterations = u32::try_from(remaining.min(u64::from(limits.iterations_per_group)))
            .map_err(|_| failure("iteration conversion overflow"))?;
        if iterations == 0 {
            return Err(exhausted(
                "aggregate iteration ceiling exhausted before next group",
            ));
        }
        let members = groups
            .group(index)
            .ok_or_else(|| failure("missing group index"))?;
        running.packing.fill(&child, groups, members, n)?;
        let products = packing::products(n, members.len())?;
        let attempt = joint_fit::primitive::attempt(
            ctx,
            source,
            frame,
            &running.packing.rotations,
            &running.packing.images,
            settings,
            joint_fit::Limits {
                iterations,
                products,
            },
        )?;
        let used = match &attempt {
            joint_fit::primitive::Attempt::Fitted(fitted) => {
                let d = fitted.primitive().diagnostics();
                Work {
                    iterations: u64::from(d.iterations),
                    products: d.products,
                    classification_products: 0,
                }
            }
            joint_fit::primitive::Attempt::Unresolved(e) => Work {
                iterations: u64::from(e.iterations),
                products: e.products,
                classification_products: 0,
            },
        };
        if used.iterations == 0
            || used.iterations > u64::from(iterations)
            || used.products != products
        {
            return Err(failure("nested attempt violated its work contract"));
        }
        work.iterations = work
            .iterations
            .checked_add(used.iterations)
            .ok_or_else(|| failure("iteration count overflow"))?;
        work.products = work
            .products
            .checked_add(used.products)
            .ok_or_else(|| failure("product count overflow"))?;
        attempts.push(GroupOutcome::Attempt(attempt));
        child.progress(Some(work.iterations), None, None);
        child.check_cancelled()?;
    }
    Ok(attempts)
}

fn validate(limits: Limits, tolerance: Length) -> Result<()> {
    if limits.max_frames == 0
        || limits.max_groups == 0
        || limits.iterations_per_group == 0
        || limits.max_iterations == 0
        || limits.max_products == 0
        || !tolerance.as_bohr().is_finite()
        || tolerance.as_bohr() <= 0.
    {
        return Err(failure(
            "all ceilings and the finite validation tolerance must be positive",
        ));
    }
    Ok(())
}
fn failure(message: &str) -> QError {
    invalid("symmetry.primitive_fits", message)
}
fn exhausted(message: &str) -> QError {
    QError::Unsupported {
        what: format!("symmetry.primitive_fits: {message}"),
        hint: Some("supply adequate aggregate ceilings; no partial family is returned".into()),
    }
}
