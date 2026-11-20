//! Native guarded discovery through physical selection, with complete live lineage.
mod policy;
mod report;
#[cfg(test)]
mod tests;

use super::{
    action_groups, joint_fit::source::family, primitive_searches, translation_frames,
    translation_search,
};
use crate::{Crystal, lattice::invalid};
use family::{cross, selection};
use qemicore_common::{Result, ctx::Ctx, units::Length};

pub use report::{MemoryPlan, Report};

/// Conservative complete report/workspace capacity for an original site count.
///
/// Validates the original policy and positive workspace quota. This is a charged
/// storage bound, not RSS, a runtime forecast or a guarantee search will finish.
///
/// # Errors
/// Invalid controls, zero sites/quota and checked size/peak overflow are refused.
pub fn memory_plan(
    site_count: usize,
    spec: &qemicore_common::schema::automatic_symmetry::Spec,
) -> Result<MemoryPlan> {
    report::plan(site_count, spec)
}

/// Run all six stages and retain a complete, independently owned diagnostic report.
///
/// Reserve report storage separately from a parent-funded native workspace.
/// Preflight capacity also covers one later JSON serialization or canonical hash.
/// Only selected geometry is copied; all original outcomes and ordered relations
/// are retained. Selected operations use the validated target's supplied-primitive
/// basis, never a redetection or an original-cell rotation substitution.
///
/// The returned report retains its parent reservation. Its document is read-only;
/// caller-made clones/returned JSON buffers require caller storage. The separate
/// workflow adapter owns ordinary-job dispatch and cache integration. Neither
/// adapter claims physical infeasibility or a nearest fit.
///
/// # Errors
/// Invalid policy/source, checked overflow, insufficient combined memory, any
/// native stage failure, serialization failure or cancellation returns no report.
pub fn run_report<'ctx>(
    ctx: &'ctx Ctx,
    original: &Crystal,
    spec: &qemicore_common::schema::automatic_symmetry::Spec,
) -> Result<Report<'ctx>> {
    report::build(ctx, original, spec)
}

/// Complete native six-stage discovery/fitting/selection orchestration policy.
pub const METHOD: &str = "native-automatic-symmetry-orchestration/1";

/// Original physical bounds, inherited unchanged by all candidate fits and checks.
#[derive(Debug, Clone, Copy)]
pub struct Settings {
    /// Original strain and all-original-site displacement bounds.
    pub bounds: action_groups::Settings,
    /// Positive independent physical-validation tolerance, in Bohr.
    pub validation_tolerance: Length,
}

/// Explicit original policies for all six stages, without defaults or retries.
#[derive(Debug, Clone, Copy)]
pub struct Limits {
    /// Guarded identity-rotation candidate action/group discovery.
    pub translations: translation_search::Limits,
    /// Exact complete translation-frame construction.
    pub frames: translation_frames::Limits,
    /// Complete guarded primitive action/group search over all accepted frames.
    pub searches: primitive_searches::Limits,
    /// Complete original-source fitting family, retaining iteration exhaustion.
    pub fitting: family::Limits,
    /// Every original fitted donor checked against every faithful target.
    pub cross_validation: cross::Limits,
    /// Exact ordered containment and common-witness selection policy.
    pub selection: selection::Limits,
}

/// Convert and validate the complete wire policy without starting discovery.
///
/// Copy every bound and ceiling unchanged, checking all native-size conversions,
/// then reuse the original validation performed by [`run`]. No defaults, clipping,
/// quota admission, source inspection, search or memory forecast is performed.
/// The workspace quota is outside the scientific policy and remains the caller's
/// separate responsibility. Ordinary-job dispatch belongs to the workflow adapter.
///
/// # Errors
/// Unrepresentable native sizes are `UNSUPPORTED` errors naming the field.
/// Original invalid-control and metadata-arithmetic errors propagate unchanged.
pub fn controls(
    policy: &qemicore_common::schema::automatic_symmetry::Policy,
) -> Result<(Settings, Limits)> {
    let (settings, limits) = policy::convert(policy)?;
    validate(settings, &limits)?;
    Ok((settings, limits))
}

/// Run the complete native pipeline, then consume its immutable selection once.
///
/// All original settings and positive controls are validated before search.
/// Stages retain their existing work, numerical and memory domains; no policy is
/// widened or rebalanced. The consumer sees every original candidate, rejection,
/// unresolved attempt, donor receipt and ordered relation through the selection.
/// It is called for every completed decision, including unresolved/ambiguous
/// outcomes, but never on a stage error or with a partial family.
///
/// No large wrapper allocation or crystal clone is made. All nested reservations
/// share the caller's budget, with earlier outputs retained until consumption.
/// Consumer allocations and external side effects are its own responsibility.
/// Cancellation cannot undo arbitrary external effects. Return an independently
/// owned value, not a borrow of temporary pipeline storage. For example, a
/// selection reference cannot escape:
///
/// ```compile_fail
/// use qemicore_common::ctx::Ctx;
/// use qemicore_pbc::{Crystal, symmetry::automatic::{self, Limits, Settings}};
/// fn cannot_escape(ctx: &Ctx, source: &Crystal, settings: Settings, limits: Limits) {
///     let _ = automatic::run(ctx, source, settings, &limits, |selection| Ok(selection));
/// }
/// ```
///
/// This is not a job schema, resource forecast, Hall assignment, nearest/unique
/// geometry or outward accuracy certificate. Original calculation geometry and
/// charges are never modified. A workflow consumer must name the representation
/// of its selected primitive operations and preserve original-site transport.
///
/// # Errors
/// Invalid controls/settings/nonbulk source and any stage error prevent consumer
/// invocation. Consumer errors propagate unchanged. Entry, stage boundaries,
/// before/after consumption and final completion honor cancellation. Cancellation
/// after consumption drops its returned value and all intermediates.
pub fn run<T>(
    ctx: &Ctx,
    original: &Crystal,
    settings: Settings,
    limits: &Limits,
    consume: impl FnOnce(&selection::Selection<'_, '_, '_, '_, '_, '_>) -> Result<T>,
) -> Result<T> {
    let child = ctx.child("symmetry/automatic");
    child.check_cancelled()?;
    validate(settings, limits)?;
    if original.periodic() != [true; 3] {
        return Err(invalid("symmetry.automatic", "requires bulk periodicity"));
    }
    let translations =
        translation_search::run(&child, original, settings.bounds, limits.translations)?;
    completed(&child, 1)?;
    let frames = translation_frames::run(&child, original, &translations, limits.frames)?;
    completed(&child, 2)?;
    let searches = primitive_searches::run(&child, original, &frames, limits.searches)?;
    completed(&child, 3)?;
    let fits = family::run(
        &child,
        original,
        &searches,
        settings.validation_tolerance,
        limits.fitting,
    )?;
    completed(&child, 4)?;
    let evidence = cross::run(&child, original, &fits, limits.cross_validation)?;
    completed(&child, 5)?;
    let selected = selection::run(&child, original, &evidence, limits.selection)?;
    completed(&child, 6)?;
    let result = consume(&selected)?;
    child.check_cancelled()?;
    child.progress(Some(7), None, Some(1.));
    child.check_cancelled()?;
    Ok(result)
}

fn validate(settings: Settings, limits: &Limits) -> Result<()> {
    action_groups::validate(settings.bounds, limits.translations.search())?;
    action_groups::validate(settings.bounds, limits.searches.search)?;
    if limits.frames.max_groups == 0
        || limits.frames.max_products == 0
        || limits.searches.max_frames == 0
    {
        return Err(invalid(
            "symmetry.automatic",
            "frame/search ceilings must be positive",
        ));
    }
    family::validate(limits.fitting, settings.validation_tolerance)?;
    cross::validate_limits(limits.cross_validation)?;
    selection::validate_limits(limits.selection)
}

fn completed(ctx: &Ctx, stage: u64) -> Result<()> {
    ctx.progress(Some(stage), None, None);
    ctx.check_cancelled()
}
