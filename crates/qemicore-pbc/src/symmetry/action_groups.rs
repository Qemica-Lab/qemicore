//! Complete bounded algebraic action groups; not physical symmetry selection.
mod assignments;
mod closure;
#[cfg(test)]
mod tests;

use super::{
    candidates,
    lifted::{MAX_ORDER, SiteImage},
    search_geometry::Input,
};
use crate::{Crystal, crystal::admit, lattice::invalid};
use qemicore_common::{QError, Result, ctx::Ctx, units::Length};
use qemicore_tensor::workspace::Reservation;
use std::cmp::Ordering;

/// Version of the complete anchored-assignment/generated-subgroup policy.
pub const METHOD: &str = "native-anchored-action-groups/1";

#[derive(Clone, Copy)]
pub(super) enum RotationDomain {
    Complete,
    Translations,
}

/// Prospective total fitting bounds, not a fitted geometry or physical claim.
#[derive(Debug, Clone, Copy)]
pub struct Settings {
    /// Positive-Cartesian-strain bound, finite and in `0..=0.25`.
    pub max_principal_strain: f64,
    /// Finite nonnegative site correction bound in the prospective fitted metric.
    pub max_site_displacement: Length,
}

/// Explicit aggregate ceilings; no per-anchor reset or implicit defaults.
#[derive(Debug, Clone, Copy)]
pub struct Limits {
    /// Complete guarded integer-vector and rotation-triple enumeration.
    pub rotations: candidates::Limits,
    /// Sum of `2*N*N` across eligible rotation/target-anchor edge pools.
    pub site_pairs: u64,
    /// Total integer-image box visits across all edge pools.
    pub image_trials: u64,
    /// Retrieved assignment edges, including used-target rejections.
    pub bijection_trials: u64,
    /// Retained assignments, including distinct image branches of one permutation.
    pub actions: usize,
    /// Subgroup/action visits, including already-present generators.
    pub extension_trials: u64,
    /// Each attempted ordered product charges `N+1`, including early rejects.
    pub product_work: u64,
    /// Retained distinct groups, including identity and nonmaximal groups.
    pub groups: usize,
}

/// Consumed aggregate work; comparisons, sorting and preparation are additional.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Work {
    /// Guarded integer vectors, including rejected vectors.
    pub vector_trials: u64,
    /// Guarded integer rotation triples, including rejected triples.
    pub rotation_trials: u64,
    /// Ordered site-pair visits across all edge pools.
    pub site_pairs: u64,
    /// Integer image-box visits across all edge pools.
    pub image_trials: u64,
    /// Retrieved assignment edges across all backtracking searches.
    pub bijection_trials: u64,
    /// Subgroup/action visits, including already-present generators.
    pub extension_trials: u64,
    /// Fixed-weight ordered-product work, including rejected products.
    pub product_work: u64,
}

/// Borrowed action in the original ordered, unwrapped site coordinates.
#[derive(Debug, Clone, Copy)]
pub struct ActionRef<'a> {
    /// Fractional unimodular rotation; not necessarily a physical isometry.
    pub rotation: &'a [[i32; 3]; 3],
    /// Complete bijection, with image zero at the result's source anchor.
    pub images: &'a [SiteImage],
}

/// Complete candidate universe and all compatible finite subgroups within it.
#[derive(Debug)]
pub struct Groups<'ctx> {
    settings: Settings,
    anchor: usize,
    actions: Vec<Action>,
    members: Vec<Vec<usize>>,
    work: Work,
    _actions_storage: Reservation<'ctx>,
    _groups_storage: Reservation<'ctx>,
}

impl Groups<'_> {
    /// Exact requested total bounds, not fitted corrections.
    pub fn settings(&self) -> Settings {
        self.settings
    }
    /// First site of the least numerous species, in original site order.
    pub fn anchor(&self) -> usize {
        self.anchor
    }
    /// Number of distinct rotation/permutation/image assignments.
    pub fn action_count(&self) -> usize {
        self.actions.len()
    }
    /// Action in lexicographic rotation, then per-site target/image order.
    pub fn action(&self, index: usize) -> Option<ActionRef<'_>> {
        self.actions.get(index).map(|a| ActionRef {
            rotation: &a.rotation,
            images: &a.images,
        })
    }
    /// Number of distinct closed finite groups, including nonmaximal groups.
    pub fn group_count(&self) -> usize {
        self.members.len()
    }
    /// Sorted action indices; groups are lexicographically ordered, not ranked.
    pub fn group(&self, index: usize) -> Option<&[usize]> {
        self.members.get(index).map(Vec::as_slice)
    }
    /// Actual aggregate work, with no reset between candidate branches.
    pub fn work(&self) -> Work {
        self.work
    }
}

#[derive(Debug)]
struct Action {
    rotation: [[i32; 3]; 3],
    images: Vec<SiteImage>,
}

impl Action {
    fn compare(&self, rhs: &Self) -> Ordering {
        self.rotation.cmp(&rhs.rotation).then_with(|| {
            self.images
                .iter()
                .map(|i| (i.target, i.shift))
                .cmp(rhs.images.iter().map(|i| (i.target, i.shift)))
        })
    }

    fn same_rotation_permutation(&self, rhs: &Self) -> bool {
        self.rotation == rhs.rotation
            && self
                .images
                .iter()
                .map(|i| i.target)
                .eq(rhs.images.iter().map(|i| i.target))
    }
}

/// Enumerate all compatible anchored action groups within guarded candidate bounds.
///
/// Compose the native rotation and site/image pools, enumerate every bijection
/// and image branch, then exhaust generated-subgroup closures. Only rotations
/// mixing periodic/nonperiodic axes are removed before site enumeration.
/// A product absent from the complete candidate universe rejects its branch.
/// Conflicting normalized lifts for one rotation/permutation cannot coexist in
/// a finite group, but their separate groups remain candidates. No maximal-only
/// shortcut, physical ranking, geometry fitting, origin selection or primitive
/// cell discovery is performed. Original geometry and detector tolerances stay
/// unchanged. The guarded pools' numerical domain applies unchanged.
///
/// Scratch reserves `128*(N+385)+4096` bytes, retained actions reserve
/// `64*limits.actions*(N+2)+4096`, and retained groups reserve
/// `64*limits.groups*(384+8)+4096`. Nested pools retain their own reservations
/// while live. Existing small-reservation exemptions apply. Ordered-map and
/// sorting comparisons, fixed arithmetic and preparation are additional to
/// the explicit counters. Output order is deterministic, not a fit preference.
///
/// # Errors
/// Refuses invalid settings, nonpositive ceilings, nested numerical/domain
/// refusals, size/arithmetic overflow, work or memory exhaustion, cancellation,
/// and closures needing more than the supported 384 group members. No partial
/// candidate list, best-so-far group or P1 fallback is returned on refusal.
pub fn run<'ctx>(
    ctx: &'ctx Ctx,
    crystal: &Crystal,
    settings: Settings,
    limits: Limits,
) -> Result<Groups<'ctx>> {
    run_input(ctx, Input::Stored(crystal), settings, limits)
}

pub(super) fn run_input<'ctx>(
    ctx: &'ctx Ctx,
    input: Input<'_>,
    settings: Settings,
    limits: Limits,
) -> Result<Groups<'ctx>> {
    run_domain(ctx, input, settings, limits, RotationDomain::Complete)
}

pub(super) fn run_domain<'ctx>(
    ctx: &'ctx Ctx,
    input: Input<'_>,
    settings: Settings,
    limits: Limits,
    domain: RotationDomain,
) -> Result<Groups<'ctx>> {
    let child = ctx.child("symmetry/action_groups");
    child.check_cancelled()?;
    validate(settings, limits)?;
    let n = input.len();
    let _scratch = admit(ctx, size_add(n, MAX_ORDER + 1)?, 128)?;
    let actions_storage = admit(ctx, size_mul(limits.actions, size_add(n, 2)?)?, 64)?;
    let anchor = assignments::anchor(&child, input)?;
    let mut work = Work::default();
    let actions = assignments::collect(&child, input, anchor, settings, limits, &mut work, domain)?;
    child.progress(Some(1), None, None);
    child.check_cancelled()?;
    let groups_storage = admit(ctx, size_mul(limits.groups, MAX_ORDER + 8)?, 64)?;
    let groups = closure::enumerate(&child, &actions, anchor, limits, &mut work)?;
    child.progress(Some(2), None, Some(1.));
    child.check_cancelled()?;
    Ok(Groups {
        settings,
        anchor,
        actions,
        members: groups,
        work,
        _actions_storage: actions_storage,
        _groups_storage: groups_storage,
    })
}

pub(super) fn validate(settings: Settings, limits: Limits) -> Result<()> {
    let s = settings.max_principal_strain;
    let d = settings.max_site_displacement.as_bohr();
    if !s.is_finite() || !(0.0..=candidates::MAX_STRAIN).contains(&s) || !d.is_finite() || d < 0. {
        return Err(invalid("symmetry.action_groups", "invalid fitting bounds"));
    }
    if [
        limits.rotations.vector_trials,
        limits.rotations.rotation_trials,
        limits.site_pairs,
        limits.image_trials,
        limits.bijection_trials,
        limits.extension_trials,
        limits.product_work,
    ]
    .contains(&0)
        || limits.actions == 0
        || limits.groups == 0
    {
        return Err(invalid(
            "symmetry.action_groups",
            "all ceilings must be positive",
        ));
    }
    Ok(())
}

fn charge(total: &mut u64, amount: u64, ceiling: u64, what: &str) -> Result<()> {
    let next = total
        .checked_add(amount)
        .ok_or_else(|| refused("work count overflow"))?;
    if next > ceiling {
        return Err(refused(what));
    }
    *total = next;
    Ok(())
}

fn size_add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b)
        .ok_or_else(|| refused("storage size overflow"))
}

fn size_mul(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b)
        .ok_or_else(|| refused("storage size overflow"))
}

fn refused(what: &str) -> QError {
    QError::Unsupported {
        what: format!("anchored action groups: {what}"),
        hint: Some("Use a supported representation and sufficient aggregate search/memory ceilings; no partial search is returned.".into()),
    }
}
