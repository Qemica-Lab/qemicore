//! Source-bound exact frame outcomes for every discovered translation group.
//! This retains candidates and exact rejections; it does not select a physical cell.
#[cfg(test)]
mod tests;

use super::{Operation, action_groups::Groups, lifted, translation_frame, translation_search};
use crate::{Crystal, crystal::admit, lattice::invalid};
use qemicore_common::{QError, Result, ctx::Ctx, hash::ContentHash};
use qemicore_tensor::workspace::Reservation;

/// Native all-candidate frame composition policy, without physical selection.
pub const METHOD: &str = "native-source-bound-translation-frames/1";

/// Aggregate family ceilings, never reset between candidate groups.
#[derive(Debug, Clone, Copy)]
pub struct Limits {
    /// Maximum number of outcomes, including exact rejections; also bounds storage.
    pub max_groups: usize,
    /// Sum of lifted resolver work `m_g*m_g*(2*N+1)` over every candidate group.
    pub max_products: u64,
}

/// Ordered exact outcomes tied by borrow to their original search/action family.
#[derive(Debug)]
pub struct Frames<'input, 'ctx> {
    candidates: &'input translation_search::Candidates<'input>,
    outcomes: Vec<translation_frame::Candidate<'ctx>>,
    products: u64,
    _storage: Reservation<'ctx>,
}

impl Frames<'_, '_> {
    /// Original immutable search; local operation indices refer to its group members.
    pub fn candidates(&self) -> &translation_search::Candidates<'_> {
        self.candidates
    }
    /// Verified original ordered/unwrapped source identity, not a fitted crystal.
    pub fn source_hash(&self) -> ContentHash {
        self.candidates.source_hash()
    }
    /// One outcome per original group, including all exact rejected candidates.
    pub fn group_count(&self) -> usize {
        self.outcomes.len()
    }
    /// Outcome in the search's original group order; no ranking or deduplication.
    pub fn outcome(&self, group: usize) -> Option<&translation_frame::Candidate<'_>> {
        self.outcomes.get(group)
    }
    /// Aggregate exact resolver work, including groups with typed rejections.
    pub fn product_tests(&self) -> u64 {
        self.products
    }
}

/// Classify every discovered translation group against its unchanged source.
///
/// Recheck the source hash before deriving frames. Keep the original candidate
/// family borrowed so every frame/rejection remains bound to the precise supplied
/// actions. Preserve nonmaximal groups and typed rejections in their input order.
/// An accepted frame is not a fitted structure or a maximal physical translation
/// lattice. No source geometry, charge or ordinary-job control is changed.
///
/// Preflight the total `sum m_g*m_g*(2*N+1)` resolver work and the group ceiling
/// before classification. Packing and the classifier's other exact algebra are
/// additional work. Retain `128*(max_groups+1)+4096` bytes for outcome metadata;
/// packing scratch admits `64*max(m_g)*(N+2)+4096`. Ordinary source hashing
/// precedes these reservations. Each accepted frame and each nested classifier
/// call has its own existing admissions; the borrowed search keeps its storage.
/// Small-reservation exemptions remain unchanged. Check cancellation throughout
/// traversal/copying and after the complete output is constructed.
///
/// # Errors
/// Refuses invalid ceilings, nonbulk or changed sources, invalid action dimensions,
/// checked size/work overflow, group/product/memory exhaustion and cancellation.
/// Every unresolved classifier error propagates; never return a classified prefix
/// or convert a generic error into physical infeasibility.
pub fn run<'input, 'ctx>(
    ctx: &'ctx Ctx,
    source: &Crystal,
    candidates: &'input translation_search::Candidates<'input>,
    limits: Limits,
) -> Result<Frames<'input, 'ctx>> {
    let child = ctx.child("symmetry/translation_frames");
    child.check_cancelled()?;
    if limits.max_groups == 0 || limits.max_products == 0 {
        return Err(failure("group and product ceilings must be positive"));
    }
    if source.periodic() != [true; 3] {
        return Err(failure("requires bulk periodicity"));
    }
    if source.content_hash(&child)? != candidates.source_hash() {
        return Err(failure("candidate source identity does not match"));
    }
    let n = source.sites().len();
    let groups = candidates.groups();
    let (products, largest) = preflight(&child, groups, n, limits)?;
    let output_count = limits
        .max_groups
        .checked_add(1)
        .ok_or_else(|| failure("output size overflow"))?;
    let packing_count = n
        .checked_add(2)
        .and_then(|v| largest.checked_mul(v))
        .ok_or_else(|| failure("packing size overflow"))?;
    let storage = admit(ctx, output_count, 128)?;
    let _scratch = admit(ctx, packing_count, 64)?;
    // The preceding checked largest*(n+2) also bounds largest*n.
    let mut packing = Packing {
        rotations: Vec::with_capacity(largest),
        images: Vec::with_capacity(largest * n),
    };
    let mut outcomes = Vec::with_capacity(groups.group_count());
    for index in 0..groups.group_count() {
        child.check_cancelled()?;
        let members = members(groups, index)?;
        packing.fill(&child, groups, members, n)?;
        let outcome = translation_frame::classify(
            ctx,
            source,
            &packing.rotations,
            &packing.images,
            work(n, members.len())?,
        )?;
        outcomes.push(outcome);
        let iteration = u64::try_from(index)
            .ok()
            .and_then(|v| v.checked_add(1))
            .ok_or_else(|| failure("progress count overflow"))?;
        child.progress(Some(iteration), None, None);
        child.check_cancelled()?;
    }
    let out = Frames {
        candidates,
        outcomes,
        products,
        _storage: storage,
    };
    child.progress(None, None, Some(1.));
    child.check_cancelled()?;
    Ok(out)
}

fn preflight(ctx: &Ctx, groups: &Groups<'_>, n: usize, limits: Limits) -> Result<(u64, usize)> {
    if groups.group_count() == 0 {
        return Err(failure("candidate family is empty"));
    }
    if groups.group_count() > limits.max_groups {
        return Err(exhausted("aggregate group ceiling exceeded"));
    }
    let mut products = 0_u64;
    let mut largest = 0;
    for index in 0..groups.group_count() {
        ctx.check_cancelled()?;
        let m = members(groups, index)?.len();
        if m == 0 || m > lifted::MAX_ORDER {
            return Err(failure("invalid candidate group order"));
        }
        products = products
            .checked_add(work(n, m)?)
            .ok_or_else(|| failure("aggregate product count overflow"))?;
        if products > limits.max_products {
            return Err(exhausted("aggregate product ceiling exceeded"));
        }
        largest = largest.max(m);
    }
    Ok((products, largest))
}

fn members<'a>(groups: &'a Groups<'_>, index: usize) -> Result<&'a [usize]> {
    groups
        .group(index)
        .ok_or_else(|| failure("candidate group index is absent"))
}

fn work(n: usize, m: usize) -> Result<u64> {
    let n = u64::try_from(n).map_err(|_| failure("site count overflow"))?;
    let m = u64::try_from(m).map_err(|_| failure("group count overflow"))?;
    n.checked_mul(2)
        .and_then(|v| v.checked_add(1))
        .and_then(|v| m.checked_mul(m)?.checked_mul(v))
        .ok_or_else(|| failure("product count overflow"))
}

struct Packing {
    rotations: Vec<[[i32; 3]; 3]>,
    images: Vec<lifted::SiteImage>,
}

impl Packing {
    fn fill(&mut self, ctx: &Ctx, groups: &Groups<'_>, members: &[usize], n: usize) -> Result<()> {
        self.rotations.clear();
        self.images.clear();
        for &index in members {
            ctx.check_cancelled()?;
            let action = groups
                .action(index)
                .ok_or_else(|| failure("candidate action index is absent"))?;
            if action.images.len() != n || *action.rotation != Operation::IDENTITY.rotation {
                return Err(failure("invalid translation action dimensions or rotation"));
            }
            self.rotations.push(*action.rotation);
            for &image in action.images {
                ctx.check_cancelled()?;
                self.images.push(image);
            }
        }
        Ok(())
    }
}

fn failure(message: &str) -> QError {
    invalid("symmetry.translation_frames", message)
}

fn exhausted(message: &str) -> QError {
    QError::Unsupported {
        what: format!("symmetry.translation_frames: {message}"),
        hint: Some(
            "supply adequate aggregate group/product ceilings; no partial family is returned"
                .into(),
        ),
    }
}
