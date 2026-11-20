//! Complete bounded pure-translation candidates, without rotation enumeration.
#[cfg(test)]
mod tests;

use super::{action_groups, candidates, search_geometry::Input};
use crate::{Crystal, lattice::invalid};
use qemicore_common::{Result, ctx::Ctx, hash::ContentHash};

/// Native identity-rotation candidate-group discovery policy.
pub const METHOD: &str = "native-guarded-translation-search/1";

/// Explicit aggregate ceilings, with no unused rotation-search controls.
#[derive(Debug, Clone, Copy)]
pub struct Limits {
    /// Sum of `2*N*N` for every eligible target-anchor pool.
    pub site_pairs: u64,
    /// All integer image-box visits, including rejected images.
    pub image_trials: u64,
    /// Retrieved assignment edges, including used-target rejections.
    pub bijection_trials: u64,
    /// Retained distinct permutation/image assignments.
    pub actions: usize,
    /// Subgroup/action visits, including already-present generators.
    pub extension_trials: u64,
    /// Each attempted ordered product charges `N+1`, including early rejects.
    pub product_work: u64,
    /// Retained distinct groups, including identity and nonmaximal groups.
    pub groups: usize,
}

impl Limits {
    pub(super) fn search(self) -> action_groups::Limits {
        action_groups::Limits {
            // Internal shared validation requires positive fields. Neither
            // rotation ceiling is consumed in the identity-only domain.
            rotations: candidates::Limits {
                vector_trials: 1,
                rotation_trials: 1,
            },
            site_pairs: self.site_pairs,
            image_trials: self.image_trials,
            bijection_trials: self.bijection_trials,
            actions: self.actions,
            extension_trials: self.extension_trials,
            product_work: self.product_work,
            groups: self.groups,
        }
    }
}

/// Complete algebraic translation candidates, bound to their unchanged source.
#[derive(Debug)]
pub struct Candidates<'ctx> {
    groups: action_groups::Groups<'ctx>,
    source_hash: ContentHash,
}

impl Candidates<'_> {
    /// Identity-rotation actions and all compatible finite candidate subgroups.
    /// Vector/triple counters are zero; every action retains all source images.
    pub fn groups(&self) -> &action_groups::Groups<'_> {
        &self.groups
    }
    /// Original ordered/unwrapped source identity, not a reduced or fitted cell.
    pub fn source_hash(&self) -> ContentHash {
        self.source_hash
    }
}

/// Discover conservative translation groups before primitive-frame construction.
///
/// Use only the identity rotation, the native anchored site/image enclosure and
/// complete source-ordered assignment/subgroup search. No full rotation pool is
/// constructed, so its coefficient-box limit cannot prematurely reject an
/// elongated supercell. All image branches and nonmaximal groups are retained;
/// work counters aggregate all anchors and branches without resets.
///
/// A candidate group may be nonfaithful on physical positions or have no common
/// bounded fit. It is not a maximal physical translation lattice. A subsequent
/// frame/fitter error is not automatically proof of infeasibility: do not drop
/// unresolved competitors or return a partial group/P1 after exhaustion.
/// Original source geometry and ordinary-job controls remain unchanged.
///
/// Scratch and retained output use the existing action-group admissions:
/// `128*(N+385)+4096`, `64*max_actions*(N+2)+4096`, and
/// `64*max_groups*(384+8)+4096`, plus ordinary source hashing and nested site
/// pools. No rotation-pool reservation or large wrapper allocation is added.
/// Existing small-reservation exemptions and guarded IEEE/image domains apply.
///
/// # Errors
/// Refuses nonbulk sources, invalid settings or nonpositive ceilings, unresolved
/// arithmetic/image domains, checked overflow, work/output/memory exhaustion,
/// the 384-member group-domain limit and cancellation. No partial candidates.
pub fn run<'ctx>(
    ctx: &'ctx Ctx,
    source: &Crystal,
    settings: action_groups::Settings,
    limits: Limits,
) -> Result<Candidates<'ctx>> {
    let child = ctx.child("symmetry/translation_search");
    child.check_cancelled()?;
    if source.periodic() != [true; 3] {
        return Err(invalid(
            "symmetry.translation_search",
            "requires bulk periodicity",
        ));
    }
    let source_hash = source.content_hash(&child)?;
    let groups = action_groups::run_domain(
        ctx,
        Input::Stored(source),
        settings,
        limits.search(),
        action_groups::RotationDomain::Translations,
    )?;
    let out = Candidates {
        groups,
        source_hash,
    };
    child.progress(Some(1), None, Some(1.));
    child.check_cancelled()?;
    Ok(out)
}
