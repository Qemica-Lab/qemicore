//! Conservative supplied-primitive action groups from exact-source enclosures.
//! Candidate groups are not fitted geometry or selected physical symmetries.
mod prepare;
#[cfg(test)]
mod tests;

use super::{action_groups, enclosure, search_geometry::Input, translation_frame::Frame};
use crate::{Crystal, crystal::admit, lattice::invalid};
use qemicore_common::{QError, Result, ctx::Ctx, hash::ContentHash};
use qemicore_tensor::workspace::Reservation;

/// Native source-enclosed supplied-primitive candidate policy.
pub const METHOD: &str = "native-guarded-primitive-action-search/1";

/// Complete algebraic candidates, with every original site's frame lineage.
#[derive(Debug)]
pub struct Candidates<'ctx> {
    groups: action_groups::Groups<'ctx>,
    source_hash: ContentHash,
    numerator: [[i64; 3]; 3],
    coordinates: [[i64; 3]; 3],
    multiplicity: u32,
    representatives: Vec<usize>,
    mapping: Vec<usize>,
    images: Vec<[i64; 3]>,
    _storage: Reservation<'ctx>,
}

impl Candidates<'_> {
    /// Groups acting on `A*f_representative-ell_representative`, without wrapping.
    /// Necessary bounds and exact closure do not establish physical feasibility.
    pub fn groups(&self) -> &action_groups::Groups<'_> {
        &self.groups
    }
    /// Identity of the unchanged original source, not a rounded primitive cell.
    pub fn source_hash(&self) -> ContentHash {
        self.source_hash
    }
    /// Exact primitive row transform numerator: `B_p=(H/k)*B_source`.
    pub fn numerator(&self) -> [[i64; 3]; 3] {
        self.numerator
    }
    /// Exact integral source-to-primitive fractional transform `A`.
    pub fn coordinate_transform(&self) -> [[i64; 3]; 3] {
        self.coordinates
    }
    /// Supplied translation order, not proof of maximal physical translation.
    pub fn multiplicity(&self) -> u32 {
        self.multiplicity
    }
    /// First original site in every supplied translation orbit, in source order.
    pub fn representatives(&self) -> &[usize] {
        &self.representatives
    }
    /// Primitive-variable index for every original site, including nonrepresentatives.
    pub fn mapping(&self) -> &[usize] {
        &self.mapping
    }
    /// Exact image for every original site; all observations remain fit constraints.
    pub fn primitive_images(&self) -> &[[i64; 3]] {
        &self.images
    }
}

/// Search a supplied primitive frame without treating rounded transforms as exact.
///
/// Enclose `B_p=(H/k)*B_source` and representative `y=A*f-ell` directly from
/// stored source values. Derive inverse bounds from enclosed cofactors, retain
/// noncanonical coordinate-gauge remainders, and feed the same enclosed geometry
/// to both rotation and site-image pools. Enumerate every admitted compatible
/// group using the existing aggregate work ceilings, including ambiguous image
/// branches and nonmaximal groups. No source crystal is rounded, wrapped or fit.
///
/// The supplied frame is primitive only relative to its translation subgroup.
/// Representatives suffice only for necessary search bounds: downstream fitting
/// must retain every original observation and independently check source-relative
/// physical bounds. Unresolved fitting must not be treated as infeasibility.
/// This function does not discover translations, rank physical groups, classify
/// Hall settings or certify accuracy. The guarded pools' IEEE domain applies.
///
/// Outer scratch admits `256*(N+P+1)+4096` bytes and retained lineage admits
/// `128*(N+P+1)+4096`, plus ordinary source hashing and nested action/pool
/// admissions. The supplied frame keeps its own reservation. Extra work is
/// O(N+P) and fixed-size matrix arithmetic; search counters use P sites.
/// Existing small-reservation exemptions remain unchanged.
///
/// # Errors
/// Refuses incompatible frame/species, nonexact coefficient conversion, invalid
/// or unresolved enclosures, unsupported coordinate/image domains, nested search
/// refusal, overflow, work/memory exhaustion and cancellation. No partial result,
/// best-so-far group, tolerance inflation or P1 fallback.
pub fn run<'ctx>(
    ctx: &'ctx Ctx,
    source: &Crystal,
    frame: &Frame<'_>,
    settings: action_groups::Settings,
    limits: action_groups::Limits,
) -> Result<Candidates<'ctx>> {
    let child = ctx.child("symmetry/primitive_search");
    child.check_cancelled()?;
    enclosure::check_environment()?;
    let count = source
        .sites()
        .len()
        .checked_add(frame.representatives().len())
        .and_then(|n| n.checked_add(1))
        .ok_or_else(|| failure("storage size overflow"))?;
    let _scratch = admit(ctx, count, 256)?;
    let storage = admit(ctx, count, 128)?;
    let source_hash = source.content_hash(&child)?;
    let prepared = prepare::run(&child, source, frame)?;
    let groups = action_groups::run_input(
        ctx,
        Input::Enclosed {
            frame: &prepared.frame,
            species: &prepared.species,
            sites: &prepared.sites,
        },
        settings,
        limits,
    )?;
    let out = Candidates {
        groups,
        source_hash,
        numerator: frame.numerator(),
        coordinates: frame.coordinate_transform(),
        multiplicity: frame.multiplicity(),
        representatives: copied(&child, frame.representatives())?,
        mapping: copied(&child, frame.mapping())?,
        images: copied(&child, frame.primitive_images())?,
        _storage: storage,
    };
    child.progress(Some(1), None, Some(1.));
    child.check_cancelled()?;
    Ok(out)
}

fn copied<T: Copy>(ctx: &Ctx, input: &[T]) -> Result<Vec<T>> {
    input
        .iter()
        .map(|value| {
            ctx.check_cancelled()?;
            Ok(*value)
        })
        .collect()
}

fn failure(reason: &str) -> QError {
    invalid("symmetry.primitive_search", reason)
}
