//! Source-bound exact full-translation representation of one affine candidate.
//! This is not physical symmetry selection or equivalence of fitted geometries.
pub mod compare;
pub mod constraints;
pub mod containment;
mod data;
mod math;
#[cfg(test)]
mod tests;

use super::{lifted, primitive_search};
use crate::{Crystal, crystal::admit, lattice::invalid};
use qemicore_common::{QError, Result, ctx::Ctx, hash::ContentHash};
use qemicore_tensor::workspace::Reservation;

/// Version of the native source-bound full-translation representation policy.
pub const METHOD: &str = "native-source-bound-affine-canonical/1";

/// Positive work ceilings for one supplied candidate, without implicit defaults.
#[derive(Debug, Clone, Copy)]
pub struct Limits {
    /// Lifted resolver pair/site/cochain work, `m*m*(2*P+1)`.
    pub max_products: u64,
    /// Complete original-operation separation visits, `m*(m-1)/2`.
    pub max_pair_tests: u64,
}

/// Actual resolver and affine-separation counts; other preparation is additional.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Work {
    /// Exact lifted resolver work, on supplied primitive representative sites.
    pub products: u64,
    /// Every original operation pair, including pairs with different rotations.
    pub pair_tests: u64,
}

/// One point-quotient operation, in the full source-relative primitive basis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PointOperation {
    /// Exact canonical rotation; coefficients may exceed the input bound 1024.
    pub rotation: [[i128; 3]; 3],
    /// Canonical translation residue over [`Form::denominator`].
    pub numerator: [i64; 3],
    /// First local supplied-group operation represented by this quotient entry.
    pub original_operation: usize,
}

/// Reusable algebraic form, borrowed from its complete original source lineage.
#[derive(Debug)]
pub struct Form<'input, 'ctx> {
    candidates: &'input primitive_search::Candidates<'input>,
    group_index: usize,
    rotations: Vec<[[i32; 3]; 3]>,
    data: data::Data,
    work: Work,
    _storage: Reservation<'ctx>,
}

impl Form<'_, '_> {
    /// Original immutable candidates, retaining every source observation/image.
    pub fn candidates(&self) -> &primitive_search::Candidates<'_> {
        self.candidates
    }
    /// Original ordered and unwrapped source identity.
    pub fn source_hash(&self) -> ContentHash {
        self.candidates.source_hash()
    }
    /// Exact original candidate-group index, without ranking or deduplication.
    pub fn group_index(&self) -> usize {
        self.group_index
    }
    /// Row Hermite numerator F: full primitive vectors are F/index times source.
    pub fn numerator(&self) -> [[i64; 3]; 3] {
        self.data.numerator
    }
    /// Full translation index relative to the source, including extra translations.
    pub fn index(&self) -> u32 {
        self.data.index
    }
    /// Integral source-to-full fractional coordinate transform.
    pub fn coordinate_transform(&self) -> [[i64; 3]; 3] {
        self.data.coordinates
    }
    /// Integral supplied-primitive-to-full coordinate transform, determinant q.
    pub fn supplied_to_canonical(&self) -> [[i64; 3]; 3] {
        self.data.supplied_to_canonical
    }
    /// Original bounded rotations in supplied-group member order.
    pub fn rotations(&self) -> &[[[i32; 3]; 3]] {
        &self.rotations
    }
    /// Original supplied-basis translation residues, in the same operation order.
    pub fn translation_numerators(&self) -> &[[i64; 3]] {
        &self.data.translations
    }
    /// Unwrapped carry-average numerators paired with the original site images.
    /// Use the same [`Self::denominator`], without changing the algebraic origin.
    /// Wrapped affine residues cannot replace these in unchanged image equations.
    pub fn lifted_translation_numerators(&self) -> &[[i64; 3]] {
        &self.data.lifted_translations
    }
    /// Positive common denominator, equal to the original finite group order.
    pub fn denominator(&self) -> u32 {
        self.data.denominator
    }
    /// Local original-operation indices of the identity-rotation kernel.
    pub fn kernel_operations(&self) -> &[usize] {
        &self.data.kernel
    }
    /// Point-quotient representatives, sorted by their exact canonical rotations.
    pub fn point_operations(&self) -> &[PointOperation] {
        &self.data.points
    }
    /// Quotient-entry index for each original supplied-group operation.
    pub fn point_indices(&self) -> &[usize] {
        &self.data.point_indices
    }
    /// Actual work, not a physical feasibility or accuracy certificate.
    pub fn work(&self) -> Work {
        self.work
    }
}

/// Canonicalize the full translation lattice of one source-bound affine group.
///
/// Recheck the source hash and all-site lineage, pack the chosen group in its
/// original order and resolve its exact cochain. Reject nonfaithful operations.
/// Reduce the identity-rotation kernel's translation lattice and compose it with
/// the supplied frame by checked integer row-Hermite operations. Verify exact
/// inverse/conjugation and quotient identities; retain original and canonical
/// operations with local-index lineage. Source geometry is never transformed.
///
/// Packing scratch admits `64*m*(P+2)+4096` bytes; canonical scratch admits
/// `512*(m+4)+4096`; output admits `512*(m+1)+4096`. Source hashing and the
/// nested resolver retain their existing admissions, and the borrowed candidate
/// has independent storage. The small-reservation policy is unchanged.
/// Hash/lineage scans, packing, sorting, matrix/Hermite algebra and linear
/// quotient checks are additional to the two declared work counters.
///
/// This form is relative to the original source basis, not a conventional or
/// Niggli setting, Hall assignment, origin alignment, physical fit or selection.
/// Affine-group comparisons and equivalence of site actions/geometries are
/// separate obligations. Unresolved numerical attempts must not be discarded.
///
/// # Errors
/// Invalid controls/source/binding/group, nonfaithfulness, nonexact division,
/// integer overflow, inconsistent identities, exhausted work/memory and
/// cancellation return no partial form and no infeasibility claim.
pub fn run<'input, 'ctx>(
    ctx: &'ctx Ctx,
    source: &Crystal,
    candidates: &'input primitive_search::Candidates<'input>,
    group_index: usize,
    limits: Limits,
) -> Result<Form<'input, 'ctx>> {
    let child = ctx.child("symmetry/affine_canonical");
    child.check_cancelled()?;
    if limits.max_products == 0 || limits.max_pair_tests == 0 {
        return Err(failure("work ceilings must be positive"));
    }
    if source.periodic() != [true; 3] || source.content_hash(&child)? != candidates.source_hash() {
        return Err(failure("requires the unchanged bulk candidate source"));
    }
    lineage(&child, source, candidates)?;
    let members = candidates
        .groups()
        .group(group_index)
        .ok_or_else(|| failure("candidate group index is absent"))?;
    let plan = plan(members.len(), candidates.representatives().len(), limits)?;
    let _packing = admit(ctx, plan.packing, 64)?;
    let _scratch = admit(ctx, plan.canonical, 512)?;
    let storage = admit(ctx, plan.output, 512)?;
    let (rotations, images) = pack(&child, source, candidates, members, plan.images)?;
    let resolution = lifted::run(
        &child,
        &rotations,
        &images,
        candidates.representatives().len(),
        limits.max_products,
    )?;
    let data = data::build(
        &child,
        candidates.numerator(),
        candidates.multiplicity(),
        &rotations,
        &resolution,
    )?;
    let work = Work {
        products: resolution.product_tests(),
        pair_tests: data.pair_tests,
    };
    if work != plan.work {
        return Err(failure("actual work differs from preflight"));
    }
    let out = Form {
        candidates,
        group_index,
        rotations,
        data,
        work,
        _storage: storage,
    };
    child.progress(None, None, Some(1.));
    child.check_cancelled()?;
    Ok(out)
}

struct Plan {
    packing: usize,
    canonical: usize,
    output: usize,
    images: usize,
    work: Work,
}

fn plan(m: usize, p: usize, limits: Limits) -> Result<Plan> {
    if m == 0 || m > lifted::MAX_ORDER || p == 0 {
        return Err(failure("invalid group or representative count"));
    }
    let order = u64::try_from(m).map_err(|_| exhausted("group size overflow"))?;
    let sites = u64::try_from(p).map_err(|_| exhausted("site size overflow"))?;
    let products = sites
        .checked_mul(2)
        .and_then(|n| n.checked_add(1))
        .and_then(|n| order.checked_mul(order)?.checked_mul(n))
        .ok_or_else(|| exhausted("resolver work overflow"))?;
    let pair_tests = order
        .checked_mul(order - 1)
        .ok_or_else(|| exhausted("pair work overflow"))?
        / 2;
    if products > limits.max_products || pair_tests > limits.max_pair_tests {
        return Err(exhausted("work ceiling exceeded"));
    }
    let packing = p
        .checked_add(2)
        .and_then(|n| m.checked_mul(n))
        .ok_or_else(|| exhausted("packing size overflow"))?;
    Ok(Plan {
        packing,
        canonical: m
            .checked_add(4)
            .ok_or_else(|| exhausted("canonical size overflow"))?,
        output: m
            .checked_add(1)
            .ok_or_else(|| exhausted("output size overflow"))?,
        images: m
            .checked_mul(p)
            .ok_or_else(|| exhausted("image size overflow"))?,
        work: Work {
            products,
            pair_tests,
        },
    })
}

fn lineage(
    ctx: &Ctx,
    source: &Crystal,
    candidates: &primitive_search::Candidates<'_>,
) -> Result<()> {
    let n = source.sites().len();
    let p = candidates.representatives().len();
    let k = usize::try_from(candidates.multiplicity())
        .map_err(|_| exhausted("frame index overflow"))?;
    if k == 0
        || k > lifted::MAX_ORDER
        || p == 0
        || p.checked_mul(k) != Some(n)
        || candidates.mapping().len() != n
        || candidates.primitive_images().len() != n
    {
        return Err(failure("inconsistent original observation dimensions"));
    }
    if math::frame(candidates.numerator(), candidates.multiplicity())?
        != candidates.coordinate_transform()
    {
        return Err(failure("supplied frame coordinate identity differs"));
    }
    for (point, &representative) in candidates.representatives().iter().enumerate() {
        ctx.check_cancelled()?;
        if candidates.mapping().get(representative) != Some(&point) {
            return Err(failure("representative lineage differs"));
        }
    }
    for (i, &point) in candidates.mapping().iter().enumerate() {
        ctx.check_cancelled()?;
        let representative = candidates
            .representatives()
            .get(point)
            .and_then(|&r| source.sites().get(r))
            .ok_or_else(|| failure("missing original representative"))?;
        if source.sites()[i].z != representative.z {
            return Err(failure("original observation species differ"));
        }
    }
    Ok(())
}

type Packed = (Vec<[[i32; 3]; 3]>, Vec<lifted::SiteImage>);

fn pack(
    ctx: &Ctx,
    source: &Crystal,
    candidates: &primitive_search::Candidates<'_>,
    members: &[usize],
    image_count: usize,
) -> Result<Packed> {
    let p = candidates.representatives().len();
    let mut rotations = Vec::with_capacity(members.len());
    let mut images = Vec::with_capacity(image_count);
    for &member in members {
        ctx.check_cancelled()?;
        let action = candidates
            .groups()
            .action(member)
            .ok_or_else(|| failure("missing candidate action"))?;
        if action.images.len() != p {
            return Err(failure("candidate action dimensions differ"));
        }
        rotations.push(*action.rotation);
        for (point, &image) in action.images.iter().enumerate() {
            ctx.check_cancelled()?;
            let target = candidates
                .representatives()
                .get(image.target)
                .ok_or_else(|| failure("candidate target representative is absent"))?;
            if source.sites()[candidates.representatives()[point]].z != source.sites()[*target].z {
                return Err(failure("candidate action changes original species"));
            }
            images.push(image);
        }
    }
    if images.len() != image_count {
        return Err(failure("packed image count differs"));
    }
    Ok((rotations, images))
}

fn failure(message: &str) -> QError {
    invalid("symmetry.affine_canonical", message)
}
fn exhausted(message: &str) -> QError {
    QError::Unsupported {
        what: format!("native affine canonicalization: {message}"),
        hint: None,
    }
}
