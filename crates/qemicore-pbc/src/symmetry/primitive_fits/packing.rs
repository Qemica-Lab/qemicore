use super::{AffineCollision, Limits, exhausted, failure};
use crate::symmetry::{action_groups::Groups, lifted, primitive_searches, translation_frame};
use qemicore_common::{Result, ctx::Ctx};

pub(in crate::symmetry) struct Plan {
    pub groups: usize,
    pub products: u64,
    pub packing: usize,
    order: usize,
    images: usize,
}

pub(in crate::symmetry) fn preflight(
    ctx: &Ctx,
    searches: &primitive_searches::Searches<'_, '_>,
    limits: Limits,
) -> Result<Plan> {
    if searches.frame_count() == 0 || searches.frame_count() != searches.frames().group_count() {
        return Err(failure("empty or inconsistent frame/search family"));
    }
    if searches.frame_count() > limits.max_frames {
        return Err(exhausted("aggregate frame ceiling exceeded"));
    }
    let mut plan = Plan {
        groups: 0,
        products: 0,
        packing: 0,
        order: 0,
        images: 0,
    };
    for index in 0..searches.frame_count() {
        ctx.check_cancelled()?;
        match (searches.outcome(index), searches.frames().outcome(index)) {
            (
                Some(primitive_searches::Outcome::Rejected(a)),
                Some(translation_frame::Candidate::Rejected(b)),
            ) if a == b => (),
            (
                Some(primitive_searches::Outcome::Candidates(candidates)),
                Some(translation_frame::Candidate::Frame(frame)),
            ) => {
                if candidates.source_hash() != searches.source_hash()
                    || candidates.numerator() != frame.numerator()
                    || candidates.coordinate_transform() != frame.coordinate_transform()
                    || candidates.multiplicity() != frame.multiplicity()
                    || !same(ctx, candidates.representatives(), frame.representatives())?
                    || !same(ctx, candidates.mapping(), frame.mapping())?
                    || !same(ctx, candidates.primitive_images(), frame.primitive_images())?
                {
                    return Err(failure("candidate lineage differs from the original frame"));
                }
                add(
                    ctx,
                    candidates.groups(),
                    frame.representatives().len(),
                    limits,
                    &mut plan,
                )?;
            }
            _ => return Err(failure("inconsistent frame/search binding")),
        }
    }
    if plan.groups != searches.group_count() {
        return Err(failure("inconsistent aggregate group count"));
    }
    Ok(plan)
}

fn same<T: PartialEq>(ctx: &Ctx, left: &[T], right: &[T]) -> Result<bool> {
    if left.len() != right.len() {
        return Ok(false);
    }
    for (a, b) in left.iter().zip(right) {
        ctx.check_cancelled()?;
        if a != b {
            return Ok(false);
        }
    }
    Ok(true)
}

fn add(ctx: &Ctx, groups: &Groups<'_>, n: usize, limits: Limits, plan: &mut Plan) -> Result<()> {
    if n == 0 || groups.group_count() == 0 {
        return Err(failure("empty primitive candidate family"));
    }
    plan.groups = plan
        .groups
        .checked_add(groups.group_count())
        .ok_or_else(|| failure("aggregate group count overflow"))?;
    if plan.groups > limits.max_groups {
        return Err(exhausted("aggregate group ceiling exceeded"));
    }
    for index in 0..groups.group_count() {
        ctx.check_cancelled()?;
        let m = groups
            .group(index)
            .ok_or_else(|| failure("missing group index"))?
            .len();
        if m == 0 || m > lifted::MAX_ORDER {
            return Err(failure("invalid candidate group order"));
        }
        plan.products = plan
            .products
            .checked_add(products(n, m)?)
            .ok_or_else(|| failure("aggregate product count overflow"))?;
        if plan.products > limits.max_products {
            return Err(exhausted("aggregate product ceiling exceeded"));
        }
        let count = n
            .checked_add(2)
            .and_then(|v| m.checked_mul(v))
            .ok_or_else(|| failure("packing size overflow"))?;
        plan.packing = plan.packing.max(count);
        plan.order = plan.order.max(m);
        // The preceding m*(n+2) check also bounds m*n.
        plan.images = plan.images.max(m * n);
    }
    Ok(())
}

pub(in crate::symmetry) fn products(n: usize, m: usize) -> Result<u64> {
    let n = u64::try_from(n).map_err(|_| failure("site count overflow"))?;
    let m = u64::try_from(m).map_err(|_| failure("group count overflow"))?;
    n.checked_mul(2)
        .and_then(|v| v.checked_add(1))
        .and_then(|v| m.checked_mul(m)?.checked_mul(v))
        .ok_or_else(|| failure("product count overflow"))
}

pub(in crate::symmetry) struct Packing {
    pub rotations: Vec<[[i32; 3]; 3]>,
    pub images: Vec<lifted::SiteImage>,
}

impl Packing {
    pub(in crate::symmetry) fn new(plan: &Plan) -> Self {
        Self {
            rotations: Vec::with_capacity(plan.order),
            images: Vec::with_capacity(plan.images),
        }
    }
    pub(in crate::symmetry) fn classify(
        &mut self,
        ctx: &Ctx,
        searches: &primitive_searches::Searches<'_, '_>,
        limits: Limits,
        plan: &mut Plan,
    ) -> Result<Vec<Vec<Option<AffineCollision>>>> {
        let child = ctx.child("classification");
        let mut classified = Vec::with_capacity(searches.frame_count());
        let mut visited = 0_u64;
        for frame in 0..searches.frame_count() {
            child.check_cancelled()?;
            let mut entries = Vec::new();
            if let Some(primitive_searches::Outcome::Candidates(candidates)) =
                searches.outcome(frame)
            {
                let groups = candidates.groups();
                let n = candidates.representatives().len();
                entries.reserve_exact(groups.group_count());
                for index in 0..groups.group_count() {
                    child.check_cancelled()?;
                    let members = groups
                        .group(index)
                        .ok_or_else(|| failure("missing group index"))?;
                    self.fill(&child, groups, members, n)?;
                    let count = products(n, members.len())?;
                    let resolution = lifted::run(&child, &self.rotations, &self.images, n, count)?;
                    let rejection = collision(&child, &self.rotations, &resolution)?;
                    if rejection.is_none() {
                        plan.products = plan
                            .products
                            .checked_add(count)
                            .ok_or_else(|| failure("aggregate product count overflow"))?;
                        if plan.products > limits.max_products {
                            return Err(exhausted(
                                "aggregate classification/fitting product ceiling exceeded",
                            ));
                        }
                    }
                    entries.push(rejection);
                    visited = visited
                        .checked_add(1)
                        .ok_or_else(|| failure("progress overflow"))?;
                    child.progress(Some(visited), None, None);
                    child.check_cancelled()?;
                }
            }
            classified.push(entries);
        }
        Ok(classified)
    }
    pub(in crate::symmetry) fn fill(
        &mut self,
        ctx: &Ctx,
        groups: &Groups<'_>,
        members: &[usize],
        n: usize,
    ) -> Result<()> {
        self.rotations.clear();
        self.images.clear();
        if members.len() > self.rotations.capacity()
            || members
                .len()
                .checked_mul(n)
                .is_none_or(|count| count > self.images.capacity())
        {
            return Err(failure("packing exceeds the admitted capacities"));
        }
        for &index in members {
            ctx.check_cancelled()?;
            let action = groups
                .action(index)
                .ok_or_else(|| failure("missing action index"))?;
            if action.images.len() != n {
                return Err(failure("invalid primitive action dimensions"));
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

fn collision(
    ctx: &Ctx,
    rotations: &[[[i32; 3]; 3]],
    resolution: &lifted::Resolution<'_>,
) -> Result<Option<AffineCollision>> {
    let denominator = i64::from(resolution.denominator());
    for (second, rotation) in rotations.iter().enumerate() {
        let residue =
            resolution.translation_numerators()[second].map(|v| v.rem_euclid(denominator));
        for (first, previous) in rotations.iter().enumerate().take(second) {
            ctx.check_cancelled()?;
            if rotation == previous
                && residue
                    == resolution.translation_numerators()[first].map(|v| v.rem_euclid(denominator))
            {
                return Ok(Some(AffineCollision {
                    first,
                    second,
                    residue,
                    denominator: resolution.denominator(),
                }));
            }
        }
    }
    Ok(None)
}
