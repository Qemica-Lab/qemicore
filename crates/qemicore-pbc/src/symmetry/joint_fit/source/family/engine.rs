use super::{
    AffineCollision, Group, GroupOutcome, Limits, Outcome, Witness, Work, affine_canonical,
    exhausted, failure, legacy_limits, primitive_fits, primitive_searches,
};
use crate::{
    Crystal,
    crystal::admit,
    symmetry::{joint_fit::source, primitive_search},
};
use primitive_fits::packing;
use qemicore_common::{Result, ctx::Ctx, hash::ContentHash};

pub(super) struct Expected {
    classification: u64,
    products: u64,
    pairs: u64,
    rows: u64,
}
type Classifications = Vec<Vec<Option<AffineCollision>>>;

pub(super) fn classify(
    ctx: &Ctx,
    searches: &primitive_searches::Searches<'_, '_>,
    limits: Limits,
) -> Result<(Classifications, Expected)> {
    let old_limits = legacy_limits(limits);
    let mut plan = packing::preflight(ctx, searches, old_limits)?;
    let _scratch = admit(ctx, plan.packing, 64)?;
    let mut packed = packing::Packing::new(&plan);
    let classification = plan.products;
    let classified = packed.classify(ctx, searches, old_limits, &mut plan)?;
    let faithful = plan
        .products
        .checked_sub(classification)
        .ok_or_else(|| failure("classification work mismatch"))?;
    let products = plan
        .products
        .checked_add(faithful)
        .ok_or_else(|| exhausted("three-pass product overflow"))?;
    if products > limits.max_products {
        return Err(exhausted("three-pass product ceiling"));
    }
    let mut expected = Expected {
        classification,
        products,
        pairs: 0,
        rows: 0,
    };
    for (frame, entries) in classified.iter().enumerate() {
        ctx.check_cancelled()?;
        if let Some(primitive_searches::Outcome::Candidates(candidates)) = searches.outcome(frame) {
            if entries.len() != candidates.groups().group_count() {
                return Err(failure("incomplete group classification"));
            }
            for (group, rejection) in entries.iter().enumerate() {
                ctx.check_cancelled()?;
                if rejection.is_none() {
                    let (pairs, rows) = algebra_counts(candidates, group)?;
                    add(
                        &mut expected.pairs,
                        pairs,
                        limits.max_pair_tests,
                        "canonical pair ceiling",
                    )?;
                    add(
                        &mut expected.rows,
                        rows,
                        limits.max_rows,
                        "generated-row ceiling",
                    )?;
                }
            }
        } else if !entries.is_empty() {
            return Err(failure("rejected frame has classified groups"));
        }
    }
    Ok((classified, expected))
}

pub(super) fn fit<'ctx>(
    ctx: &'ctx Ctx,
    original: &Crystal,
    searches: &primitive_searches::Searches<'_, '_>,
    classified: &Classifications,
    expected: &Expected,
    settings: source::Settings,
    limits: Limits,
) -> Result<(Vec<Outcome<'ctx>>, Work)> {
    let child = ctx.child("symmetry/source_fit_family/groups");
    if classified.len() != searches.frame_count() {
        return Err(failure("incomplete frame classification"));
    }
    let mut budget = Budget {
        limits,
        work: Work {
            products: expected.classification,
            classification_products: expected.classification,
            ..Work::default()
        },
    };
    let mut outcomes = Vec::with_capacity(searches.frame_count());
    let mut visited = 0_u64;
    for (frame, entries) in classified.iter().enumerate() {
        child.check_cancelled()?;
        let outcome = match searches
            .outcome(frame)
            .ok_or_else(|| failure("missing original frame"))?
        {
            primitive_searches::Outcome::Rejected(reason) => Outcome::Rejected(*reason),
            primitive_searches::Outcome::Candidates(candidates) => {
                let mut groups = Vec::with_capacity(entries.len());
                for (group, rejection) in entries.iter().enumerate() {
                    child.check_cancelled()?;
                    let result = if let Some(reason) = rejection {
                        Group {
                            outcome: GroupOutcome::Rejected(*reason),
                            canonical_work: None,
                            constraint_work: None,
                        }
                    } else {
                        fit_group(
                            ctx,
                            original,
                            candidates,
                            (frame, group),
                            settings,
                            &mut budget,
                        )?
                    };
                    groups.push(result);
                    visited = visited
                        .checked_add(1)
                        .ok_or_else(|| exhausted("progress overflow"))?;
                    child.progress(Some(visited), None, None);
                    child.check_cancelled()?;
                }
                Outcome::Groups(groups)
            }
        };
        outcomes.push(outcome);
    }
    if budget.work.products != expected.products
        || budget.work.pair_tests != expected.pairs
        || budget.work.rows != expected.rows
        || usize::try_from(visited).ok() != Some(searches.group_count())
    {
        return Err(failure(
            "actual work or outcome count differs from preflight",
        ));
    }
    child.check_cancelled()?;
    Ok((outcomes, budget.work))
}

fn fit_group<'ctx>(
    ctx: &'ctx Ctx,
    original: &Crystal,
    candidates: &primitive_search::Candidates<'_>,
    indices: (usize, usize),
    settings: source::Settings,
    budget: &mut Budget,
) -> Result<Group<'ctx>> {
    let (frame, group) = indices;
    let iterations = budget.iterations()?;
    let members = candidates
        .groups()
        .group(group)
        .ok_or_else(|| failure("missing original group"))?;
    let products = packing::products(candidates.representatives().len(), members.len())?;
    let (pairs, _) = algebra_counts(candidates, group)?;
    let form = affine_canonical::run(
        ctx,
        original,
        candidates,
        group,
        affine_canonical::Limits {
            max_products: products,
            max_pair_tests: pairs.max(1),
        },
    )?;
    let canonical_work = form.work();
    budget.canonical(canonical_work)?;
    let rows = affine_canonical::constraints::run_remaining(
        ctx,
        &form,
        affine_canonical::constraints::Limits {
            max_rows: budget.limits.max_rows - budget.work.rows,
            max_reductions: budget.limits.max_reductions - budget.work.reductions,
        },
    )?;
    let constraint_work = rows.work();
    budget.constraints(constraint_work)?;
    let attempted = source::attempt(
        ctx,
        original,
        &rows,
        settings,
        source::Limits {
            iterations,
            products,
            projector: budget.limits.projector,
        },
    )?;
    let outcome = match attempted {
        source::Attempt::Fitted(fitted) => {
            budget.attempt(
                fitted.diagnostics().iterations,
                fitted.diagnostics().products,
            )?;
            GroupOutcome::Fitted(Box::new(detach(
                *fitted,
                candidates.source_hash(),
                frame,
                group,
            )))
        }
        source::Attempt::Unresolved(exhaustion) => {
            budget.attempt(exhaustion.iterations, exhaustion.products)?;
            GroupOutcome::Unresolved(exhaustion)
        }
    };
    Ok(Group {
        outcome,
        canonical_work: Some(canonical_work),
        constraint_work: Some(constraint_work),
    })
}

fn detach<'ctx>(
    fitted: source::Fitted<'_, '_, '_, '_, 'ctx>,
    source_hash: ContentHash,
    frame_index: usize,
    group_index: usize,
) -> Witness<'ctx> {
    let source::Fitted {
        constraints: _,
        source,
        primitive,
        corrections,
        translations,
        origin,
        diagnostics,
        _storage: storage,
    } = fitted;
    Witness {
        source_hash,
        frame_index,
        group_index,
        source,
        primitive,
        corrections,
        translations,
        origin,
        diagnostics,
        _storage: storage,
    }
}

fn algebra_counts(
    candidates: &primitive_search::Candidates<'_>,
    group: usize,
) -> Result<(u64, u64)> {
    let m = u64::try_from(
        candidates
            .groups()
            .group(group)
            .ok_or_else(|| failure("missing original group"))?
            .len(),
    )
    .map_err(|_| exhausted("group order overflow"))?;
    let n = u64::try_from(candidates.mapping().len())
        .map_err(|_| exhausted("source count overflow"))?;
    let p = u64::try_from(candidates.representatives().len())
        .map_err(|_| exhausted("representative count overflow"))?;
    let pairs = m
        .checked_sub(1)
        .and_then(|v| m.checked_mul(v))
        .map(|v| v / 2)
        .ok_or_else(|| exhausted("pair count overflow"))?;
    let rows = m
        .checked_mul(p)
        .and_then(|v| v.checked_add(n))
        .and_then(|v| v.checked_mul(3))
        .ok_or_else(|| exhausted("row count overflow"))?;
    Ok((pairs, rows))
}

struct Budget {
    limits: Limits,
    work: Work,
}
impl Budget {
    fn iterations(&self) -> Result<u32> {
        let remaining = self
            .limits
            .max_iterations
            .checked_sub(self.work.iterations)
            .ok_or_else(|| exhausted("iteration accounting overflow"))?;
        let count = remaining.min(u64::from(self.limits.iterations_per_group));
        if count == 0 {
            return Err(exhausted("no iterations remain before next faithful group"));
        }
        u32::try_from(count).map_err(|_| exhausted("iteration conversion overflow"))
    }
    fn canonical(&mut self, work: affine_canonical::Work) -> Result<()> {
        add(
            &mut self.work.canonical_products,
            work.products,
            self.limits.max_products,
            "canonical products",
        )?;
        add(
            &mut self.work.products,
            work.products,
            self.limits.max_products,
            "aggregate products",
        )?;
        add(
            &mut self.work.pair_tests,
            work.pair_tests,
            self.limits.max_pair_tests,
            "canonical pairs",
        )
    }
    fn constraints(&mut self, work: affine_canonical::constraints::Work) -> Result<()> {
        add(
            &mut self.work.rows,
            work.rows,
            self.limits.max_rows,
            "generated rows",
        )?;
        add(
            &mut self.work.reductions,
            work.reductions,
            self.limits.max_reductions,
            "row reductions",
        )
    }
    fn attempt(&mut self, iterations: u32, products: u64) -> Result<()> {
        add(
            &mut self.work.fitting_products,
            products,
            self.limits.max_products,
            "fitting products",
        )?;
        add(
            &mut self.work.products,
            products,
            self.limits.max_products,
            "aggregate products",
        )?;
        add(
            &mut self.work.iterations,
            u64::from(iterations),
            self.limits.max_iterations,
            "aggregate iterations",
        )
    }
}

fn add(target: &mut u64, value: u64, ceiling: u64, message: &str) -> Result<()> {
    let next = target
        .checked_add(value)
        .filter(|&v| v <= ceiling)
        .ok_or_else(|| exhausted(message))?;
    *target = next;
    Ok(())
}
