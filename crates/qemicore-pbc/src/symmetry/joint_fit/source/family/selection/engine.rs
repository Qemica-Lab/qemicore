use super::{Candidate, Evidence, Index, Limits, Relation, Work, affine_canonical, containment};
use super::{cross, exhausted, failure};
use crate::{
    Crystal,
    symmetry::{joint_fit::source::family, primitive_searches},
};
use qemicore_common::{Result, ctx::Ctx};

pub(super) fn metadata(l: Limits) -> Result<usize> {
    if l.max_frames == 0
        || l.max_groups == 0
        || l.max_products == 0
        || l.max_pair_tests == 0
        || l.max_comparisons == 0
    {
        return Err(failure("all original ceilings must be positive"));
    }
    containment::validate(l.per_comparison)?;
    let pairs =
        usize::try_from(l.max_comparisons).map_err(|_| exhausted("matrix size conversion"))?;
    l.max_frames
        .checked_add(l.max_groups)
        .and_then(|v| v.checked_add(pairs))
        .and_then(|v| v.checked_add(1))
        .ok_or_else(|| exhausted("metadata size overflow"))
}

pub(super) fn checks<'a>(
    evidence: &'a Evidence<'_, '_, '_, '_>,
    index: Index,
) -> Result<&'a [cross::Check<'a, 'a>]> {
    let Some(cross::Outcome::Groups(groups)) = evidence.outcome(index.frame) else {
        return Err(failure("missing evidence frame"));
    };
    let Some(cross::Group::Checks { checks, .. }) = groups.get(index.group) else {
        return Err(failure("missing faithful target evidence"));
    };
    Ok(checks)
}

pub(super) fn preflight(
    ctx: &Ctx,
    evidence: &Evidence<'_, '_, '_, '_>,
    limits: Limits,
) -> Result<(Vec<Candidate>, Work)> {
    let child = ctx.child("preflight");
    let fits = evidence.fits();
    if fits.frame_count() > limits.max_frames
        || fits.group_count() > limits.max_groups
        || evidence.donors().len() > fits.group_count()
    {
        return Err(exhausted("original frame/group/donor ceiling"));
    }
    let mut candidates = Vec::new();
    let mut expected = Work::default();
    let mut count = 0_usize;
    for frame in 0..fits.frame_count() {
        child.check_cancelled()?;
        match (fits.outcome(frame), evidence.outcome(frame)) {
            (Some(family::Outcome::Rejected(a)), Some(cross::Outcome::Rejected(b))) if a == b => {}
            (Some(family::Outcome::Groups(a)), Some(cross::Outcome::Groups(b)))
                if a.len() == b.len() =>
            {
                count = count
                    .checked_add(a.len())
                    .ok_or_else(|| exhausted("group count overflow"))?;
                for (group, (original, checked)) in a.iter().zip(b).enumerate() {
                    child.check_cancelled()?;
                    let index = Index { frame, group };
                    match (original.outcome(), checked) {
                        (family::GroupOutcome::Rejected(a), cross::Group::Rejected(b))
                            if a == b => {}
                        (
                            family::GroupOutcome::Fitted(_) | family::GroupOutcome::Unresolved(_),
                            cross::Group::Checks {
                                canonical_work,
                                checks,
                            },
                        ) => {
                            let canonical = original
                                .canonical_work()
                                .ok_or_else(|| failure("missing original canonical work"))?;
                            if (evidence.donors().is_empty() && canonical_work.is_some())
                                || (!evidence.donors().is_empty()
                                    && *canonical_work != Some(canonical))
                            {
                                return Err(failure("cross canonical work mismatch"));
                            }
                            let witnessed =
                                validate_checks(&child, checks, evidence.donors(), index)?;
                            candidates.push(Candidate {
                                index,
                                witnessed,
                                dominated_by: None,
                            });
                            add(&mut expected.products, canonical.products)?;
                            add(&mut expected.pair_tests, canonical.pair_tests)?;
                        }
                        _ => return Err(failure("original group outcome mismatch")),
                    }
                }
            }
            _ => return Err(failure("original frame outcome mismatch")),
        }
        child.progress(
            Some(u64::try_from(frame + 1).map_err(|_| exhausted("frame count"))?),
            None,
            None,
        );
        child.check_cancelled()?;
    }
    if count != fits.group_count() {
        return Err(failure("incomplete original groups"));
    }
    let n = u64::try_from(candidates.len()).map_err(|_| exhausted("faithful count conversion"))?;
    expected.comparisons = n
        .checked_mul(n)
        .ok_or_else(|| exhausted("matrix size overflow"))?;
    if expected.products > limits.max_products
        || expected.pair_tests > limits.max_pair_tests
        || expected.comparisons > limits.max_comparisons
    {
        return Err(exhausted("aggregate preparation/comparison ceiling"));
    }
    Ok((candidates, expected))
}

fn validate_checks(
    ctx: &Ctx,
    checks: &[cross::Check<'_, '_>],
    donors: &[Index],
    target: Index,
) -> Result<bool> {
    if checks.len() != donors.len() {
        return Err(failure("incomplete donor evidence"));
    }
    let mut witnessed = false;
    for (check, &donor) in checks.iter().zip(donors) {
        ctx.check_cancelled()?;
        match check {
            cross::Check::Validated(w) if w.donor() == donor && w.target() == target => {
                witnessed = true;
            }
            cross::Check::NotValidated { donor: stored, .. } if *stored == donor => {}
            _ => return Err(failure("donor/target lineage mismatch")),
        }
    }
    Ok(witnessed)
}

pub(super) fn compare(
    ctx: &Ctx,
    original: &Crystal,
    evidence: &Evidence<'_, '_, '_, '_>,
    candidates: &[Candidate],
    expected: Work,
    limits: Limits,
) -> Result<(Vec<Relation>, Work)> {
    let prepare = ctx.child("prepare");
    let mut forms = Vec::with_capacity(candidates.len());
    let mut work = Work::default();
    for (i, entry) in candidates.iter().enumerate() {
        prepare.check_cancelled()?;
        let Some(primitive_searches::Outcome::Candidates(c)) =
            evidence.fits().searches().outcome(entry.index.frame)
        else {
            return Err(failure("missing original candidate frame"));
        };
        let Some(family::Outcome::Groups(groups)) = evidence.fits().outcome(entry.index.frame)
        else {
            return Err(failure("missing original fit frame"));
        };
        let planned = groups
            .get(entry.index.group)
            .and_then(family::Group::canonical_work)
            .ok_or_else(|| failure("missing original canonical plan"))?;
        // Charge the immutable complete group plan BEFORE the nested call.
        // Its public pair control stays positive for a genuinely zero-pair
        // singleton; this does not grant another aggregate comparison.
        add(&mut work.products, planned.products)?;
        add(&mut work.pair_tests, planned.pair_tests)?;
        if work.products > limits.max_products || work.pair_tests > limits.max_pair_tests {
            return Err(exhausted("aggregate canonical ceiling"));
        }
        let form = affine_canonical::run(
            ctx,
            original,
            c,
            entry.index.group,
            affine_canonical::Limits {
                max_products: planned.products,
                max_pair_tests: planned.pair_tests.max(1),
            },
        )?;
        if form.work() != planned {
            return Err(failure("individual canonical work differs from plan"));
        }
        forms.push(form);
        prepare.progress(
            Some(u64::try_from(i + 1).map_err(|_| exhausted("preparation count"))?),
            None,
            None,
        );
        prepare.check_cancelled()?;
    }
    if work.products != expected.products || work.pair_tests != expected.pair_tests {
        return Err(failure("canonical work differs from preflight"));
    }
    let child = ctx.child("comparisons");
    let count =
        usize::try_from(expected.comparisons).map_err(|_| exhausted("matrix count conversion"))?;
    let mut relations = Vec::with_capacity(count);
    for source in &forms {
        for target in &forms {
            child.check_cancelled()?;
            if work.comparisons >= limits.max_comparisons {
                return Err(exhausted("comparison ceiling"));
            }
            let relation = containment::run(ctx, source, target, limits.per_comparison)?;
            relations.push(Relation {
                outcome: relation.outcome(),
                group_index: relation.group_index(),
                work: relation.work(),
            });
            add(&mut work.comparisons, 1)?;
            accumulate(&mut work.containment, relation.work())?;
            child.progress(Some(work.comparisons), None, None);
            child.check_cancelled()?;
        }
    }
    if work.comparisons != expected.comparisons {
        return Err(failure("incomplete comparison matrix"));
    }
    Ok((relations, work))
}

fn accumulate(total: &mut containment::Work, work: containment::Work) -> Result<()> {
    for (sum, value) in [
        (&mut total.rotation_tests, work.rotation_tests),
        (&mut total.coset_generations, work.coset_generations),
        (&mut total.coset_pair_tests, work.coset_pair_tests),
        (&mut total.expanded_operations, work.expanded_operations),
        (&mut total.origin_candidates, work.origin_candidates),
        (&mut total.origin_pair_tests, work.origin_pair_tests),
    ] {
        add(sum, value)?;
    }
    Ok(())
}
fn add(sum: &mut u64, value: u64) -> Result<()> {
    *sum = sum
        .checked_add(value)
        .ok_or_else(|| exhausted("aggregate work overflow"))?;
    Ok(())
}
