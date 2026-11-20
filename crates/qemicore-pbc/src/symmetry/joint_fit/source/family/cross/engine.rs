use super::{Check, Fits, Group, Index, Limits, Outcome, Witness, Work, exhausted, failure};
use crate::{
    Crystal,
    symmetry::{
        affine_canonical,
        joint_fit::source::{family, validation},
        primitive_fits::packing,
        primitive_searches,
    },
};
use qemicore_common::{Result, ctx::Ctx};

pub(super) fn metadata_count(l: Limits) -> Result<usize> {
    if l.max_frames == 0
        || l.max_groups == 0
        || l.max_donors == 0
        || l.max_checks == 0
        || l.max_products == 0
        || l.max_pair_tests == 0
    {
        return Err(failure("all original ceilings must be positive"));
    }
    let checks = usize::try_from(l.max_checks).map_err(|_| exhausted("check count conversion"))?;
    l.max_frames
        .checked_add(l.max_groups)
        .and_then(|v| v.checked_add(l.max_donors))
        .and_then(|v| v.checked_add(checks))
        .and_then(|v| v.checked_add(1))
        .ok_or_else(|| exhausted("metadata count overflow"))
}

pub(super) fn preflight(ctx: &Ctx, fits: &Fits<'_, '_>, l: Limits) -> Result<(Vec<Index>, Work)> {
    if fits.frame_count() != fits.searches.frame_count() {
        return Err(failure("incomplete original frame outcomes"));
    }
    if fits.frame_count() > l.max_frames || fits.group_count() > l.max_groups {
        return Err(exhausted("frame/group ceiling"));
    }
    let mut donors = Vec::new();
    let mut faithful = 0_u64;
    let mut groups_seen = 0_usize;
    let mut work = Work::default();
    for (frame, outcome) in fits.outcomes.iter().enumerate() {
        ctx.check_cancelled()?;
        match (outcome, fits.searches.outcome(frame)) {
            (family::Outcome::Rejected(a), Some(primitive_searches::Outcome::Rejected(b)))
                if a == b => {}
            (family::Outcome::Groups(groups), Some(primitive_searches::Outcome::Candidates(c))) => {
                if groups.len() != c.groups().group_count() || c.source_hash() != fits.source_hash()
                {
                    return Err(failure("incomplete original group lineage"));
                }
                groups_seen = groups_seen
                    .checked_add(groups.len())
                    .ok_or_else(|| exhausted("group count overflow"))?;
                for (group, entry) in groups.iter().enumerate() {
                    ctx.check_cancelled()?;
                    let index = Index { frame, group };
                    if let family::GroupOutcome::Rejected(_) = entry.outcome {
                        if entry.canonical_work.is_some() || entry.constraint_work.is_some() {
                            return Err(failure("rejected group has numerical work"));
                        }
                        continue;
                    }
                    let canonical = entry
                        .canonical_work
                        .ok_or_else(|| failure("missing original canonical work"))?;
                    if entry.constraint_work.is_none() {
                        return Err(failure("missing original constraint work"));
                    }
                    let m = c
                        .groups()
                        .group(group)
                        .ok_or_else(|| failure("missing original target"))?
                        .len();
                    let products = packing::products(c.representatives().len(), m)?;
                    let m = u64::try_from(m).map_err(|_| exhausted("group order conversion"))?;
                    let pairs = m
                        .checked_sub(1)
                        .and_then(|v| v.checked_mul(m))
                        .map(|v| v / 2)
                        .ok_or_else(|| exhausted("canonical pair overflow"))?;
                    if canonical.products != products || canonical.pair_tests != pairs {
                        return Err(failure("original canonical work mismatch"));
                    }
                    add(&mut faithful, 1)?;
                    add(&mut work.canonical_products, products)?;
                    add(&mut work.pair_tests, pairs)?;
                    if let family::GroupOutcome::Fitted(w) = &entry.outcome {
                        if w.source_hash() != fits.source_hash()
                            || w.frame_index() != frame
                            || w.group_index() != group
                        {
                            return Err(failure("donor lineage mismatch"));
                        }
                        if donors.len() >= l.max_donors {
                            return Err(exhausted("donor ceiling"));
                        }
                        donors.push(index);
                    }
                }
            }
            _ => return Err(failure("original frame outcome mismatch")),
        }
    }
    if groups_seen != fits.group_count() {
        return Err(failure("original group count mismatch"));
    }
    let d = u64::try_from(donors.len()).map_err(|_| exhausted("donor count conversion"))?;
    if d == 0 {
        return Ok((donors, Work::default()));
    }
    work.checks = d
        .checked_mul(faithful)
        .ok_or_else(|| exhausted("matrix size overflow"))?;
    work.validation_products = d
        .checked_mul(work.canonical_products)
        .ok_or_else(|| exhausted("validation products overflow"))?;
    work.products = work
        .canonical_products
        .checked_add(work.validation_products)
        .ok_or_else(|| exhausted("total products overflow"))?;
    if work.checks > l.max_checks
        || work.products > l.max_products
        || work.pair_tests > l.max_pair_tests
    {
        return Err(exhausted("aggregate check/product/pair ceiling"));
    }
    Ok((donors, work))
}

pub(super) fn check<'family, 'ctx>(
    ctx: &'ctx Ctx,
    original: &Crystal,
    fits: &'family Fits<'_, '_>,
    donors: &[Index],
    expected: Work,
) -> Result<(Vec<Outcome<'family, 'ctx>>, Work)> {
    let child = ctx.child("symmetry/source_family_cross/checks");
    let mut work = Work::default();
    let mut outcomes = Vec::with_capacity(fits.frame_count());
    for (frame, outcome) in fits.outcomes.iter().enumerate() {
        child.check_cancelled()?;
        outcomes.push(match outcome {
            family::Outcome::Rejected(r) => Outcome::Rejected(*r),
            family::Outcome::Groups(groups) => {
                let mut results = Vec::with_capacity(groups.len());
                for (group, entry) in groups.iter().enumerate() {
                    child.check_cancelled()?;
                    results.push(match &entry.outcome {
                        family::GroupOutcome::Rejected(r) => Group::Rejected(*r),
                        _ if donors.is_empty() => Group::Checks {
                            canonical_work: None,
                            checks: Vec::new(),
                        },
                        _ => target(
                            ctx,
                            original,
                            fits,
                            Index { frame, group },
                            donors,
                            &mut work,
                        )?,
                    });
                }
                Outcome::Groups(results)
            }
        });
    }
    if work != expected {
        return Err(failure("actual matrix work differs from preflight"));
    }
    Ok((outcomes, work))
}

fn target<'family, 'ctx>(
    ctx: &'ctx Ctx,
    original: &Crystal,
    fits: &'family Fits<'_, '_>,
    target: Index,
    donors: &[Index],
    work: &mut Work,
) -> Result<Group<'family, 'ctx>> {
    let child = ctx.child("symmetry/source_family_cross/checks");
    let Some(primitive_searches::Outcome::Candidates(c)) = fits.searches.outcome(target.frame)
    else {
        return Err(failure("missing target candidates"));
    };
    let previous = match &fits.outcomes[target.frame] {
        family::Outcome::Groups(groups) => groups[target.group].canonical_work,
        family::Outcome::Rejected(_) => None,
    }
    .ok_or_else(|| failure("missing target canonical work"))?;
    let form = affine_canonical::run(
        ctx,
        original,
        c,
        target.group,
        affine_canonical::Limits {
            max_products: previous.products,
            max_pair_tests: previous.pair_tests.max(1),
        },
    )?;
    let canonical = form.work();
    if canonical != previous {
        return Err(failure("target canonical work changed"));
    }
    add(&mut work.canonical_products, canonical.products)?;
    add(&mut work.products, canonical.products)?;
    add(&mut work.pair_tests, canonical.pair_tests)?;
    let mut checks = Vec::with_capacity(donors.len());
    for &donor in donors {
        child.check_cancelled()?;
        let source = donor_source(fits, donor)?;
        let result = validation::run(
            ctx,
            original,
            source,
            &form,
            fits.settings,
            canonical.products,
        )?;
        let (check, products) = match result {
            validation::Outcome::Validated(w) => {
                let products = w.diagnostics().products;
                (
                    Check::Validated(Box::new(Witness {
                        source,
                        donor,
                        target,
                        owned: w.into_owned(),
                    })),
                    products,
                )
            }
            validation::Outcome::NotValidated { products } => {
                (Check::NotValidated { donor, products }, products)
            }
        };
        if products != canonical.products {
            return Err(failure("validation product mismatch"));
        }
        add(&mut work.validation_products, products)?;
        add(&mut work.products, products)?;
        add(&mut work.checks, 1)?;
        checks.push(check);
        child.progress(Some(work.checks), None, None);
        child.check_cancelled()?;
    }
    Ok(Group::Checks {
        canonical_work: Some(canonical),
        checks,
    })
}

pub(super) fn donor_source<'family>(
    fits: &'family Fits<'_, '_>,
    donor: Index,
) -> Result<&'family Crystal> {
    if let Some(family::Outcome::Groups(groups)) = fits.outcomes.get(donor.frame)
        && let Some(entry) = groups.get(donor.group)
        && let family::GroupOutcome::Fitted(w) = &entry.outcome
    {
        return Ok(w.crystal());
    }
    Err(failure("missing fitted donor"))
}

fn add(total: &mut u64, value: u64) -> Result<()> {
    *total = total
        .checked_add(value)
        .ok_or_else(|| exhausted("work overflow"))?;
    Ok(())
}
