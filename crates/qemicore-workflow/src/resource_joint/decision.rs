use super::{
    Counts, Ctx, FamilyDecision, Representation, ResourceInfo, Result, check_row, invalid, key, row,
};
use qemicore_common::schema::thc_allocation::{Outcome, Report};

pub(super) fn target(actual: f64, expected: f64) -> Result<()> {
    if actual.to_bits() != expected.to_bits() {
        return Err(invalid("family history has a different algorithmic target"));
    }
    Ok(())
}

pub(crate) fn legacy(outcome: &str, c: Option<Counts>) -> Result<Option<Counts>> {
    match (outcome, c) {
        ("feasible", Some(c)) => Ok(Some(c)),
        ("allowance_exhausted" | "cost_unavailable" | "no_retained_factors", None) => Ok(None),
        _ => Err(invalid("candidate outcome and logical costs disagree")),
    }
}

pub(crate) fn minimum(
    ctx: &Ctx,
    costs: impl Iterator<Item = Result<Option<Counts>>>,
) -> Result<Option<Counts>> {
    let mut best: Option<Counts> = None;
    for cost in costs {
        ctx.check_cancelled()?;
        if let Some(c) = cost?
            && best.is_none_or(|b| key(c, Representation::Single) < key(b, Representation::Single))
        {
            best = Some(c);
        }
    }
    Ok(best)
}

pub(crate) fn selected(c: Option<Counts>, best: Option<Counts>) -> Result<()> {
    if c.map(|c| key(c, Representation::Single)) != best.map(|c| key(c, Representation::Single)) {
        return Err(invalid(
            "family selected index is not its full-history cost minimum",
        ));
    }
    Ok(())
}

pub(super) fn single(ctx: &Ctx, r: &ResourceInfo, t: f64) -> Result<FamilyDecision> {
    let row = row(r, "single-factorization")?;
    let a = row
        .allocation
        .as_ref()
        .ok_or_else(|| invalid("missing complete SF history"))?;
    target(a.target, t)?;
    if a.method != qemicore_resource::encoding::allocation::uniform::METHOD
        || a.uniform_preparation.is_none()
    {
        return Err(invalid("SF history is not preparation-aware"));
    }
    let best = minimum(
        ctx,
        a.candidates.iter().map(|c| legacy(&c.outcome, c.counts)),
    )?;
    let c = a
        .selected
        .map(|i| {
            a.candidates
                .get(i)
                .ok_or_else(|| invalid("SF selected index out of range"))
        })
        .transpose()?;
    let counts = c
        .map(|c| legacy(&c.outcome, c.counts))
        .transpose()?
        .flatten();
    selected(counts, best)?;
    if a.selected.is_some() != counts.is_some() {
        return Err(invalid("SF selected index has no feasible candidate"));
    }
    if let Some(c) = counts {
        check_row(row, c)?;
    }
    Ok(FamilyDecision {
        unavailable: false,
        representation: Representation::Single,
        candidate: a.selected,
        rank_index: None,
        counts,
    })
}

pub(super) fn double(ctx: &Ctx, r: &ResourceInfo, t: f64) -> Result<FamilyDecision> {
    let a = r
        .df_allocation
        .as_ref()
        .ok_or_else(|| invalid("missing complete DF history"))?;
    target(a.target, t)?;
    if a.method != qemicore_resource::encoding::df_allocation::uniform::METHOD
        || a.uniform_preparation.is_none()
    {
        return Err(invalid("DF history is not preparation-aware"));
    }
    let best = minimum(
        ctx,
        a.candidates.iter().map(|c| legacy(&c.outcome, c.counts)),
    )?;
    let c = a
        .selected
        .map(|i| {
            a.candidates
                .get(i)
                .ok_or_else(|| invalid("DF selected index out of range"))
        })
        .transpose()?;
    let counts = c
        .map(|c| legacy(&c.outcome, c.counts))
        .transpose()?
        .flatten();
    selected(counts, best)?;
    if a.selected.is_some() != counts.is_some() {
        return Err(invalid("DF selected index has no feasible candidate"));
    }
    if let Some(c) = counts {
        check_row(row(r, "double-factorization")?, c)?;
    }
    Ok(FamilyDecision {
        unavailable: false,
        representation: Representation::Double,
        candidate: a.selected,
        rank_index: None,
        counts,
    })
}

pub(crate) fn thc_counts(c: Outcome) -> Option<Counts> {
    match c {
        Outcome::Feasible {
            toffolis_per_step,
            steps,
            toffolis,
            logical_qubits,
            preparation_rotation_bits,
        } => Some(Counts {
            toffolis_per_step,
            steps,
            toffolis,
            logical_qubits,
            preparation_rotation_bits,
        }),
        _ => None,
    }
}

pub(super) fn thc(ctx: &Ctx, r: &ResourceInfo, t: f64) -> Result<FamilyDecision> {
    let row = row(r, "tensor-hypercontraction")?;
    let a = row
        .thc_allocation
        .as_ref()
        .ok_or_else(|| invalid("missing complete THC allocation"))?;
    let (best, index, rank) = match a {
        Report::Enclosed { .. } => {
            return Err(invalid(
                "enclosed THC allocation cannot enter a legacy cross-representation decision",
            ));
        }
        Report::Fixed { history: h } => {
            target(h.settings.target, t)?;
            (
                minimum(ctx, h.candidates.iter().map(|c| Ok(thc_counts(c.outcome))))?,
                h.selected,
                None,
            )
        }
        Report::Family { history: h } => {
            target(h.settings.target, t)?;
            (
                minimum(
                    ctx,
                    h.ranks
                        .iter()
                        .flat_map(|r| &r.allocation.candidates)
                        .map(|c| Ok(thc_counts(c.outcome))),
                )?,
                h.selected.map(|(_, c)| c),
                h.selected.map(|(r, _)| r),
            )
        }
    };
    let counts = a.selected().and_then(|(_, c)| thc_counts(c.outcome));
    selected(counts, best)?;
    if let Some(c) = counts {
        check_row(row, c)?;
    }
    if index.is_some() != counts.is_some() {
        return Err(invalid("THC selected index has no feasible candidate"));
    }
    Ok(FamilyDecision {
        unavailable: false,
        representation: Representation::Thc,
        candidate: index,
        rank_index: rank,
        counts,
    })
}
