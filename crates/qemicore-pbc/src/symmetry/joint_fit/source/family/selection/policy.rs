//! No source geometry or solver is invented here: evidence is supplied by receipts.
use super::{Candidate, Decision, Index, Relation, failure};
use qemicore_common::{Result, ctx::Ctx};

pub(super) fn run(
    ctx: &Ctx,
    candidates: &mut [Candidate],
    relations: &[Relation],
    donors: &[Index],
    mut validates: impl FnMut(Index, usize) -> Result<bool>,
) -> Result<(Vec<usize>, Decision)> {
    let child = ctx.child("selection");
    let n = candidates.len();
    if n.checked_mul(n) != Some(relations.len()) {
        return Err(failure("incomplete relation matrix"));
    }
    let mut frontier = Vec::with_capacity(n);
    for i in 0..n {
        child.check_cancelled()?;
        for j in 0..n {
            child.check_cancelled()?;
            if candidates[j].witnessed
                && relations[i * n + j]
                    .group_index
                    .is_some_and(|index| index > 1)
            {
                candidates[i].dominated_by = Some(candidates[j].index);
                break;
            }
        }
        if candidates[i].dominated_by.is_none() {
            frontier.push(i);
        }
        child.progress(
            Some(u64::try_from(i + 1).map_err(|_| failure("scan count"))?),
            None,
            None,
        );
        child.check_cancelled()?;
    }
    let decision = decide(
        &child,
        candidates,
        relations,
        donors,
        &frontier,
        &mut validates,
    )?;
    Ok((frontier, decision))
}

fn decide(
    ctx: &Ctx,
    candidates: &[Candidate],
    relations: &[Relation],
    donors: &[Index],
    frontier: &[usize],
    validates: &mut impl FnMut(Index, usize) -> Result<bool>,
) -> Result<Decision> {
    if candidates.is_empty() {
        return Ok(Decision::NoCandidates);
    }
    if frontier.is_empty() {
        return Err(failure("nonempty family has no undominated candidate"));
    }
    for &i in frontier {
        ctx.check_cancelled()?;
        if !candidates[i].witnessed {
            return Ok(Decision::Unresolved);
        }
    }
    for &i in frontier {
        for &j in frontier {
            ctx.check_cancelled()?;
            if relations[i * candidates.len() + j].group_index != Some(1) {
                return Ok(Decision::AmbiguousGroups);
            }
        }
    }
    let child = ctx.child("donors");
    for (d, &donor) in donors.iter().enumerate() {
        child.check_cancelled()?;
        let mut common = true;
        for &i in frontier {
            child.check_cancelled()?;
            if !validates(candidates[i].index, d)? {
                common = false;
                break;
            }
        }
        child.progress(
            Some(u64::try_from(d + 1).map_err(|_| failure("donor count"))?),
            None,
            None,
        );
        child.check_cancelled()?;
        if common {
            return Ok(Decision::Selected {
                target: candidates[frontier[0]].index,
                donor,
            });
        }
    }
    Ok(Decision::AmbiguousWitnesses)
}
