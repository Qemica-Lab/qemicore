use super::{Candidate, Ctx, Objective, Outcome, QecScheme, Request, Result, distances, parallel};
use std::cmp::Ordering;

pub(super) fn enumerate<S: QecScheme + Copy>(
    ctx: &Ctx,
    r: Request<S>,
    count: usize,
) -> Result<Vec<Candidate>> {
    let mut rows = Vec::with_capacity(count);
    let below = r.code.below_threshold(r.device);
    for factories in r.search.factories[0]..=r.search.factories[1] {
        let mut profiles = Vec::with_capacity(r.search.levels[1] as usize);
        let m = parallel::Machine {
            code: r.code,
            device: r.device,
            logical_qubits: r.logical_qubits,
            toffolis: r.toffolis,
            settings: r.model,
            factories,
        };
        for level in 1..=r.search.levels[1] {
            ctx.check_cancelled()?;
            if below {
                profiles.push(parallel::next_profile(
                    ctx,
                    profiles.last(),
                    r.model.injection_error,
                    factories,
                )?);
            }
            if level < r.search.levels[0] {
                continue;
            }
            for distance in distances(r.code, r.search.distances[0], r.search.distances[1]) {
                ctx.child("factory-optimization-candidate").progress(
                    Some(rows.len() as u64),
                    None,
                    None,
                );
                ctx.check_cancelled()?;
                let outcome = if below {
                    match parallel::fit(ctx, m, &profiles, std::iter::once(distance))? {
                        Some(resources) => {
                            let qubits = r
                                .search
                                .max_qubits
                                .is_some_and(|q| resources.total_qubits > q);
                            let expected_time = r
                                .search
                                .max_expected_seconds
                                .is_some_and(|t| resources.expected_seconds.upper > t);
                            if qubits || expected_time {
                                Outcome::Limited {
                                    resources,
                                    qubits,
                                    expected_time,
                                }
                            } else {
                                Outcome::Feasible(resources)
                            }
                        }
                        None => Outcome::FailureTarget,
                    }
                } else {
                    Outcome::AboveThreshold
                };
                rows.push(Candidate {
                    factories,
                    level,
                    distance,
                    outcome,
                });
            }
        }
    }
    Ok(rows)
}

fn feasible(c: &Candidate) -> Option<&parallel::Resources> {
    match &c.outcome {
        Outcome::Feasible(r) => Some(r),
        _ => None,
    }
}

fn order(a: &Candidate, b: &Candidate, objective: Objective) -> Ordering {
    let (x, y) = (
        feasible(a).expect("feasible"),
        feasible(b).expect("feasible"),
    );
    let qubits = x.total_qubits.cmp(&y.total_qubits);
    let time = x
        .expected_seconds
        .upper
        .total_cmp(&y.expected_seconds.upper);
    match objective {
        Objective::Qubits => qubits.then(time),
        Objective::ExpectedSeconds => time.then(qubits),
    }
    .then_with(|| (a.factories, a.level, a.distance).cmp(&(b.factories, b.level, b.distance)))
}

pub(super) fn choose(
    ctx: &Ctx,
    rows: &[Candidate],
    objective: Objective,
) -> Result<(Option<usize>, Vec<usize>)> {
    let mut best: Option<usize> = None;
    let mut frontier = Vec::with_capacity(rows.len());
    for (i, a) in rows.iter().enumerate() {
        ctx.child("factory-optimization-frontier")
            .progress(Some(i as u64), None, None);
        ctx.check_cancelled()?;
        let Some(x) = feasible(a) else {
            continue;
        };
        if best.is_none_or(|j| order(a, &rows[j], objective).is_lt()) {
            best = Some(i);
        }
        let mut dominated = false;
        for (j, b) in rows.iter().enumerate() {
            ctx.check_cancelled()?;
            let Some(y) = feasible(b) else {
                continue;
            };
            if y.total_qubits <= x.total_qubits
                && y.expected_seconds.upper <= x.expected_seconds.upper
                && (y.total_qubits < x.total_qubits
                    || y.expected_seconds.upper < x.expected_seconds.upper
                    || j < i)
            {
                dominated = true;
                break;
            }
        }
        if !dominated {
            frontier.push(i);
        }
    }
    Ok((best, frontier))
}
