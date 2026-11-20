use super::{
    Candidate, Ctx, Lane, Objective, Outcome, QecScheme, Request, Result, Status, distances, family,
};
use std::cmp::Ordering;

fn inconsistent(message: &str) -> qemicore_common::QError {
    qemicore_common::QError::Internal {
        location: "heterogeneous factory enumeration".into(),
        message: message.into(),
    }
}

fn status<S: Copy>(r: Request<S>, outcome: &Outcome) -> Status {
    match outcome {
        Outcome::AboveThreshold => Status::AboveThreshold,
        Outcome::Evaluated(v) if !v.meets_target => Status::FailureTarget,
        Outcome::Evaluated(v) => {
            let qubits = r.search.max_qubits.is_some_and(|q| v.total_qubits > q);
            let expected_time = r
                .search
                .max_expected_seconds
                .is_some_and(|t| v.expected_seconds.upper > t);
            if qubits || expected_time {
                Status::Limited {
                    qubits,
                    expected_time,
                }
            } else {
                Status::Feasible
            }
        }
    }
}

struct Walk<'a, S> {
    ctx: &'a Ctx,
    request: Request<S>,
    options: &'a [Lane],
    rows: &'a mut Vec<Candidate<S>>,
    count: usize,
    data_distance: u32,
}

impl<S: QecScheme + Copy> Walk<'_, S> {
    fn visit(
        &mut self,
        start: usize,
        depth: usize,
        left: u32,
        states: u32,
        lanes: &mut [Lane; 4],
    ) -> Result<()> {
        self.ctx.check_cancelled()?;
        if left == 0 {
            if states != 0 {
                return Ok(());
            }
            if self.rows.len() >= self.count {
                return Err(inconsistent(
                    "enumeration exceeded its admitted complete count",
                ));
            }
            self.ctx
                .child("heterogeneous-optimization-candidate")
                .progress(Some(self.rows.len() as u64), None, None);
            self.ctx.check_cancelled()?;
            let evaluation = super::super::estimate(
                self.ctx,
                self.request.machine(self.data_distance, &lanes[..depth]),
            )?;
            let disposition = status(self.request, evaluation.outcome());
            self.rows.push(Candidate {
                evaluation,
                status: disposition,
            });
            return Ok(());
        }
        for index in start..self.options.len() {
            self.ctx.check_cancelled()?;
            let lane = self.options[index];
            if lane.states + left - 1 > states {
                continue;
            }
            lanes[depth] = lane;
            self.visit(index, depth + 1, left - 1, states - lane.states, lanes)?;
        }
        Ok(())
    }
}

pub(super) fn enumerate<S: QecScheme + Copy>(
    ctx: &Ctx,
    r: Request<S>,
    count: usize,
) -> Result<Vec<Candidate<S>>> {
    let mut options = Vec::with_capacity(family::options_count(r));
    for distance in distances(r.code, r.search.distances[0], r.search.distances[1]) {
        for levels in r.search.levels[0]..=r.search.levels[1] {
            for states in 1..=4 {
                options.push(Lane {
                    distance,
                    levels,
                    states,
                });
            }
        }
    }
    let mut rows = Vec::with_capacity(count);
    // Scratch only: every slot a candidate reads is overwritten by the walk.
    let mut lanes = [Lane {
        distance: r.search.distances[0],
        levels: 1,
        states: 1,
    }; 4];
    for data_distance in distances(
        r.code,
        r.search.data_distances[0],
        r.search.data_distances[1],
    ) {
        for factories in r.search.factories[0]..=r.search.factories[1] {
            Walk {
                ctx,
                request: r,
                options: &options,
                rows: &mut rows,
                count,
                data_distance,
            }
            .visit(0, 0, factories, 4, &mut lanes)?;
        }
    }
    if rows.len() != count {
        return Err(inconsistent(
            "enumeration did not cover its complete admitted family",
        ));
    }
    Ok(rows)
}

fn order<S>(a: &Candidate<S>, b: &Candidate<S>, objective: Objective) -> Ordering {
    let (x, y) = (
        a.resources().expect("feasible"),
        b.resources().expect("feasible"),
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
}

pub(super) fn choose<S>(
    ctx: &Ctx,
    rows: &[Candidate<S>],
    objective: Objective,
) -> Result<(Option<usize>, Vec<usize>)> {
    let mut selected: Option<usize> = None;
    let mut frontier = Vec::with_capacity(rows.len());
    for (i, a) in rows.iter().enumerate() {
        ctx.child("heterogeneous-optimization-frontier")
            .progress(Some(i as u64), None, None);
        ctx.check_cancelled()?;
        if a.status() != Status::Feasible {
            continue;
        }
        let x = a.resources().expect("feasible");
        if selected.is_none_or(|j| order(a, &rows[j], objective).is_lt()) {
            selected = Some(i);
        }
        let mut dominated = false;
        for (j, b) in rows.iter().enumerate() {
            ctx.check_cancelled()?;
            if b.status() != Status::Feasible {
                continue;
            }
            let y = b.resources().expect("feasible");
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
    Ok((selected, frontier))
}
