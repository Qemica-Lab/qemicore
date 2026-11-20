use super::super::{Candidate, Status};
use super::{CONVENTION, METHOD, Request, Result, candidate_count, conversion, stage, wire};
use crate::QecScheme;
use qemicore_common::{
    ctx::Ctx,
    schema::{
        heterogeneous_factory::{LaneResources, Resources},
        parallel_factory::LevelProfile,
    },
};

pub(super) fn header<S: QecScheme + Copy>(
    ctx: &Ctx,
    request: Request<S>,
    r: &wire::Info,
) -> Result<bool> {
    // Before anything is compared: a scheme the record cannot hold is refused
    // whatever the record says, never answered `false` by an earlier mismatch.
    let expected = conversion::controls(request)?;
    let n = candidate_count(request)?;
    if r.method != METHOD
        || r.convention != CONVENTION
        || !controls(expected, r.controls)
        || r.candidates.len() != n
        || r.frontier.len() > n
        || r.selected.is_some_and(|i| i >= n)
    {
        return Ok(false);
    }
    for row in &r.candidates {
        stage(ctx, "heterogeneous-record-header-candidate")?;
        if row.lanes.len() < request.search.factories[0] as usize
            || row.lanes.len() > request.search.factories[1] as usize
        {
            return Ok(false);
        }
        if let Some(resources) = physical(&row.outcome) {
            let expected = if request.toffolis == 0 {
                0
            } else {
                row.lanes.len()
            };
            if resources.lanes.len() != expected {
                return Ok(false);
            }
            for (lane, control) in resources.lanes.iter().zip(&row.lanes) {
                stage(ctx, "heterogeneous-record-header-lane")?;
                if lane.profiles.len() > request.search.levels[1] as usize
                    || lane.profiles.len() != control.levels as usize
                {
                    return Ok(false);
                }
            }
        }
    }
    for &index in &r.frontier {
        stage(ctx, "heterogeneous-record-header-frontier")?;
        if index >= n {
            return Ok(false);
        }
    }
    Ok(true)
}

fn physical(o: &wire::Outcome) -> Option<&Resources> {
    match o {
        wire::Outcome::Feasible { resources }
        | wire::Outcome::Limited { resources, .. }
        | wire::Outcome::FailureTarget { resources } => Some(resources),
        wire::Outcome::AboveThreshold => None,
    }
}

fn bits<const N: usize>(a: [f64; N], b: [f64; N]) -> bool {
    a.map(f64::to_bits) == b.map(f64::to_bits)
}

fn controls(a: wire::Controls, b: wire::Controls) -> bool {
    a.logical_qubits == b.logical_qubits
        && a.toffolis == b.toffolis
        && a.max_levels == b.max_levels
        && a.max_distance == b.max_distance
        && a.toffoli_steps == b.toffoli_steps
        && a.factories == b.factories
        && a.levels == b.levels
        && a.distances == b.distances
        && a.data_distances == b.data_distances
        && a.max_candidates == b.max_candidates
        && a.objective == b.objective
        && a.max_qubits == b.max_qubits
        && a.max_expected_seconds.map(f64::to_bits) == b.max_expected_seconds.map(f64::to_bits)
        && bits(
            [
                a.injection_error,
                a.target_failure,
                a.error_rate,
                a.cycle_seconds,
                a.threshold,
                a.prefactor,
            ],
            [
                b.injection_error,
                b.target_failure,
                b.error_rate,
                b.cycle_seconds,
                b.threshold,
                b.prefactor,
            ],
        )
}

pub(super) fn candidate<S>(a: &Candidate<S>, b: &wire::Candidate) -> bool {
    if a.controls().data_distance != b.data_distance || a.controls().lanes != b.lanes {
        return false;
    }
    let disposition = match (a.status(), &b.outcome) {
        (Status::Feasible, wire::Outcome::Feasible { .. })
        | (Status::FailureTarget, wire::Outcome::FailureTarget { .. })
        | (Status::AboveThreshold, wire::Outcome::AboveThreshold) => true,
        (
            Status::Limited {
                qubits: aq,
                expected_time: at,
            },
            wire::Outcome::Limited {
                qubits: bq,
                expected_time: bt,
                ..
            },
        ) => aq == *bq && at == *bt,
        _ => false,
    };
    disposition
        && match (a.resources(), physical(&b.outcome)) {
            (Some(a), Some(b)) => resources(a, b),
            (None, None) => true,
            _ => false,
        }
}

fn resources(a: &Resources, b: &Resources) -> bool {
    [
        a.data_tiles,
        a.ready_tiles,
        a.data_and_ready_qubits,
        a.total_qubits,
        a.t_states,
    ] == [
        b.data_tiles,
        b.ready_tiles,
        b.data_and_ready_qubits,
        b.total_qubits,
        b.t_states,
    ] && a.meets_target == b.meets_target
        && bits(
            [
                a.expected_raw_states,
                a.expected_factory_cycles.lower,
                a.expected_factory_cycles.upper,
                a.expected_code_cycles.lower,
                a.expected_code_cycles.upper,
                a.expected_seconds.lower,
                a.expected_seconds.upper,
                a.data_logical_failure_upper_estimate,
                a.magic_state_failure_estimate,
                a.logical_failure_upper_estimate,
                a.total_failure_upper_estimate,
            ],
            [
                b.expected_raw_states,
                b.expected_factory_cycles.lower,
                b.expected_factory_cycles.upper,
                b.expected_code_cycles.lower,
                b.expected_code_cycles.upper,
                b.expected_seconds.lower,
                b.expected_seconds.upper,
                b.data_logical_failure_upper_estimate,
                b.magic_state_failure_estimate,
                b.logical_failure_upper_estimate,
                b.total_failure_upper_estimate,
            ],
        )
        && a.lanes.len() == b.lanes.len()
        && a.lanes.iter().zip(&b.lanes).all(|(a, b)| lane(a, b))
}

fn lane(a: &LaneResources, b: &LaneResources) -> bool {
    a.lane == b.lane
        && [a.tiles, a.qubits, a.t_states] == [b.tiles, b.qubits, b.t_states]
        && bits(
            [
                a.mean_cycles_per_barrier,
                a.variance_cycles_per_barrier,
                a.expected_raw_states,
                a.magic_state_failure_estimate,
                a.logical_failure_upper_estimate,
            ],
            [
                b.mean_cycles_per_barrier,
                b.variance_cycles_per_barrier,
                b.expected_raw_states,
                b.magic_state_failure_estimate,
                b.logical_failure_upper_estimate,
            ],
        )
        && a.profiles.len() == b.profiles.len()
        && a.profiles
            .iter()
            .zip(&b.profiles)
            .all(|(a, b)| profile(a, b))
}

fn profile(a: &LevelProfile, b: &LevelProfile) -> bool {
    bits(
        [
            a.protocol.input_error,
            a.protocol.acceptance,
            a.protocol.output_error,
            a.protocol.expected_steps_per_output,
            a.protocol.expected_raw_states_per_output,
            a.variance_steps_per_output,
            a.four_state_steps.lower,
            a.four_state_steps.upper,
        ],
        [
            b.protocol.input_error,
            b.protocol.acceptance,
            b.protocol.output_error,
            b.protocol.expected_steps_per_output,
            b.protocol.expected_raw_states_per_output,
            b.variance_steps_per_output,
            b.four_state_steps.lower,
            b.four_state_steps.upper,
        ],
    )
}
