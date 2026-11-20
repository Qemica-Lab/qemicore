use super::{CONVENTION, METHOD, Request, Result, conversion, count, stage, wire};
use crate::QecScheme;
use crate::factory::optimization::{Candidate, Outcome};
use qemicore_common::ctx::Ctx;
use qemicore_common::schema::parallel_factory::{LevelProfile, Resources};

pub(super) fn header<S: QecScheme + Copy>(
    ctx: &Ctx,
    request: Request<S>,
    r: &wire::Info,
) -> Result<bool> {
    // Before anything is compared: a scheme the record cannot hold is refused
    // whatever the record says, never answered `false` by an earlier mismatch.
    let expected = conversion::controls(request)?;
    let n = count(request)?;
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
        stage(ctx, "factory-record-header-candidate")?;
        if let wire::Outcome::Feasible { resources } | wire::Outcome::Limited { resources, .. } =
            &row.outcome
            && resources.level_profiles.len() > request.search.levels[1] as usize
        {
            return Ok(false);
        }
    }
    for &index in &r.frontier {
        stage(ctx, "factory-record-header-frontier")?;
        if index >= n {
            return Ok(false);
        }
    }
    Ok(true)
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

pub(super) fn candidate(a: &Candidate, b: &wire::Candidate) -> bool {
    if (a.factories, a.level, a.distance) != (b.factories, b.level, b.distance) {
        return false;
    }
    match (&a.outcome, &b.outcome) {
        (Outcome::Feasible(a), wire::Outcome::Feasible { resources: b }) => resources(a, b),
        (
            Outcome::Limited {
                resources: a,
                qubits: aq,
                expected_time: at,
            },
            wire::Outcome::Limited {
                resources: b,
                qubits: bq,
                expected_time: bt,
            },
        ) => aq == bq && at == bt && resources(a, b),
        (Outcome::AboveThreshold, wire::Outcome::AboveThreshold)
        | (Outcome::FailureTarget, wire::Outcome::FailureTarget) => true,
        _ => false,
    }
}

fn resources(a: &Resources, b: &Resources) -> bool {
    [a.factories, a.levels, a.distance] == [b.factories, b.levels, b.distance]
        && [
            a.t_states,
            a.data_tiles,
            a.factory_tiles,
            a.buffer_tiles,
            a.total_qubits,
        ] == [
            b.t_states,
            b.data_tiles,
            b.factory_tiles,
            b.buffer_tiles,
            b.total_qubits,
        ]
        && bits(
            [
                a.expected_seconds.lower,
                a.expected_seconds.upper,
                a.expected_factory_seconds.lower,
                a.expected_factory_seconds.upper,
                a.expected_code_cycles.lower,
                a.expected_code_cycles.upper,
                a.expected_raw_states,
                a.output_error,
                a.magic_state_failure_estimate,
                a.logical_failure_upper_estimate,
                a.total_failure_upper_estimate,
                a.target_failure,
            ],
            [
                b.expected_seconds.lower,
                b.expected_seconds.upper,
                b.expected_factory_seconds.lower,
                b.expected_factory_seconds.upper,
                b.expected_code_cycles.lower,
                b.expected_code_cycles.upper,
                b.expected_raw_states,
                b.output_error,
                b.magic_state_failure_estimate,
                b.logical_failure_upper_estimate,
                b.total_failure_upper_estimate,
                b.target_failure,
            ],
        )
        && a.level_profiles.len() == b.level_profiles.len()
        && a.level_profiles
            .iter()
            .zip(&b.level_profiles)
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
