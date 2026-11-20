use super::{Request, Result, wire};
use crate::QecScheme;
use crate::factory::optimization::{Candidate, Objective, Outcome};
use qemicore_common::QError;

pub(super) fn controls<S: QecScheme + Copy>(r: Request<S>) -> Result<wire::Controls> {
    // The record's two code fields are a surface-code threshold and prefactor.
    let code = r
        .code
        .as_surface_code()
        .ok_or_else(|| QError::Unsupported {
            what: format!(
                "a factory optimization record under the {} scheme",
                r.code.name()
            ),
            hint: Some(
                "the record stores a surface-code threshold and prefactor and replays through \
             that law; read another scheme's result from the native selection"
                    .into(),
            ),
        })?;
    Ok(wire::Controls {
        logical_qubits: r.logical_qubits,
        toffolis: r.toffolis,
        injection_error: r.model.injection_error,
        target_failure: r.model.target_failure,
        max_levels: r.model.max_levels,
        max_distance: r.model.max_distance,
        toffoli_steps: r.model.toffoli_steps,
        error_rate: r.device.error_rate,
        cycle_seconds: r.device.cycle_seconds,
        threshold: code.threshold,
        prefactor: code.prefactor,
        factories: r.search.factories,
        levels: r.search.levels,
        distances: r.search.distances,
        objective: match r.search.objective {
            Objective::Qubits => wire::Objective::Qubits,
            Objective::ExpectedSeconds => wire::Objective::ExpectedSeconds,
        },
        max_qubits: r.search.max_qubits,
        max_expected_seconds: r.search.max_expected_seconds,
    })
}

pub(super) fn candidate(c: &Candidate) -> wire::Candidate {
    wire::Candidate {
        factories: c.factories,
        level: c.level,
        distance: c.distance,
        outcome: match &c.outcome {
            Outcome::Feasible(resources) => wire::Outcome::Feasible {
                resources: resources.clone(),
            },
            Outcome::Limited {
                resources,
                qubits,
                expected_time,
            } => wire::Outcome::Limited {
                resources: resources.clone(),
                qubits: *qubits,
                expected_time: *expected_time,
            },
            Outcome::AboveThreshold => wire::Outcome::AboveThreshold,
            Outcome::FailureTarget => wire::Outcome::FailureTarget,
        },
    }
}
