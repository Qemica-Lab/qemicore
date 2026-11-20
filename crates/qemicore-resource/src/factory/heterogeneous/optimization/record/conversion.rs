use super::super::{Candidate, Objective, Status};
use super::{Request, Result, wire};
use crate::QecScheme;
use qemicore_common::QError;

pub(super) fn controls<S: QecScheme + Copy>(r: Request<S>) -> Result<wire::Controls> {
    // The record's two code fields are a surface-code threshold and prefactor.
    let code = r
        .code
        .as_surface_code()
        .ok_or_else(|| QError::Unsupported {
            what: format!(
                "a heterogeneous factory optimization record under the {} scheme",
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
        data_distances: r.search.data_distances,
        max_candidates: r.search.max_candidates,
        objective: match r.search.objective {
            Objective::Qubits => wire::Objective::Qubits,
            Objective::ExpectedSeconds => wire::Objective::ExpectedSeconds,
        },
        max_qubits: r.search.max_qubits,
        max_expected_seconds: r.search.max_expected_seconds,
    })
}

pub(super) fn candidate<S>(c: &Candidate<S>) -> wire::Candidate {
    let resources = || c.resources().expect("evaluated disposition").clone();
    wire::Candidate {
        data_distance: c.controls().data_distance,
        lanes: c.controls().lanes.clone(),
        outcome: match c.status() {
            Status::Feasible => wire::Outcome::Feasible {
                resources: resources(),
            },
            Status::Limited {
                qubits,
                expected_time,
            } => wire::Outcome::Limited {
                resources: resources(),
                qubits,
                expected_time,
            },
            Status::FailureTarget => wire::Outcome::FailureTarget {
                resources: resources(),
            },
            Status::AboveThreshold => wire::Outcome::AboveThreshold,
        },
    }
}
