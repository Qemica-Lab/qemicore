//! Strict opt-in controls for the existing native heterogeneous barrier search.
use qemicore_common::{
    QError, Result,
    schema::{
        heterogeneous_optimization::{self as wire, Spec},
        job::JobSpec,
    },
};
use qemicore_resource::{
    Device, SurfaceCode,
    factory::{Settings, heterogeneous::optimization as opt},
};

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "task.encoding.heterogeneous_optimization".into(),
        message: message.into(),
    }
}

pub(crate) fn requested(spec: &JobSpec) -> Option<Spec> {
    spec.task
        .encoding
        .as_ref()
        .and_then(|e| e.heterogeneous_optimization)
}

pub(super) fn request(s: Spec, logical_qubits: u64, toffolis: u64) -> opt::Request {
    let defaults = Settings::default();
    let device = Device::default();
    let code = SurfaceCode::default();
    opt::Request {
        logical_qubits,
        toffolis,
        code: SurfaceCode {
            threshold: s.model.threshold.unwrap_or(code.threshold),
            prefactor: s.model.prefactor.unwrap_or(code.prefactor),
        },
        device: Device {
            error_rate: s.model.error_rate.unwrap_or(device.error_rate),
            cycle_seconds: s.model.cycle_seconds.unwrap_or(device.cycle_seconds),
        },
        model: Settings {
            max_levels: s.levels[1],
            max_distance: s.distances[1].max(s.data_distances[1]),
            injection_error: s.model.injection_error.unwrap_or(defaults.injection_error),
            target_failure: s.model.target_failure.unwrap_or(defaults.target_failure),
            toffoli_steps: s.model.toffoli_steps.unwrap_or(defaults.toffoli_steps),
        },
        search: opt::Search {
            factories: s.factories,
            levels: s.levels,
            distances: s.distances,
            data_distances: s.data_distances,
            max_candidates: s.max_candidates,
            objective: match s.objective {
                wire::Objective::Qubits => opt::Objective::Qubits,
                wire::Objective::ExpectedSeconds => opt::Objective::ExpectedSeconds,
            },
            max_qubits: s.max_qubits,
            max_expected_seconds: s.max_expected_seconds,
        },
    }
}

pub(crate) fn canonical(mut s: Spec) -> Result<Spec> {
    let r = request(s, 1, 0);
    opt::workspace_bytes(r).map_err(|e| invalid(&e.to_string()))?;
    s.model = wire::Model {
        injection_error: Some(r.model.injection_error),
        target_failure: Some(r.model.target_failure),
        toffoli_steps: Some(r.model.toffoli_steps),
        error_rate: Some(r.device.error_rate),
        cycle_seconds: Some(r.device.cycle_seconds),
        threshold: Some(r.code.threshold),
        prefactor: Some(r.code.prefactor),
    };
    Ok(s)
}

pub(super) fn attach(
    ctx: &qemicore_common::ctx::Ctx,
    s: Spec,
    row: &mut qemicore_common::schema::result::EncodingInfo,
) -> Result<qemicore_common::ctx::Ctx> {
    let native = opt::select(ctx, request(s, row.logical_qubits, row.toffolis))?;
    let (record, owner) = opt::record::copy(ctx, &native)?.into_parts();
    row.heterogeneous_optimization = Some(record);
    Ok(owner)
}

pub(super) fn payload(s: Spec) -> Result<u64> {
    let r = request(canonical(s)?, 1, 0);
    // Three complete final encoding rows, including every lane/profile and
    // all keys plus maximal finite float spellings; never a selected-row quote.
    Ok(3 * opt::candidate_count(r)? as u64
        * (1536 + u64::from(s.factories[1]) * (512 + 512 * u64::from(s.levels[1]))))
}

pub(super) fn workspace(s: Spec) -> Result<u64> {
    let r = request(canonical(s)?, 1, 0);
    Ok(opt::workspace_bytes(r)? + 3 * opt::record::workspace_bytes(r)?)
}

pub(crate) fn capabilities() -> serde_json::Value {
    serde_json::json!({"request":"task.encoding.heterogeneous_optimization",
        "path":"resource.encodings[].heterogeneous_optimization","method":opt::METHOD,"scope":opt::CONVENTION,
        "max_candidates":opt::MAX_CANDIDATES,"max_cache_payload_bytes":64<<20,
        "native_model_only":true,
        "cache_policy":"complete native recomputation before bounded lookup and exact scientific-field comparison",
        "external_runtime":false,"legacy_scenarios_preserved":true,"retained_provider_refit":false,
        "coexists_with":"task.encoding.factory_optimization"})
}
