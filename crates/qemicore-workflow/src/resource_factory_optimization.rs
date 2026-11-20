//! Optimized physical scenarios over final native encoding workloads.
use qemicore_common::{
    QError, Result,
    ctx::Ctx,
    schema::{
        factory_optimization::{self as wire, Spec},
        job::JobSpec,
        result::{CalcResult, EncodingInfo},
    },
};
use qemicore_resource::{
    Device, SurfaceCode,
    factory::{Settings, optimization as opt},
};

pub(crate) mod heterogeneous;
mod memory;
pub(crate) use memory::{
    cache_payload_bytes, cache_storage_bytes, scenario_payload, scenario_workspace, workspace,
};

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "task.encoding.factory_optimization".into(),
        message: message.into(),
    }
}

pub(crate) fn requested(spec: &JobSpec) -> Option<Spec> {
    spec.task
        .encoding
        .as_ref()
        .and_then(|e| e.factory_optimization)
}

pub(crate) fn any_requested(spec: &JobSpec) -> bool {
    requested(spec).is_some() || heterogeneous::requested(spec).is_some()
}

pub(crate) fn request(s: Spec, logical_qubits: u64, toffolis: u64) -> opt::Request {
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
            max_distance: s.distances[1],
            injection_error: s.model.injection_error.unwrap_or(defaults.injection_error),
            target_failure: s.model.target_failure.unwrap_or(defaults.target_failure),
            toffoli_steps: s.model.toffoli_steps.unwrap_or(defaults.toffoli_steps),
        },
        search: opt::Search {
            factories: s.factories,
            levels: s.levels,
            distances: s.distances,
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

#[inline(never)]
pub(crate) fn execute(ctx: &Ctx, spec: &JobSpec) -> Result<(CalcResult, crate::Exports)> {
    ctx.check_cancelled()?;
    let started = std::time::Instant::now();
    let plan = crate::plan::plan_with_ctx(ctx, spec)?;
    // Exact parent reservation includes native calculation, histories and cache
    // envelope. Nested work draws from this quota, not an independent budget.
    let work = ctx.reserve_memory(plan.memory.required_bytes)?;
    let (mut result, exports) = if crate::resource_joint::requested(spec) {
        crate::resource_joint::execute(&work, spec)?
    } else {
        crate::execute::execute_with_cache_credit(&work, spec, 0)?
    };
    let owners = result
        .resource
        .as_mut()
        .map(|resource| attach(&work, spec, &mut resource.encodings))
        .transpose()?;
    crate::interaction::refresh_resource_binding(&work, &mut result)?;
    ctx.child("factory-optimization-workflow-publish")
        .progress(None, None, None);
    ctx.check_cancelled()?;
    // The public provenance records the caller's ceiling, not the internal quota.
    result.run.memory_limit_bytes = ctx.memory().limit();
    result.run.wall_seconds = started.elapsed().as_secs_f64();
    drop(owners);
    Ok((result, exports))
}

/// Attach independent physical scenarios only after logical selection. Owners
/// remain live through the caller's binding and atomic publication boundary.
pub(crate) fn attach(ctx: &Ctx, spec: &JobSpec, rows: &mut [EncodingInfo]) -> Result<Vec<Ctx>> {
    if !any_requested(spec) {
        return Ok(Vec::new());
    }
    let s = requested(spec).map(canonical).transpose()?;
    let heterogeneous = heterogeneous::requested(spec)
        .map(heterogeneous::canonical)
        .transpose()?;
    if rows.is_empty() || rows.len() > 3 {
        return Err(invalid("requires one to three actual native encoding rows"));
    }
    let mut owners = Vec::with_capacity(6);
    for row in rows {
        if let Some(s) = s {
            let native = opt::select(ctx, request(s, row.logical_qubits, row.toffolis))?;
            let (record, owner) = opt::record::copy(ctx, &native)?.into_parts();
            owners.push(owner);
            row.factory_optimization = Some(record);
        }
        if let Some(s) = heterogeneous {
            owners.push(heterogeneous::attach(ctx, s, row)?);
        }
    }
    Ok(owners)
}

pub(crate) fn capabilities() -> serde_json::Value {
    serde_json::json!({"request":"task.encoding.factory_optimization", "path":"resource.encodings[].factory_optimization",
        "method":opt::METHOD,"scope":opt::CONVENTION,"verification_in_progress":false,
        "cache_policy":"complete native recomputation before bounded lookup and exact scientific-field comparison",
        "external_runtime":false,"legacy_scenarios_preserved":true,"retained_provider_refit":false})
}
