//! Opt-in parallel factory scenarios over the final selected encoding rows.
use qemicore_common::{
    QError, Result,
    ctx::Ctx,
    schema::{
        job::JobSpec,
        parallel_factory::{Controls, Estimate, Info, Spec},
        result::EncodingInfo,
    },
};
use qemicore_resource::{Device, SurfaceCode, factory};

pub(crate) fn serial(
    ctx: &Ctx,
    qubits: u64,
    toffolis: u64,
    allocated: bool,
) -> Result<qemicore_common::schema::result::FactoryInfo> {
    use qemicore_common::schema::result::FactoryInfo;
    let code = SurfaceCode::default();
    let device = Device::default();
    let settings = factory::Settings::default();
    match factory::estimate(ctx, code, device, qubits, toffolis, settings) {
        Err(error @ QError::Numeric { .. }) if allocated => Ok(FactoryInfo::Unavailable {
            reason: format!(
                "Native serial factory arithmetic unavailable: {error}; logical THC counts retained without a physical estimate"
            ),
            model: format!(
                "serial-15-to-1/1; code={code:?}; device={device:?}; settings={settings:?}; logical_qubits={qubits}; toffolis={toffolis}; no physical counts or hardware guarantee"
            ),
        }),
        result => result,
    }
}

pub(crate) fn resolve(request: Spec) -> Result<Controls> {
    let s = factory::Settings::default();
    let d = Device::default();
    let code = SurfaceCode::default();
    let controls = Controls {
        factories: request.factories,
        injection_error: request.injection_error.unwrap_or(s.injection_error),
        target_failure: request.target_failure.unwrap_or(s.target_failure),
        max_levels: request.max_levels.unwrap_or(s.max_levels),
        max_distance: request.max_distance.unwrap_or(s.max_distance),
        toffoli_steps: request.toffoli_steps.unwrap_or(s.toffoli_steps),
        error_rate: request.error_rate.unwrap_or(d.error_rate),
        cycle_seconds: request.cycle_seconds.unwrap_or(d.cycle_seconds),
        threshold: request.threshold.unwrap_or(code.threshold),
        prefactor: request.prefactor.unwrap_or(code.prefactor),
    };
    // Reuse the native domain validation on a zero-work model. Above-threshold
    // devices are valid scenarios with an unavailable outcome, not bad input.
    estimate(&Ctx::new(), controls, 1, 0).map_err(|error| match error {
        QError::InvalidInput { field, message } => QError::InvalidInput {
            field: format!(
                "task.encoding.parallel_factory.{}",
                field.strip_prefix("factory.").unwrap_or(&field)
            ),
            message,
        },
        other => other,
    })?;
    Ok(controls)
}

fn estimate(ctx: &Ctx, c: Controls, qubits: u64, toffolis: u64) -> Result<Estimate> {
    factory::estimate_parallel(
        ctx,
        SurfaceCode {
            threshold: c.threshold,
            prefactor: c.prefactor,
        },
        Device {
            error_rate: c.error_rate,
            cycle_seconds: c.cycle_seconds,
        },
        qubits,
        toffolis,
        factory::Settings {
            injection_error: c.injection_error,
            target_failure: c.target_failure,
            max_levels: c.max_levels,
            max_distance: c.max_distance,
            toffoli_steps: c.toffoli_steps,
        },
        c.factories,
    )
}

fn estimate_row(ctx: &Ctx, controls: Controls, row: &EncodingInfo) -> Result<Estimate> {
    match estimate(ctx, controls, row.logical_qubits, row.toffolis) {
        Err(error @ QError::Numeric { .. }) if row.thc_allocation.is_some() => {
            Ok(Estimate::Unavailable {
                reason: format!(
                    "Native parallel factory arithmetic unavailable: {error}; logical THC counts retained without a physical estimate"
                ),
                model: format!(
                    "parallel-15-to-1; controls={controls:?}; logical_qubits={}; toffolis={}; no physical counts or hardware guarantee",
                    row.logical_qubits, row.toffolis
                ),
            })
        }
        result => result,
    }
}

pub(crate) fn attach(
    ctx: &Ctx,
    rows: &mut [EncodingInfo],
    controls: Option<Controls>,
) -> Result<()> {
    let Some(controls) = controls else {
        return Ok(());
    };
    for row in rows {
        row.parallel_factory = Some(Info {
            controls,
            estimate: estimate_row(ctx, controls, row)?,
        });
    }
    Ok(())
}

pub(crate) fn current(ctx: &Ctx, row: &EncodingInfo, spec: &JobSpec) -> bool {
    let request = spec.task.encoding.as_ref().and_then(|e| e.parallel_factory);
    let Some(request) = request else {
        return row.parallel_factory.is_none();
    };
    let Some(recorded) = &row.parallel_factory else {
        return false;
    };
    let Ok(controls) = resolve(request) else {
        return false;
    };
    let Ok(estimate) = estimate_row(ctx, controls, row) else {
        return false;
    };
    if !bounded_record(&recorded.estimate, &estimate) {
        return false;
    }
    let expected = Info { controls, estimate };
    // Fixed struct-field order and finite round-trip JSON preserve every float
    // bit, including signed zero. Bound variable-sized fields before allocating
    // these few-KiB serializations. This recomputes the model, not logical counts;
    // a full cache audit is still needed for self-consistent upstream corruption.
    match (serde_json::to_vec(recorded), serde_json::to_vec(&expected)) {
        (Ok(a), Ok(b)) => a == b,
        _ => false,
    }
}

fn bounded_record(recorded: &Estimate, expected: &Estimate) -> bool {
    match (recorded, expected) {
        (
            Estimate::Estimated {
                resources: a,
                model: am,
            },
            Estimate::Estimated {
                resources: b,
                model: bm,
            },
        ) => a.level_profiles.len() == b.level_profiles.len() && am.len() == bm.len(),
        (
            Estimate::Unavailable {
                reason: a,
                model: am,
            },
            Estimate::Unavailable {
                reason: b,
                model: bm,
            },
        ) => a.len() == b.len() && am.len() == bm.len(),
        _ => false,
    }
}
