//! Public request admission, owned execution and mandatory complete native replay.
use super::hessian::modes::public as frequencies;
use super::optimization::public as optimization;
use super::{Ctx, Input, PARSER_BYTES, Result, exports, initial_result, invalid, job, stencil};
use crate::interaction::{JobSpec, QError, automatic, load};
use qemicore_common::schema::result::{CalcResult, Status};

pub(in crate::interaction) fn requested(spec: &JobSpec) -> bool {
    spec.engine.interaction.is_some()
        && (spec.task.prop.eq_ignore_ascii_case("gradient")
            || optimization::requested(spec)
            || frequencies::requested(spec))
}

fn step(input: &Input<'_>) -> Result<f64> {
    if !requested(&input.spec) {
        return Err(invalid(
            "retained gradient requires its canonical gradient request",
        ));
    }
    let step = input
        .spec
        .task
        .step
        .ok_or_else(|| invalid("missing canonical nuclear step"))?;
    if input.resolved.step.map(f64::to_bits) != Some(step.to_bits()) {
        return Err(invalid("canonical retained nuclear step mismatch"));
    }
    Ok(step)
}

fn replay_bytes() -> Result<u64> {
    exports::add(
        automatic::CACHE_STORAGE_BYTES,
        crate::store::audit::REPLAY_WORKSPACE_BYTES,
    )
}

pub(in crate::interaction) fn total_bytes(ctx: &Ctx, input: &Input<'_>) -> Result<u64> {
    if frequencies::requested(&input.spec) {
        return frequencies::total_bytes(ctx, input);
    }
    if optimization::requested(&input.spec) {
        return optimization::total_bytes(ctx, input);
    }
    let native = job::quote(ctx, input, step(input)?)?.total;
    if input.spec.task.molden || !input.spec.task.cubes.is_empty() {
        Ok(native)
    } else {
        exports::add(native, replay_bytes()?)
    }
}

pub(in crate::interaction) fn plan_note(spec: &JobSpec) -> &'static str {
    if frequencies::requested(spec) {
        frequencies::plan_note()
    } else if optimization::requested(spec) {
        optimization::plan_note()
    } else if requested(spec) {
        stencil::LIMITS
    } else {
        ""
    }
}

/// Only here does the complete owned result cross into caller-owned storage.
pub(in crate::interaction) fn execute(
    ctx: &Ctx,
    spec: &JobSpec,
    input: &Input<'_>,
) -> Result<(CalcResult, crate::execute::Exports)> {
    if frequencies::requested(&input.spec) {
        return frequencies::execute(ctx, spec, input);
    }
    if optimization::requested(&input.spec) {
        return optimization::execute(ctx, spec, input);
    }
    let started = std::time::Instant::now();
    let calculation = ctx
        .memory()
        .check(input.total_bytes()? - PARSER_BYTES)
        .and_then(|()| job::run(ctx, input, step(input)?));
    match calculation {
        Ok(owned) => owned.consume(ctx, |mut result, outputs| {
            result.run.intent.clone_from(&spec.task.intent);
            result.run.experiment.clone_from(&spec.task.experiment);
            result.run.wall_seconds = started.elapsed().as_secs_f64();
            Ok((*result, outputs.into_exports()))
        }),
        Err(error) => {
            let mut result = initial_result(ctx, input)?;
            result.error = Some(error);
            result.run.intent.clone_from(&spec.task.intent);
            result.run.experiment.clone_from(&spec.task.experiment);
            result.run.wall_seconds = started.elapsed().as_secs_f64();
            Ok((result, crate::execute::Exports::default()))
        }
    }
}

fn matches(ctx: &Ctx, input: &Input<'_>, cached: &CalcResult, fresh: &CalcResult) -> Result<bool> {
    let (Some(old), Some(new)) = (&cached.gradient, &fresh.gradient) else {
        return Ok(false);
    };
    let expected = Some(step(input)?.to_bits());
    if old.step.map(f64::to_bits) != expected || new.step.map(f64::to_bits) != expected {
        return Ok(false);
    }
    let bound = stencil::wire::check(ctx, input, cached, old)?;
    if !bound.matches_native(ctx, input, fresh, new)? {
        return Ok(false);
    }
    crate::store::audit::matches_recomputed(ctx, cached, fresh)
}

/// Store owns its bounded decoded entry. This adapter keeps every fresh result
/// owner alive through comparison and the store's consume/audit callback.
pub(in crate::interaction) fn replay(
    ctx: &Ctx,
    spec: &JobSpec,
    stored: Option<CalcResult>,
    consume: impl FnOnce(CalcResult, bool, Option<CalcResult>) -> Result<CalcResult>,
) -> Result<CalcResult> {
    if frequencies::requested(spec) {
        return frequencies::replay(ctx, spec, stored, consume);
    }
    if optimization::requested(spec) {
        return optimization::replay(ctx, spec, stored, consume);
    }
    let input = load(ctx, spec)?;
    // The store's CACHE_STORAGE_BYTES is already charged; admit the remaining
    // complete native execution and audit scratch before any primary SCF.
    ctx.memory()
        .check(input.total_bytes()? - PARSER_BYTES - automatic::CACHE_STORAGE_BYTES)?;
    match job::run(ctx, &input, step(&input)?) {
        Ok(owned) => owned.consume(ctx, |fresh, _outputs| {
            let current = match stored
                .as_ref()
                .map(|old| matches(ctx, &input, old, &fresh))
                .transpose()
            {
                Ok(value) => value.unwrap_or(false),
                Err(error @ (QError::Cancelled { .. } | QError::MemoryExceeded { .. })) => {
                    return Err(error);
                }
                Err(_) => false,
            };
            ctx.check_cancelled()?;
            consume(*fresh, current, stored)
        }),
        Err(error) => {
            let mut fresh = initial_result(ctx, &input)?;
            fresh.status = Status::Fail;
            fresh.error = Some(error);
            ctx.check_cancelled()?;
            consume(fresh, false, stored)
        }
    }
}

pub(in crate::interaction) fn capabilities() -> serde_json::Value {
    serde_json::json!({
        "request": "task.prop=gradient", "result": "gradient", "provenance": "gradient.retained",
        "method": "finite-difference", "default_step_bohr": qemicore_scf::grad::numerical::DEFAULT_STEP,
        "kinds": ["spectral", "thc"], "methods": ["HF", "RHF", "UHF", "ROHF", "MP2"],
        "displaced_energies": "6N complete native energies at exact Bohr coordinates",
        "primary_properties_and_exports": true, "frozen_core": true, "restricted_fno": true,
        "rank_selection": "independent at each geometry", "cache_validation": "complete-native-primary-and-stencil-replay",
        "cache_payload_limit_bytes": automatic::CACHE_PAYLOAD_BYTES,
        "no_export_plan_includes_cache_workspace": true, "file_export_cache": "bypass",
        "analytic": false, "automatic_family": false, "resp_ensemble": false,
        "optimization_or_hessian": true, "hessian": true,
        "optimization": true, "retained_dft": false,
        "branch_continuity_certified": false, "physical_accuracy_certified": false,
        "external_resources_required": false, "verification_in_progress": false,
        "limitations": stencil::LIMITS
    })
}
