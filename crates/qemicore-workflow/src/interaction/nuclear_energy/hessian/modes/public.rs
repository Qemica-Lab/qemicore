//! Canonical retained-frequency execution and complete native cache replay.
//! Original Apache-2.0 integration with bundled CC-BY-3.0 isotope attribution.
use super::{Controls, Ctx, Input, Result, exports, invalid, wire};
use crate::interaction::{JobSpec, PARSER_BYTES, QError, automatic, initial_result, load};
use qemicore_common::schema::result::{CalcResult, Status};

#[cfg(test)]
mod tests;

pub(in crate::interaction) fn requested(spec: &JobSpec) -> bool {
    spec.engine.interaction.is_some() && spec.task.prop.eq_ignore_ascii_case("frequencies")
}

/// Bound incoming request-owned lists before allowed-engine or resolver clones.
pub(in crate::interaction) fn validate_request(spec: &JobSpec) -> Result<()> {
    if !requested(spec) {
        return Ok(());
    }
    let engine = &spec.engine;
    if spec.task.resp_ensemble.is_some()
        || engine.opt.is_some()
        || engine.response.is_some()
        || engine.ir_step.is_some()
        || engine.ir_response.is_some()
        || engine.raman_step.is_some()
        || engine.raman_field.is_some()
        || engine.raman_intensity.is_some()
        || engine
            .hessian_response
            .as_deref()
            .is_some_and(|route| route != "finite-difference")
    {
        return Err(invalid(
            "retained frequencies require numerical complete-energy Hessians; analytic Hessians, IR/Raman, minimum/saddle, response and RESP-ensemble consumers require separate integration",
        ));
    }
    if let Some(thermo) = &engine.thermo
        && (thermo
            .masses_u
            .as_ref()
            .is_some_and(|m| m.len() > super::super::MAX_ATOMS)
            || thermo.entropy.as_ref().is_some_and(|s| s.len() > 16)
            || thermo.isotopes.as_ref().is_some_and(|i| {
                i.labels.len() > super::super::MAX_ATOMS
                    || i.labels.iter().any(|label| label.len() > 16)
                    || i.dataset.as_ref().is_some_and(|s| s.len() > 64)
            }))
    {
        return Err(invalid(
            "retained frequency mass/isotope arrays allow at most 128 atoms, 16-byte labels/model names and a 64-byte dataset name",
        ));
    }
    Ok(())
}

fn controls<'a>(input: &'a Input<'_>) -> Result<Controls<'a>> {
    if !requested(&input.spec) {
        return Err(invalid("canonical retained frequency request required"));
    }
    let inner = input
        .spec
        .task
        .step
        .ok_or_else(|| invalid("missing canonical gradient step"))?;
    let outer = input
        .spec
        .engine
        .hessian_step
        .ok_or_else(|| invalid("missing canonical Hessian step"))?;
    if input.resolved.step.map(f64::to_bits) != Some(inner.to_bits())
        || input.resolved.hessian_step.map(f64::to_bits) != Some(outer.to_bits())
    {
        return Err(invalid("canonical retained frequency step mismatch"));
    }
    Ok(Controls {
        inner,
        outer,
        masses: input
            .spec
            .engine
            .thermo
            .as_ref()
            .and_then(|t| t.masses_u.as_deref()),
        conditions: input
            .resolved
            .thermo
            .ok_or_else(|| invalid("missing canonical thermal conditions"))?,
    })
}

fn isotope_bytes(input: &Input<'_>) -> Result<u64> {
    crate::isotopes::add_workspace(&input.spec, input.mol.len(), 0)
}

pub(in crate::interaction) fn total_bytes(ctx: &Ctx, input: &Input<'_>) -> Result<u64> {
    let native = exports::add(
        PARSER_BYTES,
        exports::add(
            super::quote(ctx, input, controls(input)?)?.additional,
            isotope_bytes(input)?,
        )?,
    )?;
    if input.spec.task.molden || !input.spec.task.cubes.is_empty() {
        Ok(native)
    } else {
        exports::add(
            native,
            exports::add(
                automatic::CACHE_STORAGE_BYTES,
                crate::store::audit::REPLAY_WORKSPACE_BYTES,
            )?,
        )
    }
}

fn run<T>(
    ctx: &Ctx,
    input: &Input<'_>,
    consume: impl FnOnce(Box<CalcResult>, exports::Owned) -> Result<T>,
) -> Result<T> {
    let named_bytes = isotope_bytes(input)?;
    // Hold the complete named-report price BEFORE any primary SCF and through
    // handoff. The inner source builder's own temporary reservation may end,
    // but its moved result remains charged by this outer owner.
    let named_memory = (named_bytes != 0)
        .then(|| ctx.reserve_memory(named_bytes))
        .transpose()?;
    let owned = super::run(ctx, input, controls(input)?)?;
    wire::consume(ctx, owned, |mut result, outputs| {
        if let Some(memory) = &named_memory {
            crate::isotopes::attach(memory, &input.spec, &mut result)?;
            // Bind the complete source record before publishing the final report.
            let hash = wire::report_hash(memory, &result)?;
            result
                .freq
                .as_mut()
                .expect("owned frequency result")
                .retained
                .as_mut()
                .expect("owned frequency journal")
                .report_hash = hash;
        }
        // Native primary execution uses an internal whole-job envelope. The
        // published profile describes the caller's ceiling, not that envelope.
        result.run.memory_limit_bytes = ctx.memory().limit();
        ctx.check_cancelled()?;
        consume(result, outputs)
    })
}

pub(in crate::interaction) fn execute(
    ctx: &Ctx,
    spec: &JobSpec,
    input: &Input<'_>,
) -> Result<(CalcResult, crate::execute::Exports)> {
    let started = std::time::Instant::now();
    ctx.memory().check(input.total_bytes()? - PARSER_BYTES)?;
    let calculation = run(ctx, input, |mut result, outputs| {
        result.run.intent.clone_from(&spec.task.intent);
        result.run.experiment.clone_from(&spec.task.experiment);
        result.run.wall_seconds = started.elapsed().as_secs_f64();
        Ok((*result, outputs.into_exports()))
    });
    match calculation {
        Ok(value) => Ok(value),
        Err(error) => {
            ctx.check_cancelled()?;
            let mut result = initial_result(ctx, input)?;
            result.error = Some(error);
            result.run.intent.clone_from(&spec.task.intent);
            result.run.experiment.clone_from(&spec.task.experiment);
            result.run.wall_seconds = started.elapsed().as_secs_f64();
            Ok((result, crate::execute::Exports::default()))
        }
    }
}

/// Recompute every native primary and nested stencil, modes, thermochemistry
/// and source record. Neither rebound hashes nor consistency algebra admit a hit.
pub(in crate::interaction) fn replay(
    ctx: &Ctx,
    spec: &JobSpec,
    stored: Option<CalcResult>,
    consume: impl FnOnce(CalcResult, bool, Option<CalcResult>) -> Result<CalcResult>,
) -> Result<CalcResult> {
    let input = load(ctx, spec)?;
    ctx.memory()
        .check(input.total_bytes()? - PARSER_BYTES - automatic::CACHE_STORAGE_BYTES)?;
    let mut consume = Some(consume);
    let mut stored = stored;
    let calculation = run(ctx, &input, |fresh, _outputs| {
        let current = match stored
            .as_ref()
            .map(|old| crate::store::audit::matches_recomputed(ctx, old, &fresh))
            .transpose()
        {
            Ok(value) => value.unwrap_or(false),
            Err(error @ (QError::Cancelled { .. } | QError::MemoryExceeded { .. })) => {
                return Err(error);
            }
            Err(_) => false,
        };
        ctx.check_cancelled()?;
        consume.take().expect("one handoff")(*fresh, current, stored.take())
    });
    match calculation {
        Ok(result) => Ok(result),
        Err(error) => {
            ctx.check_cancelled()?;
            let Some(consume) = consume else {
                return Err(error);
            };
            if matches!(error, QError::MemoryExceeded { .. }) {
                return Err(error);
            }
            let mut fresh = initial_result(ctx, &input)?;
            fresh.status = Status::Fail;
            fresh.error = Some(error);
            consume(fresh, false, stored)
        }
    }
}

pub(in crate::interaction) fn plan_note() -> &'static str {
    " Native numerical Hessian of complete retained energies with distinct inner/outer central-difference steps, actual masses, harmonic modes and native thermochemistry. Independently rebuilt providers may change rank/root/pivot/local fit. Diagnostics and zero imaginary modes are not error bounds, stationarity, minimum-character or physical-accuracy certificates."
}

pub(in crate::interaction) fn capabilities() -> serde_json::Value {
    serde_json::json!({
        "request": "task.prop=frequencies", "provenance": "freq.retained",
        "kinds": ["spectral", "thc"], "methods": ["HF", "RHF", "UHF", "ROHF", "MP2"],
        "max_atoms": super::super::MAX_ATOMS, "max_aos": 128,
        "hessian": "nested-complete-energy-central-differences",
        "gradient_step": "task.step", "hessian_step": "engine.hessian_step",
        "mass_controls": "default, explicit numerical or bundled named isotopes",
        "thermal_controls": "temperature, pressure, harmonic/quasi-rrho and independent scale factors",
        "primary_properties_and_exports": true, "frozen_core": true, "restricted_fno": true,
        "cache_validation": "complete-native-primary-inner-outer-modes-thermochemistry-replay",
        "file_export_cache": "bypass", "analytic": false, "ir_raman": false,
        "automatic_family": false, "resp_ensemble": false, "minimum_saddle": false,
        "branch_continuity_certified": false, "physical_accuracy_certified": false,
        "external_resources_required": false, "verification_in_progress": false,
        "limitations": plan_note()
    })
}
