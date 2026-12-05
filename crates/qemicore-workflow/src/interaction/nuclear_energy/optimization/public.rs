//! Canonical native Cartesian jobs and mandatory complete optimization replay.
use super::{Ctx, Input, Result, Settings, exports, invalid, whole, wire};
use crate::interaction::{JobSpec, PARSER_BYTES, QError, automatic, initial_result, load};
use qemicore_common::schema::result::{CalcResult, Status};

#[cfg(test)]
mod tests;

pub(in crate::interaction) fn requested(spec: &JobSpec) -> bool {
    spec.engine.interaction.is_some() && spec.task.prop.eq_ignore_ascii_case("optimize")
}

/// Bound request-owned lists before canonicalization clones them. Unsupported
/// consumers are refused rather than silently dropped from an optimization.
pub(in crate::interaction) fn validate_request(spec: &JobSpec) -> Result<()> {
    if !requested(spec) {
        return Ok(());
    }
    if spec.task.resp_ensemble.is_some() {
        return Err(invalid(
            "retained optimization does not support RESP ensembles",
        ));
    }
    if let Some(o) = &spec.engine.opt
        && (o
            .coordinates
            .as_ref()
            .is_some_and(|s| !s.eq_ignore_ascii_case("cartesian"))
            || o.bonds.is_some()
            || o.fragment_completion.is_some()
            || o.linear_bends.is_some()
            || o.reset_interval.is_some()
            || o.verify == Some(true)
            || o.follow.is_some()
            || o.scf_start.is_some()
            || o.recompute_hessian.is_some()
            || o.max_cycles.is_some_and(|n| n as usize > super::MAX_CYCLES)
            || o.constraints.as_ref().is_some_and(|rows| {
                rows.len() > 3 * super::MAX_ATOMS
                    || rows.iter().any(|c| c.kind.len() > 16 || c.atoms.len() > 4)
            }))
    {
        return Err(invalid(
            "retained optimization supports bounded Cartesian controls and bond/angle/dihedral constraints, at most 256 cycles; internal coordinates, Hessian verification and saddle controls require separate integration",
        ));
    }
    Ok(())
}

/// Preserve explicit input-unit targets verbatim, then derive the actual native
/// targets once from the canonical document. Repeated radian/degree conversion
/// can otherwise move a target by an ulp and change the request on every load.
pub(in crate::interaction) fn canonical_constraints(
    original: &JobSpec,
    canonical: &mut JobSpec,
    resolved: &mut crate::settings::Resolved,
) -> Result<()> {
    if !requested(original) {
        return Ok(());
    }
    if let Some(rows) = canonical
        .engine
        .opt
        .as_mut()
        .and_then(|o| o.constraints.as_mut())
    {
        let input = original
            .engine
            .opt
            .as_ref()
            .and_then(|o| o.constraints.as_ref())
            .ok_or_else(|| invalid("missing original optimization constraints"))?;
        if input.len() != rows.len() {
            return Err(invalid("resolved constraint count mismatch"));
        }
        for (row, requested) in rows.iter_mut().zip(input) {
            if requested.value.is_some() {
                row.value = requested.value;
            }
        }
    }
    resolved.constraints = crate::settings::resolve_constraints(canonical)?;
    resolved.spec.engine.opt.clone_from(&canonical.engine.opt);
    Ok(())
}

fn controls(input: &Input<'_>) -> Result<(f64, Settings)> {
    if !requested(&input.spec) {
        return Err(invalid("canonical retained optimize request required"));
    }
    let step = input
        .spec
        .task
        .step
        .ok_or_else(|| invalid("missing canonical optimization step"))?;
    if input.resolved.step.map(f64::to_bits) != Some(step.to_bits()) {
        return Err(invalid("canonical optimization step mismatch"));
    }
    let settings = input
        .resolved
        .opt
        .ok_or_else(|| invalid("missing canonical optimizer controls"))?;
    Ok((step, settings))
}

pub(in crate::interaction) fn total_bytes(ctx: &Ctx, input: &Input<'_>) -> Result<u64> {
    let (step, settings) = controls(input)?;
    let native = exports::add(
        PARSER_BYTES,
        whole::quote(
            ctx,
            input,
            &input.mol,
            step,
            settings,
            &input.resolved.constraints,
        )?
        .additional,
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
    let (step, settings) = controls(input)?;
    let owned = whole::run(
        ctx,
        input,
        &input.mol,
        step,
        settings,
        &input.resolved.constraints,
    )?;
    wire::consume(ctx, owned, consume)
}

pub(in crate::interaction) fn execute(
    ctx: &Ctx,
    spec: &JobSpec,
    input: &Input<'_>,
) -> Result<(CalcResult, crate::execute::Exports)> {
    let started = std::time::Instant::now();
    ctx.memory().check(input.total_bytes()? - PARSER_BYTES)?;
    let calculation = run(ctx, input, |mut result, outputs| {
        // Internal finalization runs under the whole-job quota. Public profile
        // identity must describe the caller, not that implementation envelope.
        result.run.memory_limit_bytes = ctx.memory().limit();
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

/// Neither incoming hashes nor starting-geometry property guards establish a
/// hit: rerun every native trial/final output and compare the exhaustive typed
/// result while the fresh trajectory, result and wire owners remain admitted.
pub(in crate::interaction) fn replay(
    ctx: &Ctx,
    spec: &JobSpec,
    stored: Option<CalcResult>,
    consume: impl FnOnce(CalcResult, bool, Option<CalcResult>) -> Result<CalcResult>,
) -> Result<CalcResult> {
    let input = load(ctx, spec)?;
    ctx.memory()
        .check(input.total_bytes()? - PARSER_BYTES - automatic::CACHE_STORAGE_BYTES)?;
    // Retain the one-shot consumer until native execution succeeds; errors
    // before handoff still produce the ordinary named failure result.
    let mut consume = Some(consume);
    let mut stored = stored;
    let calculation = run(ctx, &input, |mut fresh, _outputs| {
        fresh.run.memory_limit_bytes = ctx.memory().limit();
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
    " Native constrained Cartesian optimization of complete retained energies with numerical gradients; exact trajectory and final-state provenance, no Hessian/minimum, branch-continuity or physical-accuracy certificate."
}

pub(in crate::interaction) fn capabilities() -> serde_json::Value {
    serde_json::json!({
        "request": "task.prop=optimize", "provenance": "opt.retained",
        "coordinates": "cartesian", "max_cycles": super::MAX_CYCLES,
        "max_atoms": super::MAX_ATOMS, "constraints": ["bond", "angle", "dihedral"],
        "gradient": "complete-energy-central-differences", "final_properties_and_exports": true,
        "cache_validation": "complete-native-trajectory-and-final-result-replay",
        "file_export_cache": "bypass", "internal_coordinates": false, "hessian": false,
        "minimum_character_certified": false, "physical_accuracy_certified": false,
        "external_resources_required": false, "verification_in_progress": false,
        "limitations": wire::limitations()
    })
}
