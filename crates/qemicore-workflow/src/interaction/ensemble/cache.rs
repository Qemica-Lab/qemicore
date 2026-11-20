//! Mandatory native replay with separately admitted live result owners.
use super::super::{
    CalcResult, Ctx, Input, JobSpec, PARSER_BYTES, QError, Result, Status, automatic, evaluate,
    initial_result, load, with_provider,
};
use super::{add, requested};
use qemicore_tensor::workspace::Reservation;

fn cache_bytes() -> Result<u64> {
    add(
        automatic::CACHE_STORAGE_BYTES,
        crate::store::audit::REPLAY_WORKSPACE_BYTES,
    )
}

pub(in crate::interaction) fn total_bytes(native: u64) -> Result<u64> {
    add(add(native, native)?, cache_bytes()?)
}

pub(in crate::interaction) fn native_bytes(input: &Input<'_>) -> Result<u64> {
    if requested(&input.spec) && !automatic::requested(&input.spec) {
        input
            .bytes
            .checked_sub(cache_bytes()?)
            .filter(|v| v.is_multiple_of(2))
            .map(|v| v / 2)
            .filter(|v| *v >= PARSER_BYTES)
            .ok_or_else(|| super::invalid("invalid retained ensemble workspace"))
    } else {
        Ok(input.bytes)
    }
}

pub(in crate::interaction) fn replay(
    ctx: &Ctx,
    spec: &JobSpec,
    stored: Option<CalcResult>,
    consume: impl FnOnce(CalcResult, bool, Option<CalcResult>) -> Result<CalcResult>,
) -> Result<CalcResult> {
    let input = load(ctx, spec)?;
    let _owner = Reservation::new(ctx, native_bytes(&input)?)?;
    let mut fresh = initial_result(ctx, &input)?;
    fresh.run.intent.clone_from(&spec.task.intent);
    fresh.run.experiment.clone_from(&spec.task.experiment);
    match with_provider(ctx, &input, |work, provider, bytes, report| {
        evaluate(work, &input, provider, bytes, report, &mut fresh, ctx)
    }) {
        Ok(_exports) => {
            fresh.status = Status::Warn;
            fresh.error = None;
            fresh.diag.converged = true;
        }
        Err(error) => {
            fresh.error = Some(error);
        }
    }
    let matches = match stored
        .as_ref()
        .map(|v| crate::store::audit::matches_recomputed(ctx, v, &fresh))
        .transpose()
    {
        Ok(v) => v.unwrap_or(false),
        Err(e @ (QError::Cancelled { .. } | QError::MemoryExceeded { .. })) => return Err(e),
        Err(_) => false,
    };
    ctx.check_cancelled()?;
    consume(fresh, matches, stored)
}
