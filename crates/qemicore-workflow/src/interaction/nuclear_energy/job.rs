//! Whole native primary/stencil ownership through public handoff and cache audit.
use super::{Ctx, Input, PARSER_BYTES, Result, evaluate, exports, initial_result, invalid};
use super::{stencil, with_provider};
use crate::interaction::{automatic, ensemble, response};
use qemicore_common::schema::result::{CalcResult, Status};
use qemicore_scf::grad::numerical::validate_stencil;

#[cfg(test)]
mod tests;

/// Data drops before both parent-funded result envelopes. No Clone: copying
/// either result or outputs requires separate admission at the consumer.
pub(super) struct Owned {
    pub(super) result: Box<CalcResult>,
    pub(super) exports: exports::Owned,
    journal: Ctx,
    primary: Ctx,
}

impl Owned {
    /// Keep both envelopes through the consumer; only the outer return makes
    /// unwrapped payloads caller-owned. A cancelled consumer publishes nothing.
    pub(super) fn consume<T>(
        self,
        ctx: &Ctx,
        consume: impl FnOnce(Box<CalcResult>, exports::Owned) -> Result<T>,
    ) -> Result<T> {
        let _primary = self.primary;
        let _journal = self.journal;
        let result = self.result;
        let exports = self.exports;
        ctx.check_cancelled()?;
        let output = consume(result, exports)?;
        ctx.check_cancelled()?;
        Ok(output)
    }
}

pub(super) struct Quote {
    /// Includes the caller's already-live parser, all outputs and peak stencil.
    pub(super) total: u64,
    /// Primary, complete gradient journal and artifact owners after execution.
    /// Shared price for retained frequency composition.
    pub(super) retained: u64,
    primary: u64,
    journal: u64,
}

pub(super) fn quote(ctx: &Ctx, input: &Input<'_>, step: f64) -> Result<Quote> {
    ctx.check_cancelled()?;
    if automatic::requested(&input.spec)
        || ensemble::requested(&input.spec)
        || response::requested(&input.spec)
        || !["energy", "gradient", "optimize", "frequencies"]
            .contains(&input.spec.task.prop.as_str())
    {
        return Err(invalid(
            "retained nuclear execution requires an explicit energy recipe without resource, response or RESP-ensemble consumers",
        ));
    }
    validate_stencil(&input.mol, step)?;
    let stencil = stencil::quote(ctx, input)?;
    let primary = input
        .bytes
        .checked_sub(PARSER_BYTES)
        .filter(|v| *v > 0)
        .ok_or_else(|| invalid("invalid retained primary envelope"))?;
    let total = exports::add(
        exports::add(input.bytes, input.exports.bytes)?,
        exports::add(stencil.retained, stencil.energy)?,
    )?;
    Ok(Quote {
        total,
        retained: exports::add(
            primary,
            exports::add(stencil.retained, input.exports.bytes)?,
        )?,
        primary,
        journal: stencil.retained,
    })
}

/// Compute one full primary and every complete displaced energy. The caller's
/// Input owns its parser separately; every other live payload has a parent owner.
/// Public dispatch must additionally bind the canonical gradient request/step.
pub(super) fn run(ctx: &Ctx, input: &Input<'_>, step: f64) -> Result<Owned> {
    let price = quote(ctx, input, step)?;
    ctx.memory().check(price.total - PARSER_BYTES)?;
    // Keep this envelope alive after the provider callback: its primary result
    // remains live while all displaced energies and source histories are built.
    let primary = ctx
        .child("retained-nuclear-primary")
        .reserve_memory(price.primary)?;
    let started = std::time::Instant::now();
    let mut result = Box::new(initial_result(ctx, input)?);
    let outputs = with_provider(&primary, input, |work, provider, bytes, report| {
        evaluate(work, input, provider, bytes, report, &mut result, ctx)
    })?;
    result.status = Status::Warn;
    result.error = None;
    result.diag.converged = true;
    let native = stencil::run(ctx, input, step)?;
    let bound = stencil::wire::bind(ctx, &result, native)?;
    // Transfer the memory first. On a subsequent error the attached payload
    // must be dropped before its journal envelope, not after it.
    let journal = bound.memory;
    debug_assert_eq!(journal.memory().limit(), price.journal);
    let mut owned = Owned {
        result,
        exports: outputs,
        journal,
        primary,
    };
    owned.result.gradient = Some(bound.block);
    owned.result.run.wall_seconds = started.elapsed().as_secs_f64();
    ctx.check_cancelled()?;
    Ok(owned)
}
