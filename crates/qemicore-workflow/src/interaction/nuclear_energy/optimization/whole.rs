//! Upfront native optimization/final-output admission, held through handoff.
//! Public request, serialized trajectory and cache adapters remain separate.
use super::super::job;
use super::{
    Constraint, Ctx, Input, Molecule, Outcome, Result, Settings, exports, finalize, invalid,
};
use crate::interaction::properties;
use qemicore_common::schema::result::CalcResult;

#[cfg(test)]
mod tests;

pub(super) struct Quote {
    /// Whole additional peak above the caller's live original Input.
    pub(super) additional: u64,
    #[cfg(test)]
    pub(super) optimization: u64,
    #[cfg(test)]
    pub(super) retained: u64,
    pub(super) finalization: u64,
    #[cfg(test)]
    pub(super) wire: u64,
}

pub(super) struct Owned {
    finalized: finalize::Owned,
    // Keep the full envelope, not just the successful final result's storage.
    memory: Ctx,
}

impl Owned {
    #[cfg(test)]
    pub(super) fn consume<T>(
        self,
        ctx: &Ctx,
        consume: impl FnOnce(Box<Outcome>, Box<CalcResult>, exports::Owned) -> Result<T>,
    ) -> Result<T> {
        self.consume_with_context(ctx, |_, outcome, result, outputs| {
            consume(outcome, result, outputs)
        })
    }

    pub(super) fn consume_with_context<T>(
        self,
        ctx: &Ctx,
        consume: impl FnOnce(&Ctx, Box<Outcome>, Box<CalcResult>, exports::Owned) -> Result<T>,
    ) -> Result<T> {
        let memory = self.memory;
        self.finalized.consume(ctx, |outcome, result, outputs| {
            consume(&memory, outcome, result, outputs)
        })
    }
}

pub(super) fn quote(
    ctx: &Ctx,
    input: &Input<'_>,
    start: &Molecule,
    step: f64,
    settings: Settings,
    constraints: &[Constraint],
) -> Result<Quote> {
    let optimization = super::quote(ctx, input, start, step, settings, constraints)?;
    // Whole-job quote enforces the same explicit-energy/gradient consumer scope.
    let native = job::quote(ctx, input, step)?.total;
    let n = input.basis.n_functions();
    let old = properties::workspace(
        n,
        &input.spec.task,
        &input.mol,
        0,
        input.hirshfeld_bytes,
        input.moment_bytes,
    )?;
    let bound = properties::geometry_bound_workspace(
        n,
        &input.spec.task,
        &input.mol,
        input.hirshfeld_bytes,
        input.moment_bytes,
    )?;
    let extra_properties = bound
        .checked_sub(old)
        .ok_or_else(|| invalid("final property bound below starting quote"))?;
    let extra_outputs = exports::geometry_bound_bytes(ctx, input)?
        .checked_sub(input.exports.bytes)
        .ok_or_else(|| invalid("final export bound below starting quote"))?;
    let finalization = exports::add(native, exports::add(extra_properties, extra_outputs)?)?;
    let wire = super::wire::bytes(settings)?;
    Ok(Quote {
        additional: optimization.additional.max(exports::add(
            optimization.retained,
            exports::add(finalization, wire)?,
        )?),
        #[cfg(test)]
        optimization: optimization.additional,
        #[cfg(test)]
        retained: optimization.retained,
        finalization,
        #[cfg(test)]
        wire,
    })
}

pub(super) fn run(
    ctx: &Ctx,
    input: &Input<'_>,
    start: &Molecule,
    step: f64,
    settings: Settings,
    constraints: &[Constraint],
) -> Result<Owned> {
    let price = quote(ctx, input, start, step, settings, constraints)?;
    let memory = ctx
        .child("retained-whole-optimization")
        .reserve_memory(price.additional)?;
    let optimized = super::run(&memory, input, start, step, settings, constraints)?;
    if finalize::additional_bytes(&memory, input, &optimized.result)? > price.finalization {
        return Err(invalid(
            "actual optimized final execution exceeds its admitted geometry bound",
        ));
    }
    let finalized = finalize::run(&memory, input, optimized)?;
    ctx.check_cancelled()?;
    Ok(Owned { finalized, memory })
}
