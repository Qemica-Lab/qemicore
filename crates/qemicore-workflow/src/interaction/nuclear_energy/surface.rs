//! Exact-geometry surface callback beneath optimization and frequency dispatch.
//!
//! Original composition of the reviewed native energy and central-difference
//! implementations. No new method, third-party data, dependency or runtime.

use super::{Ctx, Input, Molecule, PARSER_BYTES, Result, Sample, invalid, prepare};
use super::{exports, stencil, validate_geometry, with_energy};
use crate::interaction::{automatic, ensemble, response};
use qemicore_scf::grad::numerical::{Gradient, validate_stencil};

#[cfg(test)]
mod tests;

/// Additional bytes above the caller's already-owned original Input. Includes
/// a prepared trial Input, simultaneous primary energy, complete stencil journal
/// and one sequential displacement. Preparing a trial never serializes XYZ.
pub(super) fn additional_bytes(
    ctx: &Ctx,
    primary: &Input<'_>,
    moved: &Molecule,
    step: f64,
) -> Result<u64> {
    ctx.check_cancelled()?;
    if automatic::requested(&primary.spec)
        || ensemble::requested(&primary.spec)
        || response::requested(&primary.spec)
        || !["energy", "gradient", "optimize", "frequencies"]
            .contains(&primary.spec.task.prop.as_str())
    {
        return Err(invalid(
            "retained surface requires an explicit energy recipe without resource, response or RESP-ensemble consumers",
        ));
    }
    validate_geometry(&primary.mol, moved)?;
    validate_stencil(moved, step)?;
    let input = prepare(ctx, primary, moved)?;
    let price = stencil::quote(ctx, &input)?;
    exports::add(
        PARSER_BYTES,
        exports::add(price.retained, exports::add(price.energy, price.energy)?)?,
    )
}

/// Borrow the actual trial energy/reference and complete numerical gradient
/// while every input, provider and journal owner remains live. Reserve the
/// whole simultaneous envelope before SCF, not just independent energy calls.
///
/// The internal journal still names the original raw-text request. It is not
/// a serialized trial job and deliberately cannot escape this callback. Public
/// optimization must bind its own trajectory and exact final geometry before
/// attaching provenance, properties, files or cached results.
///
/// A consumer retaining clones must separately admit them; returning a `T`
/// does not transfer ownership of this temporary surface envelope.
#[cfg(test)]
pub(super) fn with_sample<T>(
    ctx: &Ctx,
    primary: &Input<'_>,
    moved: &Molecule,
    step: f64,
    consume: impl FnOnce(&Sample<'_>, &Gradient) -> Result<T>,
) -> Result<T> {
    with_state(ctx, primary, moved, step, |sample, gradient, _| {
        consume(sample, gradient)
    })
}

/// Also borrow the complete stencil binding for an owned optimization journal.
/// The binding does not export or authenticate a separate public trial job.
pub(super) fn with_state<T>(
    ctx: &Ctx,
    primary: &Input<'_>,
    moved: &Molecule,
    step: f64,
    consume: impl FnOnce(&Sample<'_>, &Gradient, &str) -> Result<T>,
) -> Result<T> {
    let bytes = additional_bytes(ctx, primary, moved, step)?;
    let work = ctx.child("retained-trial-surface").reserve_memory(bytes)?;
    let input = prepare(&work, primary, moved)?;
    with_energy(&work, &input, moved, |sample| {
        let owned = stencil::run(&work, &input, step)?;
        work.check_cancelled()?;
        let output = consume(sample, owned.gradient(), owned.hash())?;
        work.check_cancelled()?;
        Ok(output)
    })
}
