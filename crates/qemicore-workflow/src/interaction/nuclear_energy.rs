//! Exact-Bohr energy consumer for retained nuclear derivatives.
//!
//! Original composition of the existing native evaluator; no new methodology,
//! external engine/data or script.

use super::{
    BasisSet, Ctx, Input, InteractionInfo, InteractionSpec, Molecule, PARSER_BYTES, Result, config,
    evaluate, exports, initial_result, invalid, with_provider,
};
use qemicore_common::{
    error::Warning,
    schema::{
        job::TaskSpec,
        result::{CorrelationInfo, Diagnostics, Energies},
    },
};
use qemicore_tensor::workspace::Reservation;

mod hessian;
mod job;
mod optimization;
mod public;
mod stencil;
mod surface;
pub(super) use hessian::modes::public::capabilities as frequency_capabilities;
pub(super) use hessian::modes::public::validate_request as validate_frequencies;
pub(super) use optimization::public::canonical_constraints as canonical_optimization_constraints;
pub(super) use optimization::public::capabilities as optimization_capabilities;
pub(super) use optimization::public::validate_request as validate_optimization;
pub(super) use public::{capabilities, execute, plan_note, replay, requested, total_bytes};
#[cfg(test)]
mod tests;

/// Borrowed only while the native input, provider and result owners remain live.
/// In particular, the internal scratch result's raw-text run identity is never
/// exposed: this geometry has not been serialized as a separate job request.
pub(super) struct Sample<'a> {
    pub(super) geometry: &'a Molecule,
    pub(super) energy: &'a Energies,
    pub(super) correlation: Option<&'a CorrelationInfo>,
    pub(super) diagnostics: &'a Diagnostics,
    pub(super) warnings: &'a [Warning],
    pub(super) source: &'a InteractionInfo,
    pub(super) reference: &'a str,
    pub(super) density_hash: &'a str,
}

/// Rebuild and solve at an exact geometry, retaining the original method and
/// provider recipe. A caller retaining cloned samples must separately fund its
/// journal; a borrowed callback is not ownership of an arbitrary returned `T`.
pub(super) fn with_energy<T>(
    ctx: &Ctx,
    primary: &Input<'_>,
    moved: &Molecule,
    consume: impl FnOnce(&Sample<'_>) -> Result<T>,
) -> Result<T> {
    let input = prepare(ctx, primary, moved)?;
    with_provider(ctx, &input, |work, provider, bytes, report| {
        // The existing energy envelope funds this scratch payload. Keep it
        // boxed through the provider callback, as in native family execution.
        let mut result = Box::new(initial_result(work, &input)?);
        let _exports = evaluate(work, &input, provider, bytes, report, &mut result, ctx)?;
        if !result.energy.scf.is_finite()
            || !result.energy.nuclear.is_finite()
            || result.energy.correlation.is_some_and(|e| !e.is_finite())
        {
            return Err(invalid("nonfinite displaced retained energy"));
        }
        result.diag.converged = true;
        work.check_cancelled()?;
        let source = result
            .factorization
            .as_mut()
            .and_then(|f| f.interaction.as_mut())
            .expect("completed native evaluator binds its provider");
        // The actual reference/hash are useful; a raw-text job request binding
        // is not a displaced-geometry identity and must not escape this seam.
        let properties = source.properties.take().expect("full reference binding");
        let output = consume(&Sample {
            geometry: &input.mol,
            energy: &result.energy,
            correlation: result.correlation.as_ref(),
            diagnostics: &result.diag,
            warnings: &result.warnings,
            source,
            reference: &properties.reference,
            density_hash: &properties.density_hash,
        })?;
        work.check_cancelled()?;
        Ok(output)
    })
}

fn prepare<'a>(ctx: &'a Ctx, primary: &Input<'_>, moved: &Molecule) -> Result<Input<'a>> {
    ctx.check_cancelled()?;
    validate_geometry(&primary.mol, moved)?;
    if matches!(
        primary.spec.engine.interaction,
        Some(InteractionSpec::Automatic { .. })
    ) {
        return Err(invalid(
            "displaced energy requires an explicit provider recipe",
        ));
    }
    let memory = Reservation::new(ctx, PARSER_BYTES)?;
    let mut bare = primary.spec.clone();
    bare.task = TaskSpec::default();
    bare.engine.response = None;
    bare.engine.opt = None;
    bare.engine.thermo = None;
    bare.engine.hessian_step = None;
    bare.engine.hessian_response = None;
    let (spec, resolved) = config::resolve(&bare)?;
    // Never write XYZ/Angstrom text and parse it back: even a one-ulp coordinate
    // round trip changes the stencil the numerical oracle was asked to evaluate.
    let mol = moved.clone();
    let basis = BasisSet::build(&spec.method.basis, &mol)?;
    let n = basis.n_functions();
    if n == 0 || n > 128 || n != primary.basis.n_functions() {
        return Err(invalid("displaced basis changed the admitted AO shape"));
    }
    let moment_bytes = qemicore_props::native_moments::workspace_bytes(ctx, &mol, &basis)?;
    let bytes = config::workspace(
        n,
        spec.engine
            .interaction
            .as_ref()
            .expect("resolved explicit provider"),
        &resolved,
        &mol,
        0,
        moment_bytes,
    )?;
    ctx.check_cancelled()?;
    Ok(Input {
        spec,
        resolved,
        mol,
        basis,
        hirshfeld_bytes: 0,
        moment_bytes,
        exports: exports::Plan::default(),
        bytes,
        nuclear_total: None,
        _memory: memory,
    })
}

fn validate_geometry(primary: &Molecule, moved: &Molecule) -> Result<()> {
    moved.validate()?;
    if moved.charge != primary.charge
        || moved.multiplicity != primary.multiplicity
        || moved.len() != primary.len()
        || moved.atoms.iter().zip(&primary.atoms).any(|(a, b)| {
            let p = a.position;
            a.z != b.z || ![p.x, p.y, p.z].iter().all(|v| v.is_finite())
        })
    {
        return Err(invalid(
            "displaced geometry must preserve ordered atoms, charge and multiplicity with finite coordinates",
        ));
    }
    Ok(())
}
