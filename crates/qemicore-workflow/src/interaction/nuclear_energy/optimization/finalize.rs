//! Exact final-geometry outputs paired with their still-owned native trajectory.
//! Finalization component; the public adapter owns request identity and replay.
use super::super::{BasisSet, PARSER_BYTES, config, job, stencil, validate_geometry};
use super::{Ctx, Input, Molecule, Outcome, Result, Sample, binding, exports, invalid};
use crate::interaction::properties;
use qemicore_common::schema::result::CalcResult;
use qemicore_tensor::workspace::Reservation;

#[cfg(test)]
mod tests;

pub(super) struct Owned {
    optimization: super::Owned,
    final_job: job::Owned,
}

impl Owned {
    pub(super) fn consume<T>(
        self,
        ctx: &Ctx,
        consume: impl FnOnce(Box<Outcome>, Box<CalcResult>, exports::Owned) -> Result<T>,
    ) -> Result<T> {
        self.optimization.consume(ctx, |optimization| {
            self.final_job.consume(ctx, |result, outputs| {
                consume(optimization, result, outputs)
            })
        })
    }
}

/// Keep raw request identity; never serialize/reparse the optimized geometry.
fn prepare<'a>(ctx: &'a Ctx, primary: &Input<'_>, moved: &Molecule) -> Result<Input<'a>> {
    ctx.check_cancelled()?;
    validate_geometry(&primary.mol, moved)?;
    let memory = Reservation::new(ctx, PARSER_BYTES)?;
    let (spec, resolved) = config::resolve(&primary.spec)?;
    let mol = moved.clone();
    let basis = BasisSet::build(&spec.method.basis, &mol)?;
    let n = basis.n_functions();
    if !(1..=128).contains(&n) || n != primary.basis.n_functions() {
        return Err(invalid("optimized basis changed the admitted AO shape"));
    }
    let flavour =
        crate::execute::flavour_for(&spec.method.method, mol.multiplicity, &mol.occupation()?)?;
    let hirshfeld_bytes = properties::hirshfeld_workspace(ctx, &resolved, &mol, &basis)?;
    let moment_bytes = qemicore_props::native_moments::workspace_bytes(ctx, &mol, &basis)?;
    let outputs = exports::plan(ctx, &resolved, &mol, &basis, flavour)?;
    let bytes = config::workspace(
        n,
        spec.engine.interaction.as_ref().expect("resolved"),
        &resolved,
        &mol,
        hirshfeld_bytes,
        moment_bytes,
    )?;
    ctx.check_cancelled()?;
    Ok(Input {
        spec,
        resolved,
        mol,
        basis,
        hirshfeld_bytes,
        moment_bytes,
        exports: outputs,
        bytes,
        nuclear_total: None,
        _memory: memory,
    })
}

/// Additional final execution peak above the original input and live optimizer
/// result. Geometry is known here; no pre-optimization worst-case claim is made.
pub(super) fn additional_bytes(ctx: &Ctx, input: &Input<'_>, outcome: &Outcome) -> Result<u64> {
    binding::check_generated(ctx, input, outcome)?;
    let final_input = prepare(ctx, input, &outcome.optimization.molecule)?;
    Ok(job::quote(ctx, &final_input, outcome.journal.request.step)?.total)
}

pub(super) fn run(ctx: &Ctx, input: &Input<'_>, optimization: super::Owned) -> Result<Owned> {
    let bytes = additional_bytes(ctx, input, &optimization.result)?;
    ctx.memory().check(bytes)?;
    let final_input = prepare(ctx, input, &optimization.result.optimization.molecule)?;
    let mut final_job = job::run(ctx, &final_input, optimization.result.journal.request.step)?;
    check_final(
        ctx,
        &final_input,
        &optimization.result,
        &mut final_job.result,
    )?;
    ctx.check_cancelled()?;
    Ok(Owned {
        optimization,
        final_job,
    })
}

fn check_final(
    ctx: &Ctx,
    input: &Input<'_>,
    outcome: &Outcome,
    result: &mut CalcResult,
) -> Result<()> {
    let expected = &outcome.final_state;
    if expected
        .warnings
        .iter()
        .any(|w| !result.warnings.contains(w))
    {
        return Err(invalid("optimized final outputs lost native warnings"));
    }
    let source = result
        .factorization
        .as_mut()
        .and_then(|f| f.interaction.as_mut())
        .ok_or_else(|| invalid("missing optimized final provider"))?;
    let properties = source
        .properties
        .take()
        .ok_or_else(|| invalid("missing optimized final reference"))?;
    // No large provider-history clone. Restore the actual property binding even
    // when hashing fails or cancellation is observed.
    let hash = binding::primary(
        ctx,
        &Sample {
            geometry: &input.mol,
            energy: &result.energy,
            correlation: result.correlation.as_ref(),
            diagnostics: &result.diag,
            warnings: &expected.warnings,
            source,
            reference: &properties.reference,
            density_hash: &properties.density_hash,
        },
    );
    source.properties = Some(properties);
    if hash? != expected.trial.primary_hash {
        return Err(invalid(
            "optimized final primary differs from accepted native state",
        ));
    }
    let gradient = result
        .gradient
        .as_ref()
        .ok_or_else(|| invalid("missing optimized final gradient"))?;
    stencil::wire::check(ctx, input, result, gradient)?;
    if gradient.step.map(f64::to_bits) != Some(expected.trial.gradient.step.to_bits())
        || gradient.components.len() != expected.trial.gradient.components.len()
        || gradient
            .components
            .iter()
            .zip(&expected.trial.gradient.components)
            .any(|(a, b)| a.map(f64::to_bits) != b.map(f64::to_bits))
    {
        return Err(invalid(
            "optimized final gradient differs from accepted native state",
        ));
    }
    Ok(())
}
