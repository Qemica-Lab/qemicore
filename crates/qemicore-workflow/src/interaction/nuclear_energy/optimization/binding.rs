//! Native generated trajectory bindings; not an untrusted-cache validator.
use super::{
    Ctx, Gradient, Input, Molecule, Optimized, Outcome, Request, Result, Sample, Trial, invalid,
};
use crate::interaction::resource::digest;

pub(super) fn request(ctx: &Ctx, request: &Request) -> Result<String> {
    let s = request.settings;
    let constraints: Vec<_> = request
        .constraints
        .iter()
        .map(|c| (c.kind(), c.atoms(), c.target().to_bits()))
        .collect();
    digest::hash(
        ctx,
        &(
            &request.primary_request_hash,
            &request.start,
            request.step.to_bits(),
            s.max_cycles,
            [
                s.max_force,
                s.rms_force,
                s.max_displacement,
                s.rms_displacement,
                s.trust_radius,
                s.max_trust,
            ]
            .map(f64::to_bits),
            constraints,
        ),
        "retained-cartesian-optimization-request/1",
    )
}

pub(super) fn trial(
    ctx: &Ctx,
    sample: &Sample<'_>,
    gradient: &Gradient,
    stencil_hash: &str,
) -> Result<Trial> {
    let primary_hash = primary(ctx, sample)?;
    let mut trial = Trial {
        geometry: sample.geometry.clone(),
        energy: sample.energy.clone(),
        gradient: gradient.clone(),
        primary_hash,
        stencil_hash: stencil_hash.into(),
        reference: sample.reference.into(),
        density_hash: sample.density_hash.into(),
        hash: String::new(),
    };
    trial.hash = trial_hash(ctx, &trial)?;
    Ok(trial)
}

pub(super) fn primary(ctx: &Ctx, sample: &Sample<'_>) -> Result<String> {
    digest::hash(
        ctx,
        &(
            sample.geometry,
            sample.energy,
            sample.correlation,
            sample.diagnostics,
            sample.warnings,
            sample.source,
            sample.reference,
            sample.density_hash,
        ),
        "retained-optimization-primary/1",
    )
}

/// Integrity of our owned, generated trace, not authenticity of imported data.
pub(super) fn check_generated(ctx: &Ctx, input: &Input<'_>, value: &Outcome) -> Result<()> {
    let j = &value.journal;
    if j.request.primary_request_hash != input.spec.content_hash()?.to_hex()
        || j.request.hash != request(ctx, &j.request)?
        || j.evaluations.len() > j.request.settings.maximum_energy_gradient_evaluations()?
        || j.accepted != accepted(&value.optimization, &j.evaluations)?
        || j.hash != outcome(ctx, value)?
    {
        return Err(invalid(
            "retained optimization request/trajectory binding mismatch",
        ));
    }
    for row in j
        .evaluations
        .iter()
        .chain(std::iter::once(&value.final_state.trial))
    {
        super::super::validate_geometry(&input.mol, &row.geometry)?;
        if row.gradient.step.to_bits() != j.request.step.to_bits()
            || row.hash != trial_hash(ctx, row)?
        {
            return Err(invalid("retained optimization trial binding mismatch"));
        }
    }
    if value.final_state.trial != j.evaluations[*j.accepted.last().expect("checked initial")] {
        return Err(invalid(
            "retained optimization final state binding mismatch",
        ));
    }
    let f = &value.final_state;
    if primary(
        ctx,
        &Sample {
            geometry: &f.trial.geometry,
            energy: &f.trial.energy,
            correlation: f.correlation.as_ref(),
            diagnostics: &f.diagnostics,
            warnings: &f.warnings,
            source: &f.source,
            reference: &f.trial.reference,
            density_hash: &f.trial.density_hash,
        },
    )? != f.trial.primary_hash
    {
        return Err(invalid(
            "retained optimization final payload binding mismatch",
        ));
    }
    Ok(())
}

fn gradient_bits(gradient: &[[f64; 3]]) -> Vec<[u64; 3]> {
    gradient.iter().map(|g| g.map(f64::to_bits)).collect()
}

fn trial_hash(ctx: &Ctx, trial: &Trial) -> Result<String> {
    digest::hash(
        ctx,
        &(
            &trial.geometry,
            &trial.energy,
            gradient_bits(&trial.gradient.components),
            trial.gradient.step.to_bits(),
            &trial.primary_hash,
            &trial.stencil_hash,
            &trial.reference,
            &trial.density_hash,
        ),
        "retained-optimization-evaluation/1",
    )
}

/// Map every successful native evaluation: initial, rejected trials, accepted
/// trial. A zero-cycle run still has one evaluated (possibly constrained) start.
pub(super) fn accepted(optimized: &Optimized, evaluations: &[Trial]) -> Result<Vec<usize>> {
    if !optimized.energy.is_finite()
        || [optimized.max_force, optimized.rms_force]
            .iter()
            .any(|v| !v.is_finite() || *v < 0.0)
        || (optimized.converged
            && (!optimized.residual_energy.is_finite() || optimized.residual_energy < 0.0))
        || (!optimized.converged && !optimized.residual_energy.is_nan())
        || optimized.cycles.iter().any(|c| {
            !c.energy.is_finite()
                || !c.energy_change.is_finite()
                || [
                    c.max_force,
                    c.rms_force,
                    c.max_displacement,
                    c.rms_displacement,
                    c.trust_radius,
                ]
                .iter()
                .any(|v| !v.is_finite() || *v < 0.0)
        })
    {
        return Err(invalid(
            "retained optimizer returned invalid convergence diagnostics",
        ));
    }
    let Some(initial) = evaluations.first() else {
        return Err(invalid("retained optimizer returned no initial evaluation"));
    };
    let mut accepted = vec![0];
    let mut previous = initial;
    let mut index = 0usize;
    for cycle in &optimized.cycles {
        // The cycle's last evaluation is the accepted one; a rejected step
        // retried at the same geometry was not evaluated again.
        index = index
            .checked_add(cycle.evaluations)
            .ok_or_else(|| invalid("retained optimizer accepted-index overflow"))?;
        let next = evaluations.get(index).ok_or_else(|| {
            invalid("retained optimizer accepted index outside evaluation journal")
        })?;
        if cycle.energy.to_bits() != next.energy.total.to_bits()
            || cycle.energy_change.to_bits()
                != (next.energy.total - previous.energy.total).to_bits()
        {
            return Err(invalid(
                "retained optimizer cycle energy differs from native evaluation",
            ));
        }
        accepted.push(index);
        previous = next;
    }
    let geometry_bits = |m: &Molecule| {
        m.atoms
            .iter()
            .map(|a| {
                (
                    a.z,
                    [a.position.x, a.position.y, a.position.z].map(f64::to_bits),
                )
            })
            .collect::<Vec<_>>()
    };
    if index + 1 != evaluations.len()
        || previous.energy.total.to_bits() != optimized.energy.to_bits()
        || gradient_bits(&previous.gradient.components) != gradient_bits(&optimized.gradient)
        || previous.geometry.charge != optimized.molecule.charge
        || previous.geometry.multiplicity != optimized.molecule.multiplicity
        || geometry_bits(&previous.geometry) != geometry_bits(&optimized.molecule)
    {
        return Err(invalid(
            "retained optimizer final geometry/energy/gradient or evaluation count mismatch",
        ));
    }
    Ok(accepted)
}

pub(super) fn outcome(ctx: &Ctx, outcome: &Outcome) -> Result<String> {
    let journal = &outcome.journal;
    let mut chain = journal.request.hash.clone();
    for (index, row) in journal.evaluations.iter().enumerate() {
        chain = digest::hash(
            ctx,
            &(chain, index, &row.hash),
            "retained-optimization-evaluation-chain/1",
        )?;
    }
    let o = &outcome.optimization;
    let cycles: Vec<_> = o
        .cycles
        .iter()
        .map(|c| {
            (
                [
                    c.energy,
                    c.energy_change,
                    c.max_force,
                    c.rms_force,
                    c.max_displacement,
                    c.rms_displacement,
                    c.trust_radius,
                ]
                .map(f64::to_bits),
                c.rejected,
                c.hessian_updated,
            )
        })
        .collect();
    digest::hash(
        ctx,
        &(
            chain,
            &journal.accepted,
            o.converged,
            [o.max_force, o.rms_force, o.residual_energy].map(f64::to_bits),
            cycles,
            &outcome.final_state.trial.hash,
        ),
        "retained-cartesian-optimization/1",
    )
}
