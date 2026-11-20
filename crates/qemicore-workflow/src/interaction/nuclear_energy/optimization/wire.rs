//! Owned generated-result conversion. Imported cache authenticity is separate.
use super::super::stencil;
use super::{Ctx, Molecule, Outcome, Result, Settings, exports, invalid, whole};
use crate::interaction::resource::digest;
use qemicore_common::{
    QError,
    schema::{
        interaction_nuclear::Geometry,
        interaction_optimization as wire,
        result::{CalcResult, OptimizationBlock, Status},
    },
};

#[cfg(test)]
mod tests;

pub(super) const CONVENTION: &str = "retained-cartesian-optimization-wire/1";
const LIMITS: &str = "Complete native retained-interaction Cartesian trajectory, including rejected trials. Central differences of complete energies; provider rank/roots are selected independently at each geometry. No analytic-force, branch-continuity, minimum-character, physical-accuracy or rigorous residual-energy certificate. Binding hashes do not establish imported cache authenticity; complete native trajectory and final-state replay is required.";

/// Shared scientific limitations for public planning and result provenance.
pub(super) fn limitations() -> &'static str {
    LIMITS
}

/// Additional wire/result storage while native trajectory and final owners live.
pub(super) fn bytes(settings: Settings) -> Result<u64> {
    exports::add(
        2 << 20,
        (settings.maximum_energy_gradient_evaluations()? as u64)
            .checked_mul(64 << 10)
            .ok_or_else(|| invalid("optimization wire size overflow"))?,
    )
}

pub(super) fn consume<T>(
    ctx: &Ctx,
    owned: whole::Owned,
    consume: impl FnOnce(Box<CalcResult>, exports::Owned) -> Result<T>,
) -> Result<T> {
    owned.consume_with_context(ctx, |work, outcome, result, outputs| {
        let _wire = work.reserve_memory(bytes(outcome.journal.request.settings)?)?;
        // On attachment/cancellation failure, drop the augmented result before
        // releasing its extra wire storage; native owners remain held outside.
        let mut result = result;
        attach(work, &outcome, &mut result, outputs.hash(work)?)?;
        work.check_cancelled()?;
        consume(result, outputs)
    })
}

fn geometry(mol: &Molecule) -> Geometry {
    Geometry {
        atomic_numbers: mol.atoms.iter().map(|a| a.z).collect(),
        positions_bohr: mol
            .atoms
            .iter()
            .map(|a| [a.position.x, a.position.y, a.position.z])
            .collect(),
        charge: mol.charge,
        multiplicity: mol.multiplicity,
    }
}

fn request(r: &super::Request) -> wire::Request {
    let s = r.settings;
    wire::Request {
        primary_request_hash: r.primary_request_hash.clone(),
        start: geometry(&r.start),
        step_bohr: r.step,
        controls: wire::Controls {
            max_cycles: s.max_cycles,
            max_force: s.max_force,
            rms_force: s.rms_force,
            max_displacement: s.max_displacement,
            rms_displacement: s.rms_displacement,
            trust_radius: s.trust_radius,
            max_trust: s.max_trust,
        },
        constraints: r
            .constraints
            .iter()
            .map(|c| match *c {
                super::Constraint::Bond { atoms, target } => wire::Constraint::Bond {
                    atoms,
                    target_bohr: target,
                },
                super::Constraint::Angle { atoms, target } => wire::Constraint::Angle {
                    atoms,
                    target_radians: target,
                },
                super::Constraint::Dihedral { atoms, target } => wire::Constraint::Dihedral {
                    atoms,
                    target_radians: target,
                },
            })
            .collect(),
        native_hash: r.hash.clone(),
    }
}

fn journal(
    ctx: &Ctx,
    value: &Outcome,
    result: &CalcResult,
    artifacts_hash: String,
) -> Result<wire::Journal> {
    let mut evaluations = Vec::with_capacity(value.journal.evaluations.len());
    for row in &value.journal.evaluations {
        ctx.check_cancelled()?;
        evaluations.push(wire::Evaluation {
            geometry: geometry(&row.geometry),
            energy: row.energy.clone(),
            gradient: row.gradient.components.clone(),
            primary_hash: row.primary_hash.clone(),
            stencil_hash: row.stencil_hash.clone(),
            reference: row.reference.clone(),
            density_hash: row.density_hash.clone(),
            native_hash: row.hash.clone(),
        });
    }
    let cycles = value
        .optimization
        .cycles
        .iter()
        .zip(value.journal.accepted.iter().skip(1))
        .map(|(c, &accepted)| wire::Cycle {
            accepted,
            energy: c.energy,
            energy_change: c.energy_change,
            max_force: c.max_force,
            rms_force: c.rms_force,
            max_displacement: c.max_displacement,
            rms_displacement: c.rms_displacement,
            trust_radius: c.trust_radius,
            rejected: c.rejected,
            hessian_updated: c.hessian_updated,
        })
        .collect();
    Ok(wire::Journal {
        convention: CONVENTION.into(),
        request: request(&value.journal.request),
        evaluations,
        cycles,
        native_hash: value.journal.hash.clone(),
        final_evaluation_hash: value.final_state.trial.hash.clone(),
        residual_energy: value
            .optimization
            .converged
            .then_some(value.optimization.residual_energy),
        final_payload_hash: final_payload_hash(ctx, result)?,
        artifacts_hash,
        report_hash: String::new(),
        limitations: LIMITS.into(),
    })
}

fn attach(
    ctx: &Ctx,
    value: &Outcome,
    result: &mut CalcResult,
    artifacts_hash: String,
) -> Result<()> {
    if result.opt.is_some() {
        return Err(invalid("optimization wire may be attached only once"));
    }
    let o = &value.optimization;
    let last = o.cycles.last();
    let constraints = qemicore_opt::Constraints::new(
        value.journal.request.constraints.clone(),
        &value.journal.request.start,
    )?;
    let mut block = OptimizationBlock {
        retained: None,
        internal: None,
        sought: "minimum".into(),
        converged: o.converged,
        constraints: crate::execute::constraint_infos(&constraints, &o.molecule),
        verification: None,
        cycles: o.cycles.len(),
        symbols: o
            .molecule
            .atoms
            .iter()
            .map(|a| a.symbol().map(str::to_owned))
            .collect::<Result<_>>()?,
        geometry: geometry(&o.molecule).positions_bohr,
        max_force: o.max_force,
        rms_force: o.rms_force,
        max_displacement: last.map_or(0., |c| c.max_displacement),
        rms_displacement: last.map_or(0., |c| c.rms_displacement),
        energy_change: last.map_or(0., |c| c.energy_change),
        initial_energy: value.journal.evaluations[0].energy.total,
        trajectory: crate::execute::optimization_trajectory(
            o,
            value.journal.evaluations[0].energy.total,
        ),
    };
    if !o.converged {
        result.status = Status::Fail;
        result.error = Some(QError::OptNoConvergence {
            cycles: u32::try_from(o.cycles.len())
                .map_err(|_| invalid("optimization cycle count overflow"))?,
            max_force: o.max_force,
            force_threshold: value.journal.request.settings.max_force,
            max_displacement: block.max_displacement,
            displacement_threshold: value.journal.request.settings.max_displacement,
        });
    }
    block.retained = Some(Box::new(journal(ctx, value, result, artifacts_hash)?));
    let hash = report_hash(ctx, &block)?;
    block.retained.as_mut().expect("attached").report_hash = hash;
    result.opt = Some(block);
    ctx.check_cancelled()?;
    Ok(())
}

/// Existing native stencil binds full primary data and every displacement.
/// Hash properties separately so large valid journals need not be serialized
/// into a single small JSON digest. No invocation timing/cache flag is bound.
pub(super) fn final_payload_hash(ctx: &Ctx, result: &CalcResult) -> Result<String> {
    let gradient = result
        .gradient
        .as_ref()
        .filter(|g| g.retained.is_some())
        .ok_or_else(|| invalid("missing final native gradient binding"))?;
    digest::hash(
        ctx,
        &(
            &result.run.id,
            stencil::wire::primary_payload_hash(ctx, result)?,
            stencil::wire::report_hash(ctx, gradient)?,
            digest::hash(
                ctx,
                &result.props,
                "retained-optimization-final-properties/1",
            )?,
            &result.status,
            &result.error,
            &result.unc,
        ),
        "retained-optimization-final-payload/1",
    )
}

/// Bounded generated-wire binding, NOT an imported-data/native-replay validator.
/// Chain row hashes instead of duplicating or serializing a whole large trace.
pub(super) fn report_hash(ctx: &Ctx, block: &OptimizationBlock) -> Result<String> {
    let j = block
        .retained
        .as_ref()
        .ok_or_else(|| invalid("missing retained optimization wire"))?;
    let s = &j.request.controls;
    let settings = Settings {
        max_cycles: s.max_cycles,
        max_force: s.max_force,
        rms_force: s.rms_force,
        max_displacement: s.max_displacement,
        rms_displacement: s.rms_displacement,
        trust_radius: s.trust_radius,
        max_trust: s.max_trust,
    };
    if j.convention != CONVENTION
        || j.limitations != LIMITS
        || s.max_cycles > super::MAX_CYCLES
        || j.evaluations.is_empty()
        || j.evaluations.len() > settings.maximum_energy_gradient_evaluations()?
        || j.cycles.len() > s.max_cycles
        || j.request.start.atomic_numbers.len() > super::MAX_ATOMS
        || j.request.constraints.len() > 3 * super::MAX_ATOMS
    {
        return Err(invalid(
            "retained optimization wire exceeds generated domain",
        ));
    }
    let mut chain = digest::hash(ctx, &j.request, CONVENTION)?;
    for row in &j.evaluations {
        if row.geometry.atomic_numbers.len() > super::MAX_ATOMS
            || row.geometry.positions_bohr.len() > super::MAX_ATOMS
            || row.gradient.len() > super::MAX_ATOMS
        {
            return Err(invalid(
                "retained optimization evaluation shape exceeds domain",
            ));
        }
        chain = digest::hash(
            ctx,
            &(chain, row),
            "retained-optimization-wire-evaluation/1",
        )?;
    }
    digest::hash(
        ctx,
        &(
            chain,
            &j.cycles,
            &j.native_hash,
            &j.final_evaluation_hash,
            j.residual_energy,
            &j.final_payload_hash,
            &j.artifacts_hash,
            &j.limitations,
            (
                &block.sought,
                block.converged,
                &block.constraints,
                &block.verification,
                &block.internal,
                block.cycles,
                &block.symbols,
                &block.geometry,
                block.max_force,
                block.rms_force,
                block.max_displacement,
                block.rms_displacement,
                block.energy_change,
                block.initial_energy,
            ),
        ),
        CONVENTION,
    )
}
