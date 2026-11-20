//! Structural cache freshness, not a scientific recomputation certificate.
use super::{Prepared, algorithm, canonical, prepare, requested, reset_interval};
use qemicore_common::{
    ctx::Ctx,
    schema::{
        job::JobSpec,
        result::{CalcResult, Status},
    },
};
use qemicore_opt::{internal::optimizer, project::RigidModes};

pub(crate) fn is_current(ctx: &Ctx, spec: &JobSpec, result: &CalcResult) -> bool {
    if !requested(spec) {
        return result.opt.as_ref().is_none_or(|o| o.internal.is_none());
    }
    let Some(opt) = &result.opt else { return false };
    let Some(info) = &opt.internal else {
        return false;
    };
    let Ok(resolved) = crate::settings::resolve(spec) else {
        return false;
    };
    let Some(settings) = resolved.opt else {
        return false;
    };
    if ctx.check_cancelled().is_err()
        || result.status == Status::Fail
        || !result.diag.converged
        || !opt.converged
        || opt.sought != "minimum"
        || algorithm(spec).ok() != Some(info.algorithm.as_str())
        || canonical(spec).ok().flatten().as_ref() != Some(&info.bonds)
        || opt.cycles > settings.max_cycles
        || info.evaluations < opt.cycles.saturating_add(1)
        || info.evaluations
            > opt
                .cycles
                .saturating_mul(optimizer::MAX_BACKTRACKS)
                .saturating_add(1)
        || info.accepted_corrections > opt.cycles.saturating_mul(optimizer::MAX_FIT_CORRECTIONS)
        || !opt.initial_energy.is_finite()
        || !opt.energy_change.is_finite()
        || opt.energy_change > 0.
    {
        return false;
    }
    let Ok(start) = crate::settings::molecule_of(spec) else {
        return false;
    };
    let Ok(constraints) = qemicore_opt::Constraints::new(resolved.constraints.clone(), &start)
    else {
        return false;
    };
    let Ok(Prepared {
        coordinates: coords,
        fragment_completion: completion,
        mut linear_bends,
    }) = prepare(ctx, spec, &start)
    else {
        return false;
    };
    if info.fragment_completion != completion
        || opt.geometry.len() != start.len()
        || opt.symbols.len() != start.len()
    {
        return false;
    }
    let Some(mol) = initial_geometry(ctx, spec, &start, &coords, &constraints, info) else {
        return false;
    };
    let Some((coords, origin)) = final_chart(ctx, spec, &start, coords, &constraints, info, opt)
    else {
        return false;
    };
    let Some(mol) = final_geometry(mol, opt) else {
        return false;
    };
    let Ok(frame) = coords.linearize(ctx, &mol) else {
        return false;
    };
    if frame.rank() != info.rank || frame.missing_degrees() != 0 {
        return false;
    }
    if let Some(expected) = &mut linear_bends {
        expected.final_non_rigid = frame.non_rigid_degrees();
        expected.final_rotational_gauge = frame.rotational_gauge();
    }
    if info.linear_bends != linear_bends {
        return false;
    }
    drop(frame);
    let modes = if constraints.is_empty() && reset_interval(spec).is_none() {
        RigidModes::of(&mol)
    } else {
        let Ok(modes) = optimizer::constrained_modes(ctx, &origin, &coords, &constraints, &mol)
        else {
            return false;
        };
        modes
    };
    measures_match(spec, result, &mol, &resolved, &modes, &constraints)
}

fn final_chart(
    ctx: &Ctx,
    spec: &JobSpec,
    start: &qemicore_mol::Molecule,
    coords: qemicore_opt::internal::Coordinates,
    constraints: &qemicore_opt::Constraints,
    info: &qemicore_common::schema::result::InternalOptimizationInfo,
    opt: &qemicore_common::schema::result::OptimizationBlock,
) -> Option<(qemicore_opt::internal::Coordinates, qemicore_mol::Molecule)> {
    if reset_interval(spec).is_some() {
        super::reset::restore(ctx, spec, start, &coords, constraints, info, opt)
    } else {
        if info.chart_resets.is_some()
            || info.primitives != coords.primitives().len()
            || !coords
                .linearize(ctx, start)
                .is_ok_and(|f| f.rank() == info.rank)
        {
            return None;
        }
        Some((coords, start.clone()))
    }
}

fn final_geometry(
    mut mol: qemicore_mol::Molecule,
    opt: &qemicore_common::schema::result::OptimizationBlock,
) -> Option<qemicore_mol::Molecule> {
    for ((atom, position), symbol) in mol.atoms.iter_mut().zip(&opt.geometry).zip(&opt.symbols) {
        if atom.symbol().ok() != Some(symbol.as_str()) || position.iter().any(|v| !v.is_finite()) {
            return None;
        }
        if opt.cycles == 0
            && [atom.position.x, atom.position.y, atom.position.z].map(f64::to_bits)
                != position.map(f64::to_bits)
        {
            return None;
        }
        atom.position = qemicore_mol::Point::bohr(position[0], position[1], position[2]);
    }
    Some(mol)
}

fn initial_geometry(
    ctx: &Ctx,
    spec: &JobSpec,
    start: &qemicore_mol::Molecule,
    coords: &qemicore_opt::internal::Coordinates,
    constraints: &qemicore_opt::Constraints,
    info: &qemicore_common::schema::result::InternalOptimizationInfo,
) -> Option<qemicore_mol::Molecule> {
    if constraints.is_empty() {
        return info.constraints.is_none().then(|| start.clone());
    }
    let initial = optimizer::feasible_start(ctx, start, coords, constraints).ok()?;
    let expected = qemicore_common::schema::result::InternalConstraintInfo {
        algorithm: super::constraint_policy(spec).into(),
        rank: initial.rank,
        initial_corrections: initial.corrections,
    };
    (info.constraints.as_ref() == Some(&expected)).then_some(initial.molecule)
}

fn measures_match(
    spec: &JobSpec,
    result: &CalcResult,
    mol: &qemicore_mol::Molecule,
    resolved: &crate::settings::Resolved,
    modes: &RigidModes,
    constraints: &qemicore_opt::Constraints,
) -> bool {
    let opt = result.opt.as_ref().expect("checked optimization");
    if opt.constraints != crate::execute::constraint_infos(constraints, mol) {
        return false;
    }
    let settings = resolved.opt.expect("checked settings");
    let Some(gradient) = &result.gradient else {
        return false;
    };
    if gradient.components.len() != mol.len()
        || gradient.components.iter().flatten().any(|v| !v.is_finite())
    {
        return false;
    }
    let analytic = crate::settings::uses_analytic_gradient(spec);
    let method = if analytic {
        "analytic"
    } else {
        "finite-difference"
    };
    let step = (!analytic).then_some(
        resolved
            .step
            .unwrap_or(qemicore_scf::grad::numerical::DEFAULT_STEP),
    );
    if gradient.method != method
        || gradient.step != step
        || opt.verification.is_some() != resolved.verify
        || opt.verification.as_ref().is_some_and(|v| {
            v.expected != 0
                || v.step.to_bits()
                    != resolved
                        .hessian_step
                        .unwrap_or(qemicore_opt::hessian::DEFAULT_STEP)
                        .to_bits()
                || v.lowest_wavenumbers.iter().any(|x| !x.is_finite())
        })
    {
        return false;
    }
    let mut force: Vec<f64> = gradient.components.iter().flatten().copied().collect();
    modes.purge(&mut force);
    let max = force.iter().fold(0.0_f64, |a, b| a.max(b.abs()));
    let rms = (force.iter().map(|x| x * x).sum::<f64>() / force.len() as f64).sqrt();
    let finite_bounded = |v: f64, bound: f64| v.is_finite() && v >= 0. && v <= bound;
    max.to_bits() == opt.max_force.to_bits()
        && rms.to_bits() == opt.rms_force.to_bits()
        && finite_bounded(opt.max_force, settings.max_force)
        && finite_bounded(opt.rms_force, settings.rms_force)
        && finite_bounded(opt.max_displacement, settings.max_displacement)
        && finite_bounded(opt.rms_displacement, settings.rms_displacement)
}
