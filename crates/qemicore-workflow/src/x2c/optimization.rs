//! Complete native analytic-gradient X2C Cartesian trajectories and replay.
mod controls;
mod journal;
mod verification;
use super::{Input, invalid};
pub(super) use controls::{canonical, validate, validate_molecule};
use qemicore_common::{
    QError, Result,
    ctx::Ctx,
    schema::{
        job::JobSpec,
        result::{CalcResult, Status},
    },
};
use qemicore_mol::Molecule;
use std::{cell::RefCell, time::Instant};

pub(crate) const CONVENTION: &str = "native-sf-x2c-1e-cartesian-optimization/1";
const OMISSION: &str = "X2C Cartesian optimization assumes a smooth stationary branch, fixed contractions/nuclear radii and full overlap rank; KS retains fixed auxiliary-density functional/grid controls. Constrained stationarity and the BFGS residual do not certify a minimum, electronic stability, branch continuity or physical geometry/force accuracy.";

pub(crate) fn requested(spec: &JobSpec) -> bool {
    super::requested(spec) && spec.task.prop.eq_ignore_ascii_case("optimize")
}

pub(super) fn verification_requested(spec: &JobSpec) -> bool {
    requested(spec)
        && spec
            .engine
            .opt
            .as_ref()
            .is_some_and(|o| o.verify == Some(true))
}

pub(crate) fn payload(spec: &JobSpec) -> Result<u64> {
    let maximum = controls::settings(spec)?.maximum_energy_gradient_evaluations()?;
    // 32 atoms: two Cartesian arrays plus full float spellings, hash, cycle,
    // keys and structure; base covers final diagnostics, controls and reports.
    let bytes = (4 << 20)
        + maximum as u64 * 8192
        + u64::from(verification_requested(spec)) * super::frequencies::PAYLOAD_BYTES;
    if bytes > 64 << 20 {
        return Err(invalid("engine.opt", "complete trajectory exceeds 64 MiB"));
    }
    Ok(bytes)
}

pub(super) fn extra_bytes(spec: &JobSpec) -> Result<u64> {
    if !requested(spec) {
        return Ok(0);
    }
    // 64x bounded decode plus 8x history/output; independent exact audit buffers.
    // Additional storage covers the original input, optimizer and trial setup.
    Ok(payload(spec)? * 72 + crate::store::audit::REPLAY_WORKSPACE_BYTES + (16 << 20))
}

pub(crate) fn with_result(
    ctx: &Ctx,
    spec: &JobSpec,
    consume: impl FnOnce(&Ctx, &JobSpec, CalcResult) -> Result<CalcResult>,
) -> Result<CalcResult> {
    let canonical = super::canonical(spec)?;
    let started = Instant::now();
    let mut failed = CalcResult::failed(
        crate::run_info(ctx, &canonical.content_hash()?.short(), 0.),
        String::new(),
        invalid("execution", "X2C optimization not completed"),
    );
    failed.run.engine = "native-md/x2c-1e".into();
    failed.run.intent.clone_from(&spec.task.intent);
    failed.run.experiment.clone_from(&spec.task.experiment);
    failed.plan = super::info(&canonical);
    let calculation = (|| -> Result<CalcResult> {
        ctx.check_cancelled()?;
        let plan = super::plan(ctx, &canonical)?;
        failed.formula.clone_from(&plan.formula);
        let work = ctx.reserve_memory(plan.memory.required_bytes)?;
        let mut result = {
            let mut input = super::load(&work, &canonical)?;
            input.identity.frequencies = plan.x2c.and_then(|x| x.frequencies);
            run(&work, &canonical, &input)?
        };
        result.run = failed.run.clone();
        result.run.wall_seconds = started.elapsed().as_secs_f64();
        result.plan = failed.plan.clone();
        work.child("x2c/optimization-publish")
            .progress(None, None, None);
        work.check_cancelled()?;
        if result.status == Status::Fail {
            return Ok(result);
        }
        consume(&work, &canonical, result)
    })();
    match calculation {
        Ok(result) => Ok(result),
        Err(error) => {
            failed.error = Some(error);
            failed.run.wall_seconds = started.elapsed().as_secs_f64();
            Ok(failed)
        }
    }
}

fn evaluate(ctx: &Ctx, spec: &JobSpec, mol: &Molecule, bytes: u64) -> Result<CalcResult> {
    ctx.check_cancelled()?;
    let work = ctx.reserve_memory(bytes)?;
    let mut result = super::execute_at(&work, spec, Some(mol))?;
    if let Some(error) = result.error.take() {
        return Err(error);
    }
    if result.status == Status::Fail || !result.diag.converged {
        return Err(inconsistent());
    }
    ctx.check_cancelled()?;
    Ok(result)
}

fn run(ctx: &Ctx, spec: &JobSpec, input: &Input<'_>) -> Result<CalcResult> {
    let stage = ctx.stage("x2c/optimization");
    ctx.check_cancelled()?;
    let settings = controls::settings(spec)?;
    let maximum = settings.maximum_energy_gradient_evaluations()?;
    let constraints =
        qemicore_opt::Constraints::new(crate::settings::resolve_constraints(spec)?, &input.mol)?;
    let point_bytes = super::required_memory(input) + super::WORKFLOW_BYTES;
    let mut point = spec.clone();
    point.task.prop = "gradient".into();
    point.engine.opt = None;
    point.engine.hessian_response = None;
    point.engine.thermo = None;
    let evaluations = RefCell::new(Vec::with_capacity(maximum));
    let optimized =
        qemicore_opt::run_constrained(ctx, &input.mol, settings, &constraints, |trial, mol| {
            if evaluations.borrow().len() >= maximum {
                return Err(inconsistent());
            }
            let result = evaluate(trial, &point, mol, point_bytes)?;
            let row = journal::evaluation(mol, &result)?;
            let value = (row.energy, row.gradient.clone());
            evaluations.borrow_mut().push(row);
            trial
                .child("x2c/optimization-trial")
                .progress(None, None, None);
            trial.check_cancelled()?;
            Ok(value)
        })?;
    ctx.child("x2c/optimization-final")
        .progress(None, None, None);
    ctx.check_cancelled()?;
    let mut result = evaluate(ctx, &point, &optimized.molecule, point_bytes)?;
    let final_evaluation = journal::evaluation(&optimized.molecule, &result)?;
    journal::attach(
        spec,
        input,
        &optimized,
        &constraints,
        evaluations.into_inner(),
        final_evaluation,
        &mut result,
    )?;
    if optimized.converged && verification_requested(spec) {
        verification::attach(ctx, spec, &optimized.molecule, &mut result)?;
    }
    result.unc.omitted.push(OMISSION.into());
    drop(stage);
    ctx.check_cancelled()?;
    Ok(result)
}

fn inconsistent() -> QError {
    QError::Numeric {
        operation: "x2c/optimization".into(),
        message:
            "native trajectory or independent final energy/gradient/diagnostic identity changed"
                .into(),
    }
}
