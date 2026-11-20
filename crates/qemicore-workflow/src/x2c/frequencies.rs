//! One-reference analytic X2C harmonic jobs and admitted publication/replay.
mod admission;
pub(crate) mod infrared;
mod reference;
mod report;
pub(crate) mod thermo;
use super::{Input, invalid};
pub(super) use admission::plan;
use qemicore_common::{
    Result,
    ctx::Ctx,
    error::{Severity, Warning},
    schema::{
        job::JobSpec,
        result::{CalcResult, Status},
    },
};
use std::time::Instant;

pub(crate) const PAYLOAD_BYTES: u64 = 1 << 20;
pub(crate) const OMISSION: &str = "X2C harmonic modes use one unscreened analytic Hessian with fixed contractions, nuclear charge radii, occupations and KS grid/cutoff branches. Physical masses do not set charge radii. Raw metric, energy and response defects do not bound frequency errors. Spin-orbit, two-electron/density-XC picture change, correlation, basis errors, anharmonicity, root continuity, electronic stability and physical frequency accuracy are not certified. Finite KS quadrature need not preserve continuous rotation. No IR/Raman, thermochemistry or minimum certificate is implied.";

pub(crate) fn requested(spec: &JobSpec) -> bool {
    super::requested(spec) && spec.task.prop.eq_ignore_ascii_case("frequencies")
}

pub(super) fn needed(spec: &JobSpec) -> bool {
    requested(spec) || super::optimization::verification_requested(spec)
}

pub(super) fn extra_bytes(spec: &JobSpec) -> u64 {
    if requested(spec) {
        // 8x bounded output and 64x decoded cache, plus independent audit buffers.
        PAYLOAD_BYTES * 72 + crate::store::audit::REPLAY_WORKSPACE_BYTES
    } else {
        0
    }
}

pub(super) fn validate(spec: &JobSpec) -> Result<()> {
    if spec
        .engine
        .ir_response
        .as_ref()
        .is_some_and(|s| !requested(spec) || !s.eq_ignore_ascii_case("analytic"))
    {
        return Err(invalid(
            "engine.ir_response",
            "X2C accepts analytic IR only on harmonic frequency jobs",
        ));
    }
    if !needed(spec) {
        return Ok(());
    }
    if spec
        .engine
        .hessian_response
        .as_ref()
        .is_some_and(|s| !s.eq_ignore_ascii_case("analytic"))
        || spec.task.charges.is_some()
        || spec.task.bader.is_some()
        || spec.task.bader_convergence.is_some()
    {
        return Err(invalid(
            "frequencies",
            "requires an analytic Hessian without population analysis; no numerical or spin-family fallback",
        ));
    }
    if let Some(t) = &spec.engine.thermo {
        if t.masses_u.as_ref().is_some_and(|m| {
            m.is_empty()
                || m.len() > 32
                || m.iter()
                    .any(|x| !x.is_finite() || !(1e-6..=1e6).contains(x))
        }) {
            return Err(invalid(
                "engine.thermo.masses_u",
                "requires one finite 1e-6..=1e6 u mass per atom, at most 32",
            ));
        }
        // Conditions on a frequency job, masses alone under verification;
        // named isotopes and rotor controls on neither.
        thermo::validate(&thermo::X2C, spec)?;
    }
    Ok(())
}

pub(super) fn canonical(spec: &mut JobSpec) -> Result<()> {
    if infrared::requested(spec) {
        spec.engine.ir_response = Some("analytic".into());
    }
    if needed(spec) {
        spec.engine.hessian_response = Some("analytic".into());
        if let Some(conditions) = thermo::canonical(spec)? {
            spec.engine.thermo = Some(conditions);
        } else if spec
            .engine
            .thermo
            .as_ref()
            .is_some_and(|t| t.masses_u.is_none())
        {
            spec.engine.thermo = None;
        }
    }
    Ok(())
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
        invalid("frequencies", "not completed"),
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
        let _output = work.reserve_memory(PAYLOAD_BYTES * 8)?;
        let mut result = failed.clone();
        {
            let mut input = super::load(&work, &canonical)?;
            input.identity.frequencies = plan.x2c.and_then(|x| x.frequencies);
            run(&work, &canonical, &input, &mut result)?;
        }
        result.run.wall_seconds = started.elapsed().as_secs_f64();
        work.child("x2c/frequencies-publish")
            .progress(None, None, None);
        work.check_cancelled()?;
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

pub(super) fn run(
    ctx: &Ctx,
    spec: &JobSpec,
    input: &Input<'_>,
    result: &mut CalcResult,
) -> Result<()> {
    let stage = ctx.stage("x2c/frequencies");
    ctx.check_cancelled()?;
    let reference = reference::Reference::new(ctx, spec, input)?;
    let owned = reference.hessian(ctx)?;
    let hessian = owned.view();
    let plan = input.identity.frequencies.as_ref().expect("frequency plan");
    let modes =
        qemicore_opt::vibrations::run_with_masses(ctx, &input.mol, hessian.matrix, &plan.masses_u)?;
    reference.record(input, result)?;
    let mut block = report::block(spec, input, result, &hessian, &modes)?;
    if infrared::requested(spec) {
        infrared::run(ctx, input, &reference, &modes, &mut block)?;
    }
    // Held back until the result is published: a refusal keeps the frequencies.
    let mut thermal_warnings = Vec::new();
    if let Some(admitted) = &plan.thermochemistry {
        block.thermochemistry = thermo::run(
            &thermo::X2C,
            ctx,
            spec,
            &input.mol,
            &plan.masses_u,
            admitted,
            &modes.wavenumbers,
            &mut thermal_warnings,
        )?;
    }
    let thermal = block.thermochemistry.is_some();
    let max_force = hessian
        .gradient
        .iter()
        .flatten()
        .map(|x| x.abs())
        .fold(0., f64::max);
    drop(stage);
    ctx.check_cancelled()?;
    result.x2c.as_mut().expect("reference recorded").frequencies = Some(block);
    crate::execute::frequency_stationarity_warning(max_force, &mut result.warnings);
    result.warnings.append(&mut thermal_warnings);
    // What the closing sentence disclaims shrinks by exactly what was supplied.
    let harmonic_omission = OMISSION.replace(
        "No IR/Raman, thermochemistry or minimum certificate is implied.",
        match (infrared::requested(spec), thermal) {
            (false, false) => "No IR/Raman, thermochemistry or minimum certificate is implied.",
            (true, false) => "Raman, thermochemistry and a minimum certificate are not supplied.",
            (false, true) => "No IR/Raman or minimum certificate is implied.",
            (true, true) => "Raman and a minimum certificate are not supplied.",
        },
    );
    let mut omissions = vec![
        (super::WARNING, super::omission(spec)),
        (
            "X2C_FREQUENCY_ACCURACY_UNVALIDATED",
            harmonic_omission.as_str(),
        ),
    ];
    if infrared::requested(spec) {
        omissions.push(("X2C_IR_ACCURACY_UNVALIDATED", infrared::OMISSION));
    }
    if thermal {
        omissions.push((thermo::X2C.warning, thermo::X2C.omission));
    }
    for (code, omission) in omissions {
        if !result.unc.omitted.iter().any(|s| s == omission) {
            result.unc.omitted.push(omission.into());
        }
        result.warnings.push(Warning {
            code: code.into(),
            severity: Severity::Warning,
            stage: "x2c_frequencies".into(),
            message: omission.into(),
        });
    }
    result.diag.converged = true;
    result.status = Status::Warn;
    result.error = None;
    Ok(())
}
