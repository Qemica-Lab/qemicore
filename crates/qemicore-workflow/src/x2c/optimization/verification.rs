//! Full-space final-geometry harmonic character, not constrained curvature.
use super::{CalcResult, Ctx, JobSpec, Molecule, Result, controls, inconsistent};
use crate::x2c::frequencies;
use qemicore_common::{
    error::{Severity, Warning},
    schema::x2c::optimization::Verification,
};

pub(super) fn attach(
    ctx: &Ctx,
    spec: &JobSpec,
    mol: &Molecule,
    result: &mut CalcResult,
) -> Result<()> {
    let stage = ctx.stage("x2c/optimization-verify");
    ctx.check_cancelled()?;
    let mut point = spec.clone();
    point.task.prop = "frequencies".into();
    point.engine.opt = None;
    let mut input = crate::x2c::load_at(ctx, &point, Some(mol))?;
    let plan = frequencies::plan(ctx, &point, &input)?.ok_or_else(inconsistent)?;
    input.identity.frequencies = Some(plan.clone());
    let mut checked =
        CalcResult::failed(result.run.clone(), result.formula.clone(), inconsistent());
    {
        let work = ctx.reserve_memory(plan.native_required_bytes)?;
        frequencies::run(&work, &point, &input, &mut checked)?;
    }
    let frequencies = checked
        .x2c
        .and_then(|x| x.frequencies)
        .ok_or_else(inconsistent)?;
    let h = &frequencies.harmonic;
    let settings = controls::settings(spec)?;
    let optimization = result
        .x2c
        .as_mut()
        .and_then(|x| x.optimization.as_mut())
        .ok_or_else(inconsistent)?;
    let final_state = &optimization.final_evaluation;
    if final_state.gradient.len() != h.gradient_hartree_per_bohr.len() {
        return Err(inconsistent());
    }
    let energy_difference = (h.reference_energy_hartree - final_state.energy).abs();
    let gradient_difference = final_state
        .gradient
        .iter()
        .flatten()
        .zip(h.gradient_hartree_per_bohr.iter().flatten())
        .map(|(a, b)| (a - b).abs())
        .fold(0., f64::max);
    let reference_consistent = energy_difference <= 1e-7 && gradient_difference <= 2e-8;
    let (max_force, rms_force) = forces(&h.gradient_hartree_per_bohr);
    let (final_max, final_rms) = forces(&final_state.gradient);
    let stationary = max_force <= settings.max_force
        && rms_force <= settings.rms_force
        && final_max <= settings.max_force
        && final_rms <= settings.rms_force;
    let positive_vibrational_curvature = h.wavenumbers.iter().all(|w| w.is_finite() && *w > 0.);
    let verified = stationary && positive_vibrational_curvature && reference_consistent;
    let verification = Verification {
        convention: "native-sf-x2c-1e-full-space-harmonic-verification/1".into(),
        geometry: final_state.geometry.clone(),
        plan,
        frequencies,
        energy_difference,
        gradient_difference,
        reference_consistent,
        max_force,
        rms_force,
        stationary,
        positive_vibrational_curvature,
    };
    // Observers may cancel on the final stage leave. Never attach partial evidence.
    drop(input);
    drop(stage);
    ctx.check_cancelled()?;
    optimization.minimum_verified = verified;
    optimization.verification = Some(verification);
    if !verified {
        result.warnings.push(Warning {
            code: "X2C_OPT_CHARACTER".into(),
            severity: Severity::Warning,
            stage: "x2c/optimization-verify".into(),
            message: format!("Full-space harmonic minimum check not satisfied: stationary={stationary}, strictly positive non-rigid curvature={positive_vibrational_curvature}, reference agreement={reference_consistent}. Constrained stationarity does not imply full-space stationarity; no constrained Lagrangian curvature was evaluated."),
        });
    }
    result.unc.omitted.push(frequencies::OMISSION.into());
    result.unc.omitted.push("X2C optimization verification tests both final and independent unscreened gradients against the optimizer's full Cartesian max/RMS force thresholds, reference agreement (1e-7 Ha energy, 2e-8 Ha/Bohr gradient), and strictly positive rigid-projected vibrational curvatures. Zero modes are inconclusive. This is a model-local harmonic compatibility check, not constrained-surface curvature, finite-grid rotational invariance, branch continuity, electronic stability or a physical minimum certificate.".into());
    Ok(())
}

fn forces(gradient: &[[f64; 3]]) -> (f64, f64) {
    let max = gradient
        .iter()
        .flatten()
        .map(|g| g.abs())
        .fold(0., f64::max);
    let rms = (gradient.iter().flatten().map(|g| g * g).sum::<f64>() / (3 * gradient.len()) as f64)
        .sqrt();
    (max, rms)
}
