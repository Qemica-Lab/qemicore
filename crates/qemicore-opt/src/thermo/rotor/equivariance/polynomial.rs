use super::{
    Action, Ctx, MAX_CUTOFF, MAX_HARMONICS, Model, ModelCheck, ModelEvidence, Result, Settings,
    finite, invalid, unreachable, variable,
};

pub(super) fn validate(model: Model<'_>) -> Result<()> {
    // The largest supported cutoff with divisor one is only used to reuse the
    // full polynomial-domain validation; no spectrum or quadrature is inferred.
    super::super::validate_model(model.inertia.mean, model.potential, MAX_CUTOFF, 1)?;
    if model.inertia.coefficients.len() > MAX_HARMONICS {
        return Err(invalid("at most 64 inertia harmonics"));
    }
    let mut radius = 0.;
    for &[a, b] in model.inertia.coefficients {
        if !a.is_finite() || !b.is_finite() {
            return Err(invalid("nonfinite inertia coefficient"));
        }
        radius = finite(radius + a.hypot(b))?;
    }
    let lower = finite(model.inertia.mean - radius)?;
    let upper = finite(model.inertia.mean + radius)?;
    if lower <= 0. || lower / upper <= variable::MIN_ENVELOPE_RATIO {
        return Err(invalid(
            "inertia positivity/conditioning envelope is unresolved",
        ));
    }
    Ok(())
}

pub(super) fn run(
    ctx: &Ctx,
    models: &[ModelEvidence],
    actions: &[Action],
    s: Settings,
) -> Result<(Vec<ModelCheck>, u64)> {
    let mut comparisons = 0;
    let mut checks = Vec::with_capacity(actions.len());
    for (operation, action) in actions.iter().enumerate() {
        ctx.check_cancelled()?;
        let mut potential_errors_hartree = Vec::with_capacity(models.len());
        let mut relative_inertia_errors = Vec::with_capacity(models.len());
        let mut total_potential_error_hartree = 0.;
        for (i, source) in models.iter().enumerate() {
            ctx.check_cancelled()?;
            if comparisons == s.max_model_comparisons {
                return Err(unreachable(
                    "complete model-correspondence audit within ceiling",
                    format!("{comparisons} coordinate comparisons; no partial proof"),
                ));
            }
            comparisons += 1;
            let target = &models[action.axis_map[i]];
            let phase = action.phases_radians[i];
            // Each source contributes once to the full sum, and each target is
            // reached once. Constants cancel before arithmetic, even if the
            // individual coordinate energy origins differ by huge amounts.
            let potential = difference(
                &source.potential_coefficients_hartree,
                &target.potential_coefficients_hartree,
                phase,
            )?;
            let inertia = finite(
                (source.inertia_mean_au - target.inertia_mean_au).abs()
                    + difference(
                        &source.inertia_coefficients_au,
                        &target.inertia_coefficients_au,
                        phase,
                    )?,
            )?;
            total_potential_error_hartree = finite(total_potential_error_hartree + potential)?;
            potential_errors_hartree.push(potential);
            relative_inertia_errors.push(finite(inertia / target.inertia_mean_au)?);
        }
        let accepted = total_potential_error_hartree <= s.potential_tolerance_hartree
            && relative_inertia_errors
                .iter()
                .all(|&e| e <= s.relative_inertia_tolerance);
        checks.push(ModelCheck {
            potential_errors_hartree,
            total_potential_error_hartree,
            relative_inertia_errors,
            accepted,
        });
        ctx.progress(
            Some(operation as u64),
            Some(total_potential_error_hartree),
            None,
        );
    }
    ctx.check_cancelled()?;
    Ok((checks, comparisons))
}

fn difference(source: &[[f64; 2]], target: &[[f64; 2]], phase: f64) -> Result<f64> {
    let mut envelope = 0.;
    for k in 0..source.len().max(target.len()) {
        let [a, b] = source.get(k).copied().unwrap_or([0.; 2]);
        let [c, d] = target.get(k).copied().unwrap_or([0.; 2]);
        let (sin, cos) = ((k + 1) as f64 * phase).sin_cos();
        let da = finite(a * cos + b * sin - c)?;
        let db = finite(b * cos - a * sin - d)?;
        envelope = finite(envelope + da.hypot(db))?;
    }
    Ok(envelope)
}
