use super::{
    Ctx, JobSpec, METHOD, MODEL_NOTE, Result, build, conditions, invalid, refinement, request,
    rotor,
};
use qemicore_common::schema::result::{CalcResult, Status};

pub(crate) fn is_current(ctx: &Ctx, spec: &JobSpec, result: &CalcResult) -> Result<bool> {
    if !super::scans::is_current(ctx, spec, result)? {
        return Ok(false);
    }
    if super::scans::request(spec).is_some() {
        return Ok(true);
    }
    let stored = result.thermo.as_ref();
    let Some(models) = request(spec) else {
        return Ok(stored.is_none_or(|t| t.rotors.is_none()));
    };
    ctx.check_cancelled()?;
    let Some(stored) = stored else {
        return Ok(false);
    };
    let Some(rotors) = &stored.rotors else {
        return Ok(false);
    };
    if result.status == Status::Fail
        || rotors.method != METHOD
        || rotors.model_note != MODEL_NOTE
        || rotors.records.len() != models.len()
        || rotors.records.iter().any(|r| {
            r.history.len() > refinement::MAX_STEPS
                || r.levels_relative_to_offset_hartree.len() > 257
                || r.model.coefficients_hartree.len() > rotor::MAX_HARMONICS
                || r.model.cutoffs.len() > refinement::MAX_STEPS
                || r.status != "observed-convergence"
        })
    {
        return Ok(false);
    }
    let waves = match (&result.freq, &result.freq_analytic) {
        (Some(f), None) if !crate::frequency_response::requested(spec) => &f.wavenumbers,
        (None, Some(f)) if crate::frequency_response::requested(spec) => &f.wavenumbers,
        _ => return Ok(false),
    };
    let mol = crate::settings::molecule_of(spec)?;
    if waves.len() > 3 * mol.len()
        || stored.low_frequencies.len() > waves.len()
        || stored
            .masses_u
            .as_ref()
            .is_some_and(|m| m.len() != mol.len())
        || !crate::isotopes::is_current(ctx, spec, result)?
    {
        return Ok(false);
    }
    let mut warnings = Vec::new();
    match build(ctx, spec, &mol, waves, conditions(spec)?, &mut warnings) {
        Ok(mut expected) => {
            // The source guard above validates and bounds this named-isotope
            // record independently; rotor replay owns all remaining fields.
            expected.value.isotopes.clone_from(&stored.isotopes);
            let a = serde_json::to_vec(stored).map_err(|e| invalid(&e.to_string()))?;
            let b = serde_json::to_vec(&expected.value).map_err(|e| invalid(&e.to_string()))?;
            let current = a == b
                && result
                    .warnings
                    .iter()
                    .filter(|w| w.code == "THERMO_LOW_FREQUENCY")
                    .eq(warnings.iter());
            ctx.check_cancelled()?;
            Ok(current)
        }
        Err(error) if matches!(error.code(), "CANCELLED" | "MEM_EXCEEDED") => Err(error),
        Err(_) => Ok(false),
    }
}
