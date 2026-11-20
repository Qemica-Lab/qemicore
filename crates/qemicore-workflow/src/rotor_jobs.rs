//! Ordinary frequency-job integration of native supplied-potential rotors.
use qemicore_common::{
    QError, Result,
    ctx::Ctx,
    error::Warning,
    schema::{
        job::JobSpec,
        result::ThermoBlock,
        rotor::{RotorSpec, RotorTolerances},
    },
    units::Energy,
};
use qemicore_mol::{Molecule, symmetry};
use qemicore_opt::thermo::{
    self,
    rotor::{self, refinement, replacement},
};
use qemicore_tensor::workspace::Reservation;

mod cache;
pub(crate) mod scans;
mod wire;
pub(crate) use cache::is_current;

pub(crate) const METHOD: &str = "native-supplied-rotor-thermochemistry/1";
pub(crate) const MODEL_NOTE: &str = "Explicit independent constant-inertia quantum rotors replace selected positive harmonic modes. Supplied potentials share the molecular electronic reference; their ground energies are not automatically harmonic ZPE. Two consecutive cutoff comparisons and an analytic omitted-index partition guard establish observed stability, not rigorous retained-level/thermal errors or physical accuracy. No inferred torsion, inertia, isotope rescaling, scan, coupled rotor or nuclear-spin statistics.";
const OWNED_BYTES: u64 = 8 << 20;
pub(crate) const CACHE_PAYLOAD_BYTES: u64 = 4 << 20;
pub(crate) const CACHE_STORAGE_BYTES: u64 = 65 * CACHE_PAYLOAD_BYTES + (1 << 20);

pub(crate) fn cache_payload_bytes(spec: &JobSpec) -> Result<u64> {
    scans::cache_payload_bytes(spec)
}

pub(crate) fn cache_storage_bytes(spec: &JobSpec) -> Result<u64> {
    cache_payload_bytes(spec)?
        .checked_mul(65)
        .and_then(|b| b.checked_add(1 << 20))
        .ok_or_else(|| invalid("rotor cache storage overflow"))
}

fn request(spec: &JobSpec) -> Option<&[RotorSpec]> {
    spec.engine
        .thermo
        .as_ref()?
        .rotors
        .as_deref()
        .filter(|r| !r.is_empty())
}

pub(crate) fn requested(spec: &JobSpec) -> bool {
    request(spec).is_some() || scans::request(spec).is_some()
}

/// Guard nested requests before dispatch or canonical request cloning.
pub(crate) fn validate_request(spec: &JobSpec) -> Result<()> {
    scans::validate_request(spec)?;
    let Some(models) = request(spec) else {
        return Ok(());
    };
    if spec.task.prop != "frequencies" {
        return Err(invalid("rotors apply only to frequency jobs"));
    }
    if crate::interaction::requested(spec)
        || crate::periodic::requested(spec)
        || crate::x2c::requested(spec)
        || spec.method.nuclei.is_some()
    {
        return Err(QError::Unsupported {
            what: "rotor thermochemistry on retained, periodic or relativistic/model jobs".into(),
            hint: Some("use an ordinary all-electron molecular frequency job with explicit native rotor models".into()),
        });
    }
    if models.len() > replacement::MAX_REPLACEMENTS
        || spec.mol.geom.len() > (1 << 20)
        || models.iter().any(|r| {
            r.coefficients_hartree.len() > rotor::MAX_HARMONICS
                || r.cutoffs.len() > refinement::MAX_STEPS
        })
    {
        return Err(invalid(
            "rotor request exceeds 64 models/harmonics, 16 cutoffs or 1 MiB geometry",
        ));
    }
    let temperature = conditions(spec)?.temperature;
    let mol = crate::settings::molecule_of(spec)?;
    if !(1..=128).contains(&mol.len()) {
        return Err(invalid("rotor jobs require 1..=128 atoms"));
    }
    let maximum_modes = (3 * mol.len()).saturating_sub(5);
    for (i, model) in models.iter().enumerate() {
        if model.mode >= maximum_modes || models[..i].iter().any(|r| r.mode == model.mode) {
            return Err(invalid(
                "mode indices must be unique and within the molecular mode-count bound",
            ));
        }
        refinement::workspace_bytes(settings(model, &[temperature]))?;
        with_potential(model, |potential| {
            rotor::validate_model(
                model.inertia_au,
                potential,
                model.cutoffs[0],
                model.symmetry,
            )
        })?;
    }
    Ok(())
}

pub(crate) fn resolve(spec: &JobSpec) -> Result<Option<Vec<RotorSpec>>> {
    validate_request(spec)?;
    let Some(models) = request(spec) else {
        return Ok(None);
    };
    let mut models = models.to_vec();
    models.sort_unstable_by_key(|r| r.mode);
    for model in &mut models {
        if model.offset_hartree == 0. {
            model.offset_hartree = 0.;
        }
        for value in model.coefficients_hartree.iter_mut().flatten() {
            if *value == 0. {
                *value = 0.;
            }
        }
        while model
            .coefficients_hartree
            .last()
            .is_some_and(|p| p[0] == 0. && p[1] == 0.)
        {
            model.coefficients_hartree.pop();
        }
    }
    Ok(Some(models))
}

fn conditions(spec: &JobSpec) -> Result<thermo::Conditions> {
    crate::settings::resolve_thermo(spec)?
        .ok_or_else(|| invalid("missing frequency thermochemistry conditions"))
}

fn tolerances(t: RotorTolerances) -> refinement::Tolerances {
    refinement::Tolerances {
        energy: t.energy_hartree,
        entropy: t.entropy_hartree_per_kelvin,
        heat_capacity: t.heat_capacity_hartree_per_kelvin,
        log_partition: t.log_partition,
        tail_ratio: t.tail_ratio,
    }
}

fn settings<'a>(model: &'a RotorSpec, temperatures: &'a [f64]) -> refinement::Settings<'a> {
    refinement::Settings {
        cutoffs: &model.cutoffs,
        temperatures,
        tolerances: tolerances(model.tolerances),
    }
}

fn with_potential<T>(
    model: &RotorSpec,
    f: impl FnOnce(rotor::Fourier<'_>) -> Result<T>,
) -> Result<T> {
    if model.coefficients_hartree.len() > rotor::MAX_HARMONICS {
        return Err(invalid("too many Fourier harmonics"));
    }
    let mut coefficients = [[Energy::hartree(0.); 2]; rotor::MAX_HARMONICS];
    for (output, &input) in coefficients.iter_mut().zip(&model.coefficients_hartree) {
        *output = input.map(Energy::hartree);
    }
    f(rotor::Fourier {
        offset: Energy::hartree(model.offset_hartree),
        coefficients: &coefficients[..model.coefficients_hartree.len()],
    })
}

fn native_workspace(ctx: &Ctx, spec: &JobSpec, mol: &Molecule) -> Result<u64> {
    let models = request(spec).ok_or_else(|| invalid("missing rotor models"))?;
    let temperature = conditions(spec)?.temperature;
    let mut peak = if let Some(masses) = spec
        .engine
        .thermo
        .as_ref()
        .and_then(|t| t.masses_u.as_deref())
    {
        replacement::workspace_bytes_with_masses(ctx, mol, masses, 3 * mol.len(), models.len())?
    } else {
        replacement::workspace_bytes(mol.len(), 3 * mol.len(), models.len())?
            .max(symmetry::electronic_workspace_bytes(mol.len())?)
    };
    for model in models {
        peak = peak.max(refinement::workspace_bytes(settings(
            model,
            &[temperature],
        ))?);
    }
    Ok(peak)
}

pub(crate) fn add_workspace(ctx: &Ctx, spec: &JobSpec, mol: &Molecule, base: u64) -> Result<u64> {
    // Automatic torsions are priced as the scans their detection implies.
    if let Some(synthesized) = crate::thermo_extended::synthesized(ctx, spec)? {
        return scans::add_workspace(ctx, &synthesized, mol, base);
    }
    if scans::request(spec).is_some() {
        return scans::add_workspace(ctx, spec, mol, base);
    }
    if !requested(spec) {
        return Ok(base);
    }
    let native = native_workspace(ctx, spec, mol)?;
    base.checked_add(OWNED_BYTES)
        .and_then(|n| n.checked_add(CACHE_STORAGE_BYTES))
        .and_then(|n| n.checked_add(native))
        .ok_or_else(|| invalid("rotor job workspace overflow"))
}

pub(crate) fn admit(ctx: &Ctx, spec: &JobSpec) -> Result<()> {
    if requested(spec) {
        ctx.check_cancelled()?;
        validate_request(spec)?;
        let plan = crate::plan_with_ctx(ctx, spec)?;
        ctx.memory().check(plan.memory.required_bytes)?;
    }
    Ok(())
}

struct Retained<'a> {
    value: ThermoBlock,
    _memory: Reservation<'a>,
}

pub(crate) fn evaluate(
    ctx: &Ctx,
    spec: &JobSpec,
    mol: &Molecule,
    waves: &[f64],
    conditions: thermo::Conditions,
    warnings: &mut Vec<Warning>,
) -> Result<ThermoBlock> {
    Ok(build(ctx, spec, mol, waves, conditions, warnings)?.value)
}

fn build<'a>(
    ctx: &'a Ctx,
    spec: &JobSpec,
    mol: &Molecule,
    waves: &[f64],
    conditions: thermo::Conditions,
    warnings: &mut Vec<Warning>,
) -> Result<Retained<'a>> {
    ctx.check_cancelled()?;
    let native_bytes = native_workspace(ctx, spec, mol)?;
    let memory = Reservation::new(ctx, OWNED_BYTES + native_bytes)?;
    let models = resolve(spec)?.ok_or_else(|| invalid("missing rotor models"))?;
    // The parent funds the entire peak; the child checks native slices without
    // charging them twice and shares cancellation/progress with the parent.
    let child = ctx.clone().with_memory_limit(native_bytes);
    let mut refined = Vec::with_capacity(models.len());
    for model in &models {
        ctx.check_cancelled()?;
        if waves
            .get(model.mode)
            .is_none_or(|w| !w.is_finite() || *w <= 0.)
        {
            return Err(invalid(
                "selected mode must be an in-range positive original frequency",
            ));
        }
        refined.push(with_potential(model, |potential| {
            refinement::run(
                &child,
                model.inertia_au,
                potential,
                model.symmetry,
                settings(model, &[conditions.temperature]),
            )?
            .into_converged()
        })?);
    }
    let selected: Vec<_> = models
        .iter()
        .zip(&refined)
        .map(|(model, r)| replacement::Replacement {
            mode: model.mode,
            spectrum: &r.spectrum,
        })
        .collect();
    let masses = spec
        .engine
        .thermo
        .as_ref()
        .and_then(|t| t.masses_u.as_deref());
    let corrected = if let Some(masses) = masses {
        replacement::run_with_masses(
            &child,
            mol,
            waves,
            spec.mol.mult,
            conditions,
            masses,
            &selected,
        )?
    } else {
        replacement::run(
            &child,
            mol,
            symmetry::detect_with_ctx(&child, mol)?.group,
            waves,
            spec.mol.mult,
            conditions,
            &selected,
        )?
    };
    let value = wire::compose(&models, &refined, corrected, masses, warnings)?;
    ctx.check_cancelled()?;
    Ok(Retained {
        value,
        _memory: memory,
    })
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "engine.thermo.rotors".into(),
        message: message.into(),
    }
}

#[cfg(test)]
mod tests;
