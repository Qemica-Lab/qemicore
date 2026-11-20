//! Opt-in RRHO thermochemistry on a route's own harmonic modes.
//!
//! Not a second thermochemistry. The conditions are resolved by the ordinary
//! [`crate::settings::thermo_conditions`], the correction is
//! [`qemicore_opt::thermo::run_with_masses`], and the published block with its
//! low-frequency warning is [`crate::execute::thermo_block`]: the three pieces
//! an ordinary frequency job uses. What lives here is the part that differs by
//! route — when the correction is requested, what the route refuses, and the
//! sentence that says what the numbers are not. The paired ECP route passes its
//! own [`Route`] and shares everything else.
//!
//! # When it runs
//!
//! Only when the job names a thermochemical condition: a temperature, a
//! pressure, an entropy model or a frequency scale. A block holding masses
//! alone has always meant "these masses, no thermochemistry" on these routes,
//! and still does, which is what keeps every job identity issued before this
//! existed. A caller who wants the standard state writes `temperature = 298.15`.
//!
//! # What is refused
//!
//! A vibrational wavenumber that is not strictly positive. The ordinary route
//! drops an imaginary mode, which is the convention for a transition state that
//! was located as one. These routes have no saddle search, so an imaginary or
//! zero mode here is a geometry that is not a minimum of the model, and a
//! correction over the remaining modes would be a free energy of nothing in
//! particular. The frequencies are kept, the correction is not published, and a
//! warning says why.
//!
//! Conditions the kernel cannot represent are refused the same way. A
//! temperature, pressure or scale that is positive and finite passes the shared
//! resolver, exactly as on the ordinary route, and can still leave a scaled
//! mode or a correction that is not a finite number. The kernel says so with a
//! numerical error of its own; by then the Hessian exists and does not depend
//! on any of those conditions, so it is kept and the warning quotes the kernel.
//!
//! # What the numbers are
//!
//! Harmonic RRHO on the model's own wavenumbers, at the input geometry, with the
//! masses the frequency plan already resolved (explicit ones included, and no
//! guessed mass for an element the table lacks). The electronic term is the
//! spin multiplicity of the reference and nothing else. No anharmonicity, no
//! hindered rotor, and no claim that the result is physically accurate.
//!
//! The published block keeps the ordinary meaning of its `masses_u`: the
//! explicit masses of the request, absent when the tabulated ones were used.
//! The masses actually used are always in the frequency plan and the normal
//! modes beside it.

use qemicore_common::{
    QError, Result,
    ctx::Ctx,
    error::{Severity, Warning},
    schema::{
        job::{JobSpec, ThermoSpec},
        x2c::frequency::{Thermochemistry, ThermochemistryPlan},
    },
};
use qemicore_mol::Molecule;

/// The published block, the conditions copy and the kernel's small outputs,
/// held beside the symmetry and partition-function scratch.
const OUTPUT_BYTES: u64 = 1 << 20;

/// What differs between the routes that publish this correction.
pub(crate) struct Route {
    /// Error-field prefix, progress stage and result path: `x2c` or `ecp`.
    pub name: &'static str,
    /// Versioned identity written into the plan and the result.
    pub method: &'static str,
    /// Code of the warning that carries [`Self::omission`].
    pub warning: &'static str,
    /// Code of the warning that replaces a refused correction.
    pub refused: &'static str,
    /// What the published correction does not account for.
    pub omission: &'static str,
}

pub(crate) const X2C: Route = Route {
    name: "x2c",
    method: "native-sf-x2c-1e-rrho-thermochemistry/1",
    warning: "X2C_THERMO_ACCURACY_UNVALIDATED",
    refused: "X2C_THERMO_REFUSED",
    omission: OMISSION,
};
pub(crate) const OMISSION: &str = "X2C thermochemistry is the ordinary rigid-rotor/harmonic-oscillator ideal-gas correction evaluated on this job's own X2C harmonic wavenumbers, input geometry and physical masses. The electronic partition function is the reference spin multiplicity alone: no low-lying or spin-orbit-split electronic level and no nuclear-spin statistics enter. Anharmonicity, hindered rotors and conformers are absent, and no frequency scale is chosen or calibrated here. A nonstationary geometry is warned separately and is not a thermodynamic state. Every uncertified error of the X2C frequencies carries through; the energy budget does not bound these corrections and no physical thermochemical accuracy is claimed.";
pub(crate) const RATIONALE: &str = "; opt-in ordinary rigid-rotor/harmonic-oscillator thermochemistry on those same modes and masses, electronic term from the reference multiplicity only, refused when a vibrational wavenumber is not strictly positive; no anharmonic, hindered-rotor or physical thermochemical accuracy claim";

fn invalid(route: &Route, message: &str) -> QError {
    QError::InvalidInput {
        field: format!("{}.engine.thermo", route.name),
        message: message.into(),
    }
}

/// A temperature, pressure, entropy model or frequency scale was written.
fn names_condition(thermo: &ThermoSpec) -> bool {
    thermo.frequency_scale.is_some()
        || thermo.zpe_scale.is_some()
        || thermo.thermal_scale.is_some()
        || thermo.entropy_scale.is_some()
        || thermo.temperature.is_some()
        || thermo.pressure.is_some()
        || thermo.entropy.is_some()
}

/// A harmonic frequency job that named a thermochemical condition.
pub(crate) fn requested(spec: &JobSpec) -> bool {
    spec.task.prop.eq_ignore_ascii_case("frequencies")
        && spec.engine.thermo.as_ref().is_some_and(names_condition)
}

/// Judge every field of the block except the masses, which each route bounds
/// against its own atom limit before this is called.
pub(crate) fn validate(route: &Route, spec: &JobSpec) -> Result<()> {
    let Some(thermo) = &spec.engine.thermo else {
        return Ok(());
    };
    if thermo.rotor_counting.is_some()
        || thermo.rotor_matching.is_some()
        || thermo.rotor_scans.is_some()
        || thermo.rotors.is_some()
        || thermo.isotopes.is_some()
    {
        return Err(invalid(
            route,
            "accepts explicit atomic masses and the thermochemical conditions temperature, pressure, entropy and the frequency/zpe/thermal/entropy scales; named isotopes, isotope mixtures and rotor controls are not implemented",
        ));
    }
    if !names_condition(thermo) {
        return Ok(());
    }
    if !spec.task.prop.eq_ignore_ascii_case("frequencies") {
        return Err(invalid(
            route,
            "thermochemical conditions apply only to a harmonic frequency job; optimization verification accepts explicit masses alone",
        ));
    }
    // The shared resolver quotes an unrecognized model back; bound it first.
    if thermo
        .entropy
        .as_ref()
        .is_some_and(|model| model.len() > 16)
    {
        return Err(invalid(
            route,
            "engine.thermo.entropy requires \"harmonic\" or \"quasi-rrho\"",
        ));
    }
    crate::settings::thermo_conditions(Some(thermo)).map(drop)
}

/// The canonical block of a job that asked: the supplied masses, and the
/// conditions materialized exactly as an ordinary frequency job writes them.
/// `None` for a job that did not ask, whose block the route canonicalizes as
/// it always has.
pub(crate) fn canonical(spec: &JobSpec) -> Result<Option<ThermoSpec>> {
    let Some(thermo) = spec.engine.thermo.as_ref().filter(|_| requested(spec)) else {
        return Ok(None);
    };
    let conditions = crate::settings::thermo_conditions(Some(thermo))?;
    Ok(Some(ThermoSpec {
        masses_u: thermo.masses_u.clone(),
        frequency_scale: (conditions.frequency_scale.to_bits() != 1.0_f64.to_bits())
            .then_some(conditions.frequency_scale),
        zpe_scale: conditions.zpe_scale,
        thermal_scale: conditions.thermal_scale,
        entropy_scale: conditions.entropy_scale,
        temperature: Some(conditions.temperature),
        pressure: Some(conditions.pressure),
        entropy: Some(crate::settings::entropy_model_name(conditions.entropy_model).to_string()),
        ..ThermoSpec::default()
    }))
}

/// Price the correction at this geometry and these masses, before any SCF.
pub(crate) fn plan(
    route: &Route,
    ctx: &Ctx,
    spec: &JobSpec,
    mol: &Molecule,
    masses_u: &[f64],
) -> Result<Option<ThermochemistryPlan>> {
    if !requested(spec) {
        return Ok(None);
    }
    let atoms = mol.len();
    let symmetry = qemicore_mol::symmetry::mass_workspace_bytes(ctx, mol, masses_u)?;
    let kernel = qemicore_opt::thermo::workspace_bytes(atoms, 3 * atoms)?;
    let additional_bytes = OUTPUT_BYTES
        .checked_add(symmetry)
        .and_then(|bytes| bytes.checked_add(kernel))
        .ok_or_else(|| invalid(route, "thermochemistry admission overflow"))?;
    Ok(Some(ThermochemistryPlan {
        method: route.method.into(),
        additional_bytes,
    }))
}

/// Evaluate the admitted correction on the wavenumbers just computed.
///
/// `Ok(None)` is a refusal that keeps the frequencies: `warnings` then carries
/// the reason under [`Route::refused`]. A published block may add the shared
/// `THERMO_LOW_FREQUENCY` warning. Every other kernel error — an inconsistent
/// shape, a cancelled run, exhausted memory — is an error of the job.
pub(crate) fn run(
    route: &Route,
    ctx: &Ctx,
    spec: &JobSpec,
    mol: &Molecule,
    masses_u: &[f64],
    plan: &ThermochemistryPlan,
    wavenumbers: &[f64],
    warnings: &mut Vec<Warning>,
) -> Result<Option<Thermochemistry>> {
    let name = format!("{}/thermochemistry", route.name);
    let stage = ctx.stage(&name);
    ctx.check_cancelled()?;
    let conditions = crate::settings::thermo_conditions(spec.engine.thermo.as_ref())?;
    let unusable = wavenumbers
        .iter()
        .filter(|w| !(w.is_finite() && **w > 0.0))
        .count();
    if unusable > 0 {
        let lowest = wavenumbers.iter().fold(f64::INFINITY, |m, w| m.min(*w));
        warnings.push(refusal(
            route,
            name,
            &format!(
                "{unusable} of {} vibrational wavenumber(s) are not strictly positive, the \
                 lowest at {lowest:.4} cm-1. A harmonic partition function has no term for an \
                 imaginary or zero mode, and a correction over the remaining modes would \
                 describe no stationary point of this model",
                wavenumbers.len(),
            ),
            "Optimize the geometry on this route first",
        ));
        return Ok(None);
    }
    let work = ctx.reserve_memory(plan.additional_bytes)?;
    let thermo = match qemicore_opt::thermo::run_with_masses(
        &work,
        mol,
        wavenumbers,
        mol.multiplicity,
        conditions,
        masses_u,
    ) {
        Ok(thermo) => thermo,
        // The kernel's own statement that these conditions leave no finite
        // number. Nothing else it can fail with is a property of the request.
        Err(QError::Numeric { operation, message })
            if operation == "thermo" || operation.starts_with("thermo.") =>
        {
            warnings.push(refusal(
                route,
                name,
                &format!(
                    "the rigid-rotor/harmonic-oscillator kernel has no finite correction at \
                     the requested conditions ({operation}: {message}). A temperature, \
                     pressure or scale can be positive and finite and still lie outside what \
                     the partition functions represent"
                ),
                "Request conditions inside the range of the model",
            ));
            return Ok(None);
        }
        Err(error) => return Err(error),
    };
    // The ordinary block's `masses_u` are the explicit masses of the request,
    // absent for tabulated ones; the plan records the masses actually used.
    let explicit = spec
        .engine
        .thermo
        .as_ref()
        .and_then(|thermo| thermo.masses_u.clone());
    let correction = crate::execute::thermo_block(thermo, explicit, warnings);
    drop(work);
    drop(stage);
    ctx.check_cancelled()?;
    Ok(Some(Thermochemistry {
        method: route.method.into(),
        multiplicity: mol.multiplicity,
        correction,
    }))
}

/// The warning that stands in for a correction that was asked for and is not
/// published. The frequencies it would have been evaluated on are kept.
fn refusal(route: &Route, stage: String, reason: &str, remedy: &str) -> Warning {
    Warning {
        code: route.refused.into(),
        severity: Severity::Warning,
        stage,
        message: format!(
            "Thermochemistry was requested and is not evaluated: {reason}. The harmonic \
             frequencies are retained; {}.frequencies.thermochemistry is absent. {remedy}",
            route.name,
        ),
    }
}
