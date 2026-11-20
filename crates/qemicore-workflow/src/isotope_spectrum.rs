//! Complete isotope IR on the live analytic-frequency primary reference.
use crate::frequency_response::{self, Reference};
use qemicore_common::{
    QError, Result,
    ctx::Ctx,
    schema::{
        isotope::spectrum::{IsotopeSpectrumBlock, IsotopeSpectrumSpec},
        job::JobSpec,
        result::InfraredModeResponseBlock,
    },
};
use qemicore_mol::{
    Molecule,
    isotope::{self, abundance, mixture},
};
use qemicore_opt::isotope_spectra;
use qemicore_tensor::dense::Matrix;

mod cache;
mod memory;
pub(crate) mod raman;
#[cfg(test)]
mod tests;
pub(crate) mod thermo;
mod wire;
pub(crate) use cache::is_current;
pub(crate) use memory::{
    add_workspace, admit, cache_payload_bytes, cache_storage_bytes, wire_bytes,
};

pub(crate) const METHOD: &str = "native-shared-reference-isotope-ir/1";
pub(crate) const NOTE: &str = "Complete independent-site representative composition from explicitly normalized NUBASE central abundances and AME neutral-atom masses. Every ordered assignment retains its own harmonic modes and raw IR bands, with probability-weighted unbroadened sticks. Shared primary analytic reference and raw Cartesian dipole responses; no extra SCF, average mass, isotope truncation or symmetry merging. Source uncertainties are marginal metadata, not independent/propagated error or universal natural-sample composition. Primary frequencies, masses and thermochemistry remain reference-only: this block supplies no mixture thermochemistry, Raman, nuclear-spin weights or physical-accuracy certificate.";

pub(crate) fn requested(spec: &JobSpec) -> bool {
    spec.engine.isotope_spectrum.is_some()
}

pub(crate) fn validate_request(spec: &JobSpec) -> Result<()> {
    let Some(request) = &spec.engine.isotope_spectrum else {
        return Ok(());
    };
    if !frequency_response::requested(spec)
        || crate::interaction::requested(spec)
        || crate::periodic::requested(spec)
        || crate::x2c::requested(spec)
    {
        return Err(QError::Unsupported { what: "isotope spectra require ordinary native analytic-frequency jobs".into(),
            hint: Some("use engine.hessian_response=analytic on a supported all-electron HF/KS reference; no finite-difference, retained, periodic or relativistic surrogate is selected".into()) });
    }
    frequency_response::resolve(spec)?;
    if spec.mol.geom.len() > (1 << 20) {
        return Err(invalid("geometry exceeds the bounded request size"));
    }
    if spec
        .engine
        .thermo
        .as_ref()
        .is_some_and(|t| t.masses_u.is_some() || t.isotopes.is_some())
    {
        return Err(invalid(
            "complete source-owned isotope spectra cannot be combined with numerical or named mass overrides",
        ));
    }
    for (actual, expected) in [
        (&request.mass_dataset, isotope::DATASET),
        (&request.abundance_dataset, abundance::DATASET),
        (&request.normalization, mixture::NORMALIZATION),
    ] {
        if actual.as_deref().is_some_and(|value| value != expected) {
            return Err(invalid(
                "unsupported isotope source version or normalization",
            ));
        }
    }
    let mol = crate::settings::molecule_of(spec)?;
    native_quote(&mol, request)?;
    thermo::workspace_bytes(spec, &mol, request)?;
    if let Some(r) = request.raman {
        raman::validate(&mol, r)?;
    }
    Ok(())
}

pub(crate) fn resolve(spec: &JobSpec) -> Result<Option<IsotopeSpectrumSpec>> {
    validate_request(spec)?;
    Ok(spec
        .engine
        .isotope_spectrum
        .as_ref()
        .map(|r| IsotopeSpectrumSpec {
            thermo: r.thermo.map(thermo::canonical),
            raman: r.raman.map(|mut controls| {
                if controls.temperature_kelvin == 0. {
                    controls.temperature_kelvin = 0.;
                }
                controls
            }),
            max_isotopologues: r.max_isotopologues,
            max_mode_work: r.max_mode_work,
            mass_dataset: Some(isotope::DATASET.into()),
            abundance_dataset: Some(abundance::DATASET.into()),
            normalization: Some(mixture::NORMALIZATION.into()),
        }))
}

fn native_settings(request: &IsotopeSpectrumSpec) -> isotope_spectra::Settings {
    isotope_spectra::Settings {
        max_isotopologues: request.max_isotopologues,
        max_mode_work: request.max_mode_work,
    }
}

fn native_quote(mol: &Molecule, request: &IsotopeSpectrumSpec) -> Result<isotope_spectra::Quote> {
    isotope_spectra::quote(
        &mol.atoms.iter().map(|a| a.z).collect::<Vec<_>>(),
        native_settings(request),
    )
}

// Caller owns the whole frequency output reservation, including wire_bytes.
// Both ordinary execution and fresh cache replay retain it across this call.
#[derive(Default)]
pub(crate) struct Output {
    pub(crate) spectrum: Option<IsotopeSpectrumBlock>,
    pub(crate) raman: Option<qemicore_common::schema::isotope::spectrum::raman::IsotopeRamanBlock>,
    pub(crate) thermo:
        Option<qemicore_common::schema::isotope::spectrum::thermo::IsotopeThermoBlock>,
}

pub(crate) fn build(
    ctx: &Ctx,
    spec: &JobSpec,
    mol: &Molecule,
    reference: &Reference<'_>,
    hessian: &Matrix<f64>,
) -> Result<Output> {
    let Some(request) = resolve(spec)? else {
        return Ok(Output::default());
    };
    ctx.check_cancelled()?;
    let mut direction = vec![[0.; 3]; mol.len()];
    let mut gradients = vec![[[0.; 3]; 3]; mol.len()];
    let mut responses = Vec::with_capacity(3 * mol.len());
    for coordinate in 0..3 * mol.len() {
        ctx.check_cancelled()?;
        let (atom, axis) = (coordinate / 3, coordinate % 3);
        direction[atom][axis] = 1.;
        let response = reference.dipole(&direction)?;
        direction[atom][axis] = 0.;
        if !response.energy_derivative.is_finite()
            || !response.residual.is_finite()
            || !(0.0..=frequency_response::response_tolerance(spec)).contains(&response.residual)
            || response.iterations > frequency_response::response_max_iterations(spec)
        {
            return Err(QError::Numeric {
                operation: "isotope-spectrum Cartesian response".into(),
                message: "invalid shared-reference response evidence".into(),
            });
        }
        gradients[atom][axis] = response.dipole.fixed_origin_derivative;
        responses.push(InfraredModeResponseBlock {
            dipole_derivative_au: response.dipole.fixed_origin_derivative,
            energy_derivative: response.energy_derivative,
            iterations: response.iterations,
            relative_residual: response.residual,
        });
    }
    let spectrum = isotope_spectra::run(ctx, mol, hessian, &gradients, native_settings(&request))?;
    let thermo = request
        .thermo
        .map(|r| thermo::build(ctx, spec, &spectrum, r, reference.energy()))
        .transpose()?;
    let raman = request
        .raman
        .map(|r| raman::build(ctx, spec, &spectrum, r))
        .transpose()?;
    let result = wire::convert(spec, request, reference.energy(), &spectrum, responses)?;
    ctx.check_cancelled()?;
    Ok(Output {
        spectrum: Some(result),
        raman,
        thermo,
    })
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "engine.isotope_spectrum".into(),
        message: message.into(),
    }
}
