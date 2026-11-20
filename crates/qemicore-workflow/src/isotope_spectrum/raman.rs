//! Native displaced electronic tensors, complete isotope Raman and wire evidence.
use super::{Ctx, JobSpec, Molecule, Result, frequency_response, invalid, isotope_spectra};
use qemicore_common::schema::{
    isotope::spectrum::raman::{
        IsotopeRamanBlock, IsotopeRamanComponent, IsotopeRamanResponse, IsotopeRamanSpec,
        IsotopeRamanStick,
    },
    raman::{RamanIntensityLine, RamanIntensitySpec},
};
use qemicore_mol::Point;
use qemicore_opt::raman as scattering;

pub(crate) const METHOD: &str = "native-cartesian-static-response-isotope-raman/1";
pub(crate) const NOTE: &str = "Central Cartesian nuclear differences of native unscreened static CPHF/CPKS polarizabilities: 6N fresh displaced SCFs, not analytic nuclear polarizability derivatives or the isotope IR block's shared-undisplaced reference. Raw displaced tensors and solver evidence are retained; their symmetric parts define one common tensor gradient for all actual isotope modes. Source probabilities, masses and full modes refer to the sibling isotope_spectrum block. Static off-resonant harmonic scattering with explicit incident light and oscillator temperature; no finite-field fallback, resonant response, isotope redistribution, spin weights, line merging, mixture thermochemistry or physical-accuracy certificate.";

fn conditions(request: IsotopeRamanSpec) -> Result<scattering::Settings> {
    crate::raman_intensity::conditions(RamanIntensitySpec {
        laser_wavelength_nm: request.laser_wavelength_nm,
        temperature_kelvin: request.temperature_kelvin,
    })
    .map_err(|error| match error {
        qemicore_common::QError::InvalidInput { message, .. } => invalid(&message),
        other => other,
    })
}

pub(super) fn validate(mol: &Molecule, request: IsotopeRamanSpec) -> Result<()> {
    conditions(request)?;
    let step = request.cartesian_step_bohr;
    if !step.is_finite() || step <= 0. {
        return Err(invalid("Raman Cartesian step must be finite and positive"));
    }
    // Validate every represented displacement before any displaced SCF.
    for atom in &mol.atoms {
        for x in [atom.position.x, atom.position.y, atom.position.z] {
            if !(x + step).is_finite() || !(x - step).is_finite() || x + step <= x || x - step >= x
            {
                return Err(invalid(
                    "Raman Cartesian step does not produce distinct finite coordinates",
                ));
            }
        }
    }
    Ok(())
}

pub(super) fn build(
    ctx: &Ctx,
    spec: &JobSpec,
    source: &isotope_spectra::Spectrum,
    request: IsotopeRamanSpec,
) -> Result<IsotopeRamanBlock> {
    ctx.check_cancelled()?;
    let mol = source.molecule();
    validate(mol, request)?;
    let settings = conditions(request)?;
    let mut gradients = vec![[[[0.; 3]; 3]; 3]; mol.len()];
    let mut responses = Vec::with_capacity(6 * mol.len());
    let work = ctx.child("isotope-raman-cartesian-response");
    for coordinate in 0..3 * mol.len() {
        for delta in [request.cartesian_step_bohr, -request.cartesian_step_bohr] {
            work.progress(
                Some(responses.len() as u64),
                None,
                Some(responses.len() as f64 / (6 * mol.len()) as f64),
            );
            work.check_cancelled()?;
            responses.push(displaced(&work, spec, mol, coordinate, delta)?);
        }
        let pair = &responses[2 * coordinate..];
        for (i, row) in gradients[coordinate / 3][coordinate % 3]
            .iter_mut()
            .enumerate()
        {
            for (j, slot) in row.iter_mut().enumerate() {
                let value = (0.5 * pair[0].polarizability_au[i][j]
                    - 0.5 * pair[1].polarizability_au[i][j])
                    / request.cartesian_step_bohr;
                if !value.is_finite() {
                    return Err(numeric("nonfinite Cartesian polarizability derivative"));
                }
                *slot = value;
            }
        }
    }
    work.progress(Some(responses.len() as u64), None, Some(1.));
    work.check_cancelled()?;
    let native = isotope_spectra::raman::run(ctx, source, &gradients, settings)?;
    let components = native
        .components()
        .iter()
        .map(|c| IsotopeRamanComponent {
            polarizability_derivatives_au: c.raman.polarizability_derivatives.clone(),
            activities_angstrom4_u: c.raman.activities.clone(),
            depolarization_ratios: c.raman.depolarization_ratios.clone(),
            lines: c.cross_sections.lines.iter().map(|l| l.map(line)).collect(),
        })
        .collect();
    let sticks = native
        .sticks()
        .iter()
        .map(|s| IsotopeRamanStick {
            isotopologue: s.isotopologue,
            mode: s.mode,
            wavenumber_cm1: s.wavenumber_cm1,
            weighted: line(s.weighted),
        })
        .collect();
    ctx.check_cancelled()?;
    Ok(IsotopeRamanBlock {
        method: METHOD.into(),
        native_method: isotope_spectra::raman::METHOD.into(),
        scattering_method: scattering::METHOD.into(),
        model_note: NOTE.into(),
        request,
        geometry: crate::raman_intensity::GEOMETRY.into(),
        response: format!(
            "static-{}-{}",
            frequency_response::reference_label(spec).to_ascii_lowercase(),
            if frequency_response::kohn_sham(spec) {
                "cpks"
            } else {
                "cphf"
            }
        ),
        screening_threshold: 0.,
        origin_bohr: [0.; 3],
        additional_scf_evaluations: responses.len(),
        incident_energy_hartree: settings.incident_energy.as_hartree(),
        thermal_energy_hartree: settings.thermal_energy.as_hartree(),
        cartesian_responses: responses,
        polarizability_gradient_au: gradients,
        components,
        sticks,
    })
}

fn line(value: scattering::Line) -> RamanIntensityLine {
    RamanIntensityLine {
        stokes: value.stokes.map(crate::raman_intensity::channel),
        anti_stokes: crate::raman_intensity::channel(value.anti_stokes),
    }
}

fn displaced(
    ctx: &Ctx,
    spec: &JobSpec,
    mol: &Molecule,
    coordinate: usize,
    delta: f64,
) -> Result<IsotopeRamanResponse> {
    let (atom, axis) = (coordinate / 3, coordinate % 3);
    let mut shifted = mol.clone();
    let p = shifted.atoms[atom].position;
    let mut xyz = [p.x, p.y, p.z];
    xyz[axis] += delta;
    shifted.atoms[atom].position = Point::bohr(xyz[0], xyz[1], xyz[2]);
    let result = frequency_response::static_response(ctx, spec, &shifted)?;
    let response = result.solved;
    if !result.energy.is_finite()
        || !(1..=qemicore_scf::cphf::directional::molecular::MAX_SCF_ITERATIONS)
            .contains(&result.iterations)
        || response.tensor.len() != 3
        || response
            .tensor
            .iter()
            .any(|r| r.len() != 3 || r.iter().any(|v| !v.is_finite()))
        || response.iterations.len() != 3
        || response
            .iterations
            .iter()
            .any(|&i| i > frequency_response::response_max_iterations(spec))
        || !response.residual.is_finite()
        || !(0.0..=frequency_response::response_tolerance(spec)).contains(&response.residual)
    {
        return Err(numeric("invalid displaced static response evidence"));
    }
    let raw: [[f64; 3]; 3] =
        std::array::from_fn(|i| std::array::from_fn(|j| response.tensor[i][j]));
    let mut asymmetry = 0.0_f64;
    let tensor = std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            asymmetry = asymmetry.max((raw[i][j] - raw[j][i]).abs());
            0.5 * raw[i][j] + 0.5 * raw[j][i]
        })
    });
    if !asymmetry.is_finite() {
        return Err(numeric("nonfinite displaced tensor asymmetry"));
    }
    Ok(IsotopeRamanResponse {
        atom,
        axis,
        displacement_bohr: delta,
        geometry_bohr: shifted
            .atoms
            .iter()
            .map(|a| [a.position.x, a.position.y, a.position.z])
            .collect(),
        energy_hartree: result.energy,
        scf_iterations: result.iterations,
        kohn_sham: result.kohn_sham,
        raw_polarizability_au: raw,
        polarizability_au: tensor,
        asymmetry_au: asymmetry,
        response_iterations: response.iterations,
        relative_residual: response.residual,
    })
}

fn numeric(message: &str) -> qemicore_common::QError {
    qemicore_common::QError::Numeric {
        operation: "isotope-raman Cartesian response".into(),
        message: message.into(),
    }
}
