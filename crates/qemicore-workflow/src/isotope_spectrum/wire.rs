//! Typed source/assignment conversion; the enclosing frequency owner funds copies.
use super::{
    InfraredModeResponseBlock, IsotopeSpectrumBlock, IsotopeSpectrumSpec, JobSpec, METHOD, NOTE,
    Result, abundance, frequency_response, isotope, isotope_spectra,
};
use qemicore_common::schema::isotope::{
    IsotopeMassRecord,
    spectrum::{
        IsotopeSpectrumChoice, IsotopeSpectrumComponent, IsotopeSpectrumElement,
        IsotopeSpectrumSource, IsotopeSpectrumStick,
    },
};

pub(super) fn convert(
    spec: &JobSpec,
    request: IsotopeSpectrumSpec,
    energy: f64,
    spectrum: &isotope_spectra::Spectrum,
    responses: Vec<InfraredModeResponseBlock>,
) -> Result<IsotopeSpectrumBlock> {
    let mixture = spectrum.mixture();
    let components = mixture
        .isotopologues()
        .iter()
        .zip(spectrum.components())
        .map(|(assignment, c)| {
            Ok(IsotopeSpectrumComponent {
                mass_numbers: assignment.mass_numbers.clone(),
                probability: assignment.probability,
                wavenumbers_cm1: c.vibrations.wavenumbers.clone(),
                normal_modes: crate::execute::normal_mode_block_with_masses(
                    spectrum.molecule(),
                    c.vibrations.normal_modes.clone(),
                    assignment.masses_u.clone(),
                )?,
                imaginary: c.vibrations.imaginary,
                zero_point_energy_hartree: c.vibrations.zero_point_energy,
                rigid_cm1: c.vibrations.rigid.clone(),
                dipole_derivatives_au: c.infrared.dipole_derivatives.clone(),
                intensities_km_mol: c.infrared.intensities.clone(),
            })
        })
        .collect::<Result<_>>()?;
    Ok(IsotopeSpectrumBlock {
        method: METHOD.into(),
        native_method: isotope_spectra::METHOD.into(),
        model_note: NOTE.into(),
        request,
        primary_frequency_algorithm: frequency_response::algorithm(spec).into(),
        reference_energy_hartree: energy,
        additional_scf_evaluations: 0,
        origin_bohr: [0.; 3],
        cartesian_responses: responses,
        dipole_gradient_au: spectrum.dipole_gradient().to_vec(),
        mass_source: mass_source(),
        abundance_source: abundance_source(),
        elements: mixture
            .distributions()
            .iter()
            .map(|d| IsotopeSpectrumElement {
                atomic_number: d.atomic_number,
                source_sum_percent: d.source_sum_percent,
                choices: d
                    .choices
                    .iter()
                    .map(|c| IsotopeSpectrumChoice {
                        mass: IsotopeMassRecord {
                            label: format!("{}-{}", c.mass.symbol, c.mass.mass_number),
                            atomic_number: c.mass.atomic_number,
                            mass_number: c.mass.mass_number,
                            mass_u: c.mass.mass_u,
                            uncertainty_u: c.mass.uncertainty_u,
                            source_table: match c.mass.source_table {
                                isotope::SourceTable::A => "A",
                                isotope::SourceTable::I => "I",
                            }
                            .into(),
                            source_page: format!("030003-{}", c.mass.source_page),
                        },
                        abundance_percent: c.abundance.percent,
                        uncertainty_percent: c.abundance.uncertainty_percent,
                        abundance_source_page: format!("030001-{}", c.abundance.source_page),
                        probability: c.probability,
                    })
                    .collect(),
            })
            .collect(),
        components,
        sticks: spectrum
            .sticks()
            .iter()
            .map(|s| IsotopeSpectrumStick {
                isotopologue: s.isotopologue,
                mode: s.mode,
                wavenumber_cm1: s.wavenumber_cm1,
                intensity_km_mol: s.intensity_km_mol,
                weighted_intensity_km_mol: s.weighted_intensity_km_mol,
            })
            .collect(),
        total_probability: mixture.total_probability(),
        mode_work: spectrum.quote().mode_work,
    })
}

pub(super) fn mass_source() -> IsotopeSpectrumSource {
    IsotopeSpectrumSource {
        dataset: isotope::DATASET.into(),
        data_sha256: crate::isotopes::DATA_SHA256.into(),
        citation: crate::isotopes::CITATION.into(),
        url: crate::isotopes::SOURCE_URL.into(),
        license: "CC-BY-3.0".into(),
        license_url: crate::isotopes::LICENSE_URL.into(),
        adaptation: crate::isotopes::ADAPTATION.into(),
    }
}

pub(super) fn abundance_source() -> IsotopeSpectrumSource {
    IsotopeSpectrumSource { dataset: abundance::DATASET.into(),
        data_sha256: "2de661832dd7eeb788f8e7c3716f428bd22498a320c2203fb79f7727795228ab".into(),
        citation: "F. G. Kondev, M. Wang, W. J. Huang, S. Naimi and G. Audi, The NUBASE2020 evaluation of nuclear physics properties, Chinese Physics C 45 (2021) 030001, doi:10.1088/1674-1137/abddae".into(),
        url: "https://doi.org/10.1088/1674-1137/abddae".into(), license: "CC-BY-3.0".into(), license_url: crate::isotopes::LICENSE_URL.into(),
        adaptation: abundance::NOTICE.into() }
}
