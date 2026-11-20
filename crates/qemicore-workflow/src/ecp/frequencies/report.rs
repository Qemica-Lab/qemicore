use super::super::solve::changes;
use super::hessian_view::View as Hessian;
use super::reference::Reference;
use qemicore_basis::ecp_library::PairedBasis;
use qemicore_common::{
    Result,
    schema::{
        ecp::frequency::{
            EcpDirectionalRefinement, EcpFrequencies, EcpMixedPair, EcpMixedRefinement,
        },
        frequency::AnalyticFrequencyBlock,
        job::JobSpec,
    },
};
use qemicore_opt::vibrations::Vibrations;

pub(super) fn block(
    spec: &JobSpec,
    pair: &PairedBasis,
    reference: &Reference<'_>,
    hessian: &Hessian<'_>,
    modes: &Vibrations,
) -> Result<EcpFrequencies> {
    let scf = reference.summary();
    let count = hessian.work_plan.coordinates;
    let kohn_sham = reference.ks_metadata();
    let ks = kohn_sham.is_some();
    let harmonic = AnalyticFrequencyBlock {
        hessian: None,
        isotope_thermo: None,
        isotope_spectrum: None,
        isotope_raman: None,
        algorithm: super::convention(spec).into(),
        reference: scf.family.into(),
        kohn_sham,
        mixed_xc_evaluations: ks.then_some(count * count),
        reference_convention: scf.convention.map(str::to_owned),
        basis: pair.basis().name.clone(),
        screening_threshold: 0.,
        reference_convergence: scf.convergence,
        reference_max_iterations: scf.max_iterations,
        reference_linear_dependency_threshold: scf.cutoff,
        reference_iterations: scf.iterations,
        reference_energy_hartree: scf.energy,
        scf_evaluations: 1,
        response_evaluations: count,
        mixed_evaluations: hessian.work_plan.pairs,
        response_tolerance: if ks {
            qemicore_scf::cpks::TOLERANCE
        } else {
            qemicore_scf::cphf::TOLERANCE
        },
        response_iterations: hessian.iterations.to_vec(),
        response_residuals: hessian.residuals.to_vec(),
        gradient_hartree_per_bohr: hessian.gradient.to_vec(),
        hessian_hartree_per_bohr2: (0..count)
            .map(|i| (0..count).map(|j| hessian.matrix.get(i, j)).collect())
            .collect(),
        wavenumbers: modes.wavenumbers.clone(),
        normal_modes: crate::frequency_response::normal_modes(spec, pair.molecule(), modes)?,
        imaginary: modes.imaginary,
        zero_point_energy: modes.zero_point_energy,
        asymmetry: hessian.asymmetry,
        translational_residual: hessian.translational_residual,
        rigid: modes.rigid.clone(),
        infrared: None,
        infrared_finite_difference: None,
        raman: None,
        spectroscopy_screening_threshold: None,
    };
    Ok(EcpFrequencies {
        harmonic,
        infrared: None,
        mixed_tolerance: hessian.settings.mixed_tolerance,
        energy_consistency_change: hessian.energy_consistency_change,
        gradient_consistency_change: hessian.gradient_consistency_change,
        directional_refinement: hessian
            .directional_refinement
            .iter()
            .map(|direction| {
                direction
                    .iter()
                    .map(|s| {
                        Ok(EcpDirectionalRefinement {
                            atom: s.atom,
                            radial_order: s.radial_order,
                            comparison_order: s.comparison_order,
                            value: changes(&s.value),
                            derivative: changes(s.derivative.as_ref().ok_or_else(|| {
                                super::invalid(
                                    "frequencies",
                                    "native directional radial evidence is missing",
                                )
                            })?),
                        })
                    })
                    .collect()
            })
            .collect::<Result<_>>()?,
        mixed_refinement: hessian
            .refinement
            .iter()
            .map(|p| EcpMixedPair {
                coordinates: p.coordinates,
                sites: p
                    .sites
                    .iter()
                    .map(|s| EcpMixedRefinement {
                        atom: s.atom,
                        radial_order: s.radial_order,
                        comparison_order: s.comparison_order,
                        value: changes(&s.value),
                        first: s.first.each_ref().map(changes),
                        mixed: changes(&s.mixed),
                    })
                    .collect(),
            })
            .collect(),
        thermochemistry: None,
        finite_difference: None,
    })
}
