use super::{super::Input, reference::View};
use qemicore_common::{
    Result,
    schema::{
        frequency::AnalyticFrequencyBlock,
        job::JobSpec,
        result::{CalcResult, KohnShamInfraredBlock},
        x2c::frequency::Frequencies,
    },
};
use qemicore_opt::vibrations::Vibrations;

pub(super) fn block(
    spec: &JobSpec,
    input: &Input<'_>,
    result: &CalcResult,
    h: &View<'_>,
    modes: &Vibrations,
) -> Result<Frequencies> {
    let count = 3 * input.mol.len();
    let ks = result.x2c.as_ref().and_then(|x| x.ks.as_ref());
    let kohn_sham = ks.map(|k| KohnShamInfraredBlock {
        functional: input
            .ks
            .as_ref()
            .expect("KS input")
            .identity
            .functional
            .clone(),
        exact_exchange: k.exact_exchange,
        grid: input.ks.as_ref().expect("KS input").identity.grid.clone(),
        grid_points: Some(k.grid_points),
        residual_convention: "true-relative-gmres-orbital-equation".into(),
    });
    let harmonic = AnalyticFrequencyBlock {
        hessian: None,
        isotope_thermo: None,
        isotope_spectrum: None,
        isotope_raman: None,
        algorithm: format!(
            "native-sf-{}-analytic-frequencies/1",
            spec.method.method.to_ascii_lowercase()
        ),
        reference: spec.method.method.clone(),
        kohn_sham,
        mixed_xc_evaluations: ks.map(|_| count * count),
        reference_convention: spec.engine.rohf_convention.clone(),
        basis: input.basis.name.clone(),
        screening_threshold: 0.,
        reference_convergence: input.settings.convergence,
        reference_max_iterations: input.settings.max_iterations,
        reference_linear_dependency_threshold: input.settings.linear_dependency_threshold,
        reference_iterations: result.diag.iterations,
        reference_energy_hartree: result.energy.total,
        scf_evaluations: 1,
        response_evaluations: count,
        mixed_evaluations: count * (count + 1) / 2,
        response_tolerance: if ks.is_some() {
            qemicore_scf::cpks::TOLERANCE
        } else {
            qemicore_scf::cphf::TOLERANCE
        },
        response_iterations: h.iterations.to_vec(),
        response_residuals: h.residuals.to_vec(),
        gradient_hartree_per_bohr: h.gradient.to_vec(),
        hessian_hartree_per_bohr2: (0..count)
            .map(|i| (0..count).map(|j| h.matrix.get(i, j)).collect())
            .collect(),
        wavenumbers: modes.wavenumbers.clone(),
        normal_modes: crate::frequency_response::normal_modes(spec, &input.mol, modes)?,
        imaginary: modes.imaginary,
        zero_point_energy: modes.zero_point_energy,
        asymmetry: h.asymmetry,
        translational_residual: h.translational_residual,
        rigid: modes.rigid.clone(),
        infrared: None,
        infrared_finite_difference: None,
        raman: None,
        spectroscopy_screening_threshold: None,
    };
    Ok(Frequencies {
        harmonic,
        infrared: None,
        energy_consistency: h.energy_consistency,
        metric_residual: h.metric_residual,
        thermochemistry: None,
    })
}
