use super::{Reference, molecular};
use qemicore_basis::BasisSet;
use qemicore_common::schema::hessian::{BlockSolverBlock, HessianReport, PolarTensorBlock};
use qemicore_common::{
    Result,
    ctx::Ctx,
    schema::{
        frequency::{AnalyticFrequencyBlock, AnalyticFrequencyInfraredBlock},
        job::JobSpec,
        result::{InfraredModeResponseBlock, NormalModeBlock, NormalModesBlock},
    },
};
use qemicore_mol::Molecule;
use qemicore_opt::vibrations::{self, Vibrations};
use qemicore_scf::cphf::block::{ResponseError, Stopping};
use qemicore_scf::cphf::directional::molecular::apt::{self, AtomicPolarTensor};
use qemicore_tensor::{dense::Matrix, reduce::sum};

pub(crate) fn run(
    ctx: &Ctx,
    spec: &JobSpec,
    mol: &Molecule,
    basis: &BasisSet,
    reference: &Reference<'_>,
) -> Result<(AnalyticFrequencyBlock, Vibrations)> {
    ctx.check_cancelled()?;
    let controls = crate::hessian_controls::resolve(spec)?;
    let (hessian, solved) = solve(reference, controls.as_ref())?;
    let hessian = hessian.view();
    // A dispersion correction's Hessian (central differences of its
    // analytic gradient) and gradient join the electronic ones before the
    // modes are found, so every frequency, intensity and thermal quantity
    // below describes the corrected surface.
    let corrected = crate::dispersion::resolve(spec)?
        .map(|request| corrected(ctx, &request, mol, &hessian))
        .transpose()?;
    let matrix = corrected.as_ref().map_or(hessian.matrix, |c| &c.matrix);
    let masses = spec
        .engine
        .thermo
        .as_ref()
        .and_then(|t| t.masses_u.as_deref());
    let modes = if let Some(masses) = masses {
        vibrations::run_with_masses(ctx, mol, matrix, masses)?
    } else {
        vibrations::run(ctx, mol, matrix)?
    };
    let report = controls
        .as_ref()
        .map(|c| {
            controlled(
                ctx,
                mol,
                basis,
                reference,
                matrix,
                masses,
                c,
                solved.as_ref(),
            )
        })
        .transpose()?;
    let infrared = (spec.engine.ir_response.as_deref() == Some("analytic"))
        .then(|| {
            let tensor = report.as_ref().and_then(|(_, tensor)| tensor.as_ref());
            tensor.map_or_else(
                || infrared(ctx, mol, &modes, reference),
                |tensor| from_polar_tensor(ctx, mol, &modes, tensor),
            )
        })
        .transpose()?;
    let count = 3 * mol.len();
    let isotopes = crate::isotope_spectrum::build(ctx, spec, mol, reference, matrix)?;
    let block = AnalyticFrequencyBlock {
        hessian: report.map(|(report, _)| Box::new(report)),
        isotope_spectrum: isotopes.spectrum,
        isotope_raman: isotopes.raman,
        isotope_thermo: isotopes.thermo,
        algorithm: super::algorithm(spec).into(),
        reference: super::reference_label(spec).into(),
        kohn_sham: reference
            .ks()
            .map(|r| crate::infrared_response::ks_metadata(spec, Some(r.grid_points())))
            .transpose()?,
        mixed_xc_evaluations: reference.ks().map(|_| count * count),
        reference_convention: super::reference_convention(spec).map(str::to_owned),
        basis: basis.name.clone(),
        screening_threshold: 0.,
        reference_convergence: molecular::CONVERGENCE,
        reference_max_iterations: molecular::MAX_SCF_ITERATIONS,
        reference_linear_dependency_threshold: molecular::LINEAR_DEPENDENCY_THRESHOLD,
        reference_iterations: reference.iterations(),
        reference_energy_hartree: reference.energy(),
        scf_evaluations: 1,
        response_evaluations: count,
        mixed_evaluations: count * (count + 1) / 2,
        response_tolerance: super::response_tolerance(spec),
        response_iterations: hessian.iterations.to_vec(),
        response_residuals: hessian.residuals.to_vec(),
        gradient_hartree_per_bohr: corrected
            .as_ref()
            .map_or_else(|| hessian.gradient.to_vec(), |c| c.gradient.clone()),
        hessian_hartree_per_bohr2: (0..count)
            .map(|i| (0..count).map(|j| matrix.get(i, j)).collect())
            .collect(),
        wavenumbers: modes.wavenumbers.clone(),
        normal_modes: normal_modes(spec, mol, &modes)?,
        imaginary: modes.imaginary,
        zero_point_energy: modes.zero_point_energy,
        asymmetry: corrected
            .as_ref()
            .map_or(hessian.asymmetry, |c| hessian.asymmetry.max(c.asymmetry)),
        translational_residual: corrected
            .as_ref()
            .map_or(hessian.translational_residual, |c| c.translational_residual),
        rigid: modes.rigid.clone(),
        infrared,
        infrared_finite_difference: None,
        raman: None,
        spectroscopy_screening_threshold: None,
    };
    ctx.check_cancelled()?;
    Ok((block, modes))
}

/// The electronic Hessian and gradient with a dispersion correction's added.
struct Corrected {
    matrix: Matrix<f64>,
    gradient: Vec<[f64; 3]>,
    /// The dispersion Hessian's own asymmetry before symmetrising.
    asymmetry: f64,
    /// Recomputed on the sum, as the cache guard recomputes it.
    translational_residual: f64,
}

fn corrected(
    ctx: &Ctx,
    request: &crate::dispersion::Request,
    mol: &Molecule,
    electronic: &super::reference::HessianView<'_>,
) -> Result<Corrected> {
    let found = crate::dispersion::compute(
        ctx,
        request,
        mol,
        qemicore_dft::dispersion::d3::Derivatives::Gradient,
    )?;
    let curvature = crate::dispersion::hessian(ctx, request, mol)?;
    let matrix = curvature.add_to(electronic.matrix)?;
    let mut translational_residual = 0_f64;
    for row in 0..matrix.rows() {
        for axis in 0..3 {
            let terms: Vec<_> = (0..mol.len())
                .map(|atom| matrix.get(row, 3 * atom + axis))
                .collect();
            translational_residual = translational_residual.max(sum(&terms).abs());
        }
    }
    Ok(Corrected {
        gradient: found.add_to_gradient(electronic.gradient)?,
        matrix,
        asymmetry: curvature.asymmetry,
        translational_residual,
    })
}

pub(crate) fn normal_modes(
    spec: &JobSpec,
    mol: &Molecule,
    modes: &Vibrations,
) -> Result<NormalModesBlock> {
    Ok(NormalModesBlock {
        symbols: mol
            .atoms
            .iter()
            .map(|a| a.symbol().map(str::to_owned))
            .collect::<Result<_>>()?,
        geometry_bohr: mol
            .atoms
            .iter()
            .map(|a| [a.position.x, a.position.y, a.position.z])
            .collect(),
        masses_u: qemicore_mol::molecule::masses_u(
            mol,
            spec.engine
                .thermo
                .as_ref()
                .and_then(|t| t.masses_u.as_deref()),
        )?,
        modes: modes
            .normal_modes
            .iter()
            .map(|m| NormalModeBlock {
                displacements: m.displacements.clone(),
                reduced_mass_u: m.reduced_mass / qemicore_common::units::ELECTRON_MASSES_PER_U,
            })
            .collect(),
    })
}

fn infrared(
    ctx: &Ctx,
    mol: &Molecule,
    modes: &Vibrations,
    reference: &Reference<'_>,
) -> Result<AnalyticFrequencyInfraredBlock> {
    let mut responses = Vec::with_capacity(modes.normal_modes.len());
    let result = vibrations::infrared_response(ctx, mol, modes, |c, direction| {
        c.check_cancelled()?;
        let response = reference.dipole(direction)?;
        responses.push(InfraredModeResponseBlock {
            dipole_derivative_au: response.dipole.fixed_origin_derivative,
            energy_derivative: response.energy_derivative,
            iterations: response.iterations,
            relative_residual: response.residual,
        });
        Ok(response.dipole.fixed_origin_derivative)
    })?;
    let mut responses = responses.into_iter();
    Ok(AnalyticFrequencyInfraredBlock {
        response_evaluations: result.bands.evaluations,
        origin_bohr: [0.; 3],
        dipole_derivatives_au: result.bands.dipole_derivatives,
        intensities_km_mol: result.bands.intensities,
        modes: modes
            .wavenumbers
            .iter()
            .map(|&w| if w > 0. { responses.next() } else { None })
            .collect(),
    })
}

/// The Hessian by the block solve when `engine.hessian.solver` asks for it,
/// otherwise by the per-coordinate path.
fn solve<'a>(
    reference: &Reference<'a>,
    controls: Option<&crate::hessian_controls::Controls>,
) -> Result<(
    super::reference::Hessian<'a>,
    Option<super::reference::Block>,
)> {
    match controls.and_then(|c| c.solver.as_ref()) {
        Some(settings) => {
            let (hessian, block) = reference.hessian_block(settings)?;
            Ok((hessian, Some(block)))
        }
        None => Ok((reference.hessian()?, None)),
    }
}

/// The opt-in report of an analytic Hessian: the block solve, its residual
/// error bars and the atomic polar tensors IR is to be formed from.
#[allow(
    clippy::too_many_arguments,
    reason = "the reference, its Hessian and the solve's products, as the caller holds them"
)]
fn controlled(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    reference: &Reference<'_>,
    matrix: &Matrix<f64>,
    masses: Option<&[f64]>,
    controls: &crate::hessian_controls::Controls,
    solved: Option<&super::reference::Block>,
) -> Result<(
    HessianReport,
    Option<(AtomicPolarTensor, usize, &'static str)>,
)> {
    use crate::hessian_controls::PolarTensor;
    let solver = controls
        .solver
        .as_ref()
        .zip(solved)
        .map(|(settings, block)| BlockSolverBlock {
            tolerance: settings.tolerance,
            max_rounds: settings.max_rounds,
            stopping: match settings.stopping {
                Stopping::Residual => "residual",
                Stopping::Frequency(_) => "frequency",
            }
            .into(),
            frequency_tolerance: match &settings.stopping {
                Stopping::Residual => None,
                Stopping::Frequency(target) => Some(target.tolerance_cm),
            },
            correct: block.error.corrected,
            rounds: block.report.rounds,
            products: block.report.products,
            fock_builds: block.report.fock_builds,
            stopped_early: block.report.stopped_early,
            predicted_frequency_error_cm: block.report.predicted_frequency_error_cm,
            linear_consistency: block.report.linear_consistency,
            ritz_lowest: block.error.ritz_lowest,
            max_first_order_error: block.error.first_order.max_abs(),
            residual_norms: block.error.residual_norms.clone(),
        });
    let uncertainty = match (controls.uncertainty, solved) {
        (true, Some(block)) => {
            let error = response_error(&block.error)?;
            let bars = vibrations::uncertainty::run(ctx, mol, matrix, masses, &error)?.modes;
            Some(crate::execute::hessian_uncertainty_block(
                "response-residual",
                &bars,
            ))
        }
        _ => None,
    };
    let tensor = match controls.polar_tensor {
        Some(PolarTensor::Density) => {
            let block =
                solved.ok_or_else(|| internal("the density route ran without a block solve"))?;
            let tensor = apt::from_nuclear_densities(
                ctx,
                mol,
                basis,
                &reference.total_density()?,
                &block.densities,
            )?;
            Some((tensor, 0, "density"))
        }
        Some(PolarTensor::Field) => {
            let rhf = reference
                .rhf()
                .ok_or_else(|| internal("the field route ran on a reference other than RHF"))?;
            Some((rhf.atomic_polar_tensor()?, 3, "field"))
        }
        None => None,
    };
    let report = HessianReport {
        route: if solved.is_some() {
            "analytic-block"
        } else {
            "analytic"
        }
        .into(),
        gradients: None,
        asymmetry: None,
        symmetry: None,
        richardson: None,
        seeded: None,
        o1numhess: None,
        grid_recheck: None,
        solver,
        polar_tensor: tensor.as_ref().map(|(t, solves, route)| PolarTensorBlock {
            route: (*route).into(),
            solves: *solves,
            sum_rule: t.sum_rule,
            tensor: t.tensor.clone(),
        }),
        uncertainty,
    };
    Ok((report, tensor))
}

/// The analytic Hessian's error model from its block residuals.
///
/// `first_order` estimates computed minus exact. Uncorrected, the Hessian's
/// error is that estimate plus a second-order remainder: the signed shift is
/// its negative (the predicted move toward exact) and the element bound its
/// magnitude plus the remainder. Corrected, the estimate was subtracted and
/// only the remainder is left. Without a supplied lowest orbital-Hessian
/// eigenvalue the remainder `‖r_a‖‖r_b‖/λ` uses the subspace's smallest Ritz
/// value, an upper bound on `λ`, so it is an estimate rather than a bound.
fn response_error(error: &ResponseError) -> Result<vibrations::uncertainty::HessianError> {
    let n = error.first_order.rows();
    let remainder = if let Some(remainder) = &error.remainder {
        remainder.clone()
    } else {
        let mut estimate = Matrix::zeros(n, n);
        if error.ritz_lowest.is_finite() && error.ritz_lowest > 0.0 {
            for a in 0..n {
                for b in 0..n {
                    estimate.set(
                        a,
                        b,
                        error.residual_norms[a] * error.residual_norms[b] / error.ritz_lowest,
                    );
                }
            }
        }
        estimate
    };
    let mut bound = remainder;
    let mut shift = None;
    if !error.corrected {
        let mut signed = Matrix::zeros(n, n);
        for a in 0..n {
            for b in 0..n {
                let value = error.first_order.get(a, b);
                bound.set(a, b, bound.get(a, b) + value.abs());
                signed.set(a, b, -value);
            }
        }
        shift = Some(signed);
    }
    if !bound.all_finite() {
        return Err(internal("a nonfinite response error estimate"));
    }
    Ok(vibrations::uncertainty::HessianError {
        shift,
        bound: Some(bound),
        sigma: None,
    })
}

/// Analytic IR from atomic polar tensors: each mode's dipole derivative is
/// the tensor contracted with the mode, through the same intensity formula
/// as the per-mode responses.
fn from_polar_tensor(
    ctx: &Ctx,
    mol: &Molecule,
    modes: &Vibrations,
    (tensor, solves, _): &(AtomicPolarTensor, usize, &'static str),
) -> Result<AnalyticFrequencyInfraredBlock> {
    let result = vibrations::infrared_response(ctx, mol, modes, |c, direction| {
        c.check_cancelled()?;
        Ok(std::array::from_fn(|k| {
            direction
                .iter()
                .flatten()
                .zip(&tensor.tensor[k])
                .map(|(d, t)| d * t)
                .sum()
        }))
    })?;
    Ok(AnalyticFrequencyInfraredBlock {
        response_evaluations: *solves,
        origin_bohr: [0.; 3],
        dipole_derivatives_au: result.bands.dipole_derivatives,
        intensities_km_mol: result.bands.intensities,
        modes: modes.wavenumbers.iter().map(|_| None).collect(),
    })
}

fn internal(message: &str) -> qemicore_common::QError {
    qemicore_common::QError::Internal {
        location: "frequency_response::evaluate".into(),
        message: message.into(),
    }
}
