//! Native analytic-frequency cache validation. Full scientific recomputation
//! remains the separate --verify-cache audit; algebraic checks are not one.
use super::molecular;
use qemicore_common::{
    ctx::Ctx,
    schema::{
        plan::PlanDocument,
        result::{CalcResult, Status},
    },
};
use qemicore_tensor::{dense::Matrix, reduce::sum, workspace::Reservation};

pub(crate) fn is_current(ctx: &Ctx, result: &CalcResult, plan: Option<&PlanDocument>) -> bool {
    // Retained frequencies require complete native replay, not this guard.
    if result.freq.as_ref().is_some_and(|f| f.retained.is_some()) {
        return false;
    }
    let Some(plan) = plan else {
        return result.freq_analytic.is_none();
    };
    let Some(freq) = &result.freq_analytic else {
        return false;
    };
    // The block solve, its stopping rule and the polar-tensor IR are not
    // covered by the algebraic checks below; such a result is recomputed.
    if plan.spec.engine.hessian.is_some() {
        return false;
    }
    if ctx.check_cancelled().is_err()
        || !super::requested(&plan.spec)
        || result.status == Status::Fail
        || !result.diag.converged
        || result.freq.is_some()
        || result.run.id != plan.run_id
        || freq.algorithm != super::algorithm(&plan.spec)
        || freq.reference != super::reference_label(&plan.spec)
        || freq.reference_convention.as_deref() != super::reference_convention(&plan.spec)
        || freq.basis != plan.basis.name
        || freq.screening_threshold.to_bits() != 0
        || freq.reference_convergence.to_bits() != molecular::CONVERGENCE.to_bits()
        || freq.reference_max_iterations != molecular::MAX_SCF_ITERATIONS
        || freq.reference_linear_dependency_threshold.to_bits()
            != molecular::LINEAR_DEPENDENCY_THRESHOLD.to_bits()
        || freq.response_tolerance.to_bits() != super::response_tolerance(&plan.spec).to_bits()
        || freq.reference_iterations != result.diag.iterations
        || !(1..=molecular::MAX_SCF_ITERATIONS).contains(&freq.reference_iterations)
        || !freq.reference_energy_hartree.is_finite()
        || freq.reference_energy_hartree.to_bits() != result.energy.scf.to_bits()
        || !total_is_corrected_reference(result, plan)
        || freq.scf_evaluations != 1
        || !freq.asymmetry.is_finite()
        || freq.asymmetry < 0.
    {
        return false;
    }
    let Ok(mol) = crate::settings::molecule_of(&plan.spec) else {
        return false;
    };
    let count = 3 * mol.len();
    if !ks_metadata(&plan.spec, freq, mol.len())
        || freq.response_evaluations != count
        || freq.mixed_evaluations != count * (count + 1) / 2
        || freq.gradient_hartree_per_bohr.len() != mol.len()
        || freq
            .gradient_hartree_per_bohr
            .iter()
            .flatten()
            .any(|v| !v.is_finite())
        || freq.response_iterations.len() != count
        || freq.response_residuals.len() != count
        || freq
            .response_iterations
            .iter()
            .any(|&n| n > super::response_max_iterations(&plan.spec))
        || freq
            .response_residuals
            .iter()
            .any(|&r| !r.is_finite() || !(0.0..=super::response_tolerance(&plan.spec)).contains(&r))
        || freq.hessian_hartree_per_bohr2.len() != count
        || freq
            .hessian_hartree_per_bohr2
            .iter()
            .any(|row| row.len() != count || row.iter().any(|v| !v.is_finite()))
    {
        return false;
    }
    let Ok(_storage) = Reservation::new(ctx, super::RETAINED_BYTES) else {
        return false;
    };
    let mut hessian = Matrix::square(count);
    let mut translation = 0.0_f64;
    for row in 0..count {
        for col in 0..count {
            let a = freq.hessian_hartree_per_bohr2[row][col];
            if a.to_bits() != freq.hessian_hartree_per_bohr2[col][row].to_bits() {
                return false;
            }
            hessian.set(row, col, a);
        }
        for axis in 0..3 {
            let residual = sum(&(0..mol.len())
                .map(|a| hessian.get(row, 3 * a + axis))
                .collect::<Vec<_>>())
            .abs();
            if !residual.is_finite() {
                return false;
            }
            translation = translation.max(residual);
        }
    }
    if translation.to_bits() != freq.translational_residual.to_bits() {
        return false;
    }
    modes_match(ctx, &mol, plan, freq, &hessian) && spectroscopy(&plan.spec, freq)
}

/// `energy.total` is the reference energy, plus the dispersion correction
/// exactly when the plan names one (the analytic Hessian then carries its
/// Hessian too).
fn total_is_corrected_reference(result: &CalcResult, plan: &PlanDocument) -> bool {
    let expected = result
        .dispersion
        .as_ref()
        .map_or(result.energy.scf, |d| result.energy.scf + d.energy);
    result.dispersion.is_some() == plan.spec.method.dispersion.is_some()
        && result.energy.total.to_bits() == expected.to_bits()
}

fn ks_metadata(
    spec: &qemicore_common::schema::job::JobSpec,
    freq: &qemicore_common::schema::frequency::AnalyticFrequencyBlock,
    atoms: usize,
) -> bool {
    if !super::kohn_sham(spec) {
        return freq.kohn_sham.is_none() && freq.mixed_xc_evaluations.is_none();
    }
    let Some(ks) = &freq.kohn_sham else {
        return false;
    };
    let Ok(expected) = crate::infrared_response::ks_metadata(spec, ks.grid_points) else {
        return false;
    };
    let Ok(grid) = super::ks::grid(spec) else {
        return false;
    };
    let Ok(maximum) = grid.max_points(atoms) else {
        return false;
    };
    *ks == expected
        && ks.grid_points.is_some_and(|p| p > 0 && p <= maximum)
        && freq.mixed_xc_evaluations == Some((3 * atoms).pow(2))
}

fn modes_match(
    ctx: &Ctx,
    mol: &qemicore_mol::Molecule,
    plan: &PlanDocument,
    freq: &qemicore_common::schema::frequency::AnalyticFrequencyBlock,
    hessian: &Matrix<f64>,
) -> bool {
    let modes = if let Some(masses) = plan
        .spec
        .engine
        .thermo
        .as_ref()
        .and_then(|t| t.masses_u.as_deref())
    {
        qemicore_opt::vibrations::run_with_masses(ctx, mol, hessian, masses)
    } else {
        qemicore_opt::vibrations::run(ctx, mol, hessian)
    };
    let Ok(modes) = modes else {
        return false;
    };
    if modes.wavenumbers != freq.wavenumbers
        || modes.rigid != freq.rigid
        || modes.imaginary != freq.imaginary
        || modes.zero_point_energy.to_bits() != freq.zero_point_energy.to_bits()
        || !super::evaluate::normal_modes(&plan.spec, mol, &modes)
            .is_ok_and(|normal| normal == freq.normal_modes)
    {
        return false;
    }
    true
}

fn spectroscopy(
    spec: &qemicore_common::schema::job::JobSpec,
    freq: &qemicore_common::schema::frequency::AnalyticFrequencyBlock,
) -> bool {
    if freq.infrared.is_some() != (spec.engine.ir_response.as_deref() == Some("analytic"))
        || freq.infrared_finite_difference.is_some() != spec.engine.ir_step.is_some()
        || freq.raman.is_some() != spec.engine.raman_step.is_some()
        || freq.spectroscopy_screening_threshold.map(f64::to_bits)
            != (spec.engine.ir_step.is_some() || spec.engine.raman_step.is_some()).then_some(0)
    {
        return false;
    }
    let waves = &freq.wavenumbers;
    let positive = waves.iter().filter(|&&w| w > 0.).count();
    if let Some(ir) = &freq.infrared {
        if ir.response_evaluations != positive
            || ir.origin_bohr.map(f64::to_bits) != [0; 3]
            || ir.modes.len() != waves.len()
            || !ir_bands(waves, &ir.dipole_derivatives_au, &ir.intensities_km_mol)
        {
            return false;
        }
        for (i, &w) in waves.iter().enumerate() {
            let Some(raw) = &ir.modes[i] else {
                if w > 0. {
                    return false;
                }
                continue;
            };
            if w <= 0.
                || raw.iterations > super::response_max_iterations(spec)
                || !raw.relative_residual.is_finite()
                || !(0.0..=super::response_tolerance(spec)).contains(&raw.relative_residual)
                || !raw.energy_derivative.is_finite()
            {
                return false;
            }
            let root_mass = (freq.normal_modes.modes[i].reduced_mass_u
                * qemicore_common::units::ELECTRON_MASSES_PER_U)
                .sqrt();
            let derivative = ir.dipole_derivatives_au[i].expect("bands checked");
            if raw
                .dipole_derivative_au
                .iter()
                .zip(derivative)
                .any(|(&r, d)| !near(r / root_mass, d))
            {
                return false;
            }
        }
    }
    if let Some(ir) = &freq.infrared_finite_difference
        && (Some(ir.step_bohr.to_bits()) != spec.engine.ir_step.map(f64::to_bits)
            || ir.dipole_evaluations != 2 * positive
            || ir.origin_bohr.map(f64::to_bits) != [0; 3]
            || !ir_bands(waves, &ir.dipole_derivatives_au, &ir.intensities_km_mol))
    {
        return false;
    }
    raman(spec, freq)
}

fn raman(
    spec: &qemicore_common::schema::job::JobSpec,
    freq: &qemicore_common::schema::frequency::AnalyticFrequencyBlock,
) -> bool {
    let waves = &freq.wavenumbers;
    let positive = waves.iter().filter(|&&w| w > 0.).count();
    if let Some(r) = &freq.raman {
        let field = spec.engine.raman_field;
        if r.response != super::spectroscopy::raman_label(spec)
            || r.field_au.map(f64::to_bits) != field.map(f64::to_bits)
            || Some(r.step_bohr.to_bits()) != spec.engine.raman_step.map(f64::to_bits)
            || r.scf_evaluations != Some(positive * if field.is_some() { 12 } else { 2 })
            || r.polarizability_evaluations != 2 * positive
            || !ks_raman(spec, freq, r)
            || r.hartree_fock.is_some()
            || !r.max_response_asymmetry_au.is_finite()
            || r.max_response_asymmetry_au < 0.
            || [
                r.polarizability_derivatives_au.len(),
                r.activities_angstrom4_u.len(),
                r.depolarization_ratios.len(),
            ]
            .iter()
            .any(|&n| n != waves.len())
        {
            return false;
        }
        for (i, &w) in waves.iter().enumerate() {
            let (a, activity, ratio) = (
                &r.polarizability_derivatives_au[i],
                r.activities_angstrom4_u[i],
                r.depolarization_ratios[i],
            );
            if w <= 0. {
                if a.is_some() || activity.is_some() || ratio.is_some() {
                    return false;
                }
                continue;
            }
            let (Some(a), Some(activity)) = (a, activity) else {
                return false;
            };
            if a.iter().flatten().any(|v| !v.is_finite())
                || (0..3).any(|j| (0..3).any(|k| a[j][k].to_bits() != a[k][j].to_bits()))
            {
                return false;
            }
            let mean = (a[0][0] + a[1][1] + a[2][2]) / 3.;
            let gamma2 = 0.5
                * ((a[0][0] - a[1][1]).powi(2)
                    + (a[0][0] - a[2][2]).powi(2)
                    + (a[1][1] - a[2][2]).powi(2))
                + 3. * (a[0][1].powi(2) + a[0][2].powi(2) + a[1][2].powi(2));
            let isotropic = 45. * mean * mean;
            let expected =
                (isotropic + 7. * gamma2) * qemicore_common::units::ANGSTROM4_U_PER_AU_RAMAN;
            let denominator = isotropic + 4. * gamma2;
            if !near(expected, activity) || activity < 0. || !denominator.is_finite() {
                return false;
            }
            if denominator > 0. {
                if !ratio.is_some_and(|r| {
                    (0.0..=0.75).contains(&r) && near(r, 0.75 * (4. * gamma2 / denominator))
                }) {
                    return false;
                }
            } else if ratio.is_some() {
                return false;
            }
        }
    }
    true
}

fn ks_raman(
    spec: &qemicore_common::schema::job::JobSpec,
    freq: &qemicore_common::schema::frequency::AnalyticFrequencyBlock,
    raman: &qemicore_common::schema::result::RamanBlock,
) -> bool {
    if !super::kohn_sham(spec) || spec.engine.raman_field.is_some() {
        return raman.kohn_sham.is_none();
    }
    let Some(responses) = &raman.kohn_sham else {
        return false;
    };
    let positive = freq.wavenumbers.iter().filter(|&&w| w > 0.).count();
    if responses.len() != 2 * positive {
        return false;
    }
    let mut asymmetry = 0_f64;
    for response in responses {
        if response.algorithm != crate::ks_response::ALGORITHM
            || response.reference != super::reference_label(spec)
            || response.tolerance.to_bits() != qemicore_scf::cpks::TOLERANCE.to_bits()
            || !response.relative_residual.is_finite()
            || !(0.0..=qemicore_scf::cpks::TOLERANCE).contains(&response.relative_residual)
            || response.raw_au.iter().flatten().any(|v| !v.is_finite())
        {
            return false;
        }
        for i in 0..3 {
            for j in 0..3 {
                asymmetry = asymmetry.max((response.raw_au[i][j] - response.raw_au[j][i]).abs());
            }
        }
    }
    if asymmetry.to_bits() != raman.max_response_asymmetry_au.to_bits() {
        return false;
    }
    let mut pairs = responses.chunks_exact(2);
    for (index, &w) in freq.wavenumbers.iter().enumerate() {
        if w <= 0. {
            continue;
        }
        let Some(pair) = pairs.next() else {
            return false;
        };
        let Some(Some(actual)) = raman.polarizability_derivatives_au.get(index) else {
            return false;
        };
        let root_mass = (freq.normal_modes.modes[index].reduced_mass_u
            * qemicore_common::units::ELECTRON_MASSES_PER_U)
            .sqrt();
        for (i, row) in actual.iter().enumerate() {
            for (j, &value) in row.iter().enumerate() {
                let symmetric = |k: usize| 0.5 * (pair[k].raw_au[i][j] + pair[k].raw_au[j][i]);
                let expected = (symmetric(0) - symmetric(1)) / (2. * raman.step_bohr) / root_mass;
                if !near(value, expected) {
                    return false;
                }
            }
        }
    }
    true
}

fn ir_bands(waves: &[f64], derivatives: &[Option<[f64; 3]>], intensities: &[Option<f64>]) -> bool {
    if derivatives.len() != waves.len() || intensities.len() != waves.len() {
        return false;
    }
    waves
        .iter()
        .zip(derivatives)
        .zip(intensities)
        .all(|((&w, d), i)| {
            if w <= 0. {
                return d.is_none() && i.is_none();
            }
            let (Some(d), Some(i)) = (d, i) else {
                return false;
            };
            *i >= 0.
                && d.iter().all(|v| v.is_finite())
                && near(
                    *i,
                    qemicore_common::units::KM_MOL_PER_AU_IR * d.iter().map(|v| v * v).sum::<f64>(),
                )
        })
}

fn near(a: f64, b: f64) -> bool {
    a.is_finite() && b.is_finite() && (a - b).abs() <= 1e-12 * a.abs().max(b.abs()).max(1.)
}
