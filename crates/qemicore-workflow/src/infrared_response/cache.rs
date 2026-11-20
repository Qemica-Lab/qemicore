//! Semantic freshness checks for native analytic IR cache hits.
use super::molecular;
use qemicore_common::{
    schema::{
        plan::PlanDocument,
        result::{AnalyticInfraredBlock, CalcResult, FrequencyBlock, NormalModesBlock, Status},
    },
    units::{ELECTRON_MASSES_PER_U, KM_MOL_PER_AU_IR},
};

pub(crate) fn is_current(result: &CalcResult, plan: Option<&PlanDocument>) -> bool {
    let Some(plan) = plan else {
        return result
            .freq
            .as_ref()
            .is_none_or(|f| f.infrared_analytic.is_none());
    };
    let Some(freq) = result.freq.as_ref() else {
        return false;
    };
    let (Some(ir), Some(normal)) = (&freq.infrared_analytic, &freq.normal_modes) else {
        return false;
    };
    if !super::requested(&plan.spec)
        || result.run.id != plan.run_id
        || !result.diag.converged
        || result.status == Status::Fail
        || freq.infrared.is_some()
        || ir.algorithm != super::algorithm(&plan.spec)
        || ir.reference != super::reference_label(&plan.spec)
        || ir.reference_convention.as_deref() != super::reference_convention(&plan.spec)
        || ir.basis != plan.basis.name
        || ir.screening_threshold.to_bits() != 0.0_f64.to_bits()
        || ir.reference_convergence.to_bits() != molecular::CONVERGENCE.to_bits()
        || ir.reference_max_iterations != molecular::MAX_SCF_ITERATIONS
        || ir.reference_linear_dependency_threshold.to_bits()
            != molecular::LINEAR_DEPENDENCY_THRESHOLD.to_bits()
        || ir.response_tolerance.to_bits() != super::response_tolerance(&plan.spec).to_bits()
        || ir.origin_bohr.map(f64::to_bits) != [0; 3]
        || freq.wavenumbers.iter().any(|w| !w.is_finite())
    {
        return false;
    }
    let count = freq.wavenumbers.iter().filter(|&&w| w > 0.).count();
    if super::kohn_sham(&plan.spec) {
        let Some(ks) = &ir.kohn_sham else {
            return false;
        };
        let Ok(expected) = super::ks::metadata(&plan.spec, ks.grid_points) else {
            return false;
        };
        let Ok(grid) = crate::settings::resolve_grid(Some(&ks.grid)) else {
            return false;
        };
        let Ok(maximum) = grid.max_points(normal.symbols.len()) else {
            return false;
        };
        if *ks != expected
            || if count > 0 {
                !ks.grid_points.is_some_and(|p| p > 0 && p <= maximum)
            } else {
                ks.grid_points.is_some()
            }
        {
            return false;
        }
    } else if ir.kohn_sham.is_some() {
        return false;
    }
    if (super::unrestricted(&plan.spec)
        || super::restricted_open(&plan.spec)
        || super::kohn_sham(&plan.spec))
        && count > 0
    {
        if !ir
            .primary_density_max_difference
            .is_some_and(|d| d.is_finite() && (0.0..=super::PRIMARY_DENSITY_TOLERANCE).contains(&d))
            || !ir.primary_energy_difference_hartree.is_some_and(|d| {
                d.is_finite()
                    && (0.0..=super::PRIMARY_ENERGY_TOLERANCE).contains(&d)
                    && ir
                        .reference_energy_hartree
                        .is_some_and(|e| near(d, (e - result.energy.scf).abs()))
            })
        {
            return false;
        }
    } else if ir.primary_density_max_difference.is_some()
        || ir.primary_energy_difference_hartree.is_some()
    {
        return false;
    }
    if ir.response_evaluations != count
        || ir.scf_evaluations != usize::from(count > 0)
        || if count > 0 {
            !ir.reference_energy_hartree.is_some_and(f64::is_finite)
                || !ir
                    .reference_iterations
                    .is_some_and(|n| (1..=molecular::MAX_SCF_ITERATIONS).contains(&n))
        } else {
            ir.reference_energy_hartree.is_some() || ir.reference_iterations.is_some()
        }
    {
        return false;
    }
    geometry_matches(normal, plan) && bands_match(freq, ir, normal)
}

fn geometry_matches(normal: &NormalModesBlock, plan: &PlanDocument) -> bool {
    let Ok(mol) = crate::settings::molecule_of(&plan.spec) else {
        return false;
    };
    let Ok(masses) = qemicore_mol::molecule::masses_u(
        &mol,
        plan.spec
            .engine
            .thermo
            .as_ref()
            .and_then(|t| t.masses_u.as_deref()),
    ) else {
        return false;
    };
    if normal.masses_u != masses
        || normal.symbols.len() != mol.len()
        || normal.geometry_bohr.len() != mol.len()
        || normal.modes.len() > 3 * mol.len()
    {
        return false;
    }
    for (i, atom) in mol.atoms.iter().enumerate() {
        if !atom.symbol().is_ok_and(|s| s == normal.symbols[i])
            || normal.geometry_bohr[i].map(f64::to_bits)
                != [atom.position.x, atom.position.y, atom.position.z].map(f64::to_bits)
        {
            return false;
        }
    }
    normal.modes.iter().all(|m| {
        let norm: f64 = m.displacements.iter().flatten().map(|v| v * v).sum();
        let mass: f64 = m
            .displacements
            .iter()
            .zip(&masses)
            .map(|(d, m)| m * d.iter().map(|v| v * v).sum::<f64>())
            .sum();
        m.displacements.len() == mol.len()
            && norm.is_finite()
            && (norm - 1.).abs() <= 1e-8
            && m.reduced_mass_u.is_finite()
            && m.reduced_mass_u > 0.
            && near(mass, m.reduced_mass_u)
    })
}

fn bands_match(
    freq: &FrequencyBlock,
    ir: &AnalyticInfraredBlock,
    normal: &NormalModesBlock,
) -> bool {
    let n = freq.wavenumbers.len();
    if [
        ir.modes.len(),
        ir.dipole_derivatives_au.len(),
        ir.intensities_km_mol.len(),
        normal.modes.len(),
    ]
    .iter()
    .any(|&len| len != n)
    {
        return false;
    }
    for i in 0..n {
        let (raw, derivative, intensity) = (
            &ir.modes[i],
            ir.dipole_derivatives_au[i],
            ir.intensities_km_mol[i],
        );
        if freq.wavenumbers[i] <= 0. {
            if raw.is_some() || derivative.is_some() || intensity.is_some() {
                return false;
            }
            continue;
        }
        let (Some(raw), Some(derivative), Some(intensity)) = (raw, derivative, intensity) else {
            return false;
        };
        let max_iterations = if ir.kohn_sham.is_some() {
            qemicore_scf::cpks::MAX_ITERATIONS
        } else {
            qemicore_scf::cphf::MAX_ITERATIONS
        };
        if raw.iterations > max_iterations
            || !raw.relative_residual.is_finite()
            || !(0.0..=ir.response_tolerance).contains(&raw.relative_residual)
            || !raw.energy_derivative.is_finite()
            || !intensity.is_finite()
            || intensity < 0.
            || raw
                .dipole_derivative_au
                .iter()
                .chain(&derivative)
                .any(|v| !v.is_finite())
        {
            return false;
        }
        let root_mass = (normal.modes[i].reduced_mass_u * ELECTRON_MASSES_PER_U).sqrt();
        if raw
            .dipole_derivative_au
            .iter()
            .zip(derivative)
            .any(|(&r, d)| !near(r / root_mass, d))
        {
            return false;
        }
        let expected = KM_MOL_PER_AU_IR * derivative.iter().map(|d| d * d).sum::<f64>();
        if !near(expected, intensity) {
            return false;
        }
    }
    true
}

fn near(a: f64, b: f64) -> bool {
    a.is_finite() && b.is_finite() && (a - b).abs() <= 1e-12 * a.abs().max(b.abs()).max(1.)
}
