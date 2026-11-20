use super::*;
use crate::{isotope_species, isotope_spectra as isotope};
use qemicore_common::units;
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_tensor::dense::Matrix;

mod admission;
mod consistency;

fn settings() -> Settings {
    Settings {
        conditions: rrho::Conditions::default(),
        hessian_relative_tolerance: 1e-10,
        frequency_tolerance_cm1: 1e-5,
        inertia_relative_tolerance: 1e-10,
        energy_tolerance_hartree: 1e-9,
        entropy_tolerance_hartree_per_kelvin: 1e-10,
        max_symmetry_work: 10_000_000,
    }
}
fn group_settings() -> proper_symmetry::Settings {
    proper_symmetry::Settings {
        rms_tolerance_bohr: 1e-7,
        max_search_nodes: 1_000_000,
        max_group_order: 64,
        max_group_products: 4096,
    }
}
fn spectrum_settings() -> isotope::Settings {
    isotope::Settings {
        max_isotopologues: 65536,
        max_mode_work: u64::MAX,
    }
}
fn molecule(sites: &[(u32, [f64; 3])]) -> Molecule {
    let electrons: u32 = sites.iter().map(|a| a.0).sum();
    Molecule::new(
        sites
            .iter()
            .map(|&(z, p)| Atom {
                z,
                position: Point::bohr(p[0], p[1], p[2]),
            })
            .collect(),
        0,
        1 + electrons % 2,
    )
    .unwrap()
}
fn spectrum(mol: &Molecule, hessian: &Matrix<f64>) -> Spectrum {
    isotope::run(
        &Ctx::new(),
        mol,
        hessian,
        &vec![[[0.; 3]; 3]; mol.len()],
        spectrum_settings(),
    )
    .unwrap()
}
fn group(source: &Spectrum) -> proper_symmetry::Group {
    proper_symmetry::run(&Ctx::new(), source.molecule(), group_settings()).unwrap()
}
fn species<'a>(source: &'a Spectrum, group: &'a proper_symmetry::Group) -> Partition<'a> {
    isotope_species::run(
        &Ctx::new(),
        group,
        source.mixture(),
        isotope_species::Settings {
            max_action_applications: 1_000_000,
        },
    )
    .unwrap()
}
fn hydrogen(k: f64) -> Spectrum {
    let mol = molecule(&[(1, [0., 0., -1.]), (1, [0., 0., 1.])]);
    spectrum(&mol, &springs(&mol, k))
}
fn water() -> Molecule {
    molecule(&[(8, [0., 0., 0.]), (1, [1., 1., 0.]), (1, [-1., 1., 0.])])
}
fn methane() -> Molecule {
    molecule(&[
        (6, [0., 0., 0.]),
        (1, [1., 1., 1.]),
        (1, [1., -1., -1.]),
        (1, [-1., 1., -1.]),
        (1, [-1., -1., 1.]),
    ])
}
// Analytic stationary Hessian of sum_ij k/2*(|r_i-r_j|-r0_ij)^2.
// This complete central-force network has exact translation/rotation zero modes.
fn springs(mol: &Molecule, k: f64) -> Matrix<f64> {
    let mut h = Matrix::zeros(3 * mol.len(), 3 * mol.len());
    for i in 0..mol.len() {
        for j in 0..i {
            let a = mol.atoms[i].position;
            let b = mol.atoms[j].position;
            let d = [a.x - b.x, a.y - b.y, a.z - b.z];
            let norm = d[0].hypot(d[1]).hypot(d[2]);
            let u = d.map(|x| x / norm);
            for a in 0..3 {
                for b in 0..3 {
                    let value = k * u[a] * u[b];
                    for (row, col, sign) in [(i, i, 1.), (j, j, 1.), (i, j, -1.), (j, i, -1.)] {
                        h.set(
                            3 * row + a,
                            3 * col + b,
                            h.get(3 * row + a, 3 * col + b) + sign * value,
                        );
                    }
                }
            }
        }
    }
    h
}
fn close(a: f64, b: f64, tolerance: f64) {
    assert!(a.is_finite() && b.is_finite());
    assert!(
        (a - b).abs() <= tolerance * a.abs().max(b.abs()).max(1e-12),
        "{a:e} != {b:e}"
    );
}
fn bits(c: &rrho::Thermochemistry) -> Vec<u64> {
    let mut values = vec![
        c.zero_point_energy,
        c.thermal_energy,
        c.enthalpy,
        c.gibbs,
        c.entropy.translational,
        c.entropy.rotational,
        c.entropy.vibrational,
        c.entropy.electronic,
    ];
    values.extend(c.inertia);
    values.extend(&c.low_frequencies);
    values.into_iter().map(f64::to_bits).collect()
}
fn native_parity(source: &Spectrum, actual: &Thermochemistry<'_>) {
    for (i, c) in actual.components().iter().enumerate() {
        let expected = rrho::run_with_masses(
            &Ctx::new(),
            source.molecule(),
            &source.components()[i].vibrations.wavenumbers,
            source.molecule().multiplicity,
            actual.settings().conditions,
            &source.mixture().isotopologues()[i].masses_u,
        )
        .unwrap();
        assert_eq!(bits(c), bits(&expected));
        assert_eq!(c.shape, expected.shape);
        assert_eq!(c.symmetry_number, expected.symmetry_number);
        assert_eq!(c.conditions, expected.conditions);
        assert_eq!(c.entropy_model, expected.entropy_model);
    }
}

#[test]
fn hydrogen_matches_independent_mass_rotor_oscillator_and_species_mixing_formulas() {
    let source = hydrogen(0.02);
    let group = group(&source);
    let part = species(&source, &group);
    let result = run(&Ctx::new(), &source, &part, settings()).unwrap();
    assert_eq!(result.shape(), rrho::Shape::Linear);
    assert_eq!(
        result
            .components()
            .iter()
            .map(|c| c.symmetry_number)
            .collect::<Vec<_>>(),
        [Some(2), Some(1), Some(1), Some(2)]
    );
    assert_eq!(result.model_checks().len(), 3);
    assert_eq!(
        result.model_checks()[2].operation,
        ModelOperation::LinearKernel
    );
    assert!(std::ptr::eq(result.source(), &raw const source));
    assert!(std::ptr::eq(result.partition(), &raw const part));
    let temperature = settings().conditions.temperature;
    let kb = BOLTZMANN_HARTREE_PER_KELVIN;
    let kt = kb * temperature;
    let mut energies = Vec::new();
    let mut entropies = Vec::new();
    for (i, (a, c)) in source
        .mixture()
        .isotopologues()
        .iter()
        .zip(result.components())
        .enumerate()
    {
        let m1 = a.masses_u[0] * units::ELECTRON_MASSES_PER_U;
        let m2 = a.masses_u[1] * units::ELECTRON_MASSES_PER_U;
        let mu = m1 * m2 / (m1 + m2);
        let quantum = (0.02 / mu).sqrt();
        let x = quantum / kt;
        let zpe = 0.5 * quantum;
        let internal = zpe + 2.5 * kt + quantum / x.exp_m1();
        let enthalpy = internal + kt;
        let sigma = if i == 0 || i == 3 { 2. } else { 1. };
        let rotational = kb * ((2. * mu * 4. * kt / sigma).ln() + 1.);
        let vibrational = kb * (x / x.exp_m1() - (-(-x).exp_m1()).ln());
        // Independent SI Sackur-Tetrode expression, not the native a.u. route.
        let k_si = 1.380_649e-23;
        let h_si: f64 = 6.626_070_15e-34;
        let mass_si = (m1 + m2) * units::KILOGRAMS_PER_ELECTRON_MASS;
        let qtrans = (std::f64::consts::TAU * mass_si * k_si * temperature).powf(1.5)
            / h_si.powi(3)
            * (k_si * temperature / settings().conditions.pressure);
        let translational = k_si * (qtrans.ln() + 2.5) / units::JOULES_PER_HARTREE;
        close(c.zero_point_energy, zpe, 1e-11);
        close(c.thermal_energy, internal, 1e-11);
        close(c.enthalpy, enthalpy, 1e-11);
        close(c.entropy.rotational, rotational, 1e-11);
        close(c.entropy.vibrational, vibrational, 1e-10);
        close(c.entropy.translational, translational, 2e-9);
        energies.push(a.probability * enthalpy);
        entropies.push(a.probability * (translational + rotational + vibrational));
    }
    let p = 99.9855_f64 / 100.;
    let q = 0.0145_f64 / 100.;
    let mixing =
        -kb * (p * p * (p * p).ln() + 2. * p * q * (2. * p * q).ln() + q * q * (q * q).ln());
    let actual = result.corrections();
    close(actual.entropy.mixing, mixing, 2e-13);
    close(actual.enthalpy, reduce::sum(&energies), 1e-11);
    close(
        actual.entropy.total(),
        reduce::sum(&entropies) + mixing,
        2e-9,
    );
    close(
        actual.gibbs,
        actual.enthalpy - temperature * actual.entropy.total(),
        1e-15,
    );
    let wrong = -kb
        * source
            .mixture()
            .isotopologues()
            .iter()
            .map(|a| a.probability * a.probability.ln())
            .sum::<f64>();
    close(wrong - mixing, 2. * p * q * kb * 2_f64.ln(), 1e-11);
    native_parity(&source, &result);
}

#[test]
fn ideal_species_partial_pressures_reproduce_total_mixture_entropy_and_gibbs() {
    let source = hydrogen(0.02);
    let group = group(&source);
    let part = species(&source, &group);
    let result = run(&Ctx::new(), &source, &part, settings()).unwrap();
    let mut entropy = Vec::new();
    let mut gibbs = Vec::new();
    for orbit in part.orbits() {
        let i = orbit.representative;
        let conditions = rrho::Conditions {
            pressure: orbit.probability * settings().conditions.pressure,
            ..settings().conditions
        };
        let pure = rrho::run_with_masses(
            &Ctx::new(),
            source.molecule(),
            &source.components()[i].vibrations.wavenumbers,
            1,
            conditions,
            &source.mixture().isotopologues()[i].masses_u,
        )
        .unwrap();
        entropy.push(orbit.probability * pure.entropy.total());
        gibbs.push(orbit.probability * pure.gibbs);
    }
    close(
        result.corrections().entropy.total(),
        reduce::sum(&entropy),
        3e-14,
    );
    close(result.corrections().gibbs, reduce::sum(&gibbs), 3e-14);
}

#[test]
fn nonlinear_water_methane_and_degenerate_modes_retain_actual_component_divisors() {
    for mol in [water(), methane()] {
        let source = spectrum(&mol, &springs(&mol, 0.02));
        let group = group(&source);
        let part = species(&source, &group);
        let result = run(&Ctx::new(), &source, &part, settings()).unwrap();
        assert_eq!(result.shape(), rrho::Shape::Nonlinear);
        assert_eq!(result.model_checks().len(), group.operations().len());
        assert_eq!(result.agreement().len(), part.orbits().len());
        for (c, a) in result.components().iter().zip(part.assignments()) {
            assert_eq!(
                c.symmetry_number,
                Some(u32::try_from(a.stabilizer_operations.len()).unwrap())
            );
        }
        for check in result.model_checks() {
            assert!(check.hessian_relative_residual <= settings().hessian_relative_tolerance);
            assert!(check.geometry_rms_error_bohr <= group_settings().rms_tolerance_bohr);
        }
        native_parity(&source, &result);
    }
}

#[test]
fn atoms_have_no_rotational_divisor_and_monoisotopic_mixing_is_exact_zero() {
    for z in [1, 4] {
        let mol = molecule(&[(z, [0., 0., 0.])]);
        let source = spectrum(&mol, &Matrix::zeros(3, 3));
        let group = group(&source);
        let part = species(&source, &group);
        let result = run(&Ctx::new(), &source, &part, settings()).unwrap();
        assert_eq!(result.model_checks().len(), 3);
        assert_eq!(
            result.model_checks()[1].operation,
            ModelOperation::AtomicKernel(0)
        );
        assert_eq!(
            result.model_checks()[2].operation,
            ModelOperation::AtomicKernel(1)
        );
        assert!(
            result
                .components()
                .iter()
                .all(|c| c.symmetry_number.is_none())
        );
        if z == 4 {
            assert_eq!(
                result.corrections().entropy.mixing.to_bits(),
                0_f64.to_bits()
            );
        } else {
            let p = 99.9855_f64 / 100.;
            let q = 0.0145_f64 / 100.;
            close(
                result.corrections().entropy.mixing,
                -BOLTZMANN_HARTREE_PER_KELVIN * (p * p.ln() + q * q.ln()),
                1e-14,
            );
            close(
                result.corrections().entropy.components.electronic,
                BOLTZMANN_HARTREE_PER_KELVIN * 2_f64.ln(),
                1e-14,
            );
        }
        native_parity(&source, &result);
    }
}

#[test]
fn existing_empirical_conditions_and_signed_mode_exclusion_are_preserved() {
    for (k, conditions) in [
        (
            0.000_002,
            rrho::Conditions {
                temperature: 450.,
                pressure: 250_000.,
                frequency_scale: 0.9,
                zpe_scale: Some(0.8),
                thermal_scale: Some(1.1),
                entropy_scale: Some(0.7),
                entropy_model: rrho::EntropyModel::QuasiRrho,
                ..rrho::Conditions::default()
            },
        ),
        (-0.02, rrho::Conditions::default()),
    ] {
        let source = hydrogen(k);
        let group = group(&source);
        let part = species(&source, &group);
        let original: Vec<_> = source
            .components()
            .iter()
            .map(|c| c.vibrations.wavenumbers.clone())
            .collect();
        let settings = Settings {
            conditions,
            ..settings()
        };
        let result = run(&Ctx::new(), &source, &part, settings).unwrap();
        native_parity(&source, &result);
        for (c, w) in source.components().iter().zip(original) {
            assert_eq!(c.vibrations.wavenumbers, w);
        }
        if k < 0. {
            assert_eq!(
                result.corrections().zero_point_energy.to_bits(),
                0_f64.to_bits()
            );
        } else {
            assert!(
                result
                    .components()
                    .iter()
                    .all(|c| !c.low_frequencies.is_empty())
            );
        }
    }
}

#[test]
fn nonfinite_and_underflowing_weighted_contributions_are_not_silently_discarded() {
    assert_eq!(
        weight(f64::from_bits(1), 0.5).unwrap_err().code(),
        "NUMERIC"
    );
    assert_eq!(weight(f64::MAX, 2.).unwrap_err().code(), "NUMERIC");
    assert_eq!(finite(f64::NAN).unwrap_err().code(), "NUMERIC");
    assert_eq!(weight(0.25, -2.).unwrap().to_bits(), (-0.5_f64).to_bits());
    assert_eq!(weight(0.25, 0.).unwrap().to_bits(), 0_f64.to_bits());
}
