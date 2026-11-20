use super::*;
use crate::isotope_spectra as isotope;
use qemicore_common::{
    ctx::{Progress, ProgressSink},
    units::{self, Energy},
};
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_tensor::dense::Matrix;
use std::sync::Arc;

fn conditions() -> Settings {
    Settings {
        incident_energy: Energy::hartree(0.1),
        thermal_energy: Energy::hartree(0.001),
    }
}

fn source(k: f64) -> IsotopeSpectrum {
    let (mol, h, g) = isotope::tests::diatomic(k);
    isotope::run(
        &Ctx::new(),
        &mol,
        &h,
        &g,
        isotope::Settings {
            max_isotopologues: 4,
            max_mode_work: 864,
        },
    )
    .unwrap()
}

fn gradient() -> Vec<PolarizabilityGradient> {
    [-1., 1.]
        .map(|sign| {
            std::array::from_fn(|a| {
                std::array::from_fn(|i| {
                    std::array::from_fn(|j| if a == 2 && i == j { sign } else { 0. })
                })
            })
        })
        .to_vec()
}

fn relative(a: f64, b: f64, tolerance: f64) {
    assert!(a.is_finite() && b.is_finite());
    assert!(
        (a - b).abs() <= tolerance * b.abs().max(1e-300),
        "{a:e} != {b:e}"
    );
}

#[test]
fn every_isotope_matches_independent_reduced_mass_activity_and_si_cross_sections() {
    let source = source(0.35);
    let gradient = gradient();
    let settings = conditions();
    let ctx = Ctx::new();
    let spectrum = run(&ctx, &source, &gradient, settings).unwrap();
    assert!(std::ptr::eq(spectrum.source(), &raw const source));
    assert_eq!(spectrum.polarizability_gradient(), gradient);
    assert_eq!(spectrum.settings(), settings);
    assert_eq!(spectrum.components().len(), 4);
    assert_eq!(spectrum.sticks().len(), 4);
    let h_si = 6.626_070_15e-34;
    let c_si = 299_792_458.;
    let u_si = units::KILOGRAMS_PER_ELECTRON_MASS * units::ELECTRON_MASSES_PER_U;
    let laser_m = settings.incident_energy.as_hartree() * units::JOULES_PER_HARTREE / (h_si * c_si);
    for (index, (assignment, component)) in source
        .mixture()
        .isotopologues()
        .iter()
        .zip(spectrum.components())
        .enumerate()
    {
        let m = &assignment.masses_u;
        let mu = m[0] * m[1] / (m[0] + m[1]) * units::ELECTRON_MASSES_PER_U;
        let frequency = (0.35 / mu).sqrt() * units::WAVENUMBERS_PER_HARTREE;
        let activity = 45. / mu * units::ANGSTROM4_U_PER_AU_RAMAN;
        relative(component.raman.activities[0].unwrap(), activity, 2e-12);
        assert_eq!(
            component.raman.depolarization_ratios[0].unwrap().to_bits(),
            0.0_f64.to_bits()
        );
        assert_eq!(component.raman.evaluations, 0);
        let stick = spectrum
            .sticks()
            .iter()
            .find(|s| s.isotopologue == index)
            .unwrap();
        relative(stick.wavenumber_cm1, frequency, 2e-12);
        let n = 1.
            / ((h_si * c_si * 100. * frequency
                / (settings.thermal_energy.as_hartree() * units::JOULES_PER_HARTREE))
                .exp()
                - 1.);
        let line = component.cross_sections.lines[0].unwrap();
        for (raw, weighted, scattered_m, population) in [
            (
                line.stokes.unwrap(),
                stick.weighted.stokes.unwrap(),
                laser_m - 100. * frequency,
                n + 1.,
            ),
            (
                line.anti_stokes,
                stick.weighted.anti_stokes,
                laser_m + 100. * frequency,
                n,
            ),
        ] {
            let si = 2. * std::f64::consts::PI.powi(2) * h_si / (45. * c_si) * scattered_m.powi(4)
                / (100. * frequency)
                * (activity * 1e-40 / u_si)
                * population;
            relative(
                raw.power_bohr2_sr * units::METRES_PER_BOHR.powi(2),
                si,
                2e-9,
            );
            relative(
                raw.photon_bohr2_sr * units::METRES_PER_BOHR.powi(2),
                si * laser_m / scattered_m,
                2e-9,
            );
            assert_eq!(weighted.scattered_energy, raw.scattered_energy);
            assert_eq!(
                weighted.power_bohr2_sr.to_bits(),
                (assignment.probability * raw.power_bohr2_sr).to_bits()
            );
            assert_eq!(
                weighted.photon_bohr2_sr.to_bits(),
                (assignment.probability * raw.photon_bohr2_sr).to_bits()
            );
        }
    }
    assert!(
        spectrum
            .sticks()
            .windows(2)
            .all(|s| s[0].wavenumber_cm1 < s[1].wavenumber_cm1)
    );
    assert_eq!(ctx.memory().used(), spectrum.quote().required_bytes);
    drop(spectrum);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn common_tensor_contractions_match_independent_displaced_linear_polarizabilities() {
    let source = source(0.35);
    let mut gradient = gradient();
    for (atom, g) in gradient.iter_mut().enumerate() {
        let sign = if atom == 0 { -1. } else { 1. };
        g[2] = [
            [sign * 2., sign * 0.3, sign * 0.5],
            [sign * 0.3, -sign, sign * 0.8],
            [sign * 0.5, sign * 0.8, sign * 3.],
        ];
    }
    let ctx = Ctx::new();
    let spectrum = run(&ctx, &source, &gradient, conditions()).unwrap();
    for (component, base) in spectrum.components().iter().zip(source.components()) {
        let expected =
            vibrations::raman(&ctx, source.molecule(), &base.vibrations, 1e-3, |_, mol| {
                let mut tensor = [[0.; 3]; 3];
                for (a, atom) in mol.atoms.iter().enumerate() {
                    let xyz = [atom.position.x, atom.position.y, atom.position.z];
                    for (i, row) in tensor.iter_mut().enumerate() {
                        for (j, value) in row.iter_mut().enumerate() {
                            for (axis, &x) in xyz.iter().enumerate() {
                                *value += gradient[a][axis][i][j] * x;
                            }
                        }
                    }
                }
                Ok(tensor)
            })
            .unwrap();
        for (a, b) in component.raman.polarizability_derivatives[0]
            .unwrap()
            .iter()
            .flatten()
            .zip(
                expected.polarizability_derivatives[0]
                    .unwrap()
                    .iter()
                    .flatten(),
            )
        {
            relative(*a, *b, 1e-9);
        }
        relative(
            component.raman.activities[0].unwrap(),
            expected.activities[0].unwrap(),
            1e-9,
        );
        relative(
            component.raman.depolarization_ratios[0].unwrap(),
            expected.depolarization_ratios[0].unwrap(),
            1e-9,
        );
    }
}

#[test]
fn dark_nonpositive_atomic_closed_and_zero_temperature_channels_keep_native_semantics() {
    let positive = source(0.35);
    let dark = run(
        &Ctx::new(),
        &positive,
        &vec![[[[0.; 3]; 3]; 3]; 2],
        conditions(),
    )
    .unwrap();
    assert_eq!(dark.sticks().len(), 4);
    assert!(
        dark.components()
            .iter()
            .all(|c| c.raman.depolarization_ratios[0].is_none())
    );
    assert!(
        dark.sticks()
            .iter()
            .all(|s| s.weighted.stokes.unwrap().power_bohr2_sr.to_bits() == 0.0_f64.to_bits())
    );
    let negative = source(-0.35);
    let absent = run(&Ctx::new(), &negative, &gradient(), conditions()).unwrap();
    assert!(absent.sticks().is_empty());
    assert!(
        absent
            .components()
            .iter()
            .all(|c| c.raman.activities == vec![None] && c.cross_sections.lines == vec![None])
    );
    let cold = Settings {
        incident_energy: Energy::hartree(1e-5),
        thermal_energy: Energy::hartree(0.),
    };
    let spectrum = run(&Ctx::new(), &positive, &gradient(), cold).unwrap();
    for line in spectrum.sticks() {
        assert!(line.weighted.stokes.is_none());
        assert_eq!(
            line.weighted.anti_stokes.power_bohr2_sr.to_bits(),
            0.0_f64.to_bits()
        );
    }
    let mol = Molecule::new(
        vec![Atom::new("He", Point::bohr(0., 0., 0.)).unwrap()],
        0,
        1,
    )
    .unwrap();
    let atom = isotope::run(
        &Ctx::new(),
        &mol,
        &Matrix::zeros(3, 3),
        &[[[0.; 3]; 3]],
        isotope::Settings {
            max_isotopologues: 2,
            max_mode_work: 54,
        },
    )
    .unwrap();
    let atomic = run(&Ctx::new(), &atom, &[[[[0.; 3]; 3]; 3]], conditions()).unwrap();
    assert_eq!(atomic.components().len(), 2);
    assert!(atomic.sticks().is_empty());
    assert!(run(&Ctx::new(), &atom, &[[[[f64::NAN; 3]; 3]; 3]], conditions()).is_err());
}

#[test]
fn malformed_gradients_conditions_and_numeric_overflow_are_refused_without_leaks() {
    let source = source(0.35);
    let ctx = Ctx::new();
    for case in 0..5 {
        let mut g = gradient();
        let mut settings = conditions();
        match case {
            0 => {
                g.pop();
            }
            1 => g[0][0][0][1] = 1.,
            2 => g[0][0][0][0] = f64::NAN,
            3 => settings.incident_energy = Energy::hartree(0.),
            _ => settings.thermal_energy = Energy::hartree(-1.),
        }
        assert_eq!(
            run(&ctx, &source, &g, settings).unwrap_err().code(),
            "INVALID_INPUT"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
    let g = [-1., 1.].map(|s| [[[s * f64::MAX; 3]; 3]; 3]);
    assert_eq!(
        run(&ctx, &source, &g, conditions()).unwrap_err().code(),
        "NUMERIC"
    );
    assert_eq!(ctx.memory().used(), 0);
    let channel = scattering::Channel {
        scattered_energy: Energy::hartree(1.),
        power_bohr2_sr: f64::MIN_POSITIVE,
        photon_bohr2_sr: 0.,
    };
    let line = scattering::Line {
        stokes: Some(channel),
        anti_stokes: channel,
    };
    assert_eq!(
        weight(line, f64::MIN_POSITIVE).unwrap_err().code(),
        "NUMERIC"
    );
}

#[test]
fn stokes_opening_is_decided_per_isotope_not_at_an_averaged_frequency() {
    let source = source(0.35);
    let min = source.sticks().first().unwrap().wavenumber_cm1;
    let max = source.sticks().last().unwrap().wavenumber_cm1;
    let incident = 0.5 * (min + max) / units::WAVENUMBERS_PER_HARTREE;
    let settings = Settings {
        incident_energy: Energy::hartree(incident),
        ..conditions()
    };
    let spectrum = run(&Ctx::new(), &source, &gradient(), settings).unwrap();
    assert!(
        spectrum
            .sticks()
            .iter()
            .any(|s| s.weighted.stokes.is_none())
    );
    assert!(
        spectrum
            .sticks()
            .iter()
            .any(|s| s.weighted.stokes.is_some())
    );
    for stick in spectrum.sticks() {
        let mode = stick.wavenumber_cm1 / units::WAVENUMBERS_PER_HARTREE;
        assert_eq!(stick.weighted.stokes.is_some(), incident > mode);
        if let Some(channel) = stick.weighted.stokes {
            relative(
                channel.scattered_energy.as_hartree(),
                incident - mode,
                1e-12,
            );
            relative(
                channel.photon_bohr2_sr / channel.power_bohr2_sr,
                incident / (incident - mode),
                1e-12,
            );
        }
    }
}

#[test]
fn additional_exact_short_occupied_and_retained_quotas_are_separate_from_source() {
    let source = source(0.35);
    let request = isotope::Settings {
        max_isotopologues: 4,
        max_mode_work: 864,
    };
    assert_eq!(
        quote_request(&[1, 17], request).unwrap(),
        quote(&source).unwrap()
    );
    assert!(
        quote_request(
            &[1, 17],
            isotope::Settings {
                max_mode_work: 863,
                ..request
            }
        )
        .is_err()
    );
    assert!(quote_request(&[19], request).is_err());
    let bytes = quote(&source).unwrap().required_bytes;
    let exact = Ctx::new().with_memory_limit(bytes);
    let result = run(&exact, &source, &gradient(), conditions()).unwrap();
    assert_eq!(exact.memory().used(), bytes);
    assert_eq!(
        run(&exact, &source, &gradient(), conditions())
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    drop(result);
    assert_eq!(exact.memory().used(), 0);
    let owner = exact.reserve_memory(1).unwrap();
    assert_eq!(
        run(&exact, &source, &gradient(), conditions())
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    drop(owner);
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert_eq!(
        run(&short, &source, &gradient(), conditions())
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);
    let source_bytes = source.quote().required_bytes;
    let shared = Ctx::new().with_memory_limit(source_bytes + bytes);
    let (mol, h, dipole) = isotope::tests::diatomic(0.35);
    let retained_source = isotope::run(
        &shared,
        &mol,
        &h,
        &dipole,
        isotope::Settings {
            max_isotopologues: 4,
            max_mode_work: 864,
        },
    )
    .unwrap();
    assert_eq!(shared.memory().used(), source_bytes);
    let retained_raman = run(&shared, &retained_source, &gradient(), conditions()).unwrap();
    assert_eq!(shared.memory().used(), source_bytes + bytes);
    drop(retained_raman);
    assert_eq!(shared.memory().used(), source_bytes);
    drop(retained_source);
    assert_eq!(shared.memory().used(), 0);
}

struct CancelAt {
    ctx: Ctx,
    suffix: &'static str,
    index: Option<u64>,
}
impl ProgressSink for CancelAt {
    fn emit(&self, event: &Progress) {
        if event.stage.ends_with(self.suffix) && event.iteration == self.index {
            self.ctx.cancel_token().cancel();
        }
    }
}

#[test]
fn cancellation_at_entry_members_native_channels_and_final_return_releases_output() {
    let source = source(0.35);
    let ctx = Ctx::new();
    ctx.cancel_token().cancel();
    assert_eq!(
        run(&ctx, &source, &gradient(), conditions())
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    for (suffix, index) in [
        ("isotope-raman", Some(0)),
        ("isotope-raman", Some(2)),
        ("raman-intensity", None),
        ("isotope-raman", Some(4)),
    ] {
        let ctx = Ctx::new();
        let sink = CancelAt {
            ctx: ctx.clone(),
            suffix,
            index,
        };
        let ctx = ctx.with_progress(Arc::new(sink));
        assert_eq!(
            run(&ctx, &source, &gradient(), conditions())
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn one_two_and_eight_workers_preserve_every_component_and_channel_bit() {
    let source = source(0.35);
    let g = gradient();
    let reference = run(&Ctx::new(), &source, &g, conditions()).unwrap();
    for workers in [1, 2, 8] {
        std::thread::scope(|scope| {
            let handles: Vec<_> = (0..workers)
                .map(|_| scope.spawn(|| run(&Ctx::new(), &source, &g, conditions()).unwrap()))
                .collect();
            for handle in handles {
                let actual = handle.join().unwrap();
                assert_eq!(actual.components(), reference.components());
                assert_eq!(actual.sticks(), reference.sticks());
            }
        });
    }
}

fn transform_gradient(
    g: &[PolarizabilityGradient],
    order: &[usize],
    r: [[f64; 3]; 3],
) -> Vec<PolarizabilityGradient> {
    order
        .iter()
        .map(|&atom| {
            std::array::from_fn(|a| {
                std::array::from_fn(|i| {
                    std::array::from_fn(|j| {
                        let mut value = 0.;
                        for old_a in 0..3 {
                            for old_i in 0..3 {
                                for old_j in 0..3 {
                                    value += r[a][old_a]
                                        * r[i][old_i]
                                        * r[j][old_j]
                                        * g[atom][old_a][old_i][old_j];
                                }
                            }
                        }
                        value
                    })
                })
            })
        })
        .collect()
}

#[test]
fn frame_rotation_and_site_permutation_preserve_all_component_and_weighted_channels() {
    let (mol, h, dipole) = isotope::tests::diatomic(0.35);
    let settings = isotope::Settings {
        max_isotopologues: 4,
        max_mode_work: 864,
    };
    let source = isotope::run(&Ctx::new(), &mol, &h, &dipole, settings).unwrap();
    let mut g = gradient();
    for (atom, value) in g.iter_mut().enumerate() {
        let sign = if atom == 0 { -1. } else { 1. };
        value[2] = [
            [2. * sign, 0.3 * sign, 0.1 * sign],
            [0.3 * sign, -sign, 0.2 * sign],
            [0.1 * sign, 0.2 * sign, sign],
        ];
    }
    let baseline = run(&Ctx::new(), &source, &g, conditions()).unwrap();
    let (s, c) = 0.37_f64.sin_cos();
    let r = [[c, 0., s], [0., 1., 0.], [-s, 0., c]];
    let order = [1, 0];
    let (mol, h, dipole) = isotope::tests::transform(&mol, &h, &dipole, &order, r);
    let changed = isotope::run(&Ctx::new(), &mol, &h, &dipole, settings).unwrap();
    let rotated_g = transform_gradient(&g, &order, r);
    let actual = run(&Ctx::new(), &changed, &rotated_g, conditions()).unwrap();
    for (index, assignment) in source.mixture().isotopologues().iter().enumerate() {
        let reversed = [assignment.mass_numbers[1], assignment.mass_numbers[0]];
        let other_index = changed
            .mixture()
            .isotopologues()
            .iter()
            .position(|m| m.mass_numbers == reversed)
            .unwrap();
        let (a, b) = (
            &baseline.components()[index],
            &actual.components()[other_index],
        );
        relative(
            a.raman.activities[0].unwrap(),
            b.raman.activities[0].unwrap(),
            1e-10,
        );
        relative(
            a.raman.depolarization_ratios[0].unwrap(),
            b.raman.depolarization_ratios[0].unwrap(),
            1e-10,
        );
        let a = baseline
            .sticks()
            .iter()
            .find(|s| s.isotopologue == index)
            .unwrap();
        let b = actual
            .sticks()
            .iter()
            .find(|s| s.isotopologue == other_index)
            .unwrap();
        relative(a.wavenumber_cm1, b.wavenumber_cm1, 1e-10);
        relative(
            a.weighted.stokes.unwrap().power_bohr2_sr,
            b.weighted.stokes.unwrap().power_bohr2_sr,
            1e-10,
        );
        relative(
            a.weighted.anti_stokes.photon_bohr2_sr,
            b.weighted.anti_stokes.photon_bohr2_sr,
            1e-10,
        );
    }
}

#[test]
fn complete_degenerate_subspace_strength_is_frame_invariant_without_merging() {
    let mol = Molecule::new(
        [[1., 1., 1.], [1., -1., -1.], [-1., 1., -1.], [-1., -1., 1.]]
            .map(|r| Atom::new("Be", Point::bohr(r[0], r[1], r[2])).unwrap())
            .to_vec(),
        0,
        1,
    )
    .unwrap();
    let h = Matrix::identity(12);
    let d = vec![[[0.; 3]; 3]; 4];
    let settings = isotope::Settings {
        max_isotopologues: 1,
        max_mode_work: 1728,
    };
    let source = isotope::run(&Ctx::new(), &mol, &h, &d, settings).unwrap();
    let g: Vec<PolarizabilityGradient> = [-0.6, 0.1, 0.2, 0.3]
        .map(|q| {
            std::array::from_fn(|a| {
                std::array::from_fn(|i| std::array::from_fn(|j| q * (a + i + j + 1) as f64))
            })
        })
        .to_vec();
    let original = run(&Ctx::new(), &source, &g, conditions()).unwrap();
    let (s, c) = 0.43_f64.sin_cos();
    let r = [[c, -s, 0.], [s, c, 0.], [0., 0., 1.]];
    let order = [0, 1, 2, 3];
    let (mol, h, d) = isotope::tests::transform(&mol, &h, &d, &order, r);
    let source = isotope::run(&Ctx::new(), &mol, &h, &d, settings).unwrap();
    let g = transform_gradient(&g, &order, r);
    let actual = run(&Ctx::new(), &source, &g, conditions()).unwrap();
    assert_eq!(original.sticks().len(), 6);
    assert_eq!(actual.sticks().len(), 6);
    let sum = |s: &Spectrum<'_>| {
        s.sticks()
            .iter()
            .fold(0., |a, b| a + b.weighted.stokes.unwrap().power_bohr2_sr)
    };
    relative(sum(&original), sum(&actual), 1e-10);
}

#[test]
fn maximum_atom_output_is_funded_and_small_tensor_asymmetry_is_retained_and_symmetrized() {
    let mol = Molecule::new(
        (0..128)
            .map(|i| Atom::new("Be", Point::bohr(0., 0., f64::from(i) * 1.5)).unwrap())
            .collect(),
        0,
        1,
    )
    .unwrap();
    let h = Matrix::identity(384);
    let d = vec![[[0.; 3]; 3]; 128];
    let source = isotope::run(
        &Ctx::new(),
        &mol,
        &h,
        &d,
        isotope::Settings {
            max_isotopologues: 1,
            max_mode_work: 384 * 384 * 384,
        },
    )
    .unwrap();
    let mut g = vec![[[[0.; 3]; 3]; 3]; 128];
    g[0][0][0][1] = 1e-11;
    let bytes = quote(&source).unwrap().required_bytes;
    let ctx = Ctx::new().with_memory_limit(bytes);
    let spectrum = run(&ctx, &source, &g, conditions()).unwrap();
    assert_eq!(spectrum.polarizability_gradient(), g);
    assert_eq!(spectrum.sticks().len(), 379);
    assert_eq!(ctx.memory().used(), bytes);
    for a in spectrum.components()[0]
        .raman
        .polarizability_derivatives
        .iter()
        .flatten()
    {
        assert_eq!(a[0][1].to_bits(), a[1][0].to_bits());
    }
    drop(spectrum);
    assert_eq!(ctx.memory().used(), 0);
    g[0][0][0][1] = 1e-8;
    assert_eq!(
        run(&ctx, &source, &g, conditions()).unwrap_err().code(),
        "INVALID_INPUT"
    );
}
