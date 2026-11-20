use super::*;
use qemicore_common::{
    ctx::{Progress, ProgressSink},
    units,
};
use qemicore_mol::{Atom, Point};
use std::sync::Arc;

#[test]
fn maximum_atom_domain_admits_complete_native_scratch_and_retained_modes() {
    let mol = Molecule::new(
        (0..128)
            .map(|i| Atom::new("Be", Point::bohr(0., 0., f64::from(i) * 1.5)).unwrap())
            .collect(),
        0,
        1,
    )
    .unwrap();
    // Deliberately supplied synthetic curvature, not a translation-invariant
    // molecular potential: the nonzero rigid diagnostics must remain visible.
    let h = Matrix::identity(384);
    let gradient = vec![[[0.; 3]; 3]; 128];
    let quote = quote(&[4; 128], settings(1)).unwrap();
    assert_eq!(quote.mode_work, 384 * 384 * 384);
    let ctx = Ctx::new().with_memory_limit(quote.required_bytes);
    let spectrum = run(&ctx, &mol, &h, &gradient, settings(1)).unwrap();
    assert_eq!(spectrum.components().len(), 1);
    assert_eq!(spectrum.components()[0].vibrations.normal_modes.len(), 379);
    assert_eq!(spectrum.sticks().len(), 379);
    assert!(
        spectrum.components()[0]
            .vibrations
            .rigid
            .iter()
            .all(|&v| v > 0.)
    );
    assert_eq!(ctx.memory().used(), quote.required_bytes);
    drop(spectrum);
    assert_eq!(ctx.memory().used(), 0);
    assert!(super::quote(&[4; 129], settings(1)).is_err());
}

#[test]
fn degenerate_bands_are_not_merged_and_the_full_intensity_sum_is_frame_invariant() {
    let positions = [[1., 1., 1.], [1., -1., -1.], [-1., 1., -1.], [-1., -1., 1.]];
    let mol = Molecule::new(
        positions
            .map(|p| Atom::new("Be", Point::bohr(p[0], p[1], p[2])).unwrap())
            .to_vec(),
        0,
        1,
    )
    .unwrap();
    let h = Matrix::identity(12);
    let g: Vec<DipoleGradient> = [-0.6, 0.1, 0.2, 0.3]
        .map(|q| std::array::from_fn(|a| std::array::from_fn(|c| if a == c { q } else { 0. })))
        .to_vec();
    let original = run(&Ctx::new(), &mol, &h, &g, settings(1)).unwrap();
    assert_eq!(original.sticks().len(), 6);
    let (s, c) = 0.63_f64.sin_cos();
    let (rotated, h, g) = transform(
        &mol,
        &h,
        &g,
        &[0, 1, 2, 3],
        [[c, 0., s], [0., 1., 0.], [-s, 0., c]],
    );
    let changed = run(&Ctx::new(), &rotated, &h, &g, settings(1)).unwrap();
    assert_eq!(changed.sticks().len(), 6);
    let expected_frequency = original.sticks()[0].wavenumber_cm1;
    for stick in original.sticks().iter().chain(changed.sticks()) {
        assert!((stick.wavenumber_cm1 - expected_frequency).abs() < 1e-7);
        assert_eq!(
            stick.weighted_intensity_km_mol.to_bits(),
            stick.intensity_km_mol.to_bits()
        );
    }
    let sum = |s: &Spectrum| {
        reduce::sum(
            &s.sticks()
                .iter()
                .map(|v| v.weighted_intensity_km_mol)
                .collect::<Vec<_>>(),
        )
    };
    assert!((sum(&original) - sum(&changed)).abs() < 1e-8);
}

#[test]
fn a_positive_weighted_strength_cannot_silently_underflow_to_a_zero_band() {
    let modes = Vibrations {
        wavenumbers: vec![1000.],
        normal_modes: vec![],
        imaginary: 0,
        rigid: vec![],
        zero_point_energy: 0.,
    };
    let ir = Infrared {
        dipole_derivatives: vec![Some([0.; 3])],
        intensities: vec![Some(f64::MIN_POSITIVE)],
        evaluations: 1,
    };
    let mut sticks = Vec::new();
    assert_eq!(
        append_sticks(&mut sticks, 0, f64::MIN_POSITIVE, &modes, &ir)
            .unwrap_err()
            .code(),
        "NUMERIC"
    );
    assert!(sticks.is_empty());
    let zero = Infrared {
        intensities: vec![Some(0.)],
        ..ir
    };
    append_sticks(&mut sticks, 0, f64::MIN_POSITIVE, &modes, &zero).unwrap();
    assert_eq!(sticks.len(), 1);
    assert_eq!(
        sticks[0].weighted_intensity_km_mol.to_bits(),
        0.0_f64.to_bits()
    );
}

fn settings(limit: usize) -> Settings {
    Settings {
        max_isotopologues: limit,
        max_mode_work: u64::MAX,
    }
}

pub(super) fn diatomic(k: f64) -> (Molecule, Matrix<f64>, Vec<DipoleGradient>) {
    let mol = Molecule::new(
        vec![
            Atom::new("H", Point::bohr(0., 0., 0.)).unwrap(),
            Atom::new("Cl", Point::bohr(0., 0., 2.4)).unwrap(),
        ],
        0,
        1,
    )
    .unwrap();
    let mut h = Matrix::zeros(6, 6);
    for (i, j, value) in [(2, 2, k), (5, 5, k), (2, 5, -k), (5, 2, -k)] {
        h.set(i, j, value);
    }
    let mut g = vec![[[0.; 3]; 3]; 2];
    g[0][2] = [-2., 1., -0.5];
    g[1][2] = [2., -1., 0.5];
    (mol, h, g)
}

fn water() -> (Molecule, Matrix<f64>, Vec<DipoleGradient>) {
    let mol = Molecule::new(
        vec![
            Atom::new("O", Point::bohr(0., 0., 0.)).unwrap(),
            Atom::new("H", Point::bohr(1.5, 0., 1.1)).unwrap(),
            Atom::new("H", Point::bohr(-1.4, 0., 1.2)).unwrap(),
        ],
        0,
        1,
    )
    .unwrap();
    let mut h = Matrix::zeros(9, 9);
    for (i, j, k) in [(0, 1, 0.3), (0, 2, 0.4), (1, 2, 0.1)] {
        let a = mol.atoms[i].position;
        let b = mol.atoms[j].position;
        let delta = [a.x - b.x, a.y - b.y, a.z - b.z];
        let norm = delta.iter().map(|x| x * x).sum::<f64>().sqrt();
        for axis in 0..3 {
            for other in 0..3 {
                let value = k * delta[axis] * delta[other] / (norm * norm);
                for (p, q, sign) in [(i, i, 1.), (j, j, 1.), (i, j, -1.), (j, i, -1.)] {
                    let (row, col) = (3 * p + axis, 3 * q + other);
                    h.set(row, col, h.get(row, col) + sign * value);
                }
            }
        }
    }
    let g = [-0.8, 0.3, 0.5]
        .map(|q| std::array::from_fn(|a| std::array::from_fn(|c| if a == c { q } else { 0. })))
        .to_vec();
    (mol, h, g)
}

#[test]
fn all_diatomic_isotopes_match_independent_frequencies_and_ir_reduced_masses() {
    // Synthetic spring/dipole surface, not a calibrated HCl calculation.
    let (mol, h, g) = diatomic(0.35);
    let ctx = Ctx::new();
    let spectrum = run(&ctx, &mol, &h, &g, settings(4)).unwrap();
    assert_eq!(spectrum.components().len(), 4);
    assert_eq!(spectrum.sticks().len(), 4);
    assert_eq!(spectrum.molecule(), &mol);
    assert_eq!(spectrum.hessian(), &h);
    assert_eq!(spectrum.dipole_gradient(), g);
    let conversion = 6.022_140_76e23
        * std::f64::consts::PI
        * 7.297_352_569_3e-3_f64.powi(2)
        * 5.291_772_109_03e-11
        / 3000.;
    for (index, (member, component)) in spectrum
        .mixture()
        .isotopologues()
        .iter()
        .zip(spectrum.components())
        .enumerate()
    {
        let m = &member.masses_u;
        let mu = m[0] * m[1] / (m[0] + m[1]) * units::ELECTRON_MASSES_PER_U;
        let frequency = (0.35 / mu).sqrt() * units::WAVENUMBERS_PER_HARTREE;
        assert!((component.vibrations.wavenumbers[0] / frequency - 1.).abs() < 1e-12);
        let raw = component.infrared.intensities[0].unwrap();
        assert!((raw / (conversion * 5.25 / mu) - 1.).abs() < 1e-9);
        assert_eq!(component.infrared.evaluations, 1);
        let stick = spectrum
            .sticks()
            .iter()
            .find(|s| s.isotopologue == index)
            .unwrap();
        assert_eq!(stick.mode, 0);
        assert_eq!(
            stick.wavenumber_cm1.to_bits(),
            component.vibrations.wavenumbers[0].to_bits()
        );
        assert_eq!(stick.intensity_km_mol.to_bits(), raw.to_bits());
        assert_eq!(
            stick.weighted_intensity_km_mol.to_bits(),
            (member.probability * raw).to_bits()
        );
    }
    assert!(
        spectrum
            .sticks()
            .windows(2)
            .all(|w| w[0].wavenumber_cm1 < w[1].wavenumber_cm1)
    );
    assert_eq!(ctx.memory().used(), spectrum.quote().required_bytes);
    drop(spectrum);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn all_water_components_match_individual_modes_and_independent_displaced_dipoles() {
    let (mol, h, g) = water();
    let ctx = Ctx::new();
    let spectrum = run(&ctx, &mol, &h, &g, settings(12)).unwrap();
    assert_eq!(spectrum.components().len(), 12);
    assert_eq!(spectrum.sticks().len(), 36);
    for (member, component) in spectrum
        .mixture()
        .isotopologues()
        .iter()
        .zip(spectrum.components())
    {
        let single = Ctx::new();
        let modes = vibrations::run_with_masses(&single, &mol, &h, &member.masses_u).unwrap();
        assert_eq!(component.vibrations.wavenumbers, modes.wavenumbers);
        assert_eq!(component.vibrations.normal_modes, modes.normal_modes);
        assert_eq!(component.vibrations.rigid, modes.rigid);
        assert_eq!(
            component.vibrations.zero_point_energy.to_bits(),
            modes.zero_point_energy.to_bits()
        );
        let numerical = vibrations::infrared(&single, &mol, &modes, 0.001, |_, displaced| {
            let mut mu = [0.; 3];
            for (atom, charge) in displaced.atoms.iter().zip([-0.8, 0.3, 0.5]) {
                let p = atom.position;
                for (value, x) in mu.iter_mut().zip([p.x, p.y, p.z]) {
                    *value += charge * x;
                }
            }
            Ok(mu)
        })
        .unwrap();
        for (a, b) in component
            .infrared
            .intensities
            .iter()
            .zip(&numerical.intensities)
        {
            assert!((a.unwrap() - b.unwrap()).abs() < 1e-7);
        }
    }
    let mut seen = vec![false; 36];
    for stick in spectrum.sticks() {
        let slot = 3 * stick.isotopologue + stick.mode;
        assert!(!seen[slot]);
        seen[slot] = true;
    }
    assert!(seen.into_iter().all(|value| value));
}

pub(super) fn transform(
    mol: &Molecule,
    h: &Matrix<f64>,
    g: &[DipoleGradient],
    order: &[usize],
    r: [[f64; 3]; 3],
) -> (Molecule, Matrix<f64>, Vec<DipoleGradient>) {
    let translation = [1.3, -2.1, 0.7];
    let atoms = order
        .iter()
        .map(|&i| {
            let a = &mol.atoms[i];
            let p = [a.position.x, a.position.y, a.position.z];
            let rotated: [f64; 3] = std::array::from_fn(|j| {
                (0..3).map(|k| r[j][k] * p[k]).sum::<f64>() + translation[j]
            });
            Atom {
                z: a.z,
                position: Point::bohr(rotated[0], rotated[1], rotated[2]),
            }
        })
        .collect();
    let molecule = Molecule::new(atoms, mol.charge, mol.multiplicity).unwrap();
    let mut matrix = Matrix::zeros(3 * order.len(), 3 * order.len());
    for (i, &old_i) in order.iter().enumerate() {
        for (j, &old_j) in order.iter().enumerate() {
            for a in 0..3 {
                for b in 0..3 {
                    let mut value = 0.;
                    for k in 0..3 {
                        for l in 0..3 {
                            value += r[a][k] * h.get(3 * old_i + k, 3 * old_j + l) * r[b][l];
                        }
                    }
                    matrix.set(3 * i + a, 3 * j + b, value);
                }
            }
        }
    }
    let gradients = order
        .iter()
        .map(|&i| {
            std::array::from_fn(|a| {
                std::array::from_fn(|b| {
                    let mut value = 0.;
                    for k in 0..3 {
                        for l in 0..3 {
                            value += r[a][k] * g[i][k][l] * r[b][l];
                        }
                    }
                    value
                })
            })
        })
        .collect();
    (molecule, matrix, gradients)
}

#[test]
fn frame_and_site_permutations_preserve_all_resolved_band_strengths() {
    let (mol, h, g) = water();
    let ctx = Ctx::new();
    let original = run(&ctx, &mol, &h, &g, settings(12)).unwrap();
    let (s, c) = 0.41_f64.sin_cos();
    let r = [[c, -s, 0.], [s, c, 0.], [0., 0., 1.]];
    let order = [2, 0, 1];
    let (new_mol, new_h, new_g) = transform(&mol, &h, &g, &order, r);
    let transformed = run(&ctx, &new_mol, &new_h, &new_g, settings(12)).unwrap();
    for (assignment, component) in original
        .mixture()
        .isotopologues()
        .iter()
        .zip(original.components())
    {
        let numbers = order.map(|i| assignment.mass_numbers[i]);
        let index = transformed
            .mixture()
            .isotopologues()
            .iter()
            .position(|m| m.mass_numbers == numbers)
            .unwrap();
        let other = &transformed.components()[index];
        assert_eq!(
            assignment.probability.to_bits(),
            transformed.mixture().isotopologues()[index]
                .probability
                .to_bits()
        );
        for (a, b) in component
            .vibrations
            .wavenumbers
            .iter()
            .zip(&other.vibrations.wavenumbers)
        {
            assert!((a - b).abs() < 1e-7);
        }
        for (a, b) in component
            .infrared
            .intensities
            .iter()
            .zip(&other.infrared.intensities)
        {
            assert!((a.unwrap() - b.unwrap()).abs() < 1e-7);
        }
    }
}

#[test]
fn atomic_imaginary_and_zero_strength_components_do_not_fabricate_bands() {
    let ctx = Ctx::new();
    let atom = Molecule::new(
        vec![Atom::new("He", Point::bohr(0., 0., 0.)).unwrap()],
        0,
        1,
    )
    .unwrap();
    let atomic = run(
        &ctx,
        &atom,
        &Matrix::zeros(3, 3),
        &[[[0.; 3]; 3]],
        settings(2),
    )
    .unwrap();
    assert_eq!(atomic.components().len(), 2);
    assert!(atomic.sticks().is_empty());
    assert!(
        atomic
            .components()
            .iter()
            .all(|c| c.vibrations.wavenumbers.is_empty() && c.infrared.evaluations == 0)
    );
    let (mol, h, g) = diatomic(-0.35);
    let saddle = run(&ctx, &mol, &h, &g, settings(4)).unwrap();
    assert!(saddle.sticks().is_empty());
    for component in saddle.components() {
        assert_eq!(component.vibrations.imaginary, 1);
        assert!(component.vibrations.wavenumbers[0] < 0.);
        assert_eq!(component.infrared.intensities, [None]);
        assert_eq!(component.infrared.dipole_derivatives, [None]);
    }
    let (mol, h, _) = diatomic(0.35);
    let silent = run(&ctx, &mol, &h, &[[[0.; 3]; 3]; 2], settings(4)).unwrap();
    assert_eq!(silent.sticks().len(), 4);
    assert!(
        silent
            .sticks()
            .iter()
            .all(|s| s.intensity_km_mol.to_bits() == 0.0_f64.to_bits()
                && s.weighted_intensity_km_mol.to_bits() == 0.0_f64.to_bits())
    );
}

#[test]
fn malformed_data_is_rejected_even_when_no_band_would_consume_it() {
    let (mol, h, g) = diatomic(0.35);
    let ctx = Ctx::new();
    for case in 0..6 {
        let mut mol = mol.clone();
        let mut h = h.clone();
        let mut g = g.clone();
        match case {
            0 => mol.atoms[0].position.x = f64::NAN,
            1 => h = Matrix::zeros(3, 3),
            2 => h.set(0, 1, 1.),
            3 => h.set(0, 0, f64::INFINITY),
            4 => g.pop().map(|_| ()).unwrap(),
            _ => g[0][0][0] = f64::NAN,
        }
        assert_eq!(
            run(&ctx, &mol, &h, &g, settings(4)).unwrap_err().code(),
            "INVALID_INPUT"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
    let atom = Molecule::new(
        vec![Atom::new("He", Point::bohr(0., 0., 0.)).unwrap()],
        0,
        1,
    )
    .unwrap();
    assert_eq!(
        run(
            &ctx,
            &atom,
            &Matrix::zeros(3, 3),
            &[[[f64::NAN; 3]; 3]],
            settings(2)
        )
        .unwrap_err()
        .code(),
        "INVALID_INPUT"
    );
    let bad = vec![[[f64::MAX; 3]; 3]; 2];
    assert_eq!(
        run(&ctx, &mol, &h, &bad, settings(4)).unwrap_err().code(),
        "NUMERIC"
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn both_work_limits_and_exact_short_occupied_retained_memory_are_enforced() {
    let (mol, h, g) = diatomic(0.35);
    let quote = quote(&[1, 17], settings(4)).unwrap();
    assert_eq!(quote.isotopologues, 4);
    assert_eq!(quote.mode_work, 4 * 6 * 6 * 6);
    assert_eq!(
        quote.required_bytes,
        quote.mixture_bytes + quote.retained_bytes + quote.scratch_bytes
    );
    for (settings, code) in [
        (settings(3), "TARGET_UNREACHABLE"),
        (
            Settings {
                max_isotopologues: 4,
                max_mode_work: quote.mode_work - 1,
            },
            "TARGET_UNREACHABLE",
        ),
        (
            Settings {
                max_isotopologues: 4,
                max_mode_work: 0,
            },
            "INVALID_INPUT",
        ),
    ] {
        let ctx = Ctx::new();
        assert_eq!(run(&ctx, &mol, &h, &g, settings).unwrap_err().code(), code);
        assert_eq!(ctx.memory().used(), 0);
    }
    let short = Ctx::new().with_memory_limit(quote.required_bytes - 1);
    assert_eq!(
        run(&short, &mol, &h, &g, settings(4)).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);
    let exact = Ctx::new().with_memory_limit(quote.required_bytes);
    let occupied = exact.reserve_memory(1).unwrap();
    assert_eq!(
        run(&exact, &mol, &h, &g, settings(4)).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    drop(occupied);
    let got = run(
        &exact,
        &mol,
        &h,
        &g,
        Settings {
            max_isotopologues: 4,
            max_mode_work: quote.mode_work,
        },
    )
    .unwrap();
    assert_eq!(got.quote(), quote);
    assert_eq!(exact.memory().used(), quote.required_bytes);
    assert_eq!(
        run(&exact, &mol, &h, &g, settings(4)).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    drop(got);
    assert_eq!(exact.memory().used(), 0);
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
fn cancellation_at_entry_source_members_ir_and_final_boundary_releases_every_owner() {
    let (mol, h, g) = diatomic(0.35);
    let ctx = Ctx::new();
    ctx.cancel_token().cancel();
    assert_eq!(
        run(&ctx, &mol, &h, &g, settings(4)).unwrap_err().code(),
        "CANCELLED"
    );
    for (suffix, index) in [
        ("isotope-mixture", Some(0)),
        ("isotope-spectra", Some(0)),
        ("isotope-spectra", Some(2)),
        ("infrared_response", None),
        ("isotope-spectra", Some(4)),
    ] {
        let ctx = Ctx::new();
        let sink = CancelAt {
            ctx: ctx.clone(),
            suffix,
            index,
        };
        let ctx = ctx.with_progress(Arc::new(sink));
        assert_eq!(
            run(&ctx, &mol, &h, &g, settings(4)).unwrap_err().code(),
            "CANCELLED",
            "{suffix} {index:?}"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn one_two_and_eight_workers_preserve_all_stick_and_component_bits() {
    let (mol, h, g) = water();
    let reference = run(&Ctx::new(), &mol, &h, &g, settings(12)).unwrap();
    for workers in [1, 2, 8] {
        std::thread::scope(|scope| {
            let handles: Vec<_> = (0..workers)
                .map(|_| scope.spawn(|| run(&Ctx::new(), &mol, &h, &g, settings(12)).unwrap()))
                .collect();
            for handle in handles {
                let actual = handle.join().unwrap();
                assert_eq!(actual.sticks(), reference.sticks());
                assert_eq!(
                    actual.mixture().isotopologues(),
                    reference.mixture().isotopologues()
                );
                for (a, b) in actual.sticks().iter().zip(reference.sticks()) {
                    assert_eq!(a.wavenumber_cm1.to_bits(), b.wavenumber_cm1.to_bits());
                    assert_eq!(
                        a.weighted_intensity_km_mol.to_bits(),
                        b.weighted_intensity_km_mol.to_bits()
                    );
                }
                for (a, b) in actual.components().iter().zip(reference.components()) {
                    assert_eq!(a.vibrations.normal_modes, b.vibrations.normal_modes);
                    assert_eq!(
                        a.vibrations
                            .wavenumbers
                            .iter()
                            .map(|v| v.to_bits())
                            .collect::<Vec<_>>(),
                        b.vibrations
                            .wavenumbers
                            .iter()
                            .map(|v| v.to_bits())
                            .collect::<Vec<_>>()
                    );
                    assert_eq!(a.infrared, b.infrared);
                }
            }
        });
    }
}
