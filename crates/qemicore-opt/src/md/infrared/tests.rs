#![allow(
    clippy::float_cmp,
    reason = "an exact zero side of an error term is asserted exactly"
)]

use super::*;
use crate::md::{Invariance, Thermostat};
use qemicore_common::units::{ELECTRON_MASSES_PER_U, FS_PER_ATOMIC_TIME};
use qemicore_mol::{Atom, Point};

const TAU: f64 = std::f64::consts::TAU;

/// Angular frequency in rad/fs of a wavenumber.
fn omega(wavenumber: f64) -> f64 {
    TAU * CM_PER_SECOND * wavenumber * 1e-15
}

fn synthetic(tones: &[(f64, f64)], n: usize, dt: f64) -> DipoleSeries {
    DipoleSeries {
        dt_fs: dt,
        dipoles: (0..n)
            .map(|i| {
                let t = i as f64 * dt;
                let x = tones.iter().map(|(nu, a)| a * (omega(*nu) * t).cos()).sum();
                [x, 0.0, 0.0]
            })
            .collect(),
        temperature_k: 300.0,
    }
}

#[test]
fn a_pure_tone_is_found_at_its_frequency() {
    let ctx = Ctx::new();
    let spectrum = run(
        &ctx,
        &synthetic(&[(1234.5, 0.1)], 4000, 0.5),
        Settings::default(),
    )
    .unwrap();
    assert_eq!(spectrum.peaks.len(), 1, "{:?}", spectrum.peaks);
    let p = spectrum.peaks[0];
    assert!((p.wavenumber - 1234.5).abs() < 0.05, "{}", p.wavenumber);
    assert!(
        p.fwhm > spectrum.resolution && p.fwhm < 3.0 * spectrum.resolution,
        "{} {}",
        p.fwhm,
        spectrum.resolution
    );
    assert!((spectrum.nyquist - 1.0 / (2.0 * 0.5e-15 * CM_PER_SECOND)).abs() < 1e-9);
    assert_eq!(ctx.memory().used(), 0);
}

/// Two tones of equal dipole-derivative amplitude have equal classical
/// heights; the harmonic correction multiplies each by x/(1 − e^{−x}).
#[test]
fn the_harmonic_quantum_correction_reweights_bands_within_their_width() {
    let ctx = Ctx::new();
    let series = synthetic(&[(500.0, 1.0 / 500.0), (1500.0, 1.0 / 1500.0)], 6000, 0.5);
    let classical = run(&ctx, &series, Settings::default()).unwrap();
    let quantum = run(
        &ctx,
        &series,
        Settings {
            quantum_correction: QuantumCorrection::Harmonic,
            ..Settings::default()
        },
    )
    .unwrap();
    assert_eq!(classical.peaks.len(), 2);
    assert!((classical.peaks[0].height / classical.peaks[1].height - 1.0).abs() < 1e-3);
    let kt = BOLTZMANN_HARTREE_PER_KELVIN * 300.0 * WAVENUMBERS_PER_HARTREE;
    let factor = |nu: f64| (nu / kt) / (1.0 - (-nu / kt).exp());
    let ratio = quantum.peaks[0].height / quantum.peaks[1].height;
    assert!(
        (ratio / (factor(500.0) / factor(1500.0)) - 1.0).abs() < 5e-3,
        "{ratio}"
    );
    for (c, q) in classical.peaks.iter().zip(&quantum.peaks) {
        // A smooth factor across a line moves its maximum only within it.
        assert!(
            (c.wavenumber - q.wavenumber).abs() < 0.05 * c.fwhm,
            "{c:?} {q:?}"
        );
    }
}

/// A diatomic on a pair potential `V(r)` with point charges `±q` (dipole
/// `q (r₂ − r₁)`), from rest at bond length `start`.
fn diatomic(
    potential: impl Fn(f64) -> (f64, f64),
    start: f64,
    steps: usize,
) -> (Trajectory, DipoleSeries) {
    let mol = Molecule::new(
        vec![
            Atom::new("H", Point::bohr(0.0, 0.0, 0.0)).unwrap(),
            Atom::new("F", Point::bohr(0.0, 0.0, start)).unwrap(),
        ],
        0,
        1,
    )
    .unwrap();
    let source = |_: &Ctx, s: &Molecule| -> Result<(Evaluation, [f64; 3])> {
        let (a, b) = (s.atoms[0].position, s.atoms[1].position);
        let d = [b.x - a.x, b.y - a.y, b.z - a.z];
        let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        let (energy, force) = potential(r);
        let u = d.map(|x| x / r);
        let gradient = vec![u.map(|x| force * x), u.map(|x| -force * x)];
        Ok((Evaluation::exact(energy, gradient), d.map(|x| 0.4 * x)))
    };
    let settings = MdSettings {
        steps,
        dt_fs: 0.5,
        thermostat: Thermostat::Nve,
        temperature_k: 0.0,
        stride: 1000,
        invariance: Some(Invariance::Isolated),
        ..MdSettings::default()
    };
    run_with_dipoles(&Ctx::new(), &mol, None, None, &settings, &source).unwrap()
}

fn reduced_mass() -> f64 {
    let (a, b) = (
        qemicore_mol::element::mass(1).unwrap(),
        qemicore_mol::element::mass(9).unwrap(),
    );
    a * b / (a + b) * ELECTRON_MASSES_PER_U
}

/// The analytic answer: a classical harmonic diatomic integrated by
/// velocity Verlet oscillates at `arccos(1 − (ωΔt)²/2)/Δt`, slightly above
/// `ω`, and the MD spectrum must find exactly that.
#[test]
fn a_harmonic_diatomic_absorbs_at_its_verlet_frequency() {
    let nu0 = 1500.0;
    let w_au = nu0 / WAVENUMBERS_PER_HARTREE; // ħω in Hartree = ω in a.u.
    let k = reduced_mass() * w_au * w_au;
    let re = 1.73;
    let (trajectory, series) = diatomic(
        |r| (0.5 * k * (r - re).powi(2), -k * (r - re)),
        re + 0.05,
        8000,
    );
    assert_eq!(series.dipoles.len(), trajectory.evaluations);
    assert_eq!(series.dipoles.len(), 8001);
    let spectrum = run(
        &Ctx::new(),
        &series,
        Settings {
            blocks: 4,
            ..Settings::default()
        },
    )
    .unwrap();
    let dt_au = 0.5 / FS_PER_ATOMIC_TIME;
    let verlet = (1.0 - 0.5 * (w_au * dt_au).powi(2)).acos() / dt_au * WAVENUMBERS_PER_HARTREE;
    assert!(
        verlet - nu0 > 1.0,
        "the integrator shift is resolvable: {verlet}"
    );
    let p = spectrum.peaks[0];
    assert_eq!(spectrum.peaks.len(), 1, "{:?}", spectrum.peaks);
    assert!(
        (p.wavenumber - verlet).abs() < 0.1,
        "{} against {verlet}",
        p.wavenumber
    );
    assert_eq!(p.blocks_found, 4);
    assert!(p.sigma.unwrap() < 0.5, "{:?}", p.sigma);
}

/// A classical Morse oscillator at energy E vibrates at `ω₀ √(1 − E/D)`:
/// the MD band sits below the harmonic one by an analytic amount, and the
/// comparison reports that gap as the harmonic model's error.
#[test]
fn a_morse_diatomic_shows_its_anharmonic_gap_to_the_harmonic_band() {
    let nu0 = 1500.0;
    let w_au = nu0 / WAVENUMBERS_PER_HARTREE;
    let mu = reduced_mass();
    let depth = 0.05;
    let a = (mu * w_au * w_au / (2.0 * depth)).sqrt();
    let re = 1.73;
    let morse = |r: f64| {
        let e = (-a * (r - re)).exp();
        (depth * (1.0 - e).powi(2), -2.0 * depth * a * e * (1.0 - e))
    };
    let x0 = -(1.0 - 0.19_f64.sqrt()).ln() / a; // E/D = 0.19 on the outer side
    let (_, series) = diatomic(morse, re + x0, 8000);
    let spectrum = run(&Ctx::new(), &series, Settings::default()).unwrap();
    let classical = nu0 * (1.0 - 0.19_f64).sqrt();
    let gaps = compare(
        &spectrum,
        &[Band {
            label: "harmonic stretch".into(),
            wavenumber: nu0,
        }],
        400.0,
    )
    .unwrap();
    let gap = gaps[0].gap.unwrap();
    assert!(
        (gaps[0].md.unwrap() - classical).abs() < 2.0,
        "{:?} against {classical}",
        gaps[0]
    );
    assert!((gap - (classical - nu0)).abs() < 2.0, "{gap}");
    let term = gaps[0].term().unwrap();
    assert_eq!(term.plus, 0.0);
    assert!((term.minus - (-gap) / WAVENUMBERS_PER_HARTREE).abs() < 1e-15);
    // An overtone appears because the motion is anharmonic.
    assert!(
        spectrum
            .peaks
            .iter()
            .any(|p| (p.wavenumber - 2.0 * classical).abs() < 5.0)
    );
}

#[test]
fn malformed_inputs_are_refused() {
    let ctx = Ctx::new();
    let good = synthetic(&[(1000.0, 0.1)], 100, 0.5);
    let short = DipoleSeries {
        dipoles: good.dipoles[..10].to_vec(),
        ..good.clone()
    };
    assert!(run(&ctx, &short, Settings::default()).is_err());
    for bad in [
        Settings {
            max_lag_fraction: 1.0,
            ..Settings::default()
        },
        Settings {
            padding: 0,
            ..Settings::default()
        },
        Settings {
            blocks: 0,
            ..Settings::default()
        },
        Settings {
            blocks: 50,
            ..Settings::default()
        },
    ] {
        assert!(run(&ctx, &good, bad).is_err());
    }
    let cold = DipoleSeries {
        temperature_k: 0.0,
        ..good.clone()
    };
    let quantum = Settings {
        quantum_correction: QuantumCorrection::Harmonic,
        ..Settings::default()
    };
    assert!(run(&ctx, &cold, quantum).is_err());
    let flat = DipoleSeries {
        dipoles: vec![[0.1, 0.0, 0.0]; 100],
        ..good.clone()
    };
    assert_eq!(
        run(&ctx, &flat, Settings::default()).unwrap_err().code(),
        "NUMERIC"
    );
    let spectrum = run(&ctx, &good, Settings::default()).unwrap();
    assert!(compare(&spectrum, &[], 0.0).is_err());
    let cell = Lattice::new([[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]]).unwrap();
    let mol = Molecule::new(
        vec![Atom::new("H", Point::bohr(0.0, 0.0, 0.0)).unwrap()],
        0,
        2,
    )
    .unwrap();
    let source = |_: &Ctx, _: &Molecule| -> Result<(Evaluation, [f64; 3])> {
        Ok((Evaluation::exact(0.0, vec![[0.0; 3]]), [0.0; 3]))
    };
    assert!(
        run_with_dipoles(
            &ctx,
            &mol,
            None,
            Some(&cell),
            &MdSettings::default(),
            &source
        )
        .is_err()
    );
}
