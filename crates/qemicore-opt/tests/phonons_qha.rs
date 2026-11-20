//! The quasi-harmonic approximation against a brute-force minimisation.
//!
//! An Einstein crystal — atoms tied to their sites by isotropic springs
//! `k(V) = k₀ (V₀/V)^{2γ}`, so every mode has `ω ∝ V^{−γ}` and the Grüneisen
//! parameter is `γ` exactly — on a Birch–Murnaghan static energy. Its phonons
//! go through the real pipeline (finite displacements, a mesh, the harmonic
//! thermodynamics); the reference minimises the closed-form free energy
//! `E(V) + 3[ħω/2 + kT ln(1 − e^{−ħω/kT})]` by golden section and
//! differences the volume in temperature, sharing no code with the method.

#![allow(
    clippy::float_cmp,
    clippy::cast_precision_loss,
    reason = "tests compare exact values"
)]

mod phonons_support;

use phonons_support::Springs;
use qemicore_common::ctx::Ctx;
use qemicore_common::units::{BOLTZMANN_HARTREE_PER_KELVIN, ELECTRON_MASSES_PER_U};
use qemicore_opt::cell::Crystal;
use qemicore_opt::phonons::force_constants::{self, Settings};
use qemicore_opt::phonons::qha::{self, Volume};
use qemicore_opt::phonons::{mesh, thermo};
use qemicore_resource::materials::eos::BirchMurnaghan;

const MASS: f64 = 28.0;
const K0: f64 = 0.095;
const GAMMA: f64 = 1.5;
const V_STATIC: f64 = 300.0;

fn spring(volume: f64) -> f64 {
    K0 * (V_STATIC / volume).powf(2.0 * GAMMA)
}

fn statics() -> BirchMurnaghan {
    BirchMurnaghan::new(V_STATIC, 1.0e-3, 4.5).expect("equation of state")
}

fn free_energy(volume: f64, temperature: f64) -> f64 {
    let omega = (spring(volume) / (MASS * ELECTRON_MASSES_PER_U)).sqrt();
    let kt = BOLTZMANN_HARTREE_PER_KELVIN * temperature;
    let thermal = if kt > 0.0 {
        kt * (-(-omega / kt).exp_m1()).ln()
    } else {
        0.0
    };
    statics().energy(volume) + 3.0 * (0.5 * omega + thermal)
}

fn minimum(temperature: f64) -> f64 {
    let (mut a, mut b) = (0.9 * V_STATIC, 1.15 * V_STATIC);
    let golden = 0.5 * (5.0_f64.sqrt() - 1.0);
    for _ in 0..200 {
        let c = b - golden * (b - a);
        let d = a + golden * (b - a);
        if free_energy(c, temperature) < free_energy(d, temperature) {
            b = d;
        } else {
            a = c;
        }
    }
    0.5 * (a + b)
}

#[test]
fn the_einstein_crystal_expands_as_its_closed_form() {
    let ctx = Ctx::default();
    let temperatures = [0.0, 100.0, 300.0, 600.0];
    let scan: Vec<f64> = (0..7)
        .map(|i| V_STATIC * (0.98 + 0.012 * f64::from(i)))
        .collect();
    let mut tables = Vec::new();
    for volume in &scan {
        let a = volume.cbrt();
        let k = spring(*volume);
        let model = Springs {
            crystal: Crystal {
                lattice: [[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]],
                fractional: vec![[0.0; 3]],
                species: vec![0],
            },
            masses: vec![MASS],
            bonds: Vec::new(),
            onsite: vec![(0, [[k, 0.0, 0.0], [0.0, k, 0.0], [0.0, 0.0, k]])],
        };
        let mut settings = Settings::diagonal([2, 2, 2]);
        settings.correct_acoustic_sum = false;
        let fc = force_constants::compute(
            &ctx,
            &model.crystal,
            &model.masses,
            &settings,
            model.engine([2, 2, 2]),
        )
        .expect("force constants");
        let mesh = mesh::sample(&ctx, &fc, [2, 2, 2]).expect("mesh");
        tables.push(
            thermo::harmonic(&ctx, &mesh, &temperatures, thermo::ZERO_WAVENUMBER).expect("thermo"),
        );
    }
    let volumes: Vec<Volume<'_>> = scan
        .iter()
        .zip(&tables)
        .map(|(v, t)| Volume {
            volume: *v,
            energy: statics().energy(*v),
            thermodynamics: t,
        })
        .collect();
    let result = qha::run(&ctx, &volumes, &qha::Settings::default()).expect("qha");
    for state in &result.states {
        let t = state.temperature;
        let reference = minimum(t);
        let alpha = if t > 0.0 {
            let delta = 1.0;
            (minimum(t + delta) - minimum(t - delta)) / (2.0 * delta * reference)
        } else {
            0.0
        };
        println!(
            "T {t}: V {:.6} (ref {reference:.6}), alpha {:.4e} (ref {alpha:.4e}), B {:.4e}, \
             gamma {:.4}, Cp-Cv {:.3e}, fit residual {:.2e}",
            state.volume,
            state.thermal_expansion,
            state.bulk_modulus,
            state.gruneisen,
            state.heat_capacity_pressure - state.heat_capacity_volume,
            state.fit_residual
        );
        assert!((state.volume - reference).abs() < 2e-5 * reference);
        assert!(state.heat_capacity_pressure >= state.heat_capacity_volume);
        if t >= 100.0 {
            assert!((state.thermal_expansion - alpha).abs() < 0.02 * alpha);
            assert!((state.gruneisen - GAMMA).abs() < 0.02 * GAMMA);
        }
    }
    // Zero-point expansion: the volume at 0 K exceeds the static minimum.
    assert!(result.states[0].volume > V_STATIC);
    // Thermal expansion grows with temperature for this crystal.
    assert!(result.states[3].volume > result.states[2].volume);
}

#[test]
fn a_minimum_outside_the_scan_is_refused() {
    let ctx = Ctx::default();
    let table = thermo::Thermodynamics {
        zero_point_energy: 0.0,
        states: vec![thermo::State {
            temperature: 0.0,
            free_energy: 0.0,
            internal_energy: 0.0,
            entropy: 0.0,
            heat_capacity: 0.0,
        }],
        modes: 3,
        points: 1,
        zero_modes: 0,
        imaginary_modes: 0,
        lowest_imaginary: None,
        zero_wavenumber: thermo::ZERO_WAVENUMBER,
        omitted: Vec::new(),
    };
    let scan = [1.05, 1.08, 1.11, 1.14].map(|f| f * V_STATIC);
    let volumes: Vec<Volume<'_>> = scan
        .iter()
        .map(|v| Volume {
            volume: *v,
            energy: statics().energy(*v),
            thermodynamics: &table,
        })
        .collect();
    let error = qha::run(&ctx, &volumes, &qha::Settings::default()).expect_err("outside");
    assert_eq!(error.code(), "NUMERIC");
    assert_eq!(
        qha::run(&ctx, &volumes[..3], &qha::Settings::default())
            .expect_err("too few")
            .code(),
        "INVALID_INPUT"
    );
}
