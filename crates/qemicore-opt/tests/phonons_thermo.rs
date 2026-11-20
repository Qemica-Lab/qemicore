//! Harmonic thermodynamics and the density of states against closed forms.
//!
//! Two models whose mode sums can be done by hand: an Einstein crystal, every
//! atom tied to its site, whose bands are flat; and the monatomic chain,
//! whose mesh sum of `|sin|` is a cotangent.

#![allow(
    clippy::float_cmp,
    clippy::cast_possible_truncation,
    clippy::needless_range_loop,
    clippy::too_many_lines,
    reason = "tests compare exact values, index small fixed tables and keep one scenario per function"
)]

mod phonons_support;

use phonons_support::{Springs, electron_masses, scaled};
use qemicore_common::ctx::Ctx;
use qemicore_common::units::{BOLTZMANN_HARTREE_PER_KELVIN, WAVENUMBERS_PER_HARTREE};
use qemicore_opt::cell::Crystal;
use qemicore_opt::phonons::force_constants::{self, Settings};
use qemicore_opt::phonons::{
    self, ForceConstants, MILLIELECTRONVOLTS_PER_HARTREE, TERAHERTZ_PER_HARTREE, dos, dynamical,
    mesh, thermo,
};

const TIE: f64 = 0.08;
const EINSTEIN_MASSES: [f64; 2] = [7.0, 19.0];

/// Two atoms in a triclinic cell, each tied to its site and to nothing else.
fn einstein() -> Springs {
    Springs {
        crystal: Crystal {
            lattice: [[6.0, 0.0, 0.0], [1.0, 7.0, 0.0], [0.5, -1.0, 8.0]],
            fractional: vec![[0.1, 0.2, 0.3], [0.6, 0.55, 0.7]],
            species: vec![0, 1],
        },
        masses: EINSTEIN_MASSES.to_vec(),
        bonds: Vec::new(),
        onsite: vec![(0, scaled(TIE)), (1, scaled(TIE))],
    }
}

fn einstein_constants(correct_acoustic_sum: bool) -> ForceConstants {
    let model = einstein();
    force_constants::compute(
        &Ctx::new(),
        &model.crystal,
        &model.masses,
        &Settings {
            correct_acoustic_sum,
            ..Settings::diagonal([2, 1, 1])
        },
        model.engine([2, 1, 1]),
    )
    .expect("force constants")
}

/// `ħω` of the two Einstein oscillators, Hartree.
fn einstein_quanta() -> [f64; 2] {
    EINSTEIN_MASSES.map(|m| (TIE / electron_masses(m)).sqrt())
}

/// The conversion constants against their CODATA values.
#[test]
fn the_frequency_units_are_the_codata_ones() {
    assert!((TERAHERTZ_PER_HARTREE / 6_579.683_920_502 - 1.0).abs() < 1e-9);
    assert!((MILLIELECTRONVOLTS_PER_HARTREE / 27_211.386_245_988 - 1.0).abs() < 1e-12);
    assert!((phonons::WAVENUMBERS_PER_HARTREE / 219_474.631_363_2 - 1.0).abs() < 1e-12);
    // 1 THz is 33.35641 cm⁻¹ and 4.135668 meV.
    assert!((WAVENUMBERS_PER_HARTREE / TERAHERTZ_PER_HARTREE - 33.356_409_52).abs() < 1e-6);
    assert!((MILLIELECTRONVOLTS_PER_HARTREE / TERAHERTZ_PER_HARTREE - 4.135_667_696).abs() < 1e-7);
}

/// A crystal of independent oscillators: flat bands at `√(K/m)`, and the
/// thermodynamic functions of six oscillators in closed form, from the
/// zero-point energy to the classical limit `C_v → 3 N k_B`.
#[test]
fn the_einstein_crystal_has_the_oscillator_functions() {
    let ctx = Ctx::new();
    let constants = einstein_constants(false);
    let quanta = einstein_quanta();
    for q in [[0.0; 3], [0.5, 0.0, 0.0], [0.17, 0.31, -0.4]] {
        let modes = dynamical::solve(&ctx, &constants, q).expect("modes");
        for (index, found) in modes.frequencies.iter().enumerate() {
            // The heavier atom is the softer oscillator.
            let expected = if index < 3 { quanta[1] } else { quanta[0] };
            assert!((found - expected).abs() < 1e-12 * expected);
        }
    }

    let mesh = mesh::sample(&ctx, &constants, [3, 2, 2]).expect("mesh");
    assert_eq!(mesh.points.len(), 12);
    assert_eq!(mesh.modes, 6);
    // Of the mesh, only Γ is commensurate with a 2 × 1 × 1 supercell.
    assert_eq!(mesh.exact_points, 1);
    let temperatures = [0.0, 20.0, 300.0, 3000.0, 1e7];
    let found = thermo::harmonic(&ctx, &mesh, &temperatures, thermo::ZERO_WAVENUMBER)
        .expect("thermodynamics");
    assert_eq!((found.zero_modes, found.imaginary_modes), (0, 0));
    assert!((found.included_fraction() - 1.0).abs() < 1e-15);
    assert!(found.unstable().is_none());
    let zero_point = 1.5 * (quanta[0] + quanta[1]);
    assert!((found.zero_point_energy - zero_point).abs() < 1e-12 * zero_point);

    for (state, temperature) in found.states.iter().zip(temperatures) {
        assert_eq!(state.temperature, temperature);
        // The reference is the textbook partition function of an oscillator,
        // `Z = 1 / (2 sinh(x/2))`, which carries the zero-point energy inside
        // it: `F = k_B T ln(2 sinh(x/2))`, `U = (ħω/2) coth(x/2)`,
        // `C_v = k_B (x/2)² / sinh²(x/2)`, `S = (U − F)/T`.
        let kt = BOLTZMANN_HARTREE_PER_KELVIN * temperature;
        let (mut free, mut internal, mut capacity) = (zero_point, zero_point, 0.0);
        if temperature > 0.0 {
            (free, internal) = (0.0, 0.0);
            for quantum in quanta {
                let half = 0.5 * quantum / kt;
                free += 3.0 * kt * (2.0 * half.sinh()).ln();
                internal += 3.0 * 0.5 * quantum / half.tanh();
                capacity += 3.0 * BOLTZMANN_HARTREE_PER_KELVIN * (half / half.sinh()).powi(2);
            }
        }
        let entropy = if temperature > 0.0 {
            (internal - free) / temperature
        } else {
            0.0
        };
        let unit = BOLTZMANN_HARTREE_PER_KELVIN;
        assert!((state.free_energy - free).abs() < 1e-11 * free.abs().max(zero_point));
        assert!((state.internal_energy - internal).abs() < 1e-11 * internal);
        assert!((state.entropy - entropy).abs() < 1e-11 * entropy.max(unit));
        assert!((state.heat_capacity - capacity).abs() < 1e-11 * capacity.max(unit));
        // F = U − TS.
        let identity = state.internal_energy - temperature * state.entropy;
        assert!((state.free_energy - identity).abs() < 1e-12 * identity.abs().max(zero_point));
    }
    // T = 0: the zero-point energy and nothing else.
    assert_eq!(found.states[0].free_energy, found.zero_point_energy);
    assert_eq!(found.states[0].entropy, 0.0);
    assert_eq!(found.states[0].heat_capacity, 0.0);
    // The classical limit, 3 N k_B with N = 2, and equipartition.
    let hot = found.states[4];
    assert!((hot.heat_capacity / BOLTZMANN_HARTREE_PER_KELVIN - 6.0).abs() < 1e-6);
    let classical = 6.0 * BOLTZMANN_HARTREE_PER_KELVIN * 1e7;
    assert!((hot.internal_energy / classical - 1.0).abs() < 1e-6);
    // Frozen out at 20 K: the quanta are hundreds of kelvin.
    assert!(found.states[1].heat_capacity < 1e-6 * BOLTZMANN_HARTREE_PER_KELVIN);
}

/// The Einstein crystal is not translation invariant: its sum-rule defect is
/// its spring. That is reported, and imposing the rule on it — which the
/// caller must ask not to — visibly changes the answer instead of quietly
/// doing so.
#[test]
fn a_model_without_translation_invariance_shows_its_defect() {
    let honest = einstein_constants(false);
    assert!((honest.acoustic_sum_defect - TIE).abs() < 1e-12);
    assert!((honest.acoustic_sum_residual - TIE).abs() < 1e-12);
    assert_eq!(honest.acoustic_sum_correction, 0.0);
    assert!(honest.index_symmetry_defect < 1e-12);

    let forced = einstein_constants(true);
    assert!((forced.acoustic_sum_defect - TIE).abs() < 1e-12);
    // (r_κ + r_κ′ᵀ)/N − R/N² on the self term: 2K/4 − 4K/16.
    assert!((forced.acoustic_sum_correction - 0.25 * TIE).abs() < 1e-12);
    assert!(forced.acoustic_sum_residual < 1e-14);
    let gamma = dynamical::solve(&Ctx::new(), &forced, [0.0; 3]).expect("modes");
    assert!(gamma.frequencies[..3].iter().all(|w| w.abs() < 1e-9));
}

/// The density of states of two flat bands is two Gaussians of weight three,
/// and integrates to `3 N_prim`.
#[test]
fn the_density_of_states_of_flat_bands_is_two_gaussians() {
    let ctx = Ctx::new();
    let mesh = mesh::sample(&ctx, &einstein_constants(false), [2, 2, 2]).expect("mesh");
    let quanta = einstein_quanta();
    let width = 0.02 * (quanta[0] - quanta[1]);
    let found = dos::broaden(&ctx, &mesh, width).expect("density of states");
    assert_eq!(found.modes, 6);
    assert_eq!(found.width, width);
    assert!((found.spacing - width / 4.0).abs() < 1e-18);
    assert!((found.integral - 6.0).abs() < 1e-10);
    assert_eq!(found.negative_weight, 0.0);
    assert_eq!(found.energies.len(), found.density.len());
    let peak = 3.0 / (width * std::f64::consts::TAU.sqrt());
    for (energy, density) in found.energies.iter().zip(&found.density) {
        let expected: f64 = quanta
            .iter()
            .map(|w| {
                let x = (energy - w) / width;
                // Each Gaussian is summed out to eight widths.
                if x.abs() <= 8.0 {
                    peak * (-0.5 * x * x).exp()
                } else {
                    0.0
                }
            })
            .sum();
        assert!((density - expected).abs() < 1e-9 * peak, "at {energy:e}");
    }
    assert!(found.energies.windows(2).all(|pair| pair[1] > pair[0]));
    assert!(found.energies[0] < quanta[1] - 8.0 * width);
    assert!(found.energies[found.energies.len() - 1] > quanta[0] + 8.0 * width);
}

/// The chain on a mesh of `N` points: `Σ_j sin(πj/N) = cot(π/2N)` gives the
/// zero-point energy in closed form; the three modes at Γ are excluded and
/// counted; the classical heat capacity is `3 k_B` less their share; and the
/// density of states integrates to three with half of Γ's weight below zero.
#[test]
fn the_chain_has_its_cotangent_zero_point_energy() {
    let (spacing, mass, spring) = (4.0, 28.0, 0.12);
    let model = Springs::chain(spacing, mass, &[spring]);
    let ctx = Ctx::new();
    let constants = force_constants::compute(
        &ctx,
        &model.crystal,
        &model.masses,
        &Settings::diagonal([4, 1, 1]),
        model.engine([4, 1, 1]),
    )
    .expect("force constants");
    let top = 2.0 * (spring / electron_masses(mass)).sqrt();
    for points in [4_usize, 9, 32] {
        let mesh = mesh::sample(&ctx, &constants, [points, 1, 1]).expect("mesh");
        let found = thermo::harmonic(&ctx, &mesh, &[0.0, 1e7], thermo::ZERO_WAVENUMBER)
            .expect("thermodynamics");
        let n = points as f64;
        let expected = 3.0 * 0.5 * top / (n * (std::f64::consts::PI / (2.0 * n)).tan());
        assert!(
            (found.zero_point_energy - expected).abs() < 1e-11 * expected,
            "{points} points: {:e} against {expected:e}",
            found.zero_point_energy
        );
        assert_eq!(found.zero_modes, 3);
        assert_eq!(found.imaginary_modes, 0);
        assert!((found.included_fraction() - (n - 1.0) / n).abs() < 1e-14);
        let classical = found.states[1].heat_capacity / BOLTZMANN_HARTREE_PER_KELVIN;
        assert!((classical - 3.0 * (n - 1.0) / n).abs() < 1e-6);

        let width = 0.05 * top;
        let density = dos::broaden(&ctx, &mesh, width).expect("density of states");
        assert!((density.integral - 3.0).abs() < 1e-10);
        // About half of each of the three Γ modes — as the grid resolves a
        // half-line, to within one grid point of the peak — plus what the
        // lowest real modes spill below zero.
        let gamma_share = 1.5 / n;
        assert!(density.negative_weight > 0.8 * gamma_share);
        assert!(density.negative_weight < 3.0 * gamma_share);
    }
}
