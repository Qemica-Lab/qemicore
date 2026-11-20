//! The driver on a Lennard-Jones fcc crystal whose minimum is known by a
//! route that shares no code with it.
//!
//! The reference is one-dimensional: the energy per atom of perfect fcc as a
//! function of the nearest-neighbour distance, summed over the Bravais
//! lattice, with the zero of its derivative found by bisection. The driver
//! works on the four-atom conventional cell with forces and a stress from an
//! explicit pair sum and never sees that function.
#![allow(
    clippy::float_cmp,
    clippy::cast_possible_truncation,
    clippy::needless_range_loop,
    clippy::too_many_lines,
    reason = "tests compare exact values, index small fixed tables and keep one scenario per function"
)]

mod cell_support;

use cell_support::{
    Mat3, SIGMA, bisect, fcc_conventional, fcc_energy_per_atom, lennard_jones_closure,
    max_difference, metric, product, rotation, times, transpose,
};
use qemicore_common::ctx::Ctx;
use qemicore_opt::cell::{Constraints, Crystal, Relaxed, Settings, StepKind, Stop, run};

/// Thresholds far below the defaults, so that the comparison with the
/// reference tests the minimum and not the stopping rule.
fn tight() -> Settings {
    Settings {
        max_force: 1e-9,
        max_stress: 1e-10,
        energy_change: 1e-12,
        max_displacement: 1e-6,
        ..Settings::default()
    }
}

/// The equilibrium nearest-neighbour distance at external pressure `p`:
/// the zero of `d(e + p v)/dd` with `v = d³/√2` the volume per atom.
fn equilibrium(pressure: f64) -> f64 {
    bisect(1.0 * SIGMA, 1.25 * SIGMA, |d| {
        fcc_energy_per_atom(d).1 + pressure * 3.0 * d * d / std::f64::consts::SQRT_2
    })
}

/// fcc at spacing `d`, strained by `strain` (rows `a → (1 + strain) a`) and
/// with its atoms displaced by `rattle` in fractional units.
fn distorted(d: f64, strain: Mat3, rattle: &[[f64; 3]; 4]) -> Crystal {
    let (lattice, mut sites) = fcc_conventional(d);
    let mut f = strain;
    for (i, row) in f.iter_mut().enumerate() {
        row[i] += 1.0;
    }
    for (site, shift) in sites.iter_mut().zip(rattle) {
        for k in 0..3 {
            site[k] += shift[k];
        }
    }
    Crystal {
        lattice: product(&lattice, &transpose(&f)),
        fractional: sites,
        species: vec![0; 4],
    }
}

const RATTLE: [[f64; 3]; 4] = [
    [0.013, -0.008, 0.011],
    [-0.006, 0.014, -0.009],
    [0.01, 0.007, -0.012],
    [-0.011, -0.005, 0.008],
];
const STILL: [[f64; 3]; 4] = [[0.0; 3]; 4];
const SHEAR: Mat3 = [
    [0.03, 0.04, -0.02],
    [0.04, -0.02, 0.03],
    [-0.02, 0.03, 0.01],
];

fn steps(relaxed: &Relaxed) -> usize {
    relaxed
        .history
        .iter()
        .filter(|s| s.kind == StepKind::Accepted)
        .count()
}

/// Every nearest-neighbour distance of the relaxed four-atom cell.
fn neighbour_distances(relaxed: &Relaxed) -> Vec<f64> {
    let mut out = Vec::new();
    for a in 0..4 {
        for b in (a + 1)..4 {
            let wrapped = [0, 1, 2].map(|k| {
                let d = relaxed.fractional[b][k] - relaxed.fractional[a][k];
                d - d.round()
            });
            out.push(cell_support::norm(cell_support::rows_times(
                &relaxed.lattice,
                wrapped,
            )));
        }
    }
    out
}

fn assert_cubic(relaxed: &Relaxed, d: f64, tolerance: f64) {
    let a = d * std::f64::consts::SQRT_2;
    for length in relaxed.parameters.lengths {
        assert!(
            (length - a).abs() < tolerance,
            "length {length} against {a}"
        );
    }
    for angle in relaxed.parameters.angles {
        assert!(
            (angle - std::f64::consts::FRAC_PI_2).abs() < tolerance,
            "angle {angle}"
        );
    }
    let ideal = [[a * a, 0.0, 0.0], [0.0, a * a, 0.0], [0.0, 0.0, a * a]];
    assert!(max_difference(&metric(&relaxed.lattice), &ideal) < 20.0 * tolerance);
    for distance in neighbour_distances(relaxed) {
        assert!((distance - d).abs() < tolerance, "neighbour at {distance}");
    }
}

#[test]
fn a_strained_and_rattled_crystal_relaxes_to_the_independent_equilibrium() {
    let d0 = equilibrium(0.0);
    // The reference is a minimum of the one-dimensional function, not merely
    // a stationary point of it.
    let (e0, slope) = fcc_energy_per_atom(d0);
    assert!(slope.abs() < 1e-13);
    assert!(fcc_energy_per_atom(d0 * 1.01).0 > e0 && fcc_energy_per_atom(d0 * 0.99).0 > e0);

    let stretch = [[0.04, 0.0, 0.0], [0.0, -0.03, 0.0], [0.0, 0.0, 0.05]];
    let start = distorted(d0, stretch, &RATTLE);
    let relaxed = run(&Ctx::new(), &start, &tight(), lennard_jones_closure).unwrap();
    assert!(relaxed.converged && relaxed.stop == Stop::Converged);
    assert_cubic(&relaxed, d0, 1e-6);
    assert!((relaxed.energy - 4.0 * e0).abs() < 1e-12);
    assert!((relaxed.volume - 4.0 * d0.powi(3) / std::f64::consts::SQRT_2).abs() < 1e-4);
    // Zero forces and zero stress at the end, as the closure returned them.
    let force = relaxed
        .forces
        .iter()
        .flatten()
        .fold(0.0_f64, |m, x| m.max(x.abs()));
    let stress = relaxed
        .stress
        .iter()
        .flatten()
        .fold(0.0_f64, |m, x| m.max(x.abs()));
    assert!(force < 2e-9, "residual force {force}");
    assert!(stress < 2e-10, "residual stress {stress}");
    assert!(relaxed.max_force <= 1e-9 && relaxed.max_stress <= 1e-10);
    assert!((relaxed.max_stress_gpa() - relaxed.max_stress * 29_421.015_697).abs() < 1e-12);
    assert_eq!(relaxed.macro_cycles, 1);
    assert!(relaxed.reference_mismatch.is_none() && relaxed.reference_jump.is_none());
    // The history starts at the start and the enthalpy never rises.
    assert_eq!(relaxed.history[0].kind, StepKind::Start);
    assert_eq!(relaxed.history[0].lattice, start.lattice);
    assert!(
        relaxed
            .history
            .windows(2)
            .all(|w| w[1].enthalpy <= w[0].enthalpy + 1e-12)
    );
    assert_eq!(relaxed.history.last().unwrap().lattice, relaxed.lattice);
    assert!(steps(&relaxed) <= 40, "{} steps", steps(&relaxed));
    assert_eq!(relaxed.constraints.held, ["translation"]);
    assert_eq!(relaxed.constraints.free_dimension, 4 * 3 + 6 - 3);
    // The by-product curvature is a positive number of the order of the
    // model's bulk modulus (about 75 ε/σ³); it is not asserted more closely
    // because it is a BFGS estimate.
    let scale = 75.0 * cell_support::EPSILON / SIGMA.powi(3);
    assert!(relaxed.cell_curvature > 0.2 * scale && relaxed.cell_curvature < 5.0 * scale);
    eprintln!(
        "strained and rattled: {} steps, {} evaluations",
        steps(&relaxed),
        relaxed.evaluations
    );
}

#[test]
fn the_default_thresholds_stop_within_their_own_tolerances() {
    let d0 = equilibrium(0.0);
    let start = distorted(
        d0,
        [[0.03, 0.0, 0.0], [0.0, 0.03, 0.0], [0.0, 0.0, 0.03]],
        &RATTLE,
    );
    let settings = Settings::default();
    let relaxed = run(&Ctx::new(), &start, &settings, lennard_jones_closure).unwrap();
    assert!(relaxed.converged);
    assert!(relaxed.max_force <= settings.max_force);
    assert!(relaxed.max_stress <= settings.max_stress);
    assert!(relaxed.no_convergence(&settings).is_none());
    // Half a kilobar on a 180 GPa modulus is a strain of a few 1e-4.
    assert_cubic(&relaxed, d0, 5e-3);
    eprintln!("defaults: {} steps", steps(&relaxed));
}

#[test]
fn a_sheared_cell_returns_to_a_cell_equivalent_to_cubic() {
    let d0 = equilibrium(0.0);
    let start = distorted(d0, SHEAR, &RATTLE);
    // The start is genuinely triclinic.
    assert!(start.lattice[0][1].abs() > 0.1);
    let relaxed = run(&Ctx::new(), &start, &tight(), lennard_jones_closure).unwrap();
    assert!(relaxed.converged);
    assert_cubic(&relaxed, d0, 1e-6);
    assert!((relaxed.energy - 4.0 * fcc_energy_per_atom(d0).0).abs() < 1e-12);
    eprintln!("sheared: {} steps", steps(&relaxed));
}

#[test]
fn under_pressure_the_volume_is_where_minus_de_dv_equals_the_pressure() {
    let pressure = 2e-4;
    let dp = equilibrium(pressure);
    let d0 = equilibrium(0.0);
    assert!(
        dp < d0 - 1e-3,
        "the pressure must compress the model: {dp} against {d0}"
    );
    let settings = Settings {
        pressure,
        ..tight()
    };
    let start = distorted(d0, SHEAR, &RATTLE);
    let relaxed = run(&Ctx::new(), &start, &settings, lennard_jones_closure).unwrap();
    assert!(relaxed.converged);
    assert_cubic(&relaxed, dp, 1e-6);
    let volume = 4.0 * dp.powi(3) / std::f64::consts::SQRT_2;
    assert!((relaxed.volume / volume - 1.0).abs() < 1e-7);
    let (energy, _) = fcc_energy_per_atom(dp);
    // The enthalpy is stationary at the end and the energy alone is not, so
    // the energy inherits the residual in the volume to first order.
    assert!((relaxed.energy - 4.0 * energy).abs() < 1e-8);
    assert!((relaxed.enthalpy - (4.0 * energy + pressure * volume)).abs() < 1e-11);
    // The stress the closure returned balances the external pressure: it is
    // −p on the diagonal, and the quantity tested for convergence is σ + p.
    for i in 0..3 {
        assert!((relaxed.stress[i][i] + pressure).abs() < 2e-10);
    }
    assert!(relaxed.max_stress <= 1e-10);
    eprintln!("pressure: {} steps", steps(&relaxed));
}

#[test]
fn a_held_volume_is_conserved_to_round_off_and_reaches_the_constrained_minimum() {
    let d0 = equilibrium(0.0);
    // Start 6 per cent too dense, sheared and rattled.
    let d_start = d0 * 0.98;
    let start = distorted(d_start, SHEAR, &RATTLE);
    let volume = cell_support::det(&start.lattice);
    let settings = Settings {
        constraints: Constraints {
            fixed_volume: true,
            ..Constraints::default()
        },
        ..tight()
    };
    let relaxed = run(&Ctx::new(), &start, &settings, lennard_jones_closure).unwrap();
    assert!(relaxed.converged);
    assert!(steps(&relaxed) >= 5);
    for record in &relaxed.history {
        assert!(
            (record.volume / volume - 1.0).abs() < 1e-12,
            "volume drifted to {}",
            record.volume
        );
    }
    assert!(relaxed.constraints.volume_drift.unwrap() < 1e-12);
    assert!(relaxed.constraints.max_violation < 1e-13);
    assert!(relaxed.constraints.held.iter().any(|n| n == "fixed_volume"));
    // Independent constrained minimum: fcc is the minimum over shape at any
    // volume near equilibrium, so it is cubic fcc with the spacing that
    // volume fixes, d = (√2 Ω/4)^(1/3), and the one-dimensional energy there.
    let d = (std::f64::consts::SQRT_2 * volume / 4.0).cbrt();
    assert_cubic(&relaxed, d, 1e-6);
    let (energy, slope) = fcc_energy_per_atom(d);
    assert!((relaxed.energy - 4.0 * energy).abs() < 1e-11);
    // What the constraint holds back is the pressure of the compressed
    // crystal, −de/dv = −slope / (3 d²/√2), and it is reported as held.
    let pressure = -slope * std::f64::consts::SQRT_2 / (3.0 * d * d);
    assert!(pressure > 1e-5);
    assert!((relaxed.constraints.held_stress / pressure - 1.0).abs() < 1e-6);
    for i in 0..3 {
        assert!((relaxed.stress[i][i] + pressure).abs() < 1e-9);
    }
    eprintln!("fixed volume: {} steps", steps(&relaxed));
}

#[test]
fn the_result_does_not_depend_on_the_orientation_of_the_input_cell() {
    let d0 = equilibrium(0.0);
    let start = distorted(d0, SHEAR, &RATTLE);
    let turn = rotation([0.3, -0.5, 0.8], 0.7);
    let turned = Crystal {
        lattice: start.lattice.map(|vector| times(&turn, vector)),
        ..start.clone()
    };
    let settings = tight();
    let plain = run(&Ctx::new(), &start, &settings, lennard_jones_closure).unwrap();
    let rotated = run(&Ctx::new(), &turned, &settings, lennard_jones_closure).unwrap();
    assert!(plain.converged && rotated.converged);
    assert_eq!(steps(&plain), steps(&rotated));
    assert!((plain.energy - rotated.energy).abs() < 1e-12);
    // The whole path is the rotated path, not only its end: compare metric
    // tensors and energies record by record.
    for (a, b) in plain.history.iter().zip(&rotated.history) {
        assert!((a.energy - b.energy).abs() < 1e-10);
        assert!(max_difference(&metric(&a.lattice), &metric(&b.lattice)) < 1e-8);
    }
    // And the final lattice is the rotation of the other one.
    let expected = plain.lattice.map(|vector| times(&turn, vector));
    assert!(max_difference(&rotated.lattice, &expected) < 1e-7);
    for (a, b) in plain.fractional.iter().zip(&rotated.fractional) {
        for k in 0..3 {
            assert!((a[k] - b[k]).abs() < 1e-8);
        }
    }
}

#[test]
fn the_result_does_not_depend_on_the_choice_of_lattice_vectors() {
    let d0 = equilibrium(0.0);
    let start = distorted(d0, SHEAR, &RATTLE);
    // a' = a + b, c' = c − a: a unimodular change of basis, with the
    // fractional coordinates transformed by the inverse transpose.
    let change: Mat3 = [[1.0, 1.0, 0.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 1.0]];
    assert!((cell_support::det(&change) - 1.0).abs() < 1e-15);
    let back = cell_support::inverse(&transpose(&change));
    let other = Crystal {
        lattice: product(&change, &start.lattice),
        fractional: start.fractional.iter().map(|s| times(&back, *s)).collect(),
        species: start.species.clone(),
    };
    // The same crystal: the same energy before anything is relaxed.
    let before = cell_support::lennard_jones(&start.lattice, &start.fractional).energy;
    let same = cell_support::lennard_jones(&other.lattice, &other.fractional).energy;
    assert!((before - same).abs() < 1e-12);
    let settings = tight();
    let plain = run(&Ctx::new(), &start, &settings, lennard_jones_closure).unwrap();
    let skewed = run(&Ctx::new(), &other, &settings, lennard_jones_closure).unwrap();
    assert!(plain.converged && skewed.converged);
    assert_eq!(steps(&plain), steps(&skewed));
    assert!((plain.energy - skewed.energy).abs() < 1e-12);
    assert!((plain.volume - skewed.volume).abs() < 1e-8);
    let expected = product(&change, &plain.lattice);
    assert!(max_difference(&skewed.lattice, &expected) < 1e-7);
    // Undoing the change of basis gives a cubic cell.
    let undone = product(&cell_support::inverse(&change), &skewed.lattice);
    assert!(max_difference(&metric(&undone), &metric(&plain.lattice)) < 1e-6);
}

#[test]
fn two_runs_are_bitwise_identical() {
    let start = distorted(equilibrium(0.0), SHEAR, &RATTLE);
    let settings = Settings {
        pressure: 1e-4,
        ..tight()
    };
    let first = run(&Ctx::new(), &start, &settings, lennard_jones_closure).unwrap();
    let second = run(&Ctx::new(), &start, &settings, lennard_jones_closure).unwrap();
    assert_eq!(first, second);
    assert_eq!(first.energy.to_bits(), second.energy.to_bits());
    for (a, b) in first
        .lattice
        .iter()
        .flatten()
        .zip(second.lattice.iter().flatten())
    {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    assert_eq!(first.history.len(), second.history.len());
}

#[test]
fn a_relaxed_structure_costs_one_evaluation_and_no_steps() {
    let d0 = equilibrium(0.0);
    let start = distorted(d0, [[0.0; 3]; 3], &STILL);
    let relaxed = run(
        &Ctx::new(),
        &start,
        &Settings::default(),
        lennard_jones_closure,
    )
    .unwrap();
    assert!(relaxed.converged);
    assert_eq!(relaxed.evaluations, 1);
    assert_eq!(steps(&relaxed), 0);
    assert_eq!(relaxed.history.len(), 1);
    assert_eq!(relaxed.lattice, start.lattice);
}

#[test]
fn a_net_force_is_held_and_not_followed() {
    // A real engine returns a small net force. Nothing can reduce it, so it
    // must neither move the crystal nor keep the walk from converging.
    let d0 = equilibrium(0.0);
    let start = distorted(d0, SHEAR, &RATTLE);
    let settings = tight();
    let drift = [1e-3, -2e-3, 5e-4];
    let pushed = run(&Ctx::new(), &start, &settings, |ctx, request| {
        let mut sample = lennard_jones_closure(ctx, request)?;
        for force in &mut sample.forces {
            for k in 0..3 {
                force[k] += drift[k];
            }
        }
        Ok(sample)
    })
    .unwrap();
    let clean = run(&Ctx::new(), &start, &settings, lennard_jones_closure).unwrap();
    assert!(pushed.converged && clean.converged);
    assert_eq!(steps(&pushed), steps(&clean));
    assert_cubic(&pushed, d0, 1e-6);
    assert!(max_difference(&pushed.lattice, &clean.lattice) < 1e-9);
    for (a, b) in pushed.fractional.iter().zip(&clean.fractional) {
        for k in 0..3 {
            assert!((a[k] - b[k]).abs() < 1e-10);
        }
    }
    // The centroid stayed where it started, and the push is reported as held.
    for k in 0..3 {
        let before: f64 = start.fractional.iter().map(|s| s[k]).sum();
        let after: f64 = pushed.fractional.iter().map(|s| s[k]).sum();
        assert!((before - after).abs() < 1e-12);
    }
    assert!((pushed.constraints.held_force - 2e-3).abs() < 1e-6);
    assert!(clean.constraints.held_force < 1e-9);
}

#[test]
fn no_step_changes_a_strain_component_by_more_than_the_cap() {
    let d0 = equilibrium(0.0);
    // 12 per cent too large: the first steps want more strain than the cap.
    let start = distorted(1.12 * d0, [[0.0; 3]; 3], &STILL);
    let settings = Settings {
        max_strain_step: 0.01,
        ..tight()
    };
    let relaxed = run(&Ctx::new(), &start, &settings, lennard_jones_closure).unwrap();
    assert!(relaxed.converged);
    assert_cubic(&relaxed, d0, 1e-6);
    // The strain of the starting cell at each record is F = A₀⁻¹ A.
    let back = cell_support::inverse(&start.lattice);
    let mut largest = 0.0_f64;
    for pair in relaxed.history.windows(2) {
        let change = max_difference(
            &product(&back, &pair[1].lattice),
            &product(&back, &pair[0].lattice),
        );
        assert!(
            change <= 0.01 * (1.0 + 1e-12),
            "a step strained by {change}"
        );
        largest = largest.max(change);
    }
    // The cap was the binding limit at least once, and the uncapped walk is
    // shorter: the cap costs steps and nothing else.
    assert!(largest > 0.0099, "largest step {largest}");
    let free = run(&Ctx::new(), &start, &tight(), lennard_jones_closure).unwrap();
    assert!(steps(&free) < steps(&relaxed));
    assert!((free.energy - relaxed.energy).abs() < 1e-12);
}
