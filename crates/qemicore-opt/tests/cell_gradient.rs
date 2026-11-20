//! The generalised gradient against finite differences of the energy.
//!
//! Two layers, kept apart on purpose. First each model's forces and stress
//! are differenced against its own energy with no code under test involved:
//! atoms moved in Cartesian space, the cell strained as `r → (1 + η) r` at
//! fixed fractional coordinates. That pins the sign convention the driver
//! documents — `σ = +(1/Ω) dE/dη`, tensile positive — on the model side.
//! Then the gradient [`Chart::gradient`] assembles from those forces and that
//! stress is differenced against the enthalpy along every generalised
//! coordinate, in a triclinic cell at a finite strain and a non-zero
//! pressure, which is what validates the `F` factors of both blocks.
#![allow(
    clippy::float_cmp,
    clippy::cast_possible_truncation,
    clippy::needless_range_loop,
    clippy::too_many_lines,
    reason = "tests compare exact values, index small fixed tables and keep one scenario per function"
)]

mod cell_support;

use cell_support::{
    Internal, Mat3, MetricModel, det, lattice_of, lennard_jones, product, rows_times, times,
    transpose,
};
use qemicore_opt::cell::{Chart, Crystal, Sample, Settings};

const TRICLINIC: Mat3 = [[9.1, 0.4, -0.3], [1.2, 8.3, 0.5], [-0.8, 1.1, 10.2]];
const SITES: [[f64; 3]; 3] = [[0.02, 0.05, -0.03], [0.48, 0.55, 0.41], [0.71, 0.13, 0.62]];

fn metric_model() -> MetricModel {
    MetricModel {
        lengths: [8.8, 8.9, 9.7],
        stiffness: [0.7, 0.5, 0.9],
        cosines: [0.12, -0.08, 0.15],
        angle_stiffness: 0.6,
        internal: Some(Internal {
            target: [0.45, 0.52, 0.47],
            stiffness: [9.0, 11.0, 7.0],
            coupling: [[0.3, -0.1, 0.2], [0.05, 0.25, -0.15], [-0.2, 0.1, 0.35]],
        }),
        reference_stiffness: 0.2,
    }
}

/// A lattice a little off the model's own, so the reference term is active.
fn reference() -> Mat3 {
    lattice_of([9.3, 8.6, 10.4], [0.1, -0.05, 0.12])
}

/// Fourth-order central difference.
fn difference(h: f64, f: impl Fn(f64) -> f64) -> f64 {
    (f(-2.0 * h) - 8.0 * f(-h) + 8.0 * f(h) - f(2.0 * h)) / (12.0 * h)
}

/// Check forces and stress of `sample_at` against differences of its energy.
fn check_model(name: &str, sample_at: impl Fn(&Mat3, &[[f64; 3]]) -> Sample) {
    let sample = sample_at(&TRICLINIC, &SITES);
    let back = cell_support::inverse(&transpose(&TRICLINIC));
    let scale = sample
        .forces
        .iter()
        .flatten()
        .fold(0.0_f64, |m, x| m.max(x.abs()));
    assert!(
        scale > 1e-4,
        "{name}: the test point has no forces to check"
    );
    for atom in 0..SITES.len() {
        for axis in 0..3 {
            let slope = difference(1e-3, |h| {
                // Move one atom by h along a Cartesian axis: s += (Aᵀ)⁻¹ e h.
                let mut sites = SITES;
                let mut shift = [0.0; 3];
                shift[axis] = h;
                let ds = times(&back, shift);
                for k in 0..3 {
                    sites[atom][k] += ds[k];
                }
                sample_at(&TRICLINIC, &sites).energy
            });
            let force = sample.forces[atom][axis];
            assert!(
                (force + slope).abs() < 1e-9,
                "{name}: force {atom},{axis} is {force}, −dE/dr is {}",
                -slope
            );
        }
    }
    let volume = det(&TRICLINIC);
    for i in 0..3 {
        for j in i..3 {
            let slope = difference(1e-4, |h| {
                // The symmetric strain η with η_ij = η_ji = h/2 (or η_ii = h),
                // so that dE/dh = Ω σ_ij for a symmetric σ.
                let mut strain = [[0.0; 3]; 3];
                strain[i][j] += 0.5 * h;
                strain[j][i] += 0.5 * h;
                for (k, row) in strain.iter_mut().enumerate() {
                    row[k] += 1.0;
                }
                // Rows a → (1 + η) a.
                let strained = product(&TRICLINIC, &transpose(&strain));
                sample_at(&strained, &SITES).energy
            });
            let stress = sample.stress[i][j];
            assert!(
                (stress - slope / volume).abs() < 1e-10,
                "{name}: stress {i},{j} is {stress}, (1/Ω) dE/dη is {}",
                slope / volume
            );
            assert!((stress - sample.stress[j][i]).abs() < 1e-15);
        }
    }
}

#[test]
fn the_models_return_the_derivatives_of_their_own_energies() {
    check_model("lennard-jones", lennard_jones);
    let model = metric_model();
    let reference = reference();
    check_model("metric", |lattice, sites| {
        model.sample(lattice, sites, &reference)
    });
}

#[test]
fn a_compressed_crystal_has_negative_stress_and_positive_pressure() {
    // The sign convention in one line: squeeze fcc below its equilibrium
    // spacing and the stress the closure must return is compressive, negative.
    let (lattice, sites) = cell_support::fcc_conventional(0.95 * cell_support::SIGMA);
    let sample = lennard_jones(&lattice, &sites);
    let pressure = -(sample.stress[0][0] + sample.stress[1][1] + sample.stress[2][2]) / 3.0;
    assert!(sample.stress[0][0] < 0.0 && pressure > 0.0);
    let (lattice, sites) = cell_support::fcc_conventional(1.3 * cell_support::SIGMA);
    assert!(lennard_jones(&lattice, &sites).stress[0][0] > 0.0);
}

/// Difference the enthalpy along every generalised coordinate at a strained,
/// displaced point and compare with the assembled gradient.
fn check_chart(name: &str, pressure: f64, sample_at: impl Fn(&Mat3, &[[f64; 3]]) -> Sample) {
    let crystal = Crystal {
        lattice: TRICLINIC,
        fractional: SITES.to_vec(),
        species: vec![0; 3],
    };
    let settings = Settings {
        pressure,
        ..Settings::default()
    };
    let chart = Chart::new(&crystal, &settings).unwrap();
    let n = chart.dimension();
    assert_eq!(n, 15);
    let mut q = chart.origin();
    let offset = [
        0.21, -0.13, 0.08, -0.17, 0.11, 0.19, 0.05, -0.22, 0.14, // atoms, Bohr
        0.25, -0.18, 0.12, 0.09, -0.15, 0.2, // scaled strain, Bohr
    ];
    for (x, d) in q.iter_mut().zip(offset) {
        *x += d;
    }
    let here = chart.configuration(&q).unwrap();
    // The point is genuinely strained: F is a few per cent from the identity.
    let strain = here.deformation[0][1]
        .abs()
        .max((here.deformation[0][0] - 1.0).abs());
    assert!(strain > 0.01, "strain {strain}");
    let enthalpy = |q: &[f64]| {
        let c = chart.configuration(q).unwrap();
        sample_at(&c.lattice, &c.fractional).energy + pressure * c.volume
    };
    let gradient = chart
        .gradient(&q, &sample_at(&here.lattice, &here.fractional), pressure)
        .unwrap();
    assert_eq!(gradient.len(), n);
    for k in 0..n {
        let slope = difference(1e-3, |h| {
            let mut moved = q.clone();
            moved[k] += h;
            enthalpy(&moved)
        });
        assert!(
            (gradient[k] - slope).abs() < 2e-9,
            "{name}: coordinate {k}: assembled {} differenced {slope}",
            gradient[k]
        );
    }
    let size = gradient.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    assert!(size > 1e-3, "{name}: nothing to compare, gradient {size}");
}

#[test]
fn the_assembled_gradient_is_the_derivative_of_the_enthalpy_in_a_triclinic_cell() {
    check_chart("lennard-jones", 0.0, lennard_jones);
    check_chart("lennard-jones under pressure", 3e-4, lennard_jones);
    let model = metric_model();
    let reference = reference();
    check_chart("metric under pressure", -2e-4, |lattice, sites| {
        model.sample(lattice, sites, &reference)
    });
}

#[test]
fn the_chart_maps_coordinates_to_the_structure_it_documents() {
    let crystal = Crystal {
        lattice: TRICLINIC,
        fractional: SITES.to_vec(),
        species: vec![0; 3],
    };
    let chart = Chart::new(&crystal, &Settings::default()).unwrap();
    let origin = chart.configuration(&chart.origin()).unwrap();
    assert_eq!(origin.lattice, TRICLINIC);
    assert!((origin.volume - det(&TRICLINIC)).abs() < 1e-12);
    for (site, expected) in origin.fractional.iter().zip(SITES) {
        for k in 0..3 {
            assert!((site[k] - expected[k]).abs() < 1e-15);
        }
    }
    // A strain moves the lattice and the atoms together: the fractional
    // coordinates do not change, and the Cartesian positions are F u.
    let mut q = chart.origin();
    let l = chart.cell_length();
    q[9] += 0.04 * l;
    q[14] += 0.03 * l * std::f64::consts::SQRT_2;
    let strained = chart.configuration(&q).unwrap();
    assert!((strained.deformation[0][0] - 1.04).abs() < 1e-15);
    assert!((strained.deformation[0][1] - 0.03).abs() < 1e-15);
    assert!((strained.deformation[1][0] - 0.03).abs() < 1e-15);
    for (site, expected) in strained.fractional.iter().zip(SITES) {
        for k in 0..3 {
            assert!((site[k] - expected[k]).abs() < 1e-14);
        }
    }
    for i in 0..3 {
        let expected = times(&strained.deformation, TRICLINIC[i]);
        for k in 0..3 {
            assert!((strained.lattice[i][k] - expected[k]).abs() < 1e-13);
        }
    }
    let position = rows_times(&strained.lattice, strained.fractional[1]);
    let expected = times(&strained.deformation, [q[3], q[4], q[5]]);
    for k in 0..3 {
        assert!((position[k] - expected[k]).abs() < 1e-12);
    }
    // A coordinate vector of the wrong length, and a strain that inverts the
    // cell, are refused rather than mapped.
    assert!(chart.configuration(&q[..14]).is_err());
    q[9] = -1.5 * l;
    assert!(chart.configuration(&q).is_err());
}
