//! Unit tests of the pieces the integration tests cannot reach: the `3 × 3`
//! arithmetic, the six-vector, and the constants.

use super::chart::{PAIRS, det, from_six, inverse, positive_definite, product, to_six};
use super::*;

const SKEW: [[f64; 3]; 3] = [[4.1, 0.3, -0.2], [0.7, 5.2, 0.4], [-0.5, 0.6, 6.3]];

#[test]
fn the_inverse_is_the_inverse_and_the_determinant_is_the_triple_product() {
    let back = inverse(&SKEW).unwrap();
    let unit = product(&SKEW, &back);
    for (i, row) in unit.iter().enumerate() {
        for (j, value) in row.iter().enumerate() {
            let expected = f64::from(u8::from(i == j));
            assert!((value - expected).abs() < 1e-14, "({i},{j}) = {value}");
        }
    }
    let [a, b, c] = SKEW;
    let cross = [
        b[1] * c[2] - b[2] * c[1],
        b[2] * c[0] - b[0] * c[2],
        b[0] * c[1] - b[1] * c[0],
    ];
    let triple = a[0] * cross[0] + a[1] * cross[1] + a[2] * cross[2];
    assert!((det(&SKEW) - triple).abs() < 1e-12);
    assert!(inverse(&[[1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [0.0, 1.0, 0.0]]).is_none());
}

#[test]
fn the_six_vector_is_an_isometry_of_symmetric_tensors() {
    let e = [0.3, -0.2, 0.5, 0.11, -0.07, 0.23];
    let tensor = from_six(&e);
    for (i, j) in PAIRS {
        assert!((tensor[i][j] - tensor[j][i]).abs() < 1e-16);
    }
    let frobenius: f64 = tensor.iter().flatten().map(|x| x * x).sum();
    let euclidean: f64 = e.iter().map(|x| x * x).sum();
    assert!((frobenius - euclidean).abs() < 1e-15);
    for (back, original) in to_six(&tensor).iter().zip(&e) {
        assert!((back - original).abs() < 1e-15);
    }
    // Only the symmetric part of a general tensor is kept.
    let six = to_six(&SKEW);
    assert!((six[5] - std::f64::consts::SQRT_2 * 0.5 * (0.3 + 0.7)).abs() < 1e-15);
}

#[test]
fn positive_definiteness_is_decided_by_the_leading_minors() {
    assert!(positive_definite(&[
        [1.0, 0.1, 0.0],
        [0.1, 0.9, 0.2],
        [0.0, 0.2, 1.1]
    ]));
    assert!(!positive_definite(&[
        [1.0, 0.0, 0.0],
        [0.0, -0.1, 0.0],
        [0.0, 0.0, -1.0]
    ]));
    assert!(!positive_definite(&[
        [1.0, 2.0, 0.0],
        [2.0, 1.0, 0.0],
        [0.0, 0.0, 1.0]
    ]));
}

#[test]
fn the_defaults_are_the_ones_the_documentation_names() {
    assert_eq!(
        ATOMIC_CURVATURE.to_bits(),
        crate::model::STRETCH.to_bits(),
        "the atomic block is the molecular model's stretch constant"
    );
    assert_eq!(MAX_FORCE.to_bits(), crate::rfo::MAX_FORCE.to_bits());
    assert_eq!(
        MAX_DISPLACEMENT.to_bits(),
        crate::rfo::MAX_DISPLACEMENT.to_bits()
    );
    // CODATA 2018: the atomic unit of pressure is 2.9421015697e13 Pa.
    assert!((GPA_PER_ATOMIC_PRESSURE - 29_421.015_697).abs() < 1e-5);
    assert!((MAX_STRESS * GPA_PER_ATOMIC_PRESSURE - 0.05).abs() < 1e-3);
    assert!((BULK_MODULUS * GPA_PER_ATOMIC_PRESSURE - 100.0).abs() < 0.1);
    let settings = Settings::default();
    settings.validate().unwrap();
    assert_eq!(workspace_bytes(1), 8000);
}

#[test]
fn the_cell_length_puts_a_dilation_on_the_atomic_curvature() {
    let crystal = Crystal {
        lattice: SKEW,
        fractional: vec![[0.0; 3]],
        species: vec![0],
    };
    let settings = Settings::default();
    let chart = Chart::new(&crystal, &settings).unwrap();
    // ½ k (L ε_M)² for ε = (δ/3)·1 must be ½ Ω B δ².
    let delta = 0.01_f64;
    let scaled = chart.cell_length() * delta / 3.0;
    let model = 0.5 * settings.atomic_curvature * 3.0 * scaled * scaled;
    let elastic = 0.5 * det(&SKEW) * settings.bulk_modulus * delta * delta;
    assert!((model / elastic - 1.0).abs() < 1e-14);
}

#[test]
fn the_drift_check_sees_an_asymmetric_displacement_and_an_asymmetric_strain() {
    use super::constraints::Subspace;
    // A tetragonal cell with its fourfold axis, two atoms on the axis.
    let crystal = Crystal {
        lattice: [[7.0, 0.0, 0.0], [0.0, 7.0, 0.0], [0.0, 0.0, 9.0]],
        fractional: vec![[0.0, 0.0, 0.0], [0.5, 0.5, 0.4]],
        species: vec![0, 1],
    };
    let quarter = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]];
    let mut symmetry = Vec::new();
    let mut current = chart::IDENTITY;
    for _ in 0..4 {
        symmetry.push(Operation {
            rotation: current,
            translation: [0.0; 3],
        });
        current = product(&quarter, &current);
    }
    let settings = Settings {
        constraints: Constraints {
            symmetry,
            ..Constraints::default()
        },
        ..Settings::default()
    };
    let chart = Chart::new(&crystal, &settings).unwrap();
    let space = Subspace::new(&Ctx::new(), &chart, &crystal, &settings).unwrap();
    let origin = chart.origin();
    let drift = |q: &[f64]| {
        space
            .symmetry_drift(&chart.configuration(q).unwrap())
            .unwrap()
    };
    assert!(drift(&origin).size < 1e-15);
    // Moving atom 1 along the axis, or the cell uniformly in the plane, is
    // symmetric.
    let mut along = origin.clone();
    along[5] += 0.3;
    along[6] += 0.02;
    along[7] += 0.02;
    assert!(drift(&along).size < 1e-15);
    // Moving it off the axis by 1e-3 Bohr is seen on atom 1: the half turn
    // sends the displacement to its negative, a miss of 2e-3 Bohr.
    let mut off = origin.clone();
    off[3] += 1e-3;
    let seen = drift(&off);
    assert_eq!(seen.atom, Some(1));
    assert!((seen.size - 2e-3).abs() < 1e-12, "{}", seen.size);
    // Stretching a but not b breaks the fourfold axis of the lattice.
    let mut stretched = origin;
    stretched[6] += 1e-3;
    let seen = drift(&stretched);
    assert_eq!(seen.atom, None);
    assert!(seen.size > SYMMETRY_TOLERANCE);
}
