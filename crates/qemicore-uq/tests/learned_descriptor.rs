//! The reference descriptor against closed forms, its promised invariances
//! and finite differences of itself.
#![allow(clippy::cast_precision_loss, clippy::float_cmp)] // Exact equalities are the point: bits kept, values copied.

mod learned_support;

use learned_support::SplitMix64;
use qemicore_common::ctx::Ctx;
use qemicore_uq::learned::descriptor::{self, Descriptor, Settings};

fn describe(
    charges: &[f64],
    positions: &[[f64; 3]],
    max_atoms: usize,
    jacobian: bool,
) -> Descriptor {
    descriptor::run(
        &Ctx::new(),
        charges,
        positions,
        &Settings {
            max_atoms,
            jacobian,
        },
    )
    .expect("descriptor")
}

/// A bent five-atom molecule with no symmetry.
fn molecule() -> (Vec<f64>, Vec<[f64; 3]>) {
    (
        vec![6.0, 8.0, 1.0, 1.0, 7.0],
        vec![
            [0.0, 0.0, 0.0],
            [2.2, 0.3, -0.1],
            [-1.1, 1.6, 0.4],
            [-0.9, -1.5, 0.9],
            [0.7, 0.4, 2.6],
        ],
    )
}

/// A diatomic's Coulomb matrix is 2×2 and its eigenvalues are a closed form:
/// `(a + b)/2 ± √((a − b)²/4 + c²)`, `a, b = ½Z^2.4`, `c = Z₁Z₂/r`.
#[test]
fn a_diatomic_has_the_closed_form_spectrum() {
    let (z1, z2, r) = (1.0_f64, 9.0_f64, 1.733);
    let (a, b, c) = (0.5 * z1.powf(2.4), 0.5 * z2.powf(2.4), z1 * z2 / r);
    let root = (0.25 * (a - b) * (a - b) + c * c).sqrt();
    let got = describe(&[z1, z2], &[[0.0, 0.0, 0.0], [0.0, 0.0, r]], 4, false);
    assert_eq!(got.contract.name, "coulomb-eigenvalues");
    assert_eq!((got.contract.version, got.contract.length), (1, 4));
    let lower = 0.5 * (a + b) - root;
    // Descending, the two padding zeros where their value puts them.
    let mut expected = vec![0.5 * (a + b) + root, lower, 0.0, 0.0];
    expected.sort_by(|x, y| y.total_cmp(x));
    for (value, want) in got.features.iter().zip(&expected) {
        assert!((value - want).abs() < 1e-12, "{value} against {want}");
    }
    assert!(got.jacobian.is_none());

    // Its Jacobian is the closed form's derivative: only `c` depends on `r`.
    let with = describe(&[z1, z2], &[[0.0, 0.0, 0.0], [0.0, 0.0, r]], 2, true);
    let jacobian = with.jacobian.expect("jacobian");
    let slope = c / root * (-c / r);
    // Row 5 is the z coordinate of the second atom; row 2 of the first.
    assert!((jacobian[5 * 2] - slope).abs() < 1e-11);
    assert!((jacobian[5 * 2 + 1] + slope).abs() < 1e-11);
    assert!((jacobian[2 * 2] + slope).abs() < 1e-11);
    // Motion perpendicular to the bond changes nothing to first order.
    for row in [0, 1, 3, 4] {
        assert!(jacobian[row * 2].abs() < 1e-13 && jacobian[row * 2 + 1].abs() < 1e-13);
    }
}

/// The three invariances the descriptor contract promises.
#[test]
fn the_descriptor_is_invariant_under_permutation_rotation_and_translation() {
    let (charges, positions) = molecule();
    let reference = describe(&charges, &positions, 7, false).features;
    let close = |other: &[f64], what: &str| {
        for (a, b) in reference.iter().zip(other) {
            assert!((a - b).abs() < 1e-10, "{what}: {a} against {b}");
        }
    };

    for order in [[4, 2, 0, 3, 1], [1, 0, 3, 2, 4], [3, 4, 1, 0, 2]] {
        let permuted_charges: Vec<f64> = order.iter().map(|&i| charges[i]).collect();
        let permuted_positions: Vec<[f64; 3]> = order.iter().map(|&i| positions[i]).collect();
        close(
            &describe(&permuted_charges, &permuted_positions, 7, false).features,
            "permutation",
        );
    }

    let shifted: Vec<[f64; 3]> = positions
        .iter()
        .map(|p| [p[0] + 3.7, p[1] - 12.0, p[2] + 0.004])
        .collect();
    close(
        &describe(&charges, &shifted, 7, false).features,
        "translation",
    );

    // A rotation about an oblique axis, by Rodrigues' formula.
    let mut rng = SplitMix64(3);
    for _ in 0..4 {
        let axis = [rng.normal(), rng.normal(), rng.normal()];
        let norm = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
        let k = [axis[0] / norm, axis[1] / norm, axis[2] / norm];
        let (sin, cos) = rng.between(0.0, 6.0).sin_cos();
        let rotated: Vec<[f64; 3]> = positions
            .iter()
            .map(|p| {
                let cross = [
                    k[1] * p[2] - k[2] * p[1],
                    k[2] * p[0] - k[0] * p[2],
                    k[0] * p[1] - k[1] * p[0],
                ];
                let along = k[0] * p[0] + k[1] * p[1] + k[2] * p[2];
                [
                    p[0] * cos + cross[0] * sin + k[0] * along * (1.0 - cos),
                    p[1] * cos + cross[1] * sin + k[1] * along * (1.0 - cos),
                    p[2] * cos + cross[2] * sin + k[2] * along * (1.0 - cos),
                ]
            })
            .collect();
        close(&describe(&charges, &rotated, 7, false).features, "rotation");
    }
}

/// The Jacobian against central differences of the descriptor, and its two
/// structural properties: it annihilates rigid translations and its padding
/// columns are zero.
#[test]
fn the_jacobian_matches_finite_differences() {
    let (charges, positions) = molecule();
    let length = 7;
    let analytic = describe(&charges, &positions, length, true);
    let jacobian = analytic.jacobian.expect("jacobian");
    assert_eq!(jacobian.len(), 3 * charges.len() * length);
    let h = 1e-5;
    for atom in 0..charges.len() {
        for axis in 0..3 {
            let (mut plus, mut minus) = (positions.clone(), positions.clone());
            plus[atom][axis] += h;
            minus[atom][axis] -= h;
            let (up, down) = (
                describe(&charges, &plus, length, false).features,
                describe(&charges, &minus, length, false).features,
            );
            for feature in 0..length {
                let numeric = (up[feature] - down[feature]) / (2.0 * h);
                let got = jacobian[(3 * atom + axis) * length + feature];
                assert!(
                    (got - numeric).abs() < 1e-7,
                    "atom {atom} axis {axis} feature {feature}: {got} against {numeric}"
                );
            }
        }
    }
    for axis in 0..3 {
        for feature in 0..length {
            let net: f64 = (0..charges.len())
                .map(|atom| jacobian[(3 * atom + axis) * length + feature])
                .sum();
            assert!(net.abs() < 1e-10, "a translation moves feature {feature}");
        }
    }
    for (feature, value) in analytic.features.iter().enumerate() {
        if *value == 0.0 {
            for row in 0..3 * charges.len() {
                assert_eq!(jacobian[row * length + feature], 0.0);
            }
        }
    }
}

/// An equilateral triangle of equal atoms has a doubly degenerate Coulomb
/// eigenvalue: the descriptor exists and its Jacobian does not.
#[test]
fn a_degenerate_spectrum_has_a_descriptor_and_no_jacobian() {
    let charges = [1.0, 1.0, 1.0];
    let positions = [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [1.0, 3.0_f64.sqrt(), 0.0]];
    let features = describe(&charges, &positions, 3, false).features;
    assert!((features[1] - features[2]).abs() < 1e-12);
    let error = descriptor::run(
        &Ctx::new(),
        &charges,
        &positions,
        &Settings {
            max_atoms: 3,
            jacobian: true,
        },
    )
    .expect_err("degenerate");
    assert_eq!(error.code(), "UNSUPPORTED");
    assert!(error.to_string().contains("degenerate"), "{error}");
}

#[test]
fn malformed_geometries_are_refused() {
    let ctx = Ctx::new();
    let settings = Settings {
        max_atoms: 3,
        jacobian: false,
    };
    let origin = [0.0, 0.0, 0.0];
    let refused = |charges: &[f64], positions: &[[f64; 3]], code: &str| {
        let error = descriptor::run(&ctx, charges, positions, &settings).expect_err(code);
        assert_eq!(error.code(), code, "{error}");
    };
    refused(&[], &[], "INVALID_INPUT");
    refused(&[1.0, 1.0], &[origin], "INVALID_INPUT");
    refused(&[1.0, 0.0], &[origin, [1.0, 0.0, 0.0]], "INVALID_INPUT");
    refused(&[1.0, -2.0], &[origin, [1.0, 0.0, 0.0]], "INVALID_INPUT");
    refused(
        &[1.0, 1.0],
        &[origin, [f64::NAN, 0.0, 0.0]],
        "INVALID_INPUT",
    );
    // Two nuclei at one point.
    refused(&[1.0, 1.0], &[origin, origin], "INVALID_INPUT");
    // More atoms than the descriptor is long.
    refused(
        &[1.0; 4],
        &[origin, [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        "UNSUPPORTED",
    );
    let too_long = Settings {
        max_atoms: descriptor::MAX_ATOMS + 1,
        jacobian: false,
    };
    let error = descriptor::run(&ctx, &[1.0], &[origin], &too_long).expect_err("ceiling");
    assert_eq!(error.code(), "UNSUPPORTED");

    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    let error = descriptor::run(&cancelled, &[1.0], &[origin], &settings).expect_err("cancelled");
    assert_eq!(error.code(), "CANCELLED");
}
