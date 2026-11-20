//! The pair-power-mean descriptor against closed forms, its promised
//! invariances, finite differences of itself, and a reconstruction of the
//! distances it was built from.
#![allow(clippy::cast_precision_loss, clippy::float_cmp)] // Exact equalities are the point: bits kept, values copied.

mod learned_support;

use learned_support::{SplitMix64, Triatomic, add, apply, rotation};
use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_uq::learned::descriptor::Descriptor;
use qemicore_uq::learned::invariants::{self, MAX_ATOMS, Settings};

fn settings(composition: &[(u8, usize)], jacobian: bool) -> Settings {
    Settings {
        composition: composition.to_vec(),
        jacobian,
    }
}

fn describe(elements: &[u8], positions: &[[f64; 3]], composition: &[(u8, usize)]) -> Descriptor {
    invariants::run(
        &Ctx::new(),
        elements,
        positions,
        &settings(composition, true),
    )
    .expect("descriptor")
}

fn distance(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

/// For water the bags are H–H (one distance) and H–O (two), so the features
/// are `1/r₃`, the mean of `1/r₁, 1/r₂` and their root mean square.
#[test]
fn water_has_the_closed_form_features() {
    let positions = Triatomic::place(1.71, 1.93, 104.0_f64.to_radians());
    let got = describe(&Triatomic::ELEMENTS, &positions, &[(8, 1), (1, 2)]);
    assert_eq!(got.contract.name, "pair-power-means:1x2,8x1");
    assert_eq!((got.contract.version, got.contract.length), (1, 3));
    let (v1, v2) = (1.0 / 1.71, 1.0 / 1.93);
    let v3 = 1.0 / distance(&positions[1], &positions[2]);
    let expected = [v3, 0.5 * (v1 + v2), (0.5 * (v1 * v1 + v2 * v2)).sqrt()];
    for (value, want) in got.features.iter().zip(&expected) {
        assert!((value - want).abs() < 1e-15, "{value} against {want}");
    }
}

/// Nothing is lost: the two O–H distances come back from the features as
/// the roots of `t² − 2M₁t + (2M₁² − M₂²) = 0`, the power sums `p₁ = 2M₁`
/// and `p₂ = 2M₂²` turned into a polynomial by Newton's identities.
#[test]
fn the_distances_are_recovered_from_the_features() {
    let mut rng = SplitMix64(31);
    for _ in 0..50 {
        let positions = Triatomic::draw(&mut rng);
        let got = describe(&Triatomic::ELEMENTS, &positions, &[(1, 2), (8, 1)]);
        let (m1, m2) = (got.features[1], got.features[2]);
        let root = (m1 * m1 - (2.0 * m1 * m1 - m2 * m2)).max(0.0).sqrt();
        let mut recovered = [1.0 / (m1 + root), 1.0 / (m1 - root)];
        let mut actual = [
            distance(&positions[0], &positions[1]),
            distance(&positions[0], &positions[2]),
        ];
        recovered.sort_by(f64::total_cmp);
        actual.sort_by(f64::total_cmp);
        for (r, a) in recovered.iter().zip(&actual) {
            // The smaller root loses digits to cancellation as the bonds
            // approach each other.
            assert!((r - a).abs() < 1e-6, "{recovered:?} against {actual:?}");
        }
        assert!((1.0 / got.features[0] - distance(&positions[1], &positions[2])).abs() < 1e-12);
    }
}

/// A four-atom molecule of two elements with no symmetry.
fn peroxide() -> (Vec<u8>, Vec<[f64; 3]>) {
    (
        vec![8, 8, 1, 1],
        vec![
            [0.0, 0.0, 0.0],
            [2.74, 0.1, -0.05],
            [-0.6, 1.75, 0.2],
            [3.2, -0.4, 1.7],
        ],
    )
}

const PEROXIDE: [(u8, usize); 2] = [(1, 2), (8, 2)];

/// Translation, rotation and any renumbering of the atoms leave the
/// features unchanged, to rounding.
#[test]
fn the_features_are_invariant() {
    let (elements, positions) = peroxide();
    let reference = describe(&elements, &positions, &PEROXIDE);
    assert_eq!(reference.features.len(), 6);
    let mut rng = SplitMix64(3);
    for trial in 0..6 {
        let turn = rotation(&mut rng);
        let shift = [rng.between(-3.0, 3.0), 1.5, -0.7];
        let mut order = [0, 1, 2, 3];
        order.rotate_left(trial % 4);
        if trial % 2 == 1 {
            order.swap(0, 1);
        }
        let moved: Vec<[f64; 3]> = order
            .iter()
            .map(|&atom| add(&apply(&turn, &positions[atom]), &shift))
            .collect();
        let relabelled: Vec<u8> = order.iter().map(|&atom| elements[atom]).collect();
        let got = describe(&relabelled, &moved, &PEROXIDE);
        for (a, b) in got.features.iter().zip(&reference.features) {
            assert!((a - b).abs() < 1e-13, "trial {trial}: {a} against {b}");
        }
    }
}

/// The Jacobian against central differences of the features, at a generic
/// geometry and at one where two O–H distances are equal (where a sorted
/// descriptor has a kink and this one does not); its rows annihilate rigid
/// translations and infinitesimal rotations.
#[test]
fn the_jacobian_is_the_derivative_everywhere() {
    let (elements, generic) = peroxide();
    let mut symmetric = generic.clone();
    // Put H(2) at the same distance from O(0) as H(3) is from O(1).
    let target = distance(&generic[3], &generic[1]);
    let scale = target / distance(&generic[2], &generic[0]);
    for x in &mut symmetric[2] {
        *x *= scale;
    }
    for positions in [generic, symmetric] {
        let got = describe(&elements, &positions, &PEROXIDE);
        let length = got.features.len();
        let jacobian = got.jacobian.expect("jacobian");
        let h = 1e-5;
        for coordinate in 0..3 * positions.len() {
            let shifted = |sign: f64| {
                let mut moved = positions.clone();
                moved[coordinate / 3][coordinate % 3] += sign * h;
                describe(&elements, &moved, &PEROXIDE).features
            };
            let (plus, minus) = (shifted(1.0), shifted(-1.0));
            for k in 0..length {
                let numeric = (plus[k] - minus[k]) / (2.0 * h);
                let analytic = jacobian[coordinate * length + k];
                assert!(
                    (numeric - analytic).abs() < 1e-8,
                    "coordinate {coordinate}, feature {k}: {analytic:e} against {numeric:e}"
                );
            }
        }
        for k in 0..length {
            for axis in 0..3 {
                let translation: f64 = (0..positions.len())
                    .map(|atom| jacobian[(3 * atom + axis) * length + k])
                    .sum();
                assert!(translation.abs() < 1e-14);
            }
            // Rotation about z: δR = (−y, x, 0).
            let rotation: f64 = positions
                .iter()
                .enumerate()
                .map(|(atom, p)| {
                    -p[1] * jacobian[(3 * atom) * length + k]
                        + p[0] * jacobian[(3 * atom + 1) * length + k]
                })
                .sum();
            assert!(rotation.abs() < 1e-13);
        }
    }
}

/// At water's symmetric geometry the features do not change to first order
/// along the antisymmetric stretch: the Jacobian's projection on it is
/// zero, so any function of the features has no force along it there.
#[test]
fn the_antisymmetric_stretch_is_flat_at_the_symmetric_geometry() {
    let positions = Triatomic::place(1.81, 1.81, 104.5_f64.to_radians());
    let got = describe(&Triatomic::ELEMENTS, &positions, &[(1, 2), (8, 1)]);
    let jacobian = got.jacobian.expect("jacobian");
    // Stretch O–H1 and shrink O–H2 along their bonds.
    let unit = |atom: usize| {
        let r = distance(&positions[0], &positions[atom]);
        [
            positions[atom][0] / r,
            positions[atom][1] / r,
            positions[atom][2] / r,
        ]
    };
    let (u1, u2) = (unit(1), unit(2));
    for k in 0..3 {
        let along: f64 = (0..3)
            .map(|axis| {
                u1[axis] * jacobian[(3 + axis) * 3 + k] - u2[axis] * jacobian[(6 + axis) * 3 + k]
            })
            .sum();
        assert!(along.abs() < 1e-15, "feature {k}: {along:e}");
    }
}

/// Malformed input, another composition, coincident nuclei, the ceiling and
/// cancellation are refused.
#[test]
fn malformed_input_is_refused() {
    let ctx = Ctx::new();
    let water = Triatomic::place(1.8, 1.8, 1.8);
    let field = |error: QError| match error {
        QError::InvalidInput { field, .. } => field,
        other => format!("{other:?}"),
    };
    let run = |elements: &[u8], positions: &[[f64; 3]], composition: &[(u8, usize)]| {
        invariants::run(&ctx, elements, positions, &settings(composition, false))
    };
    let composition = [(1, 2), (8, 1)];
    assert_eq!(
        field(run(&[8, 1, 1], &water[..2], &composition).expect_err("lengths")),
        "learned.invariants"
    );
    assert_eq!(
        field(run(&[8, 1, 6], &water, &composition).expect_err("composition")),
        "learned.invariants"
    );
    let mut coincident = water;
    coincident[2] = coincident[1];
    assert_eq!(
        field(run(&[8, 1, 1], &coincident, &composition).expect_err("coincident")),
        "learned.invariants"
    );
    let mut infinite = water;
    infinite[1][0] = f64::INFINITY;
    assert_eq!(
        field(run(&[8, 1, 1], &infinite, &composition).expect_err("infinite")),
        "learned.invariants"
    );
    for bad in [
        vec![(1, 2), (1, 1)],
        vec![(0, 2)],
        vec![(1, 0), (8, 1)],
        vec![(1, 1)],
        vec![],
    ] {
        assert_eq!(
            field(invariants::contract(&bad).expect_err("composition")),
            "learned.invariants.composition"
        );
    }
    assert!(matches!(
        invariants::contract(&[(1, MAX_ATOMS + 1)]).expect_err("ceiling"),
        QError::Unsupported { .. }
    ));
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert!(matches!(
        invariants::run(
            &cancelled,
            &[8, 1, 1],
            &water,
            &settings(&composition, true)
        ),
        Err(QError::Cancelled { .. })
    ));
    // A descriptor without its Jacobian when none is asked for.
    let plain = run(&[1, 8, 1], &[water[1], water[0], water[2]], &composition).expect("plain");
    assert!(plain.jacobian.is_none());
}
