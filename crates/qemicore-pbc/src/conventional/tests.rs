//! Independent finite generator closures exercise all 32 Laue-axis inputs.
use super::*;
use crate::{Crystal, Site, symmetry::Operation};
use std::collections::BTreeSet;

type Rotation = [[i32; 3]; 3];
const ID: Rotation = Operation::IDENTITY.rotation;
const C2: Rotation = [[-1, 0, 0], [0, -1, 0], [0, 0, 1]];
const X2: Rotation = [[1, 0, 0], [0, -1, 0], [0, 0, -1]];
const C4: Rotation = [[0, -1, 0], [1, 0, 0], [0, 0, 1]];
const C6: Rotation = [[1, -1, 0], [1, 0, 0], [0, 0, 1]];
const H2: Rotation = [[1, -1, 0], [0, -1, 0], [0, 0, -1]];
const CYCLE: Rotation = [[0, 0, 1], [1, 0, 0], [0, 1, 0]];
const SWAP: Rotation = [[0, 1, 0], [1, 0, 0], [0, 0, 1]];

fn product(a: Rotation, b: Rotation) -> Rotation {
    std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|k| a[i][k] * b[k][j]).sum()))
}

fn negative(r: Rotation) -> Rotation {
    r.map(|row| row.map(|x| -x))
}

fn families() -> Vec<(&'static str, bool, Vec<Rotation>)> {
    let inv = negative(ID);
    let mirror = negative(X2);
    let c3 = product(C6, C6);
    vec![
        ("1", false, vec![]),
        ("-1", false, vec![inv]),
        ("2", false, vec![C2]),
        ("m", false, vec![mirror]),
        ("2/m", false, vec![C2, inv]),
        ("222", false, vec![C2, X2]),
        ("mm2", false, vec![C2, mirror]),
        ("mmm", false, vec![C2, X2, inv]),
        ("4", false, vec![C4]),
        ("-4", false, vec![negative(C4)]),
        ("4/m", false, vec![C4, inv]),
        ("422", false, vec![C4, X2]),
        ("4mm", false, vec![C4, mirror]),
        ("-42m", false, vec![negative(C4), X2]),
        ("4/mmm", false, vec![C4, X2, inv]),
        ("3", true, vec![c3]),
        ("-3", true, vec![c3, inv]),
        ("32", true, vec![c3, H2]),
        ("3m", true, vec![c3, negative(H2)]),
        ("-3m", true, vec![c3, H2, inv]),
        ("6", true, vec![C6]),
        ("-6", true, vec![negative(C6)]),
        ("6/m", true, vec![C6, inv]),
        ("622", true, vec![C6, H2]),
        ("6mm", true, vec![C6, negative(H2)]),
        ("-6m2", true, vec![c3, H2, negative(C2)]),
        ("6/mmm", true, vec![C6, H2, inv]),
        ("23", false, vec![CYCLE, C2]),
        ("m-3", false, vec![CYCLE, C2, inv]),
        ("432", false, vec![CYCLE, C4]),
        ("-43m", false, vec![CYCLE, C2, SWAP]),
        ("m-3m", false, vec![CYCLE, C4, inv]),
    ]
}

fn close(generators: &[Rotation]) -> Vec<Rotation> {
    let mut seen = BTreeSet::from([ID]);
    let mut queue = vec![ID];
    let mut cursor = 0;
    while cursor < queue.len() {
        for &g in generators {
            let p = product(queue[cursor], g);
            if seen.insert(p) {
                queue.push(p);
                assert!(queue.len() <= 48);
            }
        }
        cursor += 1;
    }
    seen.into_iter().collect()
}

#[test]
fn all_32_classes_select_primitive_axes_in_sheared_and_left_handed_bases() {
    let ctx = Ctx::new();
    let settings = Settings {
        niggli: niggli::Settings {
            relative_tolerance: 1e-10,
            max_steps: 10_000,
        },
        max_plane_steps: 10_000,
    };
    let changes = [
        (ID, ID),
        (
            [[1, 2, 1], [0, 1, 1], [0, 0, 1]],
            [[1, -2, 1], [0, 1, -1], [0, 0, 1]],
        ),
        (
            [[1, 2, 1], [0, 1, 1], [0, 0, -1]],
            [[1, -2, -1], [0, 1, 1], [0, 0, -1]],
        ),
    ];
    for (symbol, hex, generators) in families() {
        let base = if hex {
            [[2., 0., 0.], [-1., 3_f64.sqrt(), 0.], [0., 0., 3.]]
        } else {
            [[2., 0., 0.], [0., 2., 0.], [0., 0., 2.]]
        };
        for (change, inverse) in changes {
            assert_eq!(product(change, inverse), ID);
            let vectors = std::array::from_fn(|i| {
                std::array::from_fn(|j| {
                    (0..3)
                        .map(|k| f64::from(change[k][i]) * base[k][j])
                        .sum::<f64>()
                })
            });
            let lattice = Lattice::new(vectors.map(|r: [f64; 3]| r.map(Length::bohr))).unwrap();
            let c = Crystal::new(
                &ctx,
                lattice,
                [true; 3],
                vec![Site {
                    z: 14,
                    fractional: [0.; 3],
                }],
            )
            .unwrap();
            let operations: Vec<_> = close(&generators)
                .into_iter()
                .map(|r| Operation {
                    rotation: product(product(inverse, r), change),
                    translation: [0.; 3],
                })
                .collect();
            let class = point_group::classify(&ctx, &c, &operations, Length::bohr(1e-7)).unwrap();
            assert_eq!(class.symbol, symbol);
            // Supplied groups intentionally need not be maximal; the unit tests
            // isolate axis selection, while public integration uses real detection.
            let result = select(&ctx, &lattice, &operations, class, settings).unwrap();
            assert_eq!(result.index, 1, "{symbol}");
            assert_eq!(result.centering, Centering::P, "{symbol}");
            assert!(result.lattice.is_right_handed(), "{symbol}");
            assert!(
                (result.lattice.volume_bohr3() / lattice.volume_bohr3() - 1.).abs() < 1e-10,
                "{symbol}"
            );
            assert_eq!(integer::determinant(result.transform).abs(), 1);
            assert_eq!(result.translation_numerators, [[0; 3]; 4]);
        }
    }
}

#[test]
fn monoclinic_body_centering_is_converted_to_unique_b_base_centering() {
    // Primitive vectors of an independently specified monoclinic I cell.
    // M maps them back to a=(2,0,0), b=(0,3,0), c=(-0.7,0,4).
    let lattice = Lattice::new(
        [[-1.35, 1.5, 2.], [0.65, -1.5, 2.], [1.35, 1.5, -2.]].map(|r| r.map(Length::bohr)),
    )
    .unwrap();
    let m = [[0, 1, 1], [1, 0, 1], [1, 1, 0]];
    let (d, translations) = integer::cosets(m).unwrap();
    assert_eq!(centering(d, translations).unwrap(), Centering::I);
    let corrected = normalize(&lattice, m, CrystalSystem::Monoclinic).unwrap();
    let (d, translations) = integer::cosets(corrected).unwrap();
    assert_eq!(centering(d, translations).unwrap(), Centering::C);
    let output = transformed(&lattice, corrected).unwrap();
    assert!(output.is_right_handed());
    let b = output.vectors_bohr()[1];
    assert!(b[0].abs() < 1e-12 && (b[1].abs() - 3.).abs() < 1e-12 && b[2].abs() < 1e-12);
    assert!((output.volume_bohr3() - 24.).abs() < 1e-10);
    assert!(orientation::dot(&lattice, corrected[0], corrected[2]) <= 0.);
}
