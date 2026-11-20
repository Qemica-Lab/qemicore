//! Independent generator closure, operation orders and native crystal detection.
use qemicore_common::{ctx::Ctx, units::Length};
use qemicore_pbc::{
    Crystal, Lattice, Site,
    point_group::{self, CrystalSystem, PointGroup},
    spacegroup::{self, SearchLimits},
    symmetry::Operation,
};
use std::collections::BTreeSet;

type Rotation = [[i32; 3]; 3];
type Family = (&'static str, CrystalSystem, Vec<Rotation>);
const ID: Rotation = Operation::IDENTITY.rotation;
const C2: Rotation = [[-1, 0, 0], [0, -1, 0], [0, 0, 1]];
const X2: Rotation = [[1, 0, 0], [0, -1, 0], [0, 0, -1]];
const C4: Rotation = [[0, -1, 0], [1, 0, 0], [0, 0, 1]];
const C6: Rotation = [[1, -1, 0], [1, 0, 0], [0, 0, 1]];
const H2: Rotation = [[1, -1, 0], [0, -1, 0], [0, 0, -1]];
const CYCLE: Rotation = [[0, 0, 1], [1, 0, 0], [0, 1, 0]];
const SWAP: Rotation = [[0, 1, 0], [1, 0, 0], [0, 0, 1]];

fn multiply(a: Rotation, b: Rotation) -> Rotation {
    std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|k| a[i][k] * b[k][j]).sum()))
}

fn negate(r: Rotation) -> Rotation {
    r.map(|row| row.map(|v| -v))
}

fn families() -> Vec<Family> {
    use CrystalSystem::{
        Cubic, Hexagonal, Monoclinic, Orthorhombic, Tetragonal, Triclinic, Trigonal,
    };
    let inversion = negate(ID);
    let mirror = negate(X2);
    let c3 = multiply(C6, C6);
    vec![
        ("1", Triclinic, vec![]),
        ("-1", Triclinic, vec![inversion]),
        ("2", Monoclinic, vec![C2]),
        ("m", Monoclinic, vec![mirror]),
        ("2/m", Monoclinic, vec![C2, inversion]),
        ("222", Orthorhombic, vec![C2, X2]),
        ("mm2", Orthorhombic, vec![C2, mirror]),
        ("mmm", Orthorhombic, vec![C2, X2, inversion]),
        ("4", Tetragonal, vec![C4]),
        ("-4", Tetragonal, vec![negate(C4)]),
        ("4/m", Tetragonal, vec![C4, inversion]),
        ("422", Tetragonal, vec![C4, X2]),
        ("4mm", Tetragonal, vec![C4, mirror]),
        ("-42m", Tetragonal, vec![negate(C4), X2]),
        ("4/mmm", Tetragonal, vec![C4, X2, inversion]),
        ("3", Trigonal, vec![c3]),
        ("-3", Trigonal, vec![c3, inversion]),
        ("32", Trigonal, vec![c3, H2]),
        ("3m", Trigonal, vec![c3, negate(H2)]),
        ("-3m", Trigonal, vec![c3, H2, inversion]),
        ("6", Hexagonal, vec![C6]),
        ("-6", Hexagonal, vec![negate(C6)]),
        ("6/m", Hexagonal, vec![C6, inversion]),
        ("622", Hexagonal, vec![C6, H2]),
        ("6mm", Hexagonal, vec![C6, negate(H2)]),
        ("-6m2", Hexagonal, vec![c3, H2, negate(C2)]),
        ("6/mmm", Hexagonal, vec![C6, H2, inversion]),
        ("23", Cubic, vec![CYCLE, C2]),
        ("m-3", Cubic, vec![CYCLE, C2, inversion]),
        ("432", Cubic, vec![CYCLE, C4]),
        ("-43m", Cubic, vec![CYCLE, C2, SWAP]),
        ("m-3m", Cubic, vec![CYCLE, C4, inversion]),
    ]
}

fn closure(generators: &[Rotation]) -> Vec<Operation> {
    let mut known = BTreeSet::from([ID]);
    let mut queue = vec![ID];
    let mut cursor = 0;
    while cursor < queue.len() {
        for &g in generators {
            let product = multiply(queue[cursor], g);
            if known.insert(product) {
                queue.push(product);
                assert!(queue.len() <= 48, "nonfinite generator fixture");
            }
        }
        cursor += 1;
    }
    known
        .into_iter()
        .map(|rotation| Operation {
            rotation,
            translation: [0.; 3],
        })
        .collect()
}

fn basis(system: CrystalSystem) -> [[f64; 3]; 3] {
    if matches!(system, CrystalSystem::Trigonal | CrystalSystem::Hexagonal) {
        [[1., 0., 0.], [-0.5, 3_f64.sqrt() / 2., 0.], [0., 0., 2.]]
    } else {
        [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]
    }
}

fn crystal(vectors: [[f64; 3]; 3], sites: Vec<Site>) -> Crystal {
    Crystal::new(
        &Ctx::new(),
        Lattice::new(vectors.map(|r| r.map(Length::bohr))).unwrap(),
        [true; 3],
        sites,
    )
    .unwrap()
}

fn mono(system: CrystalSystem) -> Crystal {
    crystal(
        basis(system),
        vec![Site {
            z: 14,
            fractional: [0.; 3],
        }],
    )
}

fn classify(c: &Crystal, operations: &[Operation]) -> PointGroup {
    let ctx = Ctx::new();
    let group = point_group::classify(&ctx, c, operations, Length::bohr(1e-7)).unwrap();
    assert_eq!(ctx.memory().used(), 0);
    group
}

fn reference_counts(operations: &[Operation]) -> [u32; 10] {
    let mut counts = [0; 10];
    for op in operations {
        let r = op.rotation;
        // Orientation from the scalar triple product, then finite matrix powers.
        // No trace, angle, production classifier or class-count table is used.
        let cross = [
            r[1][1] * r[2][2] - r[2][1] * r[1][2],
            r[2][1] * r[0][2] - r[0][1] * r[2][2],
            r[0][1] * r[1][2] - r[1][1] * r[0][2],
        ];
        let orientation: i32 = (0..3).map(|i| r[i][0] * cross[i]).sum();
        assert!(orientation == 1 || orientation == -1);
        let proper = if orientation == 1 { r } else { negate(r) };
        let mut power = ID;
        let order = (1..=6)
            .find(|_| {
                power = multiply(power, proper);
                power == ID
            })
            .unwrap();
        let index = [1, 2, 3, 4, 6].iter().position(|&n| n == order).unwrap();
        counts[index + if orientation == 1 { 0 } else { 5 }] += 1;
    }
    counts
}

#[test]
fn all_32_classes_match_independent_generator_closure_and_operation_orders() {
    let mut signatures = BTreeSet::new();
    for (symbol, system, generators) in families() {
        let ops = closure(&generators);
        let result = classify(&mono(system), &ops);
        assert_eq!(result.symbol, symbol);
        assert_eq!(result.crystal_system, system);
        assert_eq!(result.order as usize, ops.len());
        assert_eq!(result.operation_counts, reference_counts(&ops), "{symbol}");
        assert_eq!(
            result.centrosymmetric,
            ops.iter().any(|op| op.rotation == negate(ID))
        );
        assert_eq!(
            result.preserves_handedness,
            result.operation_counts[5..].iter().sum::<u32>() == 0
        );
        assert!(signatures.insert(result.operation_counts));
        let value = serde_json::to_value(result).unwrap();
        assert_eq!(value["symbol"], symbol);
        assert_eq!(value["method"], point_group::METHOD);
    }
    assert_eq!(signatures.len(), 32);
}

#[test]
fn trigonal_vertical_mirrors_are_not_counted_as_threefold_rotoinversions() {
    let c = mono(CrystalSystem::Trigonal);
    let c3 = multiply(C6, C6);
    let mirror_group = closure(&[c3, negate(H2)]);
    let centrosymmetric_group = closure(&[c3, negate(ID)]);
    let mirrors = classify(&c, &mirror_group);
    let rotoinversions = classify(&c, &centrosymmetric_group);
    assert_eq!(mirrors.symbol, "3m");
    assert_eq!(mirrors.operation_counts, reference_counts(&mirror_group));
    assert_eq!(mirrors.operation_counts[6], 3);
    assert_eq!(mirrors.operation_counts[7], 0);
    assert!(!mirrors.centrosymmetric);
    assert_eq!(rotoinversions.symbol, "-3");
    assert_eq!(
        rotoinversions.operation_counts,
        reference_counts(&centrosymmetric_group)
    );
    assert_eq!(rotoinversions.operation_counts[6], 0);
    assert_eq!(rotoinversions.operation_counts[7], 2);
    assert!(rotoinversions.centrosymmetric);
}

#[test]
fn every_class_is_invariant_under_shear_handedness_permutation_and_duplicates() {
    let u = [[1, 2, 0], [0, 1, 0], [0, 0, -1]];
    let inverse = [[1, -2, 0], [0, 1, 0], [0, 0, -1]];
    for (_, system, generators) in families() {
        let ops = closure(&generators);
        let expected = classify(&mono(system), &ops);
        let old = basis(system);
        let vectors = std::array::from_fn(|j| {
            std::array::from_fn(|axis| (0..3).map(|i| f64::from(u[i][j]) * old[i][axis]).sum())
        });
        let mut transformed: Vec<_> = ops
            .iter()
            .rev()
            .map(|op| Operation {
                rotation: multiply(multiply(inverse, op.rotation), u),
                translation: [0.; 3],
            })
            .collect();
        transformed.extend(transformed.clone());
        let c = crystal(
            vectors,
            vec![Site {
                z: 14,
                fractional: [0.; 3],
            }],
        );
        assert_eq!(classify(&c, &transformed), expected);
    }
}

#[test]
fn detected_centered_and_nonsymmorphic_motifs_factor_out_translations() {
    let ctx = Ctx::new();
    let fcc = [[0., 0., 0.], [0., 0.5, 0.5], [0.5, 0., 0.5], [0.5, 0.5, 0.]];
    for (second_species, symbol, order, affine) in [
        (None, "m-3m", 48, 192),
        (Some(14), "m-3m", 48, 192),
        (Some(8), "-43m", 24, 96),
    ] {
        let mut sites: Vec<_> = fcc
            .into_iter()
            .map(|fractional| Site { z: 14, fractional })
            .collect();
        if let Some(z) = second_species {
            sites.extend(fcc.into_iter().map(|p| Site {
                z,
                fractional: p.map(|v| v + 0.25),
            }));
        }
        let c = crystal(basis(CrystalSystem::Cubic), sites);
        let d = spacegroup::detect(&ctx, &c, Length::bohr(1e-7), SearchLimits::default()).unwrap();
        assert_eq!(d.operations().len(), affine);
        let group = point_group::from_detection(&ctx, &d).unwrap();
        assert_eq!((group.symbol, group.order), (symbol, order));
        assert_eq!(classify(&c, d.operations()), group);
        // Origin shifts alter affine translations, not the rotational quotient.
        let shift = [0.13, 0.27, 0.39];
        let moved = crystal(
            basis(CrystalSystem::Cubic),
            c.sites()
                .iter()
                .map(|s| Site {
                    z: s.z,
                    fractional: std::array::from_fn(|i| s.fractional[i] + shift[i]),
                })
                .collect(),
        );
        let translated: Vec<_> = d
            .operations()
            .iter()
            .map(|op| Operation {
                rotation: op.rotation,
                translation: std::array::from_fn(|i| {
                    op.translation[i] + shift[i]
                        - (0..3)
                            .map(|j| f64::from(op.rotation[i][j]) * shift[j])
                            .sum::<f64>()
                }),
            })
            .collect();
        assert_eq!(classify(&moved, &translated), group);
    }
}

#[test]
fn supplied_subgroups_are_not_promoted_to_maximal_crystal_symmetry() {
    let c = mono(CrystalSystem::Cubic);
    assert_eq!(classify(&c, &[]).symbol, "1");
    assert_eq!(classify(&c, &closure(&[C4])).symbol, "4");
    let identity = Operation {
        translation: [1., -2., 3.],
        ..Operation::IDENTITY
    };
    assert_eq!(classify(&c, &[identity, Operation::IDENTITY]).symbol, "1");
}

#[test]
fn invalid_geometry_groups_and_resource_failures_return_no_classification() {
    let c = mono(CrystalSystem::Cubic);
    let ctx = Ctx::new();
    let op = |rotation| Operation {
        rotation,
        translation: [0.; 3],
    };
    for ops in [
        vec![op(C4)],
        vec![Operation::IDENTITY, op(C4)],
        vec![Operation::IDENTITY, op([[2, 0, 0], [0, 1, 0], [0, 0, 1]])],
        vec![Operation::IDENTITY, op([[1, 1, 0], [0, 1, 0], [0, 0, 1]])],
        vec![
            Operation::IDENTITY,
            op([[1, 1025, 0], [0, 1, 0], [0, 0, 1]]),
        ],
        vec![Operation {
            translation: [0.1, 0., 0.],
            ..Operation::IDENTITY
        }],
        vec![Operation {
            translation: [f64::NAN, 0., 0.],
            ..Operation::IDENTITY
        }],
        vec![Operation::IDENTITY; 385],
    ] {
        assert!(point_group::classify(&ctx, &c, &ops, Length::bohr(1e-7)).is_err());
        assert_eq!(ctx.memory().used(), 0);
    }
    for tolerance in [0., -1., f64::INFINITY, f64::NAN, 1.] {
        assert!(point_group::classify(&ctx, &c, &[], Length::bohr(tolerance)).is_err());
    }
    let d = spacegroup::detect(&ctx, &c, Length::bohr(1e-7), SearchLimits::default()).unwrap();
    let tiny = Ctx::new().with_memory_limit(1 << 20);
    let many = crystal(
        basis(CrystalSystem::Cubic),
        vec![
            Site {
                z: 14,
                fractional: [0.; 3]
            };
            10_000
        ],
    );
    assert_eq!(
        point_group::classify(&tiny, &many, &[Operation::IDENTITY], Length::bohr(1e-7))
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(tiny.memory().used(), 0);
    assert_eq!(point_group::from_detection(&tiny, &d).unwrap().order, 48);
    tiny.cancel_token().cancel();
    assert_eq!(
        point_group::from_detection(&tiny, &d).unwrap_err().code(),
        "CANCELLED"
    );
    assert_eq!(
        point_group::classify(&tiny, &c, &[], Length::bohr(1e-7))
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(tiny.memory().used(), 0);
}

#[test]
fn serialized_classifications_are_identical_at_one_two_and_eight_threads() {
    let calculate = |threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                families()
                    .into_iter()
                    .map(|(_, system, generators)| {
                        serde_json::to_string(&classify(&mono(system), &closure(&generators)))
                            .unwrap()
                    })
                    .collect::<Vec<_>>()
            })
    };
    let first = calculate(1);
    assert_eq!(first, calculate(2));
    assert_eq!(first, calculate(8));
}
