//! Independent point-action checks for origin matching, without a reference runtime.
use qemicore_common::{ctx::Ctx, units::Length};
use qemicore_pbc::{
    Crystal, Lattice, Site,
    origin::{self, Settings},
    spacegroup::{self, SearchLimits},
    symmetry::Operation,
};

const SETTINGS: Settings = Settings {
    fractional_tolerance: 1e-10,
    max_candidates: 100_000,
    max_pair_tests: 10_000_000,
};
const ID: Operation = Operation::IDENTITY;
const INVERSION: Operation = Operation {
    rotation: [[-1, 0, 0], [0, -1, 0], [0, 0, -1]],
    translation: [0.; 3],
};
const MIRROR: Operation = Operation {
    rotation: [[1, 0, 0], [0, -1, 0], [0, 0, 1]],
    translation: [0.; 3],
};
const TWOFOLD: Operation = Operation {
    rotation: [[-1, 0, 0], [0, -1, 0], [0, 0, 1]],
    translation: [0.; 3],
};

fn action(op: Operation, point: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| {
        op.translation[i]
            + (0..3)
                .map(|j| f64::from(op.rotation[i][j]) * point[j])
                .sum::<f64>()
    })
}

fn shifted(input: &[Operation], shift: [f64; 3]) -> Vec<Operation> {
    input
        .iter()
        .map(|&op| {
            // Construct from action at a displaced origin, rather than using the
            // production component formula with explicit diagonal subtraction.
            let image = action(op, shift);
            Operation {
                rotation: op.rotation,
                translation: std::array::from_fn(|i| (image[i] - shift[i]).rem_euclid(1.)),
            }
        })
        .collect()
}

fn assert_commutes(source: &[Operation], target: &[Operation], shift: [f64; 3]) {
    let point = [0.137, -1.827, 2.391];
    let new_point = std::array::from_fn(|i| point[i] - shift[i]);
    let mut seen = vec![false; target.len()];
    for &source_op in source {
        let old_image = action(source_op, point);
        let matches: Vec<_> = target
            .iter()
            .enumerate()
            .filter(|(_, op)| {
                if op.rotation != source_op.rotation {
                    return false;
                }
                let image = action(**op, new_point);
                (0..3).all(|i| {
                    let d = old_image[i] - shift[i] - image[i];
                    (d - d.round()).abs() < 1e-9
                })
            })
            .map(|(i, _)| i)
            .collect();
        assert_eq!(matches.len(), 1);
        assert!(!seen[matches[0]]);
        seen[matches[0]] = true;
    }
    assert!(seen.iter().all(|&v| v));
}

#[test]
fn all_constraint_ranks_and_free_origin_directions() {
    let ctx = Ctx::new();
    for (ops, rank) in [
        (vec![ID], 0),
        (vec![ID, MIRROR], 1),
        (vec![ID, TWOFOLD], 2),
        (vec![ID, INVERSION], 3),
    ] {
        for shift in [[0.137, 0.291, 0.419], [-1.125, 3.375, -2.25], [0.5; 3]] {
            let target = shifted(&ops, shift);
            let result = origin::run(&ctx, &ops, &target, SETTINGS).unwrap();
            assert_eq!(result.constraint_rank, rank);
            let matched = result.matched.expect("an origin must exist");
            assert!(matched.origin.iter().all(|x| (0.0..1.0).contains(x)));
            assert!(matched.max_fractional_residual <= SETTINGS.fractional_tolerance);
            assert_commutes(&ops, &target, matched.origin);
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn sheared_fractional_axes_keep_free_directions_and_integer_images() {
    for shear in [-300, -3, 2, 300] {
        for rotation in [
            [[-1, 2 * shear, 0], [0, 1, 0], [0, 0, 1]],
            [[-1, 0, 2 * shear], [0, -1, 2], [0, 0, 1]],
        ] {
            let source = [
                ID,
                Operation {
                    rotation,
                    translation: [0.; 3],
                },
            ];
            let target = shifted(&source, [0.125, 0.375, 0.25]);
            let result = origin::run(&Ctx::new(), &source, &target, SETTINGS).unwrap();
            assert_commutes(&source, &target, result.matched.unwrap().origin);
        }
    }
}

#[test]
fn centered_groups_match_bijectively_without_assuming_operation_pairing() {
    let centers = [
        vec![[0.; 3], [0.5, 0.5, 0.]],
        vec![[0.; 3], [0.5; 3]],
        vec![[0.; 3], [0., 0.5, 0.5], [0.5, 0., 0.5], [0.5, 0.5, 0.]],
        vec![
            [0.; 3],
            [2. / 3., 1. / 3., 1. / 3.],
            [1. / 3., 2. / 3., 2. / 3.],
        ],
    ];
    for center in centers {
        let source: Vec<_> = [ID, INVERSION]
            .iter()
            .flat_map(|&op| {
                center
                    .iter()
                    .map(move |&translation| Operation { translation, ..op })
            })
            .collect();
        let mut target = shifted(&source, [0.271, 0.383, 0.117]);
        target.reverse();
        let result = origin::run(&Ctx::new(), &source, &target, SETTINGS).unwrap();
        assert_commutes(&source, &target, result.matched.unwrap().origin);
    }
}

#[test]
fn invariant_screw_glide_and_translation_components_do_not_match() {
    let screw = Operation {
        translation: [0., 0., 0.5],
        ..TWOFOLD
    };
    let glide = Operation {
        translation: [0.5, 0., 0.],
        ..MIRROR
    };
    for (source, target) in [
        (vec![ID, TWOFOLD], vec![ID, screw]),
        (vec![ID, MIRROR], vec![ID, glide]),
        (
            vec![
                ID,
                Operation {
                    translation: [0.5, 0.5, 0.],
                    ..ID
                },
            ],
            vec![
                ID,
                Operation {
                    translation: [0.5; 3],
                    ..ID
                },
            ],
        ),
        (vec![ID, MIRROR], vec![ID, TWOFOLD]),
        (vec![ID], vec![ID, MIRROR]),
    ] {
        let result = origin::run(&Ctx::new(), &source, &target, SETTINGS).unwrap();
        assert!(result.matched.is_none());
    }
}

#[test]
fn exact_work_limits_and_invalid_inputs_are_refused_without_leaks() {
    let ctx = Ctx::new();
    let source = [ID, INVERSION];
    let target = shifted(&source, [0.137, 0.291, 0.419]);
    let result = origin::run(&ctx, &source, &target, SETTINGS).unwrap();
    assert!(result.candidates > 1);
    let exact = Settings {
        max_candidates: result.candidates,
        max_pair_tests: result.pair_tests,
        ..SETTINGS
    };
    assert_eq!(origin::run(&ctx, &source, &target, exact).unwrap(), result);
    for settings in [
        Settings {
            max_candidates: result.candidates - 1,
            ..exact
        },
        Settings {
            max_pair_tests: result.pair_tests - 1,
            ..exact
        },
    ] {
        assert_eq!(
            origin::run(&ctx, &source, &target, settings)
                .unwrap_err()
                .code(),
            "UNSUPPORTED"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
    for tolerance in [0., -1., f64::NAN, f64::INFINITY, 1e-13, 1e-5] {
        assert!(
            origin::run(
                &ctx,
                &source,
                &target,
                Settings {
                    fractional_tolerance: tolerance,
                    ..SETTINGS
                }
            )
            .is_err()
        );
    }
    for bad in [
        vec![],
        vec![ID; 385],
        vec![ID, ID],
        vec![Operation {
            rotation: [[0; 3]; 3],
            ..ID
        }],
        vec![Operation {
            rotation: [[1, 1025, 0], [0, 1, 0], [0, 0, 1]],
            ..ID
        }],
        vec![Operation {
            translation: [f64::NAN; 3],
            ..ID
        }],
        vec![Operation {
            translation: [4_503_599_627_370_496.; 3],
            ..ID
        }],
        vec![
            ID,
            Operation {
                translation: [1e-10, 0., 0.],
                ..ID
            },
        ],
    ] {
        assert!(origin::run(&ctx, &bad, &target, SETTINGS).is_err());
        assert_eq!(ctx.memory().used(), 0);
    }
    ctx.cancel_token().cancel();
    assert_eq!(
        origin::run(&ctx, &source, &target, SETTINGS)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
}

#[test]
fn input_permutations_integer_images_and_threads_preserve_the_search() {
    let source = [ID, MIRROR, TWOFOLD, INVERSION];
    let target = shifted(&source, [0.125, 0.375, 0.25]);
    let expected = origin::run(&Ctx::new(), &source, &target, SETTINGS).unwrap();
    assert!(expected.matched.is_some());
    for threads in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let mut a = source.to_vec();
        let mut b = target.clone();
        a.reverse();
        b.rotate_left(2);
        for op in &mut a {
            op.translation = op.translation.map(|x| x - 2.);
        }
        for op in &mut b {
            op.translation = op.translation.map(|x| x + 3.);
        }
        let actual = pool.install(|| origin::run(&Ctx::new(), &a, &b, SETTINGS).unwrap());
        assert_eq!(actual, expected);
    }
}

#[test]
fn origins_from_independently_detected_fcc_motifs_reconstruct_point_actions() {
    let ctx = Ctx::new();
    let make = |shift: [f64; 3]| {
        Crystal::new(
            &ctx,
            Lattice::new([[6., 0., 0.], [0., 6., 0.], [0., 0., 6.]].map(|r| r.map(Length::bohr)))
                .unwrap(),
            [true; 3],
            [[0.; 3], [0., 0.5, 0.5], [0.5, 0., 0.5], [0.5, 0.5, 0.]]
                .map(|f| Site {
                    z: 14,
                    fractional: std::array::from_fn(|i| f[i] - shift[i]),
                })
                .to_vec(),
        )
        .unwrap()
    };
    let a = spacegroup::detect(
        &ctx,
        &make([0.; 3]),
        Length::bohr(1e-8),
        SearchLimits::default(),
    )
    .unwrap();
    let b = spacegroup::detect(
        &ctx,
        &make([0.137, 0.291, 0.419]),
        Length::bohr(1e-8),
        SearchLimits::default(),
    )
    .unwrap();
    assert_eq!(a.operations().len(), 192);
    let out = origin::run(&ctx, a.operations(), b.operations(), SETTINGS).unwrap();
    assert_commutes(a.operations(), b.operations(), out.matched.unwrap().origin);
}
