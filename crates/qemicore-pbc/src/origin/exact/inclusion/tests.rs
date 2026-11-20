use super::*;
use crate::symmetry::Operation;
use qemicore_common::ctx::{Progress, ProgressSink};
use std::sync::Arc;

const ID: [[i32; 3]; 3] = Operation::IDENTITY.rotation;
const INV: [[i32; 3]; 3] = [[-1, 0, 0], [0, -1, 0], [0, 0, -1]];
const LIMITS: Limits = Limits {
    max_source_operations: 1024,
    max_target_operations: 1024,
    max_candidates: 100_000,
    max_pair_tests: 10_000_000,
};
fn ops<'a>(
    rotations: &'a [[[i32; 3]; 3]],
    numerators: &'a [[i64; 3]],
    denominator: u32,
) -> Operations<'a> {
    Operations {
        rotations,
        numerators,
        denominator,
    }
}
fn gcd(mut a: i128, mut b: i128) -> i128 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

// Independent witness: common denominator across returned/input rationals and
// an explicit target-use mask, unlike the production inclusion membership path.
fn injection(source: Operations<'_>, target: Operations<'_>, origin: Origin) -> bool {
    let mut denominator = origin.denominator;
    for input in [source, target] {
        let d = i128::from(input.denominator);
        denominator = denominator / gcd(denominator, d) * d;
    }
    let mut used = vec![false; target.rotations.len()];
    for (rotation, translation) in source.rotations.iter().zip(source.numerators) {
        let translated: [i128; 3] = std::array::from_fn(|a| {
            let value = i128::from(translation[a]) * (denominator / i128::from(source.denominator));
            (value
                + (0..3)
                    .map(|b| {
                        (i128::from(rotation[a][b]) - i128::from(a == b))
                            * origin.numerators[b]
                            * (denominator / origin.denominator)
                    })
                    .sum::<i128>())
            .rem_euclid(denominator)
        });
        let matching = target
            .rotations
            .iter()
            .zip(target.numerators)
            .enumerate()
            .position(|(i, (r, t))| {
                !used[i]
                    && r == rotation
                    && (0..3).all(|a| {
                        translated[a]
                            == (i128::from(t[a]) * (denominator / i128::from(target.denominator)))
                                .rem_euclid(denominator)
                    })
            });
        let Some(index) = matching else { return false };
        used[index] = true;
    }
    true
}
fn verify(source: Operations<'_>, target: Operations<'_>, origin: Origin) {
    assert!(origin.denominator > 0);
    assert!(
        origin
            .numerators
            .iter()
            .all(|&v| (0..origin.denominator).contains(&v))
    );
    assert_eq!(
        origin.numerators.into_iter().fold(origin.denominator, gcd),
        1
    );
    assert!(injection(source, target, origin));
}

#[test]
fn all_ranks_nonleading_shears_and_directional_counts_have_independent_witnesses() {
    for (rank, rotation) in [
        ID,
        [[1, 0, 0], [0, 1, 0], [0, 0, -1]],
        [[1, 0, 0], [0, -1, 0], [0, 0, -1]],
        INV,
    ]
    .into_iter()
    .enumerate()
    {
        let rs = [rotation];
        let rt = [ID, rotation];
        let src = [[1, 2, 3]];
        let p = [1, 2, 3];
        let dst = [
            [0; 3],
            std::array::from_fn(|a| {
                src[0][a]
                    + (0..3)
                        .map(|b| (i64::from(rotation[a][b]) - i64::from(a == b)) * p[b])
                        .sum::<i64>()
            }),
        ];
        let source = ops(&rs, &src, 7);
        let target = ops(&rt, &dst, 7);
        let result = run(&Ctx::new(), source, target, LIMITS).unwrap();
        assert_eq!(result.constraint_rank, rank);
        verify(source, target, result.included_at.unwrap());
        let reverse = run(&Ctx::new(), target, source, LIMITS).unwrap();
        assert!(reverse.included_at.is_none());
        assert_eq!(reverse.candidates, 0);
        assert!(
            super::super::run(
                &Ctx::new(),
                source,
                target,
                super::super::Limits {
                    max_candidates: LIMITS.max_candidates,
                    max_pair_tests: LIMITS.max_pair_tests,
                }
            )
            .unwrap()
            .matched
            .is_none()
        );
    }
    let source_rotations = [
        [[1, 0, 0], [0, 1, 3], [0, 0, -1]],
        [[1, 2, 0], [0, -1, 0], [0, 0, 1]],
    ];
    let mut target_rotations = source_rotations.to_vec();
    target_rotations.push(ID);
    let translated: Vec<_> = target_rotations
        .iter()
        .map(|r| {
            std::array::from_fn(|a| {
                (0..3)
                    .map(|b| (i64::from(r[a][b]) - i64::from(a == b)) * [0, 2, 3][b])
                    .sum()
            })
        })
        .collect();
    let source = ops(&source_rotations, &[[0; 3]; 2], 11);
    let target = ops(&target_rotations, &translated, 11);
    let result = run(&Ctx::new(), source, target, LIMITS).unwrap();
    assert_eq!(result.constraint_rank, 2);
    verify(source, target, result.included_at.unwrap());
}

#[test]
fn complete_small_torus_oracle_covers_shared_origins_alternatives_and_exclusions() {
    let source_rotations = [
        [[-1, 0, 0], [0, 1, 0], [0, 0, 1]],
        [[1, 0, 0], [0, -1, 0], [0, 0, 1]],
        INV,
    ];
    let target_rotations = [source_rotations[0], source_rotations[1], INV, INV, ID];
    let source = ops(&source_rotations, &[[0; 3]; 3], 3);
    let (mut positive, mut negative) = (0, 0);
    for a in 0..3 {
        for b in 0..3 {
            for c in 0..3 {
                let numerators = [[a, 0, 0], [0, b, 0], [c; 3], [(c + 1) % 3, 0, 1], [0; 3]];
                let target = ops(&target_rotations, &numerators, 3);
                // Diagonal sign rotations with denominator three admit a complete
                // origin representative on the sixths grid; no production solver.
                let possible = (0..6).any(|x| {
                    (0..6).any(|y| {
                        (0..6).any(|z| {
                            injection(
                                source,
                                target,
                                Origin {
                                    numerators: [x, y, z],
                                    denominator: 6,
                                },
                            )
                        })
                    })
                });
                let result = run(&Ctx::new(), source, target, LIMITS).unwrap();
                assert_eq!(result.included_at.is_some(), possible);
                if let Some(origin) = result.included_at {
                    verify(source, target, origin);
                    positive += 1;
                } else {
                    negative += 1;
                }
            }
        }
    }
    assert!(positive > 0 && negative > 0);
}

#[test]
fn exact_aggregate_limits_and_one_short_never_return_a_partial_origin() {
    let source = ops(&[ID, INV], &[[0; 3]; 2], 7);
    let target = ops(&[INV, ID, INV], &[[1, 2, 3], [0; 3], [2, 3, 4]], 7);
    let expected = run(&Ctx::new(), source, target, LIMITS).unwrap();
    assert!(expected.candidates > 1);
    let exact = Limits {
        max_source_operations: 2,
        max_target_operations: 3,
        max_candidates: expected.candidates,
        max_pair_tests: expected.pair_tests,
    };
    assert_eq!(run(&Ctx::new(), source, target, exact).unwrap(), expected);
    for short in [
        Limits {
            max_source_operations: 1,
            ..exact
        },
        Limits {
            max_target_operations: 2,
            ..exact
        },
        Limits {
            max_candidates: exact.max_candidates - 1,
            ..exact
        },
        Limits {
            max_pair_tests: exact.max_pair_tests - 1,
            ..exact
        },
    ] {
        let ctx = Ctx::new();
        assert_eq!(
            run(&ctx, source, target, short).unwrap_err().code(),
            "UNSUPPORTED"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn explicit_large_target_domain_does_not_change_legacy_equality_domain() {
    let rotations = vec![ID; 512];
    let translations: Vec<_> = (0..512).map(|n| [n, 0, 0]).collect();
    let source = ops(&[ID], &[[511, 0, 0]], 512);
    let target = ops(&rotations, &translations, 512);
    let pairs = 512 * 511 / 2 + 512;
    let exact = Limits {
        max_source_operations: 1,
        max_target_operations: 512,
        max_candidates: 1,
        max_pair_tests: pairs,
    };
    let result = run(&Ctx::new(), source, target, exact).unwrap();
    assert_eq!(result.pair_tests, pairs);
    assert_eq!(result.candidates, 1);
    verify(source, target, result.included_at.unwrap());
    assert_eq!(
        super::super::run(
            &Ctx::new(),
            source,
            target,
            super::super::Limits {
                max_candidates: 1,
                max_pair_tests: pairs,
            }
        )
        .unwrap_err()
        .code(),
        "INVALID_INPUT"
    );
    assert_eq!(
        run(
            &Ctx::new(),
            source,
            target,
            Limits {
                max_pair_tests: pairs - 1,
                ..exact
            }
        )
        .unwrap_err()
        .code(),
        "UNSUPPORTED"
    );
}

#[test]
fn admitted_large_input_layout_and_one_short_release_storage_on_later_error() {
    assert!(std::mem::size_of::<super::super::Op>() + std::mem::size_of::<Operation>() <= 192);
    assert!(std::mem::size_of::<Work<'_>>() + std::mem::size_of::<Search>() + 384 <= 4096);
    let rotations = vec![ID; 8192];
    let translations = vec![[0; 3]; 8192];
    let source = ops(&[ID], &[[0; 3]], 1);
    let target = ops(&rotations, &translations, 1);
    let limits = Limits {
        max_target_operations: 8192,
        ..LIMITS
    };
    let bytes = 192 * 8193 + 4096;
    // Intentionally malformed duplicates: exact admission reaches semantic
    // validation; one byte less must fail admission first. Not a physical oracle.
    let ctx = Ctx::new().with_memory_limit(bytes);
    assert_eq!(
        run(&ctx, source, target, limits).unwrap_err().code(),
        "INVALID_INPUT"
    );
    assert_eq!(ctx.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert_eq!(
        run(&short, source, target, limits).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);
}

#[test]
fn invalid_duplicates_domains_and_zero_controls_precede_completed_exclusions() {
    let good = ops(&[ID], &[[0; 3]], 1);
    for bad in [
        Limits {
            max_source_operations: 0,
            ..LIMITS
        },
        Limits {
            max_target_operations: 0,
            ..LIMITS
        },
        Limits {
            max_candidates: 0,
            ..LIMITS
        },
        Limits {
            max_pair_tests: 0,
            ..LIMITS
        },
    ] {
        assert_eq!(
            run(&Ctx::new(), good, good, bad).unwrap_err().code(),
            "INVALID_INPUT"
        );
    }
    let invalid_rotation = [[2, 0, 0], [0, 1, 0], [0, 0, 1]];
    let too_large = [[1, 1025, 0], [0, 1, 0], [0, 0, 1]];
    for bad in [
        ops(&[], &[], 1),
        ops(&[ID], &[], 1),
        ops(&[ID], &[[0; 3]], 0),
        ops(&[invalid_rotation], &[[0; 3]], 1),
        ops(&[too_large], &[[0; 3]], 1),
        ops(&[ID, ID], &[[0; 3], [1, 0, 0]], 1),
    ] {
        assert_eq!(
            run(&Ctx::new(), good, bad, LIMITS).unwrap_err().code(),
            "INVALID_INPUT"
        );
        assert_eq!(
            run(&Ctx::new(), bad, good, LIMITS).unwrap_err().code(),
            "INVALID_INPUT"
        );
    }
}

struct Cancel {
    ctx: Ctx,
    stage: &'static str,
    iteration: Option<u64>,
}
impl ProgressSink for Cancel {
    fn emit(&self, p: &Progress) {
        if p.stage.ends_with(self.stage)
            && p.iteration == self.iteration
            && (self.iteration.is_some() || p.fraction == Some(1.))
        {
            self.ctx.cancel_token().cancel();
        }
    }
}
#[test]
fn entry_pair_candidate_and_both_final_outcomes_cancel_without_receipts() {
    let source = ops(&[ID, INV], &[[0; 3]; 2], 7);
    for identity in [[0; 3], [1, 0, 0]] {
        let numerators = [identity, [1, 2, 3]];
        let target = ops(&[ID, INV], &numerators, 7);
        for (stage, iteration) in [
            ("entry", None),
            ("origin/exact_inclusion/pairs", Some(1)),
            ("origin/exact_inclusion/candidates", Some(2)),
            ("origin/exact_inclusion", None),
        ] {
            let ctx = Ctx::new();
            let running = ctx.clone().with_progress(Arc::new(Cancel {
                ctx: ctx.clone(),
                stage,
                iteration,
            }));
            if stage == "entry" {
                ctx.cancel_token().cancel();
            }
            assert_eq!(
                run(&running, source, target, LIMITS).unwrap_err().code(),
                "CANCELLED"
            );
            assert_eq!(ctx.memory().used(), 0);
        }
    }
}

#[test]
fn rational_gauges_order_threads_and_equal_set_legacy_counts_are_preserved() {
    let rotations = [ID, INV];
    let src = [[0; 3]; 2];
    let dst = [[0; 3], [1, 2, 3]];
    let source = ops(&rotations, &src, 7);
    let target = ops(&rotations, &dst, 7);
    let expected = run(&Ctx::new(), source, target, LIMITS).unwrap();
    let equal = super::super::run(
        &Ctx::new(),
        source,
        target,
        super::super::Limits {
            max_candidates: LIMITS.max_candidates,
            max_pair_tests: LIMITS.max_pair_tests,
        },
    )
    .unwrap();
    assert_eq!(
        (
            expected.included_at,
            expected.constraint_rank,
            expected.candidates,
            expected.pair_tests
        ),
        (
            equal.matched,
            equal.constraint_rank,
            equal.candidates,
            equal.pair_tests
        )
    );
    let reordered = [INV, ID];
    let rescaled = [[2 + 14, 4 - 14, 6 + 28], [14, -14, 28]];
    for threads in [1, 2, 8] {
        let out = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| run(&Ctx::new(), source, ops(&reordered, &rescaled, 14), LIMITS).unwrap());
        assert_eq!(out, expected);
    }
    assert_eq!(src, [[0; 3]; 2]);
    assert_eq!(dst, [[0; 3], [1, 2, 3]]);
}
