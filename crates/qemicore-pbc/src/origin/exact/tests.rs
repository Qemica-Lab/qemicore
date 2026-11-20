use super::*;
use qemicore_common::ctx::{Progress, ProgressSink};
use std::sync::Arc;

const ID: [[i32; 3]; 3] = Operation::IDENTITY.rotation;
const INVERT: [[i32; 3]; 3] = [[-1, 0, 0], [0, -1, 0], [0, 0, -1]];
const LIMITS: Limits = Limits {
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

// Independent verifier: use the LCM of all three denominators, not the solver's
// internal determinant scaling, and check an explicit exact multiset bijection.
fn verify(source: Operations<'_>, target: Operations<'_>, origin: Origin) {
    assert!(origin.denominator > 0);
    assert!(
        origin
            .numerators
            .iter()
            .all(|&n| (0..origin.denominator).contains(&n))
    );
    let gcd = |mut a: i128, mut b: i128| {
        while b != 0 {
            (a, b) = (b, a % b);
        }
        a
    };
    assert_eq!(
        origin.numerators.into_iter().fold(origin.denominator, gcd),
        1
    );
    let mut d = origin.denominator;
    for input in [source, target] {
        let n = i128::from(input.denominator);
        d = (d / gcd(d, n)).checked_mul(n).unwrap();
    }
    let mut used = vec![false; target.rotations.len()];
    for (r, t) in source.rotations.iter().zip(source.numerators) {
        let transformed: [i128; 3] = std::array::from_fn(|a| {
            let mut value = i128::from(t[a]).rem_euclid(i128::from(source.denominator))
                * (d / i128::from(source.denominator));
            for (j, &n) in origin.numerators.iter().enumerate() {
                value += (i128::from(r[a][j]) - i128::from(a == j)) * n * (d / origin.denominator);
            }
            value.rem_euclid(d)
        });
        let index = target
            .rotations
            .iter()
            .zip(target.numerators)
            .enumerate()
            .position(|(j, (s, u))| {
                !used[j]
                    && r == s
                    && (0..3).all(|a| {
                        transformed[a]
                            == i128::from(u[a]).rem_euclid(i128::from(target.denominator))
                                * (d / i128::from(target.denominator))
                    })
            })
            .expect("independent exact bijection");
        used[index] = true;
    }
    assert!(used.iter().all(|&v| v));
}

#[test]
fn all_ranks_nonleading_pivots_and_exact_exclusions() {
    let rotations = [
        ID,
        [[1, 0, 0], [0, 1, 0], [0, 0, -1]],
        [[1, 0, 0], [0, -1, 0], [0, 0, -1]],
        INVERT,
    ];
    for (rank, rotation) in rotations.into_iter().enumerate() {
        let rs = [ID, rotation];
        let src = [[0; 3], [1, 2, 3]];
        let p = [1, 2, 3];
        let dst = [
            src[0],
            std::array::from_fn(|a| {
                src[1][a]
                    + (0..3)
                        .map(|j| (i64::from(rotation[a][j]) - i64::from(a == j)) * p[j])
                        .sum::<i64>()
            }),
        ];
        let source = ops(&rs, &src, 12);
        let target = ops(&rs, &dst, 12);
        let out = run(&Ctx::new(), source, target, LIMITS).unwrap();
        assert_eq!(out.constraint_rank, rank);
        verify(source, target, out.matched.unwrap());
        let mut impossible = dst;
        // An origin can never modify the identity operation's translation.
        impossible[0][0] = 5;
        let out = run(&Ctx::new(), source, ops(&rs, &impossible, 12), LIMITS).unwrap();
        assert!(out.matched.is_none());
        assert_eq!(out.constraint_rank, rank);
        assert!(out.candidates > 0);
    }
}

#[test]
fn nonleading_sheared_pivot_has_independently_verified_fraction() {
    let rs = [
        [[1, 0, 0], [0, 1, 3], [0, 0, -1]],
        [[1, 2, 0], [0, -1, 0], [0, 0, 1]],
    ];
    let src = [[0; 3]; 2];
    let p = [0, 2, 3];
    let dst = rs.map(|r| {
        std::array::from_fn(|a| {
            (0..3)
                .map(|j| (i64::from(r[a][j]) - i64::from(a == j)) * p[j])
                .sum()
        })
    });
    let source = ops(&rs, &src, 7);
    let target = ops(&rs, &dst, 7);
    let out = run(&Ctx::new(), source, target, LIMITS).unwrap();
    assert_eq!(out.constraint_rank, 2);
    assert_eq!(out.matched.unwrap().numerators[0], 0);
    verify(source, target, out.matched.unwrap());
}

#[test]
fn same_rotation_alternatives_permutation_rescaling_and_source_immutability() {
    let rs = [INVERT; 3];
    let src = [[0, 0, 0], [1, 2, 3], [3, 1, 2]];
    let dst = src.map(|t| [t[0] - 2, t[1] - 4, t[2] - 6]);
    let source = ops(&rs, &src, 7);
    let target = ops(&rs, &dst, 7);
    let expected = run(&Ctx::new(), source, target, LIMITS).unwrap();
    verify(source, target, expected.matched.unwrap());
    let reordered = [src[2], src[0], src[1]].map(|t| t.map(|v| v * 3 + 21));
    let reordered_target = [dst[1], dst[2], dst[0]].map(|t| t.map(|v| v * 5 - 35));
    assert_eq!(
        run(
            &Ctx::new(),
            ops(&rs, &reordered, 21),
            ops(&rs, &reordered_target, 35),
            LIMITS
        )
        .unwrap(),
        expected
    );
    assert_eq!(src, [[0, 0, 0], [1, 2, 3], [3, 1, 2]]);
    assert_eq!(dst, [[-2, -4, -6], [-1, -2, -3], [1, -3, -4]]);
}

#[test]
fn screw_glide_and_rotation_multiset_mismatches_are_exact() {
    for r in [
        [[1, 0, 0], [0, -1, 0], [0, 0, -1]],
        [[-1, 0, 0], [0, 1, 0], [0, 0, 1]],
    ] {
        let axis = usize::from(r[0][0] != 1);
        let rs = [r];
        let source = [[0; 3]];
        let mut target = source;
        target[0][axis] = 1;
        assert!(
            run(
                &Ctx::new(),
                ops(&rs, &source, 2),
                ops(&rs, &target, 2),
                LIMITS
            )
            .unwrap()
            .matched
            .is_none()
        );
    }
    let out = run(
        &Ctx::new(),
        ops(&[ID], &[[0; 3]], 1),
        ops(&[INVERT], &[[0; 3]], 1),
        LIMITS,
    )
    .unwrap();
    assert_eq!(
        out,
        Search {
            matched: None,
            constraint_rank: 0,
            candidates: 0,
            pair_tests: 0
        }
    );
}

#[test]
fn extreme_denominators_numerators_and_float_indistinguishable_fractions() {
    let rs = [ID];
    let a = [[2_147_483_647, 0, 0]];
    let b = [[2_147_483_646, 0, 0]];
    let d1 = u32::MAX;
    let d2 = u32::MAX - 2;
    assert_eq!(
        (a[0][0] as f64 / f64::from(d1)).to_bits(),
        (b[0][0] as f64 / f64::from(d2)).to_bits()
    );
    let out = run(&Ctx::new(), ops(&rs, &a, d1), ops(&rs, &b, d2), LIMITS).unwrap();
    assert!(out.matched.is_none());
    assert_eq!(out.candidates, 1);
    let rs = [INVERT];
    let src = [[i64::MIN, i64::MAX, -1]];
    let dst = [[i64::MAX, i64::MIN, 1]];
    let source = ops(&rs, &src, d1);
    let target = ops(&rs, &dst, d2);
    verify(
        source,
        target,
        run(&Ctx::new(), source, target, LIMITS)
            .unwrap()
            .matched
            .unwrap(),
    );
    let large = [[[1, 1024, 1024], [0, 1, 1024], [0, 0, 1]]];
    let input = ops(&large, &src, d1);
    let out = run(&Ctx::new(), input, input, LIMITS).unwrap();
    assert_eq!(out.constraint_rank, 2);
    assert_eq!(
        out.matched.unwrap(),
        Origin {
            numerators: [0; 3],
            denominator: 1
        }
    );
    let shifted = [[i64::MAX - 1, i64::MIN + 1, -1]];
    let target = ops(&large, &shifted, d1);
    let out = run(&Ctx::new(), input, target, LIMITS).unwrap();
    assert!(out.candidates > 1);
    verify(input, target, out.matched.unwrap());
}

#[test]
fn exact_and_one_short_global_work_limits() {
    let rs = [ID, INVERT];
    let src = [[0; 3]; 2];
    for dst in [[[0; 3], [1, 2, 3]], [[1, 0, 0], [1, 2, 3]]] {
        let source = ops(&rs, &src, 7);
        let target = ops(&rs, &dst, 7);
        let expected = run(&Ctx::new(), source, target, LIMITS).unwrap();
        assert!(expected.candidates > 1 && expected.pair_tests > 2);
        let exact = Limits {
            max_candidates: expected.candidates,
            max_pair_tests: expected.pair_tests,
        };
        assert_eq!(run(&Ctx::new(), source, target, exact).unwrap(), expected);
        for limit in [
            Limits {
                max_candidates: expected.candidates - 1,
                ..exact
            },
            Limits {
                max_pair_tests: expected.pair_tests - 1,
                ..exact
            },
        ] {
            assert!(matches!(
                run(&Ctx::new(), source, target, limit),
                Err(QError::Unsupported { .. })
            ));
        }
    }
    let source = ops(&rs, &src, 1);
    let out = run(&Ctx::new(), source, source, LIMITS).unwrap();
    // Two input separation visits plus 1+2 matching visits, including used target.
    assert_eq!((out.candidates, out.pair_tests), (1, 5));
}

#[test]
fn invalid_operations_controls_and_exact_duplicates_are_refused() {
    let rs = [ID];
    let ns = [[0; 3]];
    let good = ops(&rs, &ns, 1);
    let duplicate_rs = [ID; 2];
    let duplicate_ns = [[0; 3], [2, -2, 4]];
    let oversized_rs = [ID; 385];
    // Distinct translations, so only the 384-operation cap can refuse this set.
    let oversized_ns: Vec<[i64; 3]> = (0..385).map(|n| [n, 0, 0]).collect();
    let oversized = ops(&oversized_rs, &oversized_ns, 385);
    let invalid_rs = [[[2, 0, 0], [0, 1, 0], [0, 0, 1]]];
    let too_large = [[[1, 1025, 0], [0, 1, 0], [0, 0, 1]]];
    let minimum = [[[1, i32::MIN, 0], [0, 1, 0], [0, 0, 1]]];
    for bad in [
        ops(&[], &[], 1),
        ops(&rs, &[], 1),
        ops(&rs, &ns, 0),
        ops(&duplicate_rs, &duplicate_ns, 2),
        oversized,
        ops(&invalid_rs, &ns, 1),
        ops(&too_large, &ns, 1),
        ops(&minimum, &ns, 1),
    ] {
        assert!(run(&Ctx::new(), bad, good, LIMITS).is_err());
        assert!(run(&Ctx::new(), good, bad, LIMITS).is_err());
    }
    for (source, target) in [(oversized, good), (good, oversized)] {
        assert!(matches!(
            run(&Ctx::new(), source, target, LIMITS),
            Err(QError::InvalidInput { message, .. }) if message.contains("1 through 384")
        ));
    }
    for limits in [
        Limits {
            max_candidates: 0,
            ..LIMITS
        },
        Limits {
            max_pair_tests: 0,
            ..LIMITS
        },
    ] {
        assert!(run(&Ctx::new(), good, good, limits).is_err());
    }
}

struct Cancel {
    ctx: Ctx,
    stage: &'static str,
    iteration: Option<u64>,
}
impl ProgressSink for Cancel {
    fn emit(&self, progress: &Progress) {
        if progress.stage.ends_with(self.stage)
            && progress.iteration == self.iteration
            && (self.iteration.is_some() || progress.fraction == Some(1.))
        {
            self.ctx.cancel_token().cancel();
        }
    }
}

#[test]
fn entry_pair_candidate_and_final_cancellation_never_return_an_outcome() {
    let rs = [ID, INVERT];
    let src = [[0; 3]; 2];
    for dst in [[[0; 3], [1, 2, 3]], [[1, 0, 0], [1, 2, 3]]] {
        for (stage, iteration) in [
            ("entry", None),
            ("origin/exact/pairs", Some(1)),
            ("origin/exact/pairs", Some(4)),
            ("origin/exact/candidates", Some(2)),
            ("origin/exact", None),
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
            assert!(matches!(
                run(&running, ops(&rs, &src, 7), ops(&rs, &dst, 7), LIMITS),
                Err(QError::Cancelled { .. })
            ));
            assert_eq!(ctx.memory().used(), 0);
        }
    }
    let ctx = Ctx::new();
    let running = ctx.clone().with_progress(Arc::new(Cancel {
        ctx: ctx.clone(),
        stage: "origin/exact",
        iteration: None,
    }));
    assert!(matches!(
        run(
            &running,
            ops(&[ID], &[[0; 3]], 1),
            ops(&[INVERT], &[[0; 3]], 1),
            LIMITS
        ),
        Err(QError::Cancelled { .. })
    ));
}

#[test]
fn deterministic_threads_and_fixed_memory_accounting() {
    assert!(std::mem::size_of::<Op>() + std::mem::size_of::<Operation>() <= 192);
    let rs = [INVERT];
    let src = [[0; 3]];
    let dst = [[1, 2, 3]];
    let expected = run(&Ctx::new(), ops(&rs, &src, 7), ops(&rs, &dst, 7), LIMITS).unwrap();
    for threads in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let ctx = Ctx::new();
        assert_eq!(
            pool.install(|| run(&ctx, ops(&rs, &src, 7), ops(&rs, &dst, 7), LIMITS))
                .unwrap(),
            expected
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn checked_arithmetic_overflow_is_unresolved_not_non_equivalence() {
    for result in [
        math::add(i128::MAX, 1),
        math::sub(i128::MIN, 1),
        math::mul(i128::MAX, 2),
        math::lcm(i128::MAX, 2),
    ] {
        assert!(matches!(result, Err(QError::Unsupported { .. })));
    }
}

#[test]
fn maximum_operation_count_preserves_exact_pair_accounting() {
    let rotations = [ID; 384];
    let source: Vec<_> = (0..384).map(|i| [i, 0, 0]).collect();
    let target: Vec<_> = (0..384).rev().map(|i| [2 * i, 0, 0]).collect();
    // Two complete separation triangles, then the complete greedy matching
    // triangle, including visits to previously used targets.
    let pairs = 384 * 383 + 384 * 385 / 2;
    let limits = Limits {
        max_candidates: 1,
        max_pair_tests: pairs,
    };
    let a = ops(&rotations, &source, 384);
    let b = ops(&rotations, &target, 768);
    let ctx = Ctx::new();
    let result = run(&ctx, a, b, limits).unwrap();
    assert_eq!(
        result,
        Search {
            matched: Some(Origin {
                numerators: [0; 3],
                denominator: 1
            }),
            constraint_rank: 0,
            candidates: 1,
            pair_tests: pairs,
        }
    );
    verify(a, b, result.matched.unwrap());
    assert_eq!(ctx.memory().used(), 0);
    assert!(matches!(
        run(
            &ctx,
            a,
            b,
            Limits {
                max_pair_tests: pairs - 1,
                ..limits
            }
        ),
        Err(QError::Unsupported { .. })
    ));
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn exhaustive_small_torus_oracle_agrees_on_matches_and_exclusions() {
    // For these diagonal sign rotations and denominator-three translations,
    // every constrained coordinate has a representative on the sixths grid.
    // Thus this grid is a complete independent oracle for these fixtures,
    // including same-rotation translation alternatives and inconsistent rows.
    let rotations = [[[-1, 0, 0], [0, 1, 0], [0, 0, -1]], INVERT, INVERT];
    let source = [[0; 3], [0; 3], [1, 1, 1]];
    let mut matches = 0;
    let mut exclusions = 0;
    for code in 0_i64..81 {
        let digits = [code % 3, (code / 3) % 3, (code / 9) % 3, (code / 27) % 3];
        let target = [
            [digits[0], 0, digits[1]],
            [digits[2], digits[3], digits[0]],
            [digits[2] + 1, digits[3] + 1, digits[0] + 1],
        ];
        let mut oracle = false;
        for x in 0..6 {
            for y in 0..6 {
                for z in 0..6 {
                    let origin = [x, y, z];
                    let mut transformed: Vec<_> = rotations
                        .iter()
                        .zip(source)
                        .map(|(r, t)| {
                            (
                                *r,
                                std::array::from_fn::<_, 3, _>(|a| {
                                    (2 * t[a] + (i64::from(r[a][a]) - 1) * origin[a]).rem_euclid(6)
                                }),
                            )
                        })
                        .collect();
                    let mut references: Vec<_> = rotations
                        .iter()
                        .zip(target)
                        .map(|(r, t)| (*r, t.map(|n| (2 * n).rem_euclid(6))))
                        .collect();
                    transformed.sort_unstable();
                    references.sort_unstable();
                    oracle |= transformed == references;
                }
            }
        }
        let a = ops(&rotations, &source, 3);
        let b = ops(&rotations, &target, 3);
        let result = run(&Ctx::new(), a, b, LIMITS).unwrap();
        assert_eq!(result.matched.is_some(), oracle, "fixture {code}");
        if let Some(origin) = result.matched {
            verify(a, b, origin);
            matches += 1;
        } else {
            exclusions += 1;
        }
    }
    assert!(matches > 0 && exclusions > 0);
}
