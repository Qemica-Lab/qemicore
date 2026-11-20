use super::super::{PointOperation, data, tests as fixtures};
use super::*;
use crate::symmetry::Operation;
use qemicore_common::ctx::{Progress, ProgressSink};
use std::sync::Arc;

const LIMITS: Limits = Limits {
    max_rotation_tests: 384,
    max_expanded_operations: 384,
    origin: exact::Limits {
        max_candidates: 1_000_000,
        max_pair_tests: 10_000_000,
    },
};
const CANONICAL: super::super::Limits = super::super::Limits {
    max_products: 100_000_000,
    max_pair_tests: 1_000_000,
};
const UNIT: [[i64; 3]; 3] = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];

#[test]
fn different_supplied_frames_match_and_borrow_every_original_observation() {
    let ctx = Ctx::new();
    let source = fixtures::crystal(0.5);
    let a = fixtures::search(&ctx, &source, false);
    let b = fixtures::search(&ctx, &source, true);
    let first =
        super::super::run(&ctx, &source, &a, fixtures::group(&a, 2, true), CANONICAL).unwrap();
    let second =
        super::super::run(&ctx, &source, &b, fixtures::group(&b, 1, true), CANONICAL).unwrap();
    let baseline = ctx.memory().used();
    for (left, right) in [(&first, &second), (&second, &first), (&first, &first)] {
        let comparison = run(&ctx, left, right, LIMITS).unwrap();
        assert!(std::ptr::eq(comparison.source(), left));
        assert!(std::ptr::eq(comparison.target(), right));
        for form in [comparison.source(), comparison.target()] {
            assert_eq!(form.candidates().mapping().len(), 2);
            assert_eq!(form.candidates().primitive_images().len(), 2);
            assert_eq!(form.source_hash(), source.content_hash(&ctx).unwrap());
        }
        let Outcome::OriginSearch(found) = comparison.outcome() else {
            panic!("equal full translation groups")
        };
        assert_eq!(found.matched.unwrap().numerators, [0; 3]);
        assert_eq!(comparison.work().rotation_tests, 1);
        assert_eq!(
            comparison.work().expanded_operations,
            u64::from(left.denominator())
        );
        assert_eq!(comparison.work().origin_candidates, found.candidates);
        assert_eq!(comparison.work().origin_pair_tests, found.pair_tests);
        assert_eq!(ctx.memory().used(), baseline);
    }
}

#[test]
fn exact_lattice_and_rotation_exclusions_do_not_run_origin_search() {
    let ctx = Ctx::new();
    let source = fixtures::crystal(0.5);
    let candidates = fixtures::search(&ctx, &source, false);
    let identity = super::super::run(
        &ctx,
        &source,
        &candidates,
        fixtures::group(&candidates, 1, true),
        CANONICAL,
    )
    .unwrap();
    let translation = super::super::run(
        &ctx,
        &source,
        &candidates,
        fixtures::group(&candidates, 2, true),
        CANONICAL,
    )
    .unwrap();
    let result = run(&ctx, &identity, &translation, LIMITS).unwrap();
    assert_eq!(result.outcome(), Outcome::DifferentLattice);
    assert_eq!(result.work(), Work::default());
    assert!(matches!(
        run(
            &ctx,
            &identity,
            &translation,
            Limits {
                max_rotation_tests: 0,
                ..LIMITS
            }
        ),
        Err(QError::InvalidInput { .. })
    ));
    let mut saw_count = false;
    let mut saw_pair = false;
    let forms: Vec<_> = (0..candidates.groups().group_count())
        .map(|index| super::super::run(&ctx, &source, &candidates, index, CANONICAL).unwrap())
        .collect();
    for left in &forms {
        if left.index() != 1 || left.point_operations().len() != 2 {
            continue;
        }
        let result = run(&ctx, &identity, left, LIMITS).unwrap();
        assert_eq!(result.outcome(), Outcome::DifferentRotations);
        assert_eq!(result.work(), Work::default());
        saw_count = true;
        for right in &forms {
            if right.index() != 1 || right.point_operations().len() != 2 {
                continue;
            }
            if left
                .point_operations()
                .iter()
                .map(|p| p.rotation)
                .eq(right.point_operations().iter().map(|p| p.rotation))
            {
                continue;
            }
            let result = run(&ctx, left, right, LIMITS).unwrap();
            assert_eq!(result.outcome(), Outcome::DifferentRotations);
            assert!(result.work().rotation_tests > 0);
            assert_eq!(result.work().expanded_operations, 0);
            assert_eq!(result.work().origin_pair_tests, 0);
            saw_pair = true;
            break;
        }
    }
    assert!(saw_count && saw_pair);
}

#[test]
fn different_equal_index_lattices_from_the_same_four_site_source_are_excluded() {
    use crate::{
        Crystal, Site,
        symmetry::{action_groups, lifted, primitive_search, translation_frame},
    };
    use qemicore_common::units::Length;
    let ctx = Ctx::new();
    let source = Crystal::new(
        &ctx,
        *fixtures::crystal(0.5).lattice(),
        [true; 3],
        [[0., 0., 0.], [0.5, 0., 0.], [0., 0.5, 0.], [0.5, 0.5, 0.]]
            .map(|fractional| Site { z: 1, fractional })
            .to_vec(),
    )
    .unwrap();
    let images: Vec<_> = (0..4)
        .map(|target| lifted::SiteImage {
            target,
            shift: [0; 3],
        })
        .collect();
    let frame =
        translation_frame::run(&ctx, &source, &[Operation::IDENTITY.rotation], &images, 9).unwrap();
    let candidates = primitive_search::run(
        &ctx,
        &source,
        &frame,
        action_groups::Settings {
            max_principal_strain: 0.,
            max_site_displacement: Length::bohr(0.),
        },
        action_groups::Limits {
            groups: 4096,
            extension_trials: 10_000_000,
            product_work: 100_000_000,
            ..fixtures::SEARCH
        },
    )
    .unwrap();
    let forms: Vec<_> = (0..candidates.groups().group_count())
        .filter(|&index| {
            let members = candidates.groups().group(index).unwrap();
            members.len() == 2
                && members.iter().all(|&g| {
                    *candidates.groups().action(g).unwrap().rotation == Operation::IDENTITY.rotation
                })
        })
        .map(|index| super::super::run(&ctx, &source, &candidates, index, CANONICAL).unwrap())
        .collect();
    assert_eq!(forms.len(), 3);
    for (i, a) in forms.iter().enumerate() {
        assert_eq!(a.index(), 2);
        assert_eq!(a.candidates().mapping().len(), 4);
        for b in forms.iter().skip(i + 1) {
            assert_eq!(a.index(), b.index());
            assert_ne!(a.numerator(), b.numerator());
            let result = run(&ctx, a, b, LIMITS).unwrap();
            assert_eq!(result.outcome(), Outcome::DifferentLattice);
            assert_eq!(result.work(), Work::default());
        }
    }
}

#[test]
fn exact_and_one_short_limits_and_invalid_source_binding() {
    let ctx = Ctx::new();
    let source = fixtures::crystal(0.5);
    let candidates = fixtures::search(&ctx, &source, false);
    let form = super::super::run(
        &ctx,
        &source,
        &candidates,
        fixtures::group(&candidates, 4, false),
        CANONICAL,
    )
    .unwrap();
    let expected = run(&ctx, &form, &form, LIMITS).unwrap().work();
    let exact = Limits {
        max_rotation_tests: expected.rotation_tests,
        max_expanded_operations: expected.expanded_operations,
        origin: exact::Limits {
            max_candidates: expected.origin_candidates,
            max_pair_tests: expected.origin_pair_tests,
        },
    };
    assert_eq!(run(&ctx, &form, &form, exact).unwrap().work(), expected);
    for short in [
        Limits {
            max_rotation_tests: exact.max_rotation_tests - 1,
            ..exact
        },
        Limits {
            max_expanded_operations: exact.max_expanded_operations - 1,
            ..exact
        },
        Limits {
            origin: exact::Limits {
                max_pair_tests: exact.origin.max_pair_tests - 1,
                ..exact.origin
            },
            ..exact
        },
    ] {
        assert!(matches!(
            run(&ctx, &form, &form, short),
            Err(QError::Unsupported { .. })
        ));
    }
    for zero in [
        Limits {
            max_rotation_tests: 0,
            ..exact
        },
        Limits {
            max_expanded_operations: 0,
            ..exact
        },
        Limits {
            origin: exact::Limits {
                max_candidates: 0,
                ..exact.origin
            },
            ..exact
        },
        Limits {
            origin: exact::Limits {
                max_pair_tests: 0,
                ..exact.origin
            },
            ..exact
        },
    ] {
        assert!(matches!(
            run(&ctx, &form, &form, zero),
            Err(QError::InvalidInput { .. })
        ));
    }
    let other = fixtures::crystal(1.5);
    let other_candidates = fixtures::search(&ctx, &other, false);
    let other_form = super::super::run(
        &ctx,
        &other,
        &other_candidates,
        fixtures::group(&other_candidates, 1, true),
        CANONICAL,
    )
    .unwrap();
    assert!(matches!(
        run(&ctx, &form, &other_form, LIMITS),
        Err(QError::InvalidInput { .. })
    ));
}

struct Cancel {
    ctx: Ctx,
    stage: &'static str,
    final_event: bool,
}
impl ProgressSink for Cancel {
    fn emit(&self, progress: &Progress) {
        let event = if self.final_event {
            progress.fraction == Some(1.)
        } else {
            progress.iteration == Some(1)
        };
        if event && progress.stage.ends_with(self.stage) {
            self.ctx.cancel_token().cancel();
        }
    }
}

#[test]
fn entry_intermediate_and_final_cancellation_release_only_new_storage() {
    let owner = Ctx::new();
    let source = fixtures::crystal(0.5);
    let candidates = fixtures::search(&owner, &source, false);
    let form = super::super::run(
        &owner,
        &source,
        &candidates,
        fixtures::group(&candidates, 2, true),
        CANONICAL,
    )
    .unwrap();
    let baseline = owner.memory().used();
    for stage in [
        "entry",
        "affine_compare/rotations",
        "affine_compare/expansion",
        "origin/exact/pairs",
        "symmetry/affine_compare",
    ] {
        let ctx = Ctx::new().child("test-job");
        let running = ctx.clone().with_progress(Arc::new(Cancel {
            ctx: ctx.clone(),
            stage,
            final_event: stage == "symmetry/affine_compare",
        }));
        if stage == "entry" {
            ctx.cancel_token().cancel();
        }
        assert!(
            matches!(
                run(&running, &form, &form, LIMITS),
                Err(QError::Cancelled { .. })
            ),
            "{stage}"
        );
        assert_eq!(ctx.memory().used(), 0);
        assert_eq!(owner.memory().used(), baseline);
    }
    let identity = super::super::run(
        &owner,
        &source,
        &candidates,
        fixtures::group(&candidates, 1, true),
        CANONICAL,
    )
    .unwrap();
    let mirror_index = (0..candidates.groups().group_count())
        .find(|&index| {
            let members = candidates.groups().group(index).unwrap();
            members.len() == 2
                && members.iter().any(|&g| {
                    *candidates.groups().action(g).unwrap().rotation != Operation::IDENTITY.rotation
                })
        })
        .unwrap();
    let mirror = super::super::run(&owner, &source, &candidates, mirror_index, CANONICAL).unwrap();
    assert_eq!(
        run(&owner, &identity, &mirror, LIMITS).unwrap().outcome(),
        Outcome::DifferentRotations
    );
    for target in [&form, &mirror] {
        let ctx = Ctx::new();
        let running = ctx.clone().with_progress(Arc::new(Cancel {
            ctx: ctx.clone(),
            stage: "symmetry/affine_compare",
            final_event: true,
        }));
        assert!(matches!(
            run(&running, &identity, target, LIMITS),
            Err(QError::Cancelled { .. })
        ));
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn thread_counts_preserve_comparison_and_actual_work() {
    let ctx = Ctx::new();
    let source = fixtures::crystal(0.5);
    let candidates = fixtures::search(&ctx, &source, false);
    let form = super::super::run(
        &ctx,
        &source,
        &candidates,
        fixtures::group(&candidates, 4, false),
        CANONICAL,
    )
    .unwrap();
    let snapshot = || {
        let c = run(&Ctx::new(), &form, &form, LIMITS).unwrap();
        (c.outcome(), c.work())
    };
    let expected = snapshot();
    for threads in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        assert_eq!(pool.install(snapshot), expected);
    }
}

// Private algebra-domain fixtures exercise expansion independently of native
// candidate search. They do not claim source-bound discovery of these actions.
fn input<'a>(data: &'a data::Data, rotations: &'a [[[i32; 3]; 3]]) -> expand::Input<'a> {
    expand::Input {
        rotations,
        translations: &data.translations,
        denominator: data.denominator,
        kernel: &data.kernel,
        points: &data.points,
        transform: data.supplied_to_canonical,
    }
}
fn match_expanded(
    ctx: &Ctx,
    source: expand::Input<'_>,
    target: &expand::Expanded<'_>,
) -> exact::Search {
    exact::run(
        ctx,
        exact::Operations {
            rotations: source.rotations,
            numerators: source.translations,
            denominator: source.denominator,
        },
        exact::Operations {
            rotations: &target.rotations,
            numerators: &target.numerators,
            denominator: target.denominator,
        },
        LIMITS.origin,
    )
    .unwrap()
}
fn verify_witness(source: expand::Input<'_>, target: &expand::Expanded<'_>, origin: exact::Origin) {
    // Independent cross-multiplication with arbitrary common denominators.
    let scale =
        i128::from(source.denominator) * i128::from(target.denominator) * origin.denominator;
    let mut used = vec![false; target.rotations.len()];
    for (rotation, numerator) in source.rotations.iter().zip(source.translations) {
        let found = target
            .rotations
            .iter()
            .enumerate()
            .position(|(j, other)| {
                !used[j]
                    && rotation == other
                    && (0..3).all(|axis| {
                        let shift: i128 = (0..3)
                            .map(|k| {
                                (i128::from(rotation[axis][k]) - i128::from(axis == k))
                                    * origin.numerators[k]
                            })
                            .sum();
                        let difference = i128::from(numerator[axis])
                            * (scale / i128::from(source.denominator))
                            + shift * (scale / origin.denominator)
                            - i128::from(target.numerators[j][axis])
                                * (scale / i128::from(target.denominator));
                        difference.rem_euclid(scale) == 0
                    })
            })
            .expect("independent exact bijection");
        used[found] = true;
    }
    assert!(used.into_iter().all(|v| v));
}

#[test]
fn canonical_coefficient_2048_is_pulled_back_without_narrowing() {
    let ctx = Ctx::new();
    let (rotations, images) =
        fixtures::reflected_half([1, 0, 0], [[1, 1024, 0], [0, -1, 0], [0, 0, 1]]);
    let data = fixtures::raw(&ctx, &rotations, &images, UNIT, 1);
    assert!(data.points.iter().any(|p| p.rotation[0][1] == 2048));
    let view = input(&data, &rotations);
    let expanded = expand::run(&ctx, view, view, 4).unwrap();
    assert_eq!(expanded.operations, 4);
    assert!(expanded.rotations.iter().any(|r| r[0][1] == 1024));
    let found = match_expanded(&ctx, view, &expanded);
    verify_witness(view, &expanded, found.matched.unwrap());
    assert!(matches!(
        expand::run(&ctx, view, view, 3),
        Err(QError::Unsupported { .. })
    ));
}

#[test]
fn nonzero_origin_has_an_independent_exact_witness_and_nested_exhaustion_is_error() {
    let ctx = Ctx::new();
    let (rotations, images) =
        fixtures::reflected_half([1, 0, 0], [[-1, 0, 0], [0, 1, 0], [0, 0, 1]]);
    let data = fixtures::raw(&ctx, &rotations, &images, UNIT, 1);
    let source = input(&data, &rotations);
    let mut points = data.points.clone();
    for point in &mut points {
        if point.rotation[0][0] == -1 {
            point.numerator[0] = (point.numerator[0] + 2) % 4;
        }
    }
    let expanded = expand::run(
        &ctx,
        source,
        expand::Input {
            points: &points,
            ..source
        },
        4,
    )
    .unwrap();
    let found = match_expanded(&ctx, source, &expanded);
    let origin = found.matched.unwrap();
    assert_ne!(origin.numerators, [0; 3]);
    assert!(found.candidates > 1);
    verify_witness(source, &expanded, origin);
    let short = exact::run(
        &ctx,
        exact::Operations {
            rotations: source.rotations,
            numerators: source.translations,
            denominator: source.denominator,
        },
        exact::Operations {
            rotations: &expanded.rotations,
            numerators: &expanded.numerators,
            denominator: expanded.denominator,
        },
        exact::Limits {
            max_candidates: found.candidates - 1,
            ..LIMITS.origin
        },
    );
    assert!(matches!(short, Err(QError::Unsupported { .. })));
}

#[test]
fn glide_and_screw_residues_are_exact_non_equivalence_not_resource_failures() {
    let ctx = Ctx::new();
    for (rotation, axis) in [
        ([[-1, 0, 0], [0, -1, 0], [0, 0, 1]], 2),
        ([[1, 0, 0], [0, 1, 0], [0, 0, -1]], 1),
    ] {
        let (rotations, images) = fixtures::reflected_half([1, 0, 0], rotation);
        let data = fixtures::raw(&ctx, &rotations, &images, UNIT, 1);
        let source = input(&data, &rotations);
        let mut points = data.points.clone();
        for point in &mut points {
            if point.rotation != UNIT.map(|r| r.map(i128::from)) {
                point.numerator[axis] = (point.numerator[axis] + 2) % 4;
            }
        }
        let expanded = expand::run(
            &ctx,
            source,
            expand::Input {
                points: &points,
                ..source
            },
            4,
        )
        .unwrap();
        let result = match_expanded(&ctx, source, &expanded);
        assert_eq!(result.matched, None);
        assert!(result.candidates > 0);
    }
}

#[test]
fn maximum_expansion_denominator_and_layout_stay_inside_the_declared_domain() {
    let ctx = Ctx::new();
    let rotations = vec![Operation::IDENTITY.rotation; 384];
    let translations: Vec<_> = (0..384).map(|i| [i, 0, 0]).collect();
    let kernel: Vec<_> = (0..384).collect();
    let points = [PointOperation {
        rotation: UNIT.map(|r| r.map(i128::from)),
        numerator: [0; 3],
        original_operation: 0,
    }];
    let view = expand::Input {
        rotations: &rotations,
        translations: &translations,
        denominator: 384,
        kernel: &kernel,
        points: &points,
        transform: [[384, 0, 0], [0, 1, 0], [0, 0, 1]],
    };
    let expanded = expand::run(&ctx, view, view, 384).unwrap();
    assert_eq!(expanded.denominator, 147_456);
    assert_eq!(expanded.operations, 384);
    for (i, numerator) in expanded.numerators.iter().enumerate() {
        assert_eq!(*numerator, [i64::try_from(i).unwrap() * 384, 0, 0]);
    }
    verify_witness(
        view,
        &expanded,
        match_expanded(&ctx, view, &expanded).matched.unwrap(),
    );
    assert!(std::mem::size_of::<[[i32; 3]; 3]>() + std::mem::size_of::<[i64; 3]>() <= 128);
    assert!(std::mem::size_of::<Comparison<'_, '_, '_>>() < 4096);
}

#[test]
fn malformed_private_expansion_and_checked_overflow_fail_closed() {
    let ctx = Ctx::new();
    let (rotations, images) =
        fixtures::reflected_half([1, 0, 0], [[-1, 0, 0], [0, 1, 0], [0, 0, 1]]);
    let data = fixtures::raw(&ctx, &rotations, &images, UNIT, 1);
    let view = input(&data, &rotations);
    for invalid in [
        expand::Input {
            denominator: 0,
            ..view
        },
        expand::Input {
            kernel: &[],
            ..view
        },
        expand::Input {
            transform: UNIT,
            ..view
        },
        expand::Input {
            kernel: &[usize::MAX, 0],
            ..view
        },
    ] {
        assert!(expand::run(&ctx, invalid, view, 4).is_err());
    }
    let overflow = expand::Input {
        transform: [[i64::MAX, 0, 0], [0, i64::MAX, 0], [0, 0, i64::MAX]],
        ..view
    };
    assert!(matches!(
        expand::run(&ctx, overflow, view, 4),
        Err(QError::Unsupported { .. })
    ));
    let mut points = data.points.clone();
    points[0].rotation[0][1] = 1;
    let nonintegral = expand::Input {
        points: &points,
        ..view
    };
    let error = expand::run(&ctx, nonintegral, nonintegral, 4).unwrap_err();
    assert_eq!(error.code(), "INVALID_INPUT");
    assert!(error.to_string().contains("nonexact integer division"));
    assert_eq!(ctx.memory().used(), 0);
}
