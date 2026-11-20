use super::super::{data, tests as fixtures};
use super::*;
use crate::{
    Crystal, Lattice, Site,
    symmetry::{Operation, action_groups, lifted, primitive_search, translation_frame},
};
use qemicore_common::{
    ctx::{Progress, ProgressSink},
    units::Length,
};
use std::sync::Arc;

mod algebra;

const UNIT: [[i64; 3]; 3] = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
const ID: [[i32; 3]; 3] = Operation::IDENTITY.rotation;
const LIMITS: Limits = Limits {
    max_rotation_tests: 100_000,
    max_cosets: 100_000,
    max_coset_pair_tests: 10_000_000,
    max_expanded_operations: 1_000_000,
    origin: inclusion::Limits {
        max_source_operations: 384,
        max_target_operations: 1_000_000,
        max_candidates: 1_000_000,
        max_pair_tests: 10_000_000,
    },
};
const CANONICAL: super::super::Limits = super::super::Limits {
    max_products: 100_000_000,
    max_pair_tests: 1_000_000,
};
fn largest(c: &primitive_search::Candidates<'_>) -> usize {
    (0..c.groups().group_count())
        .max_by_key(|&g| c.groups().group(g).unwrap().len())
        .unwrap()
}
fn origin(result: &Containment<'_, '_, '_>) -> crate::origin::exact::Origin {
    let Outcome::OriginSearch(search) = result.outcome() else {
        panic!("origin search")
    };
    search.included_at.expect("verified inclusion")
}
fn crystal(rows: [[f64; 3]; 3], positions: &[[f64; 3]]) -> Crystal {
    Crystal::new(
        &Ctx::new(),
        Lattice::new(rows.map(|r| r.map(Length::bohr))).unwrap(),
        [true; 3],
        positions
            .iter()
            .map(|&fractional| Site { z: 1, fractional })
            .collect(),
    )
    .unwrap()
}

#[test]
fn native_translation_inclusion_is_directional_and_cross_frame_equality_keeps_lineage() {
    let ctx = Ctx::new();
    let source = fixtures::crystal(0.5);
    let a = fixtures::search(&ctx, &source, false);
    let b = fixtures::search(&ctx, &source, true);
    let identity =
        super::super::run(&ctx, &source, &a, fixtures::group(&a, 1, true), CANONICAL).unwrap();
    let translation =
        super::super::run(&ctx, &source, &a, fixtures::group(&a, 2, true), CANONICAL).unwrap();
    let reduced =
        super::super::run(&ctx, &source, &b, fixtures::group(&b, 1, true), CANONICAL).unwrap();
    for target in [&translation, &reduced] {
        let result = run(&ctx, &identity, target, LIMITS).unwrap();
        assert_eq!(result.group_index(), Some(2));
        assert_eq!(origin(&result).numerators, [0; 3]);
        assert!(std::ptr::eq(result.source(), &raw const identity));
        assert!(std::ptr::eq(result.target(), target));
        assert_eq!(result.source().candidates().mapping().len(), 2);
        assert_eq!(
            result.target().source_hash(),
            source.content_hash(&ctx).unwrap()
        );
        let reverse = run(&ctx, target, &identity, LIMITS).unwrap();
        assert_eq!(reverse.outcome(), Outcome::LatticeNotIncluded);
        assert_eq!(reverse.work(), Work::default());
        assert_eq!(reverse.group_index(), None);
    }
    for (s, t) in [
        (&translation, &reduced),
        (&reduced, &translation),
        (&reduced, &reduced),
    ] {
        let result = run(&ctx, s, t, LIMITS).unwrap();
        assert_eq!(result.group_index(), Some(1));
        assert_eq!(origin(&result).numerators, [0; 3]);
        let q = u64::from(t.index() / s.candidates().multiplicity());
        assert_eq!(result.work().coset_generations, 3 * q);
        assert_eq!(result.work().expanded_operations, q);
    }
}

#[test]
fn equal_supplied_group_orders_can_hide_proper_primitive_rotation_containment() {
    let ctx = Ctx::new();
    let source = crystal(
        [[2., 0., 0.], [0., 1., 0.], [0., 0., 4.]],
        &[[0.; 3], [0.5, 0., 0.]],
    );
    let a = fixtures::search(&ctx, &source, false);
    let b = fixtures::search(&ctx, &source, true);
    let first = super::super::run(&ctx, &source, &a, largest(&a), CANONICAL).unwrap();
    let second = super::super::run(&ctx, &source, &b, largest(&b), CANONICAL).unwrap();
    assert_eq!(first.rotations().len(), second.rotations().len());
    assert_eq!(first.index(), second.index());
    assert_eq!(
        second.point_operations().len(),
        2 * first.point_operations().len()
    );
    let result = run(&ctx, &first, &second, LIMITS).unwrap();
    assert_eq!(result.group_index(), Some(2));
    origin(&result);
    let reverse = run(&ctx, &second, &first, LIMITS).unwrap();
    assert_eq!(reverse.outcome(), Outcome::RotationNotIncluded);
    assert_eq!(reverse.group_index(), None);
    assert!(reverse.work().rotation_tests > 0);
    assert_eq!(reverse.work().coset_generations, 0);
    assert_eq!(reverse.work().origin_candidates, 0);
}

#[test]
fn different_equal_index_translation_lattices_are_not_mistaken_for_containment() {
    let ctx = Ctx::new();
    let source = crystal(
        [[2., 0., 0.], [0.23, 3., 0.], [0.17, 0.31, 5.]],
        &[[0.; 3], [0.5, 0., 0.], [0., 0.5, 0.], [0.5, 0.5, 0.]],
    );
    let images: Vec<_> = (0..4)
        .map(|target| lifted::SiteImage {
            target,
            shift: [0; 3],
        })
        .collect();
    let frame = translation_frame::run(&ctx, &source, &[ID], &images, 9).unwrap();
    let candidates = primitive_search::run(
        &ctx,
        &source,
        &frame,
        action_groups::Settings {
            max_principal_strain: 0.,
            max_site_displacement: Length::bohr(0.),
        },
        fixtures::SEARCH,
    )
    .unwrap();
    let forms: Vec<_> = (0..candidates.groups().group_count())
        .filter(|&i| {
            let members = candidates.groups().group(i).unwrap();
            members.len() == 2
                && members
                    .iter()
                    .all(|&g| *candidates.groups().action(g).unwrap().rotation == ID)
        })
        .map(|g| super::super::run(&ctx, &source, &candidates, g, CANONICAL).unwrap())
        .collect();
    assert_eq!(forms.len(), 3);
    for (i, a) in forms.iter().enumerate() {
        for (j, b) in forms.iter().enumerate() {
            if i == j {
                continue;
            }
            assert_eq!(a.index(), b.index());
            assert_ne!(a.numerator(), b.numerator());
            let result = run(&ctx, a, b, LIMITS).unwrap();
            assert_eq!(result.outcome(), Outcome::LatticeNotIncluded);
            assert_eq!(result.work(), Work::default());
            assert_eq!(result.group_index(), None);
        }
    }
}

#[test]
fn exact_and_one_short_whole_comparison_limits_never_return_a_partial_relation() {
    let ctx = Ctx::new();
    let source = fixtures::crystal(0.5);
    let candidates = fixtures::search(&ctx, &source, false);
    let form =
        super::super::run(&ctx, &source, &candidates, largest(&candidates), CANONICAL).unwrap();
    let expected = run(&ctx, &form, &form, LIMITS).unwrap();
    let work = expected.work();
    let exact = Limits {
        max_rotation_tests: work.rotation_tests,
        max_cosets: work.coset_generations / 3,
        max_coset_pair_tests: work.coset_pair_tests,
        max_expanded_operations: work.expanded_operations,
        origin: inclusion::Limits {
            max_source_operations: form.rotations().len(),
            max_target_operations: usize::try_from(work.expanded_operations).unwrap(),
            max_candidates: work.origin_candidates,
            max_pair_tests: work.origin_pair_tests,
        },
    };
    assert_eq!(run(&ctx, &form, &form, exact).unwrap().work(), work);
    for short in [
        Limits {
            max_rotation_tests: exact.max_rotation_tests - 1,
            ..exact
        },
        Limits {
            max_cosets: exact.max_cosets - 1,
            ..exact
        },
        Limits {
            max_coset_pair_tests: exact.max_coset_pair_tests - 1,
            ..exact
        },
        Limits {
            max_expanded_operations: exact.max_expanded_operations - 1,
            ..exact
        },
        Limits {
            origin: inclusion::Limits {
                max_source_operations: exact.origin.max_source_operations - 1,
                ..exact.origin
            },
            ..exact
        },
        Limits {
            origin: inclusion::Limits {
                max_target_operations: exact.origin.max_target_operations - 1,
                ..exact.origin
            },
            ..exact
        },
        Limits {
            origin: inclusion::Limits {
                max_pair_tests: exact.origin.max_pair_tests - 1,
                ..exact.origin
            },
            ..exact
        },
    ] {
        let checking = Ctx::new();
        assert_eq!(
            run(&checking, &form, &form, short).unwrap_err().code(),
            "UNSUPPORTED"
        );
        assert_eq!(checking.memory().used(), 0);
    }
}

#[test]
fn all_zero_controls_and_changed_source_binding_are_outer_errors() {
    let ctx = Ctx::new();
    let source = fixtures::crystal(0.5);
    let candidates = fixtures::search(&ctx, &source, false);
    let form =
        super::super::run(&ctx, &source, &candidates, largest(&candidates), CANONICAL).unwrap();
    for bad in [
        Limits {
            max_rotation_tests: 0,
            ..LIMITS
        },
        Limits {
            max_cosets: 0,
            ..LIMITS
        },
        Limits {
            max_coset_pair_tests: 0,
            ..LIMITS
        },
        Limits {
            max_expanded_operations: 0,
            ..LIMITS
        },
        Limits {
            origin: inclusion::Limits {
                max_source_operations: 0,
                ..LIMITS.origin
            },
            ..LIMITS
        },
        Limits {
            origin: inclusion::Limits {
                max_target_operations: 0,
                ..LIMITS.origin
            },
            ..LIMITS
        },
        Limits {
            origin: inclusion::Limits {
                max_candidates: 0,
                ..LIMITS.origin
            },
            ..LIMITS
        },
        Limits {
            origin: inclusion::Limits {
                max_pair_tests: 0,
                ..LIMITS.origin
            },
            ..LIMITS
        },
    ] {
        assert_eq!(
            run(&ctx, &form, &form, bad).unwrap_err().code(),
            "INVALID_INPUT"
        );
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
    assert_eq!(
        run(&ctx, &form, &other_form, LIMITS).unwrap_err().code(),
        "INVALID_INPUT"
    );
}

struct Cancel {
    ctx: Ctx,
    stage: &'static str,
    final_event: bool,
}
impl ProgressSink for Cancel {
    fn emit(&self, p: &Progress) {
        if p.stage.ends_with(self.stage)
            && if self.final_event {
                p.fraction == Some(1.)
            } else {
                p.iteration == Some(1)
            }
        {
            self.ctx.cancel_token().cancel();
        }
    }
}
#[test]
fn entry_every_stage_and_completed_outcomes_honor_cancellation() {
    let owner = Ctx::new();
    let source = fixtures::crystal(0.5);
    let candidates = fixtures::search(&owner, &source, false);
    let form = super::super::run(
        &owner,
        &source,
        &candidates,
        largest(&candidates),
        CANONICAL,
    )
    .unwrap();
    let identity = super::super::run(
        &owner,
        &source,
        &candidates,
        fixtures::group(&candidates, 1, true),
        CANONICAL,
    )
    .unwrap();
    for stage in [
        "entry",
        "affine_containment/rotations",
        "affine_containment/cosets",
        "affine_containment/coset_pairs",
        "affine_containment/expansion",
        "origin/exact_inclusion/pairs",
        "symmetry/affine_containment",
    ] {
        let ctx = Ctx::new();
        let running = ctx.clone().with_progress(Arc::new(Cancel {
            ctx: ctx.clone(),
            stage,
            final_event: stage == "symmetry/affine_containment",
        }));
        if stage == "entry" {
            ctx.cancel_token().cancel();
        }
        assert_eq!(
            run(&running, &form, &form, LIMITS).unwrap_err().code(),
            "CANCELLED",
            "{stage}"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
    let mirror_index = (0..candidates.groups().group_count())
        .find(|&i| {
            let members = candidates.groups().group(i).unwrap();
            members.len() == 2
                && members
                    .iter()
                    .any(|&g| *candidates.groups().action(g).unwrap().rotation != ID)
        })
        .unwrap();
    let mirror = super::super::run(&owner, &source, &candidates, mirror_index, CANONICAL).unwrap();
    assert_eq!(
        run(&owner, &mirror, &identity, LIMITS).unwrap().outcome(),
        Outcome::RotationNotIncluded
    );
    for excluded in [&form, &mirror] {
        let ctx = Ctx::new();
        let running = ctx.clone().with_progress(Arc::new(Cancel {
            ctx: ctx.clone(),
            stage: "symmetry/affine_containment",
            final_event: true,
        }));
        assert_eq!(
            run(&running, excluded, &identity, LIMITS)
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn thread_counts_preserve_every_relation_index_origin_and_work_bit() {
    let ctx = Ctx::new();
    let source = fixtures::crystal(0.5);
    let candidates = fixtures::search(&ctx, &source, false);
    let full =
        super::super::run(&ctx, &source, &candidates, largest(&candidates), CANONICAL).unwrap();
    let identity = super::super::run(
        &ctx,
        &source,
        &candidates,
        fixtures::group(&candidates, 1, true),
        CANONICAL,
    )
    .unwrap();
    let mut previous = None;
    for threads in [1, 2, 8] {
        let result = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                [(&full, &full), (&identity, &full), (&full, &identity)].map(|(s, t)| {
                    let result = run(&Ctx::new(), s, t, LIMITS).unwrap();
                    (result.outcome(), result.group_index(), result.work())
                })
            });
        if let Some(expected) = previous {
            assert_eq!(result, expected);
        }
        previous = Some(result);
    }
}
