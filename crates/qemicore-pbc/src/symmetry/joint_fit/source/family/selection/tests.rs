use super::super::{
    self as family,
    tests::{LIMITS as FIT_LIMITS, TOL, bounds, crystal, family as search_family},
};
use super::*;
use crate::{Site, symmetry::primitive_searches};
use qemicore_common::ctx::{Progress, ProgressSink};
use std::sync::Arc;

mod decisions;
mod outcomes;

const CROSS: cross::Limits = cross::Limits {
    max_frames: 8,
    max_groups: 512,
    max_donors: 512,
    max_checks: 100_000,
    max_products: 100_000_000,
    max_pair_tests: 1_000_000,
};
const LIMITS: Limits = Limits {
    max_frames: 8,
    max_groups: 512,
    max_products: 100_000_000,
    max_pair_tests: 1_000_000,
    max_comparisons: 100_000,
    per_comparison: containment::Limits {
        max_rotation_tests: 100_000,
        max_cosets: 10_000,
        max_coset_pair_tests: 1_000_000,
        max_expanded_operations: 10_000,
        origin: crate::origin::exact::inclusion::Limits {
            max_source_operations: 384,
            max_target_operations: 10_000,
            max_candidates: 100_000,
            max_pair_tests: 1_000_000,
        },
    },
};
fn small() -> Crystal {
    crystal(
        [[2., 0., 0.], [0.23, 3., 0.], [0.17, 0.31, 5.]],
        vec![
            Site {
                z: 1,
                fractional: [0.; 3],
            },
            Site {
                z: 1,
                fractional: [0.5, 0., 0.],
            },
        ],
    )
}
fn fixture(f: impl FnOnce(&Crystal, &Evidence<'_, '_, '_, '_>)) {
    let original = small();
    search_family(&original, bounds(1e-7, 1e-7), |searches| {
        let ctx = Ctx::new();
        let fits = family::run(&ctx, &original, searches, TOL, FIT_LIMITS).unwrap();
        let evidence = cross::run(&ctx, &original, &fits, CROSS).unwrap();
        f(&original, &evidence);
    });
}

#[test]
fn native_selection_keeps_all_lineage_and_one_donor_validates_every_frontier_member() {
    fixture(|original, evidence| {
        let ctx = Ctx::new();
        let selected = run(&ctx, original, evidence, LIMITS).unwrap();
        assert!(std::ptr::eq(selected.evidence(), evidence));
        let Decision::Selected { target, donor } = selected.decision() else {
            panic!(
                "native exact family must have a common maximal witness: {:?}",
                selected.decision()
            );
        };
        assert!(
            selected.frontier().len() >= 2,
            "original and reduced frames stay present"
        );
        let witness = selected.selected_witness().unwrap();
        assert_eq!(witness.target(), target);
        assert_eq!(witness.donor(), donor);
        for &i in selected.frontier() {
            let candidate = selected.candidates()[i];
            assert!(candidate.witnessed);
            assert!(candidate.dominated_by.is_none());
            let found = engine::checks(evidence, candidate.index)
                .unwrap()
                .iter()
                .find_map(|check| {
                    if let cross::Check::Validated(w) = check {
                        (w.donor() == donor).then_some(w)
                    } else {
                        None
                    }
                })
                .unwrap();
            assert!(std::ptr::eq(found.crystal(), witness.crystal()));
        }
        let n = selected.candidates().len();
        assert_eq!(selected.work().comparisons, u64::try_from(n * n).unwrap());
        assert!(selected.relation(n, 0).is_none());
        assert!(selected.relation(0, usize::MAX).is_none());
        assert!(
            selected
                .candidates()
                .iter()
                .any(|c| c.dominated_by.is_some())
        );
        for (i, candidate) in selected.candidates().iter().enumerate() {
            assert_eq!(selected.relation(i, i).unwrap().group_index, Some(1));
            if let Some(dominator) = candidate.dominated_by {
                let j = selected
                    .candidates()
                    .iter()
                    .position(|c| c.index == dominator)
                    .unwrap();
                assert!(selected.candidates()[j].witnessed);
                assert!(selected.relation(i, j).unwrap().group_index.unwrap() > 1);
            }
        }
    });
}

#[test]
fn every_ordered_native_relation_and_aggregate_matches_direct_calls() {
    fixture(|original, evidence| {
        let ctx = Ctx::new();
        let selected = run(&ctx, original, evidence, LIMITS).unwrap();
        let forms: Vec<_> = selected
            .candidates()
            .iter()
            .map(|candidate| {
                let Some(primitive_searches::Outcome::Candidates(c)) =
                    evidence.fits().searches().outcome(candidate.index.frame)
                else {
                    panic!()
                };
                affine_canonical::run(
                    &ctx,
                    original,
                    c,
                    candidate.index.group,
                    affine_canonical::Limits {
                        max_products: LIMITS.max_products,
                        max_pair_tests: LIMITS.max_pair_tests,
                    },
                )
                .unwrap()
            })
            .collect();
        let mut work = Work::default();
        for (i, source) in forms.iter().enumerate() {
            work.products += source.work().products;
            work.pair_tests += source.work().pair_tests;
            for (j, target) in forms.iter().enumerate() {
                let direct = containment::run(&ctx, source, target, LIMITS.per_comparison).unwrap();
                assert_eq!(
                    selected.relation(i, j).unwrap(),
                    &Relation {
                        outcome: direct.outcome(),
                        group_index: direct.group_index(),
                        work: direct.work(),
                    }
                );
                let w = direct.work();
                work.comparisons += 1;
                work.containment.rotation_tests += w.rotation_tests;
                work.containment.coset_generations += w.coset_generations;
                work.containment.coset_pair_tests += w.coset_pair_tests;
                work.containment.expanded_operations += w.expanded_operations;
                work.containment.origin_candidates += w.origin_candidates;
                work.containment.origin_pair_tests += w.origin_pair_tests;
            }
        }
        assert_eq!(selected.work(), work);
    });
}

#[test]
fn exact_and_one_short_preparation_matrix_and_memory_limits_release_all_output() {
    fixture(|original, evidence| {
        let owner = Ctx::new();
        let selected = run(&owner, original, evidence, LIMITS).unwrap();
        let exact = Limits {
            max_frames: evidence.fits().frame_count(),
            max_groups: evidence.fits().group_count(),
            max_products: selected.work().products,
            max_pair_tests: selected.work().pair_tests,
            max_comparisons: selected.work().comparisons,
            ..LIMITS
        };
        assert_eq!(
            run(&owner, original, evidence, exact).unwrap().work(),
            selected.work()
        );
        for short in [
            Limits {
                max_frames: exact.max_frames - 1,
                ..exact
            },
            Limits {
                max_groups: exact.max_groups - 1,
                ..exact
            },
            Limits {
                max_products: exact.max_products - 1,
                ..exact
            },
            Limits {
                max_pair_tests: exact.max_pair_tests - 1,
                ..exact
            },
            Limits {
                max_comparisons: exact.max_comparisons - 1,
                ..exact
            },
            Limits {
                per_comparison: containment::Limits {
                    max_rotation_tests: 1,
                    ..exact.per_comparison
                },
                ..exact
            },
        ] {
            let ctx = Ctx::new();
            assert_eq!(
                run(&ctx, original, evidence, short).unwrap_err().code(),
                "UNSUPPORTED"
            );
            assert_eq!(ctx.memory().used(), 0);
        }
        let bytes = u64::try_from(engine::metadata(LIMITS).unwrap()).unwrap() * 1024 + 4096;
        let exact_memory = Ctx::new().with_memory_limit(bytes);
        let receipt = run(&exact_memory, original, evidence, LIMITS).unwrap();
        assert_eq!(exact_memory.memory().used(), bytes);
        drop(receipt);
        assert_eq!(exact_memory.memory().used(), 0);
        let ctx = Ctx::new().with_memory_limit(bytes - 1);
        assert_eq!(
            run(&ctx, original, evidence, LIMITS).unwrap_err().code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(ctx.memory().used(), 0);
        assert!(
            std::mem::size_of::<affine_canonical::Form<'_, '_>>()
                + std::mem::size_of::<Candidate>()
                < 1024
        );
        assert!(std::mem::size_of::<Relation>() < 1024);
    });
}

#[test]
fn zero_controls_source_changes_and_entry_cancellation_never_select() {
    fixture(|original, evidence| {
        for bad in [
            Limits {
                max_frames: 0,
                ..LIMITS
            },
            Limits {
                max_groups: 0,
                ..LIMITS
            },
            Limits {
                max_products: 0,
                ..LIMITS
            },
            Limits {
                max_pair_tests: 0,
                ..LIMITS
            },
            Limits {
                max_comparisons: 0,
                ..LIMITS
            },
            Limits {
                per_comparison: containment::Limits {
                    max_cosets: 0,
                    ..LIMITS.per_comparison
                },
                ..LIMITS
            },
        ] {
            assert_eq!(
                run(&Ctx::new(), original, evidence, bad)
                    .unwrap_err()
                    .code(),
                "INVALID_INPUT"
            );
        }
        let changed = crystal(
            [[2., 0., 0.], [0., 3., 0.], [0., 0., 5.]],
            original.sites().to_vec(),
        );
        assert_eq!(
            run(&Ctx::new(), &changed, evidence, LIMITS)
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
        let ctx = Ctx::new();
        ctx.cancel_token().cancel();
        assert_eq!(
            run(&ctx, original, evidence, LIMITS).unwrap_err().code(),
            "CANCELLED"
        );
    });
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
fn preparation_comparison_policy_and_final_cancellation_release_owned_storage() {
    fixture(|original, evidence| {
        for stage in [
            "source_selection/preflight",
            "source_selection/prepare",
            "source_selection/comparisons",
            "source_selection/selection",
            "source_selection/selection/donors",
            "symmetry/source_selection",
        ] {
            let ctx = Ctx::new();
            let running = ctx.clone().with_progress(Arc::new(Cancel {
                ctx: ctx.clone(),
                stage,
                final_event: stage == "symmetry/source_selection",
            }));
            assert_eq!(
                run(&running, original, evidence, LIMITS)
                    .unwrap_err()
                    .code(),
                "CANCELLED",
                "{stage}"
            );
            assert_eq!(ctx.memory().used(), 0);
        }
    });
}

#[test]
fn thread_counts_preserve_candidates_relations_frontier_and_selected_receipt() {
    fixture(|original, evidence| {
        let mut reference = None;
        for threads in [1, 2, 8] {
            let snapshot = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| {
                    let ctx = Ctx::new();
                    let out = run(&ctx, original, evidence, LIMITS).unwrap();
                    let snapshot = format!(
                        "{:?}",
                        (
                            out.candidates(),
                            &out.relations,
                            out.frontier(),
                            out.decision(),
                            out.work(),
                            out.selected_witness()
                                .map(|w| w.crystal().content_hash(&ctx).unwrap())
                        )
                    );
                    drop(out);
                    assert_eq!(ctx.memory().used(), 0);
                    snapshot
                });
            if let Some(old) = &reference {
                assert_eq!(&snapshot, old);
            } else {
                reference = Some(snapshot);
            }
        }
    });
}
