use super::*;
use crate::{
    Lattice, Site,
    symmetry::{action_groups, candidates, lifted, translation_frames, translation_search},
};
use qemicore_common::ctx::{Progress, ProgressSink};
use std::sync::Arc;

mod outcomes;

const SEARCH: action_groups::Limits = action_groups::Limits {
    rotations: candidates::Limits {
        vector_trials: 1_000_000,
        rotation_trials: 1_000_000,
    },
    site_pairs: 1_000_000,
    image_trials: 1_000_000,
    bijection_trials: 1_000_000,
    actions: 128,
    extension_trials: 1_000_000,
    product_work: 10_000_000,
    groups: 256,
};
pub(super) const LIMITS: Limits = Limits {
    max_frames: 8,
    max_groups: 512,
    iterations_per_group: 2000,
    max_iterations: 1_000_000,
    max_products: 100_000_000,
    max_pair_tests: 1_000_000,
    max_rows: 1_000_000,
    max_reductions: 1_000_000,
    projector: super::super::projector::Limits {
        max_coordinates: 100,
        max_rank: 100,
    },
};
pub(super) const TOL: Length = Length::bohr(1e-9);
pub(super) fn bounds(strain: f64, displacement: f64) -> action_groups::Settings {
    action_groups::Settings {
        max_principal_strain: strain,
        max_site_displacement: Length::bohr(displacement),
    }
}
pub(super) fn crystal(rows: [[f64; 3]; 3], sites: Vec<Site>) -> Crystal {
    Crystal::new(
        &Ctx::new(),
        Lattice::new(rows.map(|r| r.map(Length::bohr))).unwrap(),
        [true; 3],
        sites,
    )
    .unwrap()
}
fn doubled() -> Crystal {
    crystal(
        [[2., 0., 0.], [0., 4., 0.], [0., 0., 8.]],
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
pub(super) fn family<T>(
    source: &Crystal,
    settings: action_groups::Settings,
    f: impl FnOnce(&primitive_searches::Searches<'_, '_>) -> T,
) -> T {
    let ctx = Ctx::new();
    let search = translation_search::run(
        &ctx,
        source,
        settings,
        translation_search::Limits {
            site_pairs: SEARCH.site_pairs,
            image_trials: SEARCH.image_trials,
            bijection_trials: SEARCH.bijection_trials,
            actions: SEARCH.actions,
            extension_trials: SEARCH.extension_trials,
            product_work: SEARCH.product_work,
            groups: SEARCH.groups,
        },
    )
    .unwrap();
    let frames = translation_frames::run(
        &ctx,
        source,
        &search,
        translation_frames::Limits {
            max_groups: 8,
            max_products: 10_000_000,
        },
    )
    .unwrap();
    let searches = primitive_searches::run(
        &ctx,
        source,
        &frames,
        primitive_searches::Limits {
            max_frames: 8,
            search: SEARCH,
        },
    )
    .unwrap();
    f(&searches)
}
fn snapshot(ctx: &Ctx, out: &Fits<'_, '_>) -> String {
    let entries: Vec<_> = out
        .outcomes
        .iter()
        .map(|frame| match frame {
            Outcome::Rejected(r) => format!("{r:?}"),
            Outcome::Groups(groups) => format!(
                "{:?}",
                groups
                    .iter()
                    .map(|group| {
                        let outcome = match group.outcome() {
                            GroupOutcome::Rejected(r) => format!("{r:?}"),
                            GroupOutcome::Unresolved(e) => format!("{e:?}"),
                            GroupOutcome::Fitted(w) => format!(
                                "{:?}",
                                (
                                    w.source_hash(),
                                    w.frame_index(),
                                    w.group_index(),
                                    w.crystal().content_hash(ctx).unwrap(),
                                    w.primitive().content_hash(ctx).unwrap(),
                                    w.diagnostics(),
                                    w.origin().map(f64::to_bits),
                                    w.translations()
                                        .iter()
                                        .map(|r| r.map(f64::to_bits))
                                        .collect::<Vec<_>>(),
                                    w.fractional_corrections()
                                        .iter()
                                        .map(|r| r.map(f64::to_bits))
                                        .collect::<Vec<_>>(),
                                )
                            ),
                        };
                        (outcome, group.canonical_work(), group.constraint_work())
                    })
                    .collect::<Vec<_>>()
            ),
        })
        .collect();
    format!("{:?}", (out.source_hash(), out.work(), entries))
}
fn exact(out: &Fits<'_, '_>) -> Limits {
    let w = out.work();
    Limits {
        max_frames: out.frame_count(),
        max_groups: out.group_count(),
        max_products: w.products,
        max_iterations: w.iterations,
        max_pair_tests: w.pair_tests.max(1),
        max_rows: w.rows,
        max_reductions: w.reductions.max(1),
        ..LIMITS
    }
}

#[test]
fn every_aggregate_ceiling_is_exact_and_one_short_refuses_without_a_prefix() {
    let source = doubled();
    family(&source, bounds(1e-7, 1e-7), |searches| {
        let ctx = Ctx::new();
        let out = run(&ctx, &source, searches, TOL, LIMITS).unwrap();
        let e = exact(&out);
        assert_eq!(
            snapshot(&ctx, &out),
            snapshot(&ctx, &run(&ctx, &source, searches, TOL, e).unwrap())
        );
        for short in [
            Limits {
                max_frames: e.max_frames - 1,
                ..e
            },
            Limits {
                max_groups: e.max_groups - 1,
                ..e
            },
            Limits {
                max_products: e.max_products - 1,
                ..e
            },
            Limits {
                max_iterations: e.max_iterations - 1,
                ..e
            },
            Limits {
                max_pair_tests: e.max_pair_tests - 1,
                ..e
            },
            Limits {
                max_rows: e.max_rows - 1,
                ..e
            },
            Limits {
                max_reductions: e.max_reductions - 1,
                ..e
            },
        ] {
            let ctx = Ctx::new();
            assert_eq!(
                run(&ctx, &source, searches, TOL, short).unwrap_err().code(),
                "UNSUPPORTED"
            );
            assert_eq!(ctx.memory().used(), 0);
        }
    });
}

fn large_metadata() -> (Limits, u64) {
    let limits = Limits {
        max_frames: 8192,
        max_groups: 8192,
        ..LIMITS
    };
    (
        limits,
        256 * u64::try_from(limits.max_frames + limits.max_groups + 1).unwrap() + 4096,
    )
}
#[test]
fn retained_metadata_admission_is_exact_and_releases_with_owned_witnesses() {
    assert!(
        std::mem::size_of::<Option<AffineCollision>>() + std::mem::size_of::<Group<'_>>() <= 256
    );
    assert!(
        std::mem::size_of::<Vec<Option<AffineCollision>>>() + std::mem::size_of::<Outcome<'_>>()
            <= 256
    );
    assert!(std::mem::size_of::<Witness<'_>>() <= 4096);
    let source = doubled();
    family(&source, bounds(1e-7, 1e-7), |searches| {
        let (limits, bytes) = large_metadata();
        let ctx = Ctx::new().with_memory_limit(bytes);
        let out = run(&ctx, &source, searches, TOL, limits).unwrap();
        assert_eq!(ctx.memory().used(), bytes);
        drop(out);
        assert_eq!(ctx.memory().used(), 0);
        let short = Ctx::new().with_memory_limit(bytes - 1);
        assert_eq!(
            run(&short, &source, searches, TOL, limits)
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(short.memory().used(), 0);
    });
}
struct Cancel {
    ctx: Ctx,
    stage: &'static str,
    final_only: bool,
}
impl ProgressSink for Cancel {
    fn emit(&self, p: &Progress) {
        if p.stage.ends_with(self.stage) && (p.fraction == Some(1.)) == self.final_only {
            self.ctx.cancel_token().cancel();
        }
    }
}
#[test]
fn entry_classification_group_and_final_cancellation_release_the_whole_family() {
    let source = doubled();
    family(&source, bounds(1e-7, 1e-7), |searches| {
        let (limits, bytes) = large_metadata();
        for stage in [
            "entry",
            "symmetry/source_fit_family/classification",
            "symmetry/source_fit_family/groups",
            "symmetry/source_fit_family",
        ] {
            let ctx = Ctx::new().with_memory_limit(bytes);
            let running = ctx.clone().with_progress(Arc::new(Cancel {
                ctx: ctx.clone(),
                stage,
                final_only: stage == "symmetry/source_fit_family",
            }));
            if stage == "entry" {
                ctx.cancel_token().cancel();
            }
            assert_eq!(
                run(&running, &source, searches, TOL, limits)
                    .unwrap_err()
                    .code(),
                "CANCELLED"
            );
            assert_eq!(ctx.memory().used(), 0);
        }
    });
}
#[test]
fn invalid_controls_source_mismatch_and_nested_failure_remain_outer_errors() {
    let source = doubled();
    family(&source, bounds(1e-7, 1e-7), |searches| {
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
                iterations_per_group: 0,
                ..LIMITS
            },
            Limits {
                max_iterations: 0,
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
                max_rows: 0,
                ..LIMITS
            },
            Limits {
                max_reductions: 0,
                ..LIMITS
            },
        ] {
            assert_eq!(
                run(&Ctx::new(), &source, searches, TOL, bad)
                    .unwrap_err()
                    .code(),
                "INVALID_INPUT"
            );
        }
        for value in [0., -1., f64::NAN, f64::INFINITY] {
            assert!(run(&Ctx::new(), &source, searches, Length::bohr(value), LIMITS).is_err());
        }
        let changed = crystal(source.lattice().vectors_bohr(), vec![source.sites()[0]]);
        assert!(run(&Ctx::new(), &changed, searches, TOL, LIMITS).is_err());
        let ctx = Ctx::new();
        let bad = Limits {
            projector: super::super::projector::Limits {
                max_coordinates: 5,
                max_rank: 100,
            },
            ..LIMITS
        };
        assert_eq!(
            run(&ctx, &source, searches, TOL, bad).unwrap_err().code(),
            "UNSUPPORTED"
        );
        assert_eq!(ctx.memory().used(), 0);
    });
}
#[test]
fn thread_counts_preserve_every_owned_witness_outcome_and_work_bit() {
    let source = doubled();
    family(&source, bounds(1e-7, 1e-7), |searches| {
        let mut previous = None;
        for threads in [1, 2, 8] {
            let value = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| {
                    let ctx = Ctx::new();
                    snapshot(&ctx, &run(&ctx, &source, searches, TOL, LIMITS).unwrap())
                });
            if let Some(expected) = &previous {
                assert_eq!(&value, expected);
            }
            previous = Some(value);
        }
    });
}
