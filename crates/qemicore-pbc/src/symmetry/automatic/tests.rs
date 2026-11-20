use super::*;
use crate::{
    Lattice, Site,
    symmetry::{affine_canonical::containment, candidates},
};
use qemicore_common::{
    QError,
    ctx::{Progress, ProgressSink},
};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

mod memory;
mod outcomes;
mod report;
mod wire;

const SETTINGS: Settings = Settings {
    bounds: action_groups::Settings {
        max_principal_strain: 1e-7,
        max_site_displacement: Length::bohr(1e-7),
    },
    validation_tolerance: Length::bohr(1e-9),
};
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
const LIMITS: Limits = Limits {
    translations: translation_search::Limits {
        site_pairs: SEARCH.site_pairs,
        image_trials: SEARCH.image_trials,
        bijection_trials: SEARCH.bijection_trials,
        actions: SEARCH.actions,
        extension_trials: SEARCH.extension_trials,
        product_work: SEARCH.product_work,
        groups: SEARCH.groups,
    },
    frames: translation_frames::Limits {
        max_groups: 8,
        max_products: 10_000_000,
    },
    searches: primitive_searches::Limits {
        max_frames: 8,
        search: SEARCH,
    },
    fitting: family::Limits {
        max_frames: 8,
        max_groups: 512,
        iterations_per_group: 2000,
        max_iterations: 1_000_000,
        max_products: 100_000_000,
        max_pair_tests: 1_000_000,
        max_rows: 1_000_000,
        max_reductions: 1_000_000,
        projector: super::super::affine_canonical::constraints::projector::Limits {
            max_coordinates: 100,
            max_rank: 100,
        },
    },
    cross_validation: cross::Limits {
        max_frames: 8,
        max_groups: 512,
        max_donors: 512,
        max_checks: 100_000,
        max_products: 100_000_000,
        max_pair_tests: 1_000_000,
    },
    selection: selection::Limits {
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
    },
};
fn small(periodic: [bool; 3]) -> Crystal {
    Crystal::new(
        &Ctx::new(),
        Lattice::new([[2., 0., 0.], [0.23, 3., 0.], [0.17, 0.31, 5.]].map(|r| r.map(Length::bohr)))
            .unwrap(),
        periodic,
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
    .unwrap()
}
fn snapshot(ctx: &Ctx, selected: &selection::Selection<'_, '_, '_, '_, '_, '_>) -> String {
    let evidence = selected.evidence();
    let fits = evidence.fits();
    let searches = fits.searches();
    let frames = searches.frames();
    let translations = frames.candidates();
    let mut original_outcomes = Vec::new();
    let mut physical = Vec::new();
    for frame in 0..fits.frame_count() {
        match fits.outcome(frame).unwrap() {
            family::Outcome::Rejected(r) => original_outcomes.push(format!("frame:{r:?}")),
            family::Outcome::Groups(groups) => {
                for group in groups {
                    original_outcomes.push(match group.outcome() {
                        family::GroupOutcome::Rejected(r) => format!("group:{r:?}"),
                        family::GroupOutcome::Unresolved(e) => format!("unresolved:{e:?}"),
                        family::GroupOutcome::Fitted(w) => format!(
                            "{:?}",
                            (
                                w.frame_index(),
                                w.group_index(),
                                w.crystal().content_hash(ctx).unwrap(),
                                w.primitive().content_hash(ctx).unwrap(),
                                w.diagnostics()
                            )
                        ),
                    });
                }
            }
        }
        if let cross::Outcome::Groups(groups) = evidence.outcome(frame).unwrap() {
            for group in groups {
                if let cross::Group::Checks { checks, .. } = group {
                    for check in checks {
                        physical.push(match check {
                            cross::Check::NotValidated { donor, products } => {
                                format!("no:{donor:?}:{products}")
                            }
                            cross::Check::Validated(w) => format!(
                                "{:?}",
                                (
                                    w.donor(),
                                    w.target(),
                                    w.crystal().content_hash(ctx).unwrap(),
                                    w.primitive().content_hash(ctx).unwrap(),
                                    w.diagnostics(),
                                    w.origin().map(f64::to_bits)
                                )
                            ),
                        });
                    }
                }
            }
        }
    }
    let relations: Vec<_> = (0..selected.candidates().len())
        .flat_map(|i| {
            (0..selected.candidates().len()).map(move |j| *selected.relation(i, j).unwrap())
        })
        .collect();
    format!(
        "{:?}",
        (
            (
                translations.source_hash(),
                translations.groups().work(),
                frames.product_tests(),
                searches.work(),
                fits.work(),
                evidence.work(),
                selected.work()
            ),
            (
                fits.frame_count(),
                fits.group_count(),
                evidence.donors(),
                selected.candidates(),
                selected.frontier(),
                selected.decision()
            ),
            (original_outcomes, physical, relations),
        )
    )
}
fn direct(ctx: &Ctx, original: &Crystal) -> String {
    let translations =
        translation_search::run(ctx, original, SETTINGS.bounds, LIMITS.translations).unwrap();
    let frames = translation_frames::run(ctx, original, &translations, LIMITS.frames).unwrap();
    let searches = primitive_searches::run(ctx, original, &frames, LIMITS.searches).unwrap();
    let fits = family::run(
        ctx,
        original,
        &searches,
        SETTINGS.validation_tolerance,
        LIMITS.fitting,
    )
    .unwrap();
    let evidence = cross::run(ctx, original, &fits, LIMITS.cross_validation).unwrap();
    let selected = selection::run(ctx, original, &evidence, LIMITS.selection).unwrap();
    snapshot(ctx, &selected)
}

#[test]
fn automatic_matches_all_six_direct_stages_and_consumes_complete_unchanged_lineage_once() {
    let ctx = Ctx::new();
    let original = small([true; 3]);
    let hash = original.content_hash(&ctx).unwrap();
    let expected = direct(&ctx, &original);
    assert_eq!(ctx.memory().used(), 0);
    let calls = AtomicUsize::new(0);
    let actual = run(&ctx, &original, SETTINGS, &LIMITS, |selected| {
        calls.fetch_add(1, Ordering::SeqCst);
        let settings = selected.evidence().fits().settings();
        assert_eq!(
            settings.max_principal_strain.to_bits(),
            SETTINGS.bounds.max_principal_strain.to_bits()
        );
        assert_eq!(
            settings.max_site_displacement,
            SETTINGS.bounds.max_site_displacement
        );
        assert_eq!(settings.validation_tolerance, SETTINGS.validation_tolerance);
        assert_eq!(selected.evidence().fits().source_hash(), hash);
        assert!(matches!(
            selected.decision(),
            selection::Decision::Selected { .. }
        ));
        Ok(snapshot(&ctx, selected))
    })
    .unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert_eq!(actual, expected);
    assert_eq!(original.content_hash(&ctx).unwrap(), hash);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn positive_exhaustion_in_each_stage_never_invokes_the_consumer_or_returns_a_prefix() {
    for limits in [
        Limits {
            translations: translation_search::Limits {
                site_pairs: 1,
                ..LIMITS.translations
            },
            ..LIMITS
        },
        Limits {
            frames: translation_frames::Limits {
                max_products: 1,
                ..LIMITS.frames
            },
            ..LIMITS
        },
        Limits {
            searches: primitive_searches::Limits {
                search: action_groups::Limits {
                    rotations: candidates::Limits {
                        vector_trials: 1,
                        ..SEARCH.rotations
                    },
                    ..SEARCH
                },
                ..LIMITS.searches
            },
            ..LIMITS
        },
        Limits {
            fitting: family::Limits {
                max_products: 1,
                ..LIMITS.fitting
            },
            ..LIMITS
        },
        Limits {
            cross_validation: cross::Limits {
                max_checks: 1,
                ..LIMITS.cross_validation
            },
            ..LIMITS
        },
        Limits {
            selection: selection::Limits {
                max_comparisons: 1,
                ..LIMITS.selection
            },
            ..LIMITS
        },
    ] {
        let ctx = Ctx::new();
        let called = AtomicUsize::new(0);
        let result = run(&ctx, &small([true; 3]), SETTINGS, &limits, |_| {
            called.fetch_add(1, Ordering::SeqCst);
            Ok(())
        });
        assert_eq!(result.unwrap_err().code(), "UNSUPPORTED");
        assert_eq!(called.load(Ordering::SeqCst), 0);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn original_controls_are_validated_before_any_search_or_consumer_work() {
    for limits in [
        Limits {
            translations: translation_search::Limits {
                groups: 0,
                ..LIMITS.translations
            },
            ..LIMITS
        },
        Limits {
            frames: translation_frames::Limits {
                max_groups: 0,
                ..LIMITS.frames
            },
            ..LIMITS
        },
        Limits {
            searches: primitive_searches::Limits {
                max_frames: 0,
                ..LIMITS.searches
            },
            ..LIMITS
        },
        Limits {
            fitting: family::Limits {
                max_rows: 0,
                ..LIMITS.fitting
            },
            ..LIMITS
        },
        Limits {
            cross_validation: cross::Limits {
                max_donors: 0,
                ..LIMITS.cross_validation
            },
            ..LIMITS
        },
        Limits {
            selection: selection::Limits {
                max_comparisons: 0,
                ..LIMITS.selection
            },
            ..LIMITS
        },
    ] {
        let ctx = Ctx::new().with_memory_limit(1);
        assert_eq!(
            run(&ctx, &small([true; 3]), SETTINGS, &limits, |_| Ok(()))
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
    check_settings_source_and_memory();
}

fn check_settings_source_and_memory() {
    for settings in [
        Settings {
            validation_tolerance: Length::bohr(0.),
            ..SETTINGS
        },
        Settings {
            bounds: action_groups::Settings {
                max_principal_strain: f64::NAN,
                ..SETTINGS.bounds
            },
            ..SETTINGS
        },
        Settings {
            bounds: action_groups::Settings {
                max_site_displacement: Length::bohr(-1.),
                ..SETTINGS.bounds
            },
            ..SETTINGS
        },
    ] {
        assert_eq!(
            run(
                &Ctx::new(),
                &small([true; 3]),
                settings,
                &LIMITS,
                |_| Ok(())
            )
            .unwrap_err()
            .code(),
            "INVALID_INPUT"
        );
    }
    assert_eq!(
        run(
            &Ctx::new(),
            &small([true, true, false]),
            SETTINGS,
            &LIMITS,
            |_| Ok(())
        )
        .unwrap_err()
        .code(),
        "INVALID_INPUT"
    );
    let ctx = Ctx::new().with_memory_limit(1);
    assert_eq!(
        run(&ctx, &small([true; 3]), SETTINGS, &LIMITS, |_| Ok(()))
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn complete_pipeline_is_identical_at_one_two_and_eight_threads() {
    let original = small([true; 3]);
    let mut expected = None;
    for threads in [1, 2, 8] {
        let actual = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let ctx = Ctx::new();
                let result = run(&ctx, &original, SETTINGS, &LIMITS, |selected| {
                    Ok(snapshot(&ctx, selected))
                })
                .unwrap();
                assert_eq!(ctx.memory().used(), 0);
                result
            });
        if let Some(value) = &expected {
            assert_eq!(&actual, value);
        } else {
            expected = Some(actual);
        }
    }
}
