use super::super::{
    self as family,
    tests::{LIMITS as FIT_LIMITS, TOL, bounds, crystal, family as search_family},
};
use super::*;
use crate::{Site, symmetry::primitive_searches};
use qemicore_common::{
    ctx::{Progress, ProgressSink},
    units::Length,
};
use std::sync::Arc;

mod outcomes;

const LIMITS: Limits = Limits {
    max_frames: 8,
    max_groups: 512,
    max_donors: 512,
    max_checks: 100_000,
    max_products: 100_000_000,
    max_pair_tests: 1_000_000,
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
fn snapshot(ctx: &Ctx, evidence: &Evidence<'_, '_, '_, '_>) -> String {
    let mut data = Vec::new();
    for outcome in &evidence.outcomes {
        match outcome {
            Outcome::Rejected(r) => data.push(format!("frame:{r:?}")),
            Outcome::Groups(groups) => {
                for group in groups {
                    match group {
                        Group::Rejected(r) => data.push(format!("group:{r:?}")),
                        Group::Checks {
                            canonical_work,
                            checks,
                        } => {
                            data.push(format!("{canonical_work:?}"));
                            for check in checks {
                                data.push(match check {
                                    Check::NotValidated { donor, products } => {
                                        format!("no:{donor:?}:{products}")
                                    }
                                    Check::Validated(w) => format!(
                                        "{:?}",
                                        (
                                            w.donor(),
                                            w.target(),
                                            w.crystal().content_hash(ctx).unwrap(),
                                            w.primitive().content_hash(ctx).unwrap(),
                                            w.diagnostics(),
                                            w.origin().map(f64::to_bits),
                                            w.translations()
                                                .iter()
                                                .map(|v| v.map(f64::to_bits))
                                                .collect::<Vec<_>>(),
                                            w.fractional_corrections()
                                                .iter()
                                                .map(|v| v.map(f64::to_bits))
                                                .collect::<Vec<_>>(),
                                        )
                                    ),
                                });
                            }
                        }
                    }
                }
            }
        }
    }
    format!("{:?}", (evidence.donors(), evidence.work(), data))
}

#[test]
fn every_pair_matches_direct_validation_and_keeps_original_bounds_and_objects() {
    let original = small();
    search_family(&original, bounds(1e-7, 1e-7), |searches| {
        let ctx = Ctx::new();
        let tolerance = Length::bohr(3e-9);
        let fits = family::run(&ctx, &original, searches, tolerance, FIT_LIMITS).unwrap();
        let settings = fits.settings();
        assert_eq!(settings.max_principal_strain.to_bits(), 1e-7_f64.to_bits());
        assert_eq!(
            settings.max_site_displacement.as_bohr().to_bits(),
            1e-7_f64.to_bits()
        );
        assert_eq!(
            settings.validation_tolerance.as_bohr().to_bits(),
            tolerance.as_bohr().to_bits()
        );
        let out = run(&ctx, &original, &fits, LIMITS).unwrap();
        assert!(std::ptr::eq(out.fits(), &raw const fits));
        assert!(out.donors().len() > 1);
        let mut count = 0;
        let mut canonical_products = 0;
        let mut validation_products = 0;
        for (frame, outcome) in out.outcomes.iter().enumerate() {
            let Outcome::Groups(groups) = outcome else {
                continue;
            };
            let Some(primitive_searches::Outcome::Candidates(c)) = searches.outcome(frame) else {
                panic!()
            };
            for (group, result) in groups.iter().enumerate() {
                let Group::Checks {
                    canonical_work: Some(cw),
                    checks,
                } = result
                else {
                    continue;
                };
                let form = affine_canonical::run(
                    &ctx,
                    &original,
                    c,
                    group,
                    affine_canonical::Limits {
                        max_products: cw.products,
                        max_pair_tests: cw.pair_tests.max(1),
                    },
                )
                .unwrap();
                canonical_products += cw.products;
                assert_eq!(checks.len(), out.donors().len());
                for (&donor, check) in out.donors().iter().zip(checks) {
                    let stored = engine::donor_source(&fits, donor).unwrap();
                    let direct =
                        validation::run(&ctx, &original, stored, &form, settings, cw.products)
                            .unwrap();
                    match (check, direct) {
                        (Check::Validated(w), validation::Outcome::Validated(d)) => {
                            assert!(std::ptr::eq(w.crystal(), stored));
                            assert_eq!(w.donor(), donor);
                            assert_eq!(w.target(), Index { frame, group });
                            assert_eq!(
                                w.primitive().content_hash(&ctx).unwrap(),
                                d.primitive().content_hash(&ctx).unwrap()
                            );
                            assert_eq!(w.diagnostics(), d.diagnostics());
                            assert_eq!(w.origin().map(f64::to_bits), d.origin().map(f64::to_bits));
                        }
                        (
                            Check::NotValidated {
                                donor: got,
                                products,
                            },
                            validation::Outcome::NotValidated { products: expected },
                        ) => {
                            assert_eq!(*got, donor);
                            assert_eq!(*products, expected);
                        }
                        _ => panic!("complete matrix differs from independent direct call"),
                    }
                    count += 1;
                    validation_products += cw.products;
                }
            }
        }
        assert_eq!(out.work().checks, count);
        assert_eq!(out.work().canonical_products, canonical_products);
        assert_eq!(out.work().validation_products, validation_products);
        assert_eq!(
            out.work().products,
            canonical_products + validation_products
        );
    });
}

#[test]
fn aggregate_limits_are_exact_and_every_one_short_refuses_without_a_prefix() {
    let original = small();
    search_family(&original, bounds(1e-7, 1e-7), |searches| {
        let ctx = Ctx::new();
        let fits = family::run(&ctx, &original, searches, TOL, FIT_LIMITS).unwrap();
        let out = run(&ctx, &original, &fits, LIMITS).unwrap();
        let exact = Limits {
            max_frames: fits.frame_count(),
            max_groups: fits.group_count(),
            max_donors: out.donors().len(),
            max_checks: out.work().checks,
            max_products: out.work().products,
            max_pair_tests: out.work().pair_tests,
        };
        assert_eq!(
            snapshot(&ctx, &out),
            snapshot(&ctx, &run(&ctx, &original, &fits, exact).unwrap())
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
                max_donors: exact.max_donors - 1,
                ..exact
            },
            Limits {
                max_checks: exact.max_checks - 1,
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
        ] {
            let checking = Ctx::new();
            assert_eq!(
                run(&checking, &original, &fits, short).unwrap_err().code(),
                "UNSUPPORTED"
            );
            assert_eq!(checking.memory().used(), 0);
        }
    });
}

#[test]
fn empty_donors_preserve_unresolved_outcomes_and_use_zero_work() {
    let original = small();
    search_family(&original, bounds(1e-7, 1e-7), |searches| {
        let ctx = Ctx::new();
        let mut fits = family::run(&ctx, &original, searches, TOL, FIT_LIMITS).unwrap();
        // Synthetic metadata branch coverage, not a native physical counterexample.
        for outcome in &mut fits.outcomes {
            if let family::Outcome::Groups(groups) = outcome {
                for group in groups {
                    if let family::GroupOutcome::Fitted(w) = &group.outcome {
                        group.outcome = family::GroupOutcome::Unresolved(
                            super::super::super::IterationExhaustion {
                                iterations: w.diagnostics().iterations,
                                products: w.diagnostics().products,
                            },
                        );
                    }
                }
            }
        }
        let out = run(
            &ctx,
            &original,
            &fits,
            Limits {
                max_checks: 1,
                max_products: 1,
                max_pair_tests: 1,
                ..LIMITS
            },
        )
        .unwrap();
        assert!(out.donors().is_empty());
        assert_eq!(out.work(), Work::default());
        assert!(std::ptr::eq(out.fits(), &raw const fits));
        for frame in &out.outcomes {
            if let Outcome::Groups(groups) = frame {
                for group in groups {
                    if let Group::Checks {
                        canonical_work,
                        checks,
                    } = group
                    {
                        assert!(canonical_work.is_none());
                        assert!(checks.is_empty());
                    }
                }
            }
        }
    });
}

fn metadata() -> (Limits, u64) {
    let limits = Limits {
        max_checks: 8192,
        ..LIMITS
    };
    (
        limits,
        256 * u64::try_from(engine::metadata_count(limits).unwrap()).unwrap() + 4096,
    )
}
#[test]
fn exact_metadata_admission_and_cancellation_release_the_complete_matrix() {
    assert!(std::mem::size_of::<Index>() <= 256);
    assert!(std::mem::size_of::<Group<'_, '_>>() <= 256);
    assert!(std::mem::size_of::<Outcome<'_, '_>>() <= 256);
    assert!(std::mem::size_of::<Check<'_, '_>>() <= 256);
    assert!(std::mem::size_of::<Witness<'_, '_>>() <= 4096);
    let original = small();
    search_family(&original, bounds(1e-7, 1e-7), |searches| {
        let owner = Ctx::new();
        let fits = family::run(&owner, &original, searches, TOL, FIT_LIMITS).unwrap();
        let (limits, bytes) = metadata();
        let ctx = Ctx::new().with_memory_limit(bytes);
        let out = run(&ctx, &original, &fits, limits).unwrap();
        assert_eq!(ctx.memory().used(), bytes);
        drop(out);
        assert_eq!(ctx.memory().used(), 0);
        let short = Ctx::new().with_memory_limit(bytes - 1);
        assert_eq!(
            run(&short, &original, &fits, limits).unwrap_err().code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(short.memory().used(), 0);
        for stage in [
            "entry",
            "symmetry/source_validation",
            "symmetry/source_family_cross/checks",
            "symmetry/source_family_cross",
        ] {
            let ctx = Ctx::new().with_memory_limit(bytes);
            let running = ctx.clone().with_progress(Arc::new(Cancel {
                ctx: ctx.clone(),
                stage,
            }));
            if stage == "entry" {
                ctx.cancel_token().cancel();
            }
            assert_eq!(
                run(&running, &original, &fits, limits).unwrap_err().code(),
                "CANCELLED"
            );
            assert_eq!(ctx.memory().used(), 0);
        }
    });
}
struct Cancel {
    ctx: Ctx,
    stage: &'static str,
}
impl ProgressSink for Cancel {
    fn emit(&self, p: &Progress) {
        if p.stage.ends_with(self.stage)
            && (self.stage != "symmetry/source_family_cross" || p.fraction == Some(1.))
        {
            self.ctx.cancel_token().cancel();
        }
    }
}

#[test]
fn invalid_controls_overflow_source_mismatch_and_lineage_remain_outer_errors() {
    let original = small();
    search_family(&original, bounds(1e-7, 1e-7), |searches| {
        let ctx = Ctx::new();
        let mut fits = family::run(&ctx, &original, searches, TOL, FIT_LIMITS).unwrap();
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
                max_donors: 0,
                ..LIMITS
            },
            Limits {
                max_checks: 0,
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
        ] {
            assert_eq!(
                run(&ctx, &original, &fits, bad).unwrap_err().code(),
                "INVALID_INPUT"
            );
        }
        assert_eq!(
            run(
                &ctx,
                &original,
                &fits,
                Limits {
                    max_frames: usize::MAX,
                    ..LIMITS
                }
            )
            .unwrap_err()
            .code(),
            "UNSUPPORTED"
        );
        let changed = crystal(original.lattice().vectors_bohr(), vec![original.sites()[0]]);
        assert_eq!(
            run(&ctx, &changed, &fits, LIMITS).unwrap_err().code(),
            "INVALID_INPUT"
        );
        fits.outcomes.pop();
        assert_eq!(
            run(&ctx, &original, &fits, LIMITS).unwrap_err().code(),
            "INVALID_INPUT"
        );
    });
}

#[test]
fn every_receipt_and_nonvalidation_bit_is_thread_identical() {
    let original = small();
    search_family(&original, bounds(1e-7, 1e-7), |searches| {
        let ctx = Ctx::new();
        let fits = family::run(&ctx, &original, searches, TOL, FIT_LIMITS).unwrap();
        let mut previous = None;
        for threads in [1, 2, 8] {
            let value = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| {
                    let checking = Ctx::new();
                    snapshot(
                        &checking,
                        &run(&checking, &original, &fits, LIMITS).unwrap(),
                    )
                });
            if let Some(expected) = &previous {
                assert_eq!(&value, expected);
            }
            previous = Some(value);
        }
    });
}
