use super::*;
use crate::{
    Lattice, Site,
    symmetry::{
        affine_canonical,
        joint_fit::source::{
            self,
            tests::{crystal, group, search},
        },
    },
};
use qemicore_common::ctx::{Progress, ProgressSink};
use std::sync::Arc;

mod recovery;

const SETTINGS: Settings = Settings {
    max_principal_strain: 1e-6,
    max_site_displacement: Length::bohr(0.04),
    validation_tolerance: Length::bohr(1e-8),
};
const FORMS: affine_canonical::Limits = affine_canonical::Limits {
    max_products: 1_000_000,
    max_pair_tests: 100_000,
};
fn source_from(original: &Crystal, basis: [[f64; 3]; 3], sites: Vec<Site>) -> Crystal {
    Crystal::new(
        &Ctx::new(),
        Lattice::new(basis.map(|r| r.map(Length::bohr))).unwrap(),
        original.periodic(),
        sites,
    )
    .unwrap()
}
fn fitted_sites(original: &Crystal) -> Crystal {
    let shift = (original.sites()[1].fractional[0] - 0.5) / 2.;
    source_from(
        original,
        original.lattice().vectors_bohr(),
        vec![
            Site {
                z: 1,
                fractional: [shift, 0., 0.],
            },
            Site {
                z: 1,
                fractional: [0.5 + shift, 0., 0.],
            },
        ],
    )
}
fn with_form<T>(f: impl FnOnce(&Ctx, &Crystal, &Form<'_, '_>) -> T) -> T {
    let ctx = Ctx::new();
    let original = crystal(0.51, false);
    let candidates = search(&ctx, &original, false);
    let form = affine_canonical::run(
        &ctx,
        &original,
        &candidates,
        group(&candidates, 2, 0),
        FORMS,
    )
    .unwrap();
    f(&ctx, &original, &form)
}
fn snapshot(ctx: &Ctx, checked: &Witness<'_, '_, '_, '_, '_>) -> String {
    format!(
        "{:?}",
        (
            checked.source_hash(),
            checked.crystal().content_hash(ctx).unwrap(),
            checked.primitive().content_hash(ctx).unwrap(),
            checked.diagnostics(),
            checked.origin().map(f64::to_bits),
            checked
                .translations()
                .iter()
                .map(|r| r.map(f64::to_bits))
                .collect::<Vec<_>>(),
            checked
                .fractional_corrections()
                .iter()
                .map(|r| r.map(f64::to_bits))
                .collect::<Vec<_>>()
        )
    )
}

#[test]
fn independently_stored_geometry_is_borrowed_and_checked_through_both_primitive_frames() {
    let ctx = Ctx::new();
    let original = crystal(0.51, false);
    let stored = fitted_sites(&original);
    let before = stored.content_hash(&ctx).unwrap();
    for reduced in [false, true] {
        let candidates = search(&ctx, &original, reduced);
        let form = affine_canonical::run(
            &ctx,
            &original,
            &candidates,
            group(&candidates, if reduced { 1 } else { 2 }, 0),
            FORMS,
        )
        .unwrap();
        let products = if reduced { 3 } else { 20 };
        let Outcome::Validated(w) =
            run(&ctx, &original, &stored, &form, SETTINGS, products).unwrap()
        else {
            panic!("independent analytic witness")
        };
        assert!(std::ptr::eq(w.crystal(), &raw const stored));
        assert!(std::ptr::eq(w.form(), &raw const form));
        assert_eq!(w.source_hash(), original.content_hash(&ctx).unwrap());
        assert_eq!(w.diagnostics().products, products);
        assert_eq!(w.primitive().sites().len(), if reduced { 1 } else { 2 });
        assert_eq!(w.fractional_corrections().len(), 2);
        for (old, new) in original.sites().iter().zip(w.crystal().sites()) {
            assert_eq!(old.z, new.z);
            assert!(
                (2. * (new.fractional[0] - old.fractional[0])).abs()
                    <= SETTINGS.max_site_displacement.as_bohr()
            );
        }
        assert_eq!(stored.content_hash(&ctx).unwrap(), before);
        assert_eq!(
            run(&ctx, &original, &stored, &form, SETTINGS, products - 1)
                .unwrap_err()
                .code(),
            "UNSUPPORTED"
        );
    }
}

#[test]
fn native_fitter_receipt_revalidates_without_changing_any_stored_source_bits() {
    with_form(|ctx, original, form| {
        let rows = affine_canonical::constraints::run(
            ctx,
            form,
            affine_canonical::constraints::Limits {
                max_rows: 1000,
                max_reductions: 1000,
            },
        )
        .unwrap();
        let source::Attempt::Fitted(f) = source::attempt(
            ctx,
            original,
            &rows,
            SETTINGS,
            source::Limits {
                iterations: 1000,
                products: 20,
                projector: affine_canonical::constraints::projector::Limits {
                    max_coordinates: 6,
                    max_rank: 6,
                },
            },
        )
        .unwrap() else {
            panic!("fit")
        };
        let Outcome::Validated(w) = run(ctx, original, f.crystal(), form, SETTINGS, 20).unwrap()
        else {
            panic!("stored fit")
        };
        assert!(std::ptr::eq(w.crystal(), f.crystal()));
        assert_eq!(
            w.primitive().content_hash(ctx).unwrap(),
            f.primitive().content_hash(ctx).unwrap()
        );
        assert_eq!(
            w.diagnostics().principal_strain.to_bits(),
            f.diagnostics().principal_strain.to_bits()
        );
        assert_eq!(
            w.diagnostics().max_site_displacement.as_bohr().to_bits(),
            f.diagnostics().max_site_displacement.as_bohr().to_bits()
        );
        assert_eq!(w.origin().map(f64::to_bits), f.origin().map(f64::to_bits));
    });
}

#[test]
fn equal_affine_operations_do_not_replace_the_target_site_action_checks() {
    let ctx = Ctx::new();
    let original = crystal(0.03125, false);
    let candidates = search(&ctx, &original, false);
    let groups = candidates.groups();
    let fixed = (0..groups.group_count())
        .find(|&g| {
            let members = groups.group(g).unwrap();
            members.len() == 2
                && members.iter().any(|&m| {
                    let a = groups.action(m).unwrap();
                    *a.rotation == [[-1, 0, 0], [0, -1, 0], [0, 0, -1]]
                        && a.images
                            .iter()
                            .enumerate()
                            .all(|(i, image)| image.target == i && image.shift == [0; 3])
                })
        })
        .expect("native fixed-site inversion");
    let fixed = affine_canonical::run(&ctx, &original, &candidates, fixed, FORMS).unwrap();
    let exchanged = affine_canonical::run(
        &ctx,
        &original,
        &candidates,
        group(&candidates, 2, 1),
        FORMS,
    )
    .unwrap();
    assert!(matches!(
        run(&ctx, &original, &original, &exchanged, SETTINGS, 20).unwrap(),
        Outcome::Validated(_)
    ));
    assert!(matches!(
        run(&ctx, &original, &original, &fixed, SETTINGS, 20).unwrap(),
        Outcome::NotValidated { products: 20 }
    ));
    let collapsed = source_from(
        &original,
        original.lattice().vectors_bohr(),
        vec![
            Site {
                z: 1,
                fractional: [0.015_625, 0., 0.]
            };
            2
        ],
    );
    assert!(matches!(
        run(&ctx, &original, &collapsed, &fixed, SETTINGS, 20).unwrap(),
        Outcome::Validated(_)
    ));
    // The failed check did not prove this target infeasible: another stored geometry passes.
}

#[test]
fn physical_bound_hand_and_image_failures_are_not_numerical_or_input_errors() {
    with_form(|ctx, original, form| {
        let good = fitted_sites(original);
        let basis = good.lattice().vectors_bohr();
        let mut strained = basis;
        strained[0][0] *= 1.1;
        let mut left = basis;
        left[0][0] *= -1.;
        let mut shear = basis;
        shear[0][1] += 1e-5;
        let moved = good
            .sites()
            .iter()
            .map(|s| Site {
                z: s.z,
                fractional: [s.fractional[0] + 0.1, 0., 0.],
            })
            .collect();
        for stored in [
            source_from(original, strained, good.sites().to_vec()),
            source_from(original, left, good.sites().to_vec()),
            source_from(original, shear, good.sites().to_vec()),
            source_from(original, basis, moved),
            crystal(0.51, false),
        ] {
            assert!(matches!(
                run(ctx, original, &stored, form, SETTINGS, 20).unwrap(),
                Outcome::NotValidated { products: 20 }
            ));
        }
        assert_eq!(
            run(ctx, original, &good, form, SETTINGS, 0)
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
        let changed = source_from(
            original,
            basis,
            vec![
                Site {
                    z: 2,
                    fractional: [0.; 3]
                };
                2
            ],
        );
        assert_eq!(
            run(ctx, original, &changed, form, SETTINGS, 20)
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
        let missing = source_from(original, basis, vec![good.sites()[0]]);
        assert_eq!(
            run(ctx, original, &missing, form, SETTINGS, 20)
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
        assert!(run(ctx, &crystal(0.52, false), &good, form, SETTINGS, 20).is_err());
    });
}

struct Cancel {
    ctx: Ctx,
    final_only: bool,
}
impl ProgressSink for Cancel {
    fn emit(&self, p: &Progress) {
        if p.stage.ends_with("symmetry/source_validation")
            && (p.fraction == Some(1.)) == self.final_only
        {
            self.ctx.cancel_token().cancel();
        }
    }
}
#[test]
fn entry_scan_and_both_completed_outcomes_honor_cancellation_without_mutation() {
    with_form(|_, original, form| {
        let good = fitted_sites(original);
        for stored in [&good, original] {
            for stage in [0, 1, 2] {
                let ctx = Ctx::new();
                let before = stored.content_hash(&ctx).unwrap();
                let running = ctx.clone().with_progress(Arc::new(Cancel {
                    ctx: ctx.clone(),
                    final_only: stage == 2,
                }));
                if stage == 0 {
                    ctx.cancel_token().cancel();
                }
                assert_eq!(
                    run(&running, original, stored, form, SETTINGS, 20)
                        .unwrap_err()
                        .code(),
                    "CANCELLED"
                );
                assert_eq!(ctx.memory().used(), 0);
                assert_eq!(stored.content_hash(&Ctx::new()).unwrap(), before);
            }
        }
    });
}

#[test]
fn shared_admission_bounds_and_original_hash_failure_release_storage() {
    assert!(std::mem::size_of::<Witness<'_, '_, '_, '_, '_>>() <= 4096);
    for (units, size) in [(1000, 4096), (40_000, 32), (5000, 256)] {
        let bytes = u64::try_from(units).unwrap() * size + 4096;
        let ctx = Ctx::new().with_memory_limit(bytes);
        let hold = admit(&ctx, units, size).unwrap();
        assert_eq!(ctx.memory().used(), bytes);
        drop(hold);
        assert_eq!(ctx.memory().used(), 0);
        assert_eq!(
            admit(&Ctx::new().with_memory_limit(bytes - 1), units, size)
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
    }
    with_form(|_, original, form| {
        let large = source_from(
            original,
            original.lattice().vectors_bohr(),
            vec![original.sites()[0]; 8192],
        );
        let ctx = Ctx::new().with_memory_limit(1);
        assert_eq!(
            run(&ctx, &large, &large, form, SETTINGS, 20)
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(ctx.memory().used(), 0);
    });
}

#[test]
fn validation_receipts_and_nonvalidation_work_are_thread_identical() {
    with_form(|_, original, form| {
        let stored = fitted_sites(original);
        let mut reference = None;
        for threads in [1, 2, 8] {
            let value = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| {
                    let ctx = Ctx::new();
                    let Outcome::Validated(w) =
                        run(&ctx, original, &stored, form, SETTINGS, 20).unwrap()
                    else {
                        panic!("witness")
                    };
                    assert!(matches!(
                        run(&ctx, original, original, form, SETTINGS, 20).unwrap(),
                        Outcome::NotValidated { products: 20 }
                    ));
                    snapshot(&ctx, &w)
                });
            if let Some(expected) = &reference {
                assert_eq!(&value, expected);
            }
            reference = Some(value);
        }
    });
}
