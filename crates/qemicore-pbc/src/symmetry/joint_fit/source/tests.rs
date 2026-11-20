use super::*;
use crate::{
    Lattice, Site,
    symmetry::{
        Operation, action_groups, affine_canonical, candidates, lifted::SiteImage,
        primitive_search, translation_frame,
    },
};
use qemicore_common::{
    QError,
    ctx::{Progress, ProgressSink},
};
use std::sync::Arc;

mod convergence;

const ID: [[i32; 3]; 3] = Operation::IDENTITY.rotation;
const SETTINGS: Settings = Settings {
    max_principal_strain: 1e-6,
    max_site_displacement: Length::bohr(0.03),
    validation_tolerance: Length::bohr(1e-8),
};
const LIMITS: Limits = Limits {
    iterations: 1000,
    products: 1_000_000,
    projector: projector::Limits {
        max_coordinates: 100,
        max_rank: 100,
    },
};
const FORMS: affine_canonical::Limits = affine_canonical::Limits {
    max_products: 100_000_000,
    max_pair_tests: 1_000_000,
};
const ROWS: crate::symmetry::affine_canonical::constraints::Limits =
    crate::symmetry::affine_canonical::constraints::Limits {
        max_rows: 100_000,
        max_reductions: 100_000,
    };

pub(super) fn crystal(second: f64, sheared: bool) -> Crystal {
    Crystal::new(
        &Ctx::new(),
        Lattice::new(
            [
                [2., 0., 0.],
                [if sheared { 1. } else { 0. }, 4., 0.],
                [0., 0., 8.],
            ]
            .map(|r| r.map(Length::bohr)),
        )
        .unwrap(),
        [true; 3],
        vec![
            Site {
                z: 1,
                fractional: [0.; 3],
            },
            Site {
                z: 1,
                fractional: [second, 0., 0.],
            },
        ],
    )
    .unwrap()
}

pub(super) fn search<'ctx>(
    ctx: &'ctx Ctx,
    source: &Crystal,
    reduced: bool,
) -> primitive_search::Candidates<'ctx> {
    let images = [
        SiteImage {
            target: 0,
            shift: [0; 3],
        },
        SiteImage {
            target: 1,
            shift: [0; 3],
        },
        SiteImage {
            target: 1,
            shift: [0; 3],
        },
        SiteImage {
            target: 0,
            shift: [1, 0, 0],
        },
    ];
    let order = if reduced { 2 } else { 1 };
    let frame =
        translation_frame::run(ctx, source, &[ID; 2][..order], &images[..2 * order], 100).unwrap();
    primitive_search::run(
        ctx,
        source,
        &frame,
        action_groups::Settings {
            max_principal_strain: 0.01,
            max_site_displacement: Length::bohr(0.04),
        },
        action_groups::Limits {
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
        },
    )
    .unwrap()
}

pub(super) fn group(
    candidates: &primitive_search::Candidates<'_>,
    order: usize,
    kind: u8,
) -> usize {
    let groups = candidates.groups();
    (0..groups.group_count())
        .find(|&i| {
            let members = groups.group(i).unwrap();
            members.len() == order
                && match kind {
                    0 => members
                        .iter()
                        .all(|&g| *groups.action(g).unwrap().rotation == ID),
                    1 => members.iter().any(|&g| {
                        let a = groups.action(g).unwrap();
                        *a.rotation == [[-1, 0, 0], [0, -1, 0], [0, 0, -1]]
                            && a.images
                                .iter()
                                .enumerate()
                                .all(|(i, image)| image.target != i)
                    }),
                    _ => members.iter().any(|&g| {
                        groups
                            .action(g)
                            .unwrap()
                            .rotation
                            .iter()
                            .enumerate()
                            .any(|(i, row)| row.iter().enumerate().any(|(j, &v)| i != j && v != 0))
                    }),
                }
        })
        .expect("requested candidate")
}

fn with_constraints<T>(
    second: f64,
    f: impl FnOnce(&Ctx, &Crystal, &Constraints<'_, '_, '_, '_>) -> T,
) -> T {
    let ctx = Ctx::new();
    let source = crystal(second, false);
    let candidates = search(&ctx, &source, false);
    let form =
        affine_canonical::run(&ctx, &source, &candidates, group(&candidates, 2, 0), FORMS).unwrap();
    let constraints =
        crate::symmetry::affine_canonical::constraints::run(&ctx, &form, ROWS).unwrap();
    f(&ctx, &source, &constraints)
}

fn independently_check(source: &Crystal, fitted: &Fitted<'_, '_, '_, '_, '_>, settings: Settings) {
    assert_eq!(source.sites().len(), fitted.crystal().sites().len());
    let mut maximum = 0_f64;
    for ((old, new), recorded) in source
        .sites()
        .iter()
        .zip(fitted.crystal().sites())
        .zip(fitted.fractional_corrections())
    {
        assert_eq!(old.z, new.z);
        let delta = std::array::from_fn(|i| new.fractional[i] - old.fractional[i]);
        assert_eq!(delta.map(f64::to_bits), recorded.map(f64::to_bits));
        let cart = fitted.crystal().lattice().cartesian(delta).unwrap();
        let distance = cart.x.hypot(cart.y).hypot(cart.z);
        assert!(distance <= settings.max_site_displacement.as_bohr());
        maximum = maximum.max(distance);
    }
    assert_eq!(
        maximum.to_bits(),
        fitted
            .diagnostics()
            .max_site_displacement
            .as_bohr()
            .to_bits()
    );
    assert!(fitted.diagnostics().principal_strain <= settings.max_principal_strain);
    // Independent inverse of this fixture's (possibly sheared) source basis.
    // The Frobenius norm bounds every principal stretch deviation and avoids
    // calling the production strain/eigensolver path to validate its report.
    let basis = fitted.crystal().lattice().vectors_bohr();
    let shear = source.lattice().vectors_bohr()[1][0];
    let actual: [[f64; 3]; 3] = std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            let element = match i {
                0 => basis[0][j] / 2.,
                1 => basis[1][j] / 4. - shear * basis[0][j] / 8.,
                _ => basis[2][j] / 8.,
            };
            element - if i == j { 1. } else { 0. }
        })
    });
    let stretch_bound = actual.into_iter().flatten().fold(0_f64, f64::hypot);
    assert!(stretch_bound <= settings.max_principal_strain);
    let form = fitted.constraints().form();
    let groups = form.candidates().groups();
    for (g, &member) in groups.group(form.group_index()).unwrap().iter().enumerate() {
        let action = groups.action(member).unwrap();
        for (i, image) in action.images.iter().enumerate() {
            let old = fitted.primitive().sites()[i].fractional;
            let target = fitted.primitive().sites()[image.target].fractional;
            let delta = std::array::from_fn(|a| {
                // Independent fixed scalar expression, not the production vector helper.
                f64::from(action.rotation[a][0]) * old[0]
                    + f64::from(action.rotation[a][1]) * old[1]
                    + f64::from(action.rotation[a][2]) * old[2]
                    + fitted.translations()[g][a]
                    - target[a]
                    - f64::from(image.shift[a])
            });
            let cart = fitted.primitive().lattice().cartesian(delta).unwrap();
            assert!(cart.x.hypot(cart.y).hypot(cart.z) <= settings.validation_tolerance.as_bohr());
        }
    }
}

#[test]
fn noisy_translation_fits_every_original_observation_and_keeps_lineage() {
    for second in [0.5, 0.51] {
        with_constraints(second, |ctx, source, constraints| {
            let original = source.content_hash(ctx).unwrap();
            let Attempt::Fitted(fitted) =
                attempt(ctx, source, constraints, SETTINGS, LIMITS).unwrap()
            else {
                panic!("witness");
            };
            assert!(std::ptr::eq(fitted.constraints(), constraints));
            assert_eq!(fitted.diagnostics().iterations, 1);
            assert_eq!(fitted.diagnostics().products, 20);
            let shift = (second - 0.5) / 2.;
            assert!((fitted.crystal().sites()[0].fractional[0] - shift).abs() < 1e-12);
            assert!((fitted.crystal().sites()[1].fractional[0] - (0.5 + shift)).abs() < 1e-12);
            independently_check(source, &fitted, SETTINGS);
            assert_eq!(source.content_hash(ctx).unwrap(), original);
        });
    }
}

#[test]
fn equivalent_supplied_frames_share_source_variables_but_validate_separately() {
    let ctx = Ctx::new();
    let source = crystal(0.51, false);
    let left_candidates = search(&ctx, &source, false);
    let right_candidates = search(&ctx, &source, true);
    let left_form = affine_canonical::run(
        &ctx,
        &source,
        &left_candidates,
        group(&left_candidates, 2, 0),
        FORMS,
    )
    .unwrap();
    let right_form = affine_canonical::run(
        &ctx,
        &source,
        &right_candidates,
        group(&right_candidates, 1, 0),
        FORMS,
    )
    .unwrap();
    let left = crate::symmetry::affine_canonical::constraints::run(&ctx, &left_form, ROWS).unwrap();
    let right =
        crate::symmetry::affine_canonical::constraints::run(&ctx, &right_form, ROWS).unwrap();
    assert_eq!(left.rows(), right.rows());
    let Attempt::Fitted(a) = attempt(&ctx, &source, &left, SETTINGS, LIMITS).unwrap() else {
        panic!("left");
    };
    let Attempt::Fitted(b) = attempt(&ctx, &source, &right, SETTINGS, LIMITS).unwrap() else {
        panic!("right");
    };
    for (a, b) in a.crystal().sites().iter().zip(b.crystal().sites()) {
        assert_eq!(
            a.fractional.map(f64::to_bits),
            b.fractional.map(f64::to_bits)
        );
    }
    assert_eq!(
        a.crystal().lattice().vectors_bohr(),
        b.crystal().lattice().vectors_bohr()
    );
    assert_eq!(a.primitive().sites().len(), 2);
    assert_eq!(b.primitive().sites().len(), 1);
    independently_check(&source, &a, SETTINGS);
    independently_check(&source, &b, SETTINGS);
}

#[test]
fn unknown_inversion_origin_and_sheared_working_frame_have_independent_witnesses() {
    for sheared in [false, true] {
        let ctx = Ctx::new();
        let source = crystal(0.51, sheared);
        let candidates = search(&ctx, &source, false);
        let index = group(&candidates, 2, if sheared { 2 } else { 1 });
        let form = affine_canonical::run(&ctx, &source, &candidates, index, FORMS).unwrap();
        let constraints =
            crate::symmetry::affine_canonical::constraints::run(&ctx, &form, ROWS).unwrap();
        if sheared {
            let frame = Frame::new(&ctx, &source, &form, SETTINGS).unwrap();
            assert!(
                frame
                    .inverse
                    .iter()
                    .enumerate()
                    .any(|(i, r)| r.iter().enumerate().any(|(j, v)| i != j && v.abs() > 1e-8))
            );
        }
        let Attempt::Fitted(fitted) =
            attempt(&ctx, &source, &constraints, SETTINGS, LIMITS).unwrap()
        else {
            panic!("witness");
        };
        independently_check(&source, &fitted, SETTINGS);
        if !sheared {
            assert!(fitted.origin()[0].abs() > 0.1);
        }
    }
}

#[test]
fn exact_iteration_exhaustion_is_not_a_resource_error_or_infeasibility() {
    with_constraints(0.51, |ctx, source, constraints| {
        let settings = Settings {
            max_site_displacement: Length::bohr(0.),
            ..SETTINGS
        };
        let limits = Limits {
            iterations: 1,
            products: 20,
            ..LIMITS
        };
        let Attempt::Unresolved(exhaustion) =
            attempt(ctx, source, constraints, settings, limits).unwrap()
        else {
            panic!("no zero-movement witness");
        };
        assert_eq!(
            exhaustion,
            IterationExhaustion {
                iterations: 1,
                products: 20
            }
        );
        assert!(
            attempt(
                ctx,
                source,
                constraints,
                settings,
                Limits {
                    products: 19,
                    ..limits
                }
            )
            .is_err()
        );
        assert_eq!(
            attempt(
                ctx,
                source,
                constraints,
                settings,
                Limits {
                    iterations: 0,
                    ..limits
                }
            )
            .unwrap_err()
            .code(),
            "INVALID_INPUT"
        );
        assert!(
            attempt(
                ctx,
                source,
                constraints,
                SETTINGS,
                Limits {
                    projector: projector::Limits {
                        max_coordinates: 5,
                        max_rank: 3
                    },
                    ..LIMITS
                }
            )
            .is_err()
        );
    });
}

#[test]
fn source_identity_mismatch_and_bad_actual_iterates_never_produce_a_witness() {
    with_constraints(0.51, |ctx, source, constraints| {
        assert!(attempt(ctx, &crystal(0.52, false), constraints, SETTINGS, LIMITS).is_err());
        let form = constraints.form();
        let members = form
            .candidates()
            .groups()
            .group(form.group_index())
            .unwrap();
        let images: Vec<_> = members
            .iter()
            .flat_map(|&g| {
                form.candidates()
                    .groups()
                    .action(g)
                    .unwrap()
                    .images
                    .iter()
                    .copied()
            })
            .collect();
        let resolution = lifted::run(ctx, form.rotations(), &images, 2, LIMITS.products).unwrap();
        let frame = Frame::new(ctx, source, form, SETTINGS).unwrap();
        let projector = projector::run(ctx, constraints, frame.inverse, LIMITS.projector).unwrap();
        let check = witness::Check {
            source,
            form,
            frame: &frame,
            images: &images,
            resolution: &resolution,
            settings: SETTINGS,
        };
        let blocks = frame.embed(ctx, frame.initial, &frame.source).unwrap();
        let mut projected = frame.project(ctx, &projector, &blocks).unwrap();
        assert!(check.run(ctx, &projected).unwrap().is_some());
        projected.sites[1][0] += 0.001;
        assert!(check.run(ctx, &projected).unwrap().is_none());
        projected.sites[1][0] -= 0.001;
        projected.metric[0][0] *= 4.;
        assert!(check.run(ctx, &projected).unwrap().is_none());
    });
}

#[test]
fn normalized_native_matrix_powers_and_cones_handle_scale_and_refuse_rank_loss() {
    let ctx = Ctx::new();
    for scale in [1e-100, 1., 1e100] {
        let a = [[scale, 0., 0.], [0., 4. * scale, 0.], [0., 0., 9. * scale]];
        let root = numerics::positive_power(&ctx, a, 0.5).unwrap();
        for (i, row) in root.iter().enumerate() {
            assert!((row[i] / ((i + 1) as f64 * scale.sqrt()) - 1.).abs() < 1e-12);
        }
        let cone = [
            [-scale, 0., 0., 0.],
            [0., 0., 0., 0.],
            [0., 0., 3. * scale, 0.],
            [0., 0., 0., 4. * scale],
        ];
        let projected = numerics::psd(&ctx, cone).unwrap();
        assert_eq!(projected[0][0].to_bits(), 0_f64.to_bits());
        assert!((projected[2][2] / scale - 3.).abs() < 1e-12);
    }
    assert_eq!(numerics::psd(&ctx, [[0.; 4]; 4]).unwrap(), [[0.; 4]; 4]);
    assert!(numerics::positive_power(&ctx, [[0.; 3]; 3], -1.).is_err());
    assert!(
        numerics::positive_power(&ctx, [[1., 0., 0.], [0., 1., 0.], [0., 0., 1e-13]], -1.).is_err()
    );
    assert!(numerics::integer((1_i128 << 53) + 1).is_err());
    assert!(numerics::checked_product([[i128::MAX; 3]; 3], [[2; 3]; 3]).is_err());
    assert!(numerics::rational([[0; 3]; 3], 0).is_err());
}

struct Cancel {
    ctx: Ctx,
    final_event: bool,
}
impl ProgressSink for Cancel {
    fn emit(&self, p: &Progress) {
        if p.stage.ends_with("source_fit")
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
fn cancellation_guards_entry_iteration_and_both_terminal_outcomes() {
    with_constraints(0.51, |_, source, constraints| {
        let cancelled = Ctx::new();
        cancelled.cancel_token().cancel();
        assert_eq!(
            attempt(&cancelled, source, constraints, SETTINGS, LIMITS)
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
        for (final_event, movement) in [(false, 0.), (true, 0.), (true, 0.03)] {
            let base = Ctx::new();
            let ctx = base.clone().with_progress(Arc::new(Cancel {
                ctx: base,
                final_event,
            }));
            let settings = Settings {
                max_site_displacement: Length::bohr(movement),
                ..SETTINGS
            };
            assert_eq!(
                attempt(
                    &ctx,
                    source,
                    constraints,
                    settings,
                    Limits {
                        iterations: 1,
                        ..LIMITS
                    }
                )
                .unwrap_err()
                .code(),
                "CANCELLED"
            );
            assert_eq!(ctx.memory().used(), 0);
        }
    });
}

#[test]
fn independent_admission_bounds_and_header_sizes_preserve_the_shared_policy() {
    for (units, size) in [(1000, 4096), (40_000, 32), (5000, 256)] {
        let bytes = units as u64 * size + 4096;
        let ctx = Ctx::new().with_memory_limit(bytes);
        let held = admit(&ctx, units, size).unwrap();
        assert_eq!(ctx.memory().used(), bytes);
        drop(held);
        assert_eq!(ctx.memory().used(), 0);
        let short = Ctx::new().with_memory_limit(bytes - 1);
        assert!(matches!(
            admit(&short, units, size),
            Err(QError::MemoryExceeded { .. })
        ));
    }
    assert!(std::mem::size_of::<Fitted<'_, '_, '_, '_, '_>>() <= 4096);
}

#[test]
fn thread_counts_preserve_source_primitive_and_diagnostics() {
    let snapshots: Vec<_> = [1, 2, 8]
        .into_iter()
        .map(|threads| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| {
                    with_constraints(0.51, |ctx, source, constraints| {
                        let Attempt::Fitted(fitted) =
                            attempt(ctx, source, constraints, SETTINGS, LIMITS).unwrap()
                        else {
                            panic!("witness");
                        };
                        (
                            fitted.crystal().content_hash(ctx).unwrap(),
                            fitted.primitive().content_hash(ctx).unwrap(),
                            fitted.diagnostics(),
                        )
                    })
                })
        })
        .collect();
    assert_eq!(snapshots[0], snapshots[1]);
    assert_eq!(snapshots[0], snapshots[2]);
}
