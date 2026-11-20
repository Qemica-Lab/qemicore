use super::*;
use crate::{
    Lattice, Site,
    symmetry::{action_groups, candidates, lifted, translation_frames, translation_search},
};
use qemicore_common::ctx::{Progress, ProgressSink};
use std::sync::Arc;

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
    max_frames: 8,
    max_groups: 512,
    iterations_per_group: 2000,
    max_iterations: 1_000_000,
    max_products: 100_000_000,
};
const TOL: Length = Length::bohr(1e-9);

fn crystal(rows: [[f64; 3]; 3], sites: Vec<Site>) -> Crystal {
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
fn bounds(strain: f64, displacement: f64) -> action_groups::Settings {
    action_groups::Settings {
        max_principal_strain: strain,
        max_site_displacement: Length::bohr(displacement),
    }
}
fn family<T>(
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
fn packed(
    groups: &action_groups::Groups<'_>,
    index: usize,
) -> (Vec<[[i32; 3]; 3]>, Vec<lifted::SiteImage>) {
    let mut rotations = Vec::new();
    let mut images = Vec::new();
    for &member in groups.group(index).unwrap() {
        let action = groups.action(member).unwrap();
        rotations.push(*action.rotation);
        images.extend_from_slice(action.images);
    }
    (rotations, images)
}
fn attempt_snapshot(ctx: &Ctx, attempt: &joint_fit::primitive::Attempt<'_>) -> String {
    match attempt {
        joint_fit::primitive::Attempt::Unresolved(e) => format!("{e:?}"),
        joint_fit::primitive::Attempt::Fitted(f) => {
            let p = f.primitive();
            let d = f.diagnostics();
            let pd = p.diagnostics();
            format!(
                "{:?}",
                (
                    (
                        f.source_hash(),
                        f.source_crystal().content_hash(ctx).unwrap(),
                        p.crystal().content_hash(ctx).unwrap()
                    ),
                    (
                        f.numerator(),
                        f.coordinate_transform(),
                        f.multiplicity(),
                        f.representatives(),
                        f.mapping(),
                        f.primitive_images()
                    ),
                    f.fractional_corrections()
                        .iter()
                        .map(|r| r.map(f64::to_bits))
                        .collect::<Vec<_>>(),
                    (
                        d.principal_strain.to_bits(),
                        d.max_site_displacement.as_bohr().to_bits(),
                        d.transport_residual.as_bohr().to_bits(),
                        d.lattice_residual.to_bits()
                    ),
                    (
                        pd.iterations,
                        pd.products,
                        pd.principal_strain.to_bits(),
                        pd.max_site_displacement.as_bohr().to_bits(),
                        pd.site_residual.as_bohr().to_bits(),
                        pd.product_residual.as_bohr().to_bits()
                    ),
                    p.origin().map(f64::to_bits),
                    p.translations()
                        .iter()
                        .map(|r| r.map(f64::to_bits))
                        .collect::<Vec<_>>(),
                    p.fractional_corrections()
                        .iter()
                        .map(|r| r.map(f64::to_bits))
                        .collect::<Vec<_>>(),
                    p.additional_corrections()
                        .iter()
                        .map(|r| r.map(f64::to_bits))
                        .collect::<Vec<_>>(),
                )
            )
        }
    }
}
fn snapshot(ctx: &Ctx, out: &Fits<'_, '_>) -> String {
    let frames: Vec<_> = out
        .outcomes
        .iter()
        .map(|entry| match entry {
            Outcome::Rejected(r) => format!("{r:?}"),
            Outcome::Attempts(groups) => format!(
                "{:?}",
                groups
                    .iter()
                    .map(|g| match g {
                        GroupOutcome::Rejected(r) => format!("{r:?}"),
                        GroupOutcome::Attempt(a) => attempt_snapshot(ctx, a),
                    })
                    .collect::<Vec<_>>()
            ),
        })
        .collect();
    format!(
        "{:?}",
        (frames, out.work(), out.group_count(), out.source_hash())
    )
}
fn exact(out: &Fits<'_, '_>) -> Limits {
    Limits {
        max_frames: out.frame_count(),
        max_groups: out.group_count(),
        max_products: out.work().products,
        max_iterations: out.work().iterations,
        ..LIMITS
    }
}

#[test]
fn complete_exact_family_matches_each_direct_source_attempt_and_actual_counts() {
    let source = doubled();
    family(&source, bounds(0., 0.), |searches| {
        let ctx = Ctx::new();
        let out = run(&ctx, &source, searches, TOL, LIMITS).unwrap();
        assert!(std::ptr::eq(out.searches(), searches));
        assert_eq!(out.source_hash(), source.content_hash(&ctx).unwrap());
        assert_eq!(out.frame_count(), 2);
        assert_eq!(out.group_count(), searches.group_count());
        assert!(out.outcome(out.frame_count()).is_none());
        let mut expected = Work::default();
        for frame_index in 0..out.frame_count() {
            let Outcome::Attempts(attempts) = out.outcome(frame_index).unwrap() else {
                panic!("exact frame")
            };
            let primitive_searches::Outcome::Candidates(c) = searches.outcome(frame_index).unwrap()
            else {
                panic!("candidates")
            };
            let translation_frame::Candidate::Frame(frame) =
                searches.frames().outcome(frame_index).unwrap()
            else {
                panic!("frame")
            };
            assert_eq!(attempts.len(), c.groups().group_count());
            for (index, outcome) in attempts.iter().enumerate() {
                let GroupOutcome::Attempt(attempt) = outcome else {
                    panic!("faithful exact action")
                };
                let (rotations, images) = packed(c.groups(), index);
                let direct = joint_fit::primitive::attempt(
                    &ctx,
                    &source,
                    frame,
                    &rotations,
                    &images,
                    joint_fit::Settings {
                        max_principal_strain: 0.,
                        max_site_displacement: Length::bohr(0.),
                        validation_tolerance: TOL,
                    },
                    joint_fit::Limits {
                        iterations: LIMITS.iterations_per_group,
                        products: LIMITS.max_products,
                    },
                )
                .unwrap();
                assert_eq!(
                    attempt_snapshot(&ctx, attempt),
                    attempt_snapshot(&ctx, &direct)
                );
                let joint_fit::primitive::Attempt::Fitted(fitted) = attempt else {
                    panic!("exact witness")
                };
                let d = fitted.primitive().diagnostics();
                expected.iterations += u64::from(d.iterations);
                expected.products += 2 * d.products;
                expected.classification_products += d.products;
            }
        }
        assert_eq!(out.work(), expected);
        assert_eq!(source.content_hash(&ctx).unwrap(), out.source_hash());
    });
}

#[test]
fn exact_frame_and_affine_rejections_are_retained_with_independent_witnesses() {
    for oxygen in [false, true] {
        let mut sites = vec![
            Site {
                z: 1,
                fractional: [0.; 3],
            },
            Site {
                z: 1,
                fractional: [0.0625, 0., 0.],
            },
        ];
        if oxygen {
            sites.push(Site {
                z: 8,
                fractional: [0.5, 0., 0.],
            });
        }
        let source = crystal([[1., 0., 0.], [0., 2., 0.], [0., 0., 4.]], sites);
        family(&source, bounds(0., 0.04), |searches| {
            let ctx = Ctx::new();
            let out = run(&ctx, &source, searches, TOL, LIMITS).unwrap();
            let mut frame_rejections = 0;
            let mut collisions = 0;
            for fi in 0..out.frame_count() {
                match out.outcome(fi).unwrap() {
                    Outcome::Rejected(reason) => {
                        let primitive_searches::Outcome::Rejected(original) =
                            searches.outcome(fi).unwrap()
                        else {
                            panic!("rejection binding")
                        };
                        assert_eq!(reason, original);
                        frame_rejections += 1;
                    }
                    Outcome::Attempts(entries) => {
                        let primitive_searches::Outcome::Candidates(c) =
                            searches.outcome(fi).unwrap()
                        else {
                            panic!("candidates")
                        };
                        for (gi, entry) in entries.iter().enumerate() {
                            if let GroupOutcome::Rejected(w) = entry {
                                let (rotations, images) = packed(c.groups(), gi);
                                let resolved = lifted::run(
                                    &ctx,
                                    &rotations,
                                    &images,
                                    c.representatives().len(),
                                    u64::MAX,
                                )
                                .unwrap();
                                assert!(w.first < w.second);
                                assert_eq!(rotations[w.first], rotations[w.second]);
                                assert_eq!(resolved.denominator(), w.denominator);
                                for index in [w.first, w.second] {
                                    assert_eq!(
                                        resolved.translation_numerators()[index]
                                            .map(|v| v.rem_euclid(i64::from(w.denominator))),
                                        w.residue
                                    );
                                }
                                collisions += 1;
                            }
                        }
                    }
                }
            }
            assert!(frame_rejections > 0 && collisions > 0);
            assert!(out.work().classification_products < out.work().products);
            assert!(out.work().products < 2 * out.work().classification_products);
            let ceiling = exact(&out);
            let repeated = run(&ctx, &source, searches, TOL, ceiling).unwrap();
            assert_eq!(snapshot(&ctx, &out), snapshot(&ctx, &repeated));
            assert_eq!(
                run(
                    &ctx,
                    &source,
                    searches,
                    TOL,
                    Limits {
                        max_products: ceiling.max_products - 1,
                        ..ceiling
                    }
                )
                .unwrap_err()
                .code(),
                "UNSUPPORTED"
            );
        });
    }
}

#[test]
fn aggregate_actual_work_is_exact_and_one_short_never_returns_a_prefix() {
    let source = doubled();
    family(&source, bounds(0., 0.), |searches| {
        let ctx = Ctx::new();
        let reference = run(&ctx, &source, searches, TOL, LIMITS).unwrap();
        let ceiling = exact(&reference);
        let exact = run(&ctx, &source, searches, TOL, ceiling).unwrap();
        assert_eq!(snapshot(&ctx, &reference), snapshot(&ctx, &exact));
        for short in [
            Limits {
                max_frames: ceiling.max_frames - 1,
                ..ceiling
            },
            Limits {
                max_groups: ceiling.max_groups - 1,
                ..ceiling
            },
            Limits {
                max_products: ceiling.max_products - 1,
                ..ceiling
            },
            Limits {
                max_iterations: ceiling.max_iterations - 1,
                ..ceiling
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

#[test]
fn noisy_inversion_exhaustion_is_retained_and_more_iterations_find_a_witness() {
    let motif = [
        [0.125, 0., 0.],
        [-0.125, 0., 0.],
        [0., 0.25, 0.],
        [0., -0.25, 0.],
        [0., 0., 0.375],
        [0., 0., -0.375],
    ];
    let sites = motif
        .into_iter()
        .enumerate()
        .map(|(i, mut fractional)| {
            fractional[0] += if i < 4 { 0.01 } else { -0.01 };
            Site { z: 1, fractional }
        })
        .collect();
    let source = crystal([[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]], sites);
    family(&source, bounds(0.01, 0.012), |searches| {
        let ctx = Ctx::new();
        let low = run(
            &ctx,
            &source,
            searches,
            TOL,
            Limits {
                iterations_per_group: 1,
                ..LIMITS
            },
        )
        .unwrap();
        let high = run(&ctx, &source, searches, TOL, LIMITS).unwrap();
        assert_eq!(low.group_count(), high.group_count());
        assert_eq!(low.work().products, high.work().products);
        let mut recovered = 0;
        for fi in 0..low.frame_count() {
            if let (Some(Outcome::Attempts(a)), Some(Outcome::Attempts(b))) =
                (low.outcome(fi), high.outcome(fi))
            {
                for (old, new) in a.iter().zip(b) {
                    if let GroupOutcome::Attempt(joint_fit::primitive::Attempt::Unresolved(e)) = old
                    {
                        assert_eq!(e.iterations, 1);
                        if matches!(
                            new,
                            GroupOutcome::Attempt(joint_fit::primitive::Attempt::Fitted(_))
                        ) {
                            recovered += 1;
                        }
                    }
                }
            }
        }
        assert!(recovered > 0);
        assert!(high.work().iterations > low.work().iterations);
    });
}

#[test]
fn source_identity_invalid_controls_and_hash_admission_stay_outer_errors() {
    let source = doubled();
    family(&source, bounds(0., 0.), |searches| {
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
                max_frames: usize::MAX,
                ..LIMITS
            },
        ] {
            assert!(run(&Ctx::new(), &source, searches, TOL, bad).is_err());
        }
        for tolerance in [0., -1., f64::NAN, f64::INFINITY] {
            assert!(
                run(
                    &Ctx::new(),
                    &source,
                    searches,
                    Length::bohr(tolerance),
                    LIMITS
                )
                .is_err()
            );
        }
        let changed = crystal(
            source.lattice().vectors_bohr(),
            source
                .sites()
                .iter()
                .map(|s| Site {
                    z: s.z,
                    fractional: [s.fractional[0] + 1., 0., 0.],
                })
                .collect(),
        );
        assert!(
            run(&Ctx::new(), &changed, searches, TOL, LIMITS)
                .unwrap_err()
                .to_string()
                .contains("unchanged bulk source")
        );
        let large = crystal(
            source.lattice().vectors_bohr(),
            vec![source.sites()[0]; 8192],
        );
        let ctx = Ctx::new().with_memory_limit(1);
        assert_eq!(
            run(&ctx, &large, searches, TOL, LIMITS).unwrap_err().code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(ctx.memory().used(), 0);
    });
}

fn large_metadata() -> (Limits, u64) {
    let limits = Limits {
        max_frames: 8192,
        max_groups: 8192,
        ..LIMITS
    };
    let bytes = 128 * u64::try_from(limits.max_frames + limits.max_groups + 1).unwrap() + 4096;
    (limits, bytes)
}
#[test]
fn exact_outer_admission_covers_classification_and_retained_outcome_metadata() {
    assert!(
        std::mem::size_of::<Option<AffineCollision>>() + std::mem::size_of::<GroupOutcome<'_>>()
            <= 128
    );
    assert!(
        std::mem::size_of::<Vec<Option<AffineCollision>>>() + std::mem::size_of::<Outcome<'_>>()
            <= 128
    );
    let source = doubled();
    family(&source, bounds(0., 0.), |searches| {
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
fn entry_classification_group_and_final_cancellation_release_every_new_reservation() {
    let source = doubled();
    family(&source, bounds(0., 0.), |searches| {
        let (limits, bytes) = large_metadata();
        for stage in [
            "entry",
            "symmetry/primitive_fits/classification",
            "symmetry/primitive_fits/group",
            "symmetry/primitive_fits",
        ] {
            let ctx = Ctx::new().with_memory_limit(bytes);
            let running = ctx.clone().with_progress(Arc::new(Cancel {
                ctx: ctx.clone(),
                stage,
                final_only: stage == "symmetry/primitive_fits",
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
fn original_gauges_order_shear_handedness_and_thread_bits_are_preserved() {
    for hand in [1., -1.] {
        let source = crystal(
            [[2. * hand, 4., 0.], [0., 4., 0.], [0., 0., 8.]],
            vec![
                Site {
                    z: 1,
                    fractional: [hand * 0.5 + 3., -hand * 0.5 - 2., 1.],
                },
                Site {
                    z: 1,
                    fractional: [-1., 2., -3.],
                },
            ],
        );
        family(&source, bounds(0.001, 1e-5), |searches| {
            let mut reference = None;
            for threads in [1, 2, 8] {
                let actual = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap()
                    .install(|| {
                        let ctx = Ctx::new();
                        let out = run(&ctx, &source, searches, TOL, LIMITS).unwrap();
                        assert_eq!(source.content_hash(&ctx).unwrap(), out.source_hash());
                        snapshot(&ctx, &out)
                    });
                if let Some(expected) = &reference {
                    assert_eq!(&actual, expected);
                }
                reference = Some(actual);
            }
        });
    }
}

#[test]
fn failed_original_source_composition_is_not_a_group_rejection_or_partial_family() {
    let values = [
        f64::from_bits(0x3ff8_0000_0000_0003),
        f64::from_bits(0x3ffd_5555_5555_5558),
        f64::from_bits(0x4001_5555_5555_5557),
    ];
    let source = crystal(
        [[3., 0., 0.], [0., 2., 0.], [0., 0., 4.]],
        values
            .map(|x| Site {
                z: 1,
                fractional: [x, 0., 0.],
            })
            .to_vec(),
    );
    let maps: Vec<_> = (0..3)
        .flat_map(|g| {
            (0..3).map(move |i| lifted::SiteImage {
                target: (g + i) % 3,
                shift: [i32::try_from((g + i) / 3).unwrap(), 0, 0],
            })
        })
        .collect();
    let owner = Ctx::new();
    let frame = translation_frame::run(
        &owner,
        &source,
        &[crate::symmetry::Operation::IDENTITY.rotation; 3],
        &maps,
        63,
    )
    .unwrap();
    let primitive = crystal(
        [[1., 0., 0.], [0., 2., 0.], [0., 0., 4.]],
        vec![Site {
            z: 1,
            fractional: [3. * values[0], 0., 0.],
        }],
    );
    let groups = action_groups::run(&owner, &primitive, bounds(1e-9, 0.), SEARCH).unwrap();
    let ctx = Ctx::new();
    let mut packing = packing::Packing {
        rotations: Vec::with_capacity(lifted::MAX_ORDER),
        images: Vec::with_capacity(lifted::MAX_ORDER),
    };
    let mut budget = Budget {
        limits: LIMITS,
        work: Work::default(),
    };
    let classifications = vec![None; groups.group_count()];
    let error = fit_groups(
        &ctx,
        &source,
        &frame,
        &groups,
        joint_fit::Settings {
            max_principal_strain: 1e-9,
            max_site_displacement: Length::bohr(0.),
            validation_tolerance: TOL,
        },
        &mut GroupRun {
            packing: &mut packing,
            budget: &mut budget,
            classifications: &classifications,
        },
    )
    .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("original-source displacement exceeds bound")
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn affine_rejection_uses_lattice_residues_and_survives_arbitrary_rational_origins() {
    let source = crystal(
        [[1., 0., 0.], [0., 2., 0.], [0., 0., 4.]],
        vec![
            Site {
                z: 1,
                fractional: [0.; 3],
            },
            Site {
                z: 1,
                fractional: [1., 0., 0.],
            },
        ],
    );
    family(&source, bounds(0., 0.), |searches| {
        let ctx = Ctx::new();
        let out = run(&ctx, &source, searches, TOL, LIMITS).unwrap();
        let mut nonzero_integer_difference = false;
        for fi in 0..out.frame_count() {
            if let Some(Outcome::Attempts(entries)) = out.outcome(fi) {
                let primitive_searches::Outcome::Candidates(c) = searches.outcome(fi).unwrap()
                else {
                    panic!("candidates")
                };
                for (gi, entry) in entries.iter().enumerate() {
                    if let GroupOutcome::Rejected(w) = entry {
                        let (rotations, images) = packed(c.groups(), gi);
                        let resolved = lifted::run(
                            &ctx,
                            &rotations,
                            &images,
                            c.representatives().len(),
                            u64::MAX,
                        )
                        .unwrap();
                        let b = resolved.translation_numerators();
                        nonzero_integer_difference |= b[w.first] != b[w.second];
                        let denominator = 8 * i128::from(w.denominator);
                        for origin in [[0_i128; 3], [24, -40, 1], [-5, 7, -9]] {
                            let translated = |g: usize| {
                                std::array::from_fn::<_, 3, _>(|a| {
                                    let origin_term: i128 = (0..3)
                                        .map(|j| {
                                            (i128::from(u8::from(a == j))
                                                - i128::from(rotations[g][a][j]))
                                                * origin[j]
                                        })
                                        .sum();
                                    (8 * i128::from(b[g][a])
                                        + i128::from(w.denominator) * origin_term)
                                        .rem_euclid(denominator)
                                })
                            };
                            assert_eq!(translated(w.first), translated(w.second));
                        }
                    }
                }
            }
        }
        assert!(nonzero_integer_difference);
    });
}
