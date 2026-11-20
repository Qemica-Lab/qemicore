use super::*;
use crate::{Lattice, Site, symmetry::action_groups};
use qemicore_common::{
    ctx::{Progress, ProgressSink},
    units::Length,
};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

const SEARCH: translation_search::Limits = translation_search::Limits {
    site_pairs: 1_000_000,
    image_trials: 1_000_000,
    bijection_trials: 1_000_000,
    actions: 64,
    extension_trials: 1_000_000,
    product_work: 10_000_000,
    groups: 256,
};

fn settings(displacement: f64) -> action_groups::Settings {
    action_groups::Settings {
        max_principal_strain: 0.,
        max_site_displacement: Length::bohr(displacement),
    }
}
fn crystal(rows: [[f64; 3]; 3], sites: Vec<Site>) -> Crystal {
    Crystal::new(
        &Ctx::new(),
        Lattice::new(rows.map(|r| r.map(Length::bohr))).unwrap(),
        [true; 3],
        sites,
    )
    .unwrap()
}
fn grid(nx: u32, ny: u32) -> Crystal {
    let mut sites = Vec::new();
    for c in 0..2 {
        for y in 0..ny {
            for x in 0..nx {
                sites.push(Site {
                    z: if c == 0 { 1 } else { 8 },
                    fractional: [
                        f64::from(x) / f64::from(nx),
                        f64::from(y) / f64::from(ny),
                        f64::from(c) / 4.,
                    ],
                });
            }
        }
    }
    crystal([[2., 0., 0.], [0., 3., 0.], [0., 0., 5.]], sites)
}
fn half() -> Crystal {
    crystal(
        [[1., 0., 0.], [0., 10., 0.], [0., 0., 20.]],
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
fn fingerprint(outcome: &translation_frame::Candidate<'_>) -> String {
    match outcome {
        translation_frame::Candidate::Frame(f) => format!(
            "{:?}",
            (
                f.numerator(),
                f.coordinate_transform(),
                f.multiplicity(),
                f.translation_operations(),
                f.representatives(),
                f.mapping(),
                f.primitive_images(),
                f.product_tests()
            )
        ),
        translation_frame::Candidate::Rejected(r) => format!("{r:?}"),
    }
}
fn packed(groups: &Groups<'_>, index: usize) -> (Vec<[[i32; 3]; 3]>, Vec<lifted::SiteImage>) {
    let mut rotations = Vec::new();
    let mut images = Vec::new();
    for &member in groups.group(index).unwrap() {
        let action = groups.action(member).unwrap();
        rotations.push(*action.rotation);
        images.extend_from_slice(action.images);
    }
    (rotations, images)
}

#[test]
fn cyclic_and_product_families_keep_all_groups_and_original_action_binding() {
    for (nx, ny, count, products) in [(4, 1, 3, 357), (2, 2, 5, 493)] {
        let source = grid(nx, ny);
        let ctx = Ctx::new();
        let search = translation_search::run(&ctx, &source, settings(0.), SEARCH).unwrap();
        let out = run(
            &ctx,
            &source,
            &search,
            Limits {
                max_groups: count,
                max_products: products,
            },
        )
        .unwrap();
        assert!(std::ptr::eq(out.candidates(), &raw const search));
        assert_eq!(out.group_count(), count);
        assert_eq!(out.product_tests(), products);
        assert_eq!(out.source_hash(), source.content_hash(&ctx).unwrap());
        assert!(out.outcome(count).is_none());
        for g in 0..count {
            let (rotations, images) = packed(search.groups(), g);
            let independent =
                translation_frame::classify(&ctx, &source, &rotations, &images, u64::MAX).unwrap();
            assert!(matches!(
                independent,
                translation_frame::Candidate::Frame(_)
            ));
            assert_eq!(
                fingerprint(out.outcome(g).unwrap()),
                fingerprint(&independent)
            );
            assert_eq!(out.candidates().groups().group(g), search.groups().group(g));
        }
    }
}

#[test]
fn ambiguous_family_retains_rejections_and_their_exact_local_operation_witnesses() {
    let source = half();
    let ctx = Ctx::new();
    let search = translation_search::run(&ctx, &source, settings(0.25), SEARCH).unwrap();
    let out = run(
        &ctx,
        &source,
        &search,
        Limits {
            max_groups: 4,
            max_products: 65,
        },
    )
    .unwrap();
    assert_eq!(out.group_count(), 4);
    assert_eq!(out.product_tests(), 65);
    let (mut accepted, mut rejected) = (0, 0);
    for g in 0..4 {
        let (rotations, images) = packed(search.groups(), g);
        let independent =
            translation_frame::classify(&ctx, &source, &rotations, &images, u64::MAX).unwrap();
        assert_eq!(
            fingerprint(out.outcome(g).unwrap()),
            fingerprint(&independent)
        );
        match out.outcome(g).unwrap() {
            translation_frame::Candidate::Frame(_) => accepted += 1,
            translation_frame::Candidate::Rejected(
                translation_frame::Rejection::DuplicateTranslation {
                    first_operation,
                    second_operation,
                    residue,
                    denominator,
                },
            ) => {
                rejected += 1;
                assert_ne!(first_operation, second_operation);
                assert_eq!(*denominator, 2);
                let resolved = lifted::run(&ctx, &rotations, &images, 2, 20).unwrap();
                for &local in [first_operation, second_operation] {
                    assert_eq!(
                        resolved.translation_numerators()[local].map(|v| v.rem_euclid(2)),
                        *residue
                    );
                    let original = search.groups().group(g).unwrap()[local];
                    assert_eq!(
                        search.groups().action(original).unwrap().images,
                        &images[2 * local..2 * (local + 1)]
                    );
                }
            }
            other @ translation_frame::Candidate::Rejected(_) => {
                panic!("unexpected rejection: {other:?}")
            }
        }
    }
    assert_eq!((accepted, rejected), (2, 2));
}

#[test]
fn source_identity_is_rechecked_even_for_equivalent_stored_geometries() {
    let source = half();
    let ctx = Ctx::new();
    let search = translation_search::run(&ctx, &source, settings(0.), SEARCH).unwrap();
    let original = source.content_hash(&ctx).unwrap();
    let mut shifted = source.sites().to_vec();
    shifted[0].fractional[0] += 1.;
    let mut reversed = source.sites().to_vec();
    reversed.reverse();
    let mut species = source.sites().to_vec();
    species[0].z = 8;
    let rows = source.lattice().vectors_bohr();
    let variants = [
        crystal(rows, shifted),
        crystal(rows, reversed),
        crystal(rows, species),
        crystal([[2., 0., 0.], rows[1], rows[2]], source.sites().to_vec()),
        Crystal::new(
            &ctx,
            *source.lattice(),
            [true, true, false],
            source.sites().to_vec(),
        )
        .unwrap(),
    ];
    for different in variants {
        assert_ne!(different.content_hash(&ctx).unwrap(), original);
        assert!(
            run(
                &ctx,
                &different,
                &search,
                Limits {
                    max_groups: 2,
                    max_products: 25
                }
            )
            .is_err()
        );
    }
    assert_eq!(source.content_hash(&ctx).unwrap(), original);
    assert_eq!(search.source_hash(), original);
}

#[test]
fn nondivisible_site_count_is_retained_as_a_candidate_specific_outcome() {
    // The unique oxygen fixes the anchor. A conservative edge pool still admits
    // swapping the two nearby hydrogens, but C2 cannot act freely on three sites.
    let source = crystal(
        [[1., 0., 0.], [0., 10., 0.], [0., 0., 20.]],
        vec![
            Site {
                z: 1,
                fractional: [0., 0., 0.],
            },
            Site {
                z: 1,
                fractional: [0.125, 0., 0.],
            },
            Site {
                z: 8,
                fractional: [0.5, 0., 0.],
            },
        ],
    );
    let ctx = Ctx::new();
    let search = translation_search::run(&ctx, &source, settings(0.04), SEARCH).unwrap();
    assert_eq!(search.groups().group_count(), 2);
    let out = run(
        &ctx,
        &source,
        &search,
        Limits {
            max_groups: 2,
            max_products: 35,
        },
    )
    .unwrap();
    assert_eq!(out.group_count(), 2);
    assert_eq!(out.product_tests(), 35);
    assert!(matches!(
        out.outcome(0).unwrap(),
        translation_frame::Candidate::Frame(_)
    ));
    let translation_frame::Candidate::Rejected(reason) = out.outcome(1).unwrap() else {
        panic!("nondivisible candidate unexpectedly admitted");
    };
    assert_eq!(
        *reason,
        translation_frame::Rejection::SiteCount {
            site_count: 3,
            translation_order: 2
        }
    );
}

#[test]
fn aggregate_ceilings_are_exact_and_exhaustion_never_returns_a_prefix() {
    let source = half();
    let ctx = Ctx::new();
    let search = translation_search::run(&ctx, &source, settings(0.25), SEARCH).unwrap();
    let exact = Limits {
        max_groups: 4,
        max_products: 65,
    };
    assert_eq!(
        run(&ctx, &source, &search, exact).unwrap().product_tests(),
        65
    );
    for limits in [
        Limits {
            max_groups: 3,
            ..exact
        },
        Limits {
            max_products: 64,
            ..exact
        },
    ] {
        assert_eq!(
            run(&ctx, &source, &search, limits).unwrap_err().code(),
            "UNSUPPORTED"
        );
    }
    for limits in [
        Limits {
            max_groups: 3,
            ..exact
        },
        Limits {
            max_products: 64,
            ..exact
        },
        Limits {
            max_groups: 0,
            ..exact
        },
        Limits {
            max_products: 0,
            ..exact
        },
        Limits {
            max_groups: usize::MAX,
            ..exact
        },
    ] {
        assert!(run(&ctx, &source, &search, limits).is_err());
    }
    assert_eq!(work(2, 2).unwrap(), 20);
    assert!(work(usize::MAX, usize::MAX).is_err());
}

#[test]
fn changed_large_source_still_requires_the_full_hash_admission() {
    let original = half();
    let input_ctx = Ctx::new();
    let search = translation_search::run(&input_ctx, &original, settings(0.), SEARCH).unwrap();
    let n = 8192;
    let changed = crystal(
        original.lattice().vectors_bohr(),
        vec![original.sites()[0]; n],
    );
    let peak = u64::try_from(2048 * n + 4096).unwrap();
    for bytes in [peak, peak - 1] {
        let ctx = Ctx::new().with_memory_limit(bytes);
        let error = run(
            &ctx,
            &changed,
            &search,
            Limits {
                max_groups: 1,
                max_products: 1,
            },
        )
        .unwrap_err();
        if bytes == peak {
            assert!(
                error
                    .to_string()
                    .contains("candidate source identity does not match")
            );
        } else {
            assert_eq!(error.code(), "MEM_EXCEEDED");
        }
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn packing_checks_indices_dimensions_and_cancellation_before_copying() {
    let source = half();
    let ctx = Ctx::new();
    let search = translation_search::run(&ctx, &source, settings(0.), SEARCH).unwrap();
    let mut packing = Packing {
        rotations: Vec::new(),
        images: Vec::new(),
    };
    let members = search.groups().group(0).unwrap();
    packing.fill(&ctx, search.groups(), members, 2).unwrap();
    assert_eq!(packing.images.len(), 2);
    assert!(packing.fill(&ctx, search.groups(), members, 3).is_err());
    assert!(packing.rotations.is_empty() && packing.images.is_empty());
    assert!(
        packing
            .fill(&ctx, search.groups(), &[usize::MAX], 2)
            .is_err()
    );
    assert!(packing.rotations.is_empty() && packing.images.is_empty());
    ctx.cancel_token().cancel();
    assert_eq!(
        packing
            .fill(&ctx, search.groups(), members, 2)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert!(packing.rotations.is_empty() && packing.images.is_empty());
}

#[test]
fn retained_outer_allowance_is_exact_and_independent_of_borrowed_search_storage() {
    let source = half();
    let input_ctx = Ctx::new();
    let search = translation_search::run(&input_ctx, &source, settings(0.25), SEARCH).unwrap();
    let input_used = input_ctx.memory().used();
    assert!(input_used > 0);
    let limits = Limits {
        max_groups: 16_384,
        max_products: 65,
    };
    let bytes = 128 * 16_385 + 4096;
    let ctx = Ctx::new().with_memory_limit(bytes);
    let out = run(&ctx, &source, &search, limits).unwrap();
    assert_eq!(out.group_count(), 4);
    assert_eq!(ctx.memory().used(), bytes);
    assert_eq!(input_ctx.memory().used(), input_used);
    drop(out);
    assert_eq!(ctx.memory().used(), 0);
    assert_eq!(input_ctx.memory().used(), input_used);
    for available in [0, bytes - 1] {
        let short = Ctx::new().with_memory_limit(available);
        assert_eq!(
            run(&short, &source, &search, limits).unwrap_err().code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(short.memory().used(), 0);
    }
    drop(search);
    assert_eq!(input_ctx.memory().used(), 0);
}

#[derive(Clone, Copy)]
enum CancelAt {
    Entry,
    FirstGroup,
    Final,
}
struct Cancel {
    ctx: Ctx,
    at: CancelAt,
    seen: Arc<AtomicUsize>,
}
impl ProgressSink for Cancel {
    fn emit(&self, event: &Progress) {
        if !event.stage.ends_with("symmetry/translation_frames") {
            return;
        }
        if event.iteration.is_some() {
            self.seen.fetch_add(1, Ordering::SeqCst);
        }
        if (matches!(self.at, CancelAt::FirstGroup) && event.iteration == Some(1))
            || (matches!(self.at, CancelAt::Final) && event.fraction == Some(1.))
        {
            self.ctx.cancel_token().cancel();
        }
    }
}

#[test]
fn entry_intermediate_and_final_cancellation_release_all_new_storage() {
    let source = half();
    let input_ctx = Ctx::new();
    let search = translation_search::run(&input_ctx, &source, settings(0.25), SEARCH).unwrap();
    let input_used = input_ctx.memory().used();
    for (at, expected) in [
        (CancelAt::Entry, 0),
        (CancelAt::FirstGroup, 1),
        (CancelAt::Final, 4),
    ] {
        let ctx = Ctx::new().with_memory_limit(128 * 16_385 + 4096);
        let seen = Arc::new(AtomicUsize::new(0));
        let running = ctx.clone().with_progress(Arc::new(Cancel {
            ctx: ctx.clone(),
            at,
            seen: seen.clone(),
        }));
        if matches!(at, CancelAt::Entry) {
            ctx.cancel_token().cancel();
        }
        let error = run(
            &running,
            &source,
            &search,
            Limits {
                max_groups: 16_384,
                max_products: 65,
            },
        )
        .unwrap_err();
        assert_eq!(error.code(), "CANCELLED");
        assert_eq!(seen.load(Ordering::SeqCst), expected);
        assert_eq!(ctx.memory().used(), 0);
        assert_eq!(input_ctx.memory().used(), input_used);
    }
}

#[test]
fn gauged_reordered_sheared_and_left_handed_families_are_thread_identical() {
    let original = grid(2, 2);
    for (shear, hand) in [(-3, -1), (0, 1), (3, 1)] {
        let sites = original
            .sites()
            .iter()
            .enumerate()
            .rev()
            .map(|(i, s)| {
                let gauge = f64::from(u32::try_from(i).unwrap());
                Site {
                    z: s.z,
                    fractional: [
                        f64::from(hand) * s.fractional[0] + gauge,
                        s.fractional[1] - 2. * f64::from(shear * hand) * s.fractional[0] - gauge,
                        s.fractional[2] + 1.,
                    ],
                }
            })
            .collect();
        let source = crystal(
            [
                [2. * f64::from(hand), 6. * f64::from(shear), 0.],
                [0., 3., 0.],
                [0., 0., 5.],
            ],
            sites,
        );
        let mut reference = None;
        for threads in [1, 2, 8] {
            let actual = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| {
                    let ctx = Ctx::new();
                    let search =
                        translation_search::run(&ctx, &source, settings(0.), SEARCH).unwrap();
                    let out = run(
                        &ctx,
                        &source,
                        &search,
                        Limits {
                            max_groups: 5,
                            max_products: 493,
                        },
                    )
                    .unwrap();
                    assert_eq!(out.group_count(), 5);
                    assert_eq!(out.source_hash(), source.content_hash(&ctx).unwrap());
                    (
                        (0..5)
                            .map(|g| fingerprint(out.outcome(g).unwrap()))
                            .collect::<Vec<_>>(),
                        out.product_tests(),
                    )
                });
            if let Some(expected) = &reference {
                assert_eq!(&actual, expected);
            } else {
                reference = Some(actual);
            }
        }
    }
}
