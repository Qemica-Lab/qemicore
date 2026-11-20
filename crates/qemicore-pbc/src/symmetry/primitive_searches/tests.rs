use super::*;
use crate::{
    Lattice, Site,
    symmetry::{candidates, translation_search},
};
use qemicore_common::{
    ctx::{Progress, ProgressSink},
    units::Length,
};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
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
    max_frames: 8,
    search: SEARCH,
};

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
        [[2., 0., 0.], [0., 1., 0.], [0., 0., 3.]],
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
fn near_pair(oxygen: bool) -> Crystal {
    // For the H-to-H swapped anchor, the other site's necessary residual is
    // twice the separation: 1/8 Bohr < 4*0.04 Bohr. With a unique O anchor,
    // both swapped H residuals are 1/16 Bohr. Neither proves a physical fit.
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
    crystal([[1., 0., 0.], [0., 2., 0.], [0., 0., 3.]], sites)
}
fn translations<'a>(
    ctx: &'a Ctx,
    source: &Crystal,
    displacement: f64,
) -> translation_search::Candidates<'a> {
    translation_search::run(
        ctx,
        source,
        action_groups::Settings {
            max_principal_strain: 0.,
            max_site_displacement: Length::bohr(displacement),
        },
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
    .unwrap()
}
fn frames<'a>(
    ctx: &'a Ctx,
    source: &Crystal,
    search: &'a translation_search::Candidates<'a>,
) -> translation_frames::Frames<'a, 'a> {
    translation_frames::run(
        ctx,
        source,
        search,
        translation_frames::Limits {
            max_groups: 8,
            max_products: 10_000,
        },
    )
    .unwrap()
}
fn snapshot(c: &primitive_search::Candidates<'_>) -> String {
    let g = c.groups();
    let actions: Vec<_> = (0..g.action_count())
        .map(|i| {
            let a = g.action(i).unwrap();
            (*a.rotation, a.images.to_vec())
        })
        .collect();
    let groups: Vec<_> = (0..g.group_count())
        .map(|i| g.group(i).unwrap().to_vec())
        .collect();
    format!(
        "{:?}",
        (
            actions,
            groups,
            g.work(),
            c.source_hash(),
            c.numerator(),
            c.coordinate_transform(),
            c.multiplicity(),
            c.representatives(),
            c.mapping(),
            c.primitive_images()
        )
    )
}
fn family_snapshot(out: &Searches<'_, '_>) -> String {
    let entries: Vec<_> = (0..out.frame_count())
        .map(|i| match out.outcome(i).unwrap() {
            Outcome::Candidates(c) => snapshot(c),
            Outcome::Rejected(r) => format!("{r:?}"),
        })
        .collect();
    format!(
        "{:?}",
        (entries, out.work(), out.action_count(), out.group_count())
    )
}
fn exact(out: &Searches<'_, '_>) -> Limits {
    let w = out.work();
    Limits {
        max_frames: out.frame_count(),
        search: action_groups::Limits {
            rotations: candidates::Limits {
                vector_trials: w.vector_trials,
                rotation_trials: w.rotation_trials,
            },
            site_pairs: w.site_pairs,
            image_trials: w.image_trials,
            bijection_trials: w.bijection_trials,
            actions: out.action_count(),
            extension_trials: w.extension_trials,
            product_work: w.product_work,
            groups: out.group_count(),
        },
    }
}

#[test]
fn all_frames_match_independent_search_and_keep_hidden_primitive_rotation() {
    let source = doubled();
    let ctx = Ctx::new();
    let translations = translations(&ctx, &source, 0.);
    let frames = frames(&ctx, &source, &translations);
    let out = run(&ctx, &source, &frames, LIMITS).unwrap();
    assert!(std::ptr::eq(out.frames(), &raw const frames));
    assert_eq!(out.frame_count(), 2);
    assert!(out.outcome(2).is_none());
    assert_eq!(out.source_hash(), source.content_hash(&ctx).unwrap());
    let quarter = [[0, -1, 0], [1, 0, 0], [0, 0, 1]];
    let (mut total_actions, mut total_groups) = (0, 0);
    for i in 0..out.frame_count() {
        let translation_frame::Candidate::Frame(frame) = frames.outcome(i).unwrap() else {
            panic!("frame expected")
        };
        let Outcome::Candidates(c) = out.outcome(i).unwrap() else {
            panic!("candidates expected")
        };
        let independent = primitive_search::run(
            &ctx,
            &source,
            frame,
            translations.groups().settings(),
            SEARCH,
        )
        .unwrap();
        assert_eq!(snapshot(c), snapshot(&independent));
        assert_eq!(
            (0..c.groups().action_count())
                .any(|a| *c.groups().action(a).unwrap().rotation == quarter),
            frame.multiplicity() == 2
        );
        assert_eq!(c.mapping().len(), source.sites().len());
        total_actions += c.groups().action_count();
        total_groups += c.groups().group_count();
    }
    assert_eq!(out.action_count(), total_actions);
    assert_eq!(out.group_count(), total_groups);
}

#[test]
fn both_exact_rejection_variants_keep_binding_and_consume_no_search_work() {
    for oxygen in [false, true] {
        let source = near_pair(oxygen);
        let ctx = Ctx::new();
        let translations = translations(&ctx, &source, 0.04);
        let frames = frames(&ctx, &source, &translations);
        assert_eq!(frames.group_count(), 2);
        let out = run(&ctx, &source, &frames, LIMITS).unwrap();
        let (mut accepted, mut rejected) = (0, 0);
        for i in 0..out.frame_count() {
            match (frames.outcome(i).unwrap(), out.outcome(i).unwrap()) {
                (translation_frame::Candidate::Rejected(a), Outcome::Rejected(b)) => {
                    assert_eq!(a, b);
                    assert_eq!(
                        matches!(b, translation_frame::Rejection::SiteCount { .. }),
                        oxygen
                    );
                    rejected += 1;
                }
                (translation_frame::Candidate::Frame(f), Outcome::Candidates(c)) => {
                    let independent = primitive_search::run(
                        &ctx,
                        &source,
                        f,
                        translations.groups().settings(),
                        SEARCH,
                    )
                    .unwrap();
                    assert_eq!(snapshot(c), snapshot(&independent));
                    assert_eq!(
                        c.groups()
                            .settings()
                            .max_site_displacement
                            .as_bohr()
                            .to_bits(),
                        0.04_f64.to_bits()
                    );
                    assert_eq!(out.work(), c.groups().work());
                    assert_eq!(out.action_count(), c.groups().action_count());
                    assert_eq!(out.group_count(), c.groups().group_count());
                    accepted += 1;
                }
                _ => panic!("outcome changed"),
            }
        }
        assert_eq!((accepted, rejected), (1, 1));
        // The rejected entry follows identity: every search remainder can be zero.
        assert!(matches!(out.outcome(1), Some(Outcome::Rejected(_))));
        let bounded = run(&ctx, &source, &frames, exact(&out)).unwrap();
        assert_eq!(family_snapshot(&out), family_snapshot(&bounded));
    }
}

#[test]
fn all_aggregate_ceilings_are_exact_and_one_short_never_returns_a_prefix() {
    let source = doubled();
    let input = Ctx::new();
    let translations = translations(&input, &source, 0.);
    let frames = frames(&input, &source, &translations);
    let ctx = Ctx::new();
    let out = run(&ctx, &source, &frames, LIMITS).unwrap();
    let limits = exact(&out);
    let expected = family_snapshot(&out);
    let Some(Outcome::Candidates(first)) = out.outcome(0) else {
        panic!("first frame")
    };
    let mut first_only = limits;
    first_only.search.rotations.vector_trials = first.groups().work().vector_trials;
    let error = run(&ctx, &source, &frames, first_only).unwrap_err();
    assert_eq!(error.code(), "UNSUPPORTED");
    assert!(error.to_string().contains("before next frame"));
    drop(out);
    let bounded = run(&ctx, &source, &frames, limits).unwrap();
    assert_eq!(expected, family_snapshot(&bounded));
    drop(bounded);
    assert_eq!(ctx.memory().used(), 0);
    for field in 0..10 {
        let mut short = limits;
        match field {
            0 => short.search.rotations.vector_trials -= 1,
            1 => short.search.rotations.rotation_trials -= 1,
            2 => short.search.site_pairs -= 1,
            3 => short.search.image_trials -= 1,
            4 => short.search.bijection_trials -= 1,
            5 => short.search.actions -= 1,
            6 => short.search.extension_trials -= 1,
            7 => short.search.product_work -= 1,
            8 => short.search.groups -= 1,
            _ => short.max_frames -= 1,
        }
        assert!(positive(short.search));
        assert_eq!(
            run(&ctx, &source, &frames, short).unwrap_err().code(),
            "UNSUPPORTED",
            "field {field}"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn changed_large_source_requires_normal_hash_admission_before_comparison() {
    let source = doubled();
    let input = Ctx::new();
    let translations = translations(&input, &source, 0.);
    let frames = frames(&input, &source, &translations);
    let changed = crystal(
        [[2., 0., 0.], [0., 1., 0.], [0., 0., 3.]],
        vec![source.sites()[0]; 8192],
    );
    let hash_bytes = 2048 * 8192 + 4096;
    for available in [hash_bytes, hash_bytes - 1] {
        let ctx = Ctx::new().with_memory_limit(available);
        let error = run(&ctx, &changed, &frames, LIMITS).unwrap_err();
        if available == hash_bytes {
            assert!(error.to_string().contains("source identity"));
        } else {
            assert_eq!(error.code(), "MEM_EXCEEDED");
        }
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn invalid_controls_overflow_and_changed_sources_are_refused() {
    let source = doubled();
    let input = Ctx::new();
    let translations = translations(&input, &source, 0.);
    let frames = frames(&input, &source, &translations);
    let ctx = Ctx::new();
    for field in 0..11 {
        let mut limits = LIMITS;
        match field {
            0 => limits.search.rotations.vector_trials = 0,
            1 => limits.search.rotations.rotation_trials = 0,
            2 => limits.search.site_pairs = 0,
            3 => limits.search.image_trials = 0,
            4 => limits.search.bijection_trials = 0,
            5 => limits.search.actions = 0,
            6 => limits.search.extension_trials = 0,
            7 => limits.search.product_work = 0,
            8 => limits.search.groups = 0,
            9 => limits.max_frames = 0,
            _ => limits.max_frames = usize::MAX,
        }
        assert_eq!(
            run(&ctx, &source, &frames, limits).unwrap_err().code(),
            "INVALID_INPUT"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
    for variant in 0..4 {
        let mut sites = source.sites().to_vec();
        let mut rows = [[2., 0., 0.], [0., 1., 0.], [0., 0., 3.]];
        match variant {
            0 => sites.reverse(),
            1 => sites[0].fractional[0] += 1.,
            2 => sites[0].z = 8,
            _ => rows[0][0] = 2.1,
        }
        let changed = crystal(rows, sites);
        assert!(
            run(&ctx, &changed, &frames, LIMITS)
                .unwrap_err()
                .to_string()
                .contains("source identity")
        );
        assert_eq!(ctx.memory().used(), 0);
    }
    let nonbulk = Crystal::new(
        &ctx,
        *source.lattice(),
        [true, true, false],
        source.sites().to_vec(),
    )
    .unwrap();
    assert!(
        run(&ctx, &nonbulk, &frames, LIMITS)
            .unwrap_err()
            .to_string()
            .contains("bulk")
    );
}

#[test]
fn nested_retained_memory_and_outer_exact_one_short_release_independently() {
    let source = near_pair(false);
    let input = Ctx::new();
    let translations = translations(&input, &source, 0.04);
    let frames = frames(&input, &source, &translations);
    let input_used = input.memory().used();
    assert!(input_used > 0);
    let limits = Limits {
        max_frames: 16_384,
        ..LIMITS
    };
    let outer = 128 * 16_385 + 4096;
    // One accepted frame; retained group storage is above the exemption threshold.
    let nested = 64 * u64::try_from(SEARCH.groups).unwrap() * (384 + 8) + 4096;
    let bytes = outer + nested;
    let ctx = Ctx::new().with_memory_limit(bytes);
    let out = run(&ctx, &source, &frames, limits).unwrap();
    assert_eq!(ctx.memory().used(), bytes);
    assert_eq!(input.memory().used(), input_used);
    drop(out);
    assert_eq!(ctx.memory().used(), 0);
    for available in [0, outer - 1, bytes - 1] {
        let short = Ctx::new().with_memory_limit(available);
        assert_eq!(
            run(&short, &source, &frames, limits).unwrap_err().code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(short.memory().used(), 0);
        assert_eq!(input.memory().used(), input_used);
    }
}

#[test]
fn retained_nested_allowances_use_remaining_ceilings_not_actual_counts() {
    let source = doubled();
    let input = Ctx::new();
    let translations = translations(&input, &source, 0.);
    let frames = frames(&input, &source, &translations);
    let ctx = Ctx::new();
    let out = run(&ctx, &source, &frames, LIMITS).unwrap();
    let Some(Outcome::Candidates(first)) = out.outcome(0) else {
        panic!("first frame")
    };
    let second_ceiling = SEARCH.groups - first.groups().group_count();
    let group_bytes = |count: usize| 64 * u64::try_from(count).unwrap() * (384 + 8) + 4096;
    let expected = group_bytes(SEARCH.groups) + group_bytes(second_ceiling);
    assert!(group_bytes(second_ceiling) >= qemicore_common::ctx::MemoryBudget::THRESHOLD);
    assert_eq!(ctx.memory().used(), expected);
    assert!(expected > group_bytes(out.group_count()));
    drop(out);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn defensive_debit_checks_every_nested_counter_without_wrapping() {
    let source = near_pair(false);
    let ctx = Ctx::new();
    let translations = translations(&ctx, &source, 0.04);
    let frames = frames(&ctx, &source, &translations);
    let out = run(&ctx, &source, &frames, LIMITS).unwrap();
    let Some(Outcome::Candidates(c)) = out.outcome(0) else {
        panic!("identity frame")
    };
    let original = exact(&out).search;
    for field in 0..9 {
        let mut remaining = original;
        match field {
            0 => remaining.rotations.vector_trials -= 1,
            1 => remaining.rotations.rotation_trials -= 1,
            2 => remaining.site_pairs -= 1,
            3 => remaining.image_trials -= 1,
            4 => remaining.bijection_trials -= 1,
            5 => remaining.extension_trials -= 1,
            6 => remaining.product_work -= 1,
            7 => remaining.actions -= 1,
            _ => remaining.groups -= 1,
        }
        assert_eq!(
            debit(&mut remaining, c.groups()).unwrap_err().code(),
            "UNSUPPORTED"
        );
    }
    let mut remaining = original;
    debit(&mut remaining, c.groups()).unwrap();
    assert_eq!(consumed(original, remaining), out.work());
    assert!(!positive(remaining));
    assert_eq!(remaining.actions, 0);
    assert_eq!(remaining.groups, 0);
    let max = action_groups::Limits {
        rotations: candidates::Limits {
            vector_trials: u64::MAX,
            rotation_trials: u64::MAX,
        },
        site_pairs: u64::MAX,
        image_trials: u64::MAX,
        bijection_trials: u64::MAX,
        actions: usize::MAX,
        extension_trials: u64::MAX,
        product_work: u64::MAX,
        groups: usize::MAX,
    };
    assert_eq!(consumed(max, max), action_groups::Work::default());
}

struct Cancel {
    ctx: Ctx,
    final_event: bool,
    seen: Arc<AtomicUsize>,
}
impl ProgressSink for Cancel {
    fn emit(&self, event: &Progress) {
        if !event.stage.ends_with("symmetry/primitive_searches") {
            return;
        }
        if event.iteration.is_some() {
            self.seen.fetch_add(1, Ordering::SeqCst);
        }
        if (self.final_event && event.fraction == Some(1.))
            || (!self.final_event && event.iteration == Some(1))
        {
            self.ctx.cancel_token().cancel();
        }
    }
}

#[test]
fn entry_intermediate_and_final_cancellation_drop_all_new_storage() {
    let source = doubled();
    let input = Ctx::new();
    let translations = translations(&input, &source, 0.);
    let frames = frames(&input, &source, &translations);
    let input_used = input.memory().used();
    for mode in 0..3 {
        let ctx = Ctx::new();
        let seen = Arc::new(AtomicUsize::new(0));
        let running = ctx.clone().with_progress(Arc::new(Cancel {
            ctx: ctx.clone(),
            final_event: mode == 2,
            seen: seen.clone(),
        }));
        if mode == 0 {
            ctx.cancel_token().cancel();
        }
        assert_eq!(
            run(
                &running,
                &source,
                &frames,
                Limits {
                    max_frames: 16_384,
                    ..LIMITS
                }
            )
            .unwrap_err()
            .code(),
            "CANCELLED"
        );
        assert_eq!(seen.load(Ordering::SeqCst), mode);
        assert_eq!(ctx.memory().used(), 0);
        assert_eq!(input.memory().used(), input_used);
    }
}

#[test]
fn all_outcomes_and_work_are_identical_across_thread_counts() {
    let mut sources = vec![
        (doubled(), 0.),
        (near_pair(false), 0.04),
        (near_pair(true), 0.04),
    ];
    for (hand, shear) in [(-1, -2), (1, 2)] {
        let sites = doubled()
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
                        -2. * f64::from(shear * hand) * s.fractional[0] - gauge,
                        1.,
                    ],
                }
            })
            .collect();
        sources.push((
            crystal(
                [
                    [2. * f64::from(hand), 2. * f64::from(shear), 0.],
                    [0., 1., 0.],
                    [0., 0., 3.],
                ],
                sites,
            ),
            0.,
        ));
    }
    for (source, displacement) in sources {
        let mut reference = None;
        for threads in [1, 2, 8] {
            let current = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| {
                    let ctx = Ctx::new();
                    let translations = translations(&ctx, &source, displacement);
                    let frames = frames(&ctx, &source, &translations);
                    family_snapshot(&run(&ctx, &source, &frames, LIMITS).unwrap())
                });
            if let Some(expected) = &reference {
                assert_eq!(expected, &current);
            } else {
                reference = Some(current);
            }
        }
    }
}
