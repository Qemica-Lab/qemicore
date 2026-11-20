use super::*;
use crate::{
    Lattice, Site,
    symmetry::{Operation, lifted},
};
use qemicore_common::ctx::{Progress, ProgressSink};
use std::{collections::BTreeSet, sync::Arc};
mod geometry;
mod noncommuting;

const LIMITS: Limits = Limits {
    rotations: candidates::Limits {
        vector_trials: 100_000,
        rotation_trials: 100_000,
    },
    site_pairs: 1_000_000,
    image_trials: 1_000_000,
    bijection_trials: 1_000_000,
    actions: 64,
    extension_trials: 1_000_000,
    product_work: 10_000_000,
    groups: 32,
};

fn settings() -> Settings {
    Settings {
        max_principal_strain: 0.,
        max_site_displacement: Length::bohr(0.),
    }
}

fn orthorhombic() -> Crystal {
    Crystal::new(
        &Ctx::new(),
        Lattice::new([[2., 0., 0.], [0., 3., 0.], [0., 0., 5.]].map(|v| v.map(Length::bohr)))
            .unwrap(),
        [true; 3],
        vec![Site {
            z: 1,
            fractional: [0.25, 0.125, 0.375],
        }],
    )
    .unwrap()
}

fn image(target: usize, x: i32) -> SiteImage {
    SiteImage {
        target,
        shift: [x, 0, 0],
    }
}

#[test]
fn complete_bijections_preserve_images_and_count_rejected_tail_edges() {
    let ctx = Ctx::new();
    let storage = [
        vec![image(0, 0)],
        vec![image(1, 0), image(1, 1), image(2, 0)],
        vec![image(1, 0), image(2, 0), image(2, -1)],
    ];
    let rows: Vec<_> = storage.iter().map(Vec::as_slice).collect();
    let mut actual = Vec::new();
    let mut work = Work::default();
    assignments::enumerate(
        &ctx,
        Operation::IDENTITY.rotation,
        &rows,
        LIMITS,
        &mut work,
        &mut actual,
    )
    .unwrap();
    let mut expected = BTreeSet::new();
    for &a in &storage[0] {
        for &b in &storage[1] {
            for &c in &storage[2] {
                if a.target != b.target && a.target != c.target && b.target != c.target {
                    expected.insert(vec![
                        (a.target, a.shift),
                        (b.target, b.shift),
                        (c.target, c.shift),
                    ]);
                }
            }
        }
    }
    let observed: BTreeSet<_> = actual
        .iter()
        .map(|a| {
            a.images
                .iter()
                .map(|i| (i.target, i.shift))
                .collect::<Vec<_>>()
        })
        .collect();
    assert_eq!(observed, expected);
    assert_eq!((actual.len(), work.bijection_trials), (5, 13));
    for (trials, cap, succeeds) in [(13, 5, true), (12, 5, false), (13, 4, false)] {
        let mut actions = Vec::new();
        let mut work = Work::default();
        assert_eq!(
            assignments::enumerate(
                &ctx,
                Operation::IDENTITY.rotation,
                &rows,
                Limits {
                    bijection_trials: trials,
                    actions: cap,
                    ..LIMITS
                },
                &mut work,
                &mut actions
            )
            .is_ok(),
            succeeds
        );
    }
}

#[test]
fn nonempty_rows_can_have_no_complete_assignment() {
    let storage = [
        vec![image(0, 0)],
        vec![image(3, 0)],
        vec![image(3, 0)],
        vec![image(1, 0), image(2, 0)],
    ];
    let rows: Vec<_> = storage.iter().map(Vec::as_slice).collect();
    let mut actual = Vec::new();
    let mut work = Work::default();
    assignments::enumerate(
        &Ctx::new(),
        Operation::IDENTITY.rotation,
        &rows,
        LIMITS,
        &mut work,
        &mut actual,
    )
    .unwrap();
    assert!(actual.is_empty());
    assert_eq!(work.bijection_trials, 3);
}

fn ambiguous_actions() -> Vec<Action> {
    let mut actions = Vec::new();
    for r in [-1, 1] {
        for p in [0, 1] {
            for k in -2..=2 {
                actions.push(Action {
                    rotation: [[r, 0, 0], [0, 1, 0], [0, 0, 1]],
                    images: vec![image(p, 0), image(1 - p, k)],
                });
            }
        }
    }
    actions.sort_unstable_by(Action::compare);
    actions
}

fn small_product(a: &Action, b: &Action) -> (i32, usize, i32) {
    (
        a.rotation[0][0] * b.rotation[0][0],
        a.images[0].target ^ b.images[0].target,
        if b.images[0].target == 0 {
            a.images[1].shift[0]
        } else {
            -a.images[1].shift[0]
        } + a.rotation[0][0] * b.images[1].shift[0],
    )
}

fn small_key(a: &Action) -> (i32, usize, i32) {
    (a.rotation[0][0], a.images[0].target, a.images[1].shift[0])
}

fn brute_groups(actions: &[Action]) -> Vec<Vec<usize>> {
    let identity = actions
        .iter()
        .position(|a| small_key(a) == (1, 0, 0))
        .unwrap();
    let involutions: Vec<_> = actions
        .iter()
        .enumerate()
        .filter_map(|(i, a)| (i != identity && small_product(a, a) == (1, 0, 0)).then_some(i))
        .collect();
    assert_eq!(involutions.len(), 11);
    let mut groups = Vec::new();
    for mask in 0..(1_usize << involutions.len()) {
        let mut members = vec![identity];
        members.extend(
            involutions
                .iter()
                .enumerate()
                .filter_map(|(bit, &i)| (mask & (1 << bit) != 0).then_some(i)),
        );
        if members.iter().all(|&i| {
            members.iter().all(|&j| {
                members
                    .iter()
                    .any(|&k| small_key(&actions[k]) == small_product(&actions[i], &actions[j]))
            })
        }) {
            members.sort_unstable();
            groups.push(members);
        }
    }
    groups.sort_unstable();
    groups
}

#[test]
fn closed_groups_match_exhaustive_subsets_and_preserve_conflicting_alternatives() {
    let ctx = Ctx::new();
    let actions = ambiguous_actions();
    let expected = brute_groups(&actions);
    let mut work = Work::default();
    let groups = closure::enumerate(&ctx, &actions, 0, LIMITS, &mut work).unwrap();
    assert_eq!(groups, expected);
    assert_eq!(groups.len(), 17);
    for (order, count) in [(1, 1), (2, 11), (4, 5)] {
        assert_eq!(groups.iter().filter(|g| g.len() == order).count(), count);
    }
    assert_eq!(work.extension_trials, 20 * 17);
    for group in &groups {
        let rotations: Vec<_> = group.iter().map(|&i| actions[i].rotation).collect();
        let images: Vec<_> = group
            .iter()
            .flat_map(|&i| actions[i].images.iter().copied())
            .collect();
        lifted::run(&ctx, &rotations, &images, 2, 10_000).unwrap();
    }
    let exact = Limits {
        groups: 17,
        extension_trials: work.extension_trials,
        product_work: work.product_work,
        ..LIMITS
    };
    assert_eq!(
        closure::enumerate(&ctx, &actions, 0, exact, &mut Work::default()).unwrap(),
        groups
    );
    for short in [
        Limits {
            groups: 16,
            ..exact
        },
        Limits {
            extension_trials: exact.extension_trials - 1,
            ..exact
        },
        Limits {
            product_work: exact.product_work - 1,
            ..exact
        },
    ] {
        assert!(closure::enumerate(&ctx, &actions, 0, short, &mut Work::default()).is_err());
    }
}

#[test]
fn orthorhombic_api_contains_all_sixteen_sign_subgroups_without_geometry_changes() {
    let ctx = Ctx::new();
    let c = orthorhombic();
    let before = c.content_hash(&ctx).unwrap();
    let out = run(&ctx, &c, settings(), LIMITS).unwrap();
    assert_eq!(
        (out.anchor(), out.action_count(), out.group_count()),
        (0, 8, 16)
    );
    // C2^3 has one trivial group, seven lines, seven planes and the full group.
    for (order, count) in [(1, 1), (2, 7), (4, 7), (8, 1)] {
        assert_eq!(
            (0..out.group_count())
                .filter(|&g| out.group(g).unwrap().len() == order)
                .count(),
            count
        );
    }
    for i in 0..out.action_count() {
        let a = out.action(i).unwrap();
        assert_eq!(a.images, &[image(0, 0)]);
        assert!(a.rotation.iter().enumerate().all(|(i, row)| {
            row.iter()
                .enumerate()
                .all(|(j, &v)| if i == j { v.abs() == 1 } else { v == 0 })
        }));
    }
    assert!(out.action(8).is_none());
    assert!(out.group(16).is_none());
    assert_eq!(out.settings().max_site_displacement.as_bohr().to_bits(), 0);
    assert_eq!(c.content_hash(&ctx).unwrap(), before);
}

#[test]
fn public_work_limits_are_aggregate_exact_and_one_short() {
    let ctx = Ctx::new();
    let c = orthorhombic();
    let out = run(&ctx, &c, settings(), LIMITS).unwrap();
    let w = out.work();
    let exact = Limits {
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
    };
    assert_eq!(run(&ctx, &c, settings(), exact).unwrap().work(), w);
    assert_eq!(
        (w.site_pairs, w.image_trials, w.bijection_trials),
        (16, 8, 8)
    );
    for short in [
        Limits {
            rotations: candidates::Limits {
                vector_trials: w.vector_trials - 1,
                ..exact.rotations
            },
            ..exact
        },
        Limits {
            rotations: candidates::Limits {
                rotation_trials: w.rotation_trials - 1,
                ..exact.rotations
            },
            ..exact
        },
        Limits {
            site_pairs: w.site_pairs - 1,
            ..exact
        },
        Limits {
            image_trials: w.image_trials - 1,
            ..exact
        },
        Limits {
            bijection_trials: w.bijection_trials - 1,
            ..exact
        },
        Limits {
            actions: exact.actions - 1,
            ..exact
        },
        Limits {
            extension_trials: w.extension_trials - 1,
            ..exact
        },
        Limits {
            product_work: w.product_work - 1,
            ..exact
        },
        Limits {
            groups: exact.groups - 1,
            ..exact
        },
    ] {
        assert!(run(&ctx, &c, settings(), short).is_err());
    }
    assert_eq!(ctx.memory().used(), 0);
}

struct CancelStage {
    ctx: Ctx,
    iteration: u64,
}
impl ProgressSink for CancelStage {
    fn emit(&self, event: &Progress) {
        if event.stage.ends_with("symmetry/action_groups")
            && event.iteration == Some(self.iteration)
        {
            self.ctx.cancel_token().cancel();
        }
    }
}

#[test]
fn retained_memory_exact_and_one_short_and_final_cancellation_release_all() {
    assert!(size_of::<Action>() <= 128);
    assert!(size_of::<SiteImage>() <= 64);
    let c = orthorhombic();
    let limits = Limits {
        actions: 32_768,
        groups: 1024,
        ..LIMITS
    };
    let bytes = 64 * 32_768 * 3 + 4096 + 64 * 1024 * 392 + 4096;
    let ctx = Ctx::new().with_memory_limit(bytes);
    let out = run(&ctx, &c, settings(), limits).unwrap();
    assert_eq!(ctx.memory().used(), bytes);
    drop(out);
    assert_eq!(ctx.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert_eq!(
        run(&short, &c, settings(), limits).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);
    for iteration in [1, 2] {
        let ctx = Ctx::new().with_memory_limit(bytes);
        let running = ctx.clone().with_progress(Arc::new(CancelStage {
            ctx: ctx.clone(),
            iteration,
        }));
        assert_eq!(
            run(&running, &c, settings(), limits).unwrap_err().code(),
            "CANCELLED"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn invalid_bounds_ceilings_and_storage_overflow_refuse_without_output() {
    let ctx = Ctx::new();
    let c = orthorhombic();
    for s in [-0.1, 0.25_f64.next_up(), f64::NAN, f64::INFINITY] {
        assert_eq!(
            run(
                &ctx,
                &c,
                Settings {
                    max_principal_strain: s,
                    ..settings()
                },
                LIMITS
            )
            .unwrap_err()
            .code(),
            "INVALID_INPUT"
        );
    }
    for d in [-1., f64::NAN, f64::INFINITY] {
        assert_eq!(
            run(
                &ctx,
                &c,
                Settings {
                    max_site_displacement: Length::bohr(d),
                    ..settings()
                },
                LIMITS
            )
            .unwrap_err()
            .code(),
            "INVALID_INPUT"
        );
    }
    assert!(
        run(
            &ctx,
            &c,
            settings(),
            Limits {
                groups: 0,
                ..LIMITS
            }
        )
        .is_err()
    );
    assert!(
        run(
            &ctx,
            &c,
            settings(),
            Limits {
                actions: usize::MAX,
                ..LIMITS
            }
        )
        .is_err()
    );
    assert!(size_add(usize::MAX, 1).is_err());
    assert!(size_mul(usize::MAX, 2).is_err());
    let mut counter = u64::MAX;
    assert!(charge(&mut counter, 1, u64::MAX, "overflow").is_err());
    assert_eq!(counter, u64::MAX);
    ctx.cancel_token().cancel();
    assert_eq!(
        run(&ctx, &c, settings(), LIMITS).unwrap_err().code(),
        "CANCELLED"
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn action_and_group_order_and_work_are_identical_across_threads() {
    let c = orthorhombic();
    let mut reference = None;
    for threads in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let actual = pool.install(|| {
            let ctx = Ctx::new();
            let out = run(&ctx, &c, settings(), LIMITS).unwrap();
            (
                format!("{:?}", out.actions),
                out.members.clone(),
                out.work(),
            )
        });
        if let Some(expected) = &reference {
            assert_eq!(&actual, expected);
        }
        reference = Some(actual);
    }
}
