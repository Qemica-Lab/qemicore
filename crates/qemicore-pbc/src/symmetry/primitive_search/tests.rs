use super::*;
use crate::{
    Lattice, Site,
    symmetry::{
        Operation, candidates,
        lifted::{self, SiteImage},
        translation_frame,
    },
};
use qemicore_common::{
    ctx::{Progress, ProgressSink},
    units::Length,
};
use std::sync::Arc;

const ID: [[i32; 3]; 3] = Operation::IDENTITY.rotation;
const LIMITS: action_groups::Limits = action_groups::Limits {
    rotations: candidates::Limits {
        vector_trials: 1_000_000,
        rotation_trials: 1_000_000,
    },
    site_pairs: 1_000_000,
    image_trials: 1_000_000,
    bijection_trials: 1_000_000,
    actions: 64,
    extension_trials: 1_000_000,
    product_work: 10_000_000,
    groups: 256,
};

fn settings() -> action_groups::Settings {
    action_groups::Settings {
        max_principal_strain: 0.,
        max_site_displacement: Length::bohr(0.),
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

fn identity_images(n: usize) -> Vec<SiteImage> {
    (0..n)
        .map(|target| SiteImage {
            target,
            shift: [0; 3],
        })
        .collect()
}

fn doubled(
    shear: i32,
    hand: i32,
    gauges: [[i32; 3]; 2],
    reverse: bool,
) -> (Crystal, Vec<SiteImage>) {
    let order = if reverse { [1, 0] } else { [0, 1] };
    let sites = order.map(|i| {
        let x = 0.125 + f64::from(u32::try_from(i).unwrap()) / 2.;
        let original = [f64::from(hand) * x, -2. * f64::from(hand * shear) * x, 0.];
        Site {
            z: 1,
            fractional: std::array::from_fn(|a| original[a] + f64::from(gauges[i][a])),
        }
    });
    let mut maps = Vec::new();
    for g in 0..2 {
        for &i in &order {
            let translated = i + g;
            let j = translated % 2;
            let carry = i32::try_from(translated / 2).unwrap();
            let original = [hand * carry, -2 * hand * shear * carry, 0];
            maps.push(SiteImage {
                target: order.iter().position(|&old| old == j).unwrap(),
                shift: std::array::from_fn(|a| original[a] + gauges[i][a] - gauges[j][a]),
            });
        }
    }
    (
        crystal(
            [
                [6. * f64::from(hand), 6. * f64::from(shear), 0.],
                [0., 3., 0.],
                [0., 0., 5.],
            ],
            sites.to_vec(),
        ),
        maps,
    )
}

type Snapshot = (
    Vec<([[i32; 3]; 3], Vec<SiteImage>)>,
    Vec<Vec<usize>>,
    action_groups::Work,
);
fn snapshot(groups: &action_groups::Groups<'_>) -> Snapshot {
    (
        (0..groups.action_count())
            .map(|i| {
                let a = groups.action(i).unwrap();
                (*a.rotation, a.images.to_vec())
            })
            .collect(),
        (0..groups.group_count())
            .map(|i| groups.group(i).unwrap().to_vec())
            .collect(),
        groups.work(),
    )
}

#[test]
fn identity_frame_preserves_ordinary_search_groups_work_and_source_identity() {
    let source = crystal(
        [[2., 0., 0.], [0., 3., 0.], [0., 0., 5.]],
        vec![Site {
            z: 1,
            fractional: [0.25, 0.125, 0.375],
        }],
    );
    let ctx = Ctx::new();
    let frame = translation_frame::run(&ctx, &source, &[ID], &identity_images(1), 3).unwrap();
    let ordinary = action_groups::run(&ctx, &source, settings(), LIMITS).unwrap();
    let out = run(&ctx, &source, &frame, settings(), LIMITS).unwrap();
    assert_eq!(snapshot(out.groups()), snapshot(&ordinary));
    assert_eq!(out.source_hash(), source.content_hash(&ctx).unwrap());
    assert_eq!(out.mapping(), &[0]);
    assert_eq!(out.primitive_images(), &[[0; 3]]);
}

#[test]
fn hidden_primitive_quarter_turn_and_its_nonmaximal_subgroup_are_retained() {
    let (source, maps) = doubled(0, 1, [[0; 3]; 2], false);
    let ctx = Ctx::new();
    let frame = translation_frame::run(&ctx, &source, &[ID; 2], &maps, 20).unwrap();
    let out = run(&ctx, &source, &frame, settings(), LIMITS).unwrap();
    let rotations = [
        ID,
        [[0, -1, 0], [1, 0, 0], [0, 0, 1]],
        [[-1, 0, 0], [0, -1, 0], [0, 0, 1]],
        [[0, 1, 0], [-1, 0, 0], [0, 0, 1]],
    ];
    let mut indices: Vec<_> = rotations
        .iter()
        .map(|r| {
            (0..out.groups().action_count())
                .find(|&i| out.groups().action(i).unwrap().rotation == r)
                .unwrap()
        })
        .collect();
    indices.sort_unstable();
    assert!((0..out.groups().group_count()).any(|g| out.groups().group(g).unwrap() == indices));
    let images = vec![
        SiteImage {
            target: 0,
            shift: [0; 3]
        };
        4
    ];
    assert!(lifted::run(&ctx, &rotations, &images, 1, 48).is_ok());
    assert_eq!(out.mapping(), &[0, 0]);
    assert_eq!(out.representatives(), &[0]);
    assert_eq!(out.multiplicity(), 2);
    assert_eq!(out.source_hash(), source.content_hash(&ctx).unwrap());
}

#[test]
fn shears_hands_gauges_order_and_threads_keep_actions_and_all_lineage() {
    for shear in [0, 5, -5] {
        for hand in [1, -1] {
            for reverse in [false, true] {
                let (source, maps) = doubled(shear, hand, [[2, -3, 1], [-1, 4, 0]], reverse);
                let frame_ctx = Ctx::new();
                let frame =
                    translation_frame::run(&frame_ctx, &source, &[ID; 2], &maps, 20).unwrap();
                let mut reference = None;
                for threads in [1, 2, 8] {
                    let pool = rayon::ThreadPoolBuilder::new()
                        .num_threads(threads)
                        .build()
                        .unwrap();
                    let ctx = Ctx::new();
                    let out = pool
                        .install(|| run(&ctx, &source, &frame, settings(), LIMITS))
                        .unwrap();
                    let q = [
                        [-hand * shear, -hand, 0],
                        [hand * (shear * shear + 1), hand * shear, 0],
                        [0, 0, 1],
                    ];
                    assert!(
                        (0..out.groups().action_count()).any(|i| *out
                            .groups()
                            .action(i)
                            .unwrap()
                            .rotation
                            == q)
                    );
                    assert_eq!(out.numerator(), frame.numerator());
                    assert_eq!(out.coordinate_transform(), frame.coordinate_transform());
                    assert_eq!(out.mapping(), frame.mapping());
                    assert_eq!(out.primitive_images(), frame.primitive_images());
                    assert_eq!(out.source_hash(), source.content_hash(&ctx).unwrap());
                    let actual = snapshot(out.groups());
                    if let Some(expected) = &reference {
                        assert_eq!(&actual, expected);
                    } else {
                        reference = Some(actual);
                    }
                }
            }
        }
    }
}

#[test]
fn non_dyadic_basis_and_rounded_representative_difference_keep_exact_image() {
    let base = 1.25_f64 + 2. * f64::EPSILON;
    assert_ne!((3. * (base + 0.5) - 3. * base).to_bits(), 1.5_f64.to_bits());
    let mut sites = Vec::new();
    for (z, offset) in [(1, 0.), (8, 0.5)] {
        for i in 0..3 {
            sites.push(Site {
                z,
                fractional: [base + offset + f64::from(i) / 3., 0., 0.],
            });
        }
    }
    let source = crystal([[9., 0., 0.], [0., 4., 0.], [0., 0., 5.]], sites);
    let mut maps = Vec::new();
    for g in 0..3 {
        for c in 0..2 {
            for i in 0..3 {
                maps.push(SiteImage {
                    target: 3 * c + (i + g) % 3,
                    shift: [i32::try_from((i + g) / 3).unwrap(), 0, 0],
                });
            }
        }
    }
    let ctx = Ctx::new();
    let frame = translation_frame::run(&ctx, &source, &[ID; 3], &maps, 117).unwrap();
    let out = run(&ctx, &source, &frame, settings(), LIMITS).unwrap();
    let inversion = [[-1, 0, 0], [0, -1, 0], [0, 0, -1]];
    let action = (0..out.groups().action_count())
        .map(|i| out.groups().action(i).unwrap())
        .find(|a| *a.rotation == inversion)
        .unwrap();
    assert_eq!(
        action.images,
        &[
            SiteImage {
                target: 0,
                shift: [0; 3]
            },
            SiteImage {
                target: 1,
                shift: [-3, 0, 0]
            }
        ]
    );
    assert_eq!(out.mapping(), &[0, 0, 0, 1, 1, 1]);
    assert_eq!(out.representatives(), &[0, 3]);
    // These are necessary representative bounds, not proof that all six
    // rounded observations possess a zero-displacement physical fit.
    assert_eq!(out.source_hash(), source.content_hash(&ctx).unwrap());
}

#[test]
fn aggregate_limits_are_not_reset_or_replaced_by_a_partial_group() {
    let (source, maps) = doubled(0, 1, [[0; 3]; 2], false);
    let ctx = Ctx::new();
    let frame = translation_frame::run(&ctx, &source, &[ID; 2], &maps, 20).unwrap();
    let out = run(&ctx, &source, &frame, settings(), LIMITS).unwrap();
    let w = out.groups().work();
    let exact = action_groups::Limits {
        rotations: candidates::Limits {
            vector_trials: w.vector_trials,
            rotation_trials: w.rotation_trials,
        },
        site_pairs: w.site_pairs,
        image_trials: w.image_trials,
        bijection_trials: w.bijection_trials,
        actions: out.groups().action_count(),
        extension_trials: w.extension_trials,
        product_work: w.product_work,
        groups: out.groups().group_count(),
    };
    assert_eq!(
        snapshot(
            run(&ctx, &source, &frame, settings(), exact)
                .unwrap()
                .groups()
        ),
        snapshot(out.groups())
    );
    let mut short = [exact; 9];
    short[0].rotations.vector_trials -= 1;
    short[1].rotations.rotation_trials -= 1;
    short[2].site_pairs -= 1;
    short[3].image_trials -= 1;
    short[4].bijection_trials -= 1;
    short[5].actions -= 1;
    short[6].extension_trials -= 1;
    short[7].product_work -= 1;
    short[8].groups -= 1;
    for limits in short {
        assert!(run(&ctx, &source, &frame, settings(), limits).is_err());
    }
}

struct CancelFinal(Ctx);
impl ProgressSink for CancelFinal {
    fn emit(&self, event: &Progress) {
        if event.stage.ends_with("symmetry/primitive_search") && event.iteration == Some(1) {
            self.0.cancel_token().cancel();
        }
    }
}

#[test]
fn large_source_hash_and_outer_peak_are_admitted_before_search() {
    let n = 8192;
    let source = crystal(
        [[2., 0., 0.], [0., 3., 0.], [0., 0., 5.]],
        vec![
            Site {
                z: 1,
                fractional: [0.; 3]
            };
            n
        ],
    );
    let frame_ctx = Ctx::new();
    let frame = translation_frame::run(
        &frame_ctx,
        &source,
        &[ID],
        &identity_images(n),
        u64::try_from(2 * n + 1).unwrap(),
    )
    .unwrap();
    let count = 2 * n + 1;
    let peak = u64::try_from(256 * count + 4096 + 128 * count + 4096 + 2048 * n + 4096).unwrap();
    let limits = action_groups::Limits {
        site_pairs: 1,
        actions: 1,
        groups: 1,
        ..LIMITS
    };
    for (bytes, expected) in [(peak, "UNSUPPORTED"), (peak - 1, "MEM_EXCEEDED")] {
        let ctx = Ctx::new().with_memory_limit(bytes);
        let error = run(&ctx, &source, &frame, settings(), limits).unwrap_err();
        assert_eq!(error.code(), expected);
        if bytes == peak {
            assert!(error.to_string().contains("aggregate site-pair ceiling"));
        }
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn retained_memory_exact_one_short_and_entry_final_cancellation_release_all() {
    let (source, maps) = doubled(0, 1, [[0; 3]; 2], false);
    let frame_ctx = Ctx::new();
    let frame = translation_frame::run(&frame_ctx, &source, &[ID; 2], &maps, 20).unwrap();
    let limits = action_groups::Limits {
        actions: 32_768,
        groups: 1024,
        ..LIMITS
    };
    let bytes = 64 * 32_768 * 3 + 4096 + 64 * 1024 * 392 + 4096;
    let ctx = Ctx::new().with_memory_limit(bytes);
    let out = run(&ctx, &source, &frame, settings(), limits).unwrap();
    assert_eq!(ctx.memory().used(), bytes);
    drop(out);
    assert_eq!(ctx.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert_eq!(
        run(&short, &source, &frame, settings(), limits)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);
    for at_entry in [false, true] {
        let ctx = Ctx::new().with_memory_limit(bytes);
        if at_entry {
            ctx.cancel_token().cancel();
        }
        let running = ctx
            .clone()
            .with_progress(Arc::new(CancelFinal(ctx.clone())));
        assert_eq!(
            run(&running, &source, &frame, settings(), limits)
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn incompatible_sources_and_nonbulk_inputs_are_refused_without_mutation() {
    let (source, maps) = doubled(0, 1, [[0; 3]; 2], false);
    let ctx = Ctx::new();
    let frame = translation_frame::run(&ctx, &source, &[ID; 2], &maps, 20).unwrap();
    let mut sites = source.sites().to_vec();
    sites[1].z = 8;
    let wrong = crystal(source.lattice().vectors_bohr(), sites);
    let small = crystal(source.lattice().vectors_bohr(), vec![source.sites()[0]]);
    let slab = Crystal::new(
        &ctx,
        Lattice::new(source.lattice().vectors_bohr().map(|r| r.map(Length::bohr))).unwrap(),
        [true, true, false],
        source.sites().to_vec(),
    )
    .unwrap();
    for c in [&wrong, &small, &slab] {
        let hash = c.content_hash(&ctx).unwrap();
        assert!(run(&ctx, c, &frame, settings(), LIMITS).is_err());
        assert_eq!(c.content_hash(&ctx).unwrap(), hash);
    }
    assert_eq!(ctx.memory().used(), 0);
}
