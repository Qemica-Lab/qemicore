use super::*;
use crate::{
    Lattice, Site,
    symmetry::{Operation, lifted::SiteImage, translation_frame},
};
use qemicore_common::{
    ctx::{Progress, ProgressSink},
    units::Length,
};
use std::sync::Arc;

const ID: [[i32; 3]; 3] = Operation::IDENTITY.rotation;
const LIMITS: Limits = Limits {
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
fn actions(groups: &action_groups::Groups<'_>) -> Vec<Vec<SiteImage>> {
    (0..groups.action_count())
        .map(|i| {
            let a = groups.action(i).unwrap();
            assert_eq!(*a.rotation, ID);
            a.images.to_vec()
        })
        .collect()
}
fn members(groups: &action_groups::Groups<'_>) -> Vec<Vec<usize>> {
    (0..groups.group_count())
        .map(|g| groups.group(g).unwrap().to_vec())
        .collect()
}

#[test]
fn cyclic_and_product_translation_groups_include_every_nonmaximal_subgroup() {
    for (nx, ny, expected_orders) in [(4, 1, vec![1, 2, 4]), (2, 2, vec![1, 2, 2, 2, 4])] {
        let source = grid(nx, ny);
        let ctx = Ctx::new();
        let out = run(&ctx, &source, settings(), LIMITS).unwrap();
        assert_eq!(out.groups().action_count(), 4);
        let mut orders: Vec<_> = members(out.groups()).iter().map(Vec::len).collect();
        orders.sort_unstable();
        assert_eq!(orders, expected_orders);
        let maps: Vec<_> = actions(out.groups()).into_iter().flatten().collect();
        let frame = translation_frame::run(&ctx, &source, &[ID; 4], &maps, 272).unwrap();
        assert_eq!(frame.multiplicity(), 4);
        assert_eq!(frame.representatives(), &[0, 4]);
        assert_eq!(frame.mapping(), &[0, 0, 0, 0, 1, 1, 1, 1]);
        assert_eq!(out.groups().work().vector_trials, 0);
        assert_eq!(out.groups().work().rotation_trials, 0);
        assert_eq!(out.groups().work().site_pairs, 512);
        assert_eq!(out.source_hash(), source.content_hash(&ctx).unwrap());
    }
}

#[test]
fn elongated_supercell_is_not_rejected_by_an_unused_rotation_box() {
    let source = crystal(
        [[2., 0., 0.], [0., 4096., 0.], [0., 0., 8192.]],
        half().sites().to_vec(),
    );
    let ctx = Ctx::new();
    let error = action_groups::run(&ctx, &source, settings(), LIMITS.search()).unwrap_err();
    assert!(error.to_string().contains("1024 coefficient domain"));
    let out = run(&ctx, &source, settings(), LIMITS).unwrap();
    assert_eq!(
        (out.groups().action_count(), out.groups().group_count()),
        (2, 2)
    );
    assert_eq!(out.groups().work().vector_trials, 0);
    assert_eq!(out.groups().work().rotation_trials, 0);
    assert_eq!(out.source_hash(), source.content_hash(&ctx).unwrap());
}

fn changed(source: &Crystal, shear: i32, hand: i32) -> (Crystal, Vec<usize>, Vec<[i32; 3]>) {
    let n = source.sites().len();
    let order: Vec<_> = (0..n).rev().collect();
    let gauges: Vec<_> = (0..n)
        .map(|i| {
            [
                i32::try_from(i).unwrap() - 3,
                2 - i32::try_from(i).unwrap(),
                1,
            ]
        })
        .collect();
    let sites = order
        .iter()
        .map(|&i| {
            let site = source.sites()[i];
            let f = [
                f64::from(hand) * site.fractional[0],
                site.fractional[1] - 2. * f64::from(shear * hand) * site.fractional[0],
                site.fractional[2],
            ];
            Site {
                z: site.z,
                fractional: std::array::from_fn(|a| f[a] + f64::from(gauges[i][a])),
            }
        })
        .collect();
    (
        crystal(
            [
                [2. * f64::from(hand), 6. * f64::from(shear), 0.],
                [0., 3., 0.],
                [0., 0., 5.],
            ],
            sites,
        ),
        order,
        gauges,
    )
}

fn transported(
    maps: &[Vec<SiteImage>],
    order: &[usize],
    gauges: &[[i32; 3]],
    shear: i32,
    hand: i32,
) -> Vec<Vec<SiteImage>> {
    let transform = |s: [i32; 3]| [hand * s[0], s[1] - 2 * shear * hand * s[0], s[2]];
    let mut expected: Vec<Vec<SiteImage>> = maps
        .iter()
        .map(|map| {
            let shift = |i: usize| {
                let s = transform(map[i].shift);
                std::array::from_fn::<_, 3, _>(|a| s[a] + gauges[i][a] - gauges[map[i].target][a])
            };
            let base = shift(order[0]);
            order
                .iter()
                .map(|&i| SiteImage {
                    target: order.iter().position(|&v| v == map[i].target).unwrap(),
                    shift: std::array::from_fn(|a| shift(i)[a] - base[a]),
                })
                .collect()
        })
        .collect();
    expected.sort_unstable_by(|a, b| {
        a.iter()
            .map(|s| (s.target, s.shift))
            .cmp(b.iter().map(|s| (s.target, s.shift)))
    });
    expected
}

#[test]
fn source_gauges_order_species_shears_hands_and_threads_keep_exact_actions() {
    let original = grid(2, 2);
    let ctx = Ctx::new();
    let original_out = run(&ctx, &original, settings(), LIMITS).unwrap();
    let maps = actions(original_out.groups());
    for shear in [-3, 0, 3] {
        for hand in [-1, 1] {
            let (source, order, gauges) = changed(&original, shear, hand);
            let expected = transported(&maps, &order, &gauges, shear, hand);
            let mut reference = None;
            for threads in [1, 2, 8] {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap();
                let ctx = Ctx::new();
                let out = pool
                    .install(|| run(&ctx, &source, settings(), LIMITS))
                    .unwrap();
                assert_eq!(actions(out.groups()), expected);
                assert_eq!(out.groups().group_count(), 5);
                assert_eq!(out.source_hash(), source.content_hash(&ctx).unwrap());
                let actual = (
                    actions(out.groups()),
                    members(out.groups()),
                    out.groups().work(),
                );
                if let Some(expected) = &reference {
                    assert_eq!(&actual, expected);
                } else {
                    reference = Some(actual);
                }
            }
        }
    }
}

#[test]
fn ambiguous_images_and_nonfaithful_candidate_groups_are_not_silently_collapsed() {
    let source = half();
    let ctx = Ctx::new();
    let out = run(
        &ctx,
        &source,
        action_groups::Settings {
            max_site_displacement: Length::bohr(0.25),
            ..settings()
        },
        LIMITS,
    )
    .unwrap();
    let all = actions(out.groups());
    assert_eq!(all.len(), 6);
    assert_eq!(out.groups().group_count(), 4);
    for lift in [0, 1, 2] {
        assert!(all.contains(&vec![
            SiteImage {
                target: 1,
                shift: [0; 3]
            },
            SiteImage {
                target: 0,
                shift: [lift, 0, 0]
            }
        ]));
    }
    let duplicate = [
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
            shift: [0; 3],
        },
    ];
    assert!(translation_frame::run(&ctx, &source, &[ID; 2], &duplicate, 20).is_err());
    // Search retains this algebraic branch; it never interprets a subsequent
    // undifferentiated frame/fitter error as an infeasibility certificate.
    assert_eq!(out.source_hash(), source.content_hash(&ctx).unwrap());
}

#[test]
fn every_aggregate_work_and_output_ceiling_is_exact_and_one_short_refuses() {
    let source = grid(2, 2);
    let ctx = Ctx::new();
    let out = run(&ctx, &source, settings(), LIMITS).unwrap();
    let w = out.groups().work();
    let exact = Limits {
        site_pairs: w.site_pairs,
        image_trials: w.image_trials,
        bijection_trials: w.bijection_trials,
        actions: out.groups().action_count(),
        extension_trials: w.extension_trials,
        product_work: w.product_work,
        groups: out.groups().group_count(),
    };
    let actual = run(&ctx, &source, settings(), exact).unwrap();
    assert_eq!(actions(actual.groups()), actions(out.groups()));
    assert_eq!(members(actual.groups()), members(out.groups()));
    assert_eq!(actual.groups().work(), w);
    let mut short = [exact; 7];
    short[0].site_pairs -= 1;
    short[1].image_trials -= 1;
    short[2].bijection_trials -= 1;
    short[3].actions -= 1;
    short[4].extension_trials -= 1;
    short[5].product_work -= 1;
    short[6].groups -= 1;
    for limits in short {
        assert!(run(&ctx, &source, settings(), limits).is_err());
    }
}

struct CancelFinal(Ctx);
impl ProgressSink for CancelFinal {
    fn emit(&self, event: &Progress) {
        if event.stage.ends_with("symmetry/translation_search") && event.iteration == Some(1) {
            self.0.cancel_token().cancel();
        }
    }
}
#[test]
fn exact_retained_memory_one_short_and_entry_final_cancellation_release_all() {
    let source = half();
    let limits = Limits {
        actions: 32_768,
        groups: 1024,
        ..LIMITS
    };
    let bytes = 64 * 32_768 * 4 + 4096 + 64 * 1024 * 392 + 4096;
    let ctx = Ctx::new().with_memory_limit(bytes);
    let out = run(&ctx, &source, settings(), limits).unwrap();
    assert_eq!(ctx.memory().used(), bytes);
    drop(out);
    assert_eq!(ctx.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert_eq!(
        run(&short, &source, settings(), limits).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);
    for entry in [false, true] {
        let ctx = Ctx::new().with_memory_limit(bytes);
        if entry {
            ctx.cancel_token().cancel();
        }
        let running = ctx
            .clone()
            .with_progress(Arc::new(CancelFinal(ctx.clone())));
        assert_eq!(
            run(&running, &source, settings(), limits)
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn original_source_hash_admission_is_not_omitted() {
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
    let peak = u64::try_from(2048 * n + 4096).unwrap();
    let limits = Limits {
        site_pairs: 1,
        actions: 1,
        groups: 1,
        ..LIMITS
    };
    for (bytes, code) in [(peak, "UNSUPPORTED"), (peak - 1, "MEM_EXCEEDED")] {
        let ctx = Ctx::new().with_memory_limit(bytes);
        let error = run(&ctx, &source, settings(), limits).unwrap_err();
        assert_eq!(error.code(), code);
        if bytes == peak {
            assert!(error.to_string().contains("aggregate site-pair ceiling"));
        }
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn invalid_controls_and_nonbulk_sources_refuse_without_partial_results() {
    let source = half();
    let ctx = Ctx::new();
    let mut zero = [LIMITS; 7];
    zero[0].site_pairs = 0;
    zero[1].image_trials = 0;
    zero[2].bijection_trials = 0;
    zero[3].actions = 0;
    zero[4].extension_trials = 0;
    zero[5].product_work = 0;
    zero[6].groups = 0;
    for limits in zero {
        assert!(run(&ctx, &source, settings(), limits).is_err());
    }
    for strain in [-0.1, 0.25_f64.next_up(), f64::NAN, f64::INFINITY] {
        assert!(
            run(
                &ctx,
                &source,
                action_groups::Settings {
                    max_principal_strain: strain,
                    ..settings()
                },
                LIMITS
            )
            .is_err()
        );
    }
    let slab = Crystal::new(
        &ctx,
        Lattice::new(source.lattice().vectors_bohr().map(|r| r.map(Length::bohr))).unwrap(),
        [true, true, false],
        source.sites().to_vec(),
    )
    .unwrap();
    assert!(run(&ctx, &slab, settings(), LIMITS).is_err());
    assert_eq!(ctx.memory().used(), 0);
}
