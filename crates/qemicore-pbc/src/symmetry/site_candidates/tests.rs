use super::*;
use crate::{Lattice, Site, symmetry::Operation};
use qemicore_common::ctx::{MemoryBudget, Progress, ProgressSink};
use std::sync::Arc;
mod screws;

const LIMITS: Limits = Limits {
    site_pairs: 1_000_000,
    image_trials: 1_000_000,
};

fn crystal(sites: Vec<Site>, periodic: [bool; 3]) -> Crystal {
    let basis = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]].map(|v| v.map(Length::bohr));
    Crystal::new(&Ctx::new(), Lattice::new(basis).unwrap(), periodic, sites).unwrap()
}

fn settings() -> Settings {
    Settings {
        rotation: [[-1, 0, 0], [0, -1, 0], [0, 0, -1]],
        anchor: [0, 0],
        max_principal_strain: 0.,
        max_site_displacement: Length::bohr(0.),
    }
}

fn inversion(offset: f64) -> Crystal {
    crystal(
        vec![
            Site {
                z: 1,
                fractional: [offset, 0., 0.],
            },
            Site {
                z: 1,
                fractional: [offset + 0.25, 0., 0.],
            },
            Site {
                z: 1,
                fractional: [offset - 0.25, 0., 0.],
            },
            Site {
                z: 2,
                fractional: [offset + 0.5, 0., 0.],
            },
        ],
        [true; 3],
    )
}

#[test]
fn exact_species_images_anchor_and_original_geometry_are_preserved() {
    let ctx = Ctx::new();
    let c = inversion(0.);
    let before = c.content_hash(&ctx).unwrap();
    let out = run(&ctx, &c, settings(), LIMITS).unwrap();
    for (i, (target, shift)) in [(0, [0; 3]), (2, [0; 3]), (1, [0; 3]), (3, [-1, 0, 0])]
        .into_iter()
        .enumerate()
    {
        assert_eq!(out.site_images(i).unwrap(), &[SiteImage { target, shift }]);
    }
    assert_eq!(out.site_pairs(), 32);
    assert_eq!(out.image_trials(), 4);
    assert_eq!(out.radius_upper_bohr().to_bits(), 0);
    assert_eq!(out.settings().anchor, [0, 0]);
    assert!(out.site_images(4).is_none());
    assert!(out.site_images(usize::MAX).is_none());
    assert_eq!(c.content_hash(&ctx).unwrap(), before);
}

#[test]
fn face_rounding_and_large_integer_gauges_do_not_erase_valid_edges() {
    let ctx = Ctx::new();
    let epsilon = 2.0_f64.powi(-54);
    assert_eq!(
        Lattice::wrap([-epsilon, 0., 0.], [true; 3]).unwrap()[0].to_bits(),
        0
    );
    let c = crystal(
        vec![
            Site {
                z: 2,
                fractional: [0.; 3],
            },
            Site {
                z: 1,
                fractional: [-epsilon, 0., 0.],
            },
            Site {
                z: 1,
                fractional: [epsilon, 0., 0.],
            },
        ],
        [true; 3],
    );
    let out = run(&ctx, &c, settings(), LIMITS).unwrap();
    assert!(out.site_images(1).unwrap().contains(&SiteImage {
        target: 2,
        shift: [0; 3]
    }));
    assert!(out.site_images(2).unwrap().contains(&SiteImage {
        target: 1,
        shift: [0; 3]
    }));
    let large = inversion(2.0_f64.powi(40));
    let out = run(&ctx, &large, settings(), LIMITS).unwrap();
    assert_eq!(
        out.site_images(1).unwrap(),
        &[SiteImage {
            target: 2,
            shift: [0; 3]
        }]
    );
    assert_eq!(
        out.site_images(3).unwrap(),
        &[SiteImage {
            target: 3,
            shift: [-1, 0, 0]
        }]
    );
}

#[test]
fn independent_site_gauges_and_reordering_transport_original_image_lifts() {
    let ctx = Ctx::new();
    let original = inversion(0.);
    let gauge = [[2, -3, 4], [-7, 5, -6], [11, 3, -4], [1, -2, 9]];
    let order = [2, 0, 3, 1];
    let inverse: [usize; 4] = std::array::from_fn(|i| order.iter().position(|&j| i == j).unwrap());
    let sites = order
        .into_iter()
        .map(|i| Site {
            z: original.sites()[i].z,
            fractional: std::array::from_fn(|axis| {
                original.sites()[i].fractional[axis] + f64::from(gauge[i][axis])
            }),
        })
        .collect();
    let shifted = crystal(sites, [true; 3]);
    let s = Settings {
        anchor: [inverse[0]; 2],
        ..settings()
    };
    let out = run(&ctx, &shifted, s, LIMITS).unwrap();
    let old_target = [0, 2, 1, 3];
    for (i, j) in old_target.into_iter().enumerate() {
        let old_shift = if i == 3 { [-1, 0, 0] } else { [0; 3] };
        // R=-I and a=b=0: n' = n + 2*q_a - q_i - q_j.
        let shift =
            std::array::from_fn(|a| old_shift[a] + 2 * gauge[0][a] - gauge[i][a] - gauge[j][a]);
        assert_eq!(
            out.site_images(inverse[i]).unwrap(),
            &[SiteImage {
                target: inverse[j],
                shift
            }]
        );
    }
    assert_eq!((out.site_pairs(), out.image_trials()), (32, 4));
}

#[test]
fn all_ambiguous_targets_and_multiple_images_are_retained_in_order() {
    let ctx = Ctx::new();
    let c = crystal(
        vec![
            Site {
                z: 2,
                fractional: [0.; 3],
            },
            Site {
                z: 1,
                fractional: [0.25, 0., 0.],
            },
            Site {
                z: 1,
                fractional: [0.25, 0., 0.],
            },
        ],
        [true; 3],
    );
    let s = Settings {
        rotation: Operation::IDENTITY.rotation,
        max_site_displacement: Length::bohr(0.3125),
        ..settings()
    };
    let out = run(&ctx, &c, s, LIMITS).unwrap();
    assert_eq!(
        out.site_images(0).unwrap(),
        &[SiteImage {
            target: 0,
            shift: [0; 3]
        }]
    );
    for i in [1, 2] {
        let row = out.site_images(i).unwrap();
        assert_eq!(row.len(), 14); // two targets times origin and six unit images
        for target in [1, 2] {
            for shift in [
                [0; 3],
                [-1, 0, 0],
                [1, 0, 0],
                [0, -1, 0],
                [0, 1, 0],
                [0, 0, -1],
                [0, 0, 1],
            ] {
                assert!(row.contains(&SiteImage { target, shift }));
            }
        }
        assert!(
            row.windows(2)
                .all(|w| (w[0].target, w[0].shift) < (w[1].target, w[1].shift))
        );
    }
    // Necessary edges do not establish a finite group or common fitted metric.
    let shear = Settings {
        rotation: [[1, 1, 0], [0, 1, 0], [0, 0, 1]],
        ..s
    };
    assert!(run(&ctx, &c, shear, LIMITS).is_ok());
}

#[test]
fn empty_rows_are_not_replaced_by_identity_or_greedy_matches() {
    let ctx = Ctx::new();
    let c = crystal(
        vec![
            Site {
                z: 2,
                fractional: [0.; 3],
            },
            Site {
                z: 1,
                fractional: [0.2, 0., 0.],
            },
            Site {
                z: 1,
                fractional: [0.35, 0., 0.],
            },
        ],
        [true; 3],
    );
    let out = run(&ctx, &c, settings(), LIMITS).unwrap();
    assert!(out.site_images(1).unwrap().is_empty());
    assert!(out.site_images(2).unwrap().is_empty());
    assert_eq!(out.image_trials(), 1);
}

#[test]
fn nonperiodic_axes_never_gain_image_shifts_or_mixed_rotation_blocks() {
    let ctx = Ctx::new();
    let sites = vec![
        Site {
            z: 2,
            fractional: [0.; 3],
        },
        Site {
            z: 1,
            fractional: [0., 0.49, 0.],
        },
        Site {
            z: 1,
            fractional: [0., -0.49, 0.],
        },
    ];
    let full = crystal(sites.clone(), [true; 3]);
    let partial = crystal(sites, [true, false, false]);
    let s = Settings {
        rotation: Operation::IDENTITY.rotation,
        max_site_displacement: Length::bohr(0.01),
        ..settings()
    };
    assert!(
        run(&ctx, &full, s, LIMITS)
            .unwrap()
            .site_images(1)
            .unwrap()
            .contains(&SiteImage {
                target: 2,
                shift: [0, 1, 0]
            })
    );
    assert_eq!(
        run(&ctx, &partial, s, LIMITS)
            .unwrap()
            .site_images(1)
            .unwrap(),
        &[SiteImage {
            target: 1,
            shift: [0; 3]
        }]
    );
    let mixed = Settings {
        rotation: [[0, 1, 0], [1, 0, 0], [0, 0, 1]],
        ..s
    };
    assert_eq!(
        run(&ctx, &partial, mixed, LIMITS).unwrap_err().code(),
        "INVALID_INPUT"
    );
}

#[test]
fn exact_pair_and_image_work_and_one_short_admission() {
    let ctx = Ctx::new();
    let c = inversion(0.);
    let exact = Limits {
        site_pairs: 32,
        image_trials: 4,
    };
    let out = run(&ctx, &c, settings(), exact).unwrap();
    assert_eq!((out.site_pairs(), out.image_trials()), (32, 4));
    for short in [
        Limits {
            site_pairs: 31,
            ..exact
        },
        Limits {
            image_trials: 3,
            ..exact
        },
    ] {
        assert_eq!(
            run(&ctx, &c, settings(), short).unwrap_err().code(),
            "UNSUPPORTED"
        );
    }
    assert!(pair_work(usize::MAX).is_err());
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn malformed_controls_coordinates_images_and_rotation_domains_refuse() {
    let ctx = Ctx::new();
    let c = inversion(0.);
    for strain in [-0.01, MAX_STRAIN.next_up(), f64::NAN, f64::INFINITY] {
        assert_eq!(
            run(
                &ctx,
                &c,
                Settings {
                    max_principal_strain: strain,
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
        assert!(
            run(
                &ctx,
                &c,
                Settings {
                    max_site_displacement: Length::bohr(d),
                    ..settings()
                },
                LIMITS
            )
            .is_err()
        );
    }
    for anchor in [[4, 0], [0, 4], [0, 3]] {
        assert!(
            run(
                &ctx,
                &c,
                Settings {
                    anchor,
                    ..settings()
                },
                LIMITS
            )
            .is_err()
        );
    }
    for rotation in [[[0; 3]; 3], [[1025, 0, 0], [0, 1, 0], [0, 0, 1]]] {
        assert!(
            run(
                &ctx,
                &c,
                Settings {
                    rotation,
                    ..settings()
                },
                LIMITS
            )
            .is_err()
        );
    }
    for limits in [
        Limits {
            site_pairs: 0,
            ..LIMITS
        },
        Limits {
            image_trials: 0,
            ..LIMITS
        },
    ] {
        assert!(run(&ctx, &c, settings(), limits).is_err());
    }
    assert!(run(&ctx, &inversion(2.0_f64.powi(52)), settings(), LIMITS).is_err());
    let huge = crystal(
        vec![
            Site {
                z: 2,
                fractional: [0.; 3],
            },
            Site {
                z: 1,
                fractional: [2.0_f64.powi(31), 0., 0.],
            },
        ],
        [true; 3],
    );
    assert!(run(&ctx, &huge, settings(), LIMITS).is_err());
    assert!(
        run(
            &ctx,
            &c,
            Settings {
                max_site_displacement: Length::bohr(f64::MAX),
                ..settings()
            },
            LIMITS
        )
        .is_err()
    );
    assert_eq!(ctx.memory().used(), 0);
}

struct CancelStage {
    ctx: Ctx,
    iteration: u64,
}
impl ProgressSink for CancelStage {
    fn emit(&self, event: &Progress) {
        if event.stage.ends_with("symmetry/site_candidates")
            && event.iteration == Some(self.iteration)
        {
            self.ctx.cancel_token().cancel();
        }
    }
}

#[test]
fn large_scratch_retained_output_and_cancellation_release_reservations() {
    assert!(size_of::<GaugedSite>() <= 128);
    assert!(size_of::<SiteImage>() <= 64);
    assert!(size_of::<usize>() <= 64);
    let c = crystal(
        vec![
            Site {
                z: 1,
                fractional: [0.; 3]
            };
            8192
        ],
        [true; 3],
    );
    let ctx = Ctx::new().with_memory_limit(0);
    assert_eq!(
        run(
            &ctx,
            &c,
            settings(),
            Limits {
                site_pairs: u64::MAX,
                ..LIMITS
            }
        )
        .unwrap_err()
        .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(ctx.memory().used(), 0);
    let c = crystal(
        vec![
            Site {
                z: 1,
                fractional: [0.; 3]
            };
            3
        ],
        [true; 3],
    );
    let ctx = Ctx::new();
    let s = Settings {
        max_site_displacement: Length::bohr(3.),
        ..settings()
    };
    let out = run(&ctx, &c, s, LIMITS).unwrap();
    let retained = 64 * (out.image_trials() + 4) + 4096;
    assert!(retained >= MemoryBudget::THRESHOLD);
    assert_eq!(ctx.memory().used(), retained);
    let expected = out.images.clone();
    drop(out);
    assert_eq!(ctx.memory().used(), 0);
    let exact = Ctx::new().with_memory_limit(retained);
    let out = run(&exact, &c, s, LIMITS).unwrap();
    assert_eq!(out.images, expected);
    assert_eq!(exact.memory().used(), retained);
    drop(out);
    assert_eq!(exact.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(retained - 1);
    assert_eq!(
        run(&short, &c, s, LIMITS).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);
    for iteration in [1, 2] {
        let ctx = Ctx::new();
        let cancelling = ctx.clone().with_progress(Arc::new(CancelStage {
            ctx: ctx.clone(),
            iteration,
        }));
        assert_eq!(
            run(&cancelling, &c, s, LIMITS).unwrap_err().code(),
            "CANCELLED"
        );
        assert_eq!(ctx.memory().used(), 0);
        assert_eq!(run(&ctx, &c, s, LIMITS).unwrap_err().code(), "CANCELLED");
    }
}

#[test]
fn thread_counts_preserve_every_edge_count_and_radius_endpoint() {
    let ctx = Ctx::new();
    let c = inversion(0.);
    let out = run(&ctx, &c, settings(), LIMITS).unwrap();
    for threads in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let actual = pool.install(|| run(&ctx, &c, settings(), LIMITS).unwrap());
        assert_eq!(actual.images, out.images);
        assert_eq!(actual.offsets, out.offsets);
        assert_eq!(actual.image_trials(), out.image_trials());
        assert_eq!(actual.site_pairs(), out.site_pairs());
        assert_eq!(
            actual.radius_upper_bohr().to_bits(),
            out.radius_upper_bohr().to_bits()
        );
    }
}
