use super::*;

#[test]
fn empty_observation_api_preserves_legacy_bits_and_diagnostics() {
    let c = crystal(
        [[3., 0., 0.], [0., 4., 0.], [0., 0., 5.]],
        &[
            [0.55, 0.325, 0.5],
            [0.05, 0.425, 0.5],
            [-0.05, -0.075, 0.5],
            [0.45, -0.175, 0.5],
        ],
    );
    let r = quarter_turns();
    let maps = images(4, 4);
    let ctx = Ctx::new();
    let plain = run(&ctx, &c, &r, &maps, settings(), LIMITS).unwrap();
    let observed = run_observed(&ctx, &c, &r, &maps, &[], settings(), LIMITS).unwrap();
    assert_eq!(
        plain.crystal().content_hash(&ctx).unwrap(),
        observed.crystal().content_hash(&ctx).unwrap()
    );
    assert_eq!(plain.diagnostics(), observed.diagnostics());
    assert_eq!(plain.translations(), observed.translations());
    assert_eq!(
        plain.fractional_corrections(),
        observed.fractional_corrections()
    );
    assert!(observed.additional_corrections().is_empty());
}

#[test]
fn separate_observations_fit_without_losing_either_original_bound() {
    let c = crystal(
        [[3., 0., 0.], [0., 4., 0.], [0., 0., 5.]],
        &[[1. / 64., 0., 0.]],
    );
    let observations = [Observation {
        site: 0,
        fractional: [-1. / 64., 0., 0.],
    }];
    let controls = Settings {
        max_principal_strain: 0.01,
        max_site_displacement: Length::bohr(0.06),
        ..settings()
    };
    let r = [Operation::IDENTITY.rotation];
    let maps = images(1, 1);
    let mut reference = None;
    for threads in [1, 2, 8] {
        let actual = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let ctx = Ctx::new();
                let out =
                    run_observed(&ctx, &c, &r, &maps, &observations, controls, LIMITS).unwrap();
                assert!(out.diagnostics().iterations > 1);
                let original = out.fractional_corrections()[0];
                let extra = out.additional_corrections()[0];
                let f = out.crystal().sites()[0].fractional;
                assert_eq!(
                    original.map(f64::to_bits),
                    std::array::from_fn::<_, 3, _>(
                        |a| (f[a] - c.sites()[0].fractional[a]).to_bits()
                    )
                );
                assert_eq!(
                    extra.map(f64::to_bits),
                    std::array::from_fn::<_, 3, _>(
                        |a| (f[a] - observations[0].fractional[a]).to_bits()
                    )
                );
                let mut maximum = 0_f64;
                for delta in [original, extra] {
                    let p = out.crystal().lattice().cartesian(delta).unwrap();
                    let movement = p.x.hypot(p.y).hypot(p.z);
                    assert!(movement <= 0.06);
                    maximum = maximum.max(movement);
                }
                assert_eq!(
                    maximum.to_bits(),
                    out.diagnostics().max_site_displacement.as_bohr().to_bits()
                );
                (
                    out.crystal().content_hash(&ctx).unwrap(),
                    out.diagnostics(),
                    extra,
                )
            });
        if let Some(expected) = &reference {
            assert_eq!(&actual, expected);
        } else {
            reference = Some(actual);
        }
    }
}

#[test]
fn invalid_and_noninvariant_observations_are_refused() {
    let c = crystal(math::IDENTITY, &[[0.25, 0., 0.], [-0.25, 0., 0.]]);
    let r = [
        Operation::IDENTITY.rotation,
        [[-1, 0, 0], [0, -1, 0], [0, 0, -1]],
    ];
    let maps = images(2, 2);
    let ctx = Ctx::new();
    for observation in [
        Observation {
            site: 2,
            fractional: [0.; 3],
        },
        Observation {
            site: 0,
            fractional: [f64::NAN, 0., 0.],
        },
        Observation {
            site: 0,
            fractional: [f64::INFINITY, 0., 0.],
        },
        Observation {
            site: 0,
            fractional: [0.25, 0., 0.],
        },
    ] {
        assert!(run_observed(&ctx, &c, &r, &maps, &[observation], settings(), LIMITS).is_err());
    }
    let balanced = [
        Observation {
            site: 0,
            fractional: [0.25, 0., 0.],
        },
        Observation {
            site: 1,
            fractional: [-0.25, 0., 0.],
        },
    ];
    assert!(run_observed(&ctx, &c, &r, &maps, &balanced, settings(), LIMITS).is_ok());
}

#[test]
fn weighted_affine_projection_is_idempotent_and_orthogonal_in_full_block_space() {
    // Inversion swaps each pair. Counts (1,1,2,2) are invariant but nonuniform.
    let c = crystal(
        math::IDENTITY,
        &[
            [0.25, 0., 0.],
            [-0.25, 0., 0.],
            [0., 0.25, 0.],
            [0., -0.25, 0.],
        ],
    );
    let r = [
        Operation::IDENTITY.rotation,
        [[-1, 0, 0], [0, -1, 0], [0, 0, -1]],
    ];
    let maps: Vec<_> = (0..2)
        .flat_map(|g| {
            (0..4).map(move |i| SiteImage {
                target: if g == 0 { i } else { i ^ 1 },
                shift: [0; 3],
            })
        })
        .collect();
    let observations = [
        Observation {
            site: 2,
            fractional: [0.01, 0.26, 0.],
        },
        Observation {
            site: 3,
            fractional: [-0.02, -0.23, 0.],
        },
    ];
    let ctx = Ctx::new();
    let resolution = lifted::run(&ctx, &r, &maps, 4, LIMITS.products).unwrap();
    let mut frame = Frame::new(&ctx, &c, &r, &maps, &resolution, settings()).unwrap();
    frame.observe(&ctx, &c, &observations).unwrap();
    let mut a = frame.embed(&ctx, frame.initial, &frame.source).unwrap();
    assert_eq!(a.len(), 8);
    let mut b = a.clone();
    for (k, (a, b)) in a.iter_mut().zip(&mut b).enumerate() {
        for (i, (a, b)) in a.iter_mut().zip(b).enumerate() {
            for (j, (a, b)) in a.iter_mut().zip(b).enumerate() {
                *a += (k + 2 * i + j) as f64 / 37.;
                *b -= (2 * k + i + 3 * j) as f64 / 53.;
            }
        }
    }
    let pa = frame.project(&ctx, &a).unwrap();
    let pb = frame.project(&ctx, &b).unwrap();
    let twice = frame.project(&ctx, &pa.blocks).unwrap();
    let mut terms = Vec::new();
    for (k, block) in a.iter().enumerate() {
        for (i, row) in block.iter().enumerate() {
            for (j, &value) in row.iter().enumerate() {
                assert!((pa.blocks[k][i][j] - twice.blocks[k][i][j]).abs() < 1e-10);
                terms
                    .push((value - pa.blocks[k][i][j]) * (pb.blocks[k][i][j] - pa.blocks[k][i][j]));
            }
        }
    }
    assert!(qemicore_tensor::reduce::sum(&terms).abs() < 1e-9);
}

#[test]
fn independent_witness_rejects_a_mean_only_observation_fit() {
    let c = crystal(math::IDENTITY, &[[0.; 3]]);
    let observations = [
        Observation {
            site: 0,
            fractional: [1., 0., 0.],
        },
        Observation {
            site: 0,
            fractional: [-1., 0., 0.],
        },
    ];
    let ctx = Ctx::new();
    let r = [Operation::IDENTITY.rotation];
    let maps = images(1, 1);
    let resolution = lifted::run(&ctx, &r, &maps, 1, LIMITS.products).unwrap();
    let mut frame = Frame::new(&ctx, &c, &r, &maps, &resolution, settings()).unwrap();
    let input = frame.embed(&ctx, frame.initial, &frame.source).unwrap();
    let projected = frame.project(&ctx, &input).unwrap();
    assert!(
        witness::check(&ctx, &c, &frame, &resolution, &projected, settings())
            .unwrap()
            .is_some()
    );
    frame.observe(&ctx, &c, &observations).unwrap();
    // Every variable-site check and the average additional correction is zero.
    // The independent checker must still refuse each excessive extra movement.
    assert!(
        witness::check(&ctx, &c, &frame, &resolution, &projected, settings())
            .unwrap()
            .is_none()
    );
    assert!(
        run_observed(
            &ctx,
            &c,
            &r,
            &maps,
            &observations,
            settings(),
            Limits {
                iterations: 32,
                ..LIMITS
            }
        )
        .is_err()
    );
}

#[test]
fn additional_observation_peak_and_final_cancellation_are_admitted() {
    let c = crystal(math::IDENTITY, &[[0.; 3]]);
    let observations = vec![
        Observation {
            site: 0,
            fractional: [0.; 3]
        };
        8192
    ];
    let count = (observations.len() + 3) as u64;
    let retained = 128 * count + 4096;
    let peak = 2048 * count + 4096 + retained;
    let r = [Operation::IDENTITY.rotation];
    let maps = images(1, 1);
    let ctx = Ctx::new().with_memory_limit(peak);
    let out = run_observed(&ctx, &c, &r, &maps, &observations, settings(), LIMITS).unwrap();
    assert_eq!(out.additional_corrections().len(), observations.len());
    assert_eq!(ctx.memory().used(), retained);
    drop(out);
    assert_eq!(ctx.memory().used(), 0);
    let ctx = Ctx::new().with_memory_limit(peak - 1);
    assert_eq!(
        run_observed(&ctx, &c, &r, &maps, &observations, settings(), LIMITS)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(ctx.memory().used(), 0);
    let ctx = Ctx::new().with_memory_limit(peak);
    let running = ctx
        .clone()
        .with_progress(Arc::new(CancelFinal(ctx.clone())));
    assert_eq!(
        run_observed(&running, &c, &r, &maps, &observations, settings(), LIMITS)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn observed_translation_carries_preserve_all_dyadic_movements_and_source() {
    let c = crystal(math::IDENTITY, &[[0.125, 0., 0.], [0.65625, 0., 0.]]);
    let observations = [
        Observation {
            site: 0,
            fractional: [0.15625, 0., 0.],
        },
        Observation {
            site: 1,
            fractional: [0.625, 0., 0.],
        },
    ];
    let rotations = [Operation::IDENTITY.rotation; 2];
    let mut maps = images(2, 2);
    maps[3].shift = [1, 0, 0];
    let ctx = Ctx::new();
    let hash = c.content_hash(&ctx).unwrap();
    let out = run_observed(
        &ctx,
        &c,
        &rotations,
        &maps,
        &observations,
        Settings {
            max_principal_strain: 0.,
            max_site_displacement: Length::bohr(1. / 32.),
            ..settings()
        },
        LIMITS,
    )
    .unwrap();
    assert_eq!(out.diagnostics().iterations, 1);
    assert_eq!(out.translations(), &[[0.; 3], [0.5, 0., 0.]]);
    assert_eq!(
        out.fractional_corrections(),
        &[[1. / 64., 0., 0.], [-1. / 64., 0., 0.]]
    );
    assert_eq!(
        out.additional_corrections(),
        &[[-1. / 64., 0., 0.], [1. / 64., 0., 0.]]
    );
    assert_eq!(
        out.diagnostics().max_site_displacement.as_bohr().to_bits(),
        (1_f64 / 64.).to_bits()
    );
    assert_eq!(c.content_hash(&ctx).unwrap(), hash);
}
