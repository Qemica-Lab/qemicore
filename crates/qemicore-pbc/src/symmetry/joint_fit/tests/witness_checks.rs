use super::*;

#[test]
fn independent_witness_rejects_each_changed_physical_channel() {
    let c = crystal(
        [[3., 0., 0.], [0., 4., 0.], [0., 0., 5.]],
        &[
            [0.56, 0.325, 0.5],
            [0.05, 0.425, 0.5],
            [-0.05, -0.075, 0.5],
            [0.45, -0.175, 0.5],
        ],
    );
    let rotations = quarter_turns();
    let maps = images(4, 4);
    let ctx = Ctx::new();
    let resolution = lifted::run(&ctx, &rotations, &maps, 4, LIMITS.products).unwrap();
    let mut frame = Frame::new(&ctx, &c, &rotations, &maps, &resolution, settings()).unwrap();
    let input = frame.embed(&ctx, frame.initial, &frame.source).unwrap();
    let mut projected = frame.project(&ctx, &input).unwrap();
    let valid = witness::check(&ctx, &c, &frame, &resolution, &projected, settings())
        .unwrap()
        .unwrap();
    for controls in [
        Settings {
            max_principal_strain: 0.1,
            ..settings()
        },
        Settings {
            max_site_displacement: Length::bohr(1e-6),
            ..settings()
        },
    ] {
        assert!(
            witness::check(&ctx, &c, &frame, &resolution, &projected, controls)
                .unwrap()
                .is_none()
        );
    }
    let original_metric = projected.metric_inverse;
    projected.metric_inverse[0][0] *= 1.001;
    assert!(
        witness::check(&ctx, &c, &frame, &resolution, &projected, settings())
            .unwrap()
            .is_none()
    );
    projected.metric_inverse = original_metric;
    let original_site = projected.sites[0];
    projected.sites[0][0] += 1e-4;
    assert!(
        witness::check(&ctx, &c, &frame, &resolution, &projected, settings())
            .unwrap()
            .is_none()
    );
    projected.sites[0] = original_site;
    projected.origin[0] += 1e-4;
    assert!(
        witness::check(&ctx, &c, &frame, &resolution, &projected, settings())
            .unwrap()
            .is_none()
    );
    projected.origin[0] -= 1e-4;
    // Each translation perturbation meets the site tolerance individually,
    // but q*q has an independently excessive translation-product residual.
    let s = Settings {
        validation_tolerance: Length::bohr(1e-6),
        ..settings()
    };
    let a = valid.crystal.lattice().vectors_bohr()[0];
    let epsilon = 0.75 * s.validation_tolerance.as_bohr() / a[0].hypot(a[1]).hypot(a[2]);
    frame.translations[1][0] += epsilon;
    frame.translations[2][0] -= epsilon;
    assert!(epsilon * a[0].hypot(a[1]).hypot(a[2]) < s.validation_tolerance.as_bohr());
    assert!(
        witness::check(&ctx, &c, &frame, &resolution, &projected, s)
            .unwrap()
            .is_none()
    );
}

#[test]
fn large_retained_witness_obeys_exact_peak_and_drop() {
    let n = 8192;
    let c = crystal(math::IDENTITY, &vec![[0.; 3]; n]);
    let maps = images(n, 1);
    let count = u64::try_from(n + 2).unwrap();
    let retained = 128 * count + 4096;
    let peak = 2048 * count + 4096 + retained;
    let ctx = Ctx::new().with_memory_limit(peak);
    let out = run(
        &ctx,
        &c,
        &[Operation::IDENTITY.rotation],
        &maps,
        settings(),
        LIMITS,
    )
    .unwrap();
    assert_eq!(ctx.memory().used(), retained);
    drop(out);
    assert_eq!(ctx.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(peak - 1);
    assert_eq!(
        run(
            &short,
            &c,
            &[Operation::IDENTITY.rotation],
            &maps,
            settings(),
            LIMITS
        )
        .unwrap_err()
        .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);
}
