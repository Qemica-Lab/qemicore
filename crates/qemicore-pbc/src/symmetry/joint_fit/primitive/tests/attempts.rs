use super::*;

const INVERSION: [[[i32; 3]; 3]; 2] = [ID, [[-1, 0, 0], [0, -1, 0], [0, 0, -1]]];

fn noisy_inversion() -> (Crystal, Vec<SiteImage>, Vec<SiteImage>, Settings) {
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
        .flat_map(|(i, mut p)| {
            p[0] += if i < 4 { 0.01 } else { -0.01 };
            [0., 1.].map(|t| Site {
                z: 1,
                fractional: [f64::midpoint(p[0], t), p[1], p[2]],
            })
        })
        .collect();
    let translations = (0..2)
        .flat_map(|g| {
            (0..12).map(move |i| SiteImage {
                target: 2 * (i / 2) + (i % 2 + g) % 2,
                shift: [i32::try_from(usize::midpoint(i % 2, g)).unwrap(), 0, 0],
            })
        })
        .collect();
    let maps = (0..2)
        .flat_map(|g| {
            (0..6).map(move |i| SiteImage {
                target: if g == 0 { i } else { i ^ 1 },
                shift: [0; 3],
            })
        })
        .collect();
    (
        crystal([[2., 0., 0.], [0., 1., 0.], [0., 0., 1.]], sites),
        translations,
        maps,
        Settings {
            max_principal_strain: 0.01,
            max_site_displacement: Length::bohr(0.012),
            ..settings()
        },
    )
}

pub(super) fn snapshot(ctx: &Ctx, f: &Fitted<'_>) -> String {
    // Hashes preserve every stored geometry bit; explicit fields cover lineage.
    let d = f.diagnostics();
    let p = f.primitive();
    let pd = p.diagnostics();
    format!(
        "{:?}",
        (
            f.source_crystal().content_hash(ctx).unwrap(),
            f.primitive().crystal().content_hash(ctx).unwrap(),
            f.source_hash(),
            f.numerator(),
            f.coordinate_transform(),
            f.multiplicity(),
            f.representatives(),
            f.mapping(),
            f.primitive_images(),
            f.fractional_corrections()
                .iter()
                .map(|r| r.map(f64::to_bits))
                .collect::<Vec<_>>(),
            format!(
                "{:?}",
                (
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
            ),
        )
    )
}

#[test]
fn accepted_source_witness_and_lineage_match_legacy_across_frames_and_threads() {
    for shear in [0, 5, -5] {
        for hand in [1, -1] {
            let (source, maps) = doubled(shear, hand, 2);
            let mut reference = None;
            for threads in [1, 2, 8] {
                let current = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap()
                    .install(|| {
                        let ctx = Ctx::new();
                        let frame =
                            translation_frame::run(&ctx, &source, &[ID; 2], &maps, 36).unwrap();
                        let hash = source.content_hash(&ctx).unwrap();
                        let legacy = run(
                            &ctx,
                            &source,
                            &frame,
                            &[ID],
                            &identities(2),
                            settings(),
                            LIMITS,
                        )
                        .unwrap();
                        let Attempt::Fitted(out) = attempt(
                            &ctx,
                            &source,
                            &frame,
                            &[ID],
                            &identities(2),
                            settings(),
                            LIMITS,
                        )
                        .unwrap() else {
                            panic!("expected witness")
                        };
                        assert_eq!(snapshot(&ctx, &out), snapshot(&ctx, &legacy));
                        assert_eq!(source.content_hash(&ctx).unwrap(), hash);
                        assert_eq!(out.mapping(), &[0, 0, 1, 1]);
                        assert_eq!(out.primitive().additional_corrections().len(), 2);
                        snapshot(&ctx, &out)
                    });
                if let Some(expected) = &reference {
                    assert_eq!(&current, expected);
                }
                reference = Some(current);
            }
        }
    }
}

#[test]
fn reduced_exhaustion_counts_primitive_products_without_dropping_observations() {
    let (source, translations, maps, bounds) = noisy_inversion();
    let mut reference = None;
    for threads in [1, 2, 8] {
        let current = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let ctx = Ctx::new();
                let frame =
                    translation_frame::run(&ctx, &source, &[ID; 2], &translations, 100).unwrap();
                assert_eq!(frame.representatives().len(), 6);
                let limits = Limits {
                    iterations: 1,
                    products: 52,
                };
                let Attempt::Unresolved(e) =
                    attempt(&ctx, &source, &frame, &INVERSION, &maps, bounds, limits).unwrap()
                else {
                    panic!("expected exhaustion")
                };
                assert_eq!(
                    e,
                    super::super::super::IterationExhaustion {
                        iterations: 1,
                        products: 52
                    }
                );
                let old =
                    run(&ctx, &source, &frame, &INVERSION, &maps, bounds, limits).unwrap_err();
                assert!(
                    old.to_string()
                        .contains("iteration ceiling reached without a validated witness")
                );
                assert!(
                    attempt(
                        &ctx,
                        &source,
                        &frame,
                        &INVERSION,
                        &maps,
                        bounds,
                        Limits {
                            products: 51,
                            ..limits
                        }
                    )
                    .is_err()
                );
                assert!(
                    attempt(
                        &ctx,
                        &source,
                        &frame,
                        &INVERSION,
                        &maps,
                        bounds,
                        Limits {
                            iterations: 0,
                            ..limits
                        }
                    )
                    .is_err()
                );
                let legacy = run(&ctx, &source, &frame, &INVERSION, &maps, bounds, LIMITS).unwrap();
                let Attempt::Fitted(out) =
                    attempt(&ctx, &source, &frame, &INVERSION, &maps, bounds, LIMITS).unwrap()
                else {
                    panic!("expected witness")
                };
                assert_eq!(out.primitive().additional_corrections().len(), 6);
                assert_eq!(snapshot(&ctx, &out), snapshot(&ctx, &legacy));
                (e, snapshot(&ctx, &out))
            });
        if let Some(expected) = &reference {
            assert_eq!(&current, expected);
        }
        reference = Some(current);
    }
}

struct CancelAttempt {
    ctx: Ctx,
    iteration: bool,
}
impl ProgressSink for CancelAttempt {
    fn emit(&self, p: &Progress) {
        let iteration = self.iteration
            && p.stage.ends_with("symmetry/joint_fit")
            && p.iteration == Some(1)
            && p.fraction.is_none();
        let final_event = !self.iteration
            && p.stage.ends_with("symmetry/joint_fit/primitive/attempt")
            && p.fraction == Some(1.);
        if iteration || final_event {
            self.ctx.cancel_token().cancel();
        }
    }
}

#[test]
fn entry_iteration_and_unresolved_completion_cancel_without_a_result() {
    let (source, translations, maps, bounds) = noisy_inversion();
    let owner = Ctx::new();
    let frame = translation_frame::run(&owner, &source, &[ID; 2], &translations, 100).unwrap();
    for (entry, iteration) in [(true, false), (false, true), (false, false)] {
        let ctx = Ctx::new();
        let running = ctx.clone().with_progress(Arc::new(CancelAttempt {
            ctx: ctx.clone(),
            iteration,
        }));
        if entry {
            ctx.cancel_token().cancel();
        }
        assert_eq!(
            attempt(
                &running,
                &source,
                &frame,
                &INVERSION,
                &maps,
                bounds,
                Limits {
                    iterations: 1,
                    products: 52
                }
            )
            .unwrap_err()
            .code(),
            "CANCELLED"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn accepted_box_retains_existing_admission_and_final_cancellation_releases_it() {
    assert!(std::mem::size_of::<Fitted<'_>>() <= 4096);
    let n = 8192;
    let owner = Ctx::new();
    let source = crystal(
        [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]],
        vec![
            Site {
                z: 1,
                fractional: [0.; 3]
            };
            n
        ],
    );
    let maps = identities(n);
    let frame = translation_frame::run(&owner, &source, &[ID], &maps, u64::MAX).unwrap();
    let outer = u64::try_from(2 * n + 1).unwrap();
    let inner = u64::try_from(n + 2).unwrap();
    let retained = 128 * outer + 4096 + 128 * inner + 4096;
    let peak = retained + 256 * outer + 4096 + 2048 * inner + 4096;
    let ctx = Ctx::new().with_memory_limit(peak);
    let out = attempt(&ctx, &source, &frame, &[ID], &maps, settings(), LIMITS).unwrap();
    assert!(matches!(out, Attempt::Fitted(_)));
    assert_eq!(ctx.memory().used(), retained);
    drop(out);
    assert_eq!(ctx.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(peak - 1);
    assert_eq!(
        attempt(&short, &source, &frame, &[ID], &maps, settings(), LIMITS)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);
    let running = ctx.clone().with_progress(Arc::new(CancelAttempt {
        ctx: ctx.clone(),
        iteration: false,
    }));
    assert_eq!(
        attempt(&running, &source, &frame, &[ID], &maps, settings(), LIMITS)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn exhausted_primitive_attempt_releases_exact_peak_storage() {
    let (small, _, _, bounds) = noisy_inversion();
    let n = 768;
    let sites = (0..n)
        .map(|i| {
            let mut site = small.sites()[2 * (i % 6)];
            site.fractional[0] *= 2.;
            site
        })
        .collect();
    let source = crystal([[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]], sites);
    let owner = Ctx::new();
    let frame = translation_frame::run(&owner, &source, &[ID], &identities(n), u64::MAX).unwrap();
    let maps: Vec<_> = (0..2)
        .flat_map(|g| {
            (0..n).map(move |i| SiteImage {
                target: if g == 0 { i } else { i ^ 1 },
                shift: [0; 3],
            })
        })
        .collect();
    let peak = 2048 * u64::try_from(n + 3).unwrap() + 4096;
    let limits = Limits {
        iterations: 1,
        ..LIMITS
    };
    let ctx = Ctx::new().with_memory_limit(peak);
    let Attempt::Unresolved(e) =
        attempt(&ctx, &source, &frame, &INVERSION, &maps, bounds, limits).unwrap()
    else {
        panic!("expected exhaustion")
    };
    assert_eq!(e.products, 4 * (2 * u64::try_from(n).unwrap() + 1));
    assert_eq!(ctx.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(peak - 1);
    assert_eq!(
        attempt(&short, &source, &frame, &INVERSION, &maps, bounds, limits)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);
}
