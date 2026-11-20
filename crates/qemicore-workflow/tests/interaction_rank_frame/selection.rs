use super::{Ctx, Matrix, QError, Reservation, close, matrix, project, selection};
use qemicore_common::units::Energy;
use qemicore_resource::thc::{self, Objective, rank};
use qemicore_tensor::mean_field::TwoElectron;

fn controls(objective: Objective, max_rank: usize, target: f64) -> rank::Controls {
    rank::Controls {
        min_rank: 2,
        max_rank,
        replacement_target: Energy::hartree(target),
        fit: thc::Settings {
            objective,
            max_iterations: 0,
            ..thc::Settings::default()
        },
    }
}

#[test]
fn selected_provider_and_composed_resources_retain_one_actual_fit() {
    let ctx = Ctx::new();
    let overlap = matrix([1.2, 0.2, 0.2, 0.8]);
    let vectors = [
        matrix([0.7, 0.3, 0.3, -0.2]),
        matrix([0.1, -0.2, -0.2, 0.6]),
    ];
    for objective in [Objective::Factors, Objective::Integrals] {
        for (ceiling, target, met, expected_rank) in
            [(3, 1e6, true, 2), (3, 1e-8, true, 3), (2, 1e-12, false, 2)]
        {
            selection::with_provider(
                &ctx,
                &overlap,
                &vectors,
                controls(objective, ceiling, target),
                1e-10,
                |selected| {
                    assert_eq!(selected.search.met, met);
                    assert_eq!(selected.search.fit.leaves().cols(), expected_rank);
                    assert_eq!(selected.search.candidates.len(), expected_rank - 1);
                    assert_eq!(selected.frame.q.rows(), 2);
                    assert_eq!(selected.frame.q_hash.len(), 64);
                    assert_eq!(selected.frame.back_hash.len(), 64);
                    assert!(selected.frame.metric_residual <= 1e-8);
                    assert!(selected.frame.inverse_residual <= 1e-8);
                    assert!(selected.ao.supports_density_differences());
                    selected.ao.build_jk(&ctx, &Matrix::identity(2))?;
                    for (l, original) in vectors.iter().enumerate() {
                        close(
                            &selected.frame.factors[l],
                            &project(original, &selected.frame.q),
                        );
                        close(
                            &selected.ao.reconstruct_factor(&ctx, l)?,
                            &project(
                                &selected.search.fit.reconstruct_factor(&ctx, l)?,
                                &selected.frame.back.transpose(),
                            ),
                        );
                    }
                    for rotation in [
                        matrix([0.8, 0.6, -0.6, 0.8]),
                        Matrix::from_col_major(2, 1, vec![0.8, 0.6]).unwrap(),
                    ] {
                        let c = selected.frame.q.matmul(&rotation)?;
                        let transformed = selection::transform(
                            &ctx,
                            &selected.search.fit,
                            &selected.frame.back,
                            &c,
                        )?;
                        assert_eq!(transformed.leaves().cols(), expected_rank);
                        for l in 0..vectors.len() {
                            close(
                                &transformed.reconstruct_factor(&ctx, l)?,
                                &project(&selected.ao.reconstruct_factor(&ctx, l)?, &c),
                            );
                        }
                    }
                    Ok(())
                },
            )
            .unwrap();
            assert_eq!(ctx.memory().used(), 0);
        }
    }
}

#[test]
fn owned_selection_releases_after_success_error_or_cancelled_consumers() {
    let overlap = Matrix::identity(2);
    let factors = [matrix([0.7, 0.3, 0.3, -0.2])];
    let controls = controls(Objective::Factors, 3, 1e-8);
    let bytes = selection::workspace_bytes(2, 1, controls).unwrap();
    let ctx = Ctx::new().with_memory_limit(bytes);
    let rank = selection::with_provider(&ctx, &overlap, &factors, controls, 1e-10, |value| {
        assert!(ctx.memory().used() > 0);
        Ok(value.search.fit.leaves().cols())
    })
    .unwrap();
    assert_eq!(rank, 3);
    assert_eq!(ctx.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert!(matches!(
        selection::with_provider(&short, &overlap, &factors, controls, 1e-10, |_| Ok(())),
        Err(QError::MemoryExceeded { .. })
    ));
    {
        let held = Reservation::new(&ctx, 1 << 20).unwrap();
        assert!(matches!(
            selection::with_provider(&ctx, &overlap, &factors, controls, 1e-10, |_| Ok(())),
            Err(QError::MemoryExceeded { .. })
        ));
        assert_eq!(ctx.memory().used(), held.bytes());
    }
    let result: qemicore_common::Result<()> =
        selection::with_provider(&ctx, &overlap, &factors, controls, 1e-10, |_| {
            Err(QError::InvalidInput {
                field: "test-consumer".into(),
                message: "explicit failure".into(),
            })
        });
    assert!(matches!(result, Err(QError::InvalidInput { .. })));
    assert_eq!(ctx.memory().used(), 0);
    assert!(matches!(
        selection::with_provider(&ctx, &overlap, &factors, controls, 1e-10, |_| {
            ctx.cancel_token().cancel();
            Ok(())
        }),
        Err(QError::Cancelled { .. })
    ));
    assert_eq!(ctx.memory().used(), 0);
    assert!(
        selection::workspace_bytes(
            2,
            1,
            rank::Controls {
                min_rank: 1,
                ..controls
            }
        )
        .is_err()
    );
    assert!(selection::workspace_bytes(usize::MAX, 1, controls).is_err());
}

#[test]
fn invalid_resource_maps_and_short_scratch_cannot_drop_the_source_owners() {
    let ctx = Ctx::new();
    let overlap = Matrix::identity(2);
    selection::with_provider(
        &ctx,
        &overlap,
        &[matrix([0.7, 0.3, 0.3, -0.2])],
        controls(Objective::Integrals, 3, 1e6),
        1e-10,
        |selected| {
            let held = ctx.memory().used();
            for c in [
                Matrix::identity(3),
                Matrix::zeros(2, 0),
                matrix([f64::NAN; 4]),
            ] {
                assert!(
                    selection::transform(&ctx, &selected.search.fit, &selected.frame.back, &c)
                        .is_err()
                );
                assert_eq!(ctx.memory().used(), held);
            }
            let short = Ctx::new().with_memory_limit(1);
            assert!(matches!(
                selection::transform(&short, &selected.search.fit, &selected.frame.back, &overlap),
                Err(QError::MemoryExceeded { .. })
            ));
            assert_eq!(short.memory().used(), 0);
            let cancelled = Ctx::new();
            cancelled.cancel_token().cancel();
            assert!(matches!(
                selection::transform(
                    &cancelled,
                    &selected.search.fit,
                    &selected.frame.back,
                    &overlap
                ),
                Err(QError::Cancelled { .. })
            ));
            assert_eq!(ctx.memory().used(), held);
            Ok(())
        },
    )
    .unwrap();
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn rank_loss_or_a_failed_later_fit_never_delivers_a_partial_selection() {
    let ctx = Ctx::new();
    let n = 16;
    let factors = vec![Matrix::from_col_major(n, n, vec![1.; n * n]).unwrap()];
    let mut restrictive = rank::Controls {
        min_rank: n,
        ..controls(Objective::Factors, n * (n + 1) / 2, 1e-12)
    };
    restrictive.fit.metric_cutoff = 1e-2;
    // Use the actual allowed cutoff ceiling. Rotated-axis leaves have identity
    // Gram; the full pair initializer at n=16 has a ratio below 1e-2. Check that
    // every off-diagonal in the native seed basis is nonzero, so no incomplete
    // pair prefix exactly represents W.
    let initial = thc::pair_leaves(&ctx, n, n).unwrap();
    let in_seed = project(&factors[0], &initial);
    for i in 0..n {
        for j in 0..i {
            assert!(in_seed.get(i, j).abs() > 1e-4);
        }
    }
    let prefix = rank::select(
        &ctx,
        &factors,
        rank::Controls {
            max_rank: n,
            ..restrictive
        },
    )
    .unwrap();
    assert!(!prefix.met);
    assert_eq!(prefix.candidates.len(), 1);
    drop(prefix);
    for (overlap, factors, settings, expected) in [
        (
            Matrix::identity(n),
            factors,
            restrictive,
            "orbital-product metric",
        ),
        (
            matrix([1., 0., 0., 0.]),
            vec![matrix([0.7, 0.3, 0.3, -0.2])],
            controls(Objective::Factors, 3, 1e-12),
            "rank-deficient overlap",
        ),
    ] {
        let mut called = false;
        let result = selection::with_provider(&ctx, &overlap, &factors, settings, 1e-10, |_| {
            called = true;
            Ok(())
        });
        match result.unwrap_err() {
            QError::InvalidInput { message, .. } => {
                assert!(message.contains(expected), "{message}");
            }
            other => panic!("unexpected refusal: {other:?}"),
        }
        assert!(!called);
        assert_eq!(ctx.memory().used(), 0);
    }
}
