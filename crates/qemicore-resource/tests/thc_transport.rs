//! Retained THC transport is a basis substitution, never a second fit.
use qemicore_common::ctx::Ctx;
use qemicore_resource::{encoding, thc};
use qemicore_tensor::{dense::Matrix, workspace::Reservation};

#[path = "thc_transport/oracle.rs"]
mod oracle;

fn matrix(values: [f64; 4]) -> Matrix<f64> {
    Matrix::from_col_major(2, 2, values.to_vec()).unwrap()
}

fn fit(ctx: &Ctx, rank: usize) -> thc::Factorization<'_> {
    thc::fit_thc(
        ctx,
        &[
            matrix([0.8, 0.2, 0.2, -0.3]),
            matrix([0.1, -0.3, -0.3, 0.7]),
        ],
        &thc::pair_leaves(ctx, 2, rank).unwrap(),
        thc::Settings {
            max_iterations: 0,
            ..thc::Settings::default()
        },
    )
    .unwrap()
}

#[test]
fn actual_factors_and_general_density_contractions_survive_frame_transport() {
    let owner = Ctx::new();
    let source = fit(&owner, 2);
    for coefficients in [
        Matrix::identity(2),
        matrix([1.2, 0.3, -0.2, 0.7]),
        Matrix::from_col_major(2, 1, vec![0.8, -0.4]).unwrap(),
        Matrix::from_col_major(2, 3, vec![1.0, 0.0, 0.0, 1.0, 0.3, -0.2]).unwrap(),
    ] {
        let ctx = Ctx::new();
        let view = source.transform(&ctx, &coefficients).unwrap();
        assert!(std::ptr::eq(source.mixing(), view.mixing()));
        assert!(std::ptr::eq(source.core(), view.core()));
        let mut expected = Vec::new();
        for l in 0..source.mixing().cols() {
            let original = source.reconstruct_factor(&owner, l).unwrap();
            let wanted = oracle::congruence(&original, &coefficients);
            oracle::close(&view.reconstruct_factor(&ctx, l).unwrap(), &wanted);
            expected.push(wanted);
        }
        let n = coefficients.cols();
        let mut density = Matrix::zeros(n, n);
        for i in 0..n {
            for j in 0..n {
                density.set(i, j, 0.7 - 0.2 * i as f64 + 0.1 * j as f64);
            }
        }
        let (j, k) = view.contract(&ctx, &density).unwrap();
        let (want_j, want_k) = oracle::contractions(&expected, &density);
        oracle::close(&j, &want_j);
        oracle::close(&k, &want_k);
        drop(view);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn projections_retain_zero_and_dependent_leaves_without_refitting() {
    let owner = Ctx::new();
    let source = thc::fit_thc(
        &owner,
        &[matrix([0.8, 0.0, 0.0, -0.3]), matrix([0.1, 0.0, 0.0, 0.7])],
        &Matrix::identity(2),
        thc::Settings {
            max_iterations: 0,
            ..thc::Settings::default()
        },
    )
    .unwrap();
    let ctx = Ctx::new();
    let coefficients = Matrix::from_col_major(2, 1, vec![1.0, 0.0]).unwrap();
    let view = source.transform(&ctx, &coefficients).unwrap();
    // Rank two exceeds the one-dimensional target pair space, but no refit is needed.
    assert_eq!((view.leaves().rows(), view.leaves().cols()), (1, 2));
    assert_eq!(view.leaves().get(0, 0).to_bits(), 1.0_f64.to_bits());
    assert_eq!(view.leaves().get(0, 1).to_bits(), 0.0_f64.to_bits());
    let lone = thc::fit_thc(
        &owner,
        &[matrix([0.8, 0.0, 0.0, 0.0])],
        &coefficients,
        thc::Settings::default(),
    )
    .unwrap();
    let absent = Matrix::from_col_major(2, 1, vec![0.0, 1.0]).unwrap();
    let zero = lone.transform(&ctx, &absent).unwrap();
    assert_eq!(zero.leaves().cols(), 1);
    assert_eq!(
        zero.reconstruct_factor(&ctx, 0).unwrap(),
        Matrix::zeros(1, 1)
    );
    assert_eq!(
        zero.contract(&ctx, &Matrix::identity(1)).unwrap(),
        (Matrix::zeros(1, 1), Matrix::zeros(1, 1))
    );
    // Algebraic one-orbital transport is valid, but the circuit still requires
    // at least two spatial orbitals. Do not broaden that cost-model domain.
    assert_eq!(
        encoding::thc::analyze_transformed(
            &ctx,
            &Matrix::identity(1),
            &zero,
            0.001,
            encoding::PrecisionSettings::default(),
        )
        .unwrap_err()
        .code(),
        "INVALID_INPUT"
    );
    let zero_pair = source.transform(&ctx, &Matrix::zeros(2, 2)).unwrap();
    let analysis = encoding::thc::analyze_transformed(
        &ctx,
        &Matrix::identity(2),
        &zero_pair,
        0.001,
        encoding::PrecisionSettings::default(),
    )
    .unwrap();
    assert_eq!(analysis.lambda.two_body.to_bits(), 0.0_f64.to_bits());
    drop(analysis);
    drop(zero_pair);
    drop(zero);
    drop(view);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn construction_retains_its_region_and_refuses_short_held_or_cancelled_budgets() {
    let owner = Ctx::new();
    let source = fit(&owner, 2);
    let bytes = thc::transport::workspace_bytes(2, 2, 2).unwrap();
    assert_eq!(bytes, 2 << 20);
    let ctx = Ctx::new().with_memory_limit(bytes);
    let view = source.transform(&ctx, &Matrix::identity(2)).unwrap();
    assert_eq!(ctx.memory().used(), 1 << 20);
    assert_eq!(
        view.reconstruct_factor(&ctx, 99).unwrap_err().code(),
        "INVALID_INPUT"
    );
    assert_eq!(ctx.memory().used(), 1 << 20);
    drop(view);
    assert_eq!(ctx.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert_eq!(
        source
            .transform(&short, &Matrix::identity(2))
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);
    let held = Reservation::new(&ctx, 1 << 20).unwrap();
    assert_eq!(
        source
            .transform(&ctx, &Matrix::identity(2))
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(ctx.memory().used(), 1 << 20);
    drop(held);
    ctx.cancel_token().cancel();
    assert_eq!(
        source
            .transform(&ctx, &Matrix::identity(2))
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn invalid_and_overflowing_transports_release_storage_and_keep_the_source() {
    let owner = Ctx::new();
    let source = fit(&owner, 2);
    let ctx = Ctx::new();
    for bad in [
        Matrix::identity(3),
        Matrix::zeros(2, 0),
        matrix([f64::NAN, 0.0, 0.0, 1.0]),
    ] {
        assert_eq!(
            source.transform(&ctx, &bad).unwrap_err().code(),
            "INVALID_INPUT"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
    assert_eq!(
        source
            .transform(&ctx, &matrix([f64::MAX; 4]))
            .unwrap_err()
            .code(),
        "NUMERIC"
    );
    assert_eq!(ctx.memory().used(), 0);
    assert_eq!(
        thc::transport::workspace_bytes(usize::MAX, 1, 1)
            .unwrap_err()
            .code(),
        "NUMERIC"
    );
    assert_eq!(
        thc::transport::workspace_bytes(1, usize::MAX, 2)
            .unwrap_err()
            .code(),
        "NUMERIC"
    );
    assert_eq!(
        thc::transport::workspace_bytes(1, 1, 0).unwrap_err().code(),
        "INVALID_INPUT"
    );
}

#[test]
fn transported_encoding_restores_every_fock_matrix_entry() {
    let owner = Ctx::new();
    let source = thc::fit_thc(
        &owner,
        &[
            Matrix::from_col_major(3, 3, vec![0.8, 0.2, 0.1, 0.2, -0.3, 0.0, 0.1, 0.0, 0.4])
                .unwrap(),
        ],
        &thc::pair_leaves(&owner, 3, 3).unwrap(),
        thc::Settings {
            max_iterations: 0,
            ..thc::Settings::default()
        },
    )
    .unwrap();
    let h = Matrix::from_col_major(3, 3, vec![-0.8, 0.12, 0.0, 0.12, -0.3, 0.0, 0.0, 0.0, -0.2])
        .unwrap();
    for coefficients in [
        Matrix::from_col_major(3, 3, vec![1.2, 0.3, 0.0, -0.2, 0.7, 0.0, 0.0, 0.0, 0.8]).unwrap(),
        Matrix::from_col_major(3, 2, vec![0.8, 0.0, 0.6, 0.0, 1.0, 0.0]).unwrap(),
    ] {
        let ctx = Ctx::new();
        let view = source.transform(&ctx, &coefficients).unwrap();
        let transformed_h = oracle::congruence(&h, &coefficients);
        let factors: Vec<_> = (0..source.mixing().cols())
            .map(|l| {
                oracle::congruence(
                    &source.reconstruct_factor(&owner, l).unwrap(),
                    &coefficients,
                )
            })
            .collect();
        oracle::encoding(&ctx, &transformed_h, &view, &factors);
    }
}

#[test]
fn transformed_consumers_refuse_bad_shapes_limits_and_cancellation() {
    let owner = Ctx::new();
    let source = fit(&owner, 2);
    let ctx = Ctx::new();
    let view = source.transform(&ctx, &Matrix::identity(2)).unwrap();
    for bad in [Matrix::identity(3), matrix([f64::INFINITY, 0.0, 0.0, 1.0])] {
        assert_eq!(
            view.contract(&ctx, &bad).unwrap_err().code(),
            "INVALID_INPUT"
        );
    }
    let tiny = Ctx::new().with_memory_limit(0);
    assert_eq!(
        view.contract(&tiny, &Matrix::identity(2))
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(tiny.memory().used(), 0);
    let expanded = source
        .transform(
            &ctx,
            &Matrix::from_col_major(2, 3, vec![1.0, 0.0, 0.0, 1.0, 0.2, 0.3]).unwrap(),
        )
        .unwrap();
    assert_eq!(
        encoding::thc::analyze_transformed(
            &ctx,
            &Matrix::identity(3),
            &expanded,
            0.001,
            encoding::PrecisionSettings::default()
        )
        .unwrap_err()
        .code(),
        "INVALID_INPUT"
    );
    assert_eq!(
        encoding::thc::analyze_transformed(
            &ctx,
            &Matrix::identity(3),
            &view,
            0.001,
            encoding::PrecisionSettings::default()
        )
        .unwrap_err()
        .code(),
        "INVALID_INPUT"
    );
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert_eq!(
        view.contract(&cancelled, &Matrix::identity(2))
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(
        view.reconstruct_factor(&cancelled, 0).unwrap_err().code(),
        "CANCELLED"
    );
    assert_eq!(
        encoding::thc::analyze_transformed(
            &cancelled,
            &Matrix::identity(2),
            &view,
            0.001,
            encoding::PrecisionSettings::default()
        )
        .unwrap_err()
        .code(),
        "CANCELLED"
    );
    drop(expanded);
    drop(view);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn coefficient_scaling_preserves_quadratic_factors_and_quartic_contractions() {
    let owner = Ctx::new();
    let source = fit(&owner, 3);
    let ctx = Ctx::new();
    let density = matrix([0.8, -0.2, 0.3, 0.4]);
    let (j, k) = source.contract(&ctx, &density).unwrap();
    for scale in [0.5_f64, -1.0, 2.0] {
        let coefficients = matrix([scale, 0.0, 0.0, scale]);
        let view = source.transform(&ctx, &coefficients).unwrap();
        for l in 0..source.mixing().cols() {
            let original = source.reconstruct_factor(&ctx, l).unwrap();
            let wanted = Matrix::zeros(2, 2).axpy(scale.powi(2), &original).unwrap();
            oracle::close(&view.reconstruct_factor(&ctx, l).unwrap(), &wanted);
        }
        let (actual_j, actual_k) = view.contract(&ctx, &density).unwrap();
        oracle::close(
            &actual_j,
            &Matrix::zeros(2, 2).axpy(scale.powi(4), &j).unwrap(),
        );
        oracle::close(
            &actual_k,
            &Matrix::zeros(2, 2).axpy(scale.powi(4), &k).unwrap(),
        );
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn tiled_transport_has_repeatable_bits_across_concurrent_consumers() {
    // Crosses the fixed reduction tile boundary. Run this emitted binary with
    // RAYON_NUM_THREADS=1/2/8 and compare the complete printed fingerprint.
    let n = qemicore_tensor::reduce::TILE + 1;
    let owner = Ctx::new();
    let initial = Matrix::from_col_major(n, 1, vec![1.0; n]).unwrap();
    let factor = Matrix::from_col_major(n, n, vec![1.0 / n as f64; n * n]).unwrap();
    let source = thc::fit_thc(
        &owner,
        &[factor],
        &initial,
        thc::Settings {
            max_iterations: 0,
            ..thc::Settings::default()
        },
    )
    .unwrap();
    let coefficients = Matrix::from_col_major(
        n,
        1,
        (0..n)
            .map(|i| if i % 3 == 0 { -0.02 } else { 0.03 })
            .collect(),
    )
    .unwrap();
    let fingerprint = || {
        let ctx = Ctx::new();
        let view = source.transform(&ctx, &coefficients).unwrap();
        let factor = view.reconstruct_factor(&ctx, 0).unwrap();
        let (j, k) = view.contract(&ctx, &Matrix::identity(1)).unwrap();
        let bits: Vec<_> = [view.leaves(), &factor, &j, &k]
            .into_iter()
            .flat_map(|m| m.as_slice().iter().map(|v| v.to_bits()))
            .collect();
        drop(view);
        assert_eq!(ctx.memory().used(), 0);
        bits
    };
    let expected = fingerprint();
    for consumers in [1, 2, 8] {
        std::thread::scope(|scope| {
            let handles: Vec<_> = (0..consumers).map(|_| scope.spawn(fingerprint)).collect();
            for handle in handles {
                assert_eq!(handle.join().unwrap(), expected);
            }
        });
    }
    println!("transport fingerprint: {expected:?}");
}
