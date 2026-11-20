//! Native THC reconstruction, optimization, physical contractions and refusals.
use qemicore_common::{ctx::Ctx, schema::error_term::ConfidenceBasis};
use qemicore_resource::thc::{self, Settings, Stop};
use qemicore_tensor::dense::Matrix;

fn mat(a: [f64; 4]) -> Matrix<f64> {
    Matrix::from_col_major(2, 2, a.to_vec()).unwrap()
}
fn fixture() -> Vec<Matrix<f64>> {
    vec![mat([0.8, 0.2, 0.2, -0.3]), mat([0.1, -0.3, -0.3, 0.7])]
}
fn eri(w: &[Matrix<f64>]) -> Vec<f64> {
    (0..16)
        .map(|i| {
            w.iter()
                .map(|v| v.get(i / 8, i / 4 % 2) * v.get(i / 2 % 2, i % 2))
                .sum()
        })
        .collect()
}

#[test]
fn nonlinear_rank_one_fit_recovers_signed_factors() {
    let ctx = Ctx::new();
    let original = mat([0.36, 0.48, 0.48, 0.64]);
    let vectors = vec![
        original.clone(),
        Matrix::zeros(2, 2).axpy(-0.4, &original).unwrap(),
    ];
    let initial = thc::pair_leaves(&ctx, 2, 1).unwrap();
    let fit = thc::fit_thc(
        &ctx,
        &vectors,
        &initial,
        Settings {
            gradient_tolerance: 1e-11,
            ..Settings::default()
        },
    )
    .unwrap();
    assert_eq!(
        fit.stop,
        Stop::ResidualTarget,
        "{:?}, {}",
        fit.stop,
        fit.relative_residual
    );
    assert!(fit.loss_history.len() > 2);
    assert!(fit.relative_residual < 1e-8);
    assert!(fit.loss_history.windows(2).all(|w| w[1] < w[0]));
    for (l, w) in vectors.iter().enumerate() {
        let rebuilt = fit.reconstruct_factor(&ctx, l).unwrap();
        assert!(
            w.as_slice()
                .iter()
                .zip(rebuilt.as_slice())
                .all(|(a, b)| (a - b).abs() < 1e-8)
        );
    }
    assert!(fit.mixing().get(0, 0) * fit.mixing().get(0, 1) < 0.0);
    assert_eq!(fit.replacement_error.basis, ConfidenceBasis::Bound);
}

#[test]
fn full_pair_rank_recovers_all_factors_and_core_tensor() {
    let ctx = Ctx::new();
    let vectors = fixture();
    let initial = thc::pair_leaves(&ctx, 2, 3).unwrap();
    let fit = thc::fit_thc(&ctx, &vectors, &initial, Settings::default()).unwrap();
    assert_eq!(fit.stop, Stop::ResidualTarget);
    assert_eq!(fit.loss_history.len(), 1);
    let rebuilt: Vec<_> = (0..2)
        .map(|l| fit.reconstruct_factor(&ctx, l).unwrap())
        .collect();
    assert!(fit.relative_residual < 1e-12);
    for (a, b) in eri(&vectors).iter().zip(eri(&rebuilt)) {
        assert!((a - b).abs() < 1e-12);
    }
    let x = fit.leaves();
    let z = fit.core();
    let direct: Vec<f64> = (0..16)
        .map(|i| {
            let mut sum = 0.0;
            for mu in 0..3 {
                for nu in 0..3 {
                    sum += x.get(i / 8, mu)
                        * x.get(i / 4 % 2, mu)
                        * z.get(mu, nu)
                        * x.get(i / 2 % 2, nu)
                        * x.get(i % 2, nu);
                }
            }
            sum
        })
        .collect();
    for (a, b) in direct.iter().zip(eri(&rebuilt)) {
        assert!((a - b).abs() < 1e-12);
    }
    let (e, _) = qemicore_tensor::linalg::eigh(&ctx, z).unwrap();
    assert!(e.iter().all(|v| *v >= -1e-12));
    for col in 0..x.cols() {
        assert!((qemicore_tensor::reduce::dot(x.column(col), x.column(col)) - 1.0).abs() < 1e-14);
    }
}

#[test]
fn general_density_contractions_and_bound_match_independent_dense_operators() {
    for rank in [1, 3] {
        check_dense_operators(rank, thc::Objective::Factors);
    }
}

#[test]
fn integral_objective_contractions_and_bound_match_independent_dense_operators() {
    for rank in [1, 3] {
        check_dense_operators(rank, thc::Objective::Integrals);
    }
}

fn check_dense_operators(rank: usize, objective: thc::Objective) {
    let ctx = Ctx::new();
    let vectors = fixture();
    let initial = thc::pair_leaves(&ctx, 2, rank).unwrap();
    let fit = thc::fit_thc(
        &ctx,
        &vectors,
        &initial,
        Settings {
            objective,
            ..Settings::default()
        },
    )
    .unwrap();
    if rank == 1 {
        assert!(fit.relative_residual > 0.1);
    } else {
        assert!(fit.relative_residual < 1e-12);
    }
    let rebuilt: Vec<_> = (0..2)
        .map(|l| fit.reconstruct_factor(&ctx, l).unwrap())
        .collect();
    let v = eri(&rebuilt);
    for density in [
        mat([1.0, 0.2, -0.4, 0.5]),
        mat([0.0, 0.4, -0.4, 0.0]),
        mat([2.0, 0.0, 0.0, 0.0]),
    ] {
        let (j, k) = fit.contract(&ctx, &density).unwrap();
        if rank == 3 && density.get(0, 0) == 0.0 {
            assert!((k.get(0, 1) - k.get(1, 0)).abs() > 0.1);
        }
        for p in 0..2 {
            for q in 0..2 {
                let mut j_ref = 0.0;
                let mut k_ref = 0.0;
                for r in 0..2 {
                    for s in 0..2 {
                        j_ref += v[8 * p + 4 * q + 2 * r + s] * density.get(r, s);
                        k_ref += v[8 * p + 4 * r + 2 * q + s] * density.get(r, s);
                    }
                }
                assert!((j.get(p, q) - j_ref).abs() < 2e-12);
                assert!((k.get(p, q) - k_ref).abs() < 2e-12);
            }
        }
    }
    let h = mat([-0.8, 0.12, 0.12, -0.3]);
    let dense = |v: &[f64]| {
        qemicore_ops::jordan_wigner::hamiltonian(&h, v)
            .unwrap()
            .to_matrix()
            .unwrap()
    };
    let (exact, _) = qemicore_tensor::linalg::eigh(&ctx, &dense(&eri(&vectors))).unwrap();
    let (approx, _) = qemicore_tensor::linalg::eigh(&ctx, &dense(&v)).unwrap();
    for (a, b) in exact.iter().zip(&approx) {
        assert!((a - b).abs() <= fit.replacement_error.magnitude() + 2e-12);
    }
    assert!(
        fit.replacement_error
            .source
            .as_deref()
            .unwrap()
            .contains("not an outward-rounded")
    );
}

#[test]
fn finite_iteration_stops_and_zero_operators_are_not_accuracy_claims() {
    let ctx = Ctx::new();
    let x = thc::pair_leaves(&ctx, 2, 1).unwrap();
    let initial = thc::fit_thc(
        &ctx,
        &fixture(),
        &x,
        Settings {
            max_iterations: 0,
            ..Settings::default()
        },
    )
    .unwrap();
    assert_eq!(initial.stop, Stop::IterationLimit);
    let stationary = thc::fit_thc(
        &ctx,
        &fixture(),
        &x,
        Settings {
            gradient_tolerance: 1e6,
            ..Settings::default()
        },
    )
    .unwrap();
    assert_eq!(stationary.stop, Stop::Stationary);
    assert!(stationary.relative_residual > 0.1);
    let zero = thc::fit_thc(&ctx, &[Matrix::zeros(2, 2)], &x, Settings::default()).unwrap();
    assert_eq!(zero.stop, Stop::ResidualTarget);
    assert_eq!(zero.relative_residual.to_bits(), 0.0_f64.to_bits());
    assert_eq!(
        zero.replacement_error.magnitude().to_bits(),
        0.0_f64.to_bits()
    );
}

#[test]
fn factor_scaling_and_leaf_gauges_preserve_the_fit() {
    let ctx = Ctx::new();
    let x = thc::pair_leaves(&ctx, 2, 3).unwrap();
    let mut changed = x.clone();
    for p in 0..2 {
        for mu in 0..3 {
            changed.set(p, mu, x.get(p, mu) * [-3.0, 0.2, 4.0][mu]);
        }
    }
    let base = thc::fit_thc(&ctx, &fixture(), &x, Settings::default()).unwrap();
    for scale in [-1e100, 1e-100, 2.0] {
        let w: Vec<_> = fixture()
            .iter()
            .map(|a| Matrix::zeros(2, 2).axpy(scale, a).unwrap())
            .collect();
        let fit = thc::fit_thc(&ctx, &w, &changed, Settings::default()).unwrap();
        assert!(fit.relative_residual < 1e-12);
        for l in 0..2 {
            let expected = base.reconstruct_factor(&ctx, l).unwrap();
            let got = fit.reconstruct_factor(&ctx, l).unwrap();
            for (a, b) in expected.as_slice().iter().zip(got.as_slice()) {
                assert!((a - b / scale).abs() < 1e-12);
            }
        }
    }
}

#[test]
fn malformed_inputs_conditioning_and_overflow_are_refused() {
    let ctx = Ctx::new();
    let w = fixture();
    let x = thc::pair_leaves(&ctx, 2, 1).unwrap();
    for bad in [
        mat([0.0, 0.3, 0.0, 0.0]),
        mat([0.0, 0.3e-100, 0.0, 0.0]),
        mat([f64::NAN, 0.0, 0.0, 0.0]),
        Matrix::zeros(1, 1),
    ] {
        assert_eq!(
            thc::fit_thc(&ctx, &[bad], &x, Settings::default())
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
    }
    for bad in [mat([1.0, 0.0, 1.0, 0.0]), Matrix::zeros(2, 1)] {
        assert_eq!(
            thc::fit_thc(&ctx, &w, &bad, Settings::default())
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
    }
    for setting in [
        Settings {
            max_iterations: 10001,
            ..Settings::default()
        },
        Settings {
            residual_target: f64::NAN,
            ..Settings::default()
        },
        Settings {
            residual_target: 1.0,
            ..Settings::default()
        },
        Settings {
            gradient_tolerance: 0.0,
            ..Settings::default()
        },
        Settings {
            metric_cutoff: 0.0,
            ..Settings::default()
        },
    ] {
        assert_eq!(
            thc::fit_thc(&ctx, &w, &x, setting).unwrap_err().code(),
            "INVALID_INPUT"
        );
    }
    assert_eq!(
        thc::pair_leaves(&ctx, usize::MAX, 1).unwrap_err().code(),
        "NUMERIC"
    );
    assert_eq!(
        thc::pair_leaves(&ctx, 2, 4).unwrap_err().code(),
        "INVALID_INPUT"
    );
    assert_eq!(
        thc::fit_thc(
            &ctx,
            &[mat([1e200, 0.0, 0.0, 1e200])],
            &x,
            Settings::default()
        )
        .unwrap_err()
        .code(),
        "NUMERIC"
    );
}

#[test]
fn retained_factors_enforce_indices_memory_and_cancellation() {
    let ctx = Ctx::new();
    let w = fixture();
    let x = thc::pair_leaves(&ctx, 2, 1).unwrap();
    let fit = thc::fit_thc(&ctx, &w, &x, Settings::default()).unwrap();
    assert_eq!(
        fit.reconstruct_factor(&ctx, 2).unwrap_err().code(),
        "INVALID_INPUT"
    );
    assert_eq!(
        fit.contract(&ctx, &Matrix::zeros(1, 1)).unwrap_err().code(),
        "INVALID_INPUT"
    );
    let tiny = Ctx::new().with_memory_limit(1);
    assert_eq!(
        thc::fit_thc(&tiny, &w, &x, Settings::default())
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(
        fit.contract(&tiny, &Matrix::identity(2))
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    ctx.cancel_token().cancel();
    assert_eq!(
        thc::fit_thc(&ctx, &w, &x, Settings::default())
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(
        fit.reconstruct_factor(&ctx, 0).unwrap_err().code(),
        "CANCELLED"
    );
    assert_eq!(
        fit.contract(&ctx, &Matrix::identity(2)).unwrap_err().code(),
        "CANCELLED"
    );
}

#[test]
fn output_reservation_lives_with_factors_without_four_index_storage() {
    let ctx = Ctx::new().with_memory_limit(32 << 20);
    let x = thc::pair_leaves(&ctx, 128, 128).unwrap();
    assert!(128_u64.pow(4) * 8 > ctx.memory().limit());
    let fit = thc::fit_thc(
        &ctx,
        &[Matrix::zeros(128, 128)],
        &x,
        Settings {
            max_iterations: 0,
            ..Settings::default()
        },
    )
    .unwrap();
    assert!(ctx.memory().used() > 0);
    let before = ctx.memory().used();
    assert_eq!(fit.reconstruct_factor(&ctx, 0).unwrap().rows(), 128);
    assert_eq!(ctx.memory().used(), before);
    drop(fit);
    assert_eq!(ctx.memory().used(), 0);
}
