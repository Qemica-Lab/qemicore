use super::super::{Objective, Settings, evaluate_objective, fit_thc, normalize, pair_leaves};
use super::*;
use qemicore_tensor::dual::Dual;

fn fixture() -> Vec<Matrix<f64>> {
    vec![
        Matrix::from_col_major(2, 2, vec![0.7, 0.2, 0.2, -0.3]).unwrap(),
        Matrix::from_col_major(2, 2, vec![0.1, -0.4, -0.4, 0.6]).unwrap(),
    ]
}

// Independent ordered-pair tensor loops, deliberately not the Gram identity.
fn dense_loss(
    vectors: &[Matrix<f64>],
    x: &Matrix<f64>,
    y: &Matrix<f64>,
    scale: f64,
    norm: f64,
) -> f64 {
    let n = x.rows();
    let mut sum = 0.0;
    for p in 0..n {
        for q in 0..n {
            for r in 0..n {
                for s in 0..n {
                    let mut difference = 0.0;
                    for (l, w) in vectors.iter().enumerate() {
                        let mut a = 0.0;
                        let mut b = 0.0;
                        for mu in 0..x.cols() {
                            a += x.get(p, mu) * x.get(q, mu) * y.get(mu, l);
                            b += x.get(r, mu) * x.get(s, mu) * y.get(mu, l);
                        }
                        difference += w.get(p, q) / scale * (w.get(r, s) / scale) - a * b;
                    }
                    sum += difference * difference;
                }
            }
        }
    }
    0.5 * sum / if norm == 0.0 { 1.0 } else { norm }
}

#[test]
fn full_tensor_loss_and_fixed_mixing_gradient_match_dense_and_duals() {
    let ctx = Ctx::new();
    let w = fixture();
    let x = Matrix::from_col_major(2, 2, vec![0.8, 0.3, -0.2, 0.7]).unwrap();
    let y = Matrix::from_col_major(2, 2, vec![0.4, -0.5, 0.1, 0.3]).unwrap();
    let norm = target_norm(&ctx, &w, 1.0).unwrap();
    let (loss, g) = loss_gradient(&ctx, &w, &x, &y, 1.0, norm).unwrap();
    assert!((loss - dense_loss(&w, &x, &y, 1.0, norm)).abs() < 1e-12);
    for index in 0..4 {
        let xd = Matrix::from_col_major(
            2,
            2,
            x.as_slice()
                .iter()
                .enumerate()
                .map(|(i, v)| Dual {
                    value: *v,
                    derivative: f64::from(i == index),
                })
                .collect(),
        )
        .unwrap();
        let yd = Matrix::from_col_major(
            2,
            2,
            y.as_slice().iter().map(|v| Dual::constant(*v)).collect(),
        )
        .unwrap();
        let (dual, _) = loss_gradient(&ctx, &w, &xd, &yd, 1.0, norm).unwrap();
        assert_eq!(loss.to_bits(), dual.value.to_bits());
        assert!((dual.derivative - g.as_slice()[index]).abs() < 1e-11);
        let eval = |h| {
            let mut z = x.clone();
            z.set(index % 2, index / 2, z.get(index % 2, index / 2) + h);
            dense_loss(&w, &z, &y, 1.0, norm)
        };
        assert!(((eval(1e-5) - eval(-1e-5)) / 2e-5 - g.as_slice()[index]).abs() < 2e-7);
    }
}

#[test]
fn variable_projection_gradient_matches_refitted_dense_differences() {
    let ctx = Ctx::new();
    let w = fixture();
    let mut x = Matrix::from_col_major(2, 2, vec![0.8, 0.3, -0.2, 0.7]).unwrap();
    normalize(&ctx, &mut x).unwrap();
    let settings = Settings {
        objective: Objective::Integrals,
        ..Settings::default()
    };
    let norm = target_norm(&ctx, &w, 1.0).unwrap();
    let state = evaluate_objective(&ctx, &w, &x, 1.0, norm, settings)
        .unwrap()
        .unwrap();
    assert!((state.loss - dense_loss(&w, &x, &state.mixing, 1.0, norm)).abs() < 1e-12);
    for p in 0..2 {
        for mu in 0..2 {
            let eval = |h| {
                let mut trial = x.clone();
                trial.set(p, mu, trial.get(p, mu) + h);
                normalize(&ctx, &mut trial).unwrap();
                let s = evaluate_objective(&ctx, &w, &trial, 1.0, norm, settings)
                    .unwrap()
                    .unwrap();
                dense_loss(&w, &trial, &s.mixing, 1.0, norm)
            };
            assert!(((eval(1e-5) - eval(-1e-5)) / 2e-5 - state.gradient.get(p, mu)).abs() < 2e-7);
        }
    }
}

#[test]
fn objective_is_not_the_factor_space_loss_and_full_rank_is_exact() {
    let ctx = Ctx::new();
    let w = fixture();
    for rank in [1, 2, 3] {
        let x = pair_leaves(&ctx, 2, rank).unwrap();
        let fit = fit_thc(
            &ctx,
            &w,
            &x,
            Settings {
                objective: Objective::Integrals,
                max_iterations: 0,
                ..Settings::default()
            },
        )
        .unwrap();
        let norm = target_norm(&ctx, &w, 1.0).unwrap();
        let dense = dense_loss(&w, fit.leaves(), fit.mixing(), 1.0, norm);
        assert!((0.5 * fit.relative_residual.powi(2) - dense).abs() < 1e-12);
        if rank == 3 {
            assert!(fit.relative_residual < 1e-12);
        } else {
            assert!((fit.relative_residual - fit.factor_relative_residual).abs() > 1e-4);
        }
    }
}

#[test]
fn integral_fit_recovers_rank_one_and_decreases_the_selected_loss() {
    let ctx = Ctx::new();
    let w = vec![Matrix::from_col_major(2, 2, vec![0.36, 0.48, 0.48, 0.64]).unwrap()];
    let x = pair_leaves(&ctx, 2, 1).unwrap();
    let fit = fit_thc(
        &ctx,
        &w,
        &x,
        Settings {
            objective: Objective::Integrals,
            gradient_tolerance: 1e-11,
            ..Settings::default()
        },
    )
    .unwrap();
    assert!(
        fit.relative_residual < 1e-8,
        "{:?}: {}",
        fit.stop,
        fit.relative_residual
    );
    assert!(fit.loss_history.len() > 2);
    assert!(fit.loss_history.windows(2).all(|w| w[1] < w[0]));
    assert!(fit.factor_relative_residual < 1e-8);
}

#[test]
fn additional_workspace_cancellation_zero_and_scale_are_explicit() {
    let ctx = Ctx::new();
    let w = fixture();
    let x = pair_leaves(&ctx, 2, 2).unwrap();
    let s = Settings {
        objective: Objective::Integrals,
        max_iterations: 0,
        ..Settings::default()
    };
    let base = fit_thc(&ctx, &w, &x, s).unwrap();
    for scale in [1e-80, 1e80] {
        let scaled: Vec<_> = w
            .iter()
            .map(|a| Matrix::zeros(2, 2).axpy(scale, a).unwrap())
            .collect();
        let f = fit_thc(&ctx, &scaled, &x, s).unwrap();
        assert!((f.relative_residual - base.relative_residual).abs() < 1e-12);
    }
    let zero = vec![Matrix::zeros(2, 2)];
    assert_eq!(
        fit_thc(&ctx, &zero, &x, s)
            .unwrap()
            .relative_residual
            .to_bits(),
        0.0f64.to_bits()
    );
    let n = 128;
    let l = 2;
    let required = super::super::size(n, 1, l, 0).unwrap() + workspace_bytes(n, l).unwrap();
    let limited = Ctx::new().with_memory_limit(required - 1);
    let initial = pair_leaves(&ctx, n, 1).unwrap();
    let vectors = vec![Matrix::identity(n); l];
    assert!(matches!(
        fit_thc(&limited, &vectors, &initial, s),
        Err(qemicore_common::QError::MemoryExceeded { .. })
    ));
    assert_eq!(limited.memory().used(), 0);
    ctx.cancel_token().cancel();
    assert!(fit_thc(&ctx, &w, &x, s).is_err());
}
