//! Native construction adapter tested before ordinary family dispatch is wired.
#[path = "../src/interaction/family_config.rs"]
mod family_config;
#[path = "../src/interaction/family_provider.rs"]
mod family_provider;
#[path = "../src/interaction/selection/frame.rs"]
pub(crate) mod frame;
mod selection {
    pub(crate) use super::frame;
}

use family_provider::Provider;
use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_resource::{budget, encoding::DoubleFactorized, thc};
use qemicore_tensor::{dense::Matrix, workspace::Reservation};
use serde_json::json;

fn matrix(values: [f64; 4]) -> Matrix<f64> {
    Matrix::from_col_major(2, 2, values.to_vec()).unwrap()
}

fn source() -> [Matrix<f64>; 3] {
    [
        matrix([0.7, 0.3, 0.3, -0.2]),
        matrix([0.1, -0.2, -0.2, 0.6]),
        Matrix::zeros(2, 2),
    ]
}

fn controls(objective: &str) -> family_config::Resolved {
    family_config::resolve(
        &serde_json::from_value(json!({
            "cholesky_threshold":1e-12,"replacement_target_ha":1e-8,
            "objective":"logical_toffolis",
            "candidates":[
                {"kind":"spectral","spectral_threshold":0.02},
                {"kind":"thc","rank":2}, {"kind":"thc","rank":3},
                {"kind":"spectral","spectral_threshold":1e6}
            ],
            "thc":{"objective":objective,"max_iterations":0}
        }))
        .unwrap(),
    )
    .unwrap()
}

fn close(a: &Matrix<f64>, b: &Matrix<f64>) {
    assert_eq!((a.rows(), a.cols()), (b.rows(), b.cols()));
    for (x, y) in a.as_slice().iter().zip(b.as_slice()) {
        assert!((x - y).abs() < 1e-10, "{x} != {y}");
    }
}

// Independent explicit congruence, not the production ao2mo/matmul helper.
fn project(w: &Matrix<f64>, c: &Matrix<f64>) -> Matrix<f64> {
    let mut out = Matrix::zeros(c.cols(), c.cols());
    for i in 0..c.cols() {
        for j in 0..c.cols() {
            let mut sum = 0.;
            for p in 0..c.rows() {
                for q in 0..c.rows() {
                    sum += c.get(p, i) * w.get(p, q) * c.get(q, j);
                }
            }
            out.set(i, j, sum);
        }
    }
    out
}

#[test]
fn both_families_replay_native_fits_bounds_and_inverse_congruence() {
    let ctx = Ctx::new();
    let source = source();
    let frame = frame::build(&ctx, &matrix([1.2, 0.2, 0.2, 0.8]), &source, 1e-10).unwrap();
    let held = ctx.memory().used();
    assert_eq!(frame.q_hash.len(), 64);
    assert_eq!(frame.back_hash.len(), 64);
    assert!(frame.metric_residual <= 1e-8 && frame.inverse_residual <= 1e-8);
    for objective in ["factors", "integrals"] {
        let controls = controls(objective);
        for index in 0..controls.spec().candidates.len() {
            assert!(controls.request(index).is_ok());
            let bytes =
                family_provider::workspace_bytes(2, source.len(), &controls, index).unwrap();
            family_provider::with_provider(&ctx, &frame, &controls, index, |candidate| {
                assert_eq!(ctx.memory().used(), held + bytes);
                let retained: Vec<Matrix<f64>> = match &candidate.provider {
                    Provider::Spectral { fit, ao } => {
                        let replay = DoubleFactorized::from_vectors(
                            &ctx,
                            &frame.factors,
                            fit.summary().threshold,
                        )?;
                        assert_eq!(fit.summary(), replay.summary());
                        assert_eq!(ao.weights(), &fit.summary().eigenvalues);
                        let bound = budget::spectral_factorization(&ctx, &frame.factors, &replay)?;
                        assert_eq!(
                            candidate.replacement_bound.as_hartree().to_bits(),
                            bound.magnitude().to_bits()
                        );
                        (0..source.len())
                            .map(|l| replay.reconstruct_factor(&ctx, l))
                            .collect::<Result<_>>()?
                    }
                    Provider::Thc { fit, ao } => {
                        let expected_rank = index + 1;
                        assert_eq!(fit.leaves().cols(), expected_rank);
                        assert_eq!(ao.leaves().cols(), expected_rank);
                        let initial = thc::pair_leaves(&ctx, 2, expected_rank)?;
                        let replay =
                            thc::fit_thc(&ctx, &frame.factors, &initial, controls.fit().unwrap())?;
                        assert_eq!(fit.leaves(), replay.leaves());
                        assert_eq!(fit.mixing(), replay.mixing());
                        assert_eq!(fit.stop, replay.stop);
                        assert_eq!(fit.objective, replay.objective);
                        assert_eq!(fit.loss_history, replay.loss_history);
                        assert_eq!(
                            candidate.replacement_bound.as_hartree().to_bits(),
                            replay.replacement_error.magnitude().to_bits()
                        );
                        (0..source.len())
                            .map(|l| replay.reconstruct_factor(&ctx, l))
                            .collect::<Result<_>>()?
                    }
                };
                for (l, value) in retained.iter().enumerate() {
                    close(
                        &candidate.provider.reconstruct(&ctx, l)?,
                        &project(value, &frame.back.transpose()),
                    );
                }
                assert!(candidate.provider.operator().supports_density_differences());
                let (j, k) = candidate
                    .provider
                    .operator()
                    .build_jk(&ctx, &Matrix::identity(2))?;
                assert!(j.all_finite() && k.all_finite());
                if index == 3 {
                    assert_eq!(j.max_abs().to_bits(), 0_f64.to_bits());
                    assert_eq!(k.max_abs().to_bits(), 0_f64.to_bits());
                    assert!(candidate.replacement_bound.as_hartree() > 0.);
                }
                Ok(())
            })
            .unwrap();
            assert_eq!(ctx.memory().used(), held);
        }
    }
    drop(frame);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn exact_short_and_live_parent_admission_cannot_reuse_candidate_quota() {
    let source_ctx = Ctx::new();
    let frame = frame::build(&source_ctx, &Matrix::identity(2), &source(), 1e-10).unwrap();
    let controls = controls("integrals");
    for index in 0..4 {
        let bytes = family_provider::workspace_bytes(2, 3, &controls, index).unwrap();
        let ctx = Ctx::new().with_memory_limit(bytes);
        let scratch = family_provider::with_provider(&ctx, &frame, &controls, index, |candidate| {
            assert_eq!(ctx.memory().used(), bytes);
            // Callback scratch must not borrow the private provider allowance.
            assert!(matches!(
                ctx.reserve_memory(1),
                Err(QError::MemoryExceeded { .. })
            ));
            candidate.provider.mean_field_workspace_bytes()
        })
        .unwrap();
        assert_eq!(ctx.memory().used(), 0);
        let admitted = Ctx::new().with_memory_limit(bytes + scratch);
        family_provider::with_provider(&admitted, &frame, &controls, index, |candidate| {
            candidate
                .provider
                .operator()
                .build_jk(&admitted, &Matrix::identity(2))?;
            assert_eq!(admitted.memory().used(), bytes);
            Ok(())
        })
        .unwrap();
        assert_eq!(admitted.memory().used(), 0);
        let short = Ctx::new().with_memory_limit(bytes - 1);
        assert!(matches!(
            family_provider::with_provider(&short, &frame, &controls, index, |_| -> Result<()> {
                panic!("short")
            }),
            Err(QError::MemoryExceeded { .. })
        ));
        assert_eq!(short.memory().used(), 0);
        let live = Reservation::new(&ctx, 1 << 20).unwrap();
        assert!(matches!(
            family_provider::with_provider(&ctx, &frame, &controls, index, |_| -> Result<()> {
                panic!("live")
            }),
            Err(QError::MemoryExceeded { .. })
        ));
        assert_eq!(ctx.memory().used(), live.bytes());
    }
}

#[test]
fn owned_results_errors_and_post_consumer_cancellation_release_the_envelope() {
    let source_ctx = Ctx::new();
    let frame = frame::build(&source_ctx, &Matrix::identity(2), &source(), 1e-10).unwrap();
    let controls = controls("factors");
    for index in 0..4 {
        let ctx = Ctx::new();
        let bound = family_provider::with_provider(&ctx, &frame, &controls, index, |c| {
            Ok(c.replacement_bound)
        })
        .unwrap();
        assert!(bound.as_hartree().is_finite());
        assert_eq!(ctx.memory().used(), 0);
        let result: Result<()> =
            family_provider::with_provider(&ctx, &frame, &controls, index, |_| {
                Err(QError::InvalidInput {
                    field: "consumer".into(),
                    message: "test failure".into(),
                })
            });
        assert!(matches!(result, Err(QError::InvalidInput { .. })));
        assert_eq!(ctx.memory().used(), 0);
        assert!(matches!(
            family_provider::with_provider(&ctx, &frame, &controls, index, |_| {
                ctx.cancel_token().cancel();
                Ok(())
            }),
            Err(QError::Cancelled { .. })
        ));
        assert_eq!(ctx.memory().used(), 0);
        assert!(matches!(
            family_provider::with_provider(&ctx, &frame, &controls, index, |_| -> Result<()> {
                panic!("cancelled")
            }),
            Err(QError::Cancelled { .. })
        ));
    }
}

#[test]
fn invalid_prices_and_indices_fail_before_any_consumer() {
    let controls = controls("factors");
    for (n, count, index) in [
        (0, 1, 0),
        (1, 1, 0),
        (129, 1, 0),
        (2, 0, 0),
        (2, usize::MAX, 0),
        (2, usize::MAX, 1),
        (2, 1, 4),
        (3, 1, 0),
    ] {
        assert!(family_provider::workspace_bytes(n, count, &controls, index).is_err());
    }
    let ctx = Ctx::new();
    let frame = frame::build(&ctx, &Matrix::identity(2), &source(), 1e-10).unwrap();
    let held = ctx.memory().used();
    assert!(
        family_provider::with_provider(&ctx, &frame, &controls, 4, |_| -> Result<()> {
            panic!("invalid")
        })
        .is_err()
    );
    assert_eq!(ctx.memory().used(), held);
}

#[test]
fn failed_local_fit_is_not_an_uncostable_candidate() {
    let ctx = Ctx::new();
    let n = 16;
    let factors = [Matrix::from_col_major(n, n, vec![1.; n * n]).unwrap()];
    let frame = frame::build(&ctx, &Matrix::identity(n), &factors, 1e-10).unwrap();
    let held = ctx.memory().used();
    let controls = family_config::resolve(
        &serde_json::from_value(json!({
            "cholesky_threshold":1e-12,"replacement_target_ha":1e-8,
            "objective":"logical_toffolis", "candidates":[{"kind":"thc","rank":136}],
            "thc":{"max_iterations":0,"metric_cutoff":0.01}
        }))
        .unwrap(),
    )
    .unwrap();
    let initial = thc::pair_leaves(&ctx, n, 136).unwrap();
    assert!(thc::fit_thc(&ctx, &frame.factors, &initial, controls.fit().unwrap()).is_err());
    let result = family_provider::with_provider(&ctx, &frame, &controls, 0, |_| -> Result<()> {
        panic!("failed fit")
    });
    assert!(matches!(result, Err(QError::InvalidInput { .. })));
    assert_eq!(ctx.memory().used(), held);
}

fn fingerprint() -> Vec<u64> {
    let ctx = Ctx::new();
    let frame = frame::build(&ctx, &matrix([1.2, 0.2, 0.2, 0.8]), &source(), 1e-10).unwrap();
    let mut bits = Vec::new();
    for objective in ["factors", "integrals"] {
        let controls = controls(objective);
        for index in 0..4 {
            family_provider::with_provider(&ctx, &frame, &controls, index, |candidate| {
                bits.push(candidate.replacement_bound.as_hartree().to_bits());
                for l in 0..frame.factors.len() {
                    bits.extend(
                        candidate
                            .provider
                            .reconstruct(&ctx, l)?
                            .as_slice()
                            .iter()
                            .map(|x| x.to_bits()),
                    );
                }
                let (j, k) = candidate
                    .provider
                    .operator()
                    .build_jk(&ctx, &matrix([0.6, -0.2, -0.2, 0.3]))?;
                bits.extend(j.as_slice().iter().chain(k.as_slice()).map(|x| x.to_bits()));
                Ok(())
            })
            .unwrap();
        }
    }
    bits
}

#[test]
fn complete_candidate_construction_is_identical_with_one_two_and_eight_threads() {
    let mut expected = None;
    for threads in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let actual = pool.install(fingerprint);
        assert_eq!(actual.len(), 168);
        if let Some(expected) = &expected {
            assert_eq!(&actual, expected);
        } else {
            expected = Some(actual);
        }
    }
}
