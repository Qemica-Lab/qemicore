//! Published THC logical costs and exact fitted-operator normalization.
use qemicore_common::ctx::Ctx;
use qemicore_resource::encoding::{
    self, BlockEncoding, Inputs, PrecisionSettings, TensorHypercontraction,
};
use qemicore_resource::thc::{self, Settings};
use qemicore_tensor::{dense::Matrix, linalg::eigh};

fn inputs(n: usize, lambda: f64) -> Inputs {
    Inputs {
        spin_orbitals: n,
        lambda,
        precision: 0.001,
        coefficient_bits: 10,
    }
}

#[test]
fn published_femoco_thc_costs_match_reference_to_the_toffoli() {
    // OpenFermion compute_cost_thc_test.py, the two-pass Lee et al. model.
    // These are cost-model fixtures, not native FeMoCo chemistry calculations.
    for (n, lambda, rank, beta, expected) in [
        (108, 306.3, 350, 16, (10912, 5_250_145_120, 2142)),
        (152, 1201.5, 450, 20, (16923, 31_938_980_976, 2196)),
    ] {
        let cost = TensorHypercontraction {
            rank,
            rotation_bits: beta,
        }
        .cost(&inputs(n, lambda))
        .unwrap();
        assert_eq!(
            (cost.toffolis_per_step, cost.toffolis, cost.logical_qubits),
            expected
        );
        assert_eq!(cost.toffolis, cost.toffolis_per_step * cost.steps);
        assert_eq!(cost.encoding, "tensor-hypercontraction");
        assert!(cost.model.contains("finite-register"));
    }
}

#[test]
fn small_registers_and_precision_extremes_are_costed_without_external_tools() {
    for n in [4, 6, 8, 16] {
        for rank in [n / 2, n, 2 * n] {
            for (coefficient_bits, rotation_bits) in [(1, 3), (10, 16), (64, 64)] {
                let i = Inputs {
                    coefficient_bits,
                    ..inputs(n, 3.5)
                };
                let cost = TensorHypercontraction {
                    rank,
                    rotation_bits,
                }
                .cost(&i)
                .unwrap();
                assert!(cost.toffolis_per_step > 0);
                assert!(cost.logical_qubits >= u64::try_from(n).unwrap());
                assert_eq!(cost.toffolis, cost.steps * cost.toffolis_per_step);
                let tighter = TensorHypercontraction {
                    rank,
                    rotation_bits,
                }
                .cost(&Inputs {
                    precision: 0.0001,
                    ..i
                })
                .unwrap();
                assert!(tighter.steps > cost.steps);
                assert_eq!(tighter.toffolis_per_step, cost.toffolis_per_step);
            }
        }
    }
}

#[test]
fn circuit_domain_and_exact_count_limits_are_refused() {
    let model = TensorHypercontraction {
        rank: 3,
        rotation_bits: 16,
    };
    for bad in [
        Inputs {
            spin_orbitals: 3,
            ..inputs(4, 1.0)
        },
        Inputs {
            lambda: f64::NAN,
            ..inputs(4, 1.0)
        },
        Inputs {
            lambda: 0.0,
            ..inputs(4, 1.0)
        },
        Inputs {
            precision: 0.0,
            ..inputs(4, 1.0)
        },
        Inputs {
            coefficient_bits: 65,
            ..inputs(4, 1.0)
        },
        inputs(8, 1.0),
    ] {
        assert_eq!(model.cost(&bad).unwrap_err().code(), "INVALID_INPUT");
    }
    for rotation_bits in [0, 2, 65] {
        assert_eq!(
            TensorHypercontraction {
                rotation_bits,
                ..model
            }
            .cost(&inputs(4, 1.0))
            .unwrap_err()
            .code(),
            "INVALID_INPUT"
        );
    }
    assert_eq!(
        TensorHypercontraction {
            rank: usize::MAX,
            ..model
        }
        .cost(&inputs(4, 1.0))
        .unwrap_err()
        .code(),
        "NUMERIC"
    );
    for lambda in [f64::MAX, 1e15] {
        assert_eq!(
            model.cost(&inputs(4, lambda)).unwrap_err().code(),
            "NUMERIC"
        );
    }
    assert_eq!(
        TensorHypercontraction {
            rank: 350,
            rotation_bits: 16
        }
        .cost(&inputs(108, 2e12))
        .unwrap_err()
        .code(),
        "NUMERIC"
    );
}

fn matrix(a: [f64; 4]) -> Matrix<f64> {
    Matrix::from_col_major(2, 2, a.to_vec()).unwrap()
}
fn eri(vectors: &[Matrix<f64>]) -> Vec<f64> {
    (0..16)
        .map(|i| {
            vectors
                .iter()
                .map(|w| w.get(i / 8, i / 4 % 2) * w.get(i / 2 % 2, i % 2))
                .sum()
        })
        .collect()
}
fn operator(h: &Matrix<f64>, v: &[f64]) -> Matrix<f64> {
    qemicore_ops::jordan_wigner::hamiltonian(h, v)
        .unwrap()
        .to_matrix()
        .unwrap()
}
fn centered(h: &Matrix<f64>) -> Matrix<f64> {
    operator(h, &[0.0; 16])
        .axpy(-h.get(0, 0) - h.get(1, 1), &Matrix::identity(16))
        .unwrap()
}
fn close(a: &Matrix<f64>, b: &Matrix<f64>, tolerance: f64) {
    for (x, y) in a.as_slice().iter().zip(b.as_slice()) {
        assert!((x - y).abs() < tolerance, "{x} != {y}");
    }
}

#[test]
fn native_thc_normalization_and_offset_restore_every_fock_matrix_entry() {
    let ctx = Ctx::new();
    let w = vec![
        matrix([0.8, 0.2, 0.2, -0.3]),
        matrix([0.1, -0.3, -0.3, 0.7]),
    ];
    let h = matrix([-0.8, 0.12, 0.12, -0.3]);
    for rank in [2, 3] {
        let fit = thc::fit_thc(
            &ctx,
            &w,
            &thc::pair_leaves(&ctx, 2, rank).unwrap(),
            Settings::default(),
        )
        .unwrap();
        let analysis =
            encoding::thc::analyze(&ctx, &h, &fit, 0.001, PrecisionSettings::default()).unwrap();
        let rebuilt: Vec<_> = (0..w.len())
            .map(|l| fit.reconstruct_factor(&ctx, l).unwrap())
            .collect();
        let v = eri(&rebuilt);
        let corrected = encoding::corrected_one_body(&h, &v).unwrap();
        close(&analysis.corrected_one_body, &corrected, 1e-12);
        let mut block = centered(&corrected);
        let leaves: Vec<_> = (0..rank)
            .map(|mu| {
                let x = fit.leaves().column(mu);
                centered(&matrix([
                    x[0] * x[0],
                    x[1] * x[0],
                    x[0] * x[1],
                    x[1] * x[1],
                ]))
            })
            .collect();
        for mu in 0..rank {
            for nu in 0..rank {
                block = block
                    .axpy(
                        0.5 * fit.core().get(mu, nu),
                        &leaves[mu].matmul(&leaves[nu]).unwrap(),
                    )
                    .unwrap();
            }
        }
        let restored = block
            .axpy(analysis.electronic_offset, &Matrix::identity(16))
            .unwrap();
        close(&restored, &operator(&h, &v), 2e-12);
        let (e, _) = eigh(&ctx, &block).unwrap();
        assert!(e.iter().all(|v| v.abs() <= analysis.lambda.total() + 2e-12));
        let direct_cost = TensorHypercontraction {
            rank,
            rotation_bits: 16,
        }
        .cost(&inputs(4, analysis.lambda.total()))
        .unwrap();
        assert_eq!(analysis.cost, direct_cost);
        let (original, _) = eigh(&ctx, &operator(&h, &eri(&w))).unwrap();
        let (retained, _) = eigh(&ctx, &restored).unwrap();
        for (a, b) in original.iter().zip(retained) {
            assert!((a - b).abs() <= fit.replacement_error.magnitude() + 2e-12);
        }
    }
}

#[test]
fn analysis_checks_shapes_memory_and_cancellation() {
    let ctx = Ctx::new();
    let fit = thc::fit_thc(
        &ctx,
        &[matrix([1.0, 0.0, 0.0, 0.4])],
        &thc::pair_leaves(&ctx, 2, 2).unwrap(),
        Settings::default(),
    )
    .unwrap();
    for h in [
        Matrix::zeros(1, 1),
        matrix([1.0, 0.4, 0.0, 1.0]),
        matrix([1e-100, 0.4e-100, 0.0, 1e-100]),
        matrix([f64::NAN, 0.0, 0.0, 1.0]),
    ] {
        assert_eq!(
            encoding::thc::analyze(&ctx, &h, &fit, 0.001, PrecisionSettings::default())
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
    }
    assert_eq!(
        encoding::thc::analyze(
            &Ctx::new().with_memory_limit(1),
            &Matrix::identity(2),
            &fit,
            0.001,
            PrecisionSettings::default()
        )
        .unwrap_err()
        .code(),
        "MEM_EXCEEDED"
    );
    ctx.cancel_token().cancel();
    assert_eq!(
        encoding::thc::analyze(
            &ctx,
            &Matrix::identity(2),
            &fit,
            0.001,
            PrecisionSettings::default()
        )
        .unwrap_err()
        .code(),
        "CANCELLED"
    );
}

#[test]
fn retained_analysis_memory_releases_without_a_four_index_tensor() {
    let ctx = Ctx::new().with_memory_limit(128 << 20);
    let n = 384;
    let leaves = thc::pair_leaves(&ctx, n, n).unwrap();
    let fit = thc::fit_thc(
        &ctx,
        &[Matrix::zeros(n, n)],
        &leaves,
        Settings {
            max_iterations: 0,
            ..Settings::default()
        },
    )
    .unwrap();
    let before = ctx.memory().used();
    let analysis = encoding::thc::analyze(
        &ctx,
        &Matrix::identity(n),
        &fit,
        0.001,
        PrecisionSettings::default(),
    )
    .unwrap();
    assert!(384_u64.pow(4) * 8 > ctx.memory().limit());
    assert_eq!(ctx.memory().used() - before, 384 * 384 * 8);
    drop(analysis);
    assert_eq!(ctx.memory().used(), before);
    drop(fit);
    assert_eq!(ctx.memory().used(), 0);
}
