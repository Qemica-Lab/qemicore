//! Fixed-corrected-operator representation bounds, checked against native sectors.
use qemicore_common::{ctx::Ctx, schema::error_term::ConfidenceBasis};
use qemicore_resource::{
    budget,
    encoding::{self, DoubleFactorized},
    hamiltonian::SpectralHamiltonian,
};
use qemicore_tensor::dense::Matrix;

fn matrix(a: [f64; 4]) -> Matrix<f64> {
    Matrix::from_col_major(2, 2, a.to_vec()).unwrap()
}
fn fixture() -> (Matrix<f64>, Vec<Matrix<f64>>) {
    (
        matrix([-0.8, 0.13, 0.13, -0.2]),
        vec![
            matrix([0.8, 0.2, 0.2, 0.15]),
            matrix([0.1, -0.06, -0.06, -0.3]),
        ],
    )
}
fn normal_ordered(t: &Matrix<f64>, vectors: &[Matrix<f64>]) -> Matrix<f64> {
    let a = encoding::corrected_one_body_from_vectors(&Matrix::zeros(t.rows(), t.cols()), vectors)
        .unwrap();
    t.axpy(-1.0, &a).unwrap()
}

#[test]
fn fixed_corrected_operator_bounds_every_two_orbital_particle_spin_sector() {
    let ctx = Ctx::new();
    let (h, vectors) = fixture();
    let full = DoubleFactorized::from_vectors(&ctx, &vectors, 0.0).unwrap();
    let reference = SpectralHamiltonian::new(&ctx, &h, &full, 0.7, -0.3).unwrap();
    for threshold in [0.0, 0.04, 0.2, 2.0] {
        let mut t = encoding::corrected_one_body_from_vectors(&h, &vectors).unwrap();
        // Distinguish an inherited dense/factor discrepancy from second truncation.
        t.set(0, 1, t.get(0, 1) + 0.02);
        t.set(1, 0, t.get(1, 0) + 0.02);
        let errors = budget::encoding_errors(&ctx, &h, &t, &vectors, threshold).unwrap();
        assert_eq!(
            errors.double,
            encoding::double_factorize(&ctx, &vectors, threshold).unwrap()
        );
        assert!((errors.single_one_body.magnitude() - 0.08).abs() < 1e-12);
        assert_eq!(errors.second_factorization.basis, ConfidenceBasis::Bound);
        let retained = DoubleFactorized::from_vectors(&ctx, &vectors, threshold).unwrap();
        let rebuilt: Vec<_> = (0..vectors.len())
            .map(|i| retained.reconstruct_factor(&ctx, i).unwrap())
            .collect();
        let hs = normal_ordered(&t, &vectors);
        let hd = normal_ordered(&t, &rebuilt);
        let single = SpectralHamiltonian::new(&ctx, &hs, &full, 0.7, -0.3).unwrap();
        let double = SpectralHamiltonian::new(&ctx, &hd, &retained, 0.7, -0.3).unwrap();
        for alpha in 0..=2 {
            for beta in 0..=2 {
                let exact = reference
                    .ground_state_sector(&ctx, alpha, beta)
                    .unwrap()
                    .energy;
                let sf = single
                    .ground_state_sector(&ctx, alpha, beta)
                    .unwrap()
                    .energy;
                let df = double
                    .ground_state_sector(&ctx, alpha, beta)
                    .unwrap()
                    .energy;
                assert!((sf - exact).abs() <= errors.single_one_body.magnitude() + 1e-12);
                assert!(
                    (df - exact).abs()
                        <= errors.double_one_body.magnitude()
                            + errors.second_factorization.magnitude()
                            + 1e-12
                );
            }
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn truncation_changes_the_normal_ordered_operator_even_when_t_is_exact() {
    let ctx = Ctx::new();
    let (h, vectors) = fixture();
    let t = encoding::corrected_one_body_from_vectors(&h, &vectors).unwrap();
    let errors = budget::encoding_errors(&ctx, &h, &t, &vectors, 0.2).unwrap();
    assert_eq!(
        errors.single_one_body.magnitude().to_bits(),
        0.0_f64.to_bits()
    );
    assert!(errors.double_one_body.magnitude() > 0.01);
    assert!(errors.second_factorization.magnitude() > 0.01);
    assert!(
        errors
            .double_one_body
            .source
            .as_deref()
            .unwrap()
            .contains("normal-ordering")
    );
}

#[test]
fn streamed_summary_and_bounds_fit_without_retaining_all_rotations_or_n4() {
    let n: usize = 32;
    let ctx = Ctx::new().with_memory_limit(1536 << 10);
    assert!((n.pow(4) * 8) as u64 > ctx.memory().limit());
    let h = Matrix::zeros(n, n);
    let mut w = Matrix::zeros(n, n);
    w.set(0, 0, 1.0);
    // Caller-owned input already exists. Additional full rotations would not fit.
    let vectors = vec![w; 256];
    assert!((vectors.len() * n * n * 8) as u64 > ctx.memory().limit());
    let t = encoding::corrected_one_body_from_vectors(&h, &vectors).unwrap();
    let errors = budget::encoding_errors(&ctx, &h, &t, &vectors, 0.1).unwrap();
    assert_eq!(errors.double.rank, 256);
    assert_eq!(errors.double.eigenvectors, 256);
    assert_eq!(
        errors.second_factorization.magnitude().to_bits(),
        0.0_f64.to_bits()
    );
    assert_eq!(
        errors.double_one_body.magnitude().to_bits(),
        0.0_f64.to_bits()
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn input_memory_cancellation_and_nonfinite_arithmetic_are_refused() {
    let (h, vectors) = fixture();
    let t = encoding::corrected_one_body_from_vectors(&h, &vectors).unwrap();
    let ctx = Ctx::new();
    for threshold in [-1.0, f64::NAN, f64::INFINITY] {
        assert_eq!(
            budget::encoding_errors(&ctx, &h, &t, &vectors, threshold)
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
    }
    for wrong in [
        Matrix::zeros(1, 1),
        matrix([0.0, 1.0, 0.0, 0.0]),
        matrix([f64::NAN, 0.0, 0.0, 0.0]),
    ] {
        assert_eq!(
            budget::encoding_errors(&ctx, &h, &wrong, &vectors, 0.0)
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
    }
    let tiny = Ctx::new().with_memory_limit(1);
    assert_eq!(
        budget::encoding_errors(&tiny, &h, &t, &vectors, 0.0)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(tiny.memory().used(), 0);
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert_eq!(
        budget::encoding_errors(&cancelled, &h, &t, &vectors, 0.0)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    let huge = matrix([1e308, 0.0, 0.0, 1e308]);
    assert_eq!(
        budget::encoding_errors(&ctx, &h, &huge, &vectors, 0.0)
            .unwrap_err()
            .code(),
        "NUMERIC"
    );
    assert_eq!(ctx.memory().used(), 0);
}

fn centered(m: &Matrix<f64>) -> Matrix<f64> {
    let dim = 1 << (2 * m.rows());
    let trace: f64 = (0..m.rows()).map(|p| m.get(p, p)).sum();
    qemicore_ops::jordan_wigner::hamiltonian(m, &vec![0.0; m.rows().pow(4)])
        .unwrap()
        .to_matrix()
        .unwrap()
        .axpy(-trace, &Matrix::identity(dim))
        .unwrap()
}

#[test]
fn amplified_offsets_restore_every_full_fock_matrix_element() {
    use qemicore_common::units::Energy;
    let ctx = Ctx::new();
    let (h, vectors) = fixture();
    let t = encoding::corrected_one_body_from_vectors(&h, &vectors).unwrap();
    let identity = Matrix::identity(16);
    for threshold in [0.0, 0.04, 0.2, 2.0] {
        let retained = DoubleFactorized::from_vectors(&ctx, &vectors, threshold).unwrap();
        let rebuilt: Vec<_> = (0..vectors.len())
            .map(|i| retained.reconstruct_factor(&ctx, i).unwrap())
            .collect();
        let offsets = encoding::energy_offsets(
            &ctx,
            &t,
            &vectors,
            retained.summary(),
            Energy::hartree(0.7),
            Energy::hartree(-0.3),
        )
        .unwrap();
        let lambdas = [
            encoding::lambda_single(&t, &vectors).unwrap(),
            encoding::lambda_double(&ctx, &t, retained.summary()).unwrap(),
        ];
        for (k, factors) in [&vectors, &rebuilt].into_iter().enumerate() {
            let mut block = centered(&t);
            for (l, w) in factors.iter().enumerate() {
                let c = centered(w);
                let norm: f64 = if k == 0 {
                    w.as_slice().iter().map(|v| v.abs()).sum()
                } else {
                    retained.summary().eigenvalues[l]
                        .iter()
                        .map(|v| v.abs())
                        .sum()
                };
                // Explicit amplified squared operator, not an energy shift
                // obtained by subtracting the function under test.
                block = block
                    .axpy(0.5, &c.matmul(&c).unwrap())
                    .unwrap()
                    .axpy(-0.25 * norm * norm, &identity)
                    .unwrap();
            }
            let normal = normal_ordered(&t, factors);
            let eri: Vec<f64> = (0..16)
                .map(|i| {
                    factors
                        .iter()
                        .map(|w| w.get(i / 8, i / 4 % 2) * w.get(i / 2 % 2, i % 2))
                        .sum()
                })
                .collect();
            let physical = qemicore_ops::jordan_wigner::hamiltonian(&normal, &eri)
                .unwrap()
                .to_matrix()
                .unwrap()
                .axpy(0.4, &identity)
                .unwrap();
            let restored = block.axpy(offsets[k].total, &identity).unwrap();
            for (a, b) in restored.as_slice().iter().zip(physical.as_slice()) {
                assert!(
                    (a - b).abs() < 2e-12,
                    "threshold {threshold}, encoding {k}: {a} != {b}"
                );
            }
            assert_eq!(
                offsets[k].amplification.to_bits(),
                lambdas[k].two_body.to_bits()
            );
            let (spectrum, _) = qemicore_tensor::linalg::eigh(&ctx, &block).unwrap();
            assert!(
                spectrum
                    .iter()
                    .all(|e| e.abs() <= lambdas[k].total() + 2e-12)
            );
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn offsets_have_hand_counted_signs_and_keep_energy_constants_separate() {
    use qemicore_common::units::Energy;
    let ctx = Ctx::new();
    let h = Matrix::from_col_major(1, 1, vec![-1.0]).unwrap();
    let vectors = vec![Matrix::from_col_major(1, 1, vec![0.8]).unwrap()];
    let t = encoding::corrected_one_body_from_vectors(&h, &vectors).unwrap();
    let summary = encoding::double_factorize(&ctx, &vectors, 0.0).unwrap();
    let offsets = encoding::energy_offsets(
        &ctx,
        &t,
        &vectors,
        &summary,
        Energy::hartree(0.7),
        Energy::hartree(-0.3),
    )
    .unwrap();
    for o in &offsets {
        assert!((o.one_body_trace + 0.68).abs() < 1e-14);
        assert!((o.factor_centering + 0.32).abs() < 1e-14);
        assert!((o.amplification - 0.16).abs() < 1e-14);
        assert!((o.total + 0.44).abs() < 1e-14);
        assert_eq!(o.nuclear_repulsion.to_bits(), 0.7_f64.to_bits());
        assert_eq!(o.core_energy.to_bits(), (-0.3_f64).to_bits());
    }
    let mut truncated = summary.clone();
    truncated.eigenvalues[0].clear();
    truncated.rank = 0;
    truncated.eigenvectors = 0;
    let absent = encoding::energy_offsets(
        &ctx,
        &t,
        &vectors,
        &truncated,
        Energy::hartree(0.0),
        Energy::hartree(0.0),
    )
    .unwrap();
    assert!((absent[1].total + 0.68).abs() < 1e-14);
    assert_eq!(absent[1].amplification.to_bits(), 0.0_f64.to_bits());
}

#[test]
fn offsets_refuse_malformed_summaries_inputs_overflow_and_cancellation() {
    use qemicore_common::units::Energy;
    let ctx = Ctx::new();
    let (t, vectors) = fixture();
    let summary = encoding::double_factorize(&ctx, &vectors, 0.1).unwrap();
    let run =
        |ctx: &Ctx, t: &Matrix<f64>, vectors: &[Matrix<f64>], d: &encoding::DoubleFactors, nuc| {
            encoding::energy_offsets(
                ctx,
                t,
                vectors,
                d,
                Energy::hartree(nuc),
                Energy::hartree(0.0),
            )
        };
    for k in 0..7 {
        let mut d = summary.clone();
        match k {
            0 => d.rank += 1,
            1 => d.eigenvectors += 1,
            2 => {
                d.eigenvalues.pop();
            }
            3 => d.eigenvalues[0][0] = f64::NAN,
            4 => d.threshold = -1.0,
            5 => d.threshold = f64::INFINITY,
            _ => {
                d.eigenvalues[0] = vec![0.0; 3];
                d.eigenvectors = d.eigenvalues.iter().map(Vec::len).sum();
            }
        }
        assert_eq!(
            run(&ctx, &t, &vectors, &d, 0.0).unwrap_err().code(),
            "INVALID_INPUT"
        );
    }
    for wrong in [
        Matrix::zeros(1, 1),
        matrix([0.0, 1.0, 0.0, 0.0]),
        matrix([f64::NAN, 0.0, 0.0, 0.0]),
    ] {
        assert_eq!(
            run(&ctx, &wrong, &vectors, &summary, 0.0)
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
        assert_eq!(
            run(&ctx, &t, &[wrong.clone(), wrong], &summary, 0.0)
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
    }
    assert_eq!(
        run(&ctx, &t, &vectors, &summary, f64::INFINITY)
            .unwrap_err()
            .code(),
        "INVALID_INPUT"
    );
    let huge = matrix([1e308, 0.0, 0.0, 1e308]);
    assert_eq!(
        run(&ctx, &huge, &vectors, &summary, 0.0)
            .unwrap_err()
            .code(),
        "NUMERIC"
    );
    assert_eq!(
        run(&ctx, &t, &[huge.clone(), huge], &summary, 0.0)
            .unwrap_err()
            .code(),
        "NUMERIC"
    );
    // No dimension-sized scratch is allocated by scalar accounting.
    assert!(
        run(
            &Ctx::new().with_memory_limit(1),
            &t,
            &vectors,
            &summary,
            0.0
        )
        .is_ok()
    );
    ctx.cancel_token().cancel();
    assert_eq!(
        run(&ctx, &t, &vectors, &summary, 0.0).unwrap_err().code(),
        "CANCELLED"
    );
}
