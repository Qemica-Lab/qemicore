//! Predeclared operator/eigenvalue gates: reported bound + 2e-12 Ha.
//! Rotation-only 64-bit replacement < 2e-12 Ha. No physical/circuit certificate.
use qemicore_common::{QError, ctx::Ctx};
use qemicore_resource::encoding::{DoubleFactorized, df_precision, df_rotation, givens};
use qemicore_tensor::{dense::Matrix, linalg::eigh};

fn fixture() -> (Matrix<f64>, Vec<Matrix<f64>>) {
    (
        Matrix::from_col_major(
            3,
            3,
            vec![-0.7, 0.13, -0.2, 0.13, -0.3, 0.11, -0.2, 0.11, 0.04],
        )
        .unwrap(),
        vec![
            Matrix::from_col_major(
                3,
                3,
                vec![0.8, 0.17, 0.06, 0.17, -0.2, 0.09, 0.06, 0.09, 0.15],
            )
            .unwrap(),
            Matrix::from_col_major(
                3,
                3,
                vec![-0.2, 0.05, -0.11, 0.05, 0.41, 0.23, -0.11, 0.23, -0.3],
            )
            .unwrap(),
            Matrix::zeros(3, 3),
        ],
    )
}

fn centered(m: &Matrix<f64>) -> Matrix<f64> {
    let a = qemicore_ops::jordan_wigner::hamiltonian(m, &vec![0.0; m.rows().pow(4)])
        .unwrap()
        .to_matrix()
        .unwrap();
    let trace: f64 = (0..m.rows()).map(|p| m.get(p, p)).sum();
    a.axpy(-trace, &Matrix::identity(a.rows())).unwrap()
}

fn rotated(ctx: &Ctx, values: &[f64], u: &Matrix<f64>, bits: Option<u32>) -> Matrix<f64> {
    let n = u.rows();
    let mut result = Matrix::zeros(n, n);
    for (i, &value) in values.iter().enumerate() {
        let column: Vec<_> = (0..n).map(|p| u.get(p, i)).collect();
        let finite = bits.map(|b| givens::prepare(ctx, &column, b).unwrap());
        let vector = finite
            .as_ref()
            .map_or(column.as_slice(), givens::Prepared::encoded);
        for p in 0..n {
            for q in 0..n {
                result.set(p, q, result.get(p, q) + value * vector[p] * vector[q]);
            }
        }
    }
    result
}

fn operators(
    ctx: &Ctx,
    t: &Matrix<f64>,
    factors: &DoubleFactorized<'_>,
    cb: u32,
    rb: u32,
) -> (Matrix<f64>, Matrix<f64>, Matrix<f64>) {
    let analysis = df_precision::analyze(ctx, t, factors.summary(), cb).unwrap();
    let (one, u) = eigh(ctx, t).unwrap();
    let dim = 1 << (2 * t.rows());
    let id = Matrix::identity(dim);
    let mut exact = centered(t);
    let mut coefficient = Matrix::zeros(dim, dim);
    let mut finite = Matrix::zeros(dim, dim);
    for (i, (values, rotation)) in std::iter::once((&one, &u))
        .chain(
            factors
                .summary()
                .eigenvalues
                .iter()
                .zip(factors.rotations()),
        )
        .enumerate()
    {
        let b = df_precision::prepare_branch(ctx, values, cb).unwrap();
        let c = centered(&rotated(ctx, &b.normalized, rotation, None));
        let d = centered(&rotated(ctx, &b.normalized, rotation, Some(rb)));
        let weight = analysis.branches[i].encoded_weight;
        if i == 0 {
            coefficient = coefficient.axpy(weight, &c).unwrap();
            finite = finite.axpy(weight, &d).unwrap();
        } else {
            coefficient = coefficient
                .axpy(2.0 * weight, &c.matmul(&c).unwrap())
                .unwrap()
                .axpy(-weight, &id)
                .unwrap();
            finite = finite
                .axpy(2.0 * weight, &d.matmul(&d).unwrap())
                .unwrap()
                .axpy(-weight, &id)
                .unwrap();
            let ideal = centered(&rotated(ctx, values, rotation, None));
            let norm: f64 = values.iter().map(|x| x.abs()).sum();
            exact = exact
                .axpy(0.5, &ideal.matmul(&ideal).unwrap())
                .unwrap()
                .axpy(-0.25 * norm * norm, &id)
                .unwrap();
        }
    }
    (exact, coefficient, finite)
}

#[test]
fn finite_projectors_bound_noncommuting_fock_operators_and_all_eigenvalues() {
    let ctx = Ctx::new();
    let (t, vectors) = fixture();
    let factors = DoubleFactorized::from_vectors(&ctx, &vectors, 0.02).unwrap();
    for (cb, rb) in [(1, 3), (4, 4), (10, 8), (64, 64)] {
        let a = df_rotation::analyze(&ctx, &t, &factors, cb, rb).unwrap();
        let (ideal, coefficient, finite) = operators(&ctx, &t, &factors, cb, rb);
        for (reference, bound) in [
            (&ideal, a.bound.as_hartree()),
            (&coefficient, a.rotation_bound.as_hartree()),
        ] {
            for e in eigh(&ctx, &finite.axpy(-1.0, reference).unwrap())
                .unwrap()
                .0
            {
                assert!(
                    e.abs() <= bound + 2e-12,
                    "cb={cb}, rb={rb}, error={e}, bound={bound}"
                );
            }
            for (x, y) in eigh(&ctx, reference)
                .unwrap()
                .0
                .iter()
                .zip(eigh(&ctx, &finite).unwrap().0)
            {
                assert!((x - y).abs() <= bound + 2e-12);
            }
        }
        assert_eq!(
            a.bound.as_hartree().to_bits(),
            (a.coefficients.bound.as_hartree() + a.rotation_bound.as_hartree()).to_bits()
        );
        assert_eq!(a.branches.last().unwrap().angles, 0);
        assert_eq!(
            a.branches.last().unwrap().bound.as_hartree().to_bits(),
            0.0_f64.to_bits()
        );
        if rb == 64 {
            assert!(a.rotation_bound.as_hartree() < 2e-12);
        } else {
            assert!(a.rotation_bound.as_hartree() > 1e-5);
        }
    }
}

#[test]
fn bounds_use_finite_weights_and_do_not_assume_rounded_orthogonality() {
    let ctx = Ctx::new();
    let (t, vectors) = fixture();
    let factors = DoubleFactorized::from_vectors(&ctx, &vectors, 0.02).unwrap();
    let a = df_rotation::analyze(&ctx, &t, &factors, 1, 3).unwrap();
    let (one, u) = eigh(&ctx, &t).unwrap();
    let mut nonorthogonal = false;
    for (i, (values, rotation)) in std::iter::once((&one, &u))
        .chain(
            factors
                .summary()
                .eigenvalues
                .iter()
                .zip(factors.rotations()),
        )
        .enumerate()
    {
        let b = df_precision::prepare_branch(&ctx, values, 1).unwrap();
        let mut eta = 0.0;
        let mut finite = Vec::new();
        for (j, v) in b.normalized.iter().enumerate() {
            let p = givens::prepare(
                &ctx,
                &(0..t.rows())
                    .map(|r| rotation.get(r, j))
                    .collect::<Vec<_>>(),
                3,
            )
            .unwrap();
            eta += 2.0 * v.abs() * p.projector_bound();
            finite.push(p.encoded().to_vec());
        }
        for j in 0..finite.len() {
            for k in 0..j {
                nonorthogonal |= finite[j]
                    .iter()
                    .zip(&finite[k])
                    .map(|(x, y)| x * y)
                    .sum::<f64>()
                    .abs()
                    > 1e-3;
            }
        }
        assert_eq!(
            a.branches[i].encoded_weight.as_hartree().to_bits(),
            a.coefficients.branches[i].encoded_weight.to_bits()
        );
        assert!((a.branches[i].conditional_bound - eta).abs() < 2e-12);
        let expected = a.coefficients.branches[i].encoded_weight
            * if i == 0 {
                eta
            } else {
                4.0 * b.encoded_norm * eta
            };
        assert!((a.branches[i].bound.as_hartree() - expected).abs() < 2e-12);
    }
    assert!(
        nonorthogonal,
        "fixture must exercise the nonorthogonal finite-column domain"
    );
}

#[test]
fn repetition_scaling_and_empty_factors_preserve_the_model() {
    let ctx = Ctx::new();
    let (t, vectors) = fixture();
    let factors = DoubleFactorized::from_vectors(&ctx, &vectors, 0.02).unwrap();
    let a = df_rotation::analyze(&ctx, &t, &factors, 5, 8).unwrap();
    let b = df_rotation::analyze(&ctx, &t, &factors, 5, 8).unwrap();
    assert_eq!(a.branches, b.branches);
    assert_eq!(a.bound, b.bound);
    let scaled: Vec<_> = vectors
        .iter()
        .map(|v| Matrix::zeros(v.rows(), v.cols()).axpy(2.0, v).unwrap())
        .collect();
    let scaled_factors = DoubleFactorized::from_vectors(&ctx, &scaled, 0.08).unwrap();
    let scaled_t = Matrix::zeros(t.rows(), t.cols()).axpy(4.0, &t).unwrap();
    let scaled_result = df_rotation::analyze(&ctx, &scaled_t, &scaled_factors, 5, 8).unwrap();
    assert!((scaled_result.bound.as_hartree() - 4.0 * a.bound.as_hartree()).abs() < 2e-12);
    let empty = DoubleFactorized::from_vectors(&ctx, &vectors, 100.0).unwrap();
    let e = df_rotation::analyze(&ctx, &t, &empty, 5, 8).unwrap();
    assert_eq!(e.coefficients.root_labels, vec![0]);
    assert!(
        e.branches[1..]
            .iter()
            .all(|b| b.angles == 0 && b.bound.as_hartree() == 0.0)
    );
    for (i, branch) in a.branches.iter().enumerate() {
        println!(
            "DF_ROTATION_FINGERPRINT {i} {} {} {} {} {} {}",
            branch.encoded_weight.as_hartree().to_bits(),
            branch.encoded_norm.to_bits(),
            branch.conditional_bound.to_bits(),
            branch.bound.as_hartree().to_bits(),
            branch.reconstruction_residual.to_bits(),
            branch.angles
        );
    }
    println!(
        "DF_ROTATION_FINGERPRINT total {} {}",
        a.rotation_bound.as_hartree().to_bits(),
        a.bound.as_hartree().to_bits()
    );
}

#[test]
fn shape_width_memory_and_live_cancellation_are_enforced() {
    use qemicore_common::ctx::{Progress, ProgressSink};
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    struct Cancel {
        ctx: Ctx,
        calls: AtomicUsize,
    }
    impl ProgressSink for Cancel {
        fn emit(&self, _: &Progress) {
            // Four coefficient branches finish first; cancel during rotation analysis.
            if self.calls.fetch_add(1, Ordering::SeqCst) == 4 {
                self.ctx.cancel_token().cancel();
            }
        }
    }
    let ctx = Ctx::new();
    let (t, vectors) = fixture();
    let factors = DoubleFactorized::from_vectors(&ctx, &vectors, 0.02).unwrap();
    for (cb, rb) in [(0, 8), (65, 8), (4, 2), (4, 65)] {
        assert!(matches!(
            df_rotation::analyze(&ctx, &t, &factors, cb, rb),
            Err(QError::InvalidInput { .. })
        ));
    }
    assert!(df_rotation::analyze(&ctx, &Matrix::identity(2), &factors, 4, 8).is_err());
    assert!(df_rotation::workspace_bytes(usize::MAX, 1).is_err());
    assert!(df_rotation::workspace_bytes(2, usize::MAX).is_err());
    let bytes = df_rotation::workspace_bytes(3, 3).unwrap();
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert!(matches!(
        df_rotation::analyze(&short, &t, &factors, 4, 8),
        Err(QError::MemoryExceeded { .. })
    ));
    assert_eq!(short.memory().used(), 0);
    let exact = Ctx::new().with_memory_limit(bytes);
    assert!(df_rotation::analyze(&exact, &t, &factors, 4, 8).is_ok());
    let base = Ctx::new();
    let cancelled = base.clone().with_progress(Arc::new(Cancel {
        ctx: base,
        calls: AtomicUsize::new(0),
    }));
    assert!(matches!(
        df_rotation::analyze(&cancelled, &t, &factors, 4, 8),
        Err(QError::Cancelled { .. })
    ));
    assert_eq!(cancelled.memory().used(), 0);
}

#[test]
fn streamed_rotations_match_retained_analysis_bitwise_for_every_branch() {
    let ctx = Ctx::new();
    let (t, vectors) = fixture();
    for threshold in [0.0, 0.02, 0.5, 100.0] {
        let retained = DoubleFactorized::from_vectors(&ctx, &vectors, threshold).unwrap();
        for (cb, rb) in [(1, 3), (10, 16), (64, 64)] {
            let a = df_rotation::analyze(&ctx, &t, &retained, cb, rb).unwrap();
            let b = df_rotation::analyze_vectors(&ctx, &t, &vectors, retained.summary(), cb, rb)
                .unwrap();
            assert_eq!(a.branches, b.branches);
            assert_eq!(a.bound, b.bound);
            assert_eq!(a.rotation_bound, b.rotation_bound);
            assert_eq!(a.coefficients.branches, b.coefficients.branches);
            assert_eq!(a.coefficients.root_labels, b.coefficients.root_labels);
            assert_eq!(a.coefficients.root.rows(), b.coefficients.root.rows());
            assert_eq!(a.coefficients.root.counts(), b.coefficients.root.counts());
            println!(
                "DF_ROTATION_STREAM_FINGERPRINT {} {cb} {rb} {} {}",
                threshold.to_bits(),
                b.bound.as_hartree().to_bits(),
                b.rotation_bound.as_hartree().to_bits()
            );
        }
    }
    let no_factors = qemicore_resource::encoding::DoubleFactors {
        rank: 0,
        eigenvectors: 0,
        eigenvalues: Vec::new(),
        threshold: 0.0,
    };
    let a = df_rotation::analyze_vectors(&ctx, &t, &[], &no_factors, 10, 16).unwrap();
    assert_eq!(a.branches.len(), 1);
    assert_eq!(a.coefficients.root_labels, vec![0]);
}

#[test]
fn streamed_rotations_refuse_stale_spectra_bad_inputs_and_cancel_in_rotation_stage() {
    use qemicore_common::ctx::{Progress, ProgressSink};
    use std::sync::Arc;
    struct Cancel(Ctx);
    impl ProgressSink for Cancel {
        fn emit(&self, event: &Progress) {
            if event.stage.ends_with("/df-rotation-stream") {
                self.0.cancel_token().cancel();
            }
        }
    }
    let ctx = Ctx::new();
    let (t, vectors) = fixture();
    let summary = qemicore_resource::encoding::double_factorize(&ctx, &vectors, 0.02).unwrap();
    for change in 0..4 {
        let mut stale = summary.clone();
        match change {
            0 => stale.eigenvalues[0][0] += 0.01,
            1 => stale.eigenvalues.swap(0, 1),
            2 => stale.threshold = 100.0,
            _ => {
                stale.eigenvalues.pop();
            }
        }
        assert!(matches!(
            df_rotation::analyze_vectors(&ctx, &t, &vectors, &stale, 4, 8),
            Err(QError::InvalidInput { .. })
        ));
    }
    for change in 0..3 {
        let mut bad = vectors.clone();
        match change {
            0 => bad[0] = Matrix::identity(2),
            1 => bad[0].set(0, 0, f64::NAN),
            _ => bad[0].set(0, 1, 0.99),
        }
        assert!(matches!(
            df_rotation::analyze_vectors(&ctx, &t, &bad, &summary, 4, 8),
            Err(QError::InvalidInput { .. })
        ));
    }
    let base = Ctx::new();
    let cancelled = base.clone().with_progress(Arc::new(Cancel(base)));
    assert!(matches!(
        df_rotation::analyze_vectors(&cancelled, &t, &vectors, &summary, 4, 8),
        Err(QError::Cancelled { .. })
    ));
    assert_eq!(cancelled.memory().used(), 0);
}

#[test]
fn streaming_fits_below_all_rotation_storage_and_admits_exact_peak() {
    let n = 40;
    let count = 100;
    let ctx = Ctx::new();
    let vectors: Vec<_> = (0..count)
        .map(|i| {
            let mut matrix = Matrix::zeros(n, n);
            for p in 0..n {
                matrix.set(p, p, (i + p + 1) as f64 / 1024.0);
            }
            matrix
        })
        .collect();
    let t = Matrix::identity(n);
    let summary = qemicore_resource::encoding::double_factorize(&ctx, &vectors, 0.0).unwrap();
    let bytes = df_rotation::workspace_bytes(n, count).unwrap();
    assert!(bytes < (8 * n * n * count) as u64);
    let exact = Ctx::new().with_memory_limit(bytes);
    assert!(matches!(
        DoubleFactorized::from_vectors(&exact, &vectors, 0.0),
        Err(QError::MemoryExceeded { .. })
    ));
    let a = df_rotation::analyze_vectors(&exact, &t, &vectors, &summary, 10, 16).unwrap();
    assert_eq!(a.branches.len(), count + 1);
    assert!(a.rotation_bound.as_hartree() < 2e-12);
    drop(a);
    assert_eq!(exact.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert!(matches!(
        df_rotation::analyze_vectors(&short, &t, &vectors, &summary, 10, 16),
        Err(QError::MemoryExceeded { .. })
    ));
    assert_eq!(short.memory().used(), 0);
}
