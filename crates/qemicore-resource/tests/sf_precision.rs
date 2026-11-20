//! Nested finite SF tables checked against explicit full-Fock operators.
use qemicore_common::{QError, ctx::Ctx, units::Energy};
use qemicore_resource::encoding::{self, alias::Table, sf_precision};
use qemicore_tensor::{dense::Matrix, linalg::eigh};

fn fixture() -> (Matrix<f64>, Vec<Matrix<f64>>) {
    let m = |v: [f64; 4]| Matrix::from_col_major(2, 2, v.to_vec()).unwrap();
    (
        m([-0.71, 0.19, 0.19, -0.23]),
        vec![m([0.8, 0.21, 0.21, 0.13]), m([-0.17, 0.07, 0.07, 0.31])],
    )
}
fn centered(m: &Matrix<f64>) -> Matrix<f64> {
    let n = m.rows();
    let out = qemicore_ops::jordan_wigner::hamiltonian(m, &vec![0.0; n.pow(4)])
        .unwrap()
        .to_matrix()
        .unwrap();
    let trace: f64 = (0..n).map(|p| m.get(p, p)).sum();
    out.axpy(-trace, &Matrix::identity(out.rows())).unwrap()
}
fn counts(table: &Table<'_>) -> Vec<u128> {
    if table.bits() > 8 {
        return table.counts().to_vec();
    }
    let mut counts = vec![0; table.rows().len()];
    for (i, row) in table.rows().iter().enumerate() {
        for sigma in 0..(1_u64 << table.bits()) {
            counts[if sigma < row.keep { i } else { row.alternate }] += 1;
        }
    }
    assert_eq!(counts, table.counts());
    counts
}
fn conditional(ctx: &Ctx, matrix: &Matrix<f64>, bits: u32) -> Matrix<f64> {
    let prepared = sf_precision::prepare_branch(ctx, matrix, bits).unwrap();
    let n = matrix.rows();
    let mut rebuilt = Matrix::zeros(n, n);
    if let Some(table) = &prepared.table {
        let counts = counts(table);
        let mut i = 0;
        for q in 0..n {
            for p in 0..=q {
                let c = if p == q {
                    matrix.get(p, q)
                } else {
                    matrix.get(p, q) + matrix.get(q, p)
                };
                let value = c.signum() * counts[i] as f64
                    / table.denominator() as f64
                    / if p == q { 1.0 } else { 2.0 };
                rebuilt.set(p, q, value);
                rebuilt.set(q, p, value);
                i += 1;
            }
        }
    }
    assert_eq!(rebuilt.as_slice(), prepared.normalized.as_slice());
    rebuilt
}
fn operators(
    ctx: &Ctx,
    t: &Matrix<f64>,
    vectors: &[Matrix<f64>],
    bits: u32,
) -> (Matrix<f64>, Matrix<f64>, f64) {
    let analysis = sf_precision::analyze(ctx, t, vectors, bits).unwrap();
    assert_eq!(
        analysis.lambda.as_hartree().to_bits(),
        encoding::lambda_single(t, vectors)
            .unwrap()
            .total()
            .to_bits()
    );
    let root_counts = counts(&analysis.root);
    let mut ideal = centered(t);
    let mut actual = Matrix::zeros(ideal.rows(), ideal.cols());
    let id = Matrix::identity(ideal.rows());
    for (i, m) in std::iter::once(t).chain(vectors).enumerate() {
        let b = centered(&conditional(ctx, m, bits));
        let weight = analysis.lambda.as_hartree() * root_counts[i] as f64
            / analysis.root.denominator() as f64;
        if i == 0 {
            actual = actual.axpy(weight, &b).unwrap();
        } else {
            actual = actual
                .axpy(2.0 * weight, &b.matmul(&b).unwrap())
                .unwrap()
                .axpy(-weight, &id)
                .unwrap();
            let c = centered(m);
            let norm: f64 = m.as_slice().iter().map(|x| x.abs()).sum();
            ideal = ideal
                .axpy(0.5, &c.matmul(&c).unwrap())
                .unwrap()
                .axpy(-0.25 * norm * norm, &id)
                .unwrap();
        }
    }
    (ideal, actual, analysis.bound.as_hartree())
}

#[test]
fn enumerated_nested_tables_bound_full_fock_operator_and_every_eigenvalue() {
    let ctx = Ctx::new();
    let (t, vectors) = fixture();
    for bits in [1, 2, 4, 8, 16, 64] {
        let (ideal, actual, bound) = operators(&ctx, &t, &vectors, bits);
        let delta = actual.axpy(-1.0, &ideal).unwrap();
        for value in eigh(&ctx, &delta).unwrap().0 {
            assert!(value.abs() <= bound + 2e-12);
        }
        for (a, b) in eigh(&ctx, &ideal)
            .unwrap()
            .0
            .iter()
            .zip(eigh(&ctx, &actual).unwrap().0)
        {
            assert!((a - b).abs() <= bound + 2e-12);
        }
        if bits == 1 {
            assert!(bound > 1e-3);
        }
        if bits == 64 {
            assert!(bound < 1e-12);
        }
    }
}

#[test]
fn fixed_ideal_restoration_includes_the_changed_amplification_identity() {
    let ctx = Ctx::new();
    let (t, vectors) = fixture();
    let corrections =
        encoding::corrected_one_body_from_vectors(&Matrix::zeros(2, 2), &vectors).unwrap();
    let h = t.axpy(-1.0, &corrections).unwrap();
    let mut eri = vec![0.0; 16];
    for p in 0..2 {
        for q in 0..2 {
            for r in 0..2 {
                for s in 0..2 {
                    for w in &vectors {
                        eri[8 * p + 4 * q + 2 * r + s] += w.get(p, q) * w.get(r, s);
                    }
                }
            }
        }
    }
    let reference = qemicore_ops::jordan_wigner::hamiltonian(&h, &eri)
        .unwrap()
        .to_matrix()
        .unwrap();
    let id = Matrix::identity(reference.rows());
    let reference = reference.axpy(0.8, &id).unwrap();
    let summary = encoding::double_factorize(&ctx, &vectors, 0.0).unwrap();
    let offset = encoding::energy_offsets(
        &ctx,
        &t,
        &vectors,
        &summary,
        Energy::hartree(1.1),
        Energy::hartree(-0.3),
    )
    .unwrap()[0]
        .total;
    let (ideal, actual, bound) = operators(&ctx, &t, &vectors, 1);
    let restored = ideal.axpy(offset, &id).unwrap();
    for (a, b) in restored.as_slice().iter().zip(reference.as_slice()) {
        assert!((a - b).abs() < 2e-12);
    }
    let finite = actual.axpy(offset, &id).unwrap();
    for (a, b) in eigh(&ctx, &finite)
        .unwrap()
        .0
        .iter()
        .zip(eigh(&ctx, &reference).unwrap().0)
    {
        assert!((a - b).abs() <= bound + 2e-12);
    }
    let analysis = sf_precision::analyze(&ctx, &t, &vectors, 1).unwrap();
    let changed_identity: f64 = analysis.branches[1..]
        .iter()
        .map(|b| b.encoded_weight - b.original_weight)
        .sum();
    assert!(
        changed_identity.abs() > 1e-3,
        "fixture must distinguish fixed from silently changed restoration"
    );
}

#[test]
fn zero_branches_keep_their_labels_and_pair_quantization_keeps_symmetry() {
    let ctx = Ctx::new();
    let (t, mut vectors) = fixture();
    vectors.insert(0, Matrix::zeros(2, 2));
    vectors.push(Matrix::zeros(2, 2));
    for one_body in [&t, &Matrix::zeros(2, 2)] {
        for bits in [1, 10, 64] {
            let a = sf_precision::analyze(&ctx, one_body, &vectors, bits).unwrap();
            assert_eq!(a.branches.len(), vectors.len() + 1);
            for index in [1, 4] {
                assert_eq!(a.root.counts()[index], 0);
                assert_eq!(
                    a.branches[index].conditional_bound.to_bits(),
                    0_f64.to_bits()
                );
            }
            if one_body.as_slice().iter().all(|x| *x == 0.0) {
                assert_eq!(a.root.counts()[0], 0);
            }
            for m in &vectors {
                let b = sf_precision::prepare_branch(&ctx, m, bits).unwrap();
                assert!(b.normalized.is_symmetric(0.0));
            }
        }
    }
}

#[test]
fn domain_overflow_admission_and_cancellation_refuse_partial_answers() {
    let ctx = Ctx::new();
    let (t, vectors) = fixture();
    for bits in [0, 65, u32::MAX] {
        assert!(sf_precision::analyze(&ctx, &t, &vectors, bits).is_err());
    }
    for m in [
        Matrix::zeros(0, 0),
        Matrix::zeros(2, 1),
        Matrix::from_col_major(2, 2, vec![1.0, 0.1, 0.3, 1.0]).unwrap(),
        // Shaped like the one-body matrix, so the nonfinite entry and the
        // entrywise-norm overflow are what is refused, not a shape mismatch.
        Matrix::from_col_major(2, 2, vec![f64::NAN, 0.0, 0.0, 1.0]).unwrap(),
        Matrix::from_col_major(2, 2, vec![f64::MAX, 0.0, 0.0, f64::MAX]).unwrap(),
    ] {
        assert!(sf_precision::analyze(&ctx, &t, &[m], 10).is_err());
    }
    let huge = Matrix::from_col_major(1, 1, vec![f64::MAX]).unwrap();
    assert!(sf_precision::analyze(&ctx, &huge, std::slice::from_ref(&huge), 10).is_err());
    assert!(sf_precision::analyze(&ctx, &Matrix::zeros(2, 2), &[], 10).is_err());
    assert!(sf_precision::workspace_bytes(usize::MAX, 1).is_err());
    assert!(sf_precision::workspace_bytes(1, usize::MAX).is_err());
    let m = Matrix::identity(128);
    let bytes = sf_precision::workspace_bytes(128, 1).unwrap();
    let limited = Ctx::new().with_memory_limit(bytes - 1);
    assert!(matches!(
        sf_precision::analyze(&limited, &m, std::slice::from_ref(&m), 10),
        Err(QError::MemoryExceeded { .. })
    ));
    assert_eq!(limited.memory().used(), 0);
    ctx.cancel_token().cancel();
    assert!(matches!(
        sf_precision::analyze(&ctx, &t, &vectors, 10),
        Err(QError::Cancelled { .. })
    ));
}

#[test]
fn streamed_conditionals_and_retained_root_history_obey_memory_budget() {
    let n = 32768;
    let m = Matrix::identity(1);
    let vectors = vec![m.clone(); n];
    let ctx = Ctx::new().with_memory_limit(sf_precision::workspace_bytes(1, n).unwrap());
    let a = sf_precision::analyze(&ctx, &m, &vectors, 10).unwrap();
    assert!(ctx.memory().used() > 0);
    assert_eq!(a.branches.len(), n + 1);
    drop(a);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn physical_scaling_preserves_tables_and_scales_energy_bounds_linearly() {
    let ctx = Ctx::new();
    let (t, vectors) = fixture();
    let scaled_t =
        Matrix::from_col_major(2, 2, t.as_slice().iter().map(|v| 4.0 * v).collect()).unwrap();
    let scaled_vectors: Vec<_> = vectors.iter().map(|w| w.axpy(1.0, w).unwrap()).collect();
    for bits in [1, 10, 64] {
        let a = sf_precision::analyze(&ctx, &t, &vectors, bits).unwrap();
        let b = sf_precision::analyze(&ctx, &scaled_t, &scaled_vectors, bits).unwrap();
        assert_eq!(a.root.rows(), b.root.rows());
        assert_eq!(a.root.counts(), b.root.counts());
        assert_eq!(
            (4.0 * a.lambda.as_hartree()).to_bits(),
            b.lambda.as_hartree().to_bits()
        );
        assert_eq!(
            (4.0 * a.bound.as_hartree()).to_bits(),
            b.bound.as_hartree().to_bits()
        );
        for (x, y) in a.branches.iter().zip(&b.branches) {
            assert_eq!(x.l1_error.to_bits(), y.l1_error.to_bits());
        }
    }
}

#[test]
fn live_progress_cancellation_cannot_return_a_passing_coefficient_analysis() {
    use qemicore_common::ctx::{Progress, ProgressSink};
    use std::sync::Arc;
    struct Cancel(Ctx);
    impl ProgressSink for Cancel {
        fn emit(&self, _: &Progress) {
            self.0.cancel_token().cancel();
        }
    }
    let base = Ctx::new();
    let ctx = base.clone().with_progress(Arc::new(Cancel(base)));
    let (t, vectors) = fixture();
    assert!(matches!(
        sf_precision::analyze(&ctx, &t, &vectors, 10),
        Err(QError::Cancelled { .. })
    ));
    assert_eq!(ctx.memory().used(), 0);
}
