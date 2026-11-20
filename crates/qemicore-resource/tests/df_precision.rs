//! Independent full-Fock tests of nested DF spectral coefficient replacement.
//! Predeclared gates: operator/eigenvalue bound + 2e-12 Ha, scalar restoration
//! 2e-12 Ha, 64-bit replacement < 1e-12 Ha; integer tables and thread bits exact.
use qemicore_common::{QError, ctx::Ctx, units::Energy};
use qemicore_resource::encoding::{self, DoubleFactors, alias::Table, df_precision};
use qemicore_tensor::{dense::Matrix, linalg::eigh};

fn summary(values: Vec<Vec<f64>>) -> DoubleFactors {
    DoubleFactors {
        rank: values.iter().filter(|v| !v.is_empty()).count(),
        eigenvectors: values.iter().map(Vec::len).sum(),
        eigenvalues: values,
        threshold: 0.0,
    }
}

fn fixture() -> (Matrix<f64>, DoubleFactors, Vec<Matrix<f64>>) {
    let t = Matrix::from_col_major(2, 2, vec![-0.71, 0.19, 0.19, -0.23]).unwrap();
    let factors = summary(vec![vec![-0.17, 0.83], vec![0.13, 0.37]]);
    let rotations = vec![
        Matrix::from_col_major(2, 2, vec![0.6, 0.8, -0.8, 0.6]).unwrap(),
        Matrix::from_col_major(2, 2, vec![0.8, 0.6, -0.6, 0.8]).unwrap(),
    ];
    (t, factors, rotations)
}

fn rotated(values: &[f64], u: &Matrix<f64>) -> Matrix<f64> {
    let n = u.rows();
    let mut m = Matrix::zeros(n, n);
    for p in 0..n {
        for q in 0..n {
            m.set(
                p,
                q,
                values
                    .iter()
                    .enumerate()
                    .map(|(i, e)| u.get(p, i) * e * u.get(q, i))
                    .sum(),
            );
        }
    }
    m
}

fn centered(m: &Matrix<f64>) -> Matrix<f64> {
    let out = qemicore_ops::jordan_wigner::hamiltonian(m, &vec![0.0; m.rows().pow(4)])
        .unwrap()
        .to_matrix()
        .unwrap();
    let trace: f64 = (0..m.rows()).map(|p| m.get(p, p)).sum();
    out.axpy(-trace, &Matrix::identity(out.rows())).unwrap()
}

fn counts(table: &Table<'_>) -> Vec<u128> {
    let mut out = vec![0; table.rows().len()];
    for (i, row) in table.rows().iter().enumerate() {
        if table.bits() <= 8 {
            for sigma in 0..(1_u64 << table.bits()) {
                out[if sigma < row.keep { i } else { row.alternate }] += 1;
            }
        } else {
            out[i] += u128::from(row.keep);
            out[row.alternate] += (1_u128 << table.bits()) - u128::from(row.keep);
        }
    }
    assert_eq!(out, table.counts());
    assert_eq!(out.iter().sum::<u128>(), table.denominator());
    out
}

fn conditional(ctx: &Ctx, values: &[f64], bits: u32) -> Vec<f64> {
    let b = df_precision::prepare_branch(ctx, values, bits).unwrap();
    let rebuilt = b.table.as_ref().map_or_else(
        || vec![0.0; values.len()],
        |table| {
            counts(table)
                .iter()
                .zip(values)
                .map(|(c, e)| e.signum() * *c as f64 / table.denominator() as f64)
                .collect::<Vec<_>>()
        },
    );
    assert_eq!(rebuilt, b.normalized);
    rebuilt
}

fn operators(
    ctx: &Ctx,
    t: &Matrix<f64>,
    factors: &DoubleFactors,
    rotations: &[Matrix<f64>],
    bits: u32,
) -> (Matrix<f64>, Matrix<f64>, f64) {
    let a = df_precision::analyze(ctx, t, factors, bits).unwrap();
    assert_eq!(
        a.lambda.as_hartree().to_bits(),
        encoding::lambda_double(ctx, t, factors)
            .unwrap()
            .total()
            .to_bits()
    );
    let roots = counts(&a.root);
    assert_eq!(roots.len(), factors.rank + 1);
    let mut original_counts = vec![0; a.branches.len()];
    for (&label, &count) in a.root_labels.iter().zip(&roots) {
        original_counts[label] = count;
    }
    let (one, u) = eigh(ctx, t).unwrap();
    let mut ideal = centered(t);
    let mut actual = Matrix::zeros(ideal.rows(), ideal.cols());
    let id = Matrix::identity(ideal.rows());
    for (i, (values, rotation)) in std::iter::once((&one, &u))
        .chain(factors.eigenvalues.iter().zip(rotations))
        .enumerate()
    {
        let finite = centered(&rotated(&conditional(ctx, values, bits), rotation));
        let weight =
            a.lambda.as_hartree() * original_counts[i] as f64 / a.root.denominator() as f64;
        if i == 0 {
            actual = actual.axpy(weight, &finite).unwrap();
        } else {
            actual = actual
                .axpy(2.0 * weight, &finite.matmul(&finite).unwrap())
                .unwrap()
                .axpy(-weight, &id)
                .unwrap();
            let m = centered(&rotated(values, rotation));
            let norm: f64 = values.iter().map(|e| e.abs()).sum();
            ideal = ideal
                .axpy(0.5, &m.matmul(&m).unwrap())
                .unwrap()
                .axpy(-0.25 * norm * norm, &id)
                .unwrap();
        }
    }
    (ideal, actual, a.bound.as_hartree())
}

#[test]
fn nested_spectral_tables_bound_noncommuting_fock_operators_and_eigenvalues() {
    let ctx = Ctx::new();
    let (t, factors, rotations) = fixture();
    let first = centered(&rotated(&factors.eigenvalues[0], &rotations[0]));
    let second = centered(&rotated(&factors.eigenvalues[1], &rotations[1]));
    let commutator = first
        .matmul(&second)
        .unwrap()
        .axpy(-1.0, &second.matmul(&first).unwrap())
        .unwrap();
    assert!(commutator.as_slice().iter().any(|v| v.abs() > 1e-3));
    for bits in [1, 2, 4, 8, 16, 64] {
        let (ideal, actual, bound) = operators(&ctx, &t, &factors, &rotations, bits);
        for e in eigh(&ctx, &actual.axpy(-1.0, &ideal).unwrap()).unwrap().0 {
            assert!(
                e.abs() <= bound + 2e-12,
                "bits={bits}, error={e}, bound={bound}"
            );
        }
        for (x, y) in eigh(&ctx, &ideal)
            .unwrap()
            .0
            .iter()
            .zip(eigh(&ctx, &actual).unwrap().0)
        {
            assert!((x - y).abs() <= bound + 2e-12);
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
fn fixed_ideal_scalar_restoration_does_not_hide_root_identity_error() {
    let ctx = Ctx::new();
    let (t, factors, rotations) = fixture();
    let vectors: Vec<_> = factors
        .eigenvalues
        .iter()
        .zip(&rotations)
        .map(|(e, u)| rotated(e, u))
        .collect();
    let corrections =
        encoding::corrected_one_body_from_vectors(&Matrix::zeros(2, 2), &vectors).unwrap();
    let h = t.axpy(-1.0, &corrections).unwrap();
    let mut eri = vec![0.0; 16];
    for p in 0..2 {
        for q in 0..2 {
            for r in 0..2 {
                for s in 0..2 {
                    eri[8 * p + 4 * q + 2 * r + s] =
                        vectors.iter().map(|w| w.get(p, q) * w.get(r, s)).sum();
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
    let offset = encoding::energy_offsets(
        &ctx,
        &t,
        &vectors,
        &factors,
        Energy::hartree(1.1),
        Energy::hartree(-0.3),
    )
    .unwrap()[1]
        .total;
    let (ideal, actual, bound) = operators(&ctx, &t, &factors, &rotations, 1);
    for (x, y) in ideal
        .axpy(offset, &id)
        .unwrap()
        .as_slice()
        .iter()
        .zip(reference.as_slice())
    {
        assert!((x - y).abs() < 2e-12);
    }
    for e in eigh(
        &ctx,
        &actual
            .axpy(offset, &id)
            .unwrap()
            .axpy(-1.0, &reference)
            .unwrap(),
    )
    .unwrap()
    .0
    {
        assert!(e.abs() <= bound + 2e-12);
    }
    let a = df_precision::analyze(&ctx, &t, &factors, 1).unwrap();
    let shift: f64 = a.branches[1..]
        .iter()
        .map(|b| b.encoded_weight - b.original_weight)
        .sum();
    assert!(shift.abs() > 1e-3);
}

#[test]
fn empty_truncated_zero_and_one_body_only_branches_keep_labels() {
    let ctx = Ctx::new();
    let (t, _, _) = fixture();
    for bits in [1, 10, 64] {
        for values in [vec![], vec![vec![], vec![]], vec![vec![0.0, -0.0], vec![]]] {
            let factors = summary(values);
            let a = df_precision::analyze(&ctx, &t, &factors, bits).unwrap();
            assert_eq!(a.branches.len(), factors.eigenvalues.len() + 1);
            assert_eq!(a.root.rows().len(), factors.rank + 1);
            for i in 1..a.branches.len() {
                assert_eq!(a.branches[i].encoded_weight.to_bits(), 0_f64.to_bits());
                if factors.eigenvalues[i - 1].is_empty() {
                    assert!(!a.root_labels.contains(&i));
                }
                assert_eq!(a.branches[i].conditional_bound.to_bits(), 0_f64.to_bits());
            }
        }
        let factors = summary(vec![vec![], vec![-0.2, 0.7], vec![]]);
        let a = df_precision::analyze(&ctx, &Matrix::zeros(2, 2), &factors, bits).unwrap();
        assert_eq!(a.root_labels, [0, 2]);
        for i in [0, 1, 3] {
            assert_eq!(a.branches[i].encoded_weight.to_bits(), 0_f64.to_bits());
        }
        for values in [vec![], vec![0.0, -0.0]] {
            let b = df_precision::prepare_branch(&ctx, &values, bits).unwrap();
            assert!(b.table.is_none());
            assert_eq!(b.normalized, vec![0.0; values.len()]);
        }
    }
}

#[test]
fn empty_factor_labels_do_not_inflate_the_costed_root_register_or_change_quantization() {
    let ctx = Ctx::new();
    let (t, compact, rotations) = fixture();
    let padded = summary(vec![
        vec![],
        compact.eigenvalues[0].clone(),
        vec![],
        compact.eigenvalues[1].clone(),
        vec![],
    ]);
    let padded_rotations = vec![
        Matrix::identity(2),
        rotations[0].clone(),
        Matrix::identity(2),
        rotations[1].clone(),
        Matrix::identity(2),
    ];
    for bits in [1, 2, 10, 64] {
        let a = df_precision::analyze(&ctx, &t, &compact, bits).unwrap();
        let b = df_precision::analyze(&ctx, &t, &padded, bits).unwrap();
        assert_eq!(a.root.rows(), b.root.rows());
        assert_eq!(a.root.counts(), b.root.counts());
        assert_eq!(b.root_labels, [0, 2, 4]);
        for (&label, branch) in b.root_labels.iter().zip(&a.branches) {
            assert_eq!(&b.branches[label], branch);
        }
        let (ideal, actual, bound) = operators(&ctx, &t, &padded, &padded_rotations, bits);
        for e in eigh(&ctx, &actual.axpy(-1.0, &ideal).unwrap()).unwrap().0 {
            assert!(e.abs() <= bound + 2e-12);
        }
    }
}

#[test]
fn inconsistent_summaries_invalid_values_overflow_and_cancellation_are_refused() {
    let ctx = Ctx::new();
    let (t, factors, _) = fixture();
    for bits in [0, 65, u32::MAX] {
        assert!(df_precision::analyze(&ctx, &t, &factors, bits).is_err());
    }
    for values in [
        vec![f64::NAN],
        vec![f64::INFINITY],
        vec![f64::MAX, f64::MAX],
    ] {
        assert!(df_precision::prepare_branch(&ctx, &values, 10).is_err());
    }
    for mutation in 0..6 {
        let mut f = summary(factors.eigenvalues.clone());
        match mutation {
            0 => f.rank += 1,
            1 => f.eigenvectors += 1,
            2 => f.threshold = -1.0,
            3 => f.threshold = f64::NAN,
            4 => f = summary(vec![vec![0.1; 3]]),
            _ => f = summary(vec![vec![f64::MAX]]),
        }
        assert!(df_precision::analyze(&ctx, &t, &f, 10).is_err());
    }
    for m in [
        Matrix::zeros(0, 0),
        Matrix::zeros(2, 1),
        Matrix::from_col_major(2, 2, vec![1.0, 0.1, 0.3, 1.0]).unwrap(),
    ] {
        assert!(df_precision::analyze(&ctx, &m, &factors, 10).is_err());
    }
    assert!(df_precision::analyze(&ctx, &Matrix::zeros(2, 2), &summary(vec![]), 10).is_err());
    assert!(df_precision::workspace_bytes(usize::MAX, 1).is_err());
    assert!(df_precision::workspace_bytes(1, usize::MAX).is_err());
    ctx.cancel_token().cancel();
    assert!(matches!(
        df_precision::analyze(&ctx, &t, &factors, 10),
        Err(QError::Cancelled { .. })
    ));
}

#[test]
fn exact_short_admission_retention_and_drop_are_accounted() {
    let n = 128;
    let t = Matrix::identity(n);
    let factors = summary(vec![vec![1.0; n]]);
    let bytes = df_precision::workspace_bytes(n, 1).unwrap();
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert!(matches!(
        df_precision::analyze(&short, &t, &factors, 10),
        Err(QError::MemoryExceeded { .. })
    ));
    assert_eq!(short.memory().used(), 0);
    let exact = Ctx::new().with_memory_limit(bytes);
    drop(df_precision::analyze(&exact, &t, &factors, 10).unwrap());
    assert_eq!(exact.memory().used(), 0);
    let many = summary(vec![vec![1.0]; 32768]);
    let ctx = Ctx::new()
        .with_memory_limit(df_precision::workspace_bytes(1, many.eigenvalues.len()).unwrap());
    let a = df_precision::analyze(&ctx, &Matrix::identity(1), &many, 10).unwrap();
    assert!(ctx.memory().used() > 0);
    assert_eq!(a.branches.len(), 32769);
    drop(a);
    assert_eq!(ctx.memory().used(), 0);
    let large = vec![0.1; 32768];
    let b = df_precision::prepare_branch(&ctx, &large, 64).unwrap();
    assert!(ctx.memory().used() > 0);
    drop(b);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn live_progress_cancellation_releases_retained_storage() {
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
    let many = summary(vec![vec![1.0]; 32768]);
    assert!(matches!(
        df_precision::analyze(&ctx, &Matrix::identity(1), &many, 10),
        Err(QError::Cancelled { .. })
    ));
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn native_truncation_and_physical_scaling_preserve_cost_normalization() {
    let ctx = Ctx::new();
    let (t, factors, rotations) = fixture();
    let vectors: Vec<_> = factors
        .eigenvalues
        .iter()
        .zip(&rotations)
        .map(|(e, u)| rotated(e, u))
        .collect();
    for threshold in [0.0, 0.2, 2.0] {
        let native = encoding::double_factorize(&ctx, &vectors, threshold).unwrap();
        let a = df_precision::analyze(&ctx, &t, &native, 10).unwrap();
        assert_eq!(
            a.lambda.as_hartree().to_bits(),
            encoding::lambda_double(&ctx, &t, &native)
                .unwrap()
                .total()
                .to_bits()
        );
        assert_eq!(a.branches.len(), vectors.len() + 1);
    }
    // Diagonal one-body input keeps power-of-two scaling bit exact independently
    // of eigensolver stopping thresholds; factor rotations stay fixed.
    let t = Matrix::from_col_major(2, 2, vec![-0.7, 0.0, 0.0, 0.3]).unwrap();
    let scaled_t =
        Matrix::from_col_major(2, 2, t.as_slice().iter().map(|x| 4.0 * x).collect()).unwrap();
    let scaled = summary(
        factors
            .eigenvalues
            .iter()
            .map(|e| e.iter().map(|x| 2.0 * x).collect())
            .collect(),
    );
    for bits in [1, 10, 64] {
        let a = df_precision::analyze(&ctx, &t, &factors, bits).unwrap();
        let b = df_precision::analyze(&ctx, &scaled_t, &scaled, bits).unwrap();
        assert_eq!(a.root.rows(), b.root.rows());
        assert_eq!(
            (4.0 * a.lambda.as_hartree()).to_bits(),
            b.lambda.as_hartree().to_bits()
        );
        assert_eq!(
            (4.0 * a.bound.as_hartree()).to_bits(),
            b.bound.as_hartree().to_bits()
        );
    }
}

#[test]
fn tiled_spectral_reductions_and_root_history_have_repeatable_bits() {
    let ctx = Ctx::new();
    let values: Vec<_> = (0..32768).map(|i| [1.0, -3.0, 4.0, -8.0][i % 4]).collect();
    for bits in [2, 10, 53, 64] {
        let b = df_precision::prepare_branch(&ctx, &values, bits).unwrap();
        let table = b.table.as_ref().unwrap();
        for (i, &e) in values.iter().enumerate() {
            assert_eq!(
                table.counts()[i],
                [1_u128, 3, 4, 8][i % 4] * (1_u128 << (bits - 2))
            );
            assert_eq!(b.normalized[i].to_bits(), (e / 131_072.0).to_bits());
        }
        assert_eq!(b.l1_error.to_bits(), 0.0_f64.to_bits());
    }
    let (t, _, _) = fixture();
    let many = summary(
        (0..4097)
            .map(|i| vec![-0.17, 0.11 + f64::from(i % 7) * 0.01])
            .collect(),
    );
    let a = df_precision::analyze(&ctx, &t, &many, 10).unwrap();
    let b = df_precision::analyze(&ctx, &t, &many, 10).unwrap();
    assert_eq!(a.branches, b.branches);
    assert_eq!(a.root.rows(), b.root.rows());
    // Printed under --nocapture for byte comparison of 1/2/8-thread runs,
    // including non-dyadic reductions on both sides of the tile boundary.
    let mut digest = 0xcbf2_9ce4_8422_2325_u64;
    for branch in &a.branches {
        for v in [
            branch.original_weight,
            branch.encoded_weight,
            branch.l1_error,
            branch.ideal_norm,
            branch.encoded_norm,
            branch.root_bound,
            branch.conditional_bound,
        ] {
            digest = (digest ^ v.to_bits()).wrapping_mul(0x0100_0000_01b3);
        }
    }
    println!(
        "DF_PRECISION_FINGERPRINT {digest:016x} {:016x} {:016x}",
        a.lambda.as_hartree().to_bits(),
        a.bound.as_hartree().to_bits()
    );
}
