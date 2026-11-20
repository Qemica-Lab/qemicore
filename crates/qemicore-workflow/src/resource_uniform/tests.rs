//! Native adapter equivalence, admission and live cancellation.
use super::*;
use qemicore_tensor::dense::Matrix;

fn fixture(ctx: &Ctx, n: usize) -> (Matrix<f64>, Vec<Matrix<f64>>, Vec<EncodingInfo>) {
    let t = Matrix::identity(n);
    // One empty DF factor must disappear from the root without relabeling
    // the remaining factors. SF keeps its zero-weight root row.
    let vectors = vec![
        Matrix::zeros(n, n),
        Matrix::identity(n),
        Matrix::identity(n),
    ];
    let projected = qemicore_resource::budget::Projected {
        budget: Budget::default(),
        missing: vec![],
    };
    let mut rows = crate::execute::sf_df_encoding_costs(
        ctx,
        &vectors,
        (&t, &t, 0.7, -0.2),
        0.0,
        0.001,
        PrecisionSettings::default(),
        &projected,
    )
    .unwrap();
    crate::resource_precision::attach(ctx, &mut rows[0], &t, &vectors, 10).unwrap();
    (t, vectors, rows)
}

fn same(actual: &Info, expected: &uniform_nested::Analysis<'_>, labels: &[usize]) {
    assert_eq!(actual.root, register(&expected.root));
    assert_eq!(
        actual.root_bound.to_bits(),
        expected.root_bound.as_hartree().to_bits()
    );
    assert_eq!(
        actual.conditional_bound.to_bits(),
        expected.conditional_bound.as_hartree().to_bits()
    );
    assert_eq!(
        actual.bound.to_bits(),
        expected.bound.as_hartree().to_bits()
    );
    for ((a, b), &label) in actual.branches.iter().zip(&expected.branches).zip(labels) {
        assert_eq!(a.label, label);
        assert_eq!(a.probability.to_bits(), b.probability.to_bits());
        assert_eq!(a.operator_bound.to_bits(), b.operator_bound.to_bits());
        assert_eq!(
            a.weighted_bound.to_bits(),
            b.weighted_bound.as_hartree().to_bits()
        );
        assert_eq!(a.preparation, register(&b.preparation));
    }
}

#[test]
fn job_composition_matches_native_adapters_including_irreducible_failure_and_empty_factors() {
    let ctx = Ctx::new();
    let controls = Spec {
        root_bits: 8,
        conditional_bits: 64,
    };
    for n in [2, 3, 5] {
        let (t, vectors, mut rows) = fixture(&ctx, n);
        apply(&ctx, &mut rows, n, 0.001, controls).unwrap();
        let a = uniform_encoding::single(&ctx, &t, &vectors, 10, angles(controls)).unwrap();
        same(
            rows[0].uniform_preparation.as_ref().unwrap(),
            &a.preparation,
            &[0, 1, 2, 3],
        );
        if n == 5 {
            let p = &rows[0].uniform_preparation.as_ref().unwrap().branches[0].preparation;
            assert_eq!(p.valid_states, 15);
            assert_eq!(p.index_bits, 6);
            assert!(!p.exact_target_reachable);
            assert!(p.failure_probability > 0.0);
        }
        let factors = encoding::double_factorize(&ctx, &vectors, 0.0).unwrap();
        let b = uniform_encoding::double(&ctx, &t, &factors, 10, angles(controls)).unwrap();
        assert_eq!(b.coefficients.root_labels, vec![0, 2, 3]);
        same(
            rows[1].uniform_preparation.as_ref().unwrap(),
            &b.preparation,
            &b.coefficients.root_labels,
        );
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn declared_peak_exact_short_and_live_cancellation_release_memory() {
    use qemicore_common::ctx::{Progress, ProgressSink};
    use std::sync::Arc;
    struct Stop(Ctx);
    impl ProgressSink for Stop {
        fn emit(&self, p: &Progress) {
            if p.fraction.is_some() {
                self.0.cancel_token().cancel();
            }
        }
    }
    let (_, _, rows) = fixture(&Ctx::new(), 3);
    let controls = Spec {
        root_bits: 8,
        conditional_bits: 9,
    };
    let bytes = workspace_bytes(rows[0].rank).unwrap();
    let exact = Ctx::new().with_memory_limit(bytes);
    analyze(&exact, &rows[0], 3, controls).unwrap();
    assert_eq!(exact.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert!(matches!(
        analyze(&short, &rows[0], 3, controls),
        Err(QError::MemoryExceeded { .. })
    ));
    assert_eq!(short.memory().used(), 0);
    let ctx = Ctx::new();
    let ctx = ctx.clone().with_progress(Arc::new(Stop(ctx)));
    assert!(matches!(
        analyze(&ctx, &rows[0], 3, controls),
        Err(QError::Cancelled { .. })
    ));
    assert_eq!(ctx.memory().used(), 0);
    assert!(workspace_bytes(usize::MAX).is_err());
    // Charge a genuinely large retained root/preparation region, not only the
    // shape-only ceiling check on the small fixture above.
    let mut large = rows[0].clone();
    let zero = large.coefficient_precision.as_ref().unwrap().branches[1].clone();
    large
        .coefficient_precision
        .as_mut()
        .unwrap()
        .branches
        .resize(4096, zero);
    large.rank = 4095;
    let bytes = workspace_bytes(large.rank).unwrap();
    let exact = Ctx::new().with_memory_limit(bytes);
    assert_eq!(
        analyze(&exact, &large, 3, controls).unwrap().branches.len(),
        4096
    );
    assert_eq!(exact.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert!(analyze(&short, &large, 3, controls).is_err());
    assert_eq!(short.memory().used(), 0);
}
