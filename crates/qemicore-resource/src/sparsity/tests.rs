use super::*;
use qemicore_common::ctx::{Detail, Progress, ProgressSink};
use qemicore_tensor::dual::Dual;
use std::sync::Arc;

fn matrix(values: [f64; 4]) -> Matrix<f64> {
    Matrix::from_col_major(2, 2, values.to_vec()).unwrap()
}

#[test]
fn zeros_equal_thresholds_and_ordered_duplicates_are_explicit() {
    let ctx = Ctx::new();
    let h = matrix([0., -0.2, -0.2, -0.]);
    let mut g = vec![0.; 16];
    g[0] = 0.1;
    g[3] = -0.5;
    g[12] = -0.5;
    let a = analyze_dense(&ctx, &h, &g, &[0.5, 0., 0.2], 100).unwrap();
    assert_eq!(a.one_body.entries, 4);
    assert_eq!(a.one_body.nonzero, 2);
    assert_eq!(a.two_body.entries, 16);
    assert_eq!(a.two_body.nonzero, 3);
    assert_eq!(
        a.one_body.cuts.iter().map(|x| x.kept).collect::<Vec<_>>(),
        [2, 2, 0]
    );
    assert_eq!(
        a.two_body.cuts.iter().map(|x| x.kept).collect::<Vec<_>>(),
        [3, 2, 2]
    );
    assert!((a.two_body.cuts[1].discarded_l1 - 0.1).abs() < 1e-15);
    assert_eq!(a.one_body.cuts[2].discarded_l1.to_bits(), 0.4_f64.to_bits());
    assert_eq!(a.two_body.maximum_ha.to_bits(), 0.5_f64.to_bits());
    for c in [&a.one_body, &a.two_body] {
        for t in &c.cuts {
            assert_eq!(t.kept + t.discarded, c.nonzero);
            assert!((t.kept_l1 + t.discarded_l1 - c.l1).abs() < 1e-14);
        }
    }
}

#[test]
fn factor_rows_match_dense_reconstruction_and_existing_lambda_bits() {
    let ctx = Ctx::new();
    let h = matrix([1., 0.3, 0.3, -2.]);
    let factors = [
        matrix([0.3, 0.2, 0.2, -0.5]),
        matrix([0.1, -0.4, -0.4, 0.8]),
    ];
    let mut g = vec![0.; 16];
    for p in 0..2 {
        for q in 0..2 {
            for r in 0..2 {
                for s in 0..2 {
                    for w in &factors {
                        g[((p * 2 + q) * 2 + r) * 2 + s] += w.get(p, q) * w.get(r, s);
                    }
                }
            }
        }
    }
    let a = analyze_factors(&ctx, &h, &factors, &DEFAULT_THRESHOLDS, 100).unwrap();
    let b = analyze_dense(&ctx, &h, &g, &DEFAULT_THRESHOLDS, 100).unwrap();
    assert_eq!(a.one_body, b.one_body);
    assert_eq!(a.two_body, b.two_body);
    let lambda = crate::hamiltonian::lambda_from_vectors(&h, &factors).unwrap();
    assert_eq!((2. * a.one_body.l1).to_bits(), lambda.one_body.to_bits());
    assert_eq!((2. * a.two_body.l1).to_bits(), lambda.two_body.to_bits());
    let empty = analyze_factors::<f64>(&ctx, &h, &[], &[0.], 100).unwrap();
    assert_eq!(empty.two_body.nonzero, 0);
    assert_eq!(empty.two_body.l1.to_bits(), 0_f64.to_bits());
}

#[test]
fn scalar_tangents_survive_factor_reconstruction_and_selected_norms() {
    let ctx = Ctx::new();
    let h = Matrix::from_col_major(1, 1, vec![Dual::variable(-2.)]).unwrap();
    let w = Matrix::from_col_major(1, 1, vec![Dual::variable(0.3)]).unwrap();
    let a = analyze_factors(&ctx, &h, &[w], &[0.1], 10).unwrap();
    assert_eq!(a.one_body.l1.derivative.to_bits(), (-1_f64).to_bits());
    assert!((a.two_body.cuts[0].discarded_l1.value - 0.09).abs() < 1e-15);
    assert!((a.two_body.cuts[0].discarded_l1.derivative - 0.6).abs() < 1e-15);
    assert_eq!(a.two_body.cuts[0].kept, 0);
}

#[test]
fn partial_rows_nonfinite_components_and_overflow_fail_closed() {
    let ctx = Ctx::new();
    let h = Matrix::identity(2);
    let result = analyze_sparsity(&ctx, &h, &[0.], 100, |_, _, _, row| {
        row[0] = 0.;
        Ok(())
    });
    assert_eq!(result.unwrap_err().code(), "NUMERIC");
    assert!(analyze_dense(&ctx, &h, &[0.; 15], &[0.], 100).is_err());
    assert!(analyze_dense(&ctx, &h, &[f64::INFINITY; 16], &[0.], 100).is_err());
    assert!(analyze_dense(&ctx, &matrix([f64::MAX; 4]), &[0.; 16], &[0.], 100).is_err());
    let bad = Matrix::from_col_major(
        1,
        1,
        vec![Dual {
            value: 1.,
            derivative: f64::NAN,
        }],
    )
    .unwrap();
    assert!(analyze_dense(&ctx, &bad, &[Dual::constant(0.)], &[0.], 10).is_err());
    assert!(work_plan::<f64>(usize::MAX, 1, u64::MAX).is_err());
    assert_eq!(ctx.memory().used(), 0);
}

struct Cancel(Ctx);
impl ProgressSink for Cancel {
    fn emit(&self, p: &Progress) {
        if p.stage.ends_with("/resource/sparsity") && matches!(p.detail, Detail::Enter) {
            self.0.cancel_token().cancel();
        }
    }
}

#[test]
fn work_memory_and_live_cancellation_are_admitted_before_callback_work() {
    let h = Matrix::identity(2);
    let plan = work_plan::<f64>(2, 1, 20).unwrap();
    assert!(work_plan::<f64>(2, 1, 19).is_err());
    let small = Ctx::new().with_memory_limit(plan.bytes - 1);
    assert_eq!(
        analyze_sparsity(&small, &h, &[0.], 20, |_, _, _, _| panic!("not admitted"))
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    let ctx = Ctx::new().with_memory_limit(plan.bytes);
    let a = analyze_dense(&ctx, &h, &[0.; 16], &[0.], 20).unwrap();
    assert!(ctx.memory().used() >= 1 << 20);
    drop(a);
    assert_eq!(ctx.memory().used(), 0);
    let ctx = Ctx::new();
    let live = ctx.clone().with_progress(Arc::new(Cancel(ctx.clone())));
    assert_eq!(
        analyze_dense(&live, &h, &[0.; 16], &[0.], 20)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert!(ctx.check_cancelled().is_err());
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn thresholds_are_canonical_and_invalid_lists_are_refused() {
    assert_eq!(
        canonical_thresholds(&[0.5, -0., 0.1]).unwrap(),
        [0., 0.1, 0.5]
    );
    assert_eq!(
        canonical_thresholds(&[-0.]).unwrap()[0].to_bits(),
        0_f64.to_bits()
    );
    for list in [
        vec![],
        vec![0., -0.],
        vec![1., 1.],
        vec![-1.],
        vec![f64::NAN],
        vec![0.; 65],
    ] {
        assert!(canonical_thresholds(&list).is_err());
    }
}

#[test]
fn provider_called_once_per_row_for_all_profiles_and_cancellation_is_live() {
    let ctx = Ctx::new();
    let h = Matrix::identity(3);
    let mut calls = 0;
    let a = analyze_sparsity(&ctx, &h, &DEFAULT_THRESHOLDS, 100, |_, p, q, out| {
        assert_eq!(calls, p * 3 + q);
        calls += 1;
        out.fill(0.5);
        Ok(())
    })
    .unwrap();
    assert_eq!(calls, 9);
    assert_eq!(a.two_body.nonzero, 81);
    let ctx = Ctx::new();
    let result = analyze_sparsity(&ctx, &h, &[0.], 100, |ctx, _, _, row| {
        row.fill(0.);
        ctx.cancel_token().cancel();
        Ok(())
    });
    assert_eq!(result.unwrap_err().code(), "CANCELLED");
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn concurrent_native_profiles_have_identical_bits() {
    let h = matrix([1., 0.2, 0.2, -1.]);
    let g = [0.125; 16];
    let calculate = || {
        let ctx = Ctx::new();
        let a = analyze_dense(&ctx, &h, &g, &DEFAULT_THRESHOLDS, 100).unwrap();
        (a.one_body.clone(), a.two_body.clone())
    };
    let expected = calculate();
    std::thread::scope(|scope| {
        let jobs: Vec<_> = (0..8).map(|_| scope.spawn(calculate)).collect();
        for job in jobs {
            assert_eq!(job.join().unwrap(), expected);
        }
    });
}
