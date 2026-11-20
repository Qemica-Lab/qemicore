//! Validate the actual frame adapter before automatic request dispatch is enabled.
#[path = "../src/interaction/selection.rs"]
mod selection;
#[path = "interaction_rank_frame/selection.rs"]
mod selection_tests;

use selection::frame;

use qemicore_common::{QError, ctx::Ctx, hash::content_hash};
use qemicore_tensor::{dense::Matrix, workspace::Reservation};

fn matrix(values: [f64; 4]) -> Matrix<f64> {
    Matrix::from_col_major(2, 2, values.to_vec()).unwrap()
}

fn close(a: &Matrix<f64>, b: &Matrix<f64>) {
    assert_eq!((a.rows(), a.cols()), (b.rows(), b.cols()));
    for (a, b) in a.as_slice().iter().zip(b.as_slice()) {
        assert!((a - b).abs() < 1e-10, "{a} != {b}");
    }
}

fn project(w: &Matrix<f64>, c: &Matrix<f64>) -> Matrix<f64> {
    let mut result = Matrix::zeros(c.cols(), c.cols());
    for i in 0..c.cols() {
        for j in 0..c.cols() {
            let mut sum = 0.;
            for p in 0..c.rows() {
                for q in 0..c.rows() {
                    sum += c.get(p, i) * w.get(p, q) * c.get(q, j);
                }
            }
            result.set(i, j, sum);
        }
    }
    result
}

#[test]
fn native_frame_has_checked_inverse_factors_and_exact_provenance() {
    let ctx = Ctx::new();
    let overlap = matrix([1.2, 0.2, 0.2, 0.8]);
    let source = [matrix([0.7, 0.3, 0.3, -0.2]), Matrix::zeros(2, 2)];
    let value = frame::build(&ctx, &overlap, &source, 1e-10).unwrap();
    close(&project(&overlap, &value.q), &Matrix::identity(2));
    close(
        &value.back.matmul(&value.q.transpose()).unwrap(),
        &Matrix::identity(2),
    );
    close(
        &value.q.transpose().matmul(&value.back).unwrap(),
        &Matrix::identity(2),
    );
    assert!(value.metric_residual <= frame::ACCEPTANCE);
    assert!(value.inverse_residual <= frame::ACCEPTANCE);
    for (actual, source) in value.factors.iter().zip(source) {
        close(actual, &project(&source, &value.q));
        close(&project(actual, &value.back.transpose()), &source);
    }
    assert_eq!(
        value.q_hash,
        content_hash(
            &(2_usize, 2_usize, value.q.as_slice()),
            "retained-thc-canonical-frame/1"
        )
        .unwrap()
        .to_string()
    );
    assert_eq!(
        value.back_hash,
        content_hash(
            &(2_usize, 2_usize, value.back.as_slice()),
            "retained-thc-inverse-frame/1"
        )
        .unwrap()
        .to_string()
    );
    assert!(ctx.memory().used() >= 1 << 20);
    drop(value);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn malformed_or_rank_deficient_frames_never_become_full_space_inverses() {
    let ctx = Ctx::new();
    let factors = [Matrix::identity(2)];
    for overlap in [
        Matrix::zeros(0, 0),
        Matrix::zeros(2, 1),
        matrix([1., f64::NAN, f64::NAN, 1.]),
        matrix([1., 0.1, 0.2, 1.]),
        matrix([1., 0., 0., -1.]),
        matrix([1., 0., 0., 0.]),
        matrix([1., 0., 0., 1e-12]),
    ] {
        assert!(frame::build(&ctx, &overlap, &factors, 1e-10).is_err());
        assert_eq!(ctx.memory().used(), 0);
    }
    for threshold in [0., -1., f64::INFINITY, f64::NAN, 2.] {
        assert!(frame::build(&ctx, &Matrix::identity(2), &factors, threshold).is_err());
        assert_eq!(ctx.memory().used(), 0);
    }
    for factors in [
        vec![],
        vec![Matrix::identity(3)],
        vec![matrix([f64::NAN; 4])],
        vec![matrix([1., 0.1, 0.2, 1.])],
    ] {
        assert!(frame::build(&ctx, &Matrix::identity(2), &factors, 1e-10).is_err());
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn exact_short_live_and_cancelled_admission_preserve_ownership() {
    let n = 2;
    let overlap = Matrix::identity(n);
    let factors = [overlap.clone()];
    let bytes = frame::workspace_bytes(n, factors.len()).unwrap();
    let ctx = Ctx::new().with_memory_limit(bytes);
    let value = frame::build(&ctx, &overlap, &factors, 1e-10).unwrap();
    let held = ctx.memory().used();
    assert!(held > 0);
    assert!(matches!(
        frame::build(&ctx, &overlap, &factors, 1e-10),
        Err(QError::MemoryExceeded { .. })
    ));
    assert_eq!(ctx.memory().used(), held);
    drop(value);
    assert_eq!(ctx.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert!(matches!(
        frame::build(&short, &overlap, &factors, 1e-10),
        Err(QError::MemoryExceeded { .. })
    ));
    assert_eq!(short.memory().used(), 0);
    {
        let guard = Reservation::new(&ctx, 1 << 20).unwrap();
        assert!(matches!(
            frame::build(&ctx, &overlap, &factors, 1e-10),
            Err(QError::MemoryExceeded { .. })
        ));
        assert_eq!(ctx.memory().used(), guard.bytes());
    }
    assert_eq!(ctx.memory().used(), 0);
    ctx.cancel_token().cancel();
    assert!(matches!(
        frame::build(&ctx, &overlap, &factors, 1e-10),
        Err(QError::Cancelled { .. })
    ));
    assert_eq!(ctx.memory().used(), 0);
    for (n, count) in [(0, 1), (1, 0), (usize::MAX, 1), (1, usize::MAX)] {
        assert!(frame::workspace_bytes(n, count).is_err());
    }
}
