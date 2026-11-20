use super::*;
use qemicore_common::ctx::{Detail, Progress, ProgressSink};
use qemicore_tensor::dual::Dual;
use std::sync::Arc;

fn matrix2(a: f64, b: f64, c: f64) -> Matrix<f64> {
    Matrix::from_col_major(2, 2, vec![a, b, b, c]).unwrap()
}

#[test]
fn closed_shell_and_one_electron_indices_have_explicit_spin_normalization() {
    let ctx = Ctx::new();
    for overlap in [0.0, 0.2, 0.8] {
        let s = matrix2(1.0, overlap, 1.0);
        let x = 1.0 / (1.0 + overlap);
        let p = matrix2(x, x, x);
        let full = analyze(&ctx, &p, None, &s, &[0, 1], 2).unwrap();
        assert!((full.electrons - 2.0).abs() < 1e-12);
        assert!((full.pairs()[0].mayer - 1.0).abs() < 1e-12);
        assert!((full.pairs()[0].wiberg_lowdin - 1.0).abs() < 1e-12);
        let p = matrix2(x / 2.0, x / 2.0, x / 2.0);
        let one = analyze(&ctx, &p, Some(&p), &s, &[0, 1], 2).unwrap();
        assert!((one.electrons - 1.0).abs() < 1e-12);
        assert!((one.spin_electrons.unwrap() - 1.0).abs() < 1e-12);
        assert!((one.pairs()[0].mayer - 0.5).abs() < 1e-12);
        assert!((one.pairs()[0].mayer_spin - 0.25).abs() < 1e-12);
        assert!((one.pairs()[0].wiberg_lowdin - 0.25).abs() < 1e-12);
        assert!(one.overlap_root_residual < 1e-12);
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn filled_orthogonal_space_has_no_interatomic_index_and_negative_mayer_is_retained() {
    let ctx = Ctx::new();
    let s = matrix2(1.0, 0.5, 1.0);
    let p = matrix2(8.0 / 3.0, -4.0 / 3.0, 8.0 / 3.0);
    let filled = analyze(&ctx, &p, None, &s, &[0, 1], 2).unwrap();
    assert!(filled.pairs()[0].mayer.abs() < 1e-25);
    assert!(filled.pairs()[0].wiberg_lowdin.abs() < 1e-25);
    let p = matrix2(1.0, -0.2, 0.1);
    let s = matrix2(1.0, 0.8, 1.0);
    let negative = analyze(&ctx, &p, None, &s, &[0, 1], 2).unwrap();
    assert!((negative.pairs()[0].mayer + 0.072).abs() < 1e-14);
    assert!(negative.pairs()[0].wiberg_lowdin >= 0.0);
}

#[test]
fn interleaved_owners_pack_all_pairs_and_omit_atomic_diagonals() {
    let ctx = Ctx::new();
    let p = Matrix::from_col_major(3, 3, vec![1., 0.3, 0.2, 0.3, 1., 0.4, 0.2, 0.4, 1.]).unwrap();
    let s = Matrix::identity(3);
    let result = analyze(&ctx, &p, None, &s, &[2, 0, 1], 4).unwrap();
    let expected = [
        ([0, 1], 0.16),
        ([0, 2], 0.09),
        ([0, 3], 0.0),
        ([1, 2], 0.04),
        ([1, 3], 0.0),
        ([2, 3], 0.0),
    ];
    for (pair, (atoms, value)) in result.pairs().iter().zip(expected) {
        assert_eq!(pair.atoms, atoms);
        assert!((pair.mayer - value).abs() < 1e-14);
        assert!((pair.wiberg_lowdin - value).abs() < 1e-14);
    }
    let atomic = analyze(&ctx, &p, None, &s, &[0, 0, 0], 1).unwrap();
    assert!(atomic.pairs().is_empty());
}

#[test]
fn mayer_is_invariant_to_nonsingular_atom_local_basis_scaling() {
    let ctx = Ctx::new();
    let p = matrix2(0.7, 0.3, 0.8);
    let r = matrix2(0.1, 0.05, -0.1);
    let s = matrix2(1., 0.2, 1.);
    let original = analyze(&ctx, &p, Some(&r), &s, &[0, 1], 2).unwrap();
    let scales = [2.0, 0.5];
    let mut pp = p.clone();
    let mut rr = r.clone();
    let mut ss = s.clone();
    for i in 0..2 {
        for j in 0..2 {
            let scale = scales[i] * scales[j];
            pp.set(i, j, p.get(i, j) / scale);
            rr.set(i, j, r.get(i, j) / scale);
            ss.set(i, j, s.get(i, j) * scale);
        }
    }
    let transformed = analyze(&ctx, &pp, Some(&rr), &ss, &[0, 1], 2).unwrap();
    assert!((original.pairs()[0].mayer - transformed.pairs()[0].mayer).abs() < 1e-14);
    assert!((original.pairs()[0].mayer_spin - transformed.pairs()[0].mayer_spin).abs() < 1e-14);
    assert!((original.electrons - transformed.electrons).abs() < 1e-14);
    // Löwdin's atom partition is not claimed invariant to nonorthogonal rescaling.
}

#[test]
fn scalar_kernels_propagate_density_and_metric_tangents() {
    let ctx = Ctx::new();
    let x = Dual::variable(0.3);
    let p =
        Matrix::from_col_major(2, 2, vec![Dual::constant(1.), x, x, Dual::constant(1.)]).unwrap();
    let s = Matrix::from_col_major(
        2,
        2,
        vec![
            Dual::constant(1.),
            Dual::constant(0.2),
            Dual::constant(0.2),
            Dual::constant(1.),
        ],
    )
    .unwrap();
    let mut mayer = [Mayer {
        charge: Dual::constant(0.),
        spin: Dual::constant(0.),
    }];
    mayer_into(&ctx, &p, None, &s, &[0, 1], 2, &mut mayer).unwrap();
    assert!((mayer[0].charge.value - 0.25).abs() < 1e-14);
    assert!((mayer[0].charge.derivative - 1.0).abs() < 1e-14);
    let mut wiberg = [Dual::constant(0.)];
    wiberg_into(&ctx, &p, &[0, 1], 2, &mut wiberg).unwrap();
    assert!((wiberg[0].value - 0.09).abs() < 1e-14);
    assert!((wiberg[0].derivative - 0.6).abs() < 1e-14);
    let fixed = Matrix::from_col_major(
        2,
        2,
        vec![
            Dual::constant(1.),
            Dual::constant(0.3),
            Dual::constant(0.3),
            Dual::constant(1.),
        ],
    )
    .unwrap();
    let metric = Matrix::from_col_major(
        2,
        2,
        vec![
            Dual::constant(1.),
            Dual::variable(0.2),
            Dual::variable(0.2),
            Dual::constant(1.),
        ],
    )
    .unwrap();
    mayer_into(&ctx, &fixed, None, &metric, &[0, 1], 2, &mut mayer).unwrap();
    assert!((mayer[0].charge.derivative - 1.0).abs() < 1e-14);
    let mut bad = p;
    bad.set(
        0,
        0,
        Dual {
            value: 1.,
            derivative: f64::NAN,
        },
    );
    assert!(wiberg_into(&ctx, &bad, &[0, 1], 2, &mut wiberg).is_err());
}

#[test]
fn malformed_inputs_and_indefinite_overlap_are_refused() {
    let ctx = Ctx::new();
    let p = matrix2(1., 0.2, 1.);
    let s = Matrix::identity(2);
    assert!(analyze(&ctx, &p, None, &s, &[0], 2).is_err());
    assert!(analyze(&ctx, &p, None, &s, &[0, 2], 2).is_err());
    assert!(analyze(&ctx, &p, None, &matrix2(1., 2., 1.), &[0, 1], 2).is_err());
    let mut bad = p.clone();
    bad.set(0, 1, 0.5);
    assert!(analyze(&ctx, &bad, None, &s, &[0, 1], 2).is_err());
    bad.set(0, 0, f64::NAN);
    assert!(analyze(&ctx, &bad, None, &s, &[0, 1], 2).is_err());
    assert!(pair_count(usize::MAX).is_err());
    assert!(workspace_bytes(usize::MAX, 2).is_err());
    assert_eq!(ctx.memory().used(), 0);
}

struct Cancel(Ctx);
impl ProgressSink for Cancel {
    fn emit(&self, event: &Progress) {
        if event.stage.ends_with("/properties/bond-orders") && matches!(event.detail, Detail::Enter)
        {
            self.0.cancel_token().cancel();
        }
    }
}

#[test]
fn memory_is_admitted_and_retained_until_drop_and_live_cancellation_releases_it() {
    let p = matrix2(1., 1., 1.);
    let s = Matrix::identity(2);
    let bytes = workspace_bytes(2, 2).unwrap();
    let small = Ctx::new().with_memory_limit(bytes - 1);
    assert_eq!(
        analyze(&small, &p, None, &s, &[0, 1], 2)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(small.memory().used(), 0);
    let ctx = Ctx::new().with_memory_limit(bytes);
    let result = analyze(&ctx, &p, None, &s, &[0, 1], 2).unwrap();
    assert!(ctx.memory().used() >= 1 << 20);
    drop(result);
    assert_eq!(ctx.memory().used(), 0);
    let base = Ctx::new().with_memory_limit(bytes);
    let ctx = base.clone().with_progress(Arc::new(Cancel(base)));
    assert_eq!(
        analyze(&ctx, &p, None, &s, &[0, 1], 2).unwrap_err().code(),
        "CANCELLED"
    );
    assert!(ctx.cancel_token().is_cancelled());
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn concurrent_calls_preserve_every_index_bit() {
    let p = matrix2(0.7, 0.3, 0.8);
    let s = matrix2(1., 0.2, 1.);
    let calculate = || {
        let ctx = Ctx::new();
        analyze(&ctx, &p, None, &s, &[0, 1], 2)
            .unwrap()
            .pairs()
            .iter()
            .map(|p| {
                [
                    p.mayer.to_bits(),
                    p.mayer_spin.to_bits(),
                    p.wiberg_lowdin.to_bits(),
                ]
            })
            .collect::<Vec<_>>()
    };
    let one = calculate();
    for threads in [1, 2, 8] {
        std::thread::scope(|scope| {
            let workers = (0..threads)
                .map(|_| scope.spawn(calculate))
                .collect::<Vec<_>>();
            for worker in workers {
                assert_eq!(one, worker.join().unwrap());
            }
        });
    }
}
