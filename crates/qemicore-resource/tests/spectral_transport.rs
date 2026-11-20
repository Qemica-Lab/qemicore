//! Congruence and unchanged ordered arithmetic for transported spectral factors.
use qemicore_common::{QError, ctx::Ctx};
use qemicore_resource::encoding::{DoubleFactorized, spectral_transport::workspace_bytes};
use qemicore_tensor::{
    dense::Matrix,
    mean_field::{Orbitals, TwoElectron},
    workspace::Reservation,
};

#[path = "spectral_transport/legacy.rs"]
mod legacy;

fn matrix(rows: usize, cols: usize, values: &[f64]) -> Matrix<f64> {
    Matrix::from_col_major(rows, cols, values.to_vec()).unwrap()
}

fn source(ctx: &Ctx, threshold: f64) -> DoubleFactorized<'_> {
    DoubleFactorized::from_vectors(
        ctx,
        &[
            matrix(3, 3, &[0.8, 0.2, -0.1, 0.2, -0.3, 0.4, -0.1, 0.4, 0.6]),
            Matrix::square(3),
            matrix(3, 3, &[-0.2, 0.3, 0.1, 0.3, 0.7, -0.2, 0.1, -0.2, -0.5]),
        ],
        threshold,
    )
    .unwrap()
}

fn close(a: &Matrix<f64>, b: &Matrix<f64>) {
    assert_eq!((a.rows(), a.cols()), (b.rows(), b.cols()));
    for (a, b) in a.as_slice().iter().zip(b.as_slice()) {
        assert!((a - b).abs() < 2e-12, "{a} != {b}");
    }
}

fn project(w: &Matrix<f64>, c: &Matrix<f64>) -> Matrix<f64> {
    let mut out = Matrix::square(c.cols());
    for i in 0..c.cols() {
        for j in 0..c.cols() {
            let mut v = 0.;
            for a in 0..c.rows() {
                for b in 0..c.rows() {
                    v += c.get(a, i) * w.get(a, b) * c.get(b, j);
                }
            }
            out.set(i, j, v);
        }
    }
    out
}

fn oracle(w: &[Matrix<f64>], p: &Matrix<f64>) -> (Matrix<f64>, Matrix<f64>) {
    let n = p.rows();
    let (mut j, mut k) = (Matrix::square(n), Matrix::square(n));
    for w in w {
        for a in 0..n {
            for b in 0..n {
                for r in 0..n {
                    for s in 0..n {
                        j.set(a, b, j.get(a, b) + w.get(a, b) * w.get(r, s) * p.get(r, s));
                        k.set(a, b, k.get(a, b) + w.get(a, r) * w.get(b, s) * p.get(r, s));
                    }
                }
            }
        }
    }
    (j, k)
}

fn density(n: usize, symmetric: bool) -> Matrix<f64> {
    let mut p = Matrix::square(n);
    for a in 0..n {
        for b in 0..n {
            p.set(
                a,
                b,
                if symmetric {
                    (a + b) as f64 * 0.17 - 0.4
                } else {
                    a as f64 * 0.2 - b as f64 * 0.3
                },
            );
        }
    }
    p
}

#[test]
fn projected_nonorthogonal_zero_and_expanded_maps_keep_the_retained_operator() {
    let ctx = Ctx::new();
    let maps = [
        Matrix::identity(3),
        matrix(3, 2, &[0.8, -0.2, 0.3, 0.1, 0.7, -0.4]),
        matrix(3, 1, &[0.7, -0.2, 0.5]),
        matrix(3, 4, &[1., 0., 0., 1., 0., 0., 0., 0., 0., 0., 0.5, -0.2]),
        Matrix::zeros(3, 2),
    ];
    for threshold in [0., 0.3, 100.] {
        let source = source(&ctx, threshold);
        for c in &maps {
            let view = source.transform(&ctx, c).unwrap();
            assert_eq!(view.columns().len(), 3);
            assert_eq!(view.columns()[1].cols(), 0);
            assert!(std::ptr::eq(
                view.weights(),
                source.summary().eigenvalues.as_slice()
            ));
            let expected: Vec<_> = (0..3)
                .map(|l| project(&source.reconstruct_factor(&ctx, l).unwrap(), c))
                .collect();
            for (l, w) in expected.iter().enumerate() {
                assert_eq!(view.columns()[l].cols(), source.rotations()[l].cols());
                close(&view.reconstruct_factor(&ctx, l).unwrap(), w);
            }
            check_callbacks(&ctx, &view, &expected);
        }
    }
}

fn check_callbacks(ctx: &Ctx, view: &impl TwoElectron<Value = f64>, expected: &[Matrix<f64>]) {
    let p = density(expected[0].rows(), true);
    let beta = Matrix::square(p.rows()).axpy(-0.4, &p).unwrap();
    let (j, k) = oracle(expected, &p);
    let (jb, kb) = oracle(expected, &beta);
    assert!(view.supports_density_differences());
    close(&view.build_j(ctx, &p).unwrap(), &j);
    close(&view.build_g(ctx, &p).unwrap(), &j.axpy(-0.5, &k).unwrap());
    let (a, b) = view.build_jk(ctx, &p).unwrap();
    close(&a, &j);
    close(&b, &k);
    let (a, b, c, d) = view.build_jk_pair(ctx, &p, &beta).unwrap();
    close(&a, &j);
    close(&b, &k);
    close(&c, &jb);
    close(&d, &kb);
    let general = density(p.rows(), false);
    close(
        &view.build_exchange_general(ctx, &general).unwrap(),
        &oracle(expected, &general).1,
    );
    let anti = general.axpy(-1., &general.transpose()).unwrap();
    close(
        &view.build_exchange_antisymmetric(ctx, &anti).unwrap(),
        &oracle(expected, &anti).1,
    );
    let c = Matrix::identity(p.rows());
    let hint = Orbitals {
        coefficients: &c,
        occupied: p.rows(),
        scale: 1.,
    };
    let (a, b) = view.build_jk_from_orbitals(ctx, &p, hint).unwrap();
    close(&a, &j);
    close(&b, &k);
}

#[test]
fn original_provider_preserves_legacy_contraction_bits() {
    let ctx = Ctx::new();
    for threshold in [0., 0.3, 100.] {
        let source = source(&ctx, threshold);
        for p in [density(3, true), density(3, false)] {
            let (j, k) = source.coulomb_exchange(&ctx, &p).unwrap();
            let (old_j, old_k) = legacy::contract(&ctx, &source, &p).unwrap();
            let bits =
                |m: &Matrix<f64>| m.as_slice().iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&j), bits(&old_j));
            assert_eq!(bits(&k), bits(&old_k));
        }
    }
}

#[test]
fn constructor_and_consumers_preserve_live_memory_and_refuse_short_budgets() {
    let owner = Ctx::new();
    let source = source(&owner, 0.);
    let ranks: Vec<_> = source.rotations().iter().map(Matrix::cols).collect();
    let bytes = workspace_bytes(3, 2, &ranks).unwrap();
    let ctx = Ctx::new().with_memory_limit(bytes);
    let c = matrix(3, 2, &[1., 0., 0., 0., 1., 0.]);
    let view = source.transform(&ctx, &c).unwrap();
    let held = ctx.memory().used();
    assert_eq!(held, 1 << 20);
    assert!(matches!(
        source.transform(&ctx, &c),
        Err(QError::MemoryExceeded { .. })
    ));
    let needed = view.mean_field_workspace_bytes().unwrap();
    let work = Ctx::new().with_memory_limit(needed);
    let p = Matrix::identity(2);
    view.build_jk_pair(&work, &p, &p).unwrap();
    assert_eq!(work.memory().used(), 0);
    assert_eq!(ctx.memory().used(), held);
    let guard = Reservation::new(&work, needed).unwrap();
    assert!(matches!(
        view.build_g(&work, &p),
        Err(QError::MemoryExceeded { .. })
    ));
    drop(guard);
    let short = Ctx::new().with_memory_limit(needed - 1);
    assert!(matches!(
        view.build_jk_pair(&short, &p, &p),
        Err(QError::MemoryExceeded { .. })
    ));
    drop(view);
    assert_eq!(ctx.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert!(matches!(
        source.transform(&short, &c),
        Err(QError::MemoryExceeded { .. })
    ));
    assert_eq!(short.memory().used(), 0);
}

#[test]
fn bad_maps_densities_overflow_and_cancellation_leave_no_partial_storage() {
    let owner = Ctx::new();
    let source = source(&owner, 0.);
    let ctx = Ctx::new();
    for c in [
        Matrix::identity(2),
        Matrix::zeros(3, 0),
        matrix(3, 1, &[f64::NAN, 0., 0.]),
    ] {
        assert!(matches!(
            source.transform(&ctx, &c),
            Err(QError::InvalidInput { .. })
        ));
        assert_eq!(ctx.memory().used(), 0);
    }
    for (n, m, r) in [
        (0, 1, vec![0]),
        (3, 0, vec![1]),
        (3, 2, vec![]),
        (3, 2, vec![4]),
        (usize::MAX, 2, vec![1]),
        (2, usize::MAX, vec![2]),
        (2, usize::MAX, vec![0]),
    ] {
        assert!(workspace_bytes(n, m, &r).is_err());
    }
    let view = source.transform(&ctx, &Matrix::identity(3)).unwrap();
    assert!(view.reconstruct_factor(&ctx, 3).is_err());
    for p in [
        Matrix::identity(2),
        matrix(3, 3, &[f64::INFINITY, 0., 0., 0., 1., 0., 0., 0., 1.]),
        density(3, false),
    ] {
        assert!(matches!(
            view.build_jk(&ctx, &p),
            Err(QError::InvalidInput { .. })
        ));
    }
    let held = ctx.memory().used();
    ctx.cancel_token().cancel();
    assert!(matches!(
        view.build_j(&ctx, &Matrix::identity(3)),
        Err(QError::Cancelled { .. })
    ));
    assert!(matches!(
        source.transform(&ctx, &Matrix::identity(3)),
        Err(QError::Cancelled { .. })
    ));
    assert_eq!(ctx.memory().used(), held);
    drop(view);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn projected_rank_larger_than_target_prices_its_actual_kernel() {
    let owner = Ctx::new();
    let n = 384;
    let source = DoubleFactorized::from_vectors(&owner, &[Matrix::identity(n)], 0.).unwrap();
    let c = matrix(n, 1, &vec![0.01; n]);
    let view = source.transform(&owner, &c).unwrap();
    assert_eq!(view.columns()[0].cols(), n);
    let bytes = view.mean_field_workspace_bytes().unwrap();
    assert_eq!(bytes, 2 << 20);
    let exact = Ctx::new().with_memory_limit(bytes);
    let p = Matrix::identity(1);
    let (j, k) = view.build_jk(&exact, &p).unwrap();
    close(&j, &matrix(1, 1, &[(n as f64 * 0.0001).powi(2)]));
    close(&j, &k);
    assert_eq!(exact.memory().used(), 0);
    assert!(matches!(
        view.build_jk(&Ctx::new().with_memory_limit(bytes - 1), &p),
        Err(QError::MemoryExceeded { .. })
    ));
}

#[test]
fn repeated_and_concurrent_transports_keep_identical_bits() {
    let ctx = Ctx::new();
    let source = source(&ctx, 0.3);
    let c = matrix(3, 2, &[0.8, -0.2, 0.3, 0.1, 0.7, -0.4]);
    let run = || {
        let view = source.transform(&ctx, &c).unwrap();
        let (j, k) = view.build_jk(&ctx, &density(2, true)).unwrap();
        view.columns()
            .iter()
            .flat_map(|m| m.as_slice().iter())
            .chain(j.as_slice())
            .chain(k.as_slice())
            .map(|v| v.to_bits())
            .collect::<Vec<_>>()
    };
    let expected = run();
    println!("SPECTRAL_TRANSPORT_BITS={expected:?}");
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..8).map(|_| scope.spawn(run)).collect();
        for handle in handles {
            assert_eq!(handle.join().unwrap(), expected);
        }
    });
}

#[test]
fn map_scaling_and_nonfinite_arithmetic_do_not_become_spectral_cost_claims() {
    let ctx = Ctx::new();
    let source = source(&ctx, 0.3);
    let c = matrix(3, 2, &[0.8, -0.2, 0.3, 0.1, 0.7, -0.4]);
    let scaled = Matrix::zeros(3, 2).axpy(2., &c).unwrap();
    let first = source.transform(&ctx, &c).unwrap();
    let second = source.transform(&ctx, &scaled).unwrap();
    assert_eq!(first.weights(), second.weights());
    for index in 0..3 {
        let expected = Matrix::square(2)
            .axpy(4., &first.reconstruct_factor(&ctx, index).unwrap())
            .unwrap();
        close(&second.reconstruct_factor(&ctx, index).unwrap(), &expected);
    }
    let p = Matrix::identity(2);
    let (j, k) = first.coulomb_exchange(&ctx, &p).unwrap();
    let (sj, sk) = second.coulomb_exchange(&ctx, &p).unwrap();
    close(&sj, &Matrix::square(2).axpy(16., &j).unwrap());
    close(&sk, &Matrix::square(2).axpy(16., &k).unwrap());

    let ones = matrix(3, 3, &[1.; 9]);
    let source = DoubleFactorized::from_vectors(&ctx, &[ones], 0.01).unwrap();
    let rotation = &source.rotations()[0];
    assert_eq!(rotation.cols(), 1);
    let huge = matrix(
        3,
        1,
        &(0..3)
            .map(|i| f64::MAX.copysign(rotation.get(i, 0)))
            .collect::<Vec<_>>(),
    );
    let work = Ctx::new();
    assert!(matches!(
        source.transform(&work, &huge),
        Err(QError::Numeric { .. })
    ));
    assert_eq!(work.memory().used(), 0);
    let diagonal = DoubleFactorized::from_vectors(&ctx, &[Matrix::identity(1)], 0.).unwrap();
    let huge = diagonal
        .transform(&work, &matrix(1, 1, &[f64::MAX]))
        .unwrap();
    let held = work.memory().used();
    assert!(matches!(
        huge.reconstruct_factor(&work, 0),
        Err(QError::Numeric { .. })
    ));
    assert!(matches!(
        huge.build_jk(&work, &Matrix::identity(1)),
        Err(QError::Numeric { .. })
    ));
    assert_eq!(work.memory().used(), held);
    drop(huge);
    assert_eq!(work.memory().used(), 0);
}
