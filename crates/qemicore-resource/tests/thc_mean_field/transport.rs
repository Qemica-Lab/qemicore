//! Shared callbacks must consume transported factors, including dependent leaves.
use super::{
    Ctx, Matrix, Orbitals, QError, Reservation, TwoElectron, close, fit, matrix, oracle_factors,
};

fn projected(ctx: &Ctx, source: &super::Factorization<'_>, c: &Matrix<f64>) -> Vec<Matrix<f64>> {
    (0..source.mixing().cols())
        .map(|l| {
            let w = source.reconstruct_factor(ctx, l).unwrap();
            let mut projected = Matrix::zeros(c.cols(), c.cols());
            for i in 0..c.cols() {
                for j in 0..c.cols() {
                    let mut value = 0.;
                    for p in 0..c.rows() {
                        for q in 0..c.rows() {
                            value += c.get(p, i) * w.get(p, q) * c.get(q, j);
                        }
                    }
                    projected.set(i, j, value);
                }
            }
            projected
        })
        .collect()
}

#[test]
fn transformed_callbacks_preserve_the_actual_interaction_in_every_frame() {
    let owner = Ctx::new();
    let source = fit(&owner);
    let history = source.loss_history.clone();
    for c in [
        Matrix::identity(2),
        matrix([1.2, 0.3, -0.2, 0.7]),
        Matrix::from_col_major(2, 1, vec![1., 0.]).unwrap(),
        Matrix::from_col_major(2, 3, vec![1., 0., 0., 1., 0.3, -0.2]).unwrap(),
        Matrix::zeros(2, 2),
    ] {
        let ctx = Ctx::new();
        let view = source.transform(&ctx, &c).unwrap();
        let factors = projected(&owner, &source, &c);
        callbacks(&ctx, &view, &factors);
        assert_eq!(source.loss_history, history);
        assert_eq!(view.leaves().cols(), source.leaves().cols());
        drop(view);
        assert_eq!(ctx.memory().used(), 0);
    }
}

fn callbacks(ctx: &Ctx, provider: &dyn TwoElectron<Value = f64>, factors: &[Matrix<f64>]) {
    assert!(provider.supports_density_differences());
    let n = factors[0].rows();
    let mut p = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            p.set(i, j, 0.7 - 0.4 * (i + j) as f64);
        }
    }
    let beta = p.axpy(-0.3, &Matrix::identity(n)).unwrap();
    let (j, k) = oracle_factors(factors, &p);
    let (jb, kb) = oracle_factors(factors, &beta);
    close(
        &provider.build_g(ctx, &p).unwrap(),
        &j.axpy(-0.5, &k).unwrap(),
    );
    close(&provider.build_j(ctx, &p).unwrap(), &j);
    let (a, b) = provider.build_jk(ctx, &p).unwrap();
    close(&a, &j);
    close(&b, &k);
    let (a, b, c, d) = provider.build_jk_pair(ctx, &p, &beta).unwrap();
    close(&a, &j);
    close(&b, &k);
    close(&c, &jb);
    close(&d, &kb);
    let delta = p.axpy(-1., &beta).unwrap();
    close(
        &provider.build_g(ctx, &delta).unwrap(),
        &provider
            .build_g(ctx, &p)
            .unwrap()
            .axpy(-1., &provider.build_g(ctx, &beta).unwrap())
            .unwrap(),
    );
    let identity = Matrix::identity(n);
    let hint = Orbitals {
        coefficients: &identity,
        occupied: n,
        scale: 1.,
    };
    let (j, k) = oracle_factors(factors, &identity);
    close(
        &provider
            .build_g_from_orbitals(ctx, &identity, hint)
            .unwrap(),
        &j.axpy(-0.5, &k).unwrap(),
    );
    let (a, b) = provider
        .build_jk_from_orbitals(ctx, &identity, hint)
        .unwrap();
    close(&a, &j);
    close(&b, &k);
    let (a, b, c, d) = provider
        .build_jk_pair_from_orbitals(ctx, &identity, &identity, hint, hint)
        .unwrap();
    close(&a, &j);
    close(&b, &k);
    close(&c, &j);
    close(&d, &k);
    for i in 0..n {
        for j in 0..n {
            p.set(i, j, 0.2 + 0.3 * i as f64 - 0.4 * j as f64);
        }
    }
    close(
        &provider.build_exchange_general(ctx, &p).unwrap(),
        &oracle_factors(factors, &p).1,
    );
    let anti = p.axpy(-1., &p.transpose()).unwrap();
    close(
        &provider.build_exchange_antisymmetric(ctx, &anti).unwrap(),
        &oracle_factors(factors, &anti).1,
    );
}

#[test]
fn transported_workspace_preserves_live_owners_and_refuses_bad_densities() {
    let owner = Ctx::new();
    let source = fit(&owner);
    let views = Ctx::new();
    let view = source
        .transform(&views, &matrix([1.2, 0.3, -0.2, 0.7]))
        .unwrap();
    let held = views.memory().used();
    let bytes = view.mean_field_workspace_bytes().unwrap();
    let ctx = Ctx::new().with_memory_limit(bytes);
    let p = Matrix::identity(2);
    view.build_jk_pair(&ctx, &p, &p).unwrap();
    assert_eq!(ctx.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert!(matches!(
        view.build_g(&short, &p),
        Err(QError::MemoryExceeded { .. })
    ));
    assert_eq!(short.memory().used(), 0);
    {
        // Sub-threshold reservations intentionally do not charge this budget.
        let held_bytes = qemicore_common::ctx::MemoryBudget::THRESHOLD;
        let held_region = Reservation::new(&ctx, held_bytes).unwrap();
        assert_eq!(held_region.bytes(), held_bytes);
        assert_eq!(ctx.memory().used(), held_bytes);
        assert!(matches!(
            view.build_j(&ctx, &p),
            Err(QError::MemoryExceeded { .. })
        ));
        assert_eq!(ctx.memory().used(), held_bytes);
    }
    assert_eq!(ctx.memory().used(), 0);
    for bad in [
        Matrix::identity(3),
        matrix([f64::NAN, 0., 0., 1.]),
        matrix([1., 0.2, 0.4, 1.]),
    ] {
        assert!(matches!(
            view.build_jk(&ctx, &bad),
            Err(QError::InvalidInput { .. })
        ));
        assert_eq!(ctx.memory().used(), 0);
    }
    let overflow = matrix([f64::MAX; 4]);
    assert!(view.build_jk(&ctx, &overflow).is_err());
    assert_eq!(ctx.memory().used(), 0);
    ctx.cancel_token().cancel();
    assert!(matches!(
        view.build_exchange_general(&ctx, &p),
        Err(QError::Cancelled { .. })
    ));
    assert_eq!(ctx.memory().used(), 0);
    assert_eq!(views.memory().used(), held);
    drop(view);
    assert_eq!(views.memory().used(), 0);
}

#[test]
fn transported_shared_callbacks_are_concurrently_identical() {
    let owner = Ctx::new();
    let source = fit(&owner);
    let ctx = Ctx::new();
    let view = source
        .transform(&ctx, &matrix([1.2, 0.3, -0.2, 0.7]))
        .unwrap();
    let p = matrix([0.7, -0.2, -0.2, -0.4]);
    let mut previous = None;
    let compute = || {
        let (a, b, c, d) = view.build_jk_pair(&ctx, &p, &p).unwrap();
        [
            a,
            b,
            c,
            d,
            view.build_g(&ctx, &p).unwrap(),
            view.build_exchange_general(&ctx, &p).unwrap(),
        ]
        .into_iter()
        .flat_map(|m| m.as_slice().iter().map(|v| v.to_bits()).collect::<Vec<_>>())
        .collect::<Vec<_>>()
    };
    for threads in [1, 2, 8] {
        let batches = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..threads).map(|_| scope.spawn(compute)).collect();
            handles
                .into_iter()
                .map(|h| h.join().unwrap())
                .collect::<Vec<_>>()
        });
        for values in batches {
            if let Some(old) = previous.replace(values.clone()) {
                assert_eq!(values, old);
            }
        }
    }
}
