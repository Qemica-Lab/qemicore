//! Shared THC contractions checked independently in the fitted Hamiltonian.
use qemicore_common::{QError, ctx::Ctx};
use qemicore_resource::thc::{self, Factorization, Settings};
use qemicore_tensor::{
    dense::Matrix,
    mean_field::{Orbitals, TwoElectron},
    workspace::Reservation,
};

#[path = "thc_mean_field/transport.rs"]
mod transport;

fn matrix(values: [f64; 4]) -> Matrix<f64> {
    Matrix::from_col_major(2, 2, values.to_vec()).unwrap()
}

fn fit(ctx: &Ctx) -> Factorization<'_> {
    thc::fit_thc(
        ctx,
        &[
            matrix([0.8, 0.2, 0.2, -0.3]),
            matrix([0.1, -0.3, -0.3, 0.7]),
        ],
        &thc::pair_leaves(ctx, 2, 2).unwrap(),
        Settings {
            max_iterations: 0,
            ..Settings::default()
        },
    )
    .unwrap()
}

fn close(a: &Matrix<f64>, b: &Matrix<f64>) {
    assert_eq!((a.rows(), a.cols()), (b.rows(), b.cols()));
    for (a, b) in a.as_slice().iter().zip(b.as_slice()) {
        assert!((a - b).abs() < 1e-12, "{a} != {b}");
    }
}

fn oracle(ctx: &Ctx, fit: &Factorization<'_>, p: &Matrix<f64>) -> (Matrix<f64>, Matrix<f64>) {
    // Reconstruct each factor and explicitly sum four orbital indices. This
    // differs from the provider's leaf-space projected-density algorithm.
    let factors: Vec<_> = (0..fit.mixing().cols())
        .map(|l| fit.reconstruct_factor(ctx, l).unwrap())
        .collect();
    oracle_factors(&factors, p)
}

fn oracle_factors(factors: &[Matrix<f64>], p: &Matrix<f64>) -> (Matrix<f64>, Matrix<f64>) {
    let n = p.rows();
    let mut j = Matrix::square(n);
    let mut k = Matrix::square(n);
    for a in 0..n {
        for b in 0..n {
            for r in 0..n {
                for s in 0..n {
                    for w in factors {
                        j.set(a, b, j.get(a, b) + w.get(a, b) * w.get(r, s) * p.get(s, r));
                        k.set(a, b, k.get(a, b) + w.get(a, r) * w.get(s, b) * p.get(r, s));
                    }
                }
            }
        }
    }
    (j, k)
}

#[test]
fn all_shared_callbacks_use_the_actual_compact_fit_and_signed_densities() {
    let ctx = Ctx::new();
    let fit = fit(&ctx);
    assert!(fit.relative_residual > 1e-3);
    let provider: &dyn TwoElectron<Value = f64> = &fit;
    assert!(provider.supports_density_differences());
    let p = matrix([0.7, -0.2, -0.2, -0.4]);
    let b = matrix([-0.1, 0.3, 0.3, 0.6]);
    let (j, k) = oracle(&ctx, &fit, &p);
    let (jb, kb) = oracle(&ctx, &fit, &b);
    close(&provider.build_j(&ctx, &p).unwrap(), &j);
    let g = j.axpy(-0.5, &k).unwrap();
    close(&provider.build_g(&ctx, &p).unwrap(), &g);
    let (got_j, got_k) = provider.build_jk(&ctx, &p).unwrap();
    let (legacy_j, legacy_k) = fit.contract(&ctx, &p).unwrap();
    let bits = |m: &Matrix<f64>| m.as_slice().iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&got_j), bits(&legacy_j));
    assert_eq!(bits(&got_k), bits(&legacy_k));
    assert_eq!(
        bits(&provider.build_g(&ctx, &p).unwrap()),
        bits(&legacy_j.axpy(-0.5, &legacy_k).unwrap())
    );
    close(&got_j, &j);
    close(&got_k, &k);
    let (ja, ka, got_jb, got_kb) = provider.build_jk_pair(&ctx, &p, &b).unwrap();
    close(&ja, &j);
    close(&ka, &k);
    close(&got_jb, &jb);
    close(&got_kb, &kb);
    // Optional hints are deliberately unused; provide a physically consistent
    // factorization for the orbital-assisted callbacks, not the signed inputs.
    let c = matrix([0.8, 0.3, -0.2, 0.7]);
    let d = c.matmul(&c.transpose()).unwrap();
    let o = Orbitals {
        coefficients: &c,
        occupied: 2,
        scale: 1.0,
    };
    let (j, k) = oracle(&ctx, &fit, &d);
    close(
        &provider.build_g_from_orbitals(&ctx, &d, o).unwrap(),
        &j.axpy(-0.5, &k).unwrap(),
    );
    let (a, b) = provider.build_jk_from_orbitals(&ctx, &d, o).unwrap();
    close(&a, &j);
    close(&b, &k);
    let (a, b, c, d) = provider
        .build_jk_pair_from_orbitals(&ctx, &d, &d, o, o)
        .unwrap();
    close(&a, &j);
    close(&b, &k);
    close(&c, &j);
    close(&d, &k);
    for p in [matrix([0.2, -0.7, 0.4, 0.1]), matrix([0.0, -0.3, 0.3, 0.0])] {
        close(
            &provider.build_exchange_general(&ctx, &p).unwrap(),
            &oracle(&ctx, &fit, &p).1,
        );
    }
    let anti = matrix([0.0, -0.3, 0.3, 0.0]);
    close(
        &provider.build_exchange_antisymmetric(&ctx, &anti).unwrap(),
        &oracle(&ctx, &fit, &anti).1,
    );
}

#[test]
fn exact_admission_refusals_and_cancellation_release_the_provider_workspace() {
    let owner = Ctx::new();
    let fit = fit(&owner);
    let bytes = fit.mean_field_workspace_bytes().unwrap();
    assert_eq!(bytes, 1 << 20);
    let ctx = Ctx::new().with_memory_limit(bytes);
    let p = Matrix::identity(2);
    fit.build_jk_pair(&ctx, &p, &p).unwrap();
    assert_eq!(ctx.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert!(matches!(
        fit.build_g(&short, &p),
        Err(QError::MemoryExceeded { .. })
    ));
    assert_eq!(short.memory().used(), 0);
    {
        let _held = Reservation::new(&ctx, bytes).unwrap();
        assert!(matches!(
            fit.build_j(&ctx, &p),
            Err(QError::MemoryExceeded { .. })
        ));
    }
    for bad in [
        Matrix::identity(3),
        matrix([f64::NAN, 0.0, 0.0, 1.0]),
        matrix([1.0, 0.2, 0.4, 1.0]),
    ] {
        assert!(matches!(
            fit.build_jk(&ctx, &bad),
            Err(QError::InvalidInput { .. })
        ));
        assert_eq!(ctx.memory().used(), 0);
    }
    ctx.cancel_token().cancel();
    assert!(matches!(
        fit.build_exchange_general(&ctx, &p),
        Err(QError::Cancelled { .. })
    ));
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn leaf_rank_changes_the_admitted_workspace_not_the_parent_budget() {
    let owner = Ctx::new();
    let initial = Matrix::identity(64);
    let fit = thc::fit_thc(
        &owner,
        std::slice::from_ref(&initial),
        &initial,
        Settings {
            max_iterations: 0,
            ..Settings::default()
        },
    )
    .unwrap();
    let bytes = fit.mean_field_workspace_bytes().unwrap();
    assert!(bytes > 1 << 20);
    let ctx = Ctx::new().with_memory_limit(bytes);
    let (j, k) = fit.build_jk(&ctx, &initial).unwrap();
    assert!((j.get(0, 0) - 64.0).abs() < 1e-12);
    assert!((k.get(0, 0) - 1.0).abs() < 1e-12);
    assert_eq!(ctx.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert!(matches!(
        fit.build_jk_pair(&short, &initial, &initial),
        Err(QError::MemoryExceeded { .. })
    ));
    assert_eq!(short.memory().used(), 0);
}
