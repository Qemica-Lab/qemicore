//! Shared callbacks retain the selected spectral interaction and its budget.
use qemicore_common::{QError, ctx::Ctx};
use qemicore_resource::encoding::DoubleFactorized;
use qemicore_tensor::{
    dense::Matrix,
    mean_field::{Orbitals, TwoElectron},
    workspace::Reservation,
};

fn matrix(values: [f64; 4]) -> Matrix<f64> {
    Matrix::from_col_major(2, 2, values.to_vec()).unwrap()
}

fn factors(ctx: &Ctx, threshold: f64) -> DoubleFactorized<'_> {
    DoubleFactorized::from_vectors(
        ctx,
        &[
            matrix([0.8, 0.2, 0.2, -0.3]),
            matrix([0.1, -0.3, -0.3, 0.7]),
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

fn oracle(
    ctx: &Ctx,
    factors: &DoubleFactorized<'_>,
    p: &Matrix<f64>,
) -> (Matrix<f64>, Matrix<f64>) {
    let mut j = Matrix::square(2);
    let mut k = Matrix::square(2);
    for index in 0..factors.summary().eigenvalues.len() {
        let w = factors.reconstruct_factor(ctx, index).unwrap();
        for a in 0..2 {
            for b in 0..2 {
                for r in 0..2 {
                    for s in 0..2 {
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
fn signed_paired_and_general_callbacks_match_the_retained_operator() {
    let ctx = Ctx::new();
    let p = matrix([0.7, -0.2, -0.2, -0.4]);
    let b = matrix([-0.1, 0.3, 0.3, 0.6]);
    for (threshold, retained) in [(0.0, 4), (0.5, 2), (100.0, 0)] {
        let factors = factors(&ctx, threshold);
        let provider: &dyn TwoElectron<Value = f64> = &factors;
        assert!(provider.supports_density_differences());
        assert_eq!(factors.summary().eigenvectors, retained);
        let (j, k) = oracle(&ctx, &factors, &p);
        let (jb, kb) = oracle(&ctx, &factors, &b);
        close(&provider.build_j(&ctx, &p).unwrap(), &j);
        close(
            &provider.build_g(&ctx, &p).unwrap(),
            &j.axpy(-0.5, &k).unwrap(),
        );
        let (a, b, c, d) = provider.build_jk_pair(&ctx, &p, &b).unwrap();
        close(&a, &j);
        close(&b, &k);
        close(&c, &jb);
        close(&d, &kb);
        let (a, b) = provider.build_jk(&ctx, &p).unwrap();
        close(&a, &j);
        close(&b, &k);
        for density in [matrix([0.2, -0.7, 0.4, 0.1]), matrix([0., -0.3, 0.3, 0.])] {
            close(
                &provider.build_exchange_general(&ctx, &density).unwrap(),
                &oracle(&ctx, &factors, &density).1,
            );
        }
        let anti = matrix([0., -0.3, 0.3, 0.]);
        close(
            &provider.build_exchange_antisymmetric(&ctx, &anti).unwrap(),
            &oracle(&ctx, &factors, &anti).1,
        );
        let difference = p.axpy(-1.0, &matrix([-0.1, 0.3, 0.3, 0.6])).unwrap();
        close(
            &provider.build_j(&ctx, &difference).unwrap(),
            &j.axpy(-1.0, &jb).unwrap(),
        );
    }
}

#[test]
fn orbital_hints_use_the_same_density_contractions() {
    let ctx = Ctx::new();
    let factors = factors(&ctx, 0.5);
    let c = matrix([0.8, 0.3, -0.2, 0.7]);
    let p = c.matmul(&c.transpose()).unwrap();
    let hint = Orbitals {
        coefficients: &c,
        occupied: 2,
        scale: 1.0,
    };
    let (j, k) = oracle(&ctx, &factors, &p);
    close(
        &factors.build_g_from_orbitals(&ctx, &p, hint).unwrap(),
        &j.axpy(-0.5, &k).unwrap(),
    );
    let (a, b) = factors.build_jk_from_orbitals(&ctx, &p, hint).unwrap();
    close(&a, &j);
    close(&b, &k);
    let (a, b, c, d) = factors
        .build_jk_pair_from_orbitals(&ctx, &p, &p, hint, hint)
        .unwrap();
    close(&a, &j);
    close(&b, &k);
    close(&c, &j);
    close(&d, &k);
}

#[test]
fn admission_invalid_inputs_and_cancellation_release_scratch() {
    let owner = Ctx::new();
    let factors = factors(&owner, 0.5);
    let bytes = factors.mean_field_workspace_bytes().unwrap();
    assert_eq!(bytes, 1 << 20);
    let ctx = Ctx::new().with_memory_limit(bytes);
    let p = Matrix::identity(2);
    factors.build_jk_pair(&ctx, &p, &p).unwrap();
    assert_eq!(ctx.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert!(matches!(
        factors.build_g(&short, &p),
        Err(QError::MemoryExceeded { .. })
    ));
    let held = Reservation::new(&ctx, bytes).unwrap();
    assert!(matches!(
        factors.build_j(&ctx, &p),
        Err(QError::MemoryExceeded { .. })
    ));
    drop(held);
    for bad in [
        Matrix::identity(3),
        matrix([f64::NAN, 0., 0., 1.]),
        matrix([1., 0.2, 0.4, 1.]),
    ] {
        assert!(matches!(
            factors.build_jk(&ctx, &bad),
            Err(QError::InvalidInput { .. })
        ));
        assert!(matches!(
            factors.build_jk_pair(&ctx, &p, &bad),
            Err(QError::InvalidInput { .. })
        ));
        assert_eq!(ctx.memory().used(), 0);
    }
    ctx.cancel_token().cancel();
    assert!(matches!(
        factors.build_exchange_general(&ctx, &p),
        Err(QError::Cancelled { .. })
    ));
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn large_empty_interaction_still_admits_all_paired_output_storage() {
    let owner = Ctx::new();
    let factor = Matrix::square(128);
    let factors = DoubleFactorized::from_vectors(&owner, &[factor], 0.).unwrap();
    let bytes = factors.mean_field_workspace_bytes().unwrap();
    assert_eq!(bytes, 2 << 20);
    let ctx = Ctx::new().with_memory_limit(bytes);
    let p = Matrix::identity(128);
    let (a, b, c, d) = factors.build_jk_pair(&ctx, &p, &p).unwrap();
    for m in [a, b, c, d] {
        assert!(m.as_slice().iter().all(|v| *v == 0.));
    }
    assert_eq!(ctx.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert!(matches!(
        factors.build_jk_pair(&short, &p, &p),
        Err(QError::MemoryExceeded { .. })
    ));
}
