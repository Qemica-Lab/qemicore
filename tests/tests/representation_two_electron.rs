//! Shared two-electron boundary: native arithmetic and non-Gaussian providers.
use qemicore_basis::BasisSet;
use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_ints::{MdEngine, Repulsion};
use qemicore_mol::io::xyz;
use qemicore_scf::{
    driver::{self, FockBuild, ScfSettings},
    incremental::Incremental,
};
use qemicore_tensor::{
    basis::SampleScalar,
    complex::Complex,
    dense::Matrix,
    dual::Dual,
    mean_field::{Orbitals, SpinPair, TwoElectron},
    operator::matrix_bytes,
};
use std::{
    ops::{Add, Mul},
    sync::Mutex,
};

fn bits(m: &Matrix<f64>) -> Vec<u64> {
    m.as_slice().iter().map(|x| x.to_bits()).collect()
}
fn same(a: &Matrix<f64>, b: &Matrix<f64>) {
    assert_eq!(bits(a), bits(b));
}
fn pair_same(a: &(Matrix<f64>, Matrix<f64>), b: &(Matrix<f64>, Matrix<f64>)) {
    same(&a.0, &b.0);
    same(&a.1, &b.1);
}
fn spin_same(a: &SpinPair<f64>, b: &SpinPair<f64>) {
    same(&a.0, &b.0);
    same(&a.1, &b.1);
    same(&a.2, &b.2);
    same(&a.3, &b.3);
}

#[test]
fn native_dense_direct_and_fitted_contracts_preserve_every_builder_bit() {
    let ctx = Ctx::new();
    let mol = xyz::parse(
        "3\nwater\nO 0 0 0\nH 0.758 0 0.586\nH -0.758 0 0.586\n",
        0,
        1,
    )
    .unwrap();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let n = basis.n_functions();
    let mut coefficients = Matrix::zeros(n, 2);
    for i in 0..n {
        for j in 0..2 {
            coefficients.set(i, j, 0.1 * ((3 * i + j + 1) as f64).sin());
        }
    }
    let alpha = driver::density_from_coefficients(&coefficients, 2, n, 2.);
    let beta = driver::density_from_coefficients(&coefficients, 1, n, 1.);
    let oa = Orbitals {
        coefficients: &coefficients,
        occupied: 2,
        scale: 2.,
    };
    let ob = Orbitals {
        coefficients: &coefficients,
        occupied: 1,
        scale: 1.,
    };
    for fock in [
        FockBuild::Dense,
        FockBuild::Direct,
        FockBuild::DensityFitted {
            auxiliary: driver::DEFAULT_AUXILIARY,
        },
    ] {
        let prep = driver::prepare(
            &ctx,
            &mol,
            &basis,
            &MdEngine,
            ScfSettings {
                fock,
                ..ScfSettings::default()
            },
            2,
        )
        .unwrap();
        let native = &prep.eri;
        let shared: &dyn TwoElectron<Value = f64> = native;
        assert_eq!(shared.supports_density_differences(), native.is_direct());
        same(
            &shared.build_g(&ctx, &alpha).unwrap(),
            &native.build_g(&ctx, &alpha).unwrap(),
        );
        same(
            &shared.build_j(&ctx, &alpha).unwrap(),
            &native.build_j(&ctx, &alpha).unwrap(),
        );
        pair_same(
            &shared.build_jk(&ctx, &alpha).unwrap(),
            &native.build_jk(&ctx, &alpha).unwrap(),
        );
        spin_same(
            &shared.build_jk_pair(&ctx, &alpha, &beta).unwrap(),
            &native.build_jk_pair(&ctx, &alpha, &beta).unwrap(),
        );
        same(
            &shared.build_g_from_orbitals(&ctx, &alpha, oa).unwrap(),
            &native.build_g_from_orbitals(&ctx, &alpha, oa).unwrap(),
        );
        pair_same(
            &shared.build_jk_from_orbitals(&ctx, &alpha, oa).unwrap(),
            &native.build_jk_from_orbitals(&ctx, &alpha, oa).unwrap(),
        );
        spin_same(
            &shared
                .build_jk_pair_from_orbitals(&ctx, &alpha, &beta, oa, ob)
                .unwrap(),
            &native
                .build_jk_pair_from_orbitals(&ctx, &alpha, &beta, oa, ob)
                .unwrap(),
        );
        check_exchange_and_threads(&ctx, native, &alpha);
    }
    assert_eq!(ctx.memory().used(), 0);
}

fn check_exchange_and_threads(ctx: &Ctx, native: &Repulsion, density: &Matrix<f64>) {
    let shared: &dyn TwoElectron<Value = f64> = native;
    let mut general = density.clone();
    general.set(0, 1, 0.9);
    same(
        &shared.build_exchange_general(ctx, &general).unwrap(),
        &native.build_exchange_general(ctx, &general).unwrap(),
    );
    let mut antisymmetric = Matrix::zeros(density.rows(), density.rows());
    antisymmetric.set(0, 1, 0.5);
    antisymmetric.set(1, 0, -0.5);
    same(
        &shared
            .build_exchange_antisymmetric(ctx, &antisymmetric)
            .unwrap(),
        &native
            .build_exchange_antisymmetric(ctx, &antisymmetric)
            .unwrap(),
    );
    let reference = bits(&shared.build_g(ctx, density).unwrap());
    for threads in [1, 2, 8] {
        let got = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| shared.build_g(ctx, density).unwrap());
        assert_eq!(bits(&got), reference);
    }
}

#[test]
fn native_boundary_refuses_bad_shapes_hints_nonfinite_values_and_short_memory() {
    let provider = Repulsion::Dense(vec![0.; 16]);
    let op: &dyn TwoElectron<Value = f64> = &provider;
    let p = Matrix::identity(2);
    let ctx = Ctx::new();
    for bad in [
        Matrix::zeros(1, 1),
        Matrix::zeros(2, 1),
        Matrix::zeros(1, 2),
    ] {
        assert!(op.build_g(&ctx, &bad).is_err());
        assert!(op.build_jk_pair(&ctx, &p, &bad).is_err());
        assert!(op.build_exchange_general(&ctx, &bad).is_err());
    }
    for value in [f64::NAN, f64::INFINITY] {
        let mut bad = p.clone();
        bad.set(0, 0, value);
        assert_eq!(op.build_j(&ctx, &bad).unwrap_err().code(), "NUMERIC");
        assert_eq!(op.build_g(&ctx, &bad).unwrap_err().code(), "NUMERIC");
    }
    for provider in [
        Repulsion::Dense(vec![]),
        Repulsion::Dense(vec![0.; 15]),
        Repulsion::Fitted(qemicore_ints::df::Fitted {
            nbf: 2,
            naux: 1,
            naux_offered: 1,
            b: vec![0.; 3],
        }),
    ] {
        assert!(TwoElectron::build_j(&provider, &ctx, &p).is_err());
    }
    let hint = |occupied, scale| Orbitals {
        coefficients: &p,
        occupied,
        scale,
    };
    for bad in [hint(3, 1.), hint(1, -1.), hint(1, f64::NAN)] {
        assert!(op.build_g_from_orbitals(&ctx, &p, bad).is_err());
        assert!(op.build_jk_from_orbitals(&ctx, &p, bad).is_err());
        assert!(
            op.build_jk_pair_from_orbitals(&ctx, &p, &p, hint(1, 1.), bad)
                .is_err()
        );
    }
    let nonfinite = Repulsion::Dense(vec![f64::INFINITY; 16]);
    assert_eq!(
        TwoElectron::build_j(&nonfinite, &ctx, &p)
            .unwrap_err()
            .code(),
        "NUMERIC"
    );
    let overflowing = Repulsion::Dense(vec![f64::MAX; 16]);
    let doubled = p.axpy(1., &p).unwrap();
    assert_eq!(
        TwoElectron::build_j(&overflowing, &ctx, &doubled)
            .unwrap_err()
            .code(),
        "NUMERIC"
    );
    let mut bad_coefficients = p.clone();
    bad_coefficients.set(0, 1, f64::NAN);
    let bad_hint = Orbitals {
        coefficients: &bad_coefficients,
        occupied: 1,
        scale: 1.,
    };
    assert_eq!(
        op.build_g_from_orbitals(&ctx, &p, bad_hint)
            .unwrap_err()
            .code(),
        "NUMERIC"
    );
    for (matrices, route) in [(1, 0), (2, 1), (4, 2)] {
        let required = 32 * matrices;
        for limit in [required - 1, required] {
            let budget = Ctx::new().with_memory_limit(limit);
            let result = match route {
                0 => op.build_g(&budget, &p).map(|_| ()),
                1 => op.build_jk(&budget, &p).map(|_| ()),
                _ => op.build_jk_pair(&budget, &p, &p).map(|_| ()),
            };
            if limit == required {
                result.unwrap();
            } else {
                assert_eq!(result.unwrap_err().code(), "MEM_EXCEEDED");
            }
            assert_eq!(budget.memory().used(), 0);
        }
    }
    ctx.cancel_token().cancel();
    assert_eq!(op.build_g(&ctx, &p).unwrap_err().code(), "CANCELLED");
    assert_eq!(ctx.memory().used(), 0);
}

// Constant interaction in an abstract orthonormal basis: (pq|rs)=delta_pq delta_rs.
// It is not a Gaussian or plane-wave Coulomb model. Independent algebra gives
// J(P)=Tr(P) I, K(P)=P, so complex off-diagonals and signed responses are visible.
struct Constant<S: SampleScalar> {
    half_negative: S,
    incremental: bool,
    calls: Mutex<Vec<Matrix<S>>>,
}
impl<S: SampleScalar> Constant<S> {
    fn new(half_negative: S, incremental: bool) -> Self {
        Self {
            half_negative,
            incremental,
            calls: Mutex::new(Vec::new()),
        }
    }
    fn check(&self, ctx: &Ctx, p: &Matrix<S>, outputs: u64) -> Result<()> {
        ctx.check_cancelled()?;
        if p.rows() != p.cols() || p.rows() == 0 || p.as_slice().iter().any(|v| !v.is_finite()) {
            return Err(QError::InvalidInput {
                field: "test.density".into(),
                message: "finite square density required".into(),
            });
        }
        ctx.memory().check(matrix_bytes::<S>(p.rows())? * outputs)?;
        self.calls.lock().unwrap().push(p.clone());
        Ok(())
    }
}
impl<S> TwoElectron for Constant<S>
where
    S: SampleScalar + Add<Output = S> + Mul<Output = S>,
{
    type Value = S;
    fn supports_density_differences(&self) -> bool {
        self.incremental
    }
    fn build_j(&self, ctx: &Ctx, p: &Matrix<S>) -> Result<Matrix<S>> {
        self.check(ctx, p, 1)?;
        let mut trace = S::ZERO;
        for i in 0..p.rows() {
            trace = trace + p.get(i, i);
        }
        let mut j = Matrix::square(p.rows());
        for i in 0..p.rows() {
            j.set(i, i, trace);
        }
        Ok(j)
    }
    fn build_g(&self, ctx: &Ctx, p: &Matrix<S>) -> Result<Matrix<S>> {
        let mut g = self.build_j(ctx, p)?;
        for i in 0..p.rows() {
            for j in 0..p.cols() {
                g.set(i, j, g.get(i, j) + self.half_negative * p.get(i, j));
            }
        }
        Ok(g)
    }
    fn build_jk(&self, ctx: &Ctx, p: &Matrix<S>) -> Result<(Matrix<S>, Matrix<S>)> {
        self.check(ctx, p, 2)?;
        Ok((self.build_j(ctx, p)?, p.clone()))
    }
    fn build_jk_pair(&self, ctx: &Ctx, a: &Matrix<S>, b: &Matrix<S>) -> Result<SpinPair<S>> {
        self.check(ctx, a, 4)?;
        let (ja, ka) = self.build_jk(ctx, a)?;
        let (jb, kb) = self.build_jk(ctx, b)?;
        Ok((ja, ka, jb, kb))
    }
    fn build_exchange_general(&self, ctx: &Ctx, p: &Matrix<S>) -> Result<Matrix<S>> {
        self.check(ctx, p, 1)?;
        Ok(p.clone())
    }
}

#[test]
fn non_gaussian_provider_runs_every_incremental_scf_route_and_reset() {
    let ctx = Ctx::new();
    let mut p = Matrix::identity(2);
    p.set(0, 1, 0.125);
    p.set(1, 0, 0.125);
    for incremental in [false, true] {
        let provider = Constant::new(-0.5, incremental);
        let erased: &dyn TwoElectron<Value = f64> = &provider;
        for route in 0..4 {
            let mut builder = Incremental::new();
            for iteration in 0..14 {
                let density = p.axpy(-f64::from(iteration) / 1024., &p).unwrap();
                let beta = density.axpy(-0.5, &density).unwrap();
                match route {
                    0 => same(
                        &builder.build_g(&ctx, erased, &density, None).unwrap(),
                        &erased.build_g(&ctx, &density).unwrap(),
                    ),
                    1 => same(
                        &builder.build_j(&ctx, erased, &density).unwrap(),
                        &erased.build_j(&ctx, &density).unwrap(),
                    ),
                    2 => pair_same(
                        &builder.build_jk(&ctx, erased, &density, None).unwrap(),
                        &erased.build_jk(&ctx, &density).unwrap(),
                    ),
                    _ => spin_same(
                        &builder
                            .build_jk_pair(&ctx, erased, &density, &beta, None)
                            .unwrap(),
                        &erased.build_jk_pair(&ctx, &density, &beta).unwrap(),
                    ),
                }
            }
            if incremental {
                assert_eq!(builder.full_builds, 2);
                assert_eq!(builder.increments, 12);
            } else {
                assert_eq!(builder.increments, 0);
            }
            builder.reset();
            same(
                &builder.build_g(&ctx, erased, &p, None).unwrap(),
                &erased.build_g(&ctx, &p).unwrap(),
            );
        }
        if incremental {
            assert!(
                provider
                    .calls
                    .lock()
                    .unwrap()
                    .iter()
                    .any(|m| m.get(0, 0) < 0.),
                "signed differences reach the provider"
            );
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn complex_and_dual_channels_and_default_orbital_fallbacks_are_preserved() {
    let ctx = Ctx::new();
    let provider = Constant::new(Complex::real(-0.5), false);
    let op: &dyn TwoElectron<Value = Complex> = &provider;
    let mut c = Matrix::square(2);
    c.set(0, 0, Complex::real(0.5_f64.sqrt()));
    c.set(1, 0, Complex::I.scale(0.5_f64.sqrt()));
    let mut p = Matrix::square(2);
    for i in 0..2 {
        for j in 0..2 {
            p.set(i, j, (c.get(i, 0) * c.get(j, 0).conj()).scale(2.));
        }
    }
    let hint = Orbitals {
        coefficients: &c,
        occupied: 1,
        scale: 2.,
    };
    let (j, k) = op.build_jk_from_orbitals(&ctx, &p, hint).unwrap();
    assert_eq!(k.as_slice(), p.as_slice());
    assert_eq!(j.get(0, 1), Complex::ZERO);
    assert!((j.get(0, 0).re - 2.).abs() < 1e-14);
    let g = op.build_g_from_orbitals(&ctx, &p, hint).unwrap();
    assert!((g.get(0, 0).re - 1.5).abs() < 1e-14);
    assert!((g.get(0, 1).im - 0.5).abs() < 1e-14);
    let spin = op
        .build_jk_pair_from_orbitals(&ctx, &p, &p, hint, hint)
        .unwrap();
    assert_eq!(spin.1.as_slice(), p.as_slice());
    assert_eq!(spin.3.as_slice(), p.as_slice());
    let dual = Constant::new(Dual::constant(-0.5), false);
    let op: &dyn TwoElectron<Value = Dual> = &dual;
    let d = |value, derivative| Dual { value, derivative };
    let mut p = Matrix::square(2);
    p.set(0, 0, d(1., 2.));
    p.set(1, 1, d(3., -1.));
    p.set(0, 1, d(0.25, -0.3));
    p.set(1, 0, p.get(0, 1));
    let g = op.build_g(&ctx, &p).unwrap();
    assert_eq!(g.get(0, 0), d(3.5, 0.));
    assert_eq!(g.get(1, 1), d(2.5, 1.5));
    assert_eq!(g.get(0, 1), d(-0.125, 0.15));
    // General exchange must not silently symmetrize its response input.
    p.set(1, 0, d(-0.75, 0.1));
    assert_eq!(
        op.build_exchange_general(&ctx, &p).unwrap().as_slice(),
        p.as_slice()
    );
    let mut anti = Matrix::square(2);
    anti.set(0, 1, d(0.25, 0.5));
    anti.set(1, 0, d(-0.25, -0.5));
    assert_eq!(
        op.build_exchange_antisymmetric(&ctx, &anti)
            .unwrap()
            .as_slice(),
        anti.as_slice()
    );
}
