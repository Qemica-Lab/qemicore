//! Real-reference Newton/stability consumers without Gaussian ERI storage.
use qemicore_basis::BasisSet;
use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_ints::{MdEngine, Repulsion};
use qemicore_mol::io::xyz;
use qemicore_scf::{
    driver::{self, FockBuild, ScfSettings},
    soscf::{self, Rotation, SecondOrder},
    stability,
};
use qemicore_tensor::{
    dense::Matrix,
    mean_field::{SpinPair, TwoElectron},
};

// Independent old dispatch: call the native inherent builders, not the adapter.
struct Legacy<'a>(&'a Repulsion);
impl TwoElectron for Legacy<'_> {
    type Value = f64;
    fn build_g(&self, ctx: &Ctx, p: &Matrix<f64>) -> Result<Matrix<f64>> {
        self.0.build_g(ctx, p)
    }
    fn build_j(&self, ctx: &Ctx, p: &Matrix<f64>) -> Result<Matrix<f64>> {
        self.0.build_j(ctx, p)
    }
    fn build_jk(&self, ctx: &Ctx, p: &Matrix<f64>) -> Result<(Matrix<f64>, Matrix<f64>)> {
        self.0.build_jk(ctx, p)
    }
    fn build_jk_pair(&self, ctx: &Ctx, a: &Matrix<f64>, b: &Matrix<f64>) -> Result<SpinPair<f64>> {
        self.0.build_jk_pair(ctx, a, b)
    }
    fn build_exchange_general(&self, ctx: &Ctx, p: &Matrix<f64>) -> Result<Matrix<f64>> {
        self.0.build_exchange_general(ctx, p)
    }
    fn build_exchange_antisymmetric(&self, ctx: &Ctx, p: &Matrix<f64>) -> Result<Matrix<f64>> {
        self.0.build_exchange_antisymmetric(ctx, p)
    }
}

fn problems<'a>(
    ctx: &'a Ctx,
    f: [&Matrix<f64>; 2],
    c: &Matrix<f64>,
    eri: &'a dyn TwoElectron<Value = f64>,
) -> Result<Vec<Box<dyn SecondOrder + 'a>>> {
    Ok(vec![
        Box::new(soscf::Rhf::new(ctx, f[0], c, 1, eri)?),
        Box::new(soscf::RhfComplex::new(ctx, f[0], c, 1, eri)?),
        Box::new(soscf::RhfTriplet::new(ctx, f[0], c, 1, eri)?),
        Box::new(soscf::RhfTripletComplex::new(ctx, f[0], c, 1, eri)?),
        Box::new(soscf::Uhf::new(ctx, f, [c, c], [2, 1], eri)?),
        Box::new(soscf::UhfComplex::new(ctx, f, [c, c], [2, 1], eri)?),
        Box::new(soscf::Rohf::new(ctx, f, c, [2, 1], eri)?),
        Box::new(soscf::RohfComplex::new(ctx, f, c, [2, 1], eri)?),
        Box::new(soscf::SpinFlip::new(ctx, f, [c, c], [2, 1], eri)?),
        Box::new(soscf::Rhf::with_exact_exchange(ctx, f[0], c, 1, eri, 0.25)?),
        Box::new(soscf::Uhf::with_exact_exchange(
            ctx,
            f,
            [c, c],
            [2, 1],
            eri,
            0.25,
        )?),
    ])
}

fn bits(r: &Rotation) -> Vec<u64> {
    r.iter()
        .flat_map(|m| m.as_slice().iter().map(|x| x.to_bits()))
        .collect()
}

fn direction(problem: &dyn SecondOrder) -> Rotation {
    problem
        .preconditioner()
        .iter()
        .map(|m| {
            let mut out = Matrix::zeros(m.rows(), m.cols());
            for i in 0..m.rows() {
                for j in 0..m.cols() {
                    out.set(i, j, 0.1 * ((i + 3 * j + 1) as f64).sin());
                }
            }
            out
        })
        .collect()
}

#[test]
fn all_native_hessians_preserve_dense_direct_and_fitted_arithmetic() {
    let ctx = Ctx::new();
    let mol = xyz::parse(
        "3\nwater\nO 0 0 0\nH 0.758 0 0.586\nH -0.758 0 0.586\n",
        0,
        1,
    )
    .unwrap();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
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
        // A metric-orthonormal, nonstationary frame also exercises gradients.
        let legacy = Legacy(&prep.eri);
        let f = [&prep.h_core, &prep.h_core];
        let old = problems(&ctx, f, &prep.x, &legacy).unwrap();
        let shared = problems(&ctx, f, &prep.x, &prep.eri).unwrap();
        for (index, (old, shared)) in old.iter().zip(&shared).enumerate() {
            let kappa = direction(old.as_ref());
            assert_eq!(
                bits(&old.gradient().unwrap()),
                bits(&shared.gradient().unwrap())
            );
            assert_eq!(bits(&old.preconditioner()), bits(&shared.preconditioner()));
            let reference = bits(&old.hessian_vector(&kappa).unwrap());
            for threads in [1, 2, 8] {
                // Construct inside the pool; SecondOrder need not be Send.
                let got = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap()
                    .install(|| {
                        let all = problems(&ctx, f, &prep.x, &prep.eri).unwrap();
                        bits(&all[index].hessian_vector(&kappa).unwrap())
                    });
                assert_eq!(reference, got);
            }
            assert_eq!(reference, bits(&shared.hessian_vector(&kappa).unwrap()));
        }
    }
}

// Constant interaction (pq|rs)=delta_pq delta_rs: J(P)=Tr(P)I, K(P)=P.
// On an idempotent determinant its energy is N(N-1)/2, independent of
// orbital rotations. This is an algebraic model, not a Coulomb implementation.
struct Constant;
impl TwoElectron for Constant {
    type Value = f64;
    fn build_g(&self, ctx: &Ctx, p: &Matrix<f64>) -> Result<Matrix<f64>> {
        self.build_j(ctx, p)?.axpy(-0.5, p)
    }
    fn build_j(&self, ctx: &Ctx, p: &Matrix<f64>) -> Result<Matrix<f64>> {
        ctx.check_cancelled()?;
        let mut j = Matrix::zeros(p.rows(), p.cols());
        let trace: f64 = (0..p.rows()).map(|i| p.get(i, i)).sum();
        for i in 0..p.rows() {
            j.set(i, i, trace);
        }
        Ok(j)
    }
    fn build_jk(&self, ctx: &Ctx, p: &Matrix<f64>) -> Result<(Matrix<f64>, Matrix<f64>)> {
        Ok((self.build_j(ctx, p)?, p.clone()))
    }
    fn build_jk_pair(&self, ctx: &Ctx, a: &Matrix<f64>, b: &Matrix<f64>) -> Result<SpinPair<f64>> {
        Ok((
            self.build_j(ctx, a)?,
            a.clone(),
            self.build_j(ctx, b)?,
            b.clone(),
        ))
    }
    fn build_exchange_general(&self, ctx: &Ctx, p: &Matrix<f64>) -> Result<Matrix<f64>> {
        ctx.check_cancelled()?;
        Ok(p.clone())
    }
}

fn diagonal(values: &[f64]) -> Matrix<f64> {
    let mut m = Matrix::zeros(values.len(), values.len());
    for (i, &v) in values.iter().enumerate() {
        m.set(i, i, v);
    }
    m
}

#[test]
fn non_gaussian_newton_steps_descend_and_bound_negative_curvature() {
    let ctx = Ctx::new();
    let h = diagonal(&[-1., 1.]);
    let eri = Constant;
    for angle in [0.2_f64, 1.4] {
        let (s, c) = angle.sin_cos();
        let mut frame = Matrix::zeros(2, 2);
        frame.set(0, 0, c);
        frame.set(1, 0, s);
        frame.set(0, 1, -s);
        frame.set(1, 1, c);
        let p = driver::density_from_coefficients(&frame, 1, 2, 2.);
        let f = h.axpy(1., &eri.build_g(&ctx, &p).unwrap()).unwrap();
        let problem = soscf::Rhf::new(&ctx, &f, &frame, 1, &eri).unwrap();
        let step = soscf::newton_step(&ctx, &problem, 0.1, 20).unwrap();
        assert!(step.predicted_decrease > 0.);
        let norm2: f64 = step.kappa[0].as_slice().iter().map(|x| x * x).sum();
        assert!(norm2 <= 0.01 + 1e-14);
        if angle > 1. {
            assert!(step.at_boundary);
        }
        let next = soscf::rotate(&frame, &step.kappa[0], 1).unwrap();
        let energy = |c: &Matrix<f64>| 2. * (-c.get(0, 0).powi(2) + c.get(1, 0).powi(2)) + 1.;
        assert!(energy(&next) < energy(&frame));
    }
}

#[test]
fn provider_failures_propagate_from_all_hessian_channels() {
    let ctx = Ctx::new();
    let c = diagonal(&[1., 1., 1.]);
    // Malformed storage is the provider's concern, not a constructor's need
    // to introspect Gaussian ERIs through the shared interface.
    let eri = Repulsion::Dense(vec![0.; 2]);
    for p in problems(&ctx, [&c, &c], &c, &eri).unwrap() {
        assert!(matches!(
            p.hessian_vector(&direction(p.as_ref())),
            Err(QError::InvalidInput { .. })
        ));
    }
}

fn check_gaps(problem: &dyn SecondOrder, gaps: &[&[f64]]) {
    let kappa = direction(problem);
    let hv = problem.hessian_vector(&kappa).unwrap();
    assert_eq!(hv.len(), gaps.len());
    for ((h, k), g) in hv.iter().zip(&kappa).zip(gaps) {
        assert_eq!(h.as_slice().len(), g.len());
        for ((actual, k), gap) in h.as_slice().iter().zip(k.as_slice()).zip(*g) {
            assert!((actual - gap * k).abs() < 1e-12, "{actual} vs {}", gap * k);
        }
    }
    assert!(
        problem
            .gradient()
            .unwrap()
            .iter()
            .all(|g| g.max_abs() == 0.)
    );
}

#[test]
fn non_gaussian_hessians_match_independent_one_body_curvatures() {
    let ctx = Ctx::new();
    let c = diagonal(&[1., 1., 1.]);
    // h = diag(-1, 0.25, 1.5). Closed-shell F=h+2I-P/2.
    let f = diagonal(&[0., 2.25, 3.5]);
    let eri = Constant;
    let r = soscf::Rhf::new(&ctx, &f, &c, 1, &eri).unwrap();
    check_gaps(&r, &[&[5., 10.]]);
    check_gaps(
        &soscf::RhfComplex::new(&ctx, &f, &c, 1, &eri).unwrap(),
        &[&[5., 10.]],
    );
    check_gaps(
        &soscf::RhfTriplet::new(&ctx, &f, &c, 1, &eri).unwrap(),
        &[&[2.5, 5.]],
    );
    check_gaps(
        &soscf::RhfTripletComplex::new(&ctx, &f, &c, 1, &eri).unwrap(),
        &[&[2.5, 5.]],
    );
    // Three electrons: F_sigma=h+3I-P_sigma, occupations [2,1].
    let a = diagonal(&[1., 2.25, 4.5]);
    let b = diagonal(&[1., 3.25, 4.5]);
    let fs = [&a, &b];
    check_gaps(
        &soscf::Uhf::new(&ctx, fs, [&c, &c], [2, 1], &eri).unwrap(),
        &[&[5., 2.5], &[2.5, 5.]],
    );
    check_gaps(
        &soscf::UhfComplex::new(&ctx, fs, [&c, &c], [2, 1], &eri).unwrap(),
        &[&[5., 2.5], &[2.5, 5.]],
    );
    check_gaps(
        &soscf::Rohf::new(&ctx, fs, &c, [2, 1], &eri).unwrap(),
        &[&[2.5], &[10.], &[2.5]],
    );
    check_gaps(
        &soscf::RohfComplex::new(&ctx, fs, &c, [2, 1], &eri).unwrap(),
        &[&[2.5], &[10.], &[2.5]],
    );
    check_gaps(
        &soscf::SpinFlip::new(&ctx, fs, [&c, &c], [2, 1], &eri).unwrap(),
        &[&[2.5, 5., 0., 2.5], &[5.]],
    );
    let mode = stability::lowest_mode(&ctx, &r, 20, 1e-10).unwrap();
    assert!(mode.converged);
    assert!((mode.eigenvalue - 5.).abs() < 1e-10);
    // Occupy the highest one-body level: exact negative curvature -10.
    let mut excited = c.clone();
    for i in 0..3 {
        excited.set(i, 0, c.get(i, 2));
        excited.set(i, 2, c.get(i, 0));
    }
    let f = diagonal(&[1., 2.25, 2.5]);
    let r = soscf::Rhf::new(&ctx, &f, &excited, 1, &eri).unwrap();
    let mode = stability::lowest_mode(&ctx, &r, 20, 1e-10).unwrap();
    assert!(mode.converged && mode.is_unstable(1e-8));
    assert!((mode.eigenvalue + 10.).abs() < 1e-10);
}

#[test]
fn malformed_references_are_refused_before_orbital_splitting() {
    let ctx = Ctx::new();
    let c = diagonal(&[1., 1., 1.]);
    let eri = Constant;
    for (f, frame, occ) in [
        (Matrix::zeros(3, 2), c.clone(), 1),
        (c.clone(), Matrix::zeros(2, 3), 1),
        (c.clone(), Matrix::zeros(3, 4), 1),
        (c.clone(), Matrix::zeros(3, 0), 0),
        (c.clone(), c.clone(), 4),
        (diagonal(&[1., f64::NAN, 1.]), c.clone(), 1),
        (c.clone(), diagonal(&[1., f64::INFINITY, 1.]), 1),
    ] {
        assert!(matches!(
            soscf::Rhf::new(&ctx, &f, &frame, occ, &eri),
            Err(QError::InvalidInput { .. })
        ));
    }
    let mut asymmetric = c.clone();
    asymmetric.set(0, 1, 0.2);
    assert!(soscf::Rhf::new(&ctx, &asymmetric, &c, 1, &eri).is_err());
    assert!(soscf::Rhf::with_exact_exchange(&ctx, &c, &c, 1, &eri, f64::NAN).is_err());
    assert!(
        soscf::Uhf::with_exact_exchange(&ctx, [&c, &c], [&c, &c], [2, 1], &eri, f64::INFINITY)
            .is_err()
    );
    assert!(soscf::Uhf::new(&ctx, [&c, &c], [&c, &c], [2, 4], &eri).is_err());
    assert!(soscf::Rohf::new(&ctx, [&c, &c], &c, [1, 2], &eri).is_err());
    assert!(soscf::RohfComplex::new(&ctx, [&c, &c], &c, [1, 2], &eri).is_err());
    // Empty/full spin channels are legitimate, and projected frames are allowed.
    let empty = soscf::Uhf::new(&ctx, [&c, &c], [&c, &c], [3, 0], &eri).unwrap();
    assert!(empty.hessian_vector(&empty.preconditioner()).is_ok());
    assert!(soscf::Rhf::new(&ctx, &c, &Matrix::zeros(3, 2), 1, &eri).is_ok());
}

#[test]
fn constructor_admission_and_cancellation_cover_every_channel() {
    let c = diagonal(&[1., 1., 1.]);
    let eri = Constant;
    // Eight square f64 matrices per spin is construction admission only.
    let bytes = 8 * 3 * 3 * 8;
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert!(matches!(
        soscf::Rhf::new(&short, &c, &c, 1, &eri),
        Err(QError::MemoryExceeded { .. })
    ));
    let exact = Ctx::new().with_memory_limit(bytes);
    assert!(soscf::Rhf::new(&exact, &c, &c, 1, &eri).is_ok());
    let short = Ctx::new().with_memory_limit(2 * bytes - 1);
    assert!(soscf::Uhf::new(&short, [&c, &c], [&c, &c], [2, 1], &eri).is_err());
    let ctx = Ctx::new().with_memory_limit(2 * bytes);
    let all = problems(&ctx, [&c, &c], &c, &eri).unwrap();
    ctx.cancel_token().cancel();
    for p in &all {
        assert!(p.hessian_vector(&direction(p.as_ref())).is_err());
    }
    assert!(problems(&ctx, [&c, &c], &c, &eri).is_err());
    assert_eq!(ctx.memory().used(), 0);
}
