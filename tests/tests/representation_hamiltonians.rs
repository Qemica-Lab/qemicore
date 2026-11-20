//! Shared Hamiltonian projection: independent arrays, scalar models and consumers.
use qemicore_basis::BasisSet;
use qemicore_common::{QError, Result, ctx::Ctx, units::Energy};
use qemicore_corr::active::{self, ActiveHamiltonian, ActiveSpace, operators as op};
use qemicore_ints::{MdEngine, Repulsion};
use qemicore_mol::{Occupation, io::xyz};
use qemicore_ops::{fock, jordan_wigner};
use qemicore_resource::hamiltonian::lambda;
use qemicore_scf::{
    driver::{self, FockBuild, ScfSettings},
    finite_basis::{self as fb, Hamiltonian},
};
use qemicore_tensor::{
    dense::Matrix,
    mean_field::{SpinPair, TwoElectron},
};

fn near(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-9, "{a} vs {b}");
}
fn close(a: &ActiveHamiltonian, b: &ActiveHamiltonian) {
    near(a.core_energy, b.core_energy);
    assert_eq!(a.one_body.rows(), b.one_body.rows());
    assert_eq!(a.two_body.len(), b.two_body.len());
    for (&a, &b) in a.one_body.as_slice().iter().zip(b.one_body.as_slice()) {
        near(a, b);
    }
    for (&a, &b) in a.two_body.iter().zip(&b.two_body) {
        near(a, b);
    }
}
fn bits(h: &ActiveHamiltonian) -> Vec<u64> {
    h.one_body
        .as_slice()
        .iter()
        .chain(&h.two_body)
        .chain(std::iter::once(&h.core_energy))
        .map(|v| v.to_bits())
        .collect()
}
fn sector(ctx: &Ctx, h: &op::Projected, excess: usize) -> f64 {
    let a = &h.hamiltonian;
    let pauli = jordan_wigner::hamiltonian(&a.one_body, &a.two_body).unwrap();
    fock::ground_state_in_sector(ctx, &pauli, h.electrons, excess)
        .unwrap()
        .0
        + a.core_energy
        + h.energy_constant.as_hartree()
}
fn dense_fitted(f: &qemicore_ints::df::Fitted, n: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity(n.pow(4));
    for p in 0..n {
        for q in 0..n {
            for r in 0..n {
                for s in 0..n {
                    out.push(f.integral(p, q, r, s));
                }
            }
        }
    }
    out
}

#[test]
fn native_dense_direct_and_fitted_match_independent_ao_transform_and_thread_bits() {
    let ctx = Ctx::new();
    let mol = xyz::parse(
        "3\nwater\nO 0 0 0\nH 0.758 0 0.586\nH -0.758 0 0.586\n",
        0,
        1,
    )
    .unwrap();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let dense = driver::prepare(&ctx, &mol, &basis, &MdEngine, ScfSettings::default(), 5).unwrap();
    let space = ActiveSpace {
        core: vec![0, 1, 2],
        active: vec![3, 4, 5, 6],
        electrons: 4,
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
                ..Default::default()
            },
            5,
        )
        .unwrap();
        let h = Hamiltonian {
            overlap: &prep.overlap,
            core: &prep.h_core,
            interaction: &prep.eri,
            constant: Energy::hartree(prep.e_nuclear),
        };
        let scf = fb::run_rhf(&ctx, h, 5, fb::Settings::default(), None).unwrap();
        let array = match &prep.eri {
            Repulsion::Fitted(f) => dense_fitted(f, prep.nbf),
            // What the driver holds for a fitted build: the same tensor in
            // triangular pair storage.
            Repulsion::FittedPacked(f) => dense_fitted(&f.unpack(&ctx).unwrap(), prep.nbf),
            _ => dense.eri.as_dense().unwrap().to_vec(),
        };
        let expected =
            active::hamiltonian(&ctx, &prep.h_core, &array, &scf.coefficients, &space).unwrap();
        let actual = op::run(&ctx, h, &scf.coefficients, &space, op::Settings::default()).unwrap();
        close(&expected, &actual.hamiltonian);
        near(
            lambda(&expected.one_body, &expected.two_body)
                .unwrap()
                .total(),
            lambda(&actual.hamiltonian.one_body, &actual.hamiltonian.two_body)
                .unwrap()
                .total(),
        );
        let reference = op::Projected {
            hamiltonian: expected,
            ..actual.clone()
        };
        near(sector(&ctx, &actual, 0), sector(&ctx, &reference, 0));
        for threads in [1, 2, 8] {
            let got = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| {
                    op::run(&ctx, h, &scf.coefficients, &space, op::Settings::default()).unwrap()
                });
            assert_eq!(bits(&actual.hamiltonian), bits(&got.hamiltonian));
        }
        assert!(actual.budget.total().0.is_nan());
        assert_eq!(actual.budget.omitted.len(), 4);
    }
    assert_eq!(ctx.memory().used(), 0);
}

// A non-Gaussian separable interaction: (pq|rs)=sum_l W_l[p,q]W_l[r,s].
// The consumer never receives these factors; only J/K/G callbacks are exposed.
struct Separable(Vec<Matrix<f64>>);
impl TwoElectron for Separable {
    type Value = f64;
    fn build_g(&self, ctx: &Ctx, p: &Matrix<f64>) -> Result<Matrix<f64>> {
        let (j, k) = self.build_jk(ctx, p)?;
        j.axpy(-0.5, &k)
    }
    fn build_j(&self, ctx: &Ctx, p: &Matrix<f64>) -> Result<Matrix<f64>> {
        let mut j = Matrix::square(p.rows());
        for w in &self.0 {
            ctx.check_cancelled()?;
            j = j.axpy(driver::trace_product(p, w), w)?;
        }
        Ok(j)
    }
    fn build_jk(&self, ctx: &Ctx, p: &Matrix<f64>) -> Result<(Matrix<f64>, Matrix<f64>)> {
        Ok((self.build_j(ctx, p)?, self.build_exchange_general(ctx, p)?))
    }
    fn build_jk_pair(&self, ctx: &Ctx, a: &Matrix<f64>, b: &Matrix<f64>) -> Result<SpinPair<f64>> {
        let (ja, ka) = self.build_jk(ctx, a)?;
        let (jb, kb) = self.build_jk(ctx, b)?;
        Ok((ja, ka, jb, kb))
    }
    fn build_exchange_general(&self, ctx: &Ctx, p: &Matrix<f64>) -> Result<Matrix<f64>> {
        let mut k = Matrix::square(p.rows());
        for w in &self.0 {
            ctx.check_cancelled()?;
            k = k.axpy(1., &w.matmul(p)?.matmul(w)?)?;
        }
        Ok(k)
    }
}
fn diagonal(v: &[f64]) -> Matrix<f64> {
    let mut m = Matrix::square(v.len());
    for (i, &v) in v.iter().enumerate() {
        m.set(i, i, v);
    }
    m
}
fn array(factors: &Separable) -> Vec<f64> {
    let n = factors.0[0].rows();
    let mut eri = vec![0.; n.pow(4)];
    for p in 0..n {
        for q in 0..n {
            for r in 0..n {
                for s in 0..n {
                    for w in &factors.0 {
                        eri[((p * n + q) * n + r) * n + s] += w.get(p, q) * w.get(r, s);
                    }
                }
            }
        }
    }
    eri
}

#[test]
fn non_gaussian_projection_is_covariant_for_rotated_and_scaled_nonorthogonal_frames() {
    let ctx = Ctx::new();
    let base = Matrix::from_col_major(3, 3, vec![0.7, 0.1, -0.2, 0.1, 0.4, 0.15, -0.2, 0.15, 0.3])
        .unwrap();
    let mut rotation = Matrix::identity(3);
    let (s, c) = 0.37_f64.sin_cos();
    rotation.set(0, 0, c);
    rotation.set(0, 1, -s);
    rotation.set(1, 0, s);
    rotation.set(1, 1, c);
    let space = ActiveSpace {
        core: vec![0],
        active: vec![1, 2],
        electrons: 1,
    };
    let mut reference = None;
    for scale in [[1., 1., 1.], [2., 0.5, 1.5]] {
        let d = diagonal(&scale);
        let overlap = d.matmul(&d).unwrap();
        let core = d
            .matmul(&diagonal(&[-1., 0.3, 1.5]))
            .unwrap()
            .matmul(&d)
            .unwrap();
        let interaction = Separable(vec![
            d.matmul(&base).unwrap().matmul(&d).unwrap(),
            overlap.clone(),
        ]);
        let coefficients = diagonal(&scale.map(|v| 1. / v)).matmul(&rotation).unwrap();
        let h = Hamiltonian {
            overlap: &overlap,
            core: &core,
            interaction: &interaction,
            constant: Energy::hartree(0.3),
        };
        let got = op::run(&ctx, h, &coefficients, &space, op::Settings::default()).unwrap();
        let expected =
            active::hamiltonian(&ctx, &core, &array(&interaction), &coefficients, &space).unwrap();
        close(&got.hamiltonian, &expected);
        if let Some(previous) = &reference {
            close(&got.hamiltonian, previous);
        }
        reference = Some(got.hamiltonian);
    }
}

#[test]
fn standalone_scf_to_active_hamiltonian_preserves_sector_energy_constants_and_resource_norm() {
    let ctx = Ctx::new();
    let overlap = Matrix::identity(3);
    let core = diagonal(&[-1., 0.25, 1.5]);
    let interaction = Separable(vec![overlap.clone()]);
    let h = Hamiltonian {
        overlap: &overlap,
        core: &core,
        interaction: &interaction,
        constant: Energy::hartree(0.3),
    };
    let scf = fb::run_rohf(
        &ctx,
        h,
        Occupation { alpha: 2, beta: 1 },
        fb::Settings::default(),
        qemicore_scf::rohf::Convention::Roothaan,
        None,
    )
    .unwrap();
    let space = ActiveSpace {
        core: vec![0],
        active: vec![1, 2],
        electrons: 1,
    };
    let got = op::run(&ctx, h, &scf.coefficients, &space, op::Settings::default()).unwrap();
    near(got.hamiltonian.core_energy, -1.);
    near(got.hamiltonian.one_body.get(0, 0), 2.25);
    near(got.hamiltonian.one_body.get(1, 1), 3.5);
    near(sector(&ctx, &got, 1), 1.55);
    near(sector(&ctx, &got, 1), scf.energy_total);
    near(
        lambda(&got.hamiltonian.one_body, &got.hamiltonian.two_body)
            .unwrap()
            .total(),
        19.5,
    );
    let full = ActiveSpace {
        core: vec![],
        active: vec![0, 1, 2],
        electrons: 3,
    };
    let full = op::run(&ctx, h, &scf.coefficients, &full, op::Settings::default()).unwrap();
    near(sector(&ctx, &full, 1), sector(&ctx, &got, 1));
    let empty = ActiveSpace {
        core: vec![0],
        active: vec![],
        electrons: 0,
    };
    let empty = op::run(&ctx, h, &scf.coefficients, &empty, op::Settings::default()).unwrap();
    assert!(empty.hamiltonian.two_body.is_empty());
    assert_eq!(empty.hamiltonian.one_body.rows(), 0);
    near(
        empty.hamiltonian.core_energy + empty.energy_constant.as_hartree(),
        -0.7,
    );
}

#[test]
fn retained_frames_work_and_invalid_spaces_metrics_and_values_are_refused() {
    let ctx = Ctx::new();
    let overlap = diagonal(&[1., 1., 0.]);
    let core = diagonal(&[-1., 0.25, 0.]);
    let interaction = Separable(vec![overlap.clone()]);
    let c = Matrix::from_col_major(3, 2, vec![1., 0., 0., 0., 1., 0.]).unwrap();
    let h = Hamiltonian {
        overlap: &overlap,
        core: &core,
        interaction: &interaction,
        constant: Energy::hartree(0.),
    };
    let space = ActiveSpace {
        core: vec![],
        active: vec![0, 1],
        electrons: 1,
    };
    assert!(op::run(&ctx, h, &c, &space, op::Settings::default()).is_ok());
    for bad in [
        ActiveSpace {
            core: vec![0],
            ..space.clone()
        },
        ActiveSpace {
            active: vec![1, 0],
            ..space.clone()
        },
        ActiveSpace {
            active: vec![0, 0],
            ..space.clone()
        },
        ActiveSpace {
            active: vec![0, 2],
            ..space.clone()
        },
        ActiveSpace {
            electrons: 5,
            ..space.clone()
        },
    ] {
        assert!(op::run(&ctx, h, &c, &bad, op::Settings::default()).is_err());
    }
    for bad in [
        diagonal(&[1., 1., -1.]),
        diagonal(&[1., f64::NAN, 0.]),
        Matrix::zeros(3, 2),
    ] {
        assert!(
            op::run(
                &ctx,
                Hamiltonian { overlap: &bad, ..h },
                &c,
                &space,
                op::Settings::default()
            )
            .is_err()
        );
    }
    let mut bad = c.clone();
    bad.set(0, 0, 2.);
    assert!(op::run(&ctx, h, &bad, &space, op::Settings::default()).is_err());
    let mut asymmetric = core.clone();
    asymmetric.set(0, 1, 1.);
    assert!(
        op::run(
            &ctx,
            Hamiltonian {
                core: &asymmetric,
                ..h
            },
            &c,
            &space,
            op::Settings::default()
        )
        .is_err()
    );
    assert!(
        op::run(
            &ctx,
            Hamiltonian {
                constant: Energy::hartree(f64::INFINITY),
                ..h
            },
            &c,
            &space,
            op::Settings::default()
        )
        .is_err()
    );
    assert_eq!(ctx.memory().used(), 0);
}

// Malformed providers must be rejected at the consumer boundary as well.
struct Fault(u8);
impl TwoElectron for Fault {
    type Value = f64;
    fn build_g(&self, ctx: &Ctx, p: &Matrix<f64>) -> Result<Matrix<f64>> {
        self.build_j(ctx, p)
    }
    fn build_j(&self, ctx: &Ctx, p: &Matrix<f64>) -> Result<Matrix<f64>> {
        let n = p.rows();
        let mut out = Matrix::square(n);
        match self.0 {
            0 => return Ok(Matrix::zeros(n, n + 1)),
            1 => out.set(0, 0, f64::NAN),
            2 => out.set(0, 1, 1.),
            3 => {
                ctx.cancel_token().cancel();
                ctx.check_cancelled()?;
            }
            4 => {
                return Err(QError::Unsupported {
                    what: "injected provider failure".into(),
                    hint: None,
                });
            }
            6 => ctx.memory().check(2 << 20)?,
            // Symmetric outputs but a nonreciprocal bilinear interaction.
            _ => out.set(0, 0, p.get(1, 1)),
        }
        Ok(out)
    }
    fn build_jk(&self, ctx: &Ctx, p: &Matrix<f64>) -> Result<(Matrix<f64>, Matrix<f64>)> {
        Ok((self.build_j(ctx, p)?, self.build_j(ctx, p)?))
    }
    fn build_jk_pair(&self, ctx: &Ctx, a: &Matrix<f64>, b: &Matrix<f64>) -> Result<SpinPair<f64>> {
        let (ja, ka) = self.build_jk(ctx, a)?;
        let (jb, kb) = self.build_jk(ctx, b)?;
        Ok((ja, ka, jb, kb))
    }
    fn build_exchange_general(&self, ctx: &Ctx, p: &Matrix<f64>) -> Result<Matrix<f64>> {
        self.build_j(ctx, p)
    }
}

#[test]
fn malformed_provider_outputs_reciprocity_and_nested_failures_never_return_partial_hamiltonians() {
    let s = Matrix::identity(3);
    for fault in 0..6 {
        let ctx = Ctx::new();
        let provider = Fault(fault);
        let h = Hamiltonian {
            overlap: &s,
            core: &s,
            interaction: &provider,
            constant: Energy::hartree(0.),
        };
        let space = ActiveSpace {
            core: vec![],
            active: vec![0, 1, 2],
            electrons: 2,
        };
        let error = op::run(&ctx, h, &s, &space, op::Settings::default()).unwrap_err();
        if fault == 3 {
            assert!(matches!(error, QError::Cancelled { .. }));
            assert!(ctx.cancel_token().is_cancelled());
        }
        if fault == 4 {
            assert!(matches!(error, QError::Unsupported { .. }));
        }
        assert_eq!(ctx.memory().used(), 0);
        if fault < 5 {
            let ctx = Ctx::new();
            let core_space = ActiveSpace {
                core: vec![0],
                active: vec![1, 2],
                electrons: 1,
            };
            assert!(op::run(&ctx, h, &s, &core_space, op::Settings::default()).is_err());
            assert_eq!(ctx.memory().used(), 0);
        }
    }
}

#[test]
fn exact_workspace_one_byte_short_overflows_and_cancellation_are_explicit() {
    let s = Matrix::identity(3);
    let interaction = Separable(vec![s.clone()]);
    let h = Hamiltonian {
        overlap: &s,
        core: &s,
        interaction: &interaction,
        constant: Energy::hartree(0.),
    };
    let space = ActiveSpace {
        core: vec![0],
        active: vec![1, 2],
        electrons: 2,
    };
    let settings = op::Settings::default();
    let bytes = op::workspace_bytes(3, 2, settings).unwrap();
    let exact = Ctx::new().with_memory_limit(bytes);
    assert!(op::run(&exact, h, &s, &space, settings).is_ok());
    assert_eq!(exact.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert_eq!(
        op::run(&short, h, &s, &space, settings).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);
    exact.cancel_token().cancel();
    assert!(matches!(
        op::run(&exact, h, &s, &space, settings),
        Err(QError::Cancelled { .. })
    ));
    assert!(op::workspace_bytes(0, 0, settings).is_err());
    assert!(op::workspace_bytes(2, 3, settings).is_err());
    assert!(op::workspace_bytes(usize::MAX, usize::MAX, settings).is_err());
    assert!(op::workspace_bytes(100_000, 100_000, settings).is_err());
    // Small active output must not admit a full input n^4 tensor.
    assert!(op::workspace_bytes(100, 2, settings).unwrap() <= 4 << 20);
    assert!(
        op::workspace_bytes(
            3,
            2,
            op::Settings {
                provider_workspace_bytes: u64::MAX
            }
        )
        .is_err()
    );
}

#[test]
fn provider_workspace_cannot_consume_the_projection_region() {
    let s = Matrix::identity(3);
    let provider = Fault(6);
    let h = Hamiltonian {
        overlap: &s,
        core: &s,
        interaction: &provider,
        constant: Energy::hartree(0.),
    };
    let space = ActiveSpace {
        core: vec![0],
        active: vec![1, 2],
        electrons: 1,
    };
    let settings = op::Settings::default();
    let bytes = op::workspace_bytes(3, 2, settings).unwrap();
    assert_eq!(bytes, 2 << 20);
    let ctx = Ctx::new().with_memory_limit(bytes);
    assert_eq!(
        op::run(&ctx, h, &s, &space, settings).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(ctx.memory().used(), 0);
    let extra = op::Settings {
        provider_workspace_bytes: 1 << 20,
    };
    let ctx = Ctx::new().with_memory_limit(op::workspace_bytes(3, 2, extra).unwrap());
    assert!(op::run(&ctx, h, &s, &space, extra).is_ok());
    assert_eq!(ctx.memory().used(), 0);
}
