//! Complete shared SCF loops: native bit preservation and independent models.
use qemicore_basis::BasisSet;
use qemicore_common::{
    QError, Result, ctx::Ctx, schema::error_term::ConfidenceBasis, units::Energy,
};
use qemicore_ints::{MdEngine, Repulsion};
use qemicore_mol::{Occupation, io::xyz};
use qemicore_scf::{
    driver::{self, FockBuild, ScfSettings},
    finite_basis::{self as fb, Hamiltonian, Settings},
    guess::InitialGuess,
    rhf, rohf,
    soscf::{self, SecondOrderMode},
    uhf,
};
use qemicore_tensor::{
    dense::Matrix,
    mean_field::{SpinPair, TwoElectron},
};

fn bits(m: &Matrix<f64>) -> Vec<u64> {
    m.as_slice().iter().map(|v| v.to_bits()).collect()
}
fn values_bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|v| v.to_bits()).collect()
}
fn same(a: &Matrix<f64>, b: &Matrix<f64>) {
    assert_eq!(bits(a), bits(b));
}
fn near(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-9, "{a} vs {b}");
}
fn settings() -> Settings {
    Settings {
        convergence: 1e-10,
        max_iterations: 200,
        ..Default::default()
    }
}
fn native(s: Settings, fock: FockBuild) -> ScfSettings {
    ScfSettings {
        convergence: s.convergence,
        max_iterations: s.max_iterations,
        linear_dependency_threshold: s.linear_dependency_threshold,
        diis_space: s.diis_space,
        level_shift: s.level_shift.as_hartree(),
        second_order: s.second_order,
        stability: s.stability,
        guess: InitialGuess::Core,
        keep_integrals: true,
        fock,
        ..Default::default()
    }
}
fn ham(prep: &driver::Prepared) -> Hamiltonian<'_> {
    Hamiltonian {
        overlap: &prep.overlap,
        core: &prep.h_core,
        interaction: &prep.eri,
        constant: Energy::hartree(prep.e_nuclear),
    }
}

#[test]
fn contributed_finite_basis_matches_native_lda_gga_and_hybrid_spin_consumers() {
    use qemicore_dft::{
        contribution::XcContribution,
        functional::{
            Functional,
            lda::Svwn,
            pbe::{Pbe, Pbe0},
        },
        grid::GridSettings,
    };
    use qemicore_scf::finite_basis::contributed as c;
    for open in [false, true] {
        let ctx = Ctx::new();
        let mol = xyz::parse(
            "2\nHeH\nHe 0 0 0\nH 0 0 1.4\n",
            i32::from(!open),
            if open { 2 } else { 1 },
        )
        .unwrap();
        let basis = BasisSet::build("STO-3G", &mol).unwrap();
        let occupation = mol.occupation().unwrap();
        for functional in [0, 1, 2] {
            let f: Box<dyn Functional> = match functional {
                0 => Box::new(Svwn),
                1 => Box::new(Pbe),
                _ => Box::new(Pbe0),
            };
            let xc = XcContribution::new(&ctx, &mol, &basis, f, GridSettings::coarse()).unwrap();
            let mut controls = c::Settings {
                contribution_workspace_bytes: 16 << 20,
                ..Default::default()
            };
            controls.scf.convergence = 1e-10;
            controls.scf.max_iterations = 200;
            for fock in [
                FockBuild::Dense,
                FockBuild::Direct,
                FockBuild::DensityFitted {
                    auxiliary: driver::DEFAULT_AUXILIARY,
                },
            ] {
                let settings = native(controls.scf, fock);
                let prep =
                    driver::prepare(&ctx, &mol, &basis, &MdEngine, settings, occupation.alpha)
                        .unwrap();
                if open {
                    let expected =
                        uhf::run_with(&ctx, &mol, &basis, &MdEngine, settings, Some(&xc)).unwrap();
                    let actual =
                        c::run_uhf(&ctx, ham(&prep), occupation, controls, None, &xc).unwrap();
                    assert_eq!(
                        actual.scf.energy_total.to_bits(),
                        expected.energy_total.to_bits()
                    );
                    assert_eq!(actual.scf.s_squared.to_bits(), expected.s_squared.to_bits());
                    for (a, b) in [
                        (&actual.scf.alpha, &expected.alpha),
                        (&actual.scf.beta, &expected.beta),
                    ] {
                        same(&a.density, &b.density);
                        same(&a.coefficients, &b.coefficients);
                        assert_eq!(
                            values_bits(&a.orbital_energies),
                            values_bits(&b.orbital_energies)
                        );
                    }
                } else {
                    let expected =
                        rhf::run_with(&ctx, &mol, &basis, &MdEngine, settings, Some(&xc)).unwrap();
                    let actual =
                        c::run_rhf(&ctx, ham(&prep), occupation.alpha, controls, None, &xc)
                            .unwrap();
                    assert_eq!(
                        actual.scf.energy_total.to_bits(),
                        expected.energy_total.to_bits()
                    );
                    same(&actual.scf.density, &expected.density);
                    same(&actual.scf.coefficients, &expected.coefficients);
                    assert_eq!(
                        values_bits(&actual.scf.orbital_energies),
                        values_bits(&expected.orbital_energies)
                    );
                }
                assert_eq!(ctx.memory().used(), 0);
            }
        }
    }
}

#[test]
fn native_rhf_dense_direct_and_fitted_keep_bits_and_native_export_ownership() {
    let ctx = Ctx::new();
    let mol = xyz::parse(
        "3\nwater\nO 0 0 0\nH 0.758 0 0.586\nH -0.758 0 0.586\n",
        0,
        1,
    )
    .unwrap();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let occupied = mol.n_occupied_closed_shell().unwrap();
    for fock in [
        FockBuild::Dense,
        FockBuild::Direct,
        FockBuild::DensityFitted {
            auxiliary: driver::DEFAULT_AUXILIARY,
        },
    ] {
        let s = settings();
        let prep =
            driver::prepare(&ctx, &mol, &basis, &MdEngine, native(s, fock), occupied).unwrap();
        let expected = rhf::run(&ctx, &mol, &basis, &MdEngine, native(s, fock)).unwrap();
        let actual = fb::run_rhf(&ctx, ham(&prep), occupied, s, None).unwrap();
        assert_eq!(
            expected.energy_total.to_bits(),
            actual.energy_total.to_bits()
        );
        assert_eq!(expected.iterations, actual.iterations);
        assert_eq!(expected.residual.to_bits(), actual.residual.to_bits());
        same(&expected.density, &actual.density);
        same(&expected.coefficients, &actual.coefficients);
        assert_eq!(
            values_bits(&expected.orbital_energies),
            values_bits(&actual.orbital_energies)
        );
        assert_eq!(
            expected.stability.unwrap().internal.to_bits(),
            actual.stability.unwrap().internal.to_bits()
        );
        assert_eq!(
            expected.energy_nuclear.to_bits(),
            actual.energy_constant.to_bits()
        );
        if let Some(values) = prep.eri.as_dense() {
            assert_eq!(&**expected.eri.as_ref().unwrap(), values);
        } else {
            assert!(expected.eri.is_none());
        }
        assert_eq!(actual.budget.omitted.len(), 3);
        assert!(
            actual
                .budget
                .terms
                .iter()
                .all(|t| t.basis == ConfidenceBasis::Heuristic)
        );
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn native_open_shell_loops_and_both_rohf_conventions_keep_bits() {
    let ctx = Ctx::new();
    let mol = xyz::parse(
        "3\nwater cation\nO 0 0 0\nH 0.758 0 0.586\nH -0.758 0 0.586\n",
        1,
        2,
    )
    .unwrap();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let occupation = Occupation { alpha: 5, beta: 4 };
    for fock in [
        FockBuild::Dense,
        FockBuild::Direct,
        FockBuild::DensityFitted {
            auxiliary: driver::DEFAULT_AUXILIARY,
        },
    ] {
        let s = settings();
        let prep = driver::prepare(
            &ctx,
            &mol,
            &basis,
            &MdEngine,
            native(s, fock),
            occupation.alpha,
        )
        .unwrap();
        let expected = uhf::run(&ctx, &mol, &basis, &MdEngine, native(s, fock)).unwrap();
        let actual = fb::run_uhf(&ctx, ham(&prep), occupation, s, None).unwrap();
        assert_eq!(
            expected.energy_total.to_bits(),
            actual.energy_total.to_bits()
        );
        assert_eq!(expected.iterations, actual.iterations);
        assert_eq!(expected.s_squared.to_bits(), actual.s_squared.to_bits());
        same(&expected.alpha.density, &actual.alpha.density);
        same(&expected.beta.density, &actual.beta.density);
        same(&expected.alpha.coefficients, &actual.alpha.coefficients);
        same(&expected.beta.coefficients, &actual.beta.coefficients);
        for convention in [rohf::Convention::Roothaan, rohf::Convention::Davidson] {
            let expected =
                rohf::run_with(&ctx, &mol, &basis, &MdEngine, native(s, fock), convention).unwrap();
            let actual = fb::run_rohf(&ctx, ham(&prep), occupation, s, convention, None).unwrap();
            assert_eq!(
                expected.energy_total.to_bits(),
                actual.energy_total.to_bits()
            );
            assert_eq!(expected.iterations, actual.iterations);
            same(&expected.density_alpha, &actual.density_alpha);
            same(&expected.density_beta, &actual.density_beta);
            same(&expected.coefficients, &actual.coefficients);
            assert_eq!(
                values_bits(&expected.orbital_energies),
                values_bits(&actual.orbital_energies)
            );
        }
    }
}

/// **A fitted SCF holds the triangular tensor and is the square route to the
/// bit.** The driver's fitted preparation is `Repulsion::FittedPacked`, half
/// the square tensor's doubles; the native RHF, UHF, RKS and UKS runs over it
/// (stability analysis included for Hartree-Fock, which contracts the general
/// exchange) are bitwise the shared loops over the same fit unpacked into the
/// square `Repulsion::Fitted`, energies, iteration counts and orbitals.
#[test]
#[allow(clippy::too_many_lines)]
fn the_fitted_scf_holds_triangular_storage_and_is_the_square_route_to_the_bit() {
    use qemicore_dft::{
        contribution::XcContribution,
        functional::{Functional, pbe::Pbe, pbe::Pbe0},
        grid::GridSettings,
    };
    use qemicore_scf::finite_basis::contributed as c;
    let fock = FockBuild::DensityFitted {
        auxiliary: driver::DEFAULT_AUXILIARY,
    };
    for open in [false, true] {
        let ctx = Ctx::new();
        let mol = xyz::parse(
            "3\nwater\nO 0 0 0\nH 0.758 0 0.586\nH -0.758 0 0.586\n",
            i32::from(open),
            if open { 2 } else { 1 },
        )
        .unwrap();
        let basis = BasisSet::build("STO-3G", &mol).unwrap();
        let n = basis.n_functions();
        let occupation = mol.occupation().unwrap();
        let s = settings();
        let prep = driver::prepare(
            &ctx,
            &mol,
            &basis,
            &MdEngine,
            native(s, fock),
            occupation.alpha,
        )
        .unwrap();
        let Repulsion::FittedPacked(packed) = &prep.eri else {
            panic!("the fitted preparation does not hold the triangular tensor");
        };
        assert_eq!(packed.b.len(), packed.naux * n * (n + 1) / 2);
        assert!(prep.eri.is_fitted() && prep.eri.as_fitted().is_none());
        let square = Repulsion::Fitted(packed.unpack(&ctx).unwrap());
        assert_eq!(
            square.stored_bytes() * (n as u64 + 1),
            prep.eri.stored_bytes() * 2 * n as u64
        );
        let h = Hamiltonian {
            interaction: &square,
            ..ham(&prep)
        };

        // Hartree-Fock, with the stability analysis the default settings run.
        if open {
            let expected = uhf::run(&ctx, &mol, &basis, &MdEngine, native(s, fock)).unwrap();
            let actual = fb::run_uhf(&ctx, h, occupation, s, None).unwrap();
            assert_eq!(
                expected.energy_total.to_bits(),
                actual.energy_total.to_bits()
            );
            assert_eq!(expected.iterations, actual.iterations);
            same(&expected.alpha.coefficients, &actual.alpha.coefficients);
            same(&expected.beta.coefficients, &actual.beta.coefficients);
        } else {
            let expected = rhf::run(&ctx, &mol, &basis, &MdEngine, native(s, fock)).unwrap();
            let actual = fb::run_rhf(&ctx, h, occupation.alpha, s, None).unwrap();
            assert_eq!(
                expected.energy_total.to_bits(),
                actual.energy_total.to_bits()
            );
            assert_eq!(expected.iterations, actual.iterations);
            same(&expected.coefficients, &actual.coefficients);
            assert_eq!(
                expected.stability.unwrap().internal.to_bits(),
                actual.stability.unwrap().internal.to_bits()
            );
        }

        // Kohn-Sham, a pure functional (Coulomb only) and a hybrid.
        for hybrid in [false, true] {
            let f: Box<dyn Functional> = if hybrid {
                Box::new(Pbe0)
            } else {
                Box::new(Pbe)
            };
            let xc = XcContribution::new(&ctx, &mol, &basis, f, GridSettings::coarse()).unwrap();
            let mut controls = c::Settings {
                contribution_workspace_bytes: 16 << 20,
                ..Default::default()
            };
            controls.scf.convergence = 1e-10;
            controls.scf.max_iterations = 200;
            let settings = native(controls.scf, fock);
            if open {
                let expected =
                    uhf::run_with(&ctx, &mol, &basis, &MdEngine, settings, Some(&xc)).unwrap();
                let actual = c::run_uhf(&ctx, h, occupation, controls, None, &xc).unwrap();
                assert_eq!(
                    actual.scf.energy_total.to_bits(),
                    expected.energy_total.to_bits()
                );
                assert_eq!(actual.scf.iterations, expected.iterations);
                same(&actual.scf.alpha.coefficients, &expected.alpha.coefficients);
                same(&actual.scf.beta.coefficients, &expected.beta.coefficients);
            } else {
                let expected =
                    rhf::run_with(&ctx, &mol, &basis, &MdEngine, settings, Some(&xc)).unwrap();
                let actual = c::run_rhf(&ctx, h, occupation.alpha, controls, None, &xc).unwrap();
                assert_eq!(
                    actual.scf.energy_total.to_bits(),
                    expected.energy_total.to_bits()
                );
                assert_eq!(actual.scf.iterations, expected.iterations);
                same(&actual.scf.coefficients, &expected.coefficients);
            }
        }
    }
}

// (pq|rs)=S_pq S_rs gives J=Tr(PS)S and K=SPS. In a metric-orthonormal
// frame its determinant interaction energy is N(N-1)/2, independent of
// rotations. This is a non-Gaussian algebraic interaction, not physical Coulomb.
struct Constant<'a> {
    overlap: &'a Matrix<f64>,
    cancel: bool,
}
impl TwoElectron for Constant<'_> {
    type Value = f64;
    fn build_g(&self, ctx: &Ctx, p: &Matrix<f64>) -> Result<Matrix<f64>> {
        let (j, k) = self.build_jk(ctx, p)?;
        j.axpy(-0.5, &k)
    }
    fn build_j(&self, ctx: &Ctx, p: &Matrix<f64>) -> Result<Matrix<f64>> {
        if self.cancel {
            ctx.cancel_token().cancel();
        }
        ctx.check_cancelled()?;
        let trace = driver::trace_product(p, self.overlap);
        Ok(soscf::scaled(self.overlap, trace))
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
        ctx.check_cancelled()?;
        self.overlap.matmul(p)?.matmul(self.overlap)
    }
}
fn diagonal(v: &[f64]) -> Matrix<f64> {
    let mut m = Matrix::square(v.len());
    for (i, &x) in v.iter().enumerate() {
        m.set(i, i, x);
    }
    m
}

#[test]
fn non_gaussian_closed_open_and_empty_spin_energies_obey_metric_covariance() {
    let ctx = Ctx::new();
    for scale in [[1., 1., 1.], [2., 1., 0.5]] {
        let overlap = diagonal(&scale.map(|x| x * x));
        let core = diagonal(&[
            -scale[0].powi(2),
            0.25 * scale[1].powi(2),
            1.5 * scale[2].powi(2),
        ]);
        let interaction = Constant {
            overlap: &overlap,
            cancel: false,
        };
        let h = Hamiltonian {
            overlap: &overlap,
            core: &core,
            interaction: &interaction,
            constant: Energy::hartree(0.3),
        };
        let r = fb::run_rhf(&ctx, h, 1, settings(), None).unwrap();
        near(r.energy_total, -0.7);
        near(driver::trace_product(&r.density, &overlap), 2.);
        for occupation in [
            Occupation { alpha: 2, beta: 1 },
            Occupation { alpha: 1, beta: 0 },
            Occupation { alpha: 0, beta: 0 },
        ] {
            let n = occupation.total() as f64;
            let one = match occupation.total() {
                3 => -1.75,
                1 => -1.,
                _ => 0.,
            };
            let expected = one + 0.5 * n * (n - 1.) + 0.3;
            let u = fb::run_uhf(&ctx, h, occupation, settings(), None).unwrap();
            near(u.energy_total, expected);
            for convention in [rohf::Convention::Roothaan, rohf::Convention::Davidson] {
                let r = fb::run_rohf(&ctx, h, occupation, settings(), convention, None).unwrap();
                near(r.energy_total, expected);
            }
        }
    }
}

#[test]
fn supplied_orbitals_use_newton_and_are_thread_deterministic() {
    let ctx = Ctx::new();
    let overlap = Matrix::identity(3);
    let core = diagonal(&[-1., 0.25, 1.5]);
    let interaction = Constant {
        overlap: &overlap,
        cancel: false,
    };
    let h = Hamiltonian {
        overlap: &overlap,
        core: &core,
        interaction: &interaction,
        constant: Energy::hartree(0.),
    };
    let mut k = Matrix::zeros(2, 1);
    k.set(1, 0, 0.3);
    let c = soscf::rotate(&overlap, &k, 1).unwrap();
    let mut s = settings();
    s.second_order.mode = SecondOrderMode::Always;
    let reference = fb::run_rhf(&ctx, h, 1, s, Some(&c)).unwrap();
    near(reference.energy_total, -1.);
    assert!(reference.iterations > 2);
    for threads in [1, 2, 8] {
        let result = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| fb::run_rhf(&ctx, h, 1, s, Some(&c)).unwrap());
        assert_eq!(
            reference.energy_total.to_bits(),
            result.energy_total.to_bits()
        );
        same(&reference.density, &result.density);
    }
    let u = fb::run_uhf(
        &ctx,
        h,
        Occupation { alpha: 2, beta: 1 },
        s,
        Some([&c, &overlap]),
    )
    .unwrap();
    near(u.energy_total, 1.25);
    let r = fb::run_rohf(
        &ctx,
        h,
        Occupation { alpha: 2, beta: 1 },
        s,
        rohf::Convention::Roothaan,
        Some(&c),
    )
    .unwrap();
    near(r.energy_total, 1.25);
    for threads in [1, 2, 8] {
        let (got_u, got_r) = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                (
                    fb::run_uhf(
                        &ctx,
                        h,
                        Occupation { alpha: 2, beta: 1 },
                        s,
                        Some([&c, &overlap]),
                    )
                    .unwrap(),
                    fb::run_rohf(
                        &ctx,
                        h,
                        Occupation { alpha: 2, beta: 1 },
                        s,
                        rohf::Convention::Roothaan,
                        Some(&c),
                    )
                    .unwrap(),
                )
            });
        assert_eq!(u.energy_total.to_bits(), got_u.energy_total.to_bits());
        assert_eq!(r.energy_total.to_bits(), got_r.energy_total.to_bits());
        same(&u.alpha.density, &got_u.alpha.density);
        same(&u.beta.density, &got_u.beta.density);
        same(&r.coefficients, &got_r.coefficients);
    }
}

#[test]
fn projected_spaces_are_explicit_and_bad_guesses_metrics_and_controls_are_refused() {
    let ctx = Ctx::new();
    let overlap = diagonal(&[1., 1., 0.]);
    let core = diagonal(&[-1., 0.25, 0.]);
    let interaction = Constant {
        overlap: &overlap,
        cancel: false,
    };
    let h = Hamiltonian {
        overlap: &overlap,
        core: &core,
        interaction: &interaction,
        constant: Energy::hartree(0.),
    };
    let result = fb::run_rhf(&ctx, h, 1, settings(), None).unwrap();
    assert_eq!(result.coefficients.cols(), 2);
    near(result.energy_total, -1.);
    let mut outside = result.coefficients.clone();
    outside.set(2, 0, 1.);
    assert!(fb::run_rhf(&ctx, h, 1, settings(), Some(&outside)).is_err());
    assert!(fb::run_rhf(&ctx, h, 3, settings(), None).is_err());
    let wrong = Matrix::identity(3);
    assert!(fb::run_rhf(&ctx, h, 1, settings(), Some(&wrong)).is_err());
    for bad in [
        diagonal(&[1., -0.1, 1.]),
        diagonal(&[1., f64::NAN, 1.]),
        Matrix::zeros(3, 2),
    ] {
        assert!(
            fb::run_rhf(
                &ctx,
                Hamiltonian { overlap: &bad, ..h },
                1,
                settings(),
                None
            )
            .is_err()
        );
    }
    let mut bad_core = core.clone();
    bad_core.set(0, 1, 0.1);
    assert!(
        fb::run_rhf(
            &ctx,
            Hamiltonian {
                core: &bad_core,
                ..h
            },
            1,
            settings(),
            None
        )
        .is_err()
    );
    assert!(
        fb::run_rhf(
            &ctx,
            Hamiltonian {
                constant: Energy::hartree(f64::INFINITY),
                ..h
            },
            1,
            settings(),
            None
        )
        .is_err()
    );
    assert!(fb::run_uhf(&ctx, h, Occupation { alpha: 0, beta: 1 }, settings(), None).is_err());
    for s in [
        Settings {
            convergence: f64::NAN,
            ..settings()
        },
        Settings {
            max_iterations: 0,
            ..settings()
        },
        Settings {
            linear_dependency_threshold: 0.,
            ..settings()
        },
        Settings {
            level_shift: Energy::hartree(-1.),
            ..settings()
        },
    ] {
        assert!(fb::run_rhf(&ctx, h, 1, s, None).is_err());
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn workspace_limits_provider_errors_and_nested_cancellation_do_not_leak() {
    let overlap = Matrix::identity(3);
    let core = diagonal(&[-1., 0.25, 1.5]);
    let interaction = Constant {
        overlap: &overlap,
        cancel: false,
    };
    let h = Hamiltonian {
        overlap: &overlap,
        core: &core,
        interaction: &interaction,
        constant: Energy::hartree(0.),
    };
    let bytes = fb::workspace_bytes(3, settings()).unwrap();
    let long_history = Settings {
        diis_space: 4096,
        ..settings()
    };
    assert!(fb::workspace_bytes(1, long_history).unwrap() >= 32 * 4097 * 4097);
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert_eq!(
        fb::run_rhf(&short, h, 1, settings(), None)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);
    let exact = Ctx::new().with_memory_limit(bytes);
    assert!(fb::run_rhf(&exact, h, 1, settings(), None).is_ok());
    assert_eq!(exact.memory().used(), 0);
    let bad = Repulsion::Dense(vec![0.; 2]);
    assert!(
        fb::run_rhf(
            &exact,
            Hamiltonian {
                interaction: &bad,
                ..h
            },
            1,
            settings(),
            None
        )
        .is_err()
    );
    assert_eq!(exact.memory().used(), 0);
    let cancelled = Constant {
        overlap: &overlap,
        cancel: true,
    };
    assert!(matches!(
        fb::run_rhf(
            &exact,
            Hamiltonian {
                interaction: &cancelled,
                ..h
            },
            1,
            settings(),
            None
        ),
        Err(QError::Cancelled { .. })
    ));
    assert!(exact.cancel_token().is_cancelled());
    assert_eq!(exact.memory().used(), 0);
    workspace_overflows_and_nonconvergence(h);
}

fn workspace_overflows_and_nonconvergence(h: Hamiltonian<'_>) {
    assert!(fb::workspace_bytes(usize::MAX, settings()).is_err());
    assert!(
        fb::workspace_bytes(
            3,
            Settings {
                provider_workspace_bytes: u64::MAX,
                ..settings()
            }
        )
        .is_err()
    );
    assert!(
        fb::workspace_bytes(
            3,
            Settings {
                diis_space: usize::MAX,
                ..settings()
            }
        )
        .is_err()
    );
    let ctx = Ctx::new();
    assert_eq!(
        fb::run_rhf(
            &ctx,
            h,
            1,
            Settings {
                max_iterations: 1,
                ..settings()
            },
            None
        )
        .unwrap_err()
        .code(),
        "SCF_NO_CONV"
    );
    assert_eq!(ctx.memory().used(), 0);
}

struct WorkspaceProvider<'a> {
    inner: Constant<'a>,
}

impl TwoElectron for WorkspaceProvider<'_> {
    type Value = f64;

    fn build_g(&self, ctx: &Ctx, p: &Matrix<f64>) -> Result<Matrix<f64>> {
        let _scratch = qemicore_tensor::workspace::Reservation::new(ctx, 2 << 20)?;
        self.inner.build_g(ctx, p)
    }
    fn build_j(&self, ctx: &Ctx, p: &Matrix<f64>) -> Result<Matrix<f64>> {
        let _scratch = qemicore_tensor::workspace::Reservation::new(ctx, 2 << 20)?;
        self.inner.build_j(ctx, p)
    }
    fn build_jk(&self, ctx: &Ctx, p: &Matrix<f64>) -> Result<(Matrix<f64>, Matrix<f64>)> {
        let _scratch = qemicore_tensor::workspace::Reservation::new(ctx, 2 << 20)?;
        self.inner.build_jk(ctx, p)
    }
    fn build_jk_pair(&self, ctx: &Ctx, a: &Matrix<f64>, b: &Matrix<f64>) -> Result<SpinPair<f64>> {
        let _scratch = qemicore_tensor::workspace::Reservation::new(ctx, 2 << 20)?;
        self.inner.build_jk_pair(ctx, a, b)
    }
    fn build_exchange_general(&self, ctx: &Ctx, p: &Matrix<f64>) -> Result<Matrix<f64>> {
        let _scratch = qemicore_tensor::workspace::Reservation::new(ctx, 2 << 20)?;
        self.inner.build_exchange_general(ctx, p)
    }
}

#[test]
fn solver_history_capacity_is_not_available_to_provider_callbacks() {
    let overlap = Matrix::identity(3);
    let core = diagonal(&[-1., 0.25, 1.5]);
    let interaction = WorkspaceProvider {
        inner: Constant {
            overlap: &overlap,
            cancel: false,
        },
    };
    let h = Hamiltonian {
        overlap: &overlap,
        core: &core,
        interaction: &interaction,
        constant: Energy::hartree(0.),
    };
    for history in [0, 8, 256] {
        let settings = Settings {
            diis_space: history,
            ..settings()
        };
        let ctx = Ctx::new().with_memory_limit(fb::workspace_bytes(3, settings).unwrap());
        for method in 0..3 {
            let result = provider_reference(&ctx, h, settings, method);
            assert!(
                matches!(result, Err(QError::MemoryExceeded { .. })),
                "solver DIIS history {history} must not enlarge the provider region: {result:?}"
            );
            assert_eq!(ctx.memory().used(), 0);
        }
        let extra = Settings {
            provider_workspace_bytes: 1 << 20,
            ..settings
        };
        let ctx = Ctx::new().with_memory_limit(fb::workspace_bytes(3, extra).unwrap());
        for method in 0..3 {
            near(
                provider_reference(&ctx, h, extra, method).unwrap(),
                if method == 0 { -1. } else { 1.25 },
            );
            assert_eq!(ctx.memory().used(), 0);
        }
    }
}

fn provider_reference(
    ctx: &Ctx,
    h: Hamiltonian<'_>,
    settings: Settings,
    method: u8,
) -> Result<f64> {
    let occupation = Occupation { alpha: 2, beta: 1 };
    match method {
        0 => fb::run_rhf(ctx, h, 1, settings, None).map(|r| r.energy_total),
        1 => fb::run_uhf(ctx, h, occupation, settings, None).map(|r| r.energy_total),
        _ => fb::run_rohf(
            ctx,
            h,
            occupation,
            settings,
            rohf::Convention::Roothaan,
            None,
        )
        .map(|r| r.energy_total),
    }
}
