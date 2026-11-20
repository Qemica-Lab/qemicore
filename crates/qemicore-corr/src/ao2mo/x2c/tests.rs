use super::*;
use qemicore_common::units::Length;
use qemicore_scf::{rohf::Convention, x2c as scf};

fn molecule(charge: i32, mult: u32) -> Molecule {
    qemicore_mol::io::xyz::parse("He 0.1 -0.2 -0.4\nH 0.3 -0.1 0.4", charge, mult).unwrap()
}
fn nuclei(finite: bool) -> NuclearModel {
    if finite {
        NuclearModel::Gaussian(
            x2c::GaussianNuclei::from_rms_radii(&[Length::bohr(0.4), Length::bohr(0.7)]).unwrap(),
        )
    } else {
        NuclearModel::Point
    }
}
fn settings(direct: bool) -> scf::Settings {
    scf::Settings {
        convergence: 1e-12,
        max_iterations: 256,
        direct,
        ..Default::default()
    }
}
fn density(s: &Matrix<f64>, c: &Matrix<f64>, p: &Matrix<f64>) -> Matrix<f64> {
    super::super::one_electron(p, &s.matmul(c).unwrap()).unwrap()
}
fn energy(h: &Hamiltonian, a: &Matrix<f64>, b: &Matrix<f64>) -> f64 {
    let n = a.rows();
    let mut e = h.nuclear_repulsion();
    for p in 0..n {
        for q in 0..n {
            e += (a.get(p, q) + b.get(p, q)) * h.one_body().get(p, q);
            for r in 0..n {
                for s in 0..n {
                    e += 0.5
                        * ((a.get(p, q) + b.get(p, q))
                            * (a.get(r, s) + b.get(r, s))
                            * h.two_body()[((p * n + q) * n + r) * n + s]
                            - (a.get(p, q) * a.get(r, s) + b.get(p, q) * b.get(r, s))
                                * h.two_body()[((p * n + r) * n + q) * n + s]);
                }
            }
        }
    }
    e
}

#[test]
fn actual_hf_frames_recover_energies_for_both_nuclei_and_fock_builds() {
    for finite in [false, true] {
        for direct in [false, true] {
            let ctx = Ctx::new();
            let model = nuclei(finite);
            let mol = molecule(1, 1);
            let basis = BasisSet::build("STO-3G", &mol).unwrap();
            let r = scf::run_rhf_with_nuclei(&ctx, &mol, &basis, settings(direct), &model).unwrap();
            let h = assemble(&ctx, &mol, &basis, &model, r.coefficients()).unwrap();
            let mut p = density(&r.hamiltonian.overlap, r.coefficients(), r.density());
            for i in 0..p.rows() {
                for j in 0..p.cols() {
                    p.set(i, j, 0.5 * p.get(i, j));
                }
            }
            assert!((energy(&h, &p, &p) - r.energy_total()).abs() < 2e-9);
            assert_eq!(h.occupation(), mol.occupation().unwrap());
            assert_eq!(h.nuclear_model(), &model);
            assert!(h.metric_residual() < 1e-10);
            if finite {
                assert!((h.nuclear_repulsion() - mol.nuclear_repulsion().unwrap()).abs() > 1e-4);
            }
            for (charge, mult) in [(0, 2), (2, 2)] {
                let mol = molecule(charge, mult);
                let r =
                    scf::run_uhf_with_nuclei(&ctx, &mol, &basis, settings(direct), &model).unwrap();
                let c = &r.alpha().coefficients;
                let h = assemble(&ctx, &mol, &basis, &model, c).unwrap();
                let a = density(&r.hamiltonian.overlap, c, &r.alpha().density);
                let b = density(&r.hamiltonian.overlap, c, &r.beta().density);
                assert!((energy(&h, &a, &b) - r.energy_total()).abs() < 2e-9);
                for convention in [Convention::Roothaan, Convention::Davidson] {
                    let r = scf::run_rohf_with_nuclei(
                        &ctx,
                        &mol,
                        &basis,
                        settings(direct),
                        convention,
                        &model,
                    )
                    .unwrap();
                    let c = r.coefficients();
                    let h = assemble(&ctx, &mol, &basis, &model, c).unwrap();
                    let a = density(&r.hamiltonian.overlap, c, r.density_alpha());
                    let b = density(&r.hamiltonian.overlap, c, r.density_beta());
                    assert!((energy(&h, &a, &b) - r.energy_total()).abs() < 2e-9);
                }
            }
        }
    }
}

#[test]
fn core_and_independent_eight_loop_eri_contractions_and_frame_rotation() {
    let ctx = Ctx::new();
    let mol = molecule(1, 1);
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let model = nuclei(true);
    let r = scf::run_rhf_with_nuclei(&ctx, &mol, &basis, settings(false), &model).unwrap();
    let mut c = r.coefficients().clone();
    let (s, t) = 0.37_f64.sin_cos();
    for row in 0..c.rows() {
        let (a, b) = (c.get(row, 0), c.get(row, 1));
        c.set(row, 0, t * a + s * b);
        c.set(row, 1, -s * a + t * b);
    }
    let h = assemble(&ctx, &mol, &basis, &model, &c).unwrap();
    let expected = c
        .transpose()
        .matmul(&r.hamiltonian.hcore)
        .unwrap()
        .matmul(&c)
        .unwrap();
    assert!(expected.axpy(-1., h.one_body()).unwrap().max_abs() < 2e-12);
    let mut p = density(&r.hamiltonian.overlap, &c, r.density());
    for i in 0..p.rows() {
        for j in 0..p.cols() {
            p.set(i, j, 0.5 * p.get(i, j));
        }
    }
    assert!(p.get(0, 1).abs() > 0.1);
    assert!((energy(&h, &p, &p) - r.energy_total()).abs() < 2e-9);
    let eri = MdEngine
        .eri_dense(&ctx, &basis, Screening { threshold: 0. }, Derivative::Value)
        .unwrap();
    let n = c.rows();
    for p in 0..n {
        for q in 0..n {
            for r in 0..n {
                for s in 0..n {
                    let mut value = 0.;
                    for a in 0..n {
                        for b in 0..n {
                            for d in 0..n {
                                for e in 0..n {
                                    value += c.get(a, p)
                                        * c.get(b, q)
                                        * c.get(d, r)
                                        * c.get(e, s)
                                        * eri[((a * n + b) * n + d) * n + e];
                                }
                            }
                        }
                    }
                    assert!((value - h.two_body()[((p * n + q) * n + r) * n + s]).abs() < 2e-12);
                }
            }
        }
    }
}

#[test]
fn malformed_frames_occupations_nuclei_and_domains_are_refused() {
    let ctx = Ctx::new();
    let mol = molecule(1, 1);
    let b = BasisSet::build("STO-3G", &mol).unwrap();
    let r = scf::run_rhf(&ctx, &mol, &b, settings(false)).unwrap();
    for fault in 0..4 {
        let mut c = r.coefficients().clone();
        match fault {
            0 => c = Matrix::zeros(2, 1),
            1 => c.set(0, 0, f64::NAN),
            2 => c.set(0, 0, f64::INFINITY),
            _ => c.set(0, 0, c.get(0, 0) + 0.01),
        }
        let clean = Ctx::new();
        assert!(assemble(&clean, &mol, &b, &NuclearModel::Point, &c).is_err());
        assert_eq!(clean.memory().used(), 0);
    }
    for (charge, mult) in [(3, 1), (-3, 1), (1, 2)] {
        let mut bad = mol.clone();
        bad.charge = charge;
        bad.multiplicity = mult;
        assert!(workspace_bytes(&ctx, &bad, &b, &NuclearModel::Point).is_err());
    }
    let wrong =
        NuclearModel::Gaussian(x2c::GaussianNuclei::from_rms_radii(&[Length::bohr(0.1)]).unwrap());
    assert!(workspace_bytes(&ctx, &mol, &b, &wrong).is_err());
    let many =
        qemicore_mol::io::xyz::parse("H 0 0 0\nH 0 0 1\nH 0 0 2\nH 0 0 3\nH 0 0 4", 0, 2).unwrap();
    let b = BasisSet::build("STO-3G", &many).unwrap();
    assert!(workspace_bytes(&ctx, &many, &b, &NuclearModel::Point).is_err());
}

#[test]
fn exact_short_occupied_parent_and_owned_storage_admission() {
    let ctx = Ctx::new();
    let mol = molecule(1, 1);
    let b = BasisSet::build("STO-3G", &mol).unwrap();
    for model in [nuclei(false), nuclei(true)] {
        let r = scf::run_rhf_with_nuclei(&ctx, &mol, &b, settings(false), &model).unwrap();
        let bytes = workspace_bytes(&ctx, &mol, &b, &model).unwrap();
        let output = regions(&ctx, &mol, &b, &model).unwrap()[0];
        let exact = Ctx::new().with_memory_limit(bytes);
        let h = assemble(&exact, &mol, &b, &model, r.coefficients()).unwrap();
        assert_eq!(exact.memory().used(), output);
        drop(h);
        assert_eq!(exact.memory().used(), 0);
        let short = Ctx::new().with_memory_limit(bytes - 1);
        assert_eq!(
            assemble(&short, &mol, &b, &model, r.coefficients())
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(short.memory().used(), 0);
        let held = exact.reserve_memory(1).unwrap();
        assert_eq!(
            assemble(&exact, &mol, &b, &model, r.coefficients())
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(exact.memory().used(), 1);
        drop(held);
        let funded = exact.reserve_memory(bytes).unwrap();
        let h = assemble(&funded, &mol, &b, &model, r.coefficients()).unwrap();
        drop(funded);
        assert_eq!(exact.memory().used(), bytes);
        assert!(h.one_body().all_finite());
        drop(h);
        assert_eq!(exact.memory().used(), 0);
    }
}

#[test]
fn deterministic_worker_bits_and_early_cancellation() {
    let ctx = Ctx::new();
    let mol = molecule(1, 1);
    let b = BasisSet::build("STO-3G", &mol).unwrap();
    for model in [nuclei(false), nuclei(true)] {
        let r = scf::run_rhf_with_nuclei(&ctx, &mol, &b, settings(false), &model).unwrap();
        let mut expected = None;
        for workers in [1, 2, 8] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(workers)
                .build()
                .unwrap();
            let h = pool
                .install(|| assemble(&ctx, &mol, &b, &model, r.coefficients()))
                .unwrap();
            let bits: Vec<_> = h
                .one_body()
                .as_slice()
                .iter()
                .chain(h.two_body())
                .chain([&h.nuclear_repulsion, &h.metric_residual])
                .map(|x| x.to_bits())
                .collect();
            if let Some(expected) = &expected {
                assert_eq!(&bits, expected);
            }
            expected = Some(bits);
        }
        let cancelled = Ctx::new();
        cancelled.cancel_token().cancel();
        assert_eq!(
            workspace_bytes(&cancelled, &mol, &b, &model)
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
        assert_eq!(
            assemble(&cancelled, &mol, &b, &model, r.coefficients())
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
        assert_eq!(cancelled.memory().used(), 0);
    }
}

#[test]
fn cancellation_on_entry_and_publication_refunds_without_scf() {
    use qemicore_common::ctx::{Detail, Progress, ProgressSink};
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    struct Watch {
        root: Ctx,
        leave: bool,
        seen: AtomicUsize,
    }
    impl ProgressSink for Watch {
        fn emit(&self, p: &Progress) {
            assert!(!p.stage.contains("scf"));
            if !p.stage.ends_with("ao2mo/x2c") {
                return;
            }
            let leave = match p.detail {
                Detail::Enter => false,
                Detail::Leave { .. } => true,
                _ => return,
            };
            if leave == self.leave {
                self.seen.fetch_add(1, Ordering::SeqCst);
                self.root.cancel_token().cancel();
            }
        }
    }
    let ctx = Ctx::new();
    let mol = molecule(1, 1);
    let b = BasisSet::build("STO-3G", &mol).unwrap();
    let r = scf::run_rhf(&ctx, &mol, &b, settings(false)).unwrap();
    for leave in [false, true] {
        let root = Ctx::new();
        let watch = Arc::new(Watch {
            root: root.clone(),
            leave,
            seen: AtomicUsize::new(0),
        });
        let ctx = root.with_progress(watch.clone());
        assert_eq!(
            assemble(&ctx, &mol, &b, &NuclearModel::Point, r.coefficients())
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
        assert_eq!(watch.seen.load(Ordering::SeqCst), 1);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn contracted_cartesian_and_pure_spd_frames_need_no_scf() {
    use qemicore_basis::Shell;
    use qemicore_ints::OneElectronOperator;
    let ctx = Ctx::new();
    let mol = qemicore_mol::io::xyz::parse("He 0.1 -0.2 0.3", 0, 1).unwrap();
    for pure in [false, true] {
        let mut b = BasisSet::build("STO-3G", &mol).unwrap();
        b.shells.clear();
        for l in 0..=2 {
            let mut shell =
                Shell::new(l, vec![0.7, 1.9], &[0.8, -0.15], mol.atoms[0].position, 0).unwrap();
            shell.pure = pure;
            b.shells.push(shell);
        }
        let overlap = MdEngine
            .one_electron(
                &ctx,
                &mol,
                &b,
                OneElectronOperator::Overlap,
                Derivative::Value,
            )
            .unwrap();
        let (values, mut c) = qemicore_tensor::linalg::eigh(&ctx, &overlap).unwrap();
        for (j, value) in values.iter().enumerate() {
            for i in 0..c.rows() {
                c.set(i, j, c.get(i, j) / value.sqrt());
            }
        }
        let finite = NuclearModel::Gaussian(
            x2c::GaussianNuclei::from_rms_radii(&[Length::bohr(0.4)]).unwrap(),
        );
        for model in [NuclearModel::Point, finite] {
            let bytes = workspace_bytes(&ctx, &mol, &b, &model).unwrap();
            let work = Ctx::new().with_memory_limit(bytes);
            let h = assemble(&work, &mol, &b, &model, &c).unwrap();
            let core = match &model {
                NuclearModel::Point => x2c::point_nuclear_hamiltonian(&ctx, &mol, &b).unwrap(),
                NuclearModel::Gaussian(g) => {
                    x2c::gaussian_nuclear_hamiltonian(&ctx, &mol, &b, g).unwrap()
                }
            };
            let expected = c
                .transpose()
                .matmul(&core.hcore)
                .unwrap()
                .matmul(&c)
                .unwrap();
            assert!(expected.axpy(-1., h.one_body()).unwrap().max_abs() < 2e-11);
            assert!(h.nuclear_repulsion().abs() < 1e-15);
            assert!(h.metric_residual() < 1e-10);
            let ordinary = MdEngine
                .one_electron(
                    &ctx,
                    &mol,
                    &b,
                    OneElectronOperator::Kinetic,
                    Derivative::Value,
                )
                .unwrap()
                .axpy(
                    1.,
                    &MdEngine
                        .one_electron(
                            &ctx,
                            &mol,
                            &b,
                            OneElectronOperator::NuclearAttraction,
                            Derivative::Value,
                        )
                        .unwrap(),
                )
                .unwrap();
            assert!(core.hcore.axpy(-1., &ordinary).unwrap().max_abs() > 1e-6);
        }
    }
}

#[test]
fn planning_enforces_original_and_primitive_caps_before_integrals() {
    use qemicore_basis::Shell;
    let ctx = Ctx::new();
    let mol = qemicore_mol::io::xyz::parse("He 0 0 0", 0, 1).unwrap();
    let mut b = BasisSet::build("STO-3G", &mol).unwrap();
    b.shells.clear();
    for i in 0..32 {
        b.shells.push(
            Shell::new(
                0,
                vec![0.5 + 0.1 * f64::from(i)],
                &[1.],
                mol.atoms[0].position,
                0,
            )
            .unwrap(),
        );
    }
    let bytes = workspace_bytes(&ctx, &mol, &b, &NuclearModel::Point).unwrap();
    assert!(bytes > 32 * 32_u64.pow(4));
    assert_eq!(ctx.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert_eq!(
        assemble(&short, &mol, &b, &NuclearModel::Point, &Matrix::square(32))
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    b.shells.push(b.shells[0].clone());
    assert!(workspace_bytes(&ctx, &mol, &b, &NuclearModel::Point).is_err());
    b.shells.clear();
    for i in 0..12 {
        let exponents: Vec<_> = (0..12)
            .map(|j| 0.5 + 0.01 * f64::from(12 * i + j))
            .collect();
        b.shells
            .push(Shell::new(0, exponents, &[1.; 12], mol.atoms[0].position, 0).unwrap());
    }
    assert!(workspace_bytes(&ctx, &mol, &b, &NuclearModel::Point).is_err());
    assert_eq!(ctx.memory().used(), 0);
}
