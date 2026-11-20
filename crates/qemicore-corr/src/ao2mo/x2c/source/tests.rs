use super::*;
use qemicore_common::{
    ctx::{Detail, Progress, ProgressSink},
    units::Length,
};
use qemicore_ints::OneElectronOperator;
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

fn mol() -> Molecule {
    qemicore_mol::io::xyz::parse("He 0.1 -0.2 -0.4\nH 0.3 -0.1 0.4", 1, 1).unwrap()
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
fn bits(s: &Source) -> Vec<u64> {
    s.one_body()
        .as_slice()
        .iter()
        .chain(s.two_body())
        .chain(s.overlap().as_slice())
        .chain([&s.nuclear])
        .map(|v| v.to_bits())
        .collect()
}

#[test]
fn actual_bare_ao_arrays_match_native_core_overlap_eris_and_separate_pair_energy() {
    let ctx = Ctx::new();
    for finite in [false, true] {
        let model = nuclei(finite);
        for (charge, mult) in [(1, 1), (0, 2), (2, 2)] {
            let mut mol = mol();
            mol.charge = charge;
            mol.multiplicity = mult;
            let b = BasisSet::build("STO-3G", &mol).unwrap();
            let s = assemble(&ctx, &mol, &b, &model).unwrap();
            let core = match &model {
                NuclearModel::Point => x2c::point_nuclear_hamiltonian(&ctx, &mol, &b).unwrap(),
                NuclearModel::Gaussian(g) => {
                    x2c::gaussian_nuclear_hamiltonian(&ctx, &mol, &b, g).unwrap()
                }
            };
            assert_eq!(s.one_body().as_slice(), core.hcore.as_slice());
            assert_eq!(s.overlap().as_slice(), core.overlap.as_slice());
            let ordinary_overlap = MdEngine
                .one_electron(
                    &ctx,
                    &mol,
                    &b,
                    OneElectronOperator::Overlap,
                    Derivative::Value,
                )
                .unwrap();
            assert!(ordinary_overlap.axpy(-1., s.overlap()).unwrap().max_abs() < 2e-14);
            assert!(s.overlap().get(0, 1).abs() > 0.1); // AO, not an identity MO metric.
            let eri = MdEngine
                .eri_dense(&ctx, &b, Screening { threshold: 0. }, Derivative::Value)
                .unwrap();
            assert_eq!(s.two_body(), eri);
            assert_eq!(s.occupation(), mol.occupation().unwrap());
            assert_eq!(s.nuclear_model(), &model);
            let expected = match &model {
                NuclearModel::Point => mol.nuclear_repulsion().unwrap(),
                NuclearModel::Gaussian(g) => g.repulsion(&ctx, &mol).unwrap().as_hartree(),
            };
            assert_eq!(s.nuclear_repulsion().to_bits(), expected.to_bits());
            if finite {
                assert!((expected - mol.nuclear_repulsion().unwrap()).abs() > 1e-4);
            }
            let nonrelativistic = MdEngine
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
            assert!(nonrelativistic.axpy(-1., s.one_body()).unwrap().max_abs() > 1e-5);
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn contracted_cartesian_and_pure_spd_sources_need_no_orbital_frame() {
    use qemicore_basis::Shell;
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
        for model in [
            NuclearModel::Point,
            NuclearModel::Gaussian(
                x2c::GaussianNuclei::from_rms_radii(&[Length::bohr(0.4)]).unwrap(),
            ),
        ] {
            let s = assemble(&ctx, &mol, &b, &model).unwrap();
            let native = match &model {
                NuclearModel::Point => x2c::point_nuclear_hamiltonian(&ctx, &mol, &b).unwrap(),
                NuclearModel::Gaussian(g) => {
                    x2c::gaussian_nuclear_hamiltonian(&ctx, &mol, &b, g).unwrap()
                }
            };
            assert_eq!(s.one_body().as_slice(), native.hcore.as_slice());
            assert_eq!(s.overlap().as_slice(), native.overlap.as_slice());
            assert_eq!(s.one_body().rows(), if pure { 9 } else { 10 });
            assert_eq!(s.nuclear_repulsion().to_bits(), 0f64.to_bits());
            validate(
                &ctx,
                s.one_body(),
                s.two_body(),
                s.overlap(),
                s.nuclear_repulsion(),
            )
            .unwrap();
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn exact_short_occupied_and_parent_admission_retains_all_output_until_drop() {
    let mol = mol();
    let b = BasisSet::build("STO-3G", &mol).unwrap();
    for model in [nuclei(false), nuclei(true)] {
        let bytes = workspace_bytes(&Ctx::new(), &mol, &b, &model).unwrap();
        let output = regions(&Ctx::new(), &mol, &b, &model).unwrap()[0];
        let exact = Ctx::new().with_memory_limit(bytes);
        let s = assemble(&exact, &mol, &b, &model).unwrap();
        assert_eq!(exact.memory().used(), output);
        drop(s);
        assert_eq!(exact.memory().used(), 0);
        let short = Ctx::new().with_memory_limit(bytes - 1);
        assert_eq!(
            assemble(&short, &mol, &b, &model).unwrap_err().code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(short.memory().used(), 0);
        let held = exact.reserve_memory(1).unwrap();
        assert_eq!(
            assemble(&exact, &mol, &b, &model).unwrap_err().code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(exact.memory().used(), 1);
        drop(held);
        let funded = exact.reserve_memory(bytes).unwrap();
        let s = assemble(&funded, &mol, &b, &model).unwrap();
        assert_eq!(funded.memory().used(), output);
        drop(funded);
        assert_eq!(exact.memory().used(), bytes);
        assert!(s.one_body().all_finite() && s.overlap().all_finite());
        drop(s);
        assert_eq!(exact.memory().used(), 0);
    }
}

#[test]
fn source_bits_are_worker_independent() {
    let mol = mol();
    let b = BasisSet::build("STO-3G", &mol).unwrap();
    for model in [nuclei(false), nuclei(true)] {
        let mut expected = None;
        for workers in [1, 2, 8] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(workers)
                .build()
                .unwrap();
            let ctx = Ctx::new();
            let got = pool.install(|| bits(&assemble(&ctx, &mol, &b, &model).unwrap()));
            assert_eq!(ctx.memory().used(), 0);
            if let Some(e) = &expected {
                assert_eq!(&got, e);
            }
            expected = Some(got);
        }
    }
}

#[test]
fn early_entry_and_publication_cancellation_refund_and_never_solve_scf() {
    struct Watch {
        root: Ctx,
        leave: bool,
        seen: AtomicUsize,
    }
    impl ProgressSink for Watch {
        fn emit(&self, p: &Progress) {
            assert!(!p.stage.contains("scf"));
            if p.stage.ends_with("ao2mo/x2c/source")
                && if self.leave {
                    matches!(p.detail, Detail::Leave { .. })
                } else {
                    matches!(p.detail, Detail::Enter)
                }
            {
                self.seen.fetch_add(1, Ordering::SeqCst);
                self.root.cancel_token().cancel();
            }
        }
    }
    let mol = mol();
    let b = BasisSet::build("STO-3G", &mol).unwrap();
    for model in [nuclei(false), nuclei(true)] {
        let ctx = Ctx::new();
        ctx.cancel_token().cancel();
        assert_eq!(
            workspace_bytes(&ctx, &mol, &b, &model).unwrap_err().code(),
            "CANCELLED"
        );
        assert_eq!(
            assemble(&ctx, &mol, &b, &model).unwrap_err().code(),
            "CANCELLED"
        );
        assert_eq!(ctx.memory().used(), 0);
        for leave in [false, true] {
            let root = Ctx::new();
            let watch = Arc::new(Watch {
                root: root.clone(),
                leave,
                seen: AtomicUsize::new(0),
            });
            let ctx = root.with_progress(watch.clone());
            assert_eq!(
                assemble(&ctx, &mol, &b, &model).unwrap_err().code(),
                "CANCELLED"
            );
            assert_eq!(watch.seen.load(Ordering::SeqCst), 1);
            assert_eq!(ctx.memory().used(), 0);
        }
    }
}

#[test]
fn source_validation_rejects_nonfinite_and_one_bit_symmetry_faults_without_repair() {
    let ctx = Ctx::new();
    let mol = mol();
    let b = BasisSet::build("STO-3G", &mol).unwrap();
    let s = assemble(&ctx, &mol, &b, &NuclearModel::Point).unwrap();
    for fault in 0..8 {
        let mut one = s.one_body().clone();
        let mut two = s.two_body().to_vec();
        let mut overlap = s.overlap().clone();
        let mut nuclear = s.nuclear_repulsion();
        match fault {
            0 => one.set(0, 1, one.get(0, 1).next_up()),
            1 => one.set(0, 0, f64::NAN),
            2 => overlap.set(0, 1, overlap.get(0, 1).next_up()),
            3 => overlap.set(0, 0, f64::INFINITY),
            4 => two[1] = two[1].next_up(),
            5 => two[0] = f64::NAN,
            6 => nuclear = f64::INFINITY,
            _ => nuclear = f64::NAN,
        }
        assert!(validate(&ctx, &one, &two, &overlap, nuclear).is_err());
    }
}

#[test]
fn planning_refuses_invalid_occupations_nuclei_atoms_and_basis_caps() {
    use qemicore_basis::Shell;
    let ctx = Ctx::new();
    let mol = mol();
    let b = BasisSet::build("STO-3G", &mol).unwrap();
    for (charge, mult) in [(3, 1), (-3, 1), (1, 2)] {
        let mut bad = mol.clone();
        bad.charge = charge;
        bad.multiplicity = mult;
        assert!(workspace_bytes(&ctx, &bad, &b, &NuclearModel::Point).is_err());
        assert!(assemble(&ctx, &bad, &b, &NuclearModel::Point).is_err());
    }
    let wrong =
        NuclearModel::Gaussian(x2c::GaussianNuclei::from_rms_radii(&[Length::bohr(0.1)]).unwrap());
    assert!(workspace_bytes(&ctx, &mol, &b, &wrong).is_err());
    let many =
        qemicore_mol::io::xyz::parse("H 0 0 0\nH 0 0 1\nH 0 0 2\nH 0 0 3\nH 0 0 4", 0, 2).unwrap();
    assert!(
        workspace_bytes(
            &ctx,
            &many,
            &BasisSet::build("STO-3G", &many).unwrap(),
            &NuclearModel::Point
        )
        .is_err()
    );
    let mut b = b;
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
    // Above the 1 MiB floor, so the ERI, core and retained overlap are each charged.
    let output = regions(&ctx, &mol, &b, &NuclearModel::Point).unwrap()[0];
    assert!(output >= (8 * (b.n_functions().pow(4) + 2 * b.n_functions().pow(2))) as u64);
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert_eq!(
        assemble(&short, &mol, &b, &NuclearModel::Point)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    b.shells.push(b.shells[0].clone());
    assert!(workspace_bytes(&ctx, &mol, &b, &NuclearModel::Point).is_err());
    b.shells.clear();
    for i in 0..12 {
        let exponents = (0..12)
            .map(|j| 0.5 + 0.01 * f64::from(12 * i + j))
            .collect();
        b.shells
            .push(Shell::new(0, exponents, &[1.; 12], mol.atoms[0].position, 0).unwrap());
    }
    assert!(workspace_bytes(&ctx, &mol, &b, &NuclearModel::Point).is_err());
    assert_eq!(ctx.memory().used(), 0);
}
