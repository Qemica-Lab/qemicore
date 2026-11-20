use super::*;
use crate::functional::{
    Density as LocalDensity, Value,
    b3lyp::B3lyp,
    lda::Svwn,
    pbe::{Pbe, Pbe0},
};
use qemicore_common::schema::error_term::ConfidenceBasis;
use qemicore_ints::{Derivative, IntegralEngine, MdEngine, Screening};
use qemicore_mol::{Atom, Point};
use qemicore_scf::fock::FockContribution;

fn system(symbol: &str, mult: u32) -> (Molecule, BasisSet) {
    let mol = Molecule::new(
        vec![Atom::new(symbol, Point::bohr(0.0, 0.0, 0.0)).unwrap()],
        0,
        mult,
    )
    .unwrap();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    (mol, basis)
}
fn settings(direct: bool) -> Settings {
    Settings {
        convergence: 1e-10,
        max_iterations: 256,
        direct,
        ..Settings::default()
    }
}
fn functional(which: usize) -> Box<dyn Functional> {
    match which {
        0 => Box::new(Svwn),
        1 => Box::new(Pbe),
        2 => Box::new(Pbe0),
        _ => Box::new(B3lyp),
    }
}

// Explicit four-index Hartree/exchange reconstruction, never a driver Fock or
// energy helper. XC is evaluated afresh at the returned spin densities.
fn verify(ctx: &Ctx, mol: &Molecule, basis: &BasisSet, got: &DftState<'_>, which: usize) {
    let s = &got.state;
    let n = basis.n_functions();
    let term = XcContribution::new(ctx, mol, basis, functional(which), got.grid).unwrap();
    let densities = [&s.alpha().density, &s.beta().density];
    let xc = term
        .evaluate(
            ctx,
            &Density::Unrestricted {
                alpha: densities[0],
                beta: densities[1],
            },
        )
        .unwrap();
    let potential = xc.fock.unwrap();
    let eri = MdEngine
        .eri_dense(ctx, basis, Screening::default(), Derivative::Value)
        .unwrap();
    let mut energy = s.energy_nuclear() + xc.energy;
    for (spin, channel) in [s.alpha(), s.beta()].into_iter().enumerate() {
        let p = densities[spin];
        let v = if spin == 0 {
            potential.alpha()
        } else {
            potential.beta()
        };
        let mut fock = s.hamiltonian.hcore.clone();
        let mut trace = 0.0;
        for i in 0..n {
            for j in 0..n {
                trace += p.get(i, j) * s.hamiltonian.overlap.get(j, i);
                let mut g = 0.0;
                for k in 0..n {
                    for l in 0..n {
                        g += (densities[0].get(k, l) + densities[1].get(k, l))
                            * eri[((i * n + j) * n + k) * n + l]
                            - s.exact_exchange * p.get(k, l) * eri[((i * n + k) * n + j) * n + l];
                    }
                }
                energy += p.get(i, j) * (s.hamiltonian.hcore.get(i, j) + 0.5 * g);
                fock.set(i, j, s.hamiltonian.hcore.get(i, j) + g + v.get(i, j));
            }
        }
        assert!((trace - channel.n_occupied as f64).abs() < 1e-9);
        let c = &channel.coefficients;
        let fc = fock.matmul(c).unwrap();
        let sc = s.hamiltonian.overlap.matmul(c).unwrap();
        for i in 0..n {
            for j in 0..n {
                assert!((fc.get(i, j) - sc.get(i, j) * channel.orbital_energies[j]).abs() < 1e-7);
            }
        }
    }
    assert!((energy - s.energy_total()).abs() < 1e-8);
    assert!((got.integrated_electrons - f64::from(mol.n_electrons().unwrap())).abs() < 1e-3);
    assert_eq!(got.density_model, DENSITY_MODEL);
    assert!(got.uncertainty_omission.contains("density/XC"));
    assert!(s.budget().total().0.is_nan());
    assert!(s.budget().omitted.iter().any(|item| item == OMISSION));
    assert!(
        s.budget()
            .terms
            .iter()
            .all(|t| t.basis == ConfidenceBasis::Heuristic)
    );
}

#[test]
fn lda_gga_and_hybrids_reconstruct_restricted_and_open_shell_energies_and_focks() {
    for (symbol, mult, spin) in [("He", 1, Spin::Restricted), ("Li", 2, Spin::Unrestricted)] {
        let (mol, basis) = system(symbol, mult);
        let ctx = Ctx::new();
        for which in 0..4 {
            let a = run(
                &ctx,
                &mol,
                &basis,
                settings(false),
                spin,
                functional(which),
                GridSettings::coarse(),
            )
            .unwrap();
            verify(&ctx, &mol, &basis, &a, which);
            let b = run(
                &ctx,
                &mol,
                &basis,
                settings(true),
                spin,
                functional(which),
                GridSettings::coarse(),
            )
            .unwrap();
            assert!((a.state.energy_total() - b.state.energy_total()).abs() < 1e-9);
        }
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn molecular_hybrid_closed_shell_reduction_and_nonrelativistic_isolation_hold() {
    let mol = Molecule::new(
        vec![
            Atom::new("H", Point::bohr(0.0, 0.0, -0.7)).unwrap(),
            Atom::new("H", Point::bohr(0.0, 0.0, 0.7)).unwrap(),
        ],
        0,
        1,
    )
    .unwrap();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let ctx = Ctx::new();
    let r = run(
        &ctx,
        &mol,
        &basis,
        settings(false),
        Spin::Restricted,
        Box::new(Pbe0),
        GridSettings::medium(),
    )
    .unwrap();
    let u = run(
        &ctx,
        &mol,
        &basis,
        settings(true),
        Spin::Unrestricted,
        Box::new(Pbe0),
        GridSettings::medium(),
    )
    .unwrap();
    verify(&ctx, &mol, &basis, &r, 2);
    assert!((r.state.energy_total() - u.state.energy_total()).abs() < 1e-9);
    let term =
        XcContribution::new(&ctx, &mol, &basis, Box::new(Pbe0), GridSettings::medium()).unwrap();
    let mut ordinary = qemicore_scf::ScfSettings::default();
    ordinary.stability.mode = qemicore_scf::stability::StabilityMode::Off;
    let nr =
        qemicore_scf::rhf::run_with(&ctx, &mol, &basis, &MdEngine, ordinary, Some(&term)).unwrap();
    assert!((r.state.energy_total() - nr.energy_total).abs() > 1e-7);
}

mod helpers {
    use super::*;
    pub(super) struct ExchangeOnly(pub f64);
    impl Functional for ExchangeOnly {
        fn name(&self) -> &'static str {
            "test-exact-exchange"
        }
        fn exact_exchange(&self) -> f64 {
            self.0
        }
        fn evaluate(&self, _: &LocalDensity) -> Value {
            Value::default()
        }
    }
}
use helpers::ExchangeOnly;

fn gaussian_model(mol: &Molecule, radius: f64) -> NuclearModel {
    NuclearModel::Gaussian(
        GaussianNuclei::from_rms_radii(&vec![
            qemicore_common::units::Length::bohr(radius);
            mol.atoms.len()
        ])
        .unwrap(),
    )
}

#[test]
fn gaussian_ks_reconstructs_polyatomic_spin_fock_energy_and_pair_model() {
    for (charge, mult, spin, which) in [(0, 1, Spin::Restricted, 2), (1, 2, Spin::Unrestricted, 1)]
    {
        let mol = Molecule::new(
            vec![
                Atom::new("H", Point::bohr(0.0, 0.0, -0.7)).unwrap(),
                Atom::new("H", Point::bohr(0.0, 0.0, 0.7)).unwrap(),
            ],
            charge,
            mult,
        )
        .unwrap();
        let basis = BasisSet::build("STO-3G", &mol).unwrap();
        let nuclei = gaussian_model(&mol, 0.5);
        let ctx = Ctx::new();
        let NuclearModel::Gaussian(model) = &nuclei else {
            unreachable!()
        };
        let expected = model.repulsion(&ctx, &mol).unwrap().as_hartree();
        assert!((expected - mol.nuclear_repulsion().unwrap()).abs() > 1e-5);
        let mut energies = Vec::new();
        for direct in [false, true] {
            let got = run_with_nuclei(
                &ctx,
                &mol,
                &basis,
                settings(direct),
                spin,
                functional(which),
                GridSettings::coarse(),
                &nuclei,
            )
            .unwrap();
            verify(&ctx, &mol, &basis, &got, which);
            assert_eq!(got.state.hamiltonian.nuclear_model, nuclei);
            assert_eq!(got.state.energy_nuclear().to_bits(), expected.to_bits());
            energies.push(got.state.energy_total());
        }
        assert!((energies[0] - energies[1]).abs() < 1e-9);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn gaussian_ks_hf_limit_point_compatibility_and_thread_bits() {
    let (mol, basis) = system("He", 1);
    let ctx = Ctx::new();
    let nuclei = gaussian_model(&mol, 0.2);
    let hf = qemicore_scf::x2c::run_rhf_with_nuclei(&ctx, &mol, &basis, settings(false), &nuclei)
        .unwrap();
    for spin in [Spin::Restricted, Spin::Unrestricted] {
        let ks = run_with_nuclei(
            &ctx,
            &mol,
            &basis,
            settings(false),
            spin,
            Box::new(ExchangeOnly(1.0)),
            GridSettings::coarse(),
            &nuclei,
        )
        .unwrap();
        assert!((hf.energy_total() - ks.state.energy_total()).abs() < 1e-10);
    }
    let point = run(
        &ctx,
        &mol,
        &basis,
        settings(false),
        Spin::Restricted,
        Box::new(Pbe0),
        GridSettings::coarse(),
    )
    .unwrap();
    let explicit = run_with_nuclei(
        &ctx,
        &mol,
        &basis,
        settings(false),
        Spin::Restricted,
        Box::new(Pbe0),
        GridSettings::coarse(),
        &NuclearModel::Point,
    )
    .unwrap();
    assert_eq!(
        point.state.energy_total().to_bits(),
        explicit.state.energy_total().to_bits()
    );
    let limit = run_with_nuclei(
        &ctx,
        &mol,
        &basis,
        settings(false),
        Spin::Restricted,
        Box::new(Pbe0),
        GridSettings::coarse(),
        &gaussian_model(&mol, 1e-6),
    )
    .unwrap();
    assert!((point.state.energy_total() - limit.state.energy_total()).abs() < 1e-9);
    let evaluate = |threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let ctx = Ctx::new();
                let got = run_with_nuclei(
                    &ctx,
                    &mol,
                    &basis,
                    settings(false),
                    Spin::Restricted,
                    Box::new(Pbe0),
                    GridSettings::coarse(),
                    &nuclei,
                )
                .unwrap();
                [
                    got.state.energy_total(),
                    got.xc_energy,
                    got.integrated_electrons,
                ]
                .map(f64::to_bits)
            })
    };
    let serial = evaluate(1);
    assert_eq!(serial, evaluate(2));
    assert_eq!(serial, evaluate(8));
}

#[test]
fn gaussian_ks_validates_nuclei_before_grid_and_obeys_combined_admission() {
    let (mol, basis) = system("He", 1);
    let nuclei = gaussian_model(&mol, 0.2);
    let ctx = Ctx::new();
    let grid = GridSettings::coarse();
    let plan = work_plan_with_nuclei(
        &ctx,
        &mol,
        &basis,
        settings(false),
        Spin::Restricted,
        grid,
        &nuclei,
    )
    .unwrap();
    let small = Ctx::new().with_memory_limit(plan.memory_bytes - 1);
    assert_eq!(
        run_with_nuclei(
            &small,
            &mol,
            &basis,
            settings(false),
            Spin::Restricted,
            Box::new(Pbe0),
            grid,
            &nuclei
        )
        .unwrap_err()
        .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(small.memory().used(), 0);
    let admitted = Ctx::new().with_memory_limit(plan.memory_bytes);
    let got = run_with_nuclei(
        &admitted,
        &mol,
        &basis,
        settings(false),
        Spin::Restricted,
        Box::new(Pbe0),
        grid,
        &nuclei,
    )
    .unwrap();
    drop(got);
    assert_eq!(admitted.memory().used(), 0);
    let wrong = NuclearModel::Gaussian(
        GaussianNuclei::from_rms_radii(&[qemicore_common::units::Length::bohr(0.1); 2]).unwrap(),
    );
    let zero = Ctx::new().with_memory_limit(0);
    assert_eq!(
        run_with_nuclei(
            &zero,
            &mol,
            &basis,
            settings(false),
            Spin::Restricted,
            Box::new(Pbe0),
            grid,
            &wrong
        )
        .unwrap_err()
        .code(),
        "INVALID_INPUT"
    );
    ctx.cancel_token().cancel();
    assert_eq!(
        run_with_nuclei(
            &ctx,
            &mol,
            &basis,
            settings(false),
            Spin::Restricted,
            Box::new(Pbe0),
            grid,
            &nuclei
        )
        .unwrap_err()
        .code(),
        "CANCELLED"
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn polyatomic_and_radical_gga_hybrids_reconstruct_nontrivial_occupied_spaces() {
    for (atoms, mult, spin, which) in [
        (
            vec![
                ("O", [0.0, 0.0, 0.0]),
                ("H", [0.0, 1.4, 1.1]),
                ("H", [0.0, -1.4, 1.1]),
            ],
            1,
            Spin::Restricted,
            2,
        ),
        (
            vec![("C", [0.0, 0.0, 0.0]), ("H", [0.0, 0.0, 2.1])],
            2,
            Spin::Unrestricted,
            1,
        ),
    ] {
        let mol = Molecule::new(
            atoms
                .into_iter()
                .map(|(symbol, p)| Atom::new(symbol, Point::bohr(p[0], p[1], p[2])).unwrap())
                .collect(),
            0,
            mult,
        )
        .unwrap();
        let basis = BasisSet::build("STO-3G", &mol).unwrap();
        let ctx = Ctx::new();
        let a = run(
            &ctx,
            &mol,
            &basis,
            settings(false),
            spin,
            functional(which),
            GridSettings::coarse(),
        )
        .unwrap();
        verify(&ctx, &mol, &basis, &a, which);
        let b = run(
            &ctx,
            &mol,
            &basis,
            settings(true),
            spin,
            functional(which),
            GridSettings::coarse(),
        )
        .unwrap();
        verify(&ctx, &mol, &basis, &b, which);
        assert!((a.state.energy_total() - b.state.energy_total()).abs() < 1e-8);
    }
}

#[test]
fn native_grid_refinement_retains_diagnostics_without_claiming_an_error_bound() {
    let (mol, basis) = system("He", 1);
    let ctx = Ctx::new();
    let coarse = run(
        &ctx,
        &mol,
        &basis,
        settings(false),
        Spin::Restricted,
        Box::new(Pbe0),
        GridSettings::coarse(),
    )
    .unwrap();
    let fine = run(
        &ctx,
        &mol,
        &basis,
        settings(false),
        Spin::Restricted,
        Box::new(Pbe0),
        GridSettings {
            prune: false,
            ..GridSettings::fine()
        },
    )
    .unwrap();
    assert!(fine.points > coarse.points);
    assert!((coarse.state.energy_total() - fine.state.energy_total()).abs() < 1e-5);
    assert!((fine.integrated_electrons - 2.0).abs() < 1e-7);
    assert!(fine.uncertainty_omission.contains("grid"));
}

#[test]
fn cancellation_inside_restricted_and_unrestricted_iterations_releases_grid_and_hamiltonian() {
    use qemicore_common::ctx::{Detail, Progress, ProgressSink};
    struct CancelOnIteration(Ctx);
    impl ProgressSink for CancelOnIteration {
        fn emit(&self, progress: &Progress) {
            if matches!(progress.detail, Detail::ScfIteration { .. }) {
                self.0.cancel_token().cancel();
            }
        }
    }
    for (symbol, mult, spin) in [("He", 1, Spin::Restricted), ("Li", 2, Spin::Unrestricted)] {
        let (mol, basis) = system(symbol, mult);
        let base = Ctx::new();
        let ctx = base
            .clone()
            .with_progress(std::sync::Arc::new(CancelOnIteration(base)));
        assert_eq!(
            run(
                &ctx,
                &mol,
                &basis,
                settings(false),
                spin,
                Box::new(Pbe0),
                GridSettings::coarse()
            )
            .unwrap_err()
            .code(),
            "CANCELLED"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn exact_exchange_limit_recovers_native_hf_and_empty_beta_is_supported() {
    for (symbol, mult, spin) in [("He", 1, Spin::Restricted), ("H", 2, Spin::Unrestricted)] {
        let (mol, basis) = system(symbol, mult);
        let ctx = Ctx::new();
        let got = run(
            &ctx,
            &mol,
            &basis,
            settings(false),
            spin,
            Box::new(ExchangeOnly(1.0)),
            GridSettings::coarse(),
        )
        .unwrap();
        let expected = if spin == Spin::Restricted {
            qemicore_scf::x2c::run_rhf(&ctx, &mol, &basis, settings(false))
                .unwrap()
                .energy_total()
        } else {
            assert_eq!(got.state.beta().n_occupied, 0);
            qemicore_scf::x2c::run_uhf(&ctx, &mol, &basis, settings(false))
                .unwrap()
                .energy_total()
        };
        assert!((got.state.energy_total() - expected).abs() < 1e-12);
    }
}

#[test]
fn combined_admission_covers_grid_storage_and_releases_on_success_and_failure() {
    let (mol, basis) = system("Li", 2);
    let grid = GridSettings::coarse();
    let plan = work_plan(
        &Ctx::new(),
        &mol,
        &basis,
        settings(true),
        Spin::Unrestricted,
        grid,
    )
    .unwrap();
    let ctx = Ctx::new().with_memory_limit(plan.memory_bytes);
    let got = run(
        &ctx,
        &mol,
        &basis,
        settings(true),
        Spin::Unrestricted,
        Box::new(Pbe0),
        grid,
    )
    .unwrap();
    assert!(got.points <= plan.max_points);
    let retained = ctx.memory().used();
    assert!(retained > 0);
    drop(got);
    assert_eq!(ctx.memory().used(), 0);
    let hf = qemicore_scf::x2c::run_uhf(&ctx, &mol, &basis, settings(true)).unwrap();
    // KS retains exactly the same Hamiltonian/state classes; no XC table or
    // molecular grid reservation survives the adapter's return.
    assert_eq!(ctx.memory().used(), retained);
    drop(hf);
    assert_eq!(ctx.memory().used(), 0);
    let low = Ctx::new().with_memory_limit(plan.memory_bytes - 1);
    assert_eq!(
        run(
            &low,
            &mol,
            &basis,
            settings(true),
            Spin::Unrestricted,
            Box::new(Pbe0),
            grid
        )
        .unwrap_err()
        .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(low.memory().used(), 0);
    let limited = Settings {
        max_iterations: 1,
        ..settings(false)
    };
    assert_eq!(
        run(
            &ctx,
            &mol,
            &basis,
            limited,
            Spin::Unrestricted,
            Box::new(Pbe0),
            grid
        )
        .unwrap_err()
        .code(),
        "SCF_NO_CONV"
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn invalid_grid_spin_exchange_and_cancellation_are_typed() {
    let (mol, basis) = system("H", 2);
    let ctx = Ctx::new();
    assert!(
        work_plan(
            &ctx,
            &mol,
            &basis,
            settings(false),
            Spin::Restricted,
            GridSettings::coarse()
        )
        .is_err()
    );
    for grid in [
        GridSettings {
            radial: 0,
            ..GridSettings::coarse()
        },
        GridSettings {
            angular_degree: 42,
            ..GridSettings::coarse()
        },
    ] {
        assert!(
            work_plan(
                &ctx,
                &mol,
                &basis,
                settings(false),
                Spin::Unrestricted,
                grid
            )
            .is_err()
        );
    }
    for fraction in [f64::NAN, f64::INFINITY, -0.1, 1.1] {
        assert!(
            run(
                &ctx,
                &mol,
                &basis,
                settings(false),
                Spin::Unrestricted,
                Box::new(ExchangeOnly(fraction)),
                GridSettings::coarse()
            )
            .is_err()
        );
    }
    ctx.cancel_token().cancel();
    assert_eq!(
        run(
            &ctx,
            &mol,
            &basis,
            settings(false),
            Spin::Unrestricted,
            Box::new(Pbe),
            GridSettings::coarse()
        )
        .unwrap_err()
        .code(),
        "CANCELLED"
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn energies_densities_and_grid_diagnostics_are_bitwise_thread_deterministic() {
    for (symbol, mult, spin) in [("He", 1, Spin::Restricted), ("Li", 2, Spin::Unrestricted)] {
        let (mol, basis) = system(symbol, mult);
        for direct in [false, true] {
            let mut reference = None;
            for threads in [1, 2, 8] {
                let bits = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap()
                    .install(|| {
                        let ctx = Ctx::new();
                        let got = run(
                            &ctx,
                            &mol,
                            &basis,
                            settings(direct),
                            spin,
                            Box::new(Pbe0),
                            GridSettings::coarse(),
                        )
                        .unwrap();
                        let mut values = vec![
                            got.state.energy_total().to_bits(),
                            got.state.residual().to_bits(),
                            got.xc_energy.to_bits(),
                            got.integrated_electrons.to_bits(),
                        ];
                        for channel in [got.state.alpha(), got.state.beta()] {
                            values.extend(channel.orbital_energies.iter().map(|x| x.to_bits()));
                            let n = basis.n_functions();
                            for i in 0..n {
                                for j in 0..n {
                                    values.push(channel.density.get(i, j).to_bits());
                                    values.push(channel.coefficients.get(i, j).to_bits());
                                }
                            }
                        }
                        values
                    });
                if let Some(r) = &reference {
                    assert_eq!(&bits, r);
                } else {
                    reference = Some(bits);
                }
            }
        }
    }
}
