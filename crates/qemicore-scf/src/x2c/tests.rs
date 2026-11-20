use super::*;
use qemicore_basis::Shell;
use qemicore_ints::{Derivative, IntegralEngine, MdEngine, Screening};
use qemicore_mol::{Atom, Point};

fn molecule(symbols: &[(&str, [f64; 3])]) -> (Molecule, BasisSet) {
    let mol = Molecule::new(
        symbols
            .iter()
            .map(|(symbol, p)| Atom::new(symbol, Point::bohr(p[0], p[1], p[2])).unwrap())
            .collect(),
        0,
        1,
    )
    .unwrap();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    (mol, basis)
}

fn hydrogen() -> (Molecule, BasisSet) {
    molecule(&[("H", [0.0, 0.0, -0.7]), ("H", [0.0, 0.0, 0.7])])
}

fn water() -> (Molecule, BasisSet) {
    molecule(&[
        ("O", [0.0, 0.0, 0.0]),
        ("H", [1.4, 0.0, 1.1]),
        ("H", [-1.4, 0.0, 1.1]),
    ])
}

fn tight() -> Settings {
    Settings {
        convergence: 1e-11,
        ..Settings::default()
    }
}

#[test]
fn helium_one_ao_matches_independent_closed_form_energy() {
    let ctx = Ctx::new();
    let (mol, basis) = molecule(&[("He", [0.0; 3])]);
    let got = run_rhf(&ctx, &mol, &basis, tight()).unwrap();
    let eri = MdEngine
        .eri_dense(&ctx, &basis, Screening::default(), Derivative::Value)
        .unwrap();
    let s = got.hamiltonian.overlap.get(0, 0);
    let h = got.hamiltonian.hcore.get(0, 0);
    assert!((got.energy_total() - (2.0 * h / s + eri[0] / (s * s))).abs() < 1e-11);
    assert!((got.orbital_energies()[0] - (h / s + eri[0] / (s * s))).abs() < 1e-11);
    assert!((got.density().get(0, 0) - 2.0 / s).abs() < 1e-12);
    assert_eq!(got.n_occupied(), 1);
    assert!(got.energy_nuclear().abs() < 1e-15);
    assert_eq!(got.hamiltonian.expansion.basis().n_functions(), 3);
    assert_eq!(got.budget().terms.len(), 1);
    assert_eq!(got.budget().terms[0].basis, ConfidenceBasis::Heuristic);
}

// Reconstruct the energy and Fock matrix by explicit four-index contractions,
// independent of the SCF Fock builder and energy contraction helpers.
fn verify_state(ctx: &Ctx, basis: &BasisSet, got: &Rhf<'_>) {
    let n = basis.n_functions();
    let eri = MdEngine
        .eri_dense(ctx, basis, Screening::default(), Derivative::Value)
        .unwrap();
    let p = got.density();
    let h = &got.hamiltonian.hcore;
    let mut f = h.clone();
    let mut energy = 0.0;
    for i in 0..n {
        for j in 0..n {
            let mut g = 0.0;
            for k in 0..n {
                for l in 0..n {
                    g += p.get(k, l)
                        * (eri[((i * n + j) * n + k) * n + l]
                            - 0.5 * eri[((i * n + k) * n + j) * n + l]);
                }
            }
            f.set(i, j, h.get(i, j) + g);
            energy += p.get(i, j) * (h.get(i, j) + 0.5 * g);
        }
    }
    assert!((energy - got.energy_electronic()).abs() < 1e-9);
    assert!((got.energy_total() - energy - got.energy_nuclear()).abs() < 1e-9);
    let c = got.coefficients();
    let fc = f.matmul(c).unwrap();
    let sc = got.hamiltonian.overlap.matmul(c).unwrap();
    for i in 0..n {
        for j in 0..n {
            assert!((fc.get(i, j) - sc.get(i, j) * got.orbital_energies()[j]).abs() < 1e-8);
        }
    }
    let metric = c.transpose().matmul(&sc).unwrap();
    for i in 0..n {
        for j in 0..n {
            assert!((metric.get(i, j) - if i == j { 1.0 } else { 0.0 }).abs() < 1e-10);
        }
    }
    assert!(got.residual() < tight().convergence);
    assert!(got.hamiltonian.metric_residual < 1e-8);
}

#[test]
fn dense_and_direct_solve_the_same_recontracted_multioccupied_hamiltonian() {
    let ctx = Ctx::new();
    for (mol, basis) in [hydrogen(), water()] {
        let dense = run_rhf(&ctx, &mol, &basis, tight()).unwrap();
        let direct = run_rhf(
            &ctx,
            &mol,
            &basis,
            Settings {
                direct: true,
                ..tight()
            },
        )
        .unwrap();
        verify_state(&ctx, &basis, &dense);
        verify_state(&ctx, &basis, &direct);
        assert!((dense.energy_total() - direct.energy_total()).abs() < 1e-10);
        assert!(
            dense
                .density()
                .axpy(-1.0, direct.density())
                .unwrap()
                .max_abs()
                < 1e-9
        );
        assert!((dense.energy_nuclear() - mol.nuclear_repulsion().unwrap()).abs() < 1e-14);
    }
}

#[test]
fn ordinary_rhf_is_unchanged_and_not_used_as_the_x2c_core() {
    let ctx = Ctx::new();
    let (mol, basis) = hydrogen();
    let ordinary = crate::rhf::run(&ctx, &mol, &basis, &MdEngine, ScfSettings::default()).unwrap();
    let got = run_rhf(&ctx, &mol, &basis, tight()).unwrap();
    assert!((got.energy_total() - ordinary.energy_total).abs() > 1e-7);
    assert!((got.energy_total() - ordinary.energy_total).abs() < 1e-3);
    let repeated = crate::rhf::run(&ctx, &mol, &basis, &MdEngine, ScfSettings::default()).unwrap();
    assert_eq!(
        ordinary.energy_total.to_bits(),
        repeated.energy_total.to_bits()
    );
}

#[test]
fn invalid_settings_occupations_and_mutable_shells_are_refused() {
    let ctx = Ctx::new();
    let (mol, basis) = hydrogen();
    for settings in [
        Settings {
            convergence: f64::NAN,
            ..tight()
        },
        Settings {
            convergence: 0.0,
            ..tight()
        },
        Settings {
            linear_dependency_threshold: f64::INFINITY,
            ..tight()
        },
        Settings {
            max_iterations: 0,
            ..tight()
        },
        Settings {
            max_iterations: 257,
            ..tight()
        },
        Settings {
            diis_space: 1,
            ..tight()
        },
        Settings {
            diis_space: 17,
            ..tight()
        },
    ] {
        assert_eq!(
            run_rhf(&ctx, &mol, &basis, settings).unwrap_err().code(),
            "INVALID_INPUT"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
    let triplet = Molecule::new(mol.atoms.clone(), 0, 3).unwrap();
    assert!(run_rhf(&ctx, &triplet, &basis, tight()).is_err());
    let empty = Molecule::new(mol.atoms.clone(), 2, 1).unwrap();
    assert_eq!(
        run_rhf(&ctx, &empty, &basis, tight()).unwrap_err().code(),
        "INVALID_INPUT"
    );
    let mut broken = basis.clone();
    broken.shells[0].l = u32::MAX;
    assert_eq!(
        run_rhf(&ctx, &mol, &broken, tight()).unwrap_err().code(),
        "INVALID_INPUT"
    );
    broken = basis.clone();
    broken.shells[0].exponents.clear();
    assert_eq!(
        run_rhf(&ctx, &mol, &broken, tight()).unwrap_err().code(),
        "INVALID_INPUT"
    );
    broken.shells = vec![basis.shells[0].clone(); MAX_AOS + 1];
    assert_eq!(
        run_rhf(&ctx, &mol, &broken, tight()).unwrap_err().code(),
        "INVALID_INPUT"
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn fields_and_overlap_pruning_cannot_enter_the_reference_solver() {
    let ctx = Ctx::new();
    let (mol, mut basis) = molecule(&[("He", [0.0; 3])]);
    basis.shells = [1.0, 1.01]
        .into_iter()
        .map(|exponent| Shell::new(0, vec![exponent], &[1.0], mol.atoms[0].position, 0).unwrap())
        .collect();
    let h = point_nuclear_hamiltonian(&ctx, &mol, &basis).unwrap();
    let mut settings = scf_settings(tight());
    settings.electric_field[0] = 0.01;
    assert_eq!(
        prepare_x2c(&ctx, &mol, &basis, settings, 1, &h)
            .unwrap_err()
            .code(),
        "INVALID_INPUT"
    );
    let error = run_rhf(
        &ctx,
        &mol,
        &basis,
        Settings {
            linear_dependency_threshold: 1e-4,
            ..tight()
        },
    )
    .unwrap_err();
    assert_eq!(error.code(), "INVALID_INPUT");
    assert!(error.to_string().contains("pruning"));
}

#[test]
fn memory_is_retained_and_released_and_cancellation_is_typed() {
    let ctx = Ctx::new();
    let (mol, basis) = hydrogen();
    let got = run_rhf(&ctx, &mol, &basis, tight()).unwrap();
    assert!(ctx.memory().used() >= RESULT_BYTES);
    assert!(ctx.memory().used() < WORKSPACE_BYTES);
    drop(got);
    assert_eq!(ctx.memory().used(), 0);
    let limited = Ctx::new().with_memory_limit(WORKSPACE_BYTES);
    assert_eq!(
        run_rhf(&limited, &mol, &basis, tight()).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(limited.memory().used(), 0);
    ctx.cancel_token().cancel();
    assert_eq!(
        run_rhf(&ctx, &mol, &basis, tight()).unwrap_err().code(),
        "CANCELLED"
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn unconverged_state_is_not_returned_and_workspace_is_released() {
    let ctx = Ctx::new();
    let (mol, basis) = water();
    let error = run_rhf(
        &ctx,
        &mol,
        &basis,
        Settings {
            max_iterations: 1,
            ..tight()
        },
    )
    .unwrap_err();
    assert!(matches!(error, QError::ScfNoConvergence { .. }));
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn energy_density_and_orbitals_are_bitwise_thread_deterministic() {
    for direct in [false, true] {
        let evaluate = |threads| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| {
                    let ctx = Ctx::new();
                    let (mol, basis) = water();
                    let got = run_rhf(&ctx, &mol, &basis, Settings { direct, ..tight() }).unwrap();
                    std::iter::once(got.energy_total())
                        .chain(std::iter::once(got.residual()))
                        .chain(got.density().as_slice().iter().copied())
                        .chain(got.coefficients().as_slice().iter().copied())
                        .chain(got.orbital_energies().iter().copied())
                        .map(f64::to_bits)
                        .collect::<Vec<_>>()
                })
        };
        assert_eq!(evaluate(1), evaluate(2));
        assert_eq!(evaluate(1), evaluate(8));
    }
}

fn gaussian(mol: &Molecule, radius: f64) -> NuclearModel {
    NuclearModel::Gaussian(
        GaussianNuclei::from_rms_radii(&vec![
            qemicore_common::units::Length::bohr(radius);
            mol.atoms.len()
        ])
        .unwrap(),
    )
}

#[test]
fn gaussian_rhf_reconstructs_fock_and_energy_with_consistent_pair_model() {
    let ctx = Ctx::new();
    let (mol, basis) = water();
    let nuclei = gaussian(&mol, 0.3);
    let NuclearModel::Gaussian(model) = &nuclei else {
        unreachable!()
    };
    let expected = model.repulsion(&ctx, &mol).unwrap().as_hartree();
    assert!((expected - mol.nuclear_repulsion().unwrap()).abs() > 1e-12);
    let dense = run_rhf_with_nuclei(&ctx, &mol, &basis, tight(), &nuclei).unwrap();
    let direct = run_rhf_with_nuclei(
        &ctx,
        &mol,
        &basis,
        Settings {
            direct: true,
            ..tight()
        },
        &nuclei,
    )
    .unwrap();
    for got in [&dense, &direct] {
        verify_state(&ctx, &basis, got);
        assert_eq!(got.hamiltonian.nuclear_model, nuclei);
        assert_eq!(got.energy_nuclear().to_bits(), expected.to_bits());
    }
    assert!((dense.energy_total() - direct.energy_total()).abs() < 1e-9);
}

#[test]
fn gaussian_coincident_centers_have_finite_scf_pair_energy_without_self_terms() {
    let ctx = Ctx::new();
    let (mol, mut basis) = molecule(&[("H", [0.0; 3]), ("H", [0.0; 3])]);
    // One normalized original AO avoids a duplicated-center overlap singularity.
    basis.shells.truncate(1);
    let nuclei = gaussian(&mol, 0.5);
    let got = run_rhf_with_nuclei(&ctx, &mol, &basis, tight(), &nuclei).unwrap();
    let expected = 2.0 * (3.0 / std::f64::consts::PI).sqrt();
    assert!((got.energy_nuclear() - expected).abs() < 1e-14);
    verify_state(&ctx, &basis, &got);
    assert!(run_rhf(&ctx, &mol, &basis, tight()).is_err());
}

#[test]
fn gaussian_hf_spin_reductions_and_one_electron_limit() {
    let ctx = Ctx::new();
    let (mol, basis) = hydrogen();
    let nuclei = gaussian(&mol, 0.5);
    let r = run_rhf_with_nuclei(&ctx, &mol, &basis, tight(), &nuclei).unwrap();
    let u = run_uhf_with_nuclei(&ctx, &mol, &basis, tight(), &nuclei).unwrap();
    assert!((r.energy_total() - u.energy_total()).abs() < 1e-10);
    for convention in [
        crate::rohf::Convention::Roothaan,
        crate::rohf::Convention::Davidson,
    ] {
        let o = run_rohf_with_nuclei(&ctx, &mol, &basis, tight(), convention, &nuclei).unwrap();
        assert!((r.energy_total() - o.energy_total()).abs() < 1e-10);
        assert_eq!(o.hamiltonian.nuclear_model, nuclei);
        assert_eq!(o.energy_nuclear().to_bits(), r.energy_nuclear().to_bits());
    }
    let ion = Molecule::new(mol.atoms.clone(), 1, 2).unwrap();
    for direct in [false, true] {
        let settings = Settings { direct, ..tight() };
        let u = run_uhf_with_nuclei(&ctx, &ion, &basis, settings, &nuclei).unwrap();
        let o = run_rohf_with_nuclei(
            &ctx,
            &ion,
            &basis,
            settings,
            crate::rohf::Convention::Roothaan,
            &nuclei,
        )
        .unwrap();
        assert!((u.energy_total() - o.energy_total()).abs() < 1e-10);
        assert!((u.energy_electronic() - u.alpha().orbital_energies[0]).abs() < 1e-10);
        assert_eq!(u.hamiltonian.nuclear_model, nuclei);
        assert_eq!(u.beta().n_occupied, 0);
    }
}

#[test]
fn explicit_point_calls_are_bitwise_compatible_and_gaussians_have_point_limit() {
    let ctx = Ctx::new();
    let (mol, basis) = hydrogen();
    let point = run_rhf(&ctx, &mol, &basis, tight()).unwrap();
    let explicit = run_rhf_with_nuclei(&ctx, &mol, &basis, tight(), &NuclearModel::Point).unwrap();
    assert_eq!(
        point.energy_total().to_bits(),
        explicit.energy_total().to_bits()
    );
    assert_eq!(point.density().as_slice(), explicit.density().as_slice());
    let finite = run_rhf_with_nuclei(&ctx, &mol, &basis, tight(), &gaussian(&mol, 1e-6)).unwrap();
    assert!((finite.energy_total() - point.energy_total()).abs() < 1e-9);
    let u = run_uhf(&ctx, &mol, &basis, tight()).unwrap();
    let ue = run_uhf_with_nuclei(&ctx, &mol, &basis, tight(), &NuclearModel::Point).unwrap();
    assert_eq!(u.energy_total().to_bits(), ue.energy_total().to_bits());
    let o = run_rohf(
        &ctx,
        &mol,
        &basis,
        tight(),
        crate::rohf::Convention::Davidson,
    )
    .unwrap();
    let oe = run_rohf_with_nuclei(
        &ctx,
        &mol,
        &basis,
        tight(),
        crate::rohf::Convention::Davidson,
        &NuclearModel::Point,
    )
    .unwrap();
    assert_eq!(o.energy_total().to_bits(), oe.energy_total().to_bits());
}

#[test]
fn gaussian_scf_admission_refusals_and_cleanup() {
    let ctx = Ctx::new();
    let (mol, basis) = water();
    let nuclei = gaussian(&mol, 0.1);
    let plan =
        work_plan_with_nuclei(&ctx, &mol, &basis, tight(), ks::Spin::Restricted, &nuclei).unwrap();
    let admitted = Ctx::new().with_memory_limit(plan.memory_bytes);
    let got = run_rhf_with_nuclei(&admitted, &mol, &basis, tight(), &nuclei).unwrap();
    assert!(admitted.memory().used() >= RESULT_BYTES);
    drop(got);
    assert_eq!(admitted.memory().used(), 0);
    let limited = Ctx::new().with_memory_limit(WORKSPACE_BYTES);
    assert_eq!(
        run_rhf_with_nuclei(&limited, &mol, &basis, tight(), &nuclei)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(limited.memory().used(), 0);
    let wrong = gaussian(&hydrogen().0, 0.1);
    for spin in [ks::Spin::Restricted, ks::Spin::Unrestricted] {
        assert_eq!(
            work_plan_with_nuclei(&ctx, &mol, &basis, tight(), spin, &wrong)
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
    }
    assert_eq!(
        run_rhf_with_nuclei(
            &ctx,
            &mol,
            &basis,
            Settings {
                max_iterations: 1,
                ..tight()
            },
            &nuclei
        )
        .unwrap_err()
        .code(),
        "SCF_NO_CONV"
    );
    assert_eq!(ctx.memory().used(), 0);
    ctx.cancel_token().cancel();
    assert_eq!(
        run_uhf_with_nuclei(&ctx, &mol, &basis, tight(), &nuclei)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn gaussian_scf_is_bitwise_deterministic_across_threads() {
    let evaluate = |threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let ctx = Ctx::new();
                let (mol, basis) = hydrogen();
                let nuclei = gaussian(&mol, 0.5);
                let r = run_rhf_with_nuclei(&ctx, &mol, &basis, tight(), &nuclei).unwrap();
                let u = run_uhf_with_nuclei(&ctx, &mol, &basis, tight(), &nuclei).unwrap();
                let o = run_rohf_with_nuclei(
                    &ctx,
                    &mol,
                    &basis,
                    tight(),
                    crate::rohf::Convention::Roothaan,
                    &nuclei,
                )
                .unwrap();
                [
                    r.energy_total(),
                    u.energy_total(),
                    o.energy_total(),
                    r.energy_nuclear(),
                ]
                .into_iter()
                .chain(r.density().as_slice().iter().copied())
                .chain(u.alpha().density.as_slice().iter().copied())
                .map(f64::to_bits)
                .collect::<Vec<_>>()
            })
    };
    assert_eq!(evaluate(1), evaluate(2));
    assert_eq!(evaluate(1), evaluate(8));
}
