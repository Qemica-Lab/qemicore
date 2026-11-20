use super::*;
use crate::rohf::Convention;
use qemicore_basis::{
    Shell,
    ecp::{GaussianTerm, LocalEcp, ProjectorChannel, SemilocalEcp},
};
use qemicore_ints::{Derivative, IntegralEngine, MdEngine, OneElectronOperator, Screening};
use qemicore_mol::{Atom, Point};
use qemicore_tensor::dense::Matrix;

fn settings() -> Settings {
    Settings {
        convergence: 1e-11,
        max_iterations: 256,
        ..Settings::default()
    }
}

pub(super) fn fixture(charge: i32, mult: u32) -> (Molecule, BasisSet, SemilocalEcp) {
    let mol = Molecule::new(
        vec![
            Atom::new("Na", Point::bohr(0.1, -0.2, 0.3)).unwrap(),
            Atom::new("H", Point::bohr(1.4, 0.3, -0.2)).unwrap(),
        ],
        charge,
        mult,
    )
    .unwrap();
    let basis = BasisSet {
        name: "synthetic spin model".into(),
        shells: vec![
            Shell::new(0, vec![0.7], &[1.], mol.atoms[0].position, 0).unwrap(),
            Shell::new(0, vec![0.2], &[1.], mol.atoms[0].position, 0).unwrap(),
            Shell::new(0, vec![0.8], &[1.], mol.atoms[1].position, 1).unwrap(),
        ],
    };
    let ecp = SemilocalEcp::new(
        LocalEcp::new(11, 10, vec![GaussianTerm::new(0, 0.6, -0.15).unwrap()]).unwrap(),
        vec![
            ProjectorChannel::new(
                0,
                vec![
                    GaussianTerm::new(-2, 0.6, 0.03).unwrap(),
                    GaussianTerm::new(0, 256., 0.02).unwrap(),
                    GaussianTerm::new(0, 0.004, 0.001).unwrap(),
                ],
            )
            .unwrap(),
        ],
    )
    .unwrap();
    (mol, basis, ecp)
}

// Independent value engine and explicit four-index spin contraction, not the
// SCF Fock/energy helpers or dual Lagrangian. Also checks metric populations.
pub(super) fn reconstruct(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    terms: &analytic::Terms,
    densities: [&Matrix<f64>; 2],
    energy: f64,
) -> [Matrix<f64>; 2] {
    let s = MdEngine
        .one_electron(
            ctx,
            mol,
            basis,
            OneElectronOperator::Overlap,
            Derivative::Value,
        )
        .unwrap();
    let t = MdEngine
        .one_electron(
            ctx,
            mol,
            basis,
            OneElectronOperator::Kinetic,
            Derivative::Value,
        )
        .unwrap();
    let h = t.axpy(1., &terms.hamiltonian.attraction).unwrap();
    let eri = MdEngine
        .eri_dense(ctx, basis, Screening { threshold: 0. }, Derivative::Value)
        .unwrap();
    let n = basis.n_functions();
    let mut focks = [h.clone(), h.clone()];
    let mut expected = terms.hamiltonian.nuclear_repulsion;
    for (spin, p) in densities.iter().enumerate() {
        let mut number = 0.;
        for i in 0..n {
            for j in 0..n {
                number += p.get(i, j) * s.get(j, i);
                let mut g = 0.;
                for k in 0..n {
                    for l in 0..n {
                        g += (densities[0].get(k, l) + densities[1].get(k, l))
                            * eri[((i * n + j) * n + k) * n + l]
                            - p.get(k, l) * eri[((i * n + k) * n + j) * n + l];
                    }
                }
                focks[spin].set(i, j, h.get(i, j) + g);
                expected += p.get(i, j) * (h.get(i, j) + 0.5 * g);
            }
        }
        let count = [
            terms.hamiltonian.occupation.alpha,
            terms.hamiltonian.occupation.beta,
        ][spin];
        assert!((number - f64::from(u32::try_from(count).unwrap())).abs() < 1e-9);
        let psp = p.matmul(&s).unwrap().matmul(p).unwrap();
        assert!(psp.axpy(-1., p).unwrap().max_abs() < 1e-9);
    }
    assert!((energy - expected).abs() < 1e-9, "{energy} != {expected}");
    focks
}

#[test]
fn mixed_spin_valence_models_reconstruct_energy_focks_and_shared_stationarity() {
    let (mol, basis, ecp) = fixture(-1, 2);
    let sites = [Site {
        atom: 0,
        potential: &ecp,
    }];
    let ctx = Ctx::new().with_memory_limit(128 << 20);
    assert!(analytic::terms(&ctx, &mol, &basis, &sites, analytic::Settings::default()).is_err());
    let u = run_uhf(&ctx, &mol, &basis, &sites, settings()).unwrap();
    assert_eq!((u.occupation().alpha, u.occupation().beta), (2, 1));
    assert_eq!(u.model().hamiltonian.removed_core_electrons, 10);
    assert_eq!(u.model().hamiltonian.effective_charges, [1, 1]);
    assert_eq!(mol.n_electrons().unwrap(), 13);
    assert_eq!(mol.atoms[0].z, 11);
    let fs = reconstruct(
        &ctx,
        &mol,
        &basis,
        u.model(),
        [&u.alpha().density, &u.beta().density],
        u.energy_total(),
    );
    let s = MdEngine
        .one_electron(
            &ctx,
            &mol,
            &basis,
            OneElectronOperator::Overlap,
            Derivative::Value,
        )
        .unwrap();
    for (channel, f) in [u.alpha(), u.beta()].into_iter().zip(&fs) {
        let fc = f.matmul(&channel.coefficients).unwrap();
        let sc = s.matmul(&channel.coefficients).unwrap();
        for i in 0..basis.n_functions() {
            for j in 0..channel.coefficients.cols() {
                assert!((fc.get(i, j) - sc.get(i, j) * channel.orbital_energies[j]).abs() < 1e-8);
            }
        }
    }
    let mut energies = Vec::new();
    for convention in [Convention::Roothaan, Convention::Davidson] {
        let r = run_rohf(&ctx, &mol, &basis, &sites, settings(), convention).unwrap();
        let fs = reconstruct(
            &ctx,
            &mol,
            &basis,
            r.model(),
            [r.density_alpha(), r.density_beta()],
            r.energy_total(),
        );
        let c = r.coefficients();
        let a = c.transpose().matmul(&fs[0]).unwrap().matmul(c).unwrap();
        let b = c.transpose().matmul(&fs[1]).unwrap().matmul(c).unwrap();
        // One closed, one open, one virtual: the three physical coupling blocks.
        assert!(b.get(0, 1).abs() < 1e-8);
        assert!(a.get(1, 2).abs() < 1e-8);
        assert!((a.get(0, 2) + b.get(0, 2)).abs() < 1e-8);
        assert_eq!(r.convention(), convention);
        assert_eq!(r.s_squared().to_bits(), 0.75_f64.to_bits());
        assert_eq!(r.budget().basis(), None);
        assert!(!r.budget().terms.is_empty());
        assert!(
            r.budget()
                .terms
                .iter()
                .all(|term| term.basis == ConfidenceBasis::Heuristic)
        );
        assert_eq!(r.budget().omitted.len(), 3);
        energies.push(r.energy_total());
    }
    assert!((energies[0] - energies[1]).abs() < 1e-9);
    assert!(u.energy_total() <= energies[0] + 1e-9);
    assert_eq!(u.budget().basis(), None);
    assert!(!u.budget().terms.is_empty());
    assert!(
        u.budget()
            .terms
            .iter()
            .all(|term| term.basis == ConfidenceBasis::Heuristic)
    );
    assert_eq!(u.budget().omitted.len(), 3);
    assert!((u.energy_total() - u.energy_electronic() - u.energy_ion()).abs() < 1e-12);
    assert!(u.s_squared().is_finite());
    assert_eq!(u.s_squared_exact().to_bits(), 0.75_f64.to_bits());
    assert!(u.spin_contamination() >= -1e-12);
    assert_eq!(ctx.memory().used(), RESULT_BYTES);
    drop(u);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn one_electron_cartesian_and_pure_spd_match_core_eigenvalue_without_self_interaction() {
    for pure in [false, true] {
        let (mol, mut basis, ecp) = fixture(1, 2);
        basis.shells = [(0, 0), (1, 1), (2, 0)]
            .into_iter()
            .map(|(l, atom)| {
                let mut shell = Shell::new(
                    l,
                    vec![0.7, 0.3],
                    &[0.8, 0.2],
                    mol.atoms[atom].position,
                    atom,
                )
                .unwrap();
                shell.pure = pure;
                shell
            })
            .collect();
        let sites = [Site {
            atom: 0,
            potential: &ecp,
        }];
        let ctx = Ctx::new().with_memory_limit(128 << 20);
        let u = run_uhf(&ctx, &mol, &basis, &sites, settings()).unwrap();
        let prep = prepare_model(
            &ctx,
            &mol,
            &basis,
            scf_settings(settings()),
            &u.model().hamiltonian,
        )
        .unwrap();
        let (e, _) = diagonalize(&ctx, &prep.h_core, &prep.x).unwrap();
        assert!((u.energy_total() - u.energy_ion() - e[0]).abs() < 1e-9);
        assert_eq!(u.beta().n_occupied, 0);
        assert_eq!(u.beta().density.max_abs().to_bits(), 0.0_f64.to_bits());
        reconstruct(
            &ctx,
            &mol,
            &basis,
            u.model(),
            [&u.alpha().density, &u.beta().density],
            u.energy_total(),
        );
        for convention in [Convention::Roothaan, Convention::Davidson] {
            let r = run_rohf(&ctx, &mol, &basis, &sites, settings(), convention).unwrap();
            assert!((r.energy_total() - u.energy_total()).abs() < 1e-9);
            assert_eq!(r.density_beta().max_abs().to_bits(), 0.0_f64.to_bits());
        }
    }
}

#[test]
fn closed_shell_reduces_to_wider_rhf_and_polarized_models_keep_empty_beta() {
    for mult in [1, 3] {
        let (mol, basis, ecp) = fixture(0, mult);
        let sites = [Site {
            atom: 0,
            potential: &ecp,
        }];
        let ctx = Ctx::new();
        let u = run_uhf(&ctx, &mol, &basis, &sites, settings()).unwrap();
        for convention in [Convention::Roothaan, Convention::Davidson] {
            let r = run_rohf(&ctx, &mol, &basis, &sites, settings(), convention).unwrap();
            assert!((r.energy_total() - u.energy_total()).abs() < 1e-9);
            reconstruct(
                &ctx,
                &mol,
                &basis,
                r.model(),
                [r.density_alpha(), r.density_beta()],
                r.energy_total(),
            );
        }
        if mult == 1 {
            let r = crate::rhf::analytic_model::wide::run(&ctx, &mol, &basis, &sites, settings())
                .unwrap();
            assert!((r.scf.energy_total - u.energy_total()).abs() < 1e-9);
            assert_eq!(u.alpha().density.as_slice(), u.beta().density.as_slice());
        } else {
            assert_eq!(u.occupation().beta, 0);
            assert_eq!(u.beta().density.max_abs().to_bits(), 0.0_f64.to_bits());
        }
    }
}

#[test]
fn worker_and_site_order_preserve_model_reference_bits() {
    let (mol, basis, ecp) = fixture(-1, 2);
    let hydrogen = SemilocalEcp::new(LocalEcp::new(1, 0, vec![]).unwrap(), vec![]).unwrap();
    let sites = [
        Site {
            atom: 0,
            potential: &ecp,
        },
        Site {
            atom: 1,
            potential: &hydrogen,
        },
    ];
    let mut expected = None;
    for workers in [1, 2, 8] {
        rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap()
            .install(|| {
                let ctx = Ctx::new();
                for order in [&sites[..], &[sites[1], sites[0]][..]] {
                    let u = run_uhf(&ctx, &mol, &basis, order, settings()).unwrap();
                    let r = run_rohf(&ctx, &mol, &basis, order, settings(), Convention::Davidson)
                        .unwrap();
                    let bits: Vec<_> = [
                        u.energy_total(),
                        r.energy_total(),
                        u.residual(),
                        r.residual(),
                    ]
                    .into_iter()
                    .chain(u.alpha().density.as_slice().iter().copied())
                    .chain(u.beta().density.as_slice().iter().copied())
                    .chain(r.coefficients().as_slice().iter().copied())
                    .map(f64::to_bits)
                    .collect();
                    if let Some(expected) = &expected {
                        assert_eq!(&bits, expected);
                    } else {
                        expected = Some(bits);
                    }
                    assert_eq!(u.model().refinement, r.model().refinement);
                }
                assert_eq!(ctx.memory().used(), 0);
            });
    }
}

#[test]
fn invalid_controls_occupations_rank_and_nonconvergence_release_admission() {
    let (mol, basis, ecp) = fixture(-1, 2);
    let sites = [Site {
        atom: 0,
        potential: &ecp,
    }];
    let ctx = Ctx::new();
    for bad in [
        Settings {
            convergence: f64::NAN,
            ..settings()
        },
        Settings {
            convergence: 1e-13,
            ..settings()
        },
        Settings {
            max_iterations: 0,
            ..settings()
        },
        Settings {
            max_iterations: 257,
            ..settings()
        },
        Settings {
            linear_dependency_threshold: 0.,
            ..settings()
        },
        Settings {
            diis_space: 1,
            ..settings()
        },
        Settings {
            diis_space: 17,
            ..settings()
        },
    ] {
        assert_eq!(
            run_uhf(&ctx, &mol, &basis, &sites, bad).unwrap_err().code(),
            "INVALID_INPUT"
        );
        assert_eq!(
            run_rohf(&ctx, &mol, &basis, &sites, bad, Convention::Roothaan)
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
    let limited = Settings {
        max_iterations: 1,
        ..settings()
    };
    assert_eq!(
        run_uhf(&ctx, &mol, &basis, &sites, limited)
            .unwrap_err()
            .code(),
        "SCF_NO_CONV"
    );
    assert_eq!(
        run_rohf(&ctx, &mol, &basis, &sites, limited, Convention::Roothaan)
            .unwrap_err()
            .code(),
        "SCF_NO_CONV"
    );
    let rank = BasisSet {
        name: "rank one".into(),
        shells: vec![basis.shells[0].clone(); 3],
    };
    assert!(run_uhf(&ctx, &mol, &rank, &sites, settings()).is_err());
    assert!(run_rohf(&ctx, &mol, &rank, &sites, settings(), Convention::Roothaan).is_err());
    let small = BasisSet {
        name: "too small".into(),
        shells: vec![basis.shells[0].clone()],
    };
    assert!(run_uhf(&ctx, &mol, &small, &sites, settings()).is_err());
    let (empty, basis, _) = fixture(2, 1);
    assert!(run_uhf(&ctx, &empty, &basis, &sites, settings()).is_err());
    assert!(
        run_rohf(
            &ctx,
            &empty,
            &basis,
            &sites,
            settings(),
            Convention::Roothaan
        )
        .is_err()
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn retained_memory_short_admission_and_cancellation_are_explicit() {
    let (mol, basis, ecp) = fixture(1, 2);
    let sites = [Site {
        atom: 0,
        potential: &ecp,
    }];
    for limit in [1, WORKSPACE_BYTES + RESULT_BYTES - 1] {
        let ctx = Ctx::new().with_memory_limit(limit);
        assert_eq!(
            run_uhf(&ctx, &mol, &basis, &sites, settings())
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(
            run_rohf(&ctx, &mol, &basis, &sites, settings(), Convention::Roothaan)
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
    let ctx = Ctx::new().with_memory_limit(128 << 20);
    let u = run_uhf(&ctx, &mol, &basis, &sites, settings()).unwrap();
    let r = run_rohf(&ctx, &mol, &basis, &sites, settings(), Convention::Roothaan).unwrap();
    assert_eq!(ctx.memory().used(), 2 * RESULT_BYTES);
    drop(u);
    assert_eq!(ctx.memory().used(), RESULT_BYTES);
    drop(r);
    assert_eq!(ctx.memory().used(), 0);
    ctx.cancel_token().cancel();
    assert_eq!(
        run_uhf(&ctx, &mol, &basis, &sites, settings())
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(
        run_rohf(&ctx, &mol, &basis, &sites, settings(), Convention::Roothaan)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(ctx.memory().used(), 0);
}
