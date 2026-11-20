use super::super::tests::{model_fixture, move_model};
use super::*;
use crate::rhf::{self, analytic_model as rhf_model};
use qemicore_basis::ecp::{LocalEcp, SemilocalEcp};
use qemicore_common::schema::error_term::ConfidenceBasis;
use qemicore_ints::relativistic::semilocal;
use rhf_model::Settings;

fn scf_settings() -> Settings {
    Settings {
        convergence: 1e-11,
        max_iterations: 200,
        ..Settings::default()
    }
}

#[test]
fn rhf_matches_reference_preserves_core_and_local_only_bits() {
    let (mol, basis, potential) = model_fixture();
    let local = SemilocalEcp::new(LocalEcp::new(11, 10, vec![]).unwrap(), vec![]).unwrap();
    let ctx = Ctx::new().with_memory_limit(32 << 20);
    for (potential, local_only) in [(&potential, false), (&local, true)] {
        let sites = [Site { atom: 0, potential }];
        let got = rhf_model::run(&ctx, &mol, &basis, &sites, scf_settings()).unwrap();
        let want = rhf::run_model(
            &ctx,
            &mol,
            &basis,
            &sites,
            rhf::ModelSettings {
                convergence: 1e-11,
                max_iterations: 200,
                ..rhf::ModelSettings::default()
            },
        )
        .unwrap();
        assert!((got.scf.energy_total - want.scf.energy_total).abs() < 1e-10);
        for (a, b) in got
            .scf
            .density
            .as_slice()
            .iter()
            .zip(want.scf.density.as_slice())
        {
            assert!((a - b).abs() < 1e-10);
        }
        assert_eq!(got.scf.n_occupied, 1);
        assert_eq!(got.model.hamiltonian.effective_charges, [1, 1]);
        assert_eq!(got.model.hamiltonian.removed_core_electrons, 10);
        assert_eq!(got.scf.budget.basis(), Some(ConfidenceBasis::Heuristic));
        assert!(got.scf.stability.is_none());
        if local_only {
            assert_eq!(
                got.scf.energy_total.to_bits(),
                want.scf.energy_total.to_bits()
            );
            assert_eq!(got.scf.density.as_slice(), want.scf.density.as_slice());
            assert!(got.model.refinement.is_empty());
        }
        assert_eq!(ctx.memory().used(), 0);
    }
    assert_eq!(mol.atoms[0].z, 11);
    assert_eq!(mol.n_electrons().unwrap(), 12);
    // All-electron assembly is also identical between the explicit model APIs.
    let mut hydrogen = mol.clone();
    hydrogen.atoms[0].z = 1;
    let got = rhf_model::run(&ctx, &hydrogen, &basis, &[], scf_settings()).unwrap();
    let want = rhf::run_model(
        &ctx,
        &hydrogen,
        &basis,
        &[],
        rhf::ModelSettings {
            convergence: 1e-11,
            max_iterations: 200,
            ..rhf::ModelSettings::default()
        },
    )
    .unwrap();
    assert_eq!(
        got.scf.energy_total.to_bits(),
        want.scf.energy_total.to_bits()
    );
}

#[test]
fn full_gradient_matches_energy_differences_directional_and_translation() {
    let (mol, basis, potential) = model_fixture();
    let sites = [Site {
        atom: 0,
        potential: &potential,
    }];
    let ctx = Ctx::new().with_memory_limit(32 << 20);
    let settings = analytic::DirectionalSettings::default();
    let got = gradient(&ctx, &mol, &basis, &sites, settings).unwrap();
    let forces = got.forces();
    let h = 2e-4;
    for atom in 0..mol.len() {
        for axis in 0..3 {
            let mut direction = vec![[0.; 3]; mol.len()];
            direction[atom][axis] = 1.;
            let (mp, bp) = move_model(&mol, &basis, &direction, h);
            let (mm, bm) = move_model(&mol, &basis, &direction, -h);
            let plus = rhf_model::run(&ctx, &mp, &bp, &sites, scf_settings()).unwrap();
            let minus = rhf_model::run(&ctx, &mm, &bm, &sites, scf_settings()).unwrap();
            let fd = (plus.scf.energy_total - minus.scf.energy_total) / (2. * h);
            assert!(
                (got.gradient[atom][axis] - fd).abs() < 1e-6,
                "({atom},{axis}): {} vs {fd}",
                got.gradient[atom][axis]
            );
            assert_eq!(
                forces[atom][axis].to_bits(),
                (-got.gradient[atom][axis]).to_bits()
            );
            assert!(got.energy_consistency_change[atom][axis] < 1e-9);
            assert_eq!(got.refinement[atom][axis][0].radial_order, 192);
        }
    }
    let direction = [[0.2, -0.3, 0.4], [-0.1, 0.6, -0.2]];
    let along = directional(&ctx, &mol, &basis, &sites, &direction, settings).unwrap();
    let dot: f64 = got
        .gradient
        .iter()
        .flatten()
        .zip(direction.iter().flatten())
        .map(|(g, d)| g * d)
        .sum();
    assert!((along.derivative - dot).abs() < 1e-10);
    for axis in 0..3 {
        assert!((got.gradient[0][axis] + got.gradient[1][axis]).abs() < 1e-10);
    }
    assert!(
        got.reference
            .model
            .refinement
            .iter()
            .all(|r| r.derivative.is_none())
    );
    let reference = super::super::model_gradient(
        &ctx,
        &mol,
        &basis,
        &sites,
        semilocal::DirectionalSettings::default(),
    )
    .unwrap();
    for (a, b) in got
        .gradient
        .iter()
        .flatten()
        .zip(reference.gradient.iter().flatten())
    {
        assert!((a - b).abs() < 1e-10);
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn workers_and_site_order_preserve_gradient_and_reference_bits() {
    let (mol, basis, potential) = model_fixture();
    let second = SemilocalEcp::new(LocalEcp::new(1, 0, vec![]).unwrap(), vec![]).unwrap();
    let mut sites = [
        Site {
            atom: 0,
            potential: &potential,
        },
        Site {
            atom: 1,
            potential: &second,
        },
    ];
    let ctx = Ctx::new().with_memory_limit(32 << 20);
    let mut expected = None;
    for workers in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap();
        let got = pool
            .install(|| {
                gradient(
                    &ctx,
                    &mol,
                    &basis,
                    &sites,
                    analytic::DirectionalSettings::default(),
                )
            })
            .unwrap();
        let bits = got
            .gradient
            .iter()
            .flatten()
            .chain(got.reference.scf.density.as_slice())
            .chain(got.reference.model.hamiltonian.attraction.as_slice())
            .map(|x| x.to_bits())
            .collect::<Vec<_>>();
        let snapshot = (
            bits,
            got.refinement,
            got.reference.model.refinement,
            got.reference.scf.energy_total.to_bits(),
        );
        if let Some(expected) = &expected {
            assert_eq!(&snapshot, expected);
        } else {
            expected = Some(snapshot);
        }
        sites.reverse();
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn cartesian_and_pure_spd_energy_differences_require_pulay() {
    let (mol, base, potential) = model_fixture();
    let sites = [Site {
        atom: 0,
        potential: &potential,
    }];
    let direction = [[0.2, -0.1, 0.3], [-0.3, 0.4, -0.2]];
    let settings = analytic::DirectionalSettings::default();
    let ctx = Ctx::new().with_memory_limit(32 << 20);
    for pure in [false, true] {
        let mut basis = base.clone();
        for l in [1, 2] {
            let mut shell =
                qemicore_basis::Shell::new(l, vec![0.6], &[1.], mol.atoms[1].position, 1).unwrap();
            shell.pure = pure;
            basis.shells.push(shell);
        }
        let got = directional(&ctx, &mol, &basis, &sites, &direction, settings).unwrap();
        let h = 2e-4;
        let (mp, bp) = move_model(&mol, &basis, &direction, h);
        let (mm, bm) = move_model(&mol, &basis, &direction, -h);
        let plus = rhf_model::run(&ctx, &mp, &bp, &sites, scf_settings()).unwrap();
        let minus = rhf_model::run(&ctx, &mm, &bm, &sites, scf_settings()).unwrap();
        let fd = (plus.scf.energy_total - minus.scf.energy_total) / (2. * h);
        assert!(
            (got.derivative - fd).abs() < 1e-6,
            "pure={pure}: {} vs {fd}",
            got.derivative
        );
        let terms =
            analytic::directional_terms(&ctx, &mol, &basis, &sites, &direction, settings).unwrap();
        assert_eq!(
            got.reference.model.hamiltonian.attraction.as_slice(),
            terms.hamiltonian.hamiltonian.attraction.as_slice()
        );
        for (a, b) in got.reference.model.refinement.iter().zip(&terms.refinement) {
            assert_eq!(a.radial_order, b.radial_order);
            assert_eq!(a.value, b.value);
        }
        let zero = qemicore_tensor::dense::Matrix::zeros(basis.n_functions(), basis.n_functions());
        let without = qemicore_ints::autodiff::rhf_model_lagrangian(
            &ctx,
            &mol,
            &basis,
            &got.reference.scf.density,
            &zero,
            &direction,
            &terms.hamiltonian,
        )
        .unwrap();
        assert!((without.derivative - got.derivative).abs() > 1e-4);
        assert!(got.energy_consistency_change < 1e-9);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn component_guard_rejects_forged_hamiltonian_mesh_and_energy() {
    let (mol, basis, potential) = model_fixture();
    let sites = [Site {
        atom: 0,
        potential: &potential,
    }];
    let ctx = Ctx::new();
    let settings = analytic::DirectionalSettings::default();
    let direction = [[1., 0., 0.], [0.; 3]];
    let mut terms = analytic::directional_terms_on_finest_mesh(
        &ctx, &mol, &basis, &sites, &direction, settings,
    )
    .unwrap();
    let mut reference = model_reference(&ctx, &mol, &basis, &terms).unwrap();
    for mutation in 0..9 {
        let saved = reference.model.hamiltonian.clone();
        let reports = reference.model.refinement.clone();
        match mutation {
            0 => reference.model.hamiltonian.attraction.set(0, 0, 0.),
            1 => reference.model.hamiltonian.nuclear_repulsion += 1.,
            2 => reference.model.hamiltonian.occupation.alpha += 1,
            3 => reference.model.hamiltonian.removed_core_electrons = 0,
            4 => reference.model.hamiltonian.effective_charges[0] = 2,
            5 => reference.model.refinement[0].radial_order = 96,
            6 => reference.model.refinement[0].comparison_order = 1,
            7 => reference.model.refinement[0].value.terms[0].change += 1.,
            _ => reference.model.refinement.clear(),
        }
        assert!(
            matches!(contract(&ctx,&mol,&basis,&reference,&direction,&terms),
            Err(QError::Numeric { operation, .. }) if operation == "model RHF component consistency")
        );
        reference.model.hamiltonian = saved;
        reference.model.refinement = reports;
    }
    let derivative = terms.refinement[0].derivative.take();
    assert!(contract(&ctx, &mol, &basis, &reference, &direction, &terms).is_err());
    terms.refinement[0].derivative = derivative;
    reference.scf.energy_total += 1.;
    assert!(
        matches!(contract(&ctx,&mol,&basis,&reference,&direction,&terms),
        Err(QError::Numeric { operation, .. }) if operation == "model RHF derivative energy consistency")
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn invalid_controls_and_nonconvergence_release() {
    let (mol, basis, potential) = model_fixture();
    let sites = [Site {
        atom: 0,
        potential: &potential,
    }];
    let ctx = Ctx::new().with_memory_limit(32 << 20);
    for bad in [
        Settings {
            convergence: f64::NAN,
            ..scf_settings()
        },
        Settings {
            max_iterations: 0,
            ..scf_settings()
        },
        Settings {
            linear_dependency_threshold: 0.,
            ..scf_settings()
        },
        Settings {
            diis_space: 1,
            ..scf_settings()
        },
        Settings {
            radial: analytic::Settings {
                max_rounds: 0,
                ..analytic::Settings::default()
            },
            ..scf_settings()
        },
    ] {
        assert_eq!(
            rhf_model::run(&ctx, &mol, &basis, &sites, bad)
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
    assert_eq!(
        rhf_model::run(
            &ctx,
            &mol,
            &basis,
            &sites,
            Settings {
                max_iterations: 1,
                ..scf_settings()
            }
        )
        .unwrap_err()
        .code(),
        "SCF_NO_CONV"
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn occupations_rank_domain_budget_and_cancellation_release() {
    let (mol, basis, potential) = model_fixture();
    let sites = [Site {
        atom: 0,
        potential: &potential,
    }];
    let ctx = Ctx::new().with_memory_limit(32 << 20);
    let settings = analytic::DirectionalSettings::default();
    let mut rank = basis.clone();
    rank.shells[1] = rank.shells[0].clone();
    assert_eq!(
        gradient(&ctx, &mol, &rank, &sites, settings)
            .unwrap_err()
            .code(),
        "UNSUPPORTED"
    );
    let mut open = mol.clone();
    open.multiplicity = 3;
    assert_eq!(
        gradient(&ctx, &open, &basis, &sites, settings)
            .unwrap_err()
            .code(),
        "INVALID_INPUT"
    );
    let mut bad_basis = basis.clone();
    bad_basis.shells[0].exponents[0] = 1e300;
    assert_eq!(
        gradient(&ctx, &mol, &bad_basis, &sites, settings)
            .unwrap_err()
            .code(),
        "INVALID_INPUT"
    );
    assert_eq!(
        directional(&ctx, &mol, &basis, &sites, &[], settings)
            .unwrap_err()
            .code(),
        "INVALID_INPUT"
    );
    assert_eq!(ctx.memory().used(), 0);
    for limit in [1, 8 << 20, 16 << 20] {
        let limited = Ctx::new().with_memory_limit(limit);
        assert_eq!(
            gradient(&limited, &mol, &basis, &sites, settings)
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(limited.memory().used(), 0);
    }
    ctx.cancel_token().cancel();
    assert_eq!(
        gradient(&ctx, &mol, &basis, &sites, settings)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(
        rhf_model::run(&ctx, &mol, &basis, &sites, scf_settings())
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn maximal_retained_reports_fit_admission() {
    use std::mem::size_of;
    let report = size_of::<DerivativeRefinement>() + 48 * size_of::<analytic::TermChange>();
    let values = size_of::<analytic::Refinement>() + 96 * size_of::<analytic::TermChange>();
    let retained = 96 * 32 * report + 3 * 32 * values + 12 * 32 * 32 * size_of::<f64>() + (1 << 20);
    assert!(retained < usize::try_from(super::super::MODEL_GRADIENT_WORKSPACE_BYTES).unwrap());
}

#[test]
fn later_derivative_refinement_failure_returns_no_partial_gradient() {
    use qemicore_basis::{
        Shell,
        ecp::{GaussianTerm, ProjectorChannel},
    };
    let (mut mol, _, _) = model_fixture();
    mol.atoms[1].position = qemicore_mol::Point::bohr(0., 4. / 1.6_f64.sqrt(), 0.);
    let basis = BasisSet {
        name: "one-orbital derivative refinement refusal".into(),
        shells: vec![Shell::new(0, vec![1.6, 0.1], &[0.7, 0.3], mol.atoms[1].position, 1).unwrap()],
    };
    let potential = SemilocalEcp::new(
        LocalEcp::new(11, 10, vec![]).unwrap(),
        vec![ProjectorChannel::new(2, vec![GaussianTerm::new(-2, 0.6, 0.7).unwrap()]).unwrap()],
    )
    .unwrap();
    let sites = [Site {
        atom: 0,
        potential: &potential,
    }];
    let ctx = Ctx::new().with_memory_limit(32 << 20);
    let mut settings = analytic::DirectionalSettings {
        value: analytic::Settings {
            tolerance: 1e-6,
            max_rounds: 1,
        },
        derivative_tolerance: 1e-13,
    };
    // Transverse x passes; the following axial y derivative is unresolved.
    directional(
        &ctx,
        &mol,
        &basis,
        &sites,
        &[[1., 0., 0.], [0.; 3]],
        settings,
    )
    .unwrap();
    assert!(matches!(gradient(&ctx,&mol,&basis,&sites,settings),
        Err(QError::Numeric { message, .. }) if message.contains("radial refinement")));
    assert_eq!(ctx.memory().used(), 0);
    settings.value.max_rounds = 2;
    let got = gradient(&ctx, &mol, &basis, &sites, settings).unwrap();
    assert!(
        got.refinement
            .iter()
            .flatten()
            .flatten()
            .all(|r| r.radial_order == 192)
    );
    assert_eq!(ctx.memory().used(), 0);
}
