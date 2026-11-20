use super::super::{contract, model_reference};
use super::*;
use crate::{
    grad::autodiff::tests::{model_fixture, move_model},
    rhf::{self, analytic_model as rhf_model},
};
use qemicore_basis::{
    Shell,
    ecp::{GaussianTerm, LocalEcp, ProjectorChannel, SemilocalEcp},
};
use qemicore_common::schema::error_term::ConfidenceBasis;
use qemicore_ints::relativistic::semilocal::analytic;
use qemicore_mol::Point;

fn fixture() -> (Molecule, BasisSet, SemilocalEcp) {
    let (mol, basis, _) = model_fixture();
    let model = SemilocalEcp::new(
        LocalEcp::new(11, 10, vec![GaussianTerm::new(0, 0.6, -0.15).unwrap()]).unwrap(),
        (0..=2)
            .map(|l| {
                let mut terms: Vec<_> = [-2, -1, 0, 2]
                    .into_iter()
                    .map(|p| GaussianTerm::new(p, 0.6, 0.03).unwrap())
                    .collect();
                terms.push(GaussianTerm::new(0, 256., 0.02).unwrap());
                terms.push(GaussianTerm::new(0, 0.004, 0.001).unwrap());
                ProjectorChannel::new(l, terms).unwrap()
            })
            .collect(),
    )
    .unwrap();
    // Both exponent ratio 64000 and scaled separation exceed the default
    // domain. These original synthetic parameters are not a physical Na ECP.
    (mol, basis, model)
}

fn scf_settings() -> rhf_model::wide::Settings {
    rhf_model::wide::Settings {
        convergence: 1e-11,
        max_iterations: 200,
        ..rhf_model::wide::Settings::default()
    }
}

#[test]
fn wider_rhf_matches_native_assembly_and_preserves_core_local_and_default_semantics() {
    let (mol, basis, model) = fixture();
    let sites = [Site {
        atom: 0,
        potential: &model,
    }];
    let ctx = Ctx::new().with_memory_limit(64 << 20);
    assert_eq!(
        rhf_model::run(&ctx, &mol, &basis, &sites, rhf_model::Settings::default())
            .unwrap_err()
            .code(),
        "INVALID_INPUT"
    );
    let got = rhf_model::wide::run(&ctx, &mol, &basis, &sites, scf_settings()).unwrap();
    let native = analytic::wide::terms(
        &ctx,
        &mol,
        &basis,
        &sites,
        analytic::wide::Settings::default(),
    )
    .unwrap();
    let expected = rhf_model::solve(
        &ctx,
        &mol,
        &basis,
        native,
        rhf::ModelSettings {
            convergence: 1e-11,
            max_iterations: 200,
            ..rhf::ModelSettings::default()
        },
    )
    .unwrap();
    assert_eq!(
        got.scf.energy_total.to_bits(),
        expected.scf.energy_total.to_bits()
    );
    assert_eq!(got.scf.density.as_slice(), expected.scf.density.as_slice());
    assert_eq!(got.model.refinement, expected.model.refinement);
    assert_eq!(got.scf.n_occupied, 1);
    assert_eq!(got.model.hamiltonian.effective_charges, [1, 1]);
    assert_eq!(got.model.hamiltonian.removed_core_electrons, 10);
    assert_eq!(got.scf.budget.basis(), Some(ConfidenceBasis::Heuristic));
    assert!(got.scf.stability.is_none());
    assert_eq!(mol.atoms[0].z, 11);
    assert_eq!(mol.n_electrons().unwrap(), 12);
    let local = SemilocalEcp::new(LocalEcp::new(11, 10, vec![]).unwrap(), vec![]).unwrap();
    let sites = [Site {
        atom: 0,
        potential: &local,
    }];
    let old = rhf_model::run(
        &ctx,
        &mol,
        &basis,
        &sites,
        rhf_model::Settings {
            convergence: 1e-11,
            max_iterations: 200,
            ..rhf_model::Settings::default()
        },
    )
    .unwrap();
    let wide = rhf_model::wide::run(&ctx, &mol, &basis, &sites, scf_settings()).unwrap();
    assert_eq!(
        wide.scf.energy_total.to_bits(),
        old.scf.energy_total.to_bits()
    );
    assert_eq!(wide.scf.density.as_slice(), old.scf.density.as_slice());
    assert!(wide.model.refinement.is_empty());
    let old = super::super::gradient(
        &ctx,
        &mol,
        &basis,
        &sites,
        analytic::DirectionalSettings::default(),
    )
    .unwrap();
    let wide = gradient(&ctx, &mol, &basis, &sites, DirectionalSettings::default()).unwrap();
    assert_eq!(wide.gradient, old.gradient);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn wider_gradient_matches_two_energy_difference_steps_directional_and_translation() {
    let (mol, basis, model) = fixture();
    let sites = [Site {
        atom: 0,
        potential: &model,
    }];
    let ctx = Ctx::new().with_memory_limit(64 << 20);
    let settings = DirectionalSettings::default();
    let got = gradient(&ctx, &mol, &basis, &sites, settings).unwrap();
    let forces = got.forces();
    for atom in 0..mol.len() {
        for axis in 0..3 {
            let mut seed = vec![[0.; 3]; mol.len()];
            seed[atom][axis] = 1.;
            for h in [2e-4, 1e-4] {
                let (mp, bp) = move_model(&mol, &basis, &seed, h);
                let (mm, bm) = move_model(&mol, &basis, &seed, -h);
                let plus = rhf_model::wide::run(&ctx, &mp, &bp, &sites, scf_settings()).unwrap();
                let minus = rhf_model::wide::run(&ctx, &mm, &bm, &sites, scf_settings()).unwrap();
                let fd = (plus.scf.energy_total - minus.scf.energy_total) / (2. * h);
                assert!(
                    (got.gradient[atom][axis] - fd).abs() < 1e-6,
                    "({atom},{axis}) h={h}: {} vs {fd}",
                    got.gradient[atom][axis]
                );
            }
            assert_eq!(
                forces[atom][axis].to_bits(),
                (-got.gradient[atom][axis]).to_bits()
            );
            assert!(got.energy_consistency_change[atom][axis] < 1e-9);
            assert_eq!(
                (
                    got.refinement[atom][axis][0].radial_order,
                    got.refinement[atom][axis][0].comparison_order
                ),
                (3552, 2960)
            );
        }
    }
    let seed = [[0.2, -0.3, 0.4], [-0.1, 0.6, -0.2]];
    let along = directional(&ctx, &mol, &basis, &sites, &seed, settings).unwrap();
    let dot: f64 = got
        .gradient
        .iter()
        .flatten()
        .zip(seed.iter().flatten())
        .map(|(g, d)| g * d)
        .sum();
    assert!((dot - along.derivative).abs() < 1e-9);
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
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn wider_cartesian_and_pure_spd_derivatives_require_pulay() {
    let (mol, base, model) = fixture();
    let sites = [Site {
        atom: 0,
        potential: &model,
    }];
    let seed = [[0.2, -0.1, 0.3], [-0.3, 0.4, -0.2]];
    let ctx = Ctx::new().with_memory_limit(96 << 20);
    for pure in [false, true] {
        let mut basis = base.clone();
        for l in [1, 2] {
            let mut shell = Shell::new(l, vec![0.6], &[1.], mol.atoms[1].position, 1).unwrap();
            shell.pure = pure;
            basis.shells.push(shell);
        }
        let got = directional(
            &ctx,
            &mol,
            &basis,
            &sites,
            &seed,
            DirectionalSettings::default(),
        )
        .unwrap();
        for h in [2e-4, 1e-4] {
            let (mp, bp) = move_model(&mol, &basis, &seed, h);
            let (mm, bm) = move_model(&mol, &basis, &seed, -h);
            let plus = rhf_model::wide::run(&ctx, &mp, &bp, &sites, scf_settings()).unwrap();
            let minus = rhf_model::wide::run(&ctx, &mm, &bm, &sites, scf_settings()).unwrap();
            let fd = (plus.scf.energy_total - minus.scf.energy_total) / (2. * h);
            assert!(
                (got.derivative - fd).abs() < 1e-6,
                "pure={pure} h={h}: {} vs {fd}",
                got.derivative
            );
        }
        let terms = analytic::wide::directional_terms(
            &ctx,
            &mol,
            &basis,
            &sites,
            &seed,
            DirectionalSettings::default(),
        )
        .unwrap();
        assert_eq!(
            got.reference.model.hamiltonian.attraction.as_slice(),
            terms.hamiltonian.hamiltonian.attraction.as_slice()
        );
        let zero = qemicore_tensor::dense::Matrix::zeros(basis.n_functions(), basis.n_functions());
        let no_pulay = qemicore_ints::autodiff::rhf_model_lagrangian(
            &ctx,
            &mol,
            &basis,
            &got.reference.scf.density,
            &zero,
            &seed,
            &terms.hamiltonian,
        )
        .unwrap();
        assert!((no_pulay.derivative - got.derivative).abs() > 1e-4);
        assert!(got.energy_consistency_change < 1e-9);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn wider_workers_and_site_order_preserve_common_reference_and_gradient_bits() {
    let (mol, basis, model) = fixture();
    let second = SemilocalEcp::new(LocalEcp::new(1, 0, vec![]).unwrap(), vec![]).unwrap();
    let mut sites = [
        Site {
            atom: 0,
            potential: &model,
        },
        Site {
            atom: 1,
            potential: &second,
        },
    ];
    let ctx = Ctx::new().with_memory_limit(64 << 20);
    let mut expected = None;
    for workers in [1, 2, 8] {
        let got = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap()
            .install(|| {
                gradient(&ctx, &mol, &basis, &sites, DirectionalSettings::default()).unwrap()
            });
        let bits: Vec<_> = got
            .gradient
            .iter()
            .flatten()
            .chain(got.reference.scf.density.as_slice())
            .chain(got.reference.model.hamiltonian.attraction.as_slice())
            .map(|x| x.to_bits())
            .collect();
        let snapshot = (
            bits,
            got.refinement,
            got.reference.model.refinement,
            got.reference.scf.energy_total.to_bits(),
        );
        if let Some(expected) = &expected {
            assert_eq!(&snapshot, expected);
        }
        expected = Some(snapshot);
        sites.reverse();
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn wider_component_identity_and_energy_guards_reject_forged_references() {
    let (mol, basis, model) = fixture();
    let sites = [Site {
        atom: 0,
        potential: &model,
    }];
    let ctx = Ctx::new();
    let seed = [[1., 0., 0.], [0.; 3]];
    let mut terms = analytic::wide::directional_terms_on_finest_mesh(
        &ctx,
        &mol,
        &basis,
        &sites,
        &seed,
        DirectionalSettings::default(),
    )
    .unwrap();
    let mut reference = model_reference(&ctx, &mol, &basis, &terms).unwrap();
    for mutation in 0..5 {
        let saved = reference.model.hamiltonian.clone();
        let reports = reference.model.refinement.clone();
        match mutation {
            0 => reference.model.hamiltonian.attraction.set(0, 0, 0.),
            1 => reference.model.hamiltonian.effective_charges[0] = 2,
            2 => reference.model.refinement[0].radial_order = 192,
            3 => reference.model.refinement[0].value.terms[0].change += 1.,
            _ => reference.model.refinement.clear(),
        }
        let error = contract(&ctx, &mol, &basis, &reference, &seed, &terms).unwrap_err();
        assert!(error.to_string().contains("component consistency"));
        reference.model.hamiltonian = saved;
        reference.model.refinement = reports;
    }
    let report = terms.refinement[0].derivative.take();
    assert!(contract(&ctx, &mol, &basis, &reference, &seed, &terms).is_err());
    terms.refinement[0].derivative = report;
    reference.scf.energy_total += 1.;
    assert!(
        contract(&ctx, &mol, &basis, &reference, &seed, &terms)
            .unwrap_err()
            .to_string()
            .contains("derivative energy consistency")
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn wider_invalid_controls_and_scf_nonconvergence_are_typed() {
    let (mol, basis, model) = fixture();
    let sites = [Site {
        atom: 0,
        potential: &model,
    }];
    let ctx = Ctx::new().with_memory_limit(64 << 20);
    for bad in [
        rhf_model::wide::Settings {
            convergence: f64::NAN,
            ..scf_settings()
        },
        rhf_model::wide::Settings {
            max_iterations: 0,
            ..scf_settings()
        },
        rhf_model::wide::Settings {
            linear_dependency_threshold: f64::NAN,
            ..scf_settings()
        },
        rhf_model::wide::Settings {
            diis_space: 0,
            ..scf_settings()
        },
        rhf_model::wide::Settings {
            radial: analytic::wide::Settings {
                max_rounds: 0,
                ..analytic::wide::Settings::default()
            },
            ..scf_settings()
        },
    ] {
        assert_eq!(
            rhf_model::wide::run(&ctx, &mol, &basis, &sites, bad)
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
    let limited = rhf_model::wide::Settings {
        max_iterations: 1,
        ..scf_settings()
    };
    assert_eq!(
        rhf_model::wide::run(&ctx, &mol, &basis, &sites, limited)
            .unwrap_err()
            .code(),
        "SCF_NO_CONV"
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn wider_rank_domain_seed_memory_and_cancellation_refusals_release() {
    let (mol, basis, model) = fixture();
    let sites = [Site {
        atom: 0,
        potential: &model,
    }];
    let ctx = Ctx::new().with_memory_limit(64 << 20);
    let mut duplicate = basis.clone();
    duplicate.shells.push(basis.shells[0].clone());
    assert_eq!(
        gradient(
            &ctx,
            &mol,
            &duplicate,
            &sites,
            DirectionalSettings::default()
        )
        .unwrap_err()
        .code(),
        "UNSUPPORTED"
    );
    let mut open = mol.clone();
    open.multiplicity = 3;
    assert_eq!(
        gradient(&ctx, &open, &basis, &sites, DirectionalSettings::default())
            .unwrap_err()
            .code(),
        "INVALID_INPUT"
    );
    let mut distant = mol.clone();
    let mut distant_basis = basis.clone();
    distant.atoms[1].position = Point::bohr(9., 0., 0.);
    distant_basis.shells[1].center = distant.atoms[1].position;
    assert_eq!(
        gradient(
            &ctx,
            &distant,
            &distant_basis,
            &sites,
            DirectionalSettings::default()
        )
        .unwrap_err()
        .code(),
        "INVALID_INPUT"
    );
    assert_eq!(
        directional(
            &ctx,
            &mol,
            &basis,
            &sites,
            &[],
            DirectionalSettings::default()
        )
        .unwrap_err()
        .code(),
        "INVALID_INPUT"
    );
    assert!(
        gradient(
            &ctx,
            &mol,
            &basis,
            &sites,
            DirectionalSettings {
                derivative_tolerance: f64::NAN,
                ..DirectionalSettings::default()
            }
        )
        .is_err()
    );
    assert_eq!(ctx.memory().used(), 0);
    for limit in [1, 8 << 20, 16 << 20] {
        let low = Ctx::new().with_memory_limit(limit);
        assert_eq!(
            gradient(&low, &mol, &basis, &sites, DirectionalSettings::default())
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(low.memory().used(), 0);
    }
    ctx.cancel_token().cancel();
    assert_eq!(
        gradient(&ctx, &mol, &basis, &sites, DirectionalSettings::default())
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(
        rhf_model::wide::run(&ctx, &mol, &basis, &sites, scf_settings())
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn wider_later_refinement_failure_returns_no_partial_gradient() {
    let (mut mol, _, _) = fixture();
    mol.atoms[1].position = Point::bohr(0., 32., 0.);
    let basis = BasisSet {
        name: "wide derivative refusal".into(),
        shells: vec![Shell::new(0, vec![16.], &[1.], mol.atoms[1].position, 1).unwrap()],
    };
    let model = SemilocalEcp::new(
        LocalEcp::new(11, 10, vec![]).unwrap(),
        vec![
            ProjectorChannel::new(
                0,
                [1e6, -1e6]
                    .into_iter()
                    .map(|c| GaussianTerm::new(2, 16. / 65536., c).unwrap())
                    .collect(),
            )
            .unwrap(),
        ],
    )
    .unwrap();
    let sites = [Site {
        atom: 0,
        potential: &model,
    }];
    let ctx = Ctx::new().with_memory_limit(64 << 20);
    let settings = DirectionalSettings {
        value: analytic::wide::Settings {
            tolerance: 1e-6,
            max_rounds: 2,
        },
        derivative_tolerance: 1e-13,
    };
    let transverse = [[1., 0., 0.], [0.; 3]];
    analytic::wide::directional_terms_on_finest_mesh(
        &ctx,
        &mol,
        &basis,
        &sites,
        &transverse,
        settings,
    )
    .unwrap();
    directional(&ctx, &mol, &basis, &sites, &transverse, settings).unwrap();
    let error = gradient(&ctx, &mol, &basis, &sites, settings).unwrap_err();
    assert_eq!(error.code(), "NUMERIC");
    assert!(error.to_string().contains("radial refinement"));
    assert_eq!(ctx.memory().used(), 0);
}
