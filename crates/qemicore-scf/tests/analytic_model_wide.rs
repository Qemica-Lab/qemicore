//! Wider public model API against independent native atomic integrals.
#[path = "../../qemicore-ints/tests/fixtures/sbkjc_li.rs"]
mod sbkjc;

use qemicore_basis::{
    BasisSet, Shell,
    ecp::{GaussianTerm, LocalEcp, ProjectorChannel, SemilocalEcp},
};
use qemicore_common::ctx::Ctx;
use qemicore_ints::{
    Derivative, IntegralEngine, MdEngine, OneElectronOperator,
    relativistic::{
        ecp,
        semilocal::{Site, analytic},
    },
};
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_scf::{
    grad::autodiff::analytic_model::wide as grad,
    rhf::analytic_model::{self, wide as rhf},
};

#[test]
fn public_wider_model_energy_and_gradients_match_exact_one_center_hamiltonian() {
    let ctx = Ctx::new().with_memory_limit(64 << 20);
    let mol = Molecule::new(
        vec![Atom::new("Mg", Point::bohr(0., 0., 0.)).unwrap()],
        0,
        1,
    )
    .unwrap();
    let basis = BasisSet {
        name: "synthetic wider atomic model".into(),
        shells: vec![Shell::new(0, vec![0.8], &[1.], mol.atoms[0].position, 0).unwrap()],
    };
    let model = SemilocalEcp::new(
        LocalEcp::new(12, 10, vec![GaussianTerm::new(0, 0.5, -0.2).unwrap()]).unwrap(),
        vec![
            ProjectorChannel::new(
                0,
                [-2, -1, 0, 2]
                    .into_iter()
                    .map(|p| GaussianTerm::new(p, 0.8 / 65536., 0.1).unwrap())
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
    assert_eq!(
        analytic_model::run(
            &ctx,
            &mol,
            &basis,
            &sites,
            analytic_model::Settings::default()
        )
        .unwrap_err()
        .code(),
        "INVALID_INPUT"
    );
    let got = rhf::run(&ctx, &mol, &basis, &sites, rhf::Settings::default()).unwrap();
    let exact = ecp::one_center_terms(&ctx, &mol, &basis, &model).unwrap();
    let kinetic = MdEngine
        .one_electron(
            &ctx,
            &mol,
            &basis,
            OneElectronOperator::Kinetic,
            Derivative::Value,
        )
        .unwrap();
    let overlap = MdEngine
        .one_electron(
            &ctx,
            &mol,
            &basis,
            OneElectronOperator::Overlap,
            Derivative::Value,
        )
        .unwrap();
    // Normalized single-s Gaussian self repulsion is 2*sqrt(alpha/pi).
    let expected = 2. * (kinetic.get(0, 0) + exact.attraction.get(0, 0)) / overlap.get(0, 0)
        + 2. * (0.8 / std::f64::consts::PI).sqrt();
    assert!((got.scf.energy_total - expected).abs() < 2e-11);
    assert_eq!(got.scf.n_occupied, 1);
    assert_eq!(got.model.hamiltonian.removed_core_electrons, 10);
    let settings = analytic::wide::DirectionalSettings::default();
    let full = grad::gradient(&ctx, &mol, &basis, &sites, settings).unwrap();
    let along =
        grad::directional(&ctx, &mol, &basis, &sites, &[[0.2, -0.3, 0.4]], settings).unwrap();
    assert!((full.reference.scf.energy_total - expected).abs() < 2e-11);
    assert!(full.gradient[0].iter().all(|x| x.abs() < 1e-12));
    assert!(along.derivative.abs() < 1e-12);
    assert!(full.reference.model.refinement[0].derivative.is_none());
    assert_eq!(
        (
            full.refinement[0][0][0].radial_order,
            full.refinement[0][0][0].comparison_order
        ),
        (3576, 2980)
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn attributed_sbkjc_lih_beyond_default_geometry_matches_two_energy_difference_steps() {
    assert!(sbkjc::NOTICE.contains("Copyright (c) 2020"));
    assert!(sbkjc::PROVENANCE.contains("4adaf1372c7101620ca1a9f3130be9ae97fb8f30"));
    let ctx = Ctx::new().with_memory_limit(128 << 20);
    let origin = Point::bohr(0., 0., 0.);
    let (mol, basis) = sbkjc::molecule(Some(4.), origin);
    let model = sbkjc::potential();
    let sites = [Site {
        atom: 0,
        potential: &model,
    }];
    assert_eq!(
        analytic_model::run(
            &ctx,
            &mol,
            &basis,
            &sites,
            analytic_model::Settings::default()
        )
        .unwrap_err()
        .code(),
        "INVALID_INPUT"
    );
    let settings = rhf::Settings {
        convergence: 1e-11,
        max_iterations: 200,
        ..rhf::Settings::default()
    };
    let state = rhf::run(&ctx, &mol, &basis, &sites, settings).unwrap();
    let full = grad::gradient(
        &ctx,
        &mol,
        &basis,
        &sites,
        analytic::wide::DirectionalSettings::default(),
    )
    .unwrap();
    assert_eq!(state.scf.n_occupied, 1);
    assert_eq!(state.model.hamiltonian.removed_core_electrons, 2);
    assert_eq!(state.model.hamiltonian.effective_charges, [1, 1]);
    assert!((state.scf.energy_total - full.reference.scf.energy_total).abs() < 1e-9);
    for h in [2e-4, 1e-4] {
        let (mp, bp) = sbkjc::molecule(Some(4. + h), origin);
        let (mm, bm) = sbkjc::molecule(Some(4. - h), origin);
        let plus = rhf::run(&ctx, &mp, &bp, &sites, settings).unwrap();
        let minus = rhf::run(&ctx, &mm, &bm, &sites, settings).unwrap();
        let fd = (plus.scf.energy_total - minus.scf.energy_total) / (2. * h);
        assert!(
            (full.gradient[1][2] - fd).abs() < 1e-6,
            "h={h}: {} vs {fd}",
            full.gradient[1][2]
        );
    }
    for axis in 0..3 {
        assert!((full.gradient[0][axis] + full.gradient[1][axis]).abs() < 1e-10);
    }
    assert!(
        full.energy_consistency_change
            .iter()
            .flatten()
            .all(|&x| x < 1e-9)
    );
    assert_eq!(ctx.memory().used(), 0);
}
