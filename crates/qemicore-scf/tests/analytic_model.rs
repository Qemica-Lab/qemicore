//! External-crate smoke test against independent native one-centre integrals.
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
use qemicore_scf::{grad::autodiff::analytic_model as grad, rhf::analytic_model as rhf};

#[test]
fn public_model_energy_and_derivatives_use_native_effective_core_hamiltonian() {
    let ctx = Ctx::new().with_memory_limit(32 << 20);
    let mol = Molecule::new(
        vec![Atom::new("Mg", Point::bohr(0., 0., 0.)).unwrap()],
        0,
        1,
    )
    .unwrap();
    let basis = BasisSet {
        name: "one-centre model".into(),
        shells: vec![Shell::new(0, vec![0.8], &[1.], mol.atoms[0].position, 0).unwrap()],
    };
    let model = SemilocalEcp::new(
        LocalEcp::new(12, 10, vec![GaussianTerm::new(0, 0.5, -0.2).unwrap()]).unwrap(),
        vec![
            ProjectorChannel::new(
                0,
                [-2, -1, 0, 2]
                    .map(|p| GaussianTerm::new(p, 0.6, 0.1).unwrap())
                    .to_vec(),
            )
            .unwrap(),
        ],
    )
    .unwrap();
    let sites = [Site {
        atom: 0,
        potential: &model,
    }];
    let got = rhf::run(&ctx, &mol, &basis, &sites, rhf::Settings::default()).unwrap();
    let exact = ecp::one_center_terms(&ctx, &mol, &basis, &model).unwrap();
    let t = MdEngine
        .one_electron(
            &ctx,
            &mol,
            &basis,
            OneElectronOperator::Kinetic,
            Derivative::Value,
        )
        .unwrap();
    let s = MdEngine
        .one_electron(
            &ctx,
            &mol,
            &basis,
            OneElectronOperator::Overlap,
            Derivative::Value,
        )
        .unwrap();
    // Normalized single s Gaussian: (ss|ss)=2*sqrt(alpha/pi).
    let expected = 2. * (t.get(0, 0) + exact.attraction.get(0, 0)) / s.get(0, 0)
        + 2. * (0.8 / std::f64::consts::PI).sqrt();
    assert!((got.scf.energy_total - expected).abs() < 2e-11);
    assert_eq!(got.scf.n_occupied, 1);
    assert_eq!(got.model.hamiltonian.removed_core_electrons, 10);
    let full = grad::gradient(
        &ctx,
        &mol,
        &basis,
        &sites,
        analytic::DirectionalSettings::default(),
    )
    .unwrap();
    let along = grad::directional(
        &ctx,
        &mol,
        &basis,
        &sites,
        &[[0.2, -0.3, 0.4]],
        analytic::DirectionalSettings::default(),
    )
    .unwrap();
    assert!(full.gradient[0].iter().all(|x| x.abs() < 1e-12));
    assert!(along.derivative.abs() < 1e-12);
    assert!((full.reference.scf.energy_total - expected).abs() < 2e-11);
    assert!(full.reference.model.refinement[0].derivative.is_none());
    assert_eq!(full.refinement[0][0][0].radial_order, 192);
    assert_eq!(ctx.memory().used(), 0);
}
