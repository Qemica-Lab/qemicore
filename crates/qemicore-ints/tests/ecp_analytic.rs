//! Public native-model API coverage from outside the integral crate.
use qemicore_basis::{
    BasisSet, Shell,
    ecp::{GaussianTerm, LocalEcp, ProjectorChannel, SemilocalEcp},
};
use qemicore_common::ctx::Ctx;
use qemicore_ints::relativistic::{
    ecp,
    semilocal::{Site, analytic},
};
use qemicore_mol::{Atom, Molecule, Point};

#[test]
fn public_value_and_fixed_mesh_directional_entry_points_are_native_and_consistent() {
    let ctx = Ctx::new();
    let mol = Molecule::new(
        vec![Atom::new("He", Point::bohr(0., 0., 0.)).unwrap()],
        0,
        1,
    )
    .unwrap();
    let basis = BasisSet {
        name: "public native ECP model".into(),
        shells: vec![Shell::new(0, vec![0.8, 0.4], &[0.7, 0.3], mol.atoms[0].position, 0).unwrap()],
    };
    let model = SemilocalEcp::new(
        LocalEcp::new(2, 0, vec![]).unwrap(),
        vec![ProjectorChannel::new(0, vec![GaussianTerm::new(-2, 0.6, -0.2).unwrap()]).unwrap()],
    )
    .unwrap();
    let sites = [Site {
        atom: 0,
        potential: &model,
    }];
    let value = analytic::terms(&ctx, &mol, &basis, &sites, analytic::Settings::default()).unwrap();
    let exact = ecp::one_center_terms(&ctx, &mol, &basis, &model).unwrap();
    assert!((value.hamiltonian.attraction.get(0, 0) - exact.attraction.get(0, 0)).abs() < 2e-12);
    let report: &analytic::Refinement = &value.refinement[0];
    assert!(report.value.term_sum <= 1e-10);
    assert!(report.derivative.is_none());
    assert_eq!(
        (report.value.terms[0].l, report.value.terms[0].term_index),
        (0, 0)
    );
    let directional = analytic::directional_terms_on_finest_mesh(
        &ctx,
        &mol,
        &basis,
        &sites,
        &[[0.1, 0.2, 0.3]],
        analytic::DirectionalSettings::default(),
    )
    .unwrap();
    assert_eq!(directional.refinement[0].radial_order, 192);
    assert!(
        directional.refinement[0]
            .derivative
            .as_ref()
            .unwrap()
            .term_sum
            <= 1e-10
    );
    assert!(
        (directional.hamiltonian.hamiltonian.attraction.get(0, 0) - exact.attraction.get(0, 0))
            .abs()
            < 2e-12
    );
    assert!(
        directional
            .hamiltonian
            .attraction_derivative
            .get(0, 0)
            .abs()
            < 1e-13
    );
    assert_eq!(ctx.memory().used(), 0);
}
