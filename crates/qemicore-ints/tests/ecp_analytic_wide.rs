//! Wider native model entry points exercised from outside the integral crate.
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
fn wider_public_api_matches_exact_atomic_operator_and_preserves_default_refusal() {
    let ctx = Ctx::new();
    let mol = Molecule::new(
        vec![Atom::new("He", Point::bohr(0., 0., 0.)).unwrap()],
        0,
        1,
    )
    .unwrap();
    let basis = BasisSet {
        name: "native wider-domain external API".into(),
        shells: vec![Shell::new(0, vec![16.], &[1.], mol.atoms[0].position, 0).unwrap()],
    };
    let model = SemilocalEcp::new(
        LocalEcp::new(2, 0, vec![]).unwrap(),
        vec![
            ProjectorChannel::new(0, vec![GaussianTerm::new(-2, 16. / 65536., -0.2).unwrap()])
                .unwrap(),
        ],
    )
    .unwrap();
    let sites = [Site {
        atom: 0,
        potential: &model,
    }];
    assert_eq!(
        analytic::terms(&ctx, &mol, &basis, &sites, analytic::Settings::default())
            .unwrap_err()
            .code(),
        "INVALID_INPUT"
    );
    let value = analytic::wide::terms(
        &ctx,
        &mol,
        &basis,
        &sites,
        analytic::wide::Settings::default(),
    )
    .unwrap();
    let exact = ecp::one_center_terms(&ctx, &mol, &basis, &model).unwrap();
    assert!((value.hamiltonian.attraction.get(0, 0) - exact.attraction.get(0, 0)).abs() < 2e-12);
    let report: &analytic::Refinement = &value.refinement[0];
    assert_eq!((report.radial_order, report.comparison_order), (2384, 1788));
    assert!(report.value.net <= 1e-10 && report.value.term_sum <= 1e-10);
    assert!(report.derivative.is_none());
    let direction = [[0.1, 0.2, 0.3]];
    let settings = analytic::wide::DirectionalSettings::default();
    let moving =
        analytic::wide::directional_terms(&ctx, &mol, &basis, &sites, &direction, settings)
            .unwrap();
    let finest = analytic::wide::directional_terms_on_finest_mesh(
        &ctx, &mol, &basis, &sites, &direction, settings,
    )
    .unwrap();
    assert_eq!(
        (
            finest.refinement[0].radial_order,
            finest.refinement[0].comparison_order
        ),
        (3576, 2980)
    );
    for result in [moving, finest] {
        assert!(
            (result.hamiltonian.hamiltonian.attraction.get(0, 0) - exact.attraction.get(0, 0))
                .abs()
                < 2e-12
        );
        assert!(result.hamiltonian.attraction_derivative.get(0, 0).abs() < 1e-13);
        assert!(result.refinement[0].derivative.as_ref().unwrap().term_sum <= 1e-10);
    }
    assert_eq!(ctx.memory().used(), 0);
}
