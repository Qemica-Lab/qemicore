//! Public spin-model contraction, independently checked against atomic values.
use qemicore_basis::{
    BasisSet, Shell,
    ecp::{GaussianTerm, LocalEcp, ProjectorChannel, SemilocalEcp},
};
use qemicore_common::ctx::Ctx;
use qemicore_ints::{
    Derivative, IntegralEngine, MdEngine, OneElectronOperator, autodiff,
    relativistic::{
        ecp,
        semilocal::{Site, analytic},
    },
};
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_tensor::dense::Matrix;

#[test]
fn public_spin_model_has_exact_one_electron_and_opposite_spin_atomic_limits() {
    let ctx = Ctx::new().with_memory_limit(64 << 20);
    let mol = Molecule::new(
        vec![Atom::new("Li", Point::bohr(0., 0., 0.)).unwrap()],
        0,
        2,
    )
    .unwrap();
    let alpha: f64 = 0.8;
    let basis = BasisSet {
        name: "synthetic external spin-model test".into(),
        shells: vec![Shell::new(0, vec![alpha], &[1.], mol.atoms[0].position, 0).unwrap()],
    };
    let model = SemilocalEcp::new(
        LocalEcp::new(3, 2, vec![]).unwrap(),
        vec![
            ProjectorChannel::new(0, vec![GaussianTerm::new(-2, alpha / 65536., 0.1).unwrap()])
                .unwrap(),
        ],
    )
    .unwrap();
    let sites = [Site {
        atom: 0,
        potential: &model,
    }];
    assert!(analytic::terms(&ctx, &mol, &basis, &sites, analytic::Settings::default()).is_err());
    let direction = [[0.2, -0.1, 0.3]];
    let terms = analytic::wide::directional_terms_on_finest_mesh(
        &ctx,
        &mol,
        &basis,
        &sites,
        &direction,
        analytic::wide::DirectionalSettings::default(),
    )
    .unwrap();
    assert_eq!(terms.hamiltonian.hamiltonian.removed_core_electrons, 2);
    assert_eq!(
        (
            terms.hamiltonian.hamiltonian.occupation.alpha,
            terms.hamiltonian.hamiltonian.occupation.beta
        ),
        (1, 0)
    );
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
    let h = kinetic.get(0, 0) + exact.attraction.get(0, 0);
    let one = Matrix::identity(1);
    let zero = Matrix::square(1);
    let single = autodiff::uhf_model_lagrangian(
        &ctx,
        &mol,
        &basis,
        [&one, &zero],
        &zero,
        &direction,
        &terms.hamiltonian,
    )
    .unwrap();
    assert!((single.value - h).abs() < 2e-11);
    assert!(single.derivative.abs() < 1e-12);
    // Deliberately supplied two-spin weights: this API contracts weights, not
    // a certified occupation. Opposite spins retain their mutual Coulomb term.
    let pair = autodiff::uhf_model_lagrangian(
        &ctx,
        &mol,
        &basis,
        [&one, &one],
        &zero,
        &direction,
        &terms.hamiltonian,
    )
    .unwrap();
    let self_coulomb = 2. * (alpha / std::f64::consts::PI).sqrt();
    assert!((pair.value - 2. * h - self_coulomb).abs() < 2e-11);
    assert!(pair.derivative.abs() < 1e-12);
    assert_eq!(ctx.memory().used(), 0);
}
