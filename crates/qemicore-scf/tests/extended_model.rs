//! Public stationary model gradients in native exact atomic limits.
use qemicore_basis::{
    BasisSet, Shell,
    ecp::{GaussianTerm, LocalEcp, ProjectorChannel, SemilocalEcp},
};
use qemicore_common::ctx::Ctx;
use qemicore_ints::{
    Derivative, IntegralEngine, MdEngine, OneElectronOperator,
    relativistic::{ecp, semilocal::Site},
};
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_scf::{
    model::extended::{self, gradient},
    rohf::Convention,
};

#[test]
fn native_atomic_gradient_and_directional_values_match_exact_model_hamiltonian() {
    let mol = Molecule::new(
        vec![Atom::new("Li", Point::bohr(0.2, -0.1, 0.3)).unwrap()],
        0,
        2,
    )
    .unwrap();
    let basis = BasisSet {
        name: "synthetic extended atomic gradient".into(),
        shells: vec![Shell::new(0, vec![0.8], &[1.], mol.atoms[0].position, 0).unwrap()],
    };
    let model = SemilocalEcp::new(
        LocalEcp::new(3, 2, vec![]).unwrap(),
        vec![
            ProjectorChannel::new(0, vec![GaussianTerm::new(-2, 0.8 / 524_288., 0.1).unwrap()])
                .unwrap(),
        ],
    )
    .unwrap();
    let sites = [Site {
        atom: 0,
        potential: &model,
    }];
    let ctx = Ctx::new().with_memory_limit(128 << 20);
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
    let energy = (t.get(0, 0) + exact.attraction.get(0, 0)) / s.get(0, 0);
    let value =
        extended::run_uhf(&ctx, &mol, &basis, &sites, extended::Settings::default()).unwrap();
    assert_eq!(value.envelope, extended::Envelope::default());
    assert!((value.result.energy_total() - energy).abs() < 2e-11);
    drop(value);
    let u = gradient::uhf(&ctx, &mol, &basis, &sites, gradient::Settings::default()).unwrap();
    assert!((u.result.reference.energy_total() - energy).abs() < 2e-11);
    assert!(u.result.gradient[0].iter().all(|x| x.abs() < 1e-12));
    assert!(
        u.result.energy_consistency_change[0]
            .iter()
            .all(|x| *x < 2e-11)
    );
    let direction = [[0.2, -0.3, 0.4]];
    let d = gradient::uhf_directional(
        &ctx,
        &mol,
        &basis,
        &sites,
        &direction,
        gradient::Settings::default(),
    )
    .unwrap();
    assert!(d.result.derivative.abs() < 1e-12);
    for convention in [Convention::Roothaan, Convention::Davidson] {
        let r = gradient::rohf(
            &ctx,
            &mol,
            &basis,
            &sites,
            gradient::Settings::default(),
            convention,
        )
        .unwrap();
        assert!((r.result.reference.energy_total() - energy).abs() < 2e-11);
        assert!(r.result.gradient[0].iter().all(|x| x.abs() < 1e-12));
        let d = gradient::rohf_directional(
            &ctx,
            &mol,
            &basis,
            &sites,
            &direction,
            gradient::Settings::default(),
            convention,
        )
        .unwrap();
        assert!(d.result.derivative.abs() < 1e-12);
        assert_eq!(r.result.reference.occupation().alpha, 1);
        assert_eq!(r.result.reference.occupation().beta, 0);
    }
    drop(u);
    drop(d);
    assert_eq!(ctx.memory().used(), 0);
}
