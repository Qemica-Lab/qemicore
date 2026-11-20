//! Public ownership/optimization contract in an exact one-electron atomic limit.
use qemicore_basis::{
    BasisSet, Shell,
    ecp::{LocalEcp, SemilocalEcp},
};
use qemicore_common::ctx::Ctx;
use qemicore_ints::relativistic::semilocal::{Site, analytic::wide};
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_opt::Settings;
use qemicore_scf::rohf::Convention;
use qemicore_workflow::model::spin::{Family, Surface};

#[test]
fn public_atomic_surface_state_outlives_owned_inputs_but_retains_caller_budget() {
    let ctx = Ctx::new().with_memory_limit(128 << 20);
    for family in [
        Family::Uhf,
        Family::Rohf(Convention::Roothaan),
        Family::Rohf(Convention::Davidson),
    ] {
        let (state, optimization) = {
            let mol = Molecule::new(
                vec![Atom::new("Li", Point::bohr(0.2, -0.1, 0.3)).unwrap()],
                0,
                2,
            )
            .unwrap();
            let basis = BasisSet {
                name: "synthetic atomic surface".into(),
                shells: vec![Shell::new(0, vec![0.8], &[1.], mol.atoms[0].position, 0).unwrap()],
            };
            let model = SemilocalEcp::new(LocalEcp::new(3, 2, vec![]).unwrap(), vec![]).unwrap();
            let surface = Surface::new(
                &Ctx::new(),
                &mol,
                &basis,
                &[Site {
                    atom: 0,
                    potential: &model,
                }],
                wide::DirectionalSettings::default(),
                family,
            )
            .unwrap();
            (
                surface.evaluate(&ctx, &mol).unwrap(),
                surface
                    .optimize(&ctx, &mol, Settings::default(), &[])
                    .unwrap(),
            )
        };
        let exact = 1.5 * 0.8 - 2. * (1.6 / std::f64::consts::PI).sqrt();
        assert!((state.energy_total() - exact).abs() < 1e-12);
        assert!(state.gradient()[0].iter().all(|x| x.abs() < 1e-12));
        assert_eq!(
            optimization.final_state.energy_total().to_bits(),
            state.energy_total().to_bits()
        );
        assert_eq!(optimization.final_state.gradient(), state.gradient());
        assert!(optimization.optimization.converged);
        assert_eq!(ctx.memory().used(), 32 << 20);
        drop(state);
        assert_eq!(ctx.memory().used(), 16 << 20);
        drop(optimization);
        assert_eq!(ctx.memory().used(), 0);
    }
}
