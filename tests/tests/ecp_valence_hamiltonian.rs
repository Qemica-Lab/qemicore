//! Actual KS frames feed a bare interacting ECP Hamiltonian, without XC twice.
use qemicore_basis::ecp_library;
use qemicore_common::ctx::Ctx;
use qemicore_corr::ao2mo::{self, ecp};
use qemicore_dft::{
    ecp::{self as ks, Spin},
    functional::{Functional, mixture::Mixture, pbe::Pbe0},
    grid::GridSettings,
};
use qemicore_ints::{
    Derivative, IntegralEngine, MdEngine, OneElectronOperator, relativistic::semilocal::Site,
};

#[test]
fn actual_restricted_open_empty_beta_and_custom_ks_frames_exclude_xc() {
    for (charge, mult, spin, custom) in [
        (0, 1, Spin::Restricted, false),
        (-1, 2, Spin::Unrestricted, false),
        (1, 2, Spin::Unrestricted, false),
        (0, 1, Spin::Restricted, true),
    ] {
        let ctx = Ctx::new();
        let mol = qemicore_mol::io::xyz::parse("Na 0 0 0\nH 1.85 0.1 -0.05", charge, mult).unwrap();
        let pair = ecp_library::build(&ctx, "LANL2DZ+6-31G", &mol).unwrap();
        let sites: Vec<_> = pair
            .potentials()
            .iter()
            .enumerate()
            .map(|(atom, potential)| Site { atom, potential })
            .collect();
        let mut settings = ks::Settings::default();
        settings.model.envelope = qemicore_scf::model::extended::Envelope {
            exponent_ratio: 65536,
            scaled_displacement: 256,
        };
        let functional: Box<dyn Functional> = if custom {
            Box::new(Mixture::new("custom", 0.23, &[(0.37, "slater"), (0.4, "pbe-c")]).unwrap())
        } else {
            Box::new(Pbe0)
        };
        let grid = GridSettings {
            radial: 12,
            angular_degree: 9,
            prune: false,
        };
        let reference = ks::run(
            &ctx,
            pair.molecule(),
            pair.basis(),
            &sites,
            settings,
            spin,
            functional,
            grid,
        )
        .unwrap();
        let c = &reference.state.alpha().coefficients;
        let model = &reference.state.model().hamiltonian;
        let h = ecp::assemble(&ctx, &pair, model, c).unwrap();
        check_source(&ctx, &pair, model, c, &h);
        assert_eq!(h.occupation(), pair.occupation());
        assert!(reference.xc_energy.abs() > 1e-3);
        let t = MdEngine
            .one_electron(
                &ctx,
                pair.molecule(),
                pair.basis(),
                OneElectronOperator::Kinetic,
                Derivative::Value,
            )
            .unwrap();
        let core = t.axpy(1., &model.attraction).unwrap();
        let expected = c.transpose().matmul(&core).unwrap().matmul(c).unwrap();
        for (a, b) in h.one_body().as_slice().iter().zip(expected.as_slice()) {
            assert!((a - b).abs() < 2e-12);
        }
        // Rotating a complete common frame preserves the interacting operator's
        // expectation at the actual AO spin densities, not the KS energy.
        let overlap = MdEngine
            .one_electron(
                &ctx,
                pair.molecule(),
                pair.basis(),
                OneElectronOperator::Overlap,
                Derivative::Value,
            )
            .unwrap();
        let sc = overlap.matmul(c).unwrap();
        let a = ao2mo::one_electron(&reference.state.alpha().density, &sc).unwrap();
        let b = ao2mo::one_electron(&reference.state.beta().density, &sc).unwrap();
        let n = c.rows();
        let mut bare_energy = h.ion_repulsion();
        for p in 0..n {
            for q in 0..n {
                bare_energy += (a.get(p, q) + b.get(p, q)) * h.one_body().get(p, q);
                for r in 0..n {
                    for s in 0..n {
                        bare_energy += 0.5
                            * ((a.get(p, q) + b.get(p, q))
                                * (a.get(r, s) + b.get(r, s))
                                * h.two_body()[((p * n + q) * n + r) * n + s]
                                - (a.get(p, q) * a.get(r, s) + b.get(p, q) * b.get(r, s))
                                    * h.two_body()[((p * n + r) * n + q) * n + s]);
                    }
                }
            }
        }
        assert!((bare_energy - reference.state.energy_total()).abs() > 1e-4);
        let lambda = qemicore_resource::hamiltonian::lambda(h.one_body(), h.two_body()).unwrap();
        assert_eq!(lambda.orbitals, n);
        assert!(lambda.total().is_finite() && lambda.total() > 0.);
    }
}

fn check_source(
    ctx: &Ctx,
    pair: &ecp_library::PairedBasis,
    model: &qemicore_ints::relativistic::ecp::LocalTerms,
    c: &qemicore_tensor::dense::Matrix<f64>,
    h: &ecp::Hamiltonian,
) {
    let source = ecp::source::assemble(ctx, pair, model).unwrap();
    assert_eq!(source.occupation(), pair.occupation());
    assert_eq!(
        source.ion_repulsion().to_bits(),
        h.ion_repulsion().to_bits()
    );
    assert_eq!(
        ao2mo::one_electron(source.one_body(), c)
            .unwrap()
            .as_slice(),
        h.one_body().as_slice()
    );
    assert_eq!(
        ao2mo::full(ctx, source.two_body(), c).unwrap(),
        h.two_body()
    );
}
