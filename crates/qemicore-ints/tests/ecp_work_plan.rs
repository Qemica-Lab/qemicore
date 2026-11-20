//! Actual extended panel quotes precede native jobs without doing radial work.
#[path = "fixtures/lanl2dz.rs"]
mod fixture;
use qemicore_common::ctx::Ctx;
use qemicore_ints::relativistic::semilocal::{
    Site,
    analytic::{self, extended},
};
use qemicore_mol::Point;

const ENVELOPE: extended::Envelope = extended::Envelope {
    exponent_ratio: 65536,
    scaled_displacement: 256,
};

#[test]
fn atomic_work_plans_retain_the_licensed_fixture_domain() {
    assert_eq!(fixture::NOTICE, qemicore_basis::ecp_library::license());
    assert!(
        fixture::PROVENANCE.contains(qemicore_basis::ecp_library::entries()[0].upstream_revision)
    );
    for z in [11, 17] {
        let (mol, basis) = fixture::atom(z);
        let model = fixture::potential(z);
        let work = extended::work_plan(
            &Ctx::new(),
            &mol,
            &basis,
            &[Site {
                atom: 0,
                potential: &model,
            }],
            ENVELOPE,
            analytic::DirectionalSettings::default(),
        )
        .unwrap();
        assert_eq!(work.functions, 8);
    }
}

#[test]
fn declared_value_and_dual_peaks_admit_the_actual_fine_coarse_integrals() {
    let (mol, basis) = fixture::molecule(4.5, Point::bohr(0., 0., 0.));
    let models = [fixture::potential(11), fixture::potential(17)];
    let sites = [
        Site {
            atom: 0,
            potential: &models[0],
        },
        Site {
            atom: 1,
            potential: &models[1],
        },
    ];
    let ctx = Ctx::new();
    let work = extended::work_plan(
        &ctx,
        &mol,
        &basis,
        &sites,
        ENVELOPE,
        analytic::DirectionalSettings::default(),
    )
    .unwrap();
    assert_eq!(ctx.memory().used(), 0);
    assert_eq!(work.functions, 16);
    assert_eq!(work.max_radial_nodes, 6624);
    assert!(work.directional_bytes > work.value_bytes);
    let values = Ctx::new().with_memory_limit(work.value_bytes);
    let got = extended::terms(
        &values,
        &mol,
        &basis,
        &sites,
        ENVELOPE,
        analytic::Settings::default(),
    )
    .unwrap();
    assert_eq!(values.memory().used(), 0);
    assert!(
        got.refinement
            .iter()
            .all(|r| r.radial_order <= work.max_radial_nodes)
    );
    let dual = Ctx::new().with_memory_limit(work.directional_bytes);
    let got = extended::directional_terms_on_finest_mesh(
        &dual,
        &mol,
        &basis,
        &sites,
        &[[0.; 3], [0., 0., 1.]],
        ENVELOPE,
        analytic::DirectionalSettings::default(),
    )
    .unwrap();
    assert_eq!(dual.memory().used(), 0);
    assert!(
        got.refinement
            .iter()
            .all(|r| r.radial_order == work.max_radial_nodes)
    );
}

#[test]
fn planning_refuses_the_same_domains_and_refunds_on_failure() {
    let (mut mol, mut basis) = fixture::molecule(4.5, Point::bohr(0., 0., 0.));
    let models = [fixture::potential(11), fixture::potential(17)];
    let sites = [
        Site {
            atom: 0,
            potential: &models[0],
        },
        Site {
            atom: 1,
            potential: &models[1],
        },
    ];
    let ctx = Ctx::new();
    let bad = extended::Envelope {
        exponent_ratio: 16,
        ..ENVELOPE
    };
    assert!(
        extended::work_plan(
            &ctx,
            &mol,
            &basis,
            &sites,
            bad,
            analytic::DirectionalSettings::default()
        )
        .is_err()
    );
    let controls = analytic::DirectionalSettings {
        derivative_tolerance: f64::NAN,
        ..analytic::DirectionalSettings::default()
    };
    assert!(extended::work_plan(&ctx, &mol, &basis, &sites, ENVELOPE, controls).is_err());
    assert!(
        extended::work_plan(
            &ctx,
            &mol,
            &basis,
            &[sites[0], sites[0]],
            ENVELOPE,
            analytic::DirectionalSettings::default()
        )
        .is_err()
    );
    basis.shells[0].coefficients[0] = f64::NAN;
    assert!(
        extended::work_plan(
            &ctx,
            &mol,
            &basis,
            &sites,
            ENVELOPE,
            analytic::DirectionalSettings::default()
        )
        .is_err()
    );
    (mol, basis) = fixture::molecule(10., Point::bohr(0., 0., 0.));
    assert!(
        extended::work_plan(
            &ctx,
            &mol,
            &basis,
            &sites,
            ENVELOPE,
            analytic::DirectionalSettings::default()
        )
        .is_err()
    );
    assert_eq!(ctx.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(2 << 20);
    assert_eq!(
        extended::work_plan(
            &short,
            &mol,
            &basis,
            &sites,
            ENVELOPE,
            analytic::DirectionalSettings::default()
        )
        .unwrap_err()
        .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);
    ctx.cancel_token().cancel();
    assert_eq!(
        extended::work_plan(
            &ctx,
            &mol,
            &basis,
            &sites,
            ENVELOPE,
            analytic::DirectionalSettings::default()
        )
        .unwrap_err()
        .code(),
        "CANCELLED"
    );
}

#[test]
fn quotes_scale_with_the_native_domain_and_rounds_not_the_number_of_sites() {
    use qemicore_basis::ecp_library;
    use qemicore_mol::{Atom, Molecule};
    let ctx = Ctx::new();
    let quote = |atoms| {
        let mol = Molecule::new(
            (0..atoms)
                .map(|i| {
                    Atom::new(
                        if i % 2 == 0 { "Na" } else { "Cl" },
                        Point::bohr(0., 0., f64::from(i) * 1.5),
                    )
                    .unwrap()
                })
                .collect(),
            0,
            1,
        )
        .unwrap();
        let pair = ecp_library::build(&ctx, "LANL2DZ", &mol).unwrap();
        let sites: Vec<_> = pair
            .potentials()
            .iter()
            .enumerate()
            .map(|(atom, potential)| Site { atom, potential })
            .collect();
        extended::work_plan(
            &ctx,
            &mol,
            pair.basis(),
            &sites,
            ENVELOPE,
            analytic::DirectionalSettings::default(),
        )
        .unwrap()
    };
    let two = quote(2);
    let four = quote(4);
    assert_eq!(four.functions, 32);
    assert!(four.value_bytes > two.value_bytes);
    assert_eq!(four.max_radial_nodes, two.max_radial_nodes);
    assert_eq!(ctx.memory().used(), 0);
    let (mol, basis) = fixture::molecule(4.5, Point::bohr(0., 0., 0.));
    let model = fixture::potential(11);
    let sites = [Site {
        atom: 0,
        potential: &model,
    }];
    let mut settings = analytic::DirectionalSettings::default();
    settings.value.max_rounds = 1;
    let one = extended::work_plan(&ctx, &mol, &basis, &sites, ENVELOPE, settings).unwrap();
    assert_eq!(one.max_radial_nodes, 4416);
    assert!(one.value_bytes < two.value_bytes);
    let full = extended::work_plan(
        &ctx,
        &mol,
        &basis,
        &sites,
        ENVELOPE,
        analytic::DirectionalSettings::default(),
    )
    .unwrap();
    // One assigned ECP leaves Cl all-electron; two assignments remove both
    // ten-electron cores. Only sequential-site memory peaks are invariant.
    assert_eq!(
        (
            full.functions,
            full.max_radial_nodes,
            full.value_bytes,
            full.directional_bytes
        ),
        (
            two.functions,
            two.max_radial_nodes,
            two.value_bytes,
            two.directional_bytes
        )
    );
    assert_eq!((full.occupation.alpha, full.occupation.beta), (9, 9));
    assert_eq!((two.occupation.alpha, two.occupation.beta), (4, 4));
    assert_eq!(ctx.memory().used(), 0);
}
