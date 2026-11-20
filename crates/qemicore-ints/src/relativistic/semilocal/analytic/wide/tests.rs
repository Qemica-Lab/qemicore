use super::*;
use crate::relativistic::{
    ecp,
    semilocal::{analytic, analytic_radial, prepare},
};
use qemicore_basis::{
    Shell,
    ecp::{GaussianTerm, LocalEcp, ProjectorChannel, SemilocalEcp},
};
use qemicore_mol::{Atom, Point};
use qemicore_tensor::dual::Dual;

fn fixture() -> (Molecule, BasisSet, SemilocalEcp) {
    let mol = Molecule::new(
        vec![
            Atom::new("He", Point::bohr(0., 0., 0.)).unwrap(),
            Atom::new("He", Point::bohr(32., 0., 0.)).unwrap(),
        ],
        0,
        1,
    )
    .unwrap();
    let basis = BasisSet {
        name: "wide public synthetic model".into(),
        shells: (0..2)
            .map(|atom| Shell::new(0, vec![16.], &[1.], mol.atoms[atom].position, atom).unwrap())
            .collect(),
    };
    let model = SemilocalEcp::new(
        LocalEcp::new(2, 0, vec![]).unwrap(),
        vec![
            ProjectorChannel::new(0, vec![GaussianTerm::new(0, 16. / 65536., 1.).unwrap()])
                .unwrap(),
        ],
    )
    .unwrap();
    (mol, basis, model)
}

fn close(got: f64, expected: f64, tolerance: f64) {
    assert!(
        (got - expected).abs() <= tolerance,
        "{got:e} != {expected:e}; tolerance {tolerance:e}"
    );
}

fn bits(values: &[f64]) -> Vec<u64> {
    values.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn public_wide_values_and_derivatives_match_closed_far_projection_and_raw_kernel() {
    let (mol, basis, model) = fixture();
    let ctx = Ctx::new();
    let sites = [Site {
        atom: 0,
        potential: &model,
    }];
    let settings = Settings::default();
    let got = terms(&ctx, &mol, &basis, &sites, settings).unwrap();
    let direction = [[0.; 3], [1., 0., 0.]];
    let tangent = directional_terms(
        &ctx,
        &mol,
        &basis,
        &sites,
        &direction,
        DirectionalSettings::default(),
    )
    .unwrap();
    let bare = ecp::local_directional_terms(&ctx, &mol, &basis, &[], &direction).unwrap();
    let d: f64 = 32.;
    let a = 16.;
    let b = 16. / 65536.;
    let c: f64 = 2. * a + b;
    let q = 2. * a * b / c;
    let prefactor = std::f64::consts::PI.powf(1.5) * basis.shells[1].coefficients[0].powi(2)
        / (4. * a * a * c.sqrt());
    let e1 = (-q * d * d).exp();
    let e2 = (-2. * a * d * d).exp();
    let exact = prefactor * (e1 - e2) / d.powi(2);
    let derivative =
        prefactor * ((-2. * q * d * e1 + 4. * a * d * e2) / d.powi(2) - 2. * (e1 - e2) / d.powi(3));
    assert!(exact > 1e-6 && derivative.abs() > 1e-8);
    close(
        got.hamiltonian.attraction.get(1, 1),
        bare.hamiltonian.attraction.get(1, 1) + exact,
        2e-12,
    );
    close(
        tangent.hamiltonian.attraction_derivative.get(1, 1),
        bare.attraction_derivative.get(1, 1) + derivative,
        2e-12,
    );
    let shells = prepare(&basis);
    let raw =
        analytic_radial::wide::integrate(&ctx, &shells, &[[0.; 3], [-32., 0., 0.]], &model, 16)
            .unwrap();
    assert_eq!(got.refinement[0].radial_order, raw.order);
    assert_eq!(
        (raw.order, got.refinement[0].comparison_order),
        (2384, 1788)
    );
    for mu in 0..2 {
        for nu in 0..2 {
            let expected = bare.hamiltonian.attraction.get(mu, nu) + raw.matrix[mu * 2 + nu];
            assert_eq!(
                got.hamiltonian.attraction.get(mu, nu).to_bits(),
                expected.to_bits()
            );
        }
    }
    drop(raw);
    assert!(got.refinement[0].value.net <= settings.tolerance);
    assert!(got.refinement[0].value.term_sum <= settings.tolerance);
    assert!(got.refinement[0].derivative.is_none());
    assert!(tangent.refinement[0].derivative.as_ref().unwrap().term_sum <= 1e-10);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn wide_complete_cartesian_and_pure_spd_blocks_match_exact_local_derivatives() {
    let (mut mol, _, _) = fixture();
    mol.atoms[1].position = Point::bohr(19.2, 0., 25.6);
    let ctx = Ctx::new();
    let corrections: Vec<_> = [-2, -1, 0, 2]
        .into_iter()
        .map(|p| GaussianTerm::new(p, 16. / 65536., 0.1 * f64::from(p + 3)).unwrap())
        .collect();
    let local = LocalEcp::new(2, 0, corrections.clone()).unwrap();
    let model = SemilocalEcp::new(
        LocalEcp::new(2, 0, vec![]).unwrap(),
        (0..=2)
            .map(|l| ProjectorChannel::new(l, corrections.clone()).unwrap())
            .collect(),
    )
    .unwrap();
    let sites = [Site {
        atom: 0,
        potential: &model,
    }];
    let direction = [[0.1, -0.2, 0.3], [-0.2, 0.3, 0.1]];
    for pure in [false, true] {
        let mut basis = BasisSet {
            name: "wide public spd".into(),
            shells: vec![],
        };
        for atom in 0..2 {
            for l in 0..=2 {
                let mut s = Shell::new(
                    l,
                    vec![16., 16. / 65536.],
                    &[0.7, 0.3],
                    mol.atoms[atom].position,
                    atom,
                )
                .unwrap();
                s.pure = pure;
                basis.shells.push(s);
            }
        }
        let got = directional_terms_on_finest_mesh(
            &ctx,
            &mol,
            &basis,
            &sites,
            &direction,
            DirectionalSettings::default(),
        )
        .unwrap();
        let exact = ecp::local_directional_terms(
            &ctx,
            &mol,
            &basis,
            &[ecp::Site {
                atom: 0,
                potential: &local,
            }],
            &direction,
        )
        .unwrap();
        for mu in 0..if pure { 9 } else { 10 } {
            for nu in 0..basis.n_functions() {
                close(
                    got.hamiltonian.hamiltonian.attraction.get(mu, nu),
                    exact.hamiltonian.attraction.get(mu, nu),
                    3e-10,
                );
                close(
                    got.hamiltonian.attraction_derivative.get(mu, nu),
                    exact.attraction_derivative.get(mu, nu),
                    3e-9,
                );
            }
        }
        assert_eq!(
            (
                got.refinement[0].radial_order,
                got.refinement[0].comparison_order
            ),
            (3576, 2980)
        );
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn local_only_keeps_exact_identity_and_legacy_routes_keep_their_limits() {
    let (mol, basis, model) = fixture();
    let ctx = Ctx::new();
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
    let local_model = SemilocalEcp::new(LocalEcp::new(2, 0, vec![]).unwrap(), vec![]).unwrap();
    let local_sites = [Site {
        atom: 0,
        potential: &local_model,
    }];
    let expected = ecp::local_terms(&ctx, &mol, &basis, &[]).unwrap();
    let got = terms(&ctx, &mol, &basis, &local_sites, Settings::default()).unwrap();
    assert!(got.refinement.is_empty());
    assert_eq!(
        bits(got.hamiltonian.attraction.as_slice()),
        bits(expected.attraction.as_slice())
    );
    assert_eq!(got.hamiltonian.occupation, expected.occupation);
    assert_eq!(
        got.hamiltonian.nuclear_repulsion.to_bits(),
        expected.nuclear_repulsion.to_bits()
    );
    let direction = [[0.; 3], [0.2, -0.3, 0.1]];
    let expected = ecp::local_directional_terms(&ctx, &mol, &basis, &[], &direction).unwrap();
    let got = directional_terms_on_finest_mesh(
        &ctx,
        &mol,
        &basis,
        &local_sites,
        &direction,
        DirectionalSettings::default(),
    )
    .unwrap();
    assert!(got.refinement.is_empty());
    assert_eq!(
        bits(got.hamiltonian.attraction_derivative.as_slice()),
        bits(expected.attraction_derivative.as_slice())
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn finest_wide_mesh_is_seed_site_and_worker_independent() {
    let (mol, basis, model) = fixture();
    let ctx = Ctx::new();
    let sites = [
        Site {
            atom: 1,
            potential: &model,
        },
        Site {
            atom: 0,
            potential: &model,
        },
    ];
    let settings = DirectionalSettings::default();
    let direction = [[0.; 3], [0.2, 0.3, -0.1]];
    let baseline =
        directional_terms_on_finest_mesh(&ctx, &mol, &basis, &sites, &direction, settings).unwrap();
    assert_eq!(
        baseline
            .refinement
            .iter()
            .map(|r| r.atom)
            .collect::<Vec<_>>(),
        [0, 1]
    );
    for seed in [[[0.; 3]; 2], [[0.2, 0.3, -0.1]; 2], direction] {
        let got =
            directional_terms_on_finest_mesh(&ctx, &mol, &basis, &sites, &seed, settings).unwrap();
        assert_eq!(
            bits(got.hamiltonian.hamiltonian.attraction.as_slice()),
            bits(baseline.hamiltonian.hamiltonian.attraction.as_slice())
        );
        if bits(&seed[0]) == bits(&seed[1]) {
            assert!(
                got.hamiltonian
                    .attraction_derivative
                    .as_slice()
                    .iter()
                    .all(|x| x.abs() < 1e-13)
            );
        }
    }
    for threads in [1, 2, 8] {
        let got = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                directional_terms_on_finest_mesh(
                    &ctx,
                    &mol,
                    &basis,
                    &[sites[1], sites[0]],
                    &direction,
                    settings,
                )
                .unwrap()
            });
        assert_eq!(got.refinement, baseline.refinement);
        assert_eq!(
            bits(got.hamiltonian.hamiltonian.attraction.as_slice()),
            bits(baseline.hamiltonian.hamiltonian.attraction.as_slice())
        );
        assert_eq!(
            bits(got.hamiltonian.attraction_derivative.as_slice()),
            bits(baseline.hamiltonian.attraction_derivative.as_slice())
        );
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn wide_public_refuses_invalid_domain_controls_and_attachment() {
    let (mol, basis, model) = fixture();
    let ctx = Ctx::new();
    let sites = [Site {
        atom: 0,
        potential: &model,
    }];
    for settings in [
        Settings {
            tolerance: f64::NAN,
            ..Settings::default()
        },
        Settings {
            max_rounds: 0,
            ..Settings::default()
        },
        Settings {
            max_rounds: 3,
            ..Settings::default()
        },
    ] {
        assert_eq!(
            terms(&ctx, &mol, &basis, &sites, settings)
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
    }
    for kind in 0..5 {
        let mut invalid = basis.clone();
        match kind {
            0 => invalid.shells[0].exponents[0] = f64::from_bits(16_f64.to_bits() + 1),
            1 => invalid.shells[0].center.x += 0.1,
            2 => invalid.shells[0].exponents[0] = f64::NAN,
            3 => invalid.shells[0].coefficients[0] = 1e6 + 1.,
            _ => invalid.shells[0].l = u32::MAX,
        }
        assert_eq!(
            terms(&ctx, &mol, &invalid, &sites, Settings::default())
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
    let mut distant_mol = mol.clone();
    let mut distant_basis = basis.clone();
    distant_mol.atoms[1].position.x = f64::from_bits(32_f64.to_bits() + 1);
    distant_basis.shells[1].center = distant_mol.atoms[1].position;
    assert!(
        terms(
            &ctx,
            &distant_mol,
            &distant_basis,
            &sites,
            Settings::default()
        )
        .is_err()
    );
    for assignments in [
        vec![sites[0], sites[0]],
        vec![Site {
            atom: 2,
            potential: &model,
        }],
    ] {
        assert!(terms(&ctx, &mol, &basis, &assignments, Settings::default()).is_err());
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn wide_directional_controls_and_cancellation_are_typed() {
    let (mol, basis, model) = fixture();
    let ctx = Ctx::new();
    let sites = [Site {
        atom: 0,
        potential: &model,
    }];
    for seed in [
        vec![[0.; 3]],
        vec![[f64::NAN, 0., 0.]; 2],
        vec![[1.1, 0., 0.]; 2],
    ] {
        assert!(
            directional_terms(
                &ctx,
                &mol,
                &basis,
                &sites,
                &seed,
                DirectionalSettings::default()
            )
            .is_err()
        );
    }
    assert!(
        directional_terms(
            &ctx,
            &mol,
            &basis,
            &sites,
            &[[0.; 3]; 2],
            DirectionalSettings {
                derivative_tolerance: f64::NAN,
                ..DirectionalSettings::default()
            }
        )
        .is_err()
    );
    ctx.cancel_token().cancel();
    assert_eq!(
        terms(&ctx, &mol, &basis, &sites, Settings::default())
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn wide_public_admission_prices_both_simultaneously_live_radial_meshes() {
    // Independent exact quote for this two-AO/one-term value fixture. Driver
    // scratch survives local assembly and both retained fine/coarse results.
    fn quote(radial: usize) -> u64 {
        ((1 << 20) + (8 * radial + 128) * 8 + (4 * 3 * radial + 3 + 4 + 18 + 2 * radial) * 8) as u64
    }
    let (mol, basis, model) = fixture();
    let sites = [Site {
        atom: 0,
        potential: &model,
    }];
    let peak = (2 << 20) + quote(2384) + quote(1788);
    let settings = Settings {
        max_rounds: 1,
        ..Settings::default()
    };
    let ctx = Ctx::new().with_memory_limit(peak);
    terms(&ctx, &mol, &basis, &sites, settings).unwrap();
    assert_eq!(ctx.memory().used(), 0);
    let low = Ctx::new().with_memory_limit(peak - 1);
    assert_eq!(
        terms(&low, &mol, &basis, &sites, settings)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(low.memory().used(), 0);
    let tiny = Ctx::new().with_memory_limit(1);
    assert_eq!(
        directional_terms_on_finest_mesh(
            &tiny,
            &mol,
            &basis,
            &sites,
            &[[0.; 3]; 2],
            DirectionalSettings::default()
        )
        .unwrap_err()
        .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(tiny.memory().used(), 0);
}

#[test]
fn wide_refinement_cannot_hide_raw_term_or_derivative_changes() {
    let (mol, basis, _) = fixture();
    let ctx = Ctx::new();
    let model = SemilocalEcp::new(
        LocalEcp::new(2, 0, vec![]).unwrap(),
        vec![
            ProjectorChannel::new(
                0,
                [1e6, -1e6]
                    .into_iter()
                    .map(|coefficient| GaussianTerm::new(2, 16. / 65536., coefficient).unwrap())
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
    let value_error = terms(
        &ctx,
        &mol,
        &basis,
        &sites,
        Settings {
            tolerance: 1e-13,
            max_rounds: 2,
        },
    )
    .unwrap_err();
    assert_eq!(value_error.code(), "NUMERIC");
    assert!(value_error.to_string().contains("net: 0.0"));
    let settings = DirectionalSettings {
        value: Settings {
            tolerance: 1e-6,
            max_rounds: 2,
        },
        derivative_tolerance: 1e-13,
    };
    terms(&ctx, &mol, &basis, &sites, settings.value).unwrap();
    let error = directional_terms(
        &ctx,
        &mol,
        &basis,
        &sites,
        &[[0.; 3], [1., 0., 0.]],
        settings,
    )
    .unwrap_err();
    assert_eq!(error.code(), "NUMERIC");
    assert!(error.to_string().contains("radial refinement"));
    // Both comparisons remain explicit even when the complete correction is zero.
    let shells = prepare(&basis);
    let offsets = [
        [Dual::constant(0.); 3],
        [
            Dual {
                value: -32.,
                derivative: -1.,
            },
            Dual::constant(0.),
            Dual::constant(0.),
        ],
    ];
    let fine = analytic_radial::wide::integrate(&ctx, &shells, &offsets, &model, 24).unwrap();
    let coarse = analytic_radial::wide::integrate(&ctx, &shells, &offsets, &model, 20).unwrap();
    let values = fine.difference(&coarse, |x| x.value).unwrap();
    let derivatives = fine.difference(&coarse, |x| x.derivative).unwrap();
    assert_eq!(values.net.to_bits(), 0_f64.to_bits());
    assert_eq!(derivatives.net.to_bits(), 0_f64.to_bits());
    assert!(values.term_sum > 1e-13 && values.term_sum <= 1e-6);
    assert!(derivatives.term_sum > 1e-13);
    drop((fine, coarse));
    assert_eq!(ctx.memory().used(), 0);
}
