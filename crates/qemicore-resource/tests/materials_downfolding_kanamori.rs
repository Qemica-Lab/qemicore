//! The downfolding term of a multi-orbital Hubbard–Kanamori model: the
//! finite-difference sensitivities to the hoppings, `U`, `U′` and `J`
//! against the Hellmann–Feynman expectation values of the exact ground
//! state, Euler's identity, and the closed form of a filled shell.

use qemicore_common::{
    QError,
    ctx::Ctx,
    schema::error_term::{Combination, TermKind},
};
use qemicore_resource::materials::downfolding::{self, Model, Parameter, Uncertain};
use qemicore_wannier::{
    hubbard::{Bond, Boundary, Cluster, Filling},
    kanamori::{self, Form},
};

fn param(parameter: Parameter, name: &str, dp: f64) -> Uncertain {
    Uncertain {
        parameter,
        name: name.into(),
        uncertainty: dp,
        source: "test".into(),
        step: None,
    }
}

/// Two sites of two orbitals, Hartree-sized parameters, no levels (so the
/// energy is homogeneous of degree one in t, U, U′, J).
fn two_sites(form: Form) -> kanamori::Model {
    kanamori::Model {
        sites: 2,
        orbitals: 2,
        levels: vec![0.0; 4],
        bonds: vec![
            Bond {
                i: 0,
                j: 2,
                t: 0.10,
            },
            Bond {
                i: 1,
                j: 3,
                t: 0.07,
            },
            Bond {
                i: 0,
                j: 3,
                t: 0.02,
            },
        ],
        u: 0.30,
        u_prime: 0.19,
        j: 0.045,
        form,
    }
}

fn all_parameters() -> Vec<Uncertain> {
    vec![
        param(Parameter::Hopping { bonds: vec![0, 1] }, "t", 0.005),
        param(Parameter::Hopping { bonds: vec![2] }, "t'", 0.002),
        param(Parameter::OnSite, "U", 0.02),
        param(Parameter::InterOrbital, "U′", 0.015),
        param(Parameter::Exchange, "J", 0.005),
    ]
}

#[test]
fn sensitivities_equal_the_hellmann_feynman_values_and_satisfy_euler() {
    let ctx = Ctx::new();
    for form in [Form::Full, Form::DensityDensity] {
        let model = two_sites(form);
        for filling in [Filling { up: 2, down: 2 }, Filling { up: 2, down: 1 }] {
            let result = downfolding::run_kanamori(
                &ctx,
                &model,
                filling,
                &all_parameters(),
                Combination::Linear,
            )
            .unwrap();
            assert_eq!(result.sites, 2);
            assert_eq!(result.solves, 1 + 4 * 5);
            // The exact ground state, read independently of the differences.
            let exact = kanamori::run(&ctx, &model, filling).unwrap();
            let hf = [
                exact.hopping_derivative(&model, &[0, 1]) / 2.0,
                exact.hopping_derivative(&model, &[2]) / 2.0,
                exact.intra / 2.0,
                exact.inter / 2.0,
                exact.exchange / 2.0,
            ];
            for (s, h) in result.sensitivities.iter().zip(hf) {
                assert_eq!(s.hellmann_feynman.unwrap().to_bits(), h.to_bits());
                let gap = (s.derivative - h).abs();
                assert!(gap < 1e-7, "{form:?} {filling:?} {}: {gap:e}", s.name);
                assert!(gap <= s.derivative_error + 1e-9, "{}: {s:?}", s.name);
            }
            assert!(
                result.warnings.is_empty(),
                "{form:?} {filling:?}: {:?}",
                result.warnings
            );
            // Euler: E is homogeneous of degree one in (t_b, U, U′, J), so
            // with every bond its own parameter Σ p ∂E/∂p = E per site.
            let per_bond = [
                param(Parameter::Hopping { bonds: vec![0] }, "t0", 0.0),
                param(Parameter::Hopping { bonds: vec![1] }, "t1", 0.0),
                param(Parameter::Hopping { bonds: vec![2] }, "t2", 0.0),
                param(Parameter::OnSite, "U", 0.0),
                param(Parameter::InterOrbital, "U′", 0.0),
                param(Parameter::Exchange, "J", 0.0),
            ];
            let split =
                downfolding::run_kanamori(&ctx, &model, filling, &per_bond, Combination::Linear)
                    .unwrap();
            let euler: f64 = split
                .sensitivities
                .iter()
                .map(|s| s.value * s.derivative)
                .sum();
            assert!(
                (euler - split.energy_per_site).abs() < 1e-8,
                "{euler} vs {}",
                split.energy_per_site
            );
            assert_eq!(split.term.plus.to_bits(), 0.0_f64.to_bits());
            assert_eq!(result.term.kind, TermKind::Downfolding);
        }
    }
}

#[test]
fn a_filled_four_orbital_shell_has_the_closed_form_sensitivities() {
    // Four orbitals per cell, eight electrons: one state, energy per cell
    // 4U + 24U′ − 12J whatever the hoppings, on one cell and on two.
    let ctx = Ctx::new();
    let one_cell = kanamori::Model {
        sites: 1,
        orbitals: 4,
        levels: vec![0.0; 4],
        bonds: vec![
            Bond {
                i: 0,
                j: 1,
                t: 0.05,
            },
            Bond {
                i: 2,
                j: 3,
                t: 0.05,
            },
        ],
        u: 0.1604,
        u_prime: 0.11,
        j: 0.02,
        form: Form::Full,
    };
    let mut two_cells = one_cell.clone();
    two_cells.sites = 2;
    two_cells.levels = vec![0.0; 8];
    two_cells.bonds = (0..4)
        .map(|a| Bond {
            i: a,
            j: a + 4,
            t: 0.08,
        })
        .collect();
    for (model, filling) in [
        (&one_cell, Filling { up: 4, down: 4 }),
        (&two_cells, Filling { up: 8, down: 8 }),
    ] {
        let parameters = vec![
            param(Parameter::Hopping { bonds: vec![0, 1] }, "t", 0.01),
            param(Parameter::OnSite, "U", 0.01),
            param(Parameter::InterOrbital, "U′", 0.01),
            param(Parameter::Exchange, "J", 0.01),
        ];
        let result =
            downfolding::run_kanamori(&ctx, model, filling, &parameters, Combination::Linear)
                .unwrap();
        let expected = [0.0, 4.0, 24.0, -12.0];
        for (s, e) in result.sensitivities.iter().zip(expected) {
            assert!(
                (s.derivative - e).abs() < 1e-9,
                "{}: {}",
                s.name,
                s.derivative
            );
            assert!(s.curvature.abs() < 1e-6);
        }
        let closed = 4.0 * model.u + 24.0 * model.u_prime - 12.0 * model.j;
        assert!((result.energy_per_site - closed).abs() < 1e-12);
        // The term is then exactly linear: Σ |S| δp, plus the stated errors.
        let linear = (4.0 + 24.0 + 12.0) * 0.01;
        assert!(result.term.plus >= linear - 1e-9);
        assert!(result.term.plus < linear + 1e-6);
    }
}

#[test]
fn one_orbital_kanamori_is_the_one_band_term() {
    // The one-orbital Kanamori model of a cluster gives the term of the
    // one-band solver: the same energies, so the same differences.
    let ctx = Ctx::new();
    let cluster = Cluster::chain(4, 0.1, 0.3, Boundary::Open).unwrap();
    let filling = Filling { up: 2, down: 2 };
    let params = [
        param(
            Parameter::Hopping {
                bonds: vec![0, 1, 2],
            },
            "t",
            0.01,
        ),
        param(Parameter::OnSite, "U", 0.02),
    ];
    let one = downfolding::run(
        &ctx,
        &Model::Cluster {
            cluster: cluster.clone(),
            filling,
        },
        &params,
        Combination::Linear,
    )
    .unwrap();
    let multi = downfolding::run_kanamori(
        &ctx,
        &kanamori::Model::from_cluster(&cluster),
        filling,
        &params,
        Combination::Linear,
    )
    .unwrap();
    for (a, b) in one.sensitivities.iter().zip(&multi.sensitivities) {
        assert_eq!(a.derivative.to_bits(), b.derivative.to_bits());
        assert!((a.hellmann_feynman.unwrap() - b.hellmann_feynman.unwrap()).abs() < 1e-12);
    }
    assert_eq!(one.term.plus.to_bits(), multi.term.plus.to_bits());
}

#[test]
fn malformed_and_unsupported_multi_orbital_inputs_are_refused() {
    let ctx = Ctx::new();
    let model = two_sites(Form::Full);
    let f = Filling { up: 2, down: 2 };
    let run = |m: &kanamori::Model, filling, p: &[Uncertain]| {
        downfolding::run_kanamori(&ctx, m, filling, p, Combination::Linear)
    };
    let invalid = |r: Result<_, QError>| matches!(r, Err(QError::InvalidInput { .. }));
    let u_prime = param(Parameter::InterOrbital, "U′", 0.01);
    let j = param(Parameter::Exchange, "J", 0.01);
    assert!(invalid(run(&model, f, &[u_prime.clone(), u_prime.clone()])));
    assert!(invalid(run(&model, f, &[j.clone(), j.clone()])));
    assert!(invalid(run(
        &model,
        f,
        &[param(Parameter::Hopping { bonds: vec![3] }, "t", 0.01)]
    )));
    assert!(invalid(run(
        &model,
        Filling { up: 5, down: 0 },
        std::slice::from_ref(&j)
    )));
    let one_orbital =
        kanamori::Model::from_cluster(&Cluster::chain(2, 0.1, 0.3, Boundary::Open).unwrap());
    assert!(invalid(run(
        &one_orbital,
        Filling { up: 1, down: 1 },
        std::slice::from_ref(&j)
    )));
    // The solver's ceilings pass through.
    let mut big = model.clone();
    big.sites = 9;
    big.levels = vec![0.0; 18];
    assert!(matches!(
        run(&big, f, std::slice::from_ref(&j)),
        Err(QError::Unsupported { .. })
    ));
    // The one-band entry point still refuses U′ and J by name, pointing to
    // the multi-orbital solver.
    let cluster = Model::Cluster {
        cluster: Cluster::chain(2, 0.1, 0.3, Boundary::Open).unwrap(),
        filling: Filling { up: 1, down: 1 },
    };
    match downfolding::run(&ctx, &cluster, &[u_prime], Combination::Linear) {
        Err(QError::Unsupported { hint: Some(h), .. }) => {
            assert!(h.contains("multi-orbital model needs a multi-orbital solver"));
            assert!(h.contains("run_kanamori"));
        }
        other => panic!("{other:?}"),
    }
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert!(matches!(
        downfolding::run_kanamori(&cancelled, &model, f, &[j], Combination::Linear),
        Err(QError::Cancelled { .. })
    ));
}
