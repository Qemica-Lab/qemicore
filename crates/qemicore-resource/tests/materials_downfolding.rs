//! The downfolding term: sensitivities of a model's ground-state energy to its
//! parameters, against closed forms and the Hellmann–Feynman theorem.
//!
//! Every reference here is independent of the finite differences under test:
//! the Hubbard dimer's closed-form energy, the free-fermion energy and double
//! occupancy of an open chain at `U = 0` from its sine eigenvectors, the
//! Hellmann–Feynman expectation values `⟨Σ n↑n↓⟩` and `⟨K⟩/t` read off the
//! exact eigenvector, and Euler's identity for the energy, which is
//! homogeneous of degree one in `(t, U)`.

use qemicore_common::{
    QError,
    ctx::Ctx,
    schema::error_term::{Combination, ConfidenceBasis, TermKind},
};
use qemicore_resource::materials::downfolding::{
    self, MAX_PARAMETERS, Model, Parameter, Uncertain,
};
use qemicore_wannier::{
    dmft::Settings,
    hubbard::{Bond, Boundary, Cluster, Filling},
};

fn hopping(bonds: Vec<usize>, name: &str, dp: f64) -> Uncertain {
    Uncertain {
        parameter: Parameter::Hopping { bonds },
        name: name.into(),
        uncertainty: dp,
        source: "test".into(),
        step: None,
    }
}

fn on_site(dp: f64) -> Uncertain {
    Uncertain {
        parameter: Parameter::OnSite,
        name: "U".into(),
        uncertainty: dp,
        source: "test".into(),
        step: None,
    }
}

fn cluster_model(cluster: Cluster) -> Model {
    let filling = Filling::half(cluster.sites).unwrap();
    Model::Cluster { cluster, filling }
}

#[test]
fn the_dimer_sensitivities_equal_the_closed_form_derivatives() {
    // E = (U − √(U² + 16t²))/2 for the dimer's (1, 1) ground state; per site
    // ∂(E/2)/∂U = (1 − U/r)/4 and ∂(E/2)/∂t = −4t/r, r = √(U² + 16t²).
    for (t, u) in [(0.1, 0.0), (0.1, 0.16), (0.05, 0.4)] {
        let cluster = Cluster::chain(2, t, u, Boundary::Open).unwrap();
        let result = downfolding::run(
            &Ctx::new(),
            &cluster_model(cluster),
            &[hopping(vec![0], "t", 0.01), on_site(0.02)],
            Combination::Linear,
        )
        .unwrap();
        let r = (u * u + 16.0 * t * t).sqrt();
        assert!((result.energy_per_site - 0.25 * (u - r)).abs() < 1e-12);
        let dt = &result.sensitivities[0];
        let du = &result.sensitivities[1];
        let exact_t = -4.0 * t / r;
        let exact_u = 0.25 * (1.0 - u / r);
        for (s, exact) in [(dt, exact_t), (du, exact_u)] {
            let miss = (s.derivative - exact).abs();
            assert!(
                miss <= s.derivative_error.max(1e-10) && miss < 1e-6,
                "t = {t}, U = {u}, {}: {} vs {exact}, stated error {}",
                s.name,
                s.derivative,
                s.derivative_error
            );
            let hf = s.hellmann_feynman.unwrap();
            assert!((hf - exact).abs() < 1e-10, "{}: HF {hf} vs {exact}", s.name);
        }
        assert!(result.warnings.is_empty(), "{:?}", result.warnings);
    }
}

#[test]
fn hubbard_clusters_match_hellmann_feynman_to_the_finite_difference_error() {
    let ctx = Ctx::new();
    for cluster in [
        Cluster::chain(4, 0.1, 0.2, Boundary::Open).unwrap(),
        Cluster::chain(6, 0.1, 0.4, Boundary::Periodic).unwrap(),
        Cluster::rectangle(2, 2, 0.1, 0.3, [Boundary::Open; 2]).unwrap(),
    ] {
        let all = (0..cluster.bonds.len()).collect();
        let result = downfolding::run(
            &ctx,
            &cluster_model(cluster.clone()),
            &[hopping(all, "t", 0.005), on_site(0.01)],
            Combination::Linear,
        )
        .unwrap();
        for s in &result.sensitivities {
            let hf = s.hellmann_feynman.unwrap();
            let miss = (s.derivative - hf).abs();
            assert!(
                miss <= s.derivative_error + 1e-12,
                "{} sites, {}: FD {} vs HF {hf}, stated error {}",
                cluster.sites,
                s.name,
                s.derivative,
                s.derivative_error
            );
            assert!(miss < 1e-8, "{miss}");
        }
        // Linear combination: Σ (|S| + σ)δp + ½|C|δp².
        let total = result.sensitivities.iter().fold(0.0, |a, s| {
            a + (s.derivative.abs() + s.derivative_error) * s.uncertainty
                + 0.5 * s.curvature.abs() * s.uncertainty * s.uncertainty
        });
        assert!((result.term.magnitude() - total).abs() < 1e-15);
        assert_eq!(result.solves, 9);
    }
}

#[test]
fn at_u_zero_the_sensitivities_are_the_free_fermion_closed_forms() {
    // Open chain of four sites, half filling, U = 0: levels −2t cos(πm/5),
    // orbitals φ_m(i) = √(2/5) sin(π m i/5), i, m = 1..4; two of each spin in
    // m = 1, 2.
    let t = 0.1;
    let n = 4;
    let cluster = Cluster::chain(n, t, 0.0, Boundary::Open).unwrap();
    let pi = std::f64::consts::PI;
    let energy = 2.0 * (1..=2).fold(0.0, |s, m| s - 2.0 * t * (pi * f64::from(m) / 5.0).cos());
    let per_site = energy / n as f64;
    let double = (1..=4)
        .map(|i| {
            let occ = (1..=2).fold(0.0, |s, m| {
                s + 0.4 * (pi * f64::from(m) * f64::from(i) / 5.0).sin().powi(2)
            });
            occ * occ
        })
        .sum::<f64>()
        / n as f64;
    let result = downfolding::run(
        &Ctx::new(),
        &cluster_model(cluster),
        &[hopping(vec![0, 1, 2], "t", 0.01), on_site(0.05)],
        Combination::Linear,
    )
    .unwrap();
    assert!((result.energy_per_site - per_site).abs() < 1e-12);
    // E is linear in t at U = 0: ∂E/∂t = E/t.
    assert!((result.sensitivities[0].derivative - per_site / t).abs() < 1e-9);
    assert!(result.sensitivities[0].curvature.abs() < 1e-6);
    // ∂E/∂U at U = 0 is the Wick double occupancy Σ_i n_i↑ n_i↓ per site.
    assert!((result.sensitivities[1].derivative - double).abs() < 1e-8);
}

#[test]
fn euler_identity_holds_with_two_hopping_groups() {
    // A dimerised chain, t₁ on the outer bonds and t₂ on the middle one:
    // E(λt₁, λt₂, λU) = λE, so t₁∂E/∂t₁ + t₂∂E/∂t₂ + U∂E/∂U = E.
    let bonds = [
        Bond {
            i: 0,
            j: 1,
            t: 0.12,
        },
        Bond {
            i: 1,
            j: 2,
            t: 0.07,
        },
        Bond {
            i: 2,
            j: 3,
            t: 0.12,
        },
    ];
    let cluster = Cluster::new(4, &bonds, 0.25).unwrap();
    let result = downfolding::run(
        &Ctx::new(),
        &cluster_model(cluster),
        &[
            hopping(vec![0, 2], "t1", 0.004),
            hopping(vec![1], "t2", 0.002),
            on_site(0.01),
        ],
        Combination::Quadrature,
    )
    .unwrap();
    let s = &result.sensitivities;
    let euler = 0.12 * s[0].derivative + 0.07 * s[1].derivative + 0.25 * s[2].derivative;
    assert!(
        (euler - result.energy_per_site).abs() < 1e-9,
        "{euler} vs {}",
        result.energy_per_site
    );
    // Hellmann–Feynman for a hopping group exists only for every bond at one
    // amplitude.
    assert!(s[0].hellmann_feynman.is_none() && s[1].hellmann_feynman.is_none());
    assert!(s[2].hellmann_feynman.is_some());
    let quadrature = s
        .iter()
        .fold(0.0, |a, x| a + x.contribution * x.contribution)
        .sqrt();
    assert!((result.term.magnitude() - quadrature).abs() < 1e-15);
    let linear = s.iter().fold(0.0, |a, x| a + x.contribution);
    assert!(result.term.magnitude() <= linear);
}

#[test]
fn zero_parameter_errors_give_a_zero_term_of_the_downfolding_kind() {
    let cluster = Cluster::chain(4, 0.1, 0.3, Boundary::Open).unwrap();
    let result = downfolding::run(
        &Ctx::new(),
        &cluster_model(cluster),
        &[hopping(vec![0, 1, 2], "t", 0.0), on_site(0.0)],
        Combination::Linear,
    )
    .unwrap();
    assert_eq!(result.term.magnitude().to_bits(), 0.0_f64.to_bits());
    assert_eq!(result.term.kind, TermKind::Downfolding);
    assert_eq!(result.term.basis, ConfidenceBasis::Heuristic);
    assert_eq!(result.term.minus.to_bits(), result.term.plus.to_bits());
    assert!(result.sensitivities.iter().all(|s| s.derivative != 0.0));
    let source = result.term.source.unwrap();
    assert!(source.contains("not the subspace truncation"), "{source}");
}

#[test]
fn a_parameter_error_outside_the_linear_regime_is_flagged_and_widens_the_term() {
    let cluster = Cluster::chain(2, 0.1, 0.3, Boundary::Open).unwrap();
    let result = downfolding::run(
        &Ctx::new(),
        &cluster_model(cluster),
        &[on_site(0.3)],
        Combination::Linear,
    )
    .unwrap();
    let s = &result.sensitivities[0];
    assert!(s.contribution > s.derivative.abs() * s.uncertainty);
    assert!(
        result.warnings.iter().any(|w| w.contains("linear regime")),
        "{:?}",
        result.warnings
    );
}

#[test]
fn dmft_sensitivities_on_the_bethe_lattice() {
    // U = 1, D = 1, half filling, three bath sites. The reference is the
    // Hellmann–Feynman pair an exact lattice solver's derivatives would equal,
    // ⟨n↑n↓⟩ for U and E_kin/t for t, read off a separate DMFT run. A
    // discrete-bath DMFT energy does not satisfy it exactly (measured here:
    // 3 % for U, 9 % for t with three bath sites; 1.8 % and 1.3 % with five,
    // outside the suite), so the agreement is held at that level and the
    // difference must appear in the stated error and the term.
    let settings = Settings {
        frequencies: 128,
        fit_frequencies: 48,
        tolerance: 1e-9,
        max_iterations: 300,
        ..Settings::new(1.0, 0.5)
    };
    let model = Model::Bethe {
        half_bandwidth: 1.0,
        settings: settings.clone(),
    };
    let result = downfolding::run(
        &Ctx::new(),
        &model,
        &[hopping(vec![], "t", 0.01), on_site(0.02)],
        Combination::Linear,
    )
    .unwrap();
    let dmft = qemicore_wannier::dmft::run(
        &Ctx::new(),
        &qemicore_wannier::dmft::Lattice::Bethe {
            half_bandwidth: 1.0,
        },
        &settings,
    )
    .unwrap();
    let [st, su] = [&result.sensitivities[0], &result.sensitivities[1]];
    let kinetic_per_t = dmft.kinetic_energy / 0.5;
    println!(
        "E/site {:.8}  dE/dt {:.6} (E_kin/t {kinetic_per_t:.6})  dE/dU {:.6} (<n↑n↓> {:.6})  term {:.3e}",
        result.energy_per_site,
        st.derivative,
        su.derivative,
        dmft.double_occupancy,
        result.term.magnitude(),
    );
    assert_eq!(result.sites, 1);
    assert_eq!(result.solves, 10);
    assert!((result.energy_per_site - dmft.energy_per_site).abs() < 1e-8);
    assert!((su.hellmann_feynman.unwrap() - dmft.double_occupancy).abs() < 1e-8);
    assert!((st.hellmann_feynman.unwrap() - kinetic_per_t).abs() < 1e-8);
    assert!((su.derivative - dmft.double_occupancy).abs() < 0.05 * dmft.double_occupancy);
    assert!((st.derivative - kinetic_per_t).abs() < 0.15 * kinetic_per_t.abs());
    for s in [st, su] {
        let gap = (s.derivative - s.hellmann_feynman.unwrap()).abs();
        assert!((s.inconsistency - gap).abs() < 1e-15);
        assert!(s.derivative_error >= gap);
        // The DMFT loop's default solver is the exact diagonalisation of
        // qemicore_wannier::active_ed, whose restart from the converged bath
        // reproduces the energy to the bit: a zero restart spread is the
        // honest measurement, so only its sign and ceiling are held.
        assert!(s.noise >= 0.0 && s.noise < 1e-4, "{}", s.noise);
    }
    assert!(result.term.magnitude() >= st.inconsistency * 0.01 + su.inconsistency * 0.02);
    assert!(result.warnings.iter().any(|w| w.contains("restarted")));
}

#[test]
fn dmft_at_u_zero_no_longer_depends_on_the_starting_bath() {
    // The DMFT loop now converges on its bath and energy as well as on
    // G_loc, so at U = 0 a restart from its own converged bath lands where
    // it started: the restart noise is negligible beside the derivative,
    // which is the kinetic energy's (negative) slope in t.
    let model = Model::Bethe {
        half_bandwidth: 1.0,
        settings: Settings {
            frequencies: 128,
            fit_frequencies: 48,
            ..Settings::new(0.0, 0.0)
        },
    };
    let result = downfolding::run(
        &Ctx::new(),
        &model,
        &[hopping(vec![], "t", 0.01)],
        Combination::Linear,
    )
    .unwrap();
    let s = &result.sensitivities[0];
    assert!(s.derivative < 0.0, "{s:?}");
    assert!(s.noise < 1e-3 * s.derivative.abs(), "{s:?}");
}

#[test]
fn malformed_and_unsupported_inputs_are_refused() {
    let ctx = Ctx::new();
    let cluster = Cluster::chain(4, 0.1, 0.3, Boundary::Open).unwrap();
    let model = cluster_model(cluster.clone());
    let refused =
        |params: &[Uncertain], combination| downfolding::run(&ctx, &model, params, combination);
    let unsupported = |r: Result<_, QError>| matches!(r, Err(QError::Unsupported { .. }));
    let invalid = |r: Result<_, QError>| matches!(r, Err(QError::InvalidInput { .. }));
    // U′ and J: no multi-orbital solver.
    for parameter in [Parameter::InterOrbital, Parameter::Exchange] {
        let p = Uncertain {
            parameter,
            name: "x".into(),
            uncertainty: 0.01,
            source: "test".into(),
            step: None,
        };
        assert!(unsupported(refused(&[p], Combination::Linear)));
    }
    assert!(unsupported(refused(
        &[on_site(0.01)],
        Combination::WorstCase
    )));
    assert!(invalid(refused(&[], Combination::Linear)));
    let many: Vec<Uncertain> = (0..=MAX_PARAMETERS).map(|_| on_site(0.0)).collect();
    assert!(invalid(refused(&many, Combination::Linear)));
    assert!(invalid(refused(&[on_site(-0.01)], Combination::Linear)));
    assert!(invalid(refused(&[on_site(f64::NAN)], Combination::Linear)));
    let mut bad_step = on_site(0.01);
    bad_step.step = Some(0.0);
    assert!(invalid(refused(&[bad_step], Combination::Linear)));
    assert!(invalid(refused(
        &[on_site(0.01), on_site(0.01)],
        Combination::Linear
    )));
    assert!(invalid(refused(
        &[hopping(vec![3], "t", 0.01)],
        Combination::Linear
    )));
    assert!(invalid(refused(
        &[hopping(vec![], "t", 0.01)],
        Combination::Linear
    )));
    assert!(invalid(refused(
        &[
            hopping(vec![0, 1], "a", 0.01),
            hopping(vec![1, 2], "b", 0.01)
        ],
        Combination::Linear
    )));
    // The Bethe lattice: one hopping, no bonds; only half filling.
    let bethe = |mu: f64| Model::Bethe {
        half_bandwidth: 1.0,
        settings: Settings::new(1.0, mu),
    };
    assert!(invalid(downfolding::run(
        &ctx,
        &bethe(0.5),
        &[hopping(vec![0], "t", 0.01)],
        Combination::Linear
    )));
    assert!(unsupported(downfolding::run(
        &ctx,
        &bethe(0.3),
        &[on_site(0.01)],
        Combination::Linear
    )));
    // A level crossing inside the stencil: one electron on a triangle has a
    // nondegenerate ground state for t > 0 and a doubly degenerate one for
    // t < 0, and the default step 0.01 straddles t = 0.001.
    let triangle = Cluster::chain(3, 0.001, 1.0, Boundary::Periodic).unwrap();
    let crossing = Model::Cluster {
        cluster: triangle,
        filling: Filling { up: 1, down: 0 },
    };
    assert!(unsupported(downfolding::run(
        &ctx,
        &crossing,
        &[hopping(vec![0, 1, 2], "t", 0.001)],
        Combination::Linear
    )));
    // The solver's size ceiling and memory admission pass through.
    let big = cluster_model(Cluster::chain(12, 0.1, 0.3, Boundary::Open).unwrap());
    assert!(unsupported(downfolding::run(
        &ctx,
        &big,
        &[on_site(0.01)],
        Combination::Linear
    )));
    let ladder = cluster_model(Cluster::rectangle(4, 2, 0.1, 0.3, [Boundary::Open; 2]).unwrap());
    let tight = Ctx::new().with_memory_limit(1 << 20);
    assert!(matches!(
        downfolding::run(&tight, &ladder, &[on_site(0.01)], Combination::Linear),
        Err(QError::MemoryExceeded { .. })
    ));
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert!(matches!(
        downfolding::run(&cancelled, &model, &[on_site(0.01)], Combination::Linear),
        Err(QError::Cancelled { .. })
    ));
}
