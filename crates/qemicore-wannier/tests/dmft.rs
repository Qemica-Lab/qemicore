//! Single-site DMFT held to something it does not compute itself: the
//! closed-form lattice Green's function at `U = 0`, the closed-form atomic
//! Green's function at `t = 0`, and particle–hole symmetry at half filling.
#![allow(
    clippy::float_cmp,
    clippy::cast_precision_loss,
    reason = "tests compare exact zeros and small fixed counts"
)]

use qemicore_common::{QError, ctx::Ctx};
use qemicore_tensor::complex::Complex;
use qemicore_wannier::{
    dmft::{self, Bath, Lattice, Settings},
    interpolate::{SCHEMA, TightBinding},
};

fn settings(u: f64, mu: f64, bath_sites: usize) -> Settings {
    Settings {
        frequencies: 128,
        fit_frequencies: 48,
        bath_sites,
        ..Settings::new(u, mu)
    }
}

#[test]
fn at_u_zero_the_lattice_green_function_is_the_noninteracting_one_exactly() {
    // Bethe lattice, D = 1, μ = 0: G(iω) = −2i(√(ω² + 1) − ω).
    let bethe = Lattice::Bethe {
        half_bandwidth: 1.0,
    };
    let result = dmft::run(&Ctx::new(), &bethe, &settings(0.0, 0.0, 3)).unwrap();
    assert!(result.converged);
    // G_loc is exact from the first iteration; the loop goes on until the
    // bath and the energy stop moving too.
    assert!(
        result.history[1..].iter().all(|c| *c < 1e-12),
        "{:?}",
        result.history
    );
    assert!(result.cost.iterations > 2, "{:?}", result.bath_history);
    for ((g, s), w) in result
        .local_green
        .iter()
        .zip(&result.self_energy)
        .zip(&result.frequencies)
    {
        let exact = -2.0 * ((w * w + 1.0).sqrt() - w);
        assert!(g[0].abs() < 1e-12 && (g[1] - exact).abs() < 1e-12);
        assert!(s[0].abs() < 1e-12 && s[1].abs() < 1e-12);
    }
    // Wick at U = 0 and half filling: ⟨n↑n↓⟩ = ⟨n↑⟩⟨n↓⟩ = 1/4.
    assert!((result.double_occupancy - 0.25).abs() < 1e-10);

    // A discrete density of states away from particle–hole symmetry.
    let levels = vec![-1.3, -0.4, 0.2, 0.9, 1.6];
    let weights = vec![0.1, 0.3, 0.25, 0.2, 0.15];
    let lattice = Lattice::Discrete {
        energies: levels.clone(),
        weights: weights.clone(),
    };
    let mu = 0.35;
    let result = dmft::run(&Ctx::new(), &lattice, &settings(0.0, mu, 3)).unwrap();
    assert!(result.converged);
    for (g, w) in result.local_green.iter().zip(&result.frequencies) {
        let exact = levels
            .iter()
            .zip(&weights)
            .fold(Complex::ZERO, |s, (e, p)| {
                let z = Complex::new(mu - e, *w);
                s + Complex::new(z.re / z.norm_sqr(), -z.im / z.norm_sqr()).scale(*p)
            });
        assert!((Complex::from_pair(*g) - exact).abs() < 1e-12);
    }
}

#[test]
fn at_t_zero_the_green_function_is_the_atomic_one() {
    // A singly occupied atom, 0 < μ < U: G = ½/(iω + μ) + ½/(iω + μ − U),
    // Σ = iω + μ − 1/G, no double occupancy, a Kramers doublet.
    let atom = Lattice::Bethe {
        half_bandwidth: 0.0,
    };
    let u = 2.0;
    for mu in [1.0, 0.4] {
        let result = dmft::run(&Ctx::new(), &atom, &settings(u, mu, 4)).unwrap();
        assert!(result.converged);
        assert_eq!(result.degeneracy, 2);
        assert!(result.double_occupancy.abs() < 1e-14);
        for ((gi, gl), w) in result
            .impurity_green
            .iter()
            .zip(&result.local_green)
            .zip(&result.frequencies)
        {
            let a = Complex::new(mu, *w);
            let b = Complex::new(mu - u, *w);
            let exact = Complex::new(a.re / a.norm_sqr(), -a.im / a.norm_sqr()).scale(0.5)
                + Complex::new(b.re / b.norm_sqr(), -b.im / b.norm_sqr()).scale(0.5);
            assert!((Complex::from_pair(*gi) - exact).abs() < 1e-12);
            assert!((Complex::from_pair(*gl) - exact).abs() < 1e-12);
        }
        if mu == 1.0 {
            // Half filling: Σ = U/2 + U²/(4iω).
            for (s, w) in result.self_energy.iter().zip(&result.frequencies) {
                assert!((s[0] - 0.5 * u).abs() < 1e-10);
                assert!((s[1] + u * u / (4.0 * w)).abs() < 1e-9 * (1.0 + u * u / (4.0 * w)));
            }
        }
    }
}

#[test]
fn half_filling_is_particle_hole_symmetric() {
    let bethe = Lattice::Bethe {
        half_bandwidth: 1.0,
    };
    for (u, bath_sites) in [(2.0, 4), (1.5, 3)] {
        let result = dmft::run(&Ctx::new(), &bethe, &settings(u, 0.5 * u, bath_sites)).unwrap();
        assert!(result.converged, "{:?}", result.history);
        assert!((result.occupation - 1.0).abs() < 1e-9);
        for ((g, l), s) in result
            .impurity_green
            .iter()
            .zip(&result.local_green)
            .zip(&result.self_energy)
        {
            assert!(g[0].abs() < 1e-9 && l[0].abs() < 1e-9, "{g:?} {l:?}");
            assert!((s[0] - 0.5 * u).abs() < 1e-8);
            assert!(g[1] < 0.0 && s[1] <= 1e-12);
        }
    }
}

#[test]
fn quasiparticle_weight_against_interaction_on_the_bethe_lattice_is_reported() {
    // Reported, not asserted against a literature value: Z from the lowest
    // Matsubara frequency at β = 100, D = 1, four bath sites.
    let bethe = Lattice::Bethe {
        half_bandwidth: 1.0,
    };
    let mut previous = 1.0;
    println!("U/D    Z        ⟨n↑n↓⟩    E/site    iterations  converged  fit residual");
    for u in [0.5, 1.5, 2.5, 3.5] {
        let result = dmft::run(&Ctx::new(), &bethe, &settings(u, 0.5 * u, 4)).unwrap();
        println!(
            "{u:4.1}  {:8.5}  {:8.5}  {:8.5}  {:4}  {}  {:.2e}",
            result.quasiparticle_weight,
            result.double_occupancy,
            result.energy_per_site,
            result.cost.iterations,
            result.converged,
            result.fit_residual
        );
        // Only what holds for any solver: Z falls with U and stays in (0, 1].
        assert!(result.quasiparticle_weight > 0.0 && result.quasiparticle_weight <= 1.0);
        assert!(result.quasiparticle_weight <= previous + 1e-12);
        previous = result.quasiparticle_weight;
    }
}

#[test]
fn a_one_orbital_tight_binding_model_gives_its_band() {
    // A chain with H(±1) = −t: ε(k) = −2t cos 2πk.
    let t = 0.1;
    let model = TightBinding {
        schema: SCHEMA.into(),
        lattice: [[4.0, 0.0, 0.0], [0.0, 20.0, 0.0], [0.0, 0.0, 20.0]],
        mesh: [8, 1, 1],
        wannier: 1,
        vectors: vec![[0, 0, 0], [1, 0, 0], [-1, 0, 0]],
        degeneracy: vec![1, 1, 1],
        hoppings: vec![vec![[0.0, 0.0]], vec![[-t, 0.0]], vec![[-t, 0.0]]],
        centres: vec![[0.0; 3]],
        spreads: vec![1.0],
        decay: Vec::new(),
        hermiticity: 0.0,
    };
    let lattice = Lattice::from_tight_binding(&Ctx::new(), &model, [6, 1, 1]).unwrap();
    let Lattice::Discrete { energies, weights } = &lattice else {
        panic!("a sampled band is discrete");
    };
    for (i, e) in energies.iter().enumerate() {
        let exact = -2.0 * t * (std::f64::consts::TAU * i as f64 / 6.0).cos();
        assert!((e - exact).abs() < 1e-14);
    }
    assert!(weights.iter().all(|w| (w - 1.0 / 6.0).abs() < 1e-15));
    let two = TightBinding {
        wannier: 2,
        hoppings: vec![vec![[0.0, 0.0]; 4]; 3],
        centres: vec![[0.0; 3]; 2],
        spreads: vec![1.0; 2],
        ..model
    };
    assert!(matches!(
        Lattice::from_tight_binding(&Ctx::new(), &two, [2, 1, 1]),
        Err(QError::Unsupported { .. })
    ));
}

#[test]
fn malformed_input_ceilings_and_cancellation_are_refused() {
    let bethe = Lattice::Bethe {
        half_bandwidth: 1.0,
    };
    let ctx = Ctx::new();
    let refused = |s: Settings| dmft::run(&ctx, &bethe, &s);
    assert!(matches!(
        refused(settings(1.0, 0.5, 6)),
        Err(QError::Unsupported { .. })
    ));
    assert!(matches!(
        refused(Settings {
            mixing: 0.0,
            ..settings(1.0, 0.5, 2)
        }),
        Err(QError::InvalidInput { .. })
    ));
    assert!(matches!(
        refused(Settings {
            fit_frequencies: 200,
            ..settings(1.0, 0.5, 2)
        }),
        Err(QError::InvalidInput { .. })
    ));
    assert!(matches!(
        refused(Settings {
            beta: -1.0,
            ..settings(1.0, 0.5, 2)
        }),
        Err(QError::InvalidInput { .. })
    ));
    assert!(matches!(
        dmft::run(
            &ctx,
            &Lattice::Discrete {
                energies: vec![0.0, 1.0],
                weights: vec![0.5, 0.6]
            },
            &settings(1.0, 0.5, 2)
        ),
        Err(QError::InvalidInput { .. })
    ));
    assert!(matches!(
        dmft::run(
            &ctx,
            &Lattice::Bethe {
                half_bandwidth: f64::NAN
            },
            &settings(1.0, 0.5, 2)
        ),
        Err(QError::InvalidInput { .. })
    ));
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert!(matches!(
        dmft::run(&cancelled, &bethe, &settings(1.0, 0.5, 2)),
        Err(QError::Cancelled { .. })
    ));
}

/// At `U = 0` the converged energy no longer depends on the starting bath,
/// and equals the non-interacting closed form to its stated uncertainty.
#[test]
fn at_u_zero_the_energy_forgets_the_starting_bath_and_meets_the_closed_form() {
    // Bethe lattice, D = 1, half filling: E_kin = 2∫_{−D}^0 ε D(ε) dε = −4D/3π.
    let bethe = Lattice::Bethe {
        half_bandwidth: 1.0,
    };
    let closed = -4.0 / (3.0 * std::f64::consts::PI);
    let starts = [
        None,
        Some(Bath {
            energies: vec![-0.5, 0.0, 0.5],
            couplings: vec![0.1, 0.3, 0.2],
        }),
        Some(Bath {
            energies: vec![-1.5, 0.2, 0.9],
            couplings: vec![0.6, 0.05, 0.3],
        }),
    ];
    let mut energies = Vec::new();
    for start in starts {
        let s = Settings {
            initial_bath: start,
            ..settings(0.0, 0.0, 3)
        };
        let r = dmft::run(&Ctx::new(), &bethe, &s).unwrap();
        assert!(r.converged, "{:?}", r.bath_history);
        assert!(
            (r.energy_per_site - closed).abs() <= r.energy_uncertainty,
            "{} vs {closed} ± {:?}",
            r.energy_per_site,
            r.uncertainty
        );
        // The lattice side is the closed form up to the fictitious β.
        assert!((r.lattice_kinetic_energy - closed).abs() <= r.uncertainty.truncation);
        energies.push((r.energy_per_site, r.uncertainty.convergence));
    }
    // The starts agree far inside the uncertainty: to the loop's tolerance.
    for (e, c) in &energies[1..] {
        assert!(
            (e - energies[0].0).abs() <= 1e-6 + c + energies[0].1,
            "{energies:?}"
        );
    }

    // More bath sites shrink the discretisation part, still covering the
    // closed form.
    let mut previous = f64::INFINITY;
    for bath_sites in [3, 5] {
        let r = dmft::run(&Ctx::new(), &bethe, &settings(0.0, 0.0, bath_sites)).unwrap();
        assert!((r.energy_per_site - closed).abs() <= r.energy_uncertainty);
        assert!(r.energy_uncertainty < previous);
        previous = r.energy_uncertainty;
    }

    // A discrete density of states away from particle–hole symmetry, with a
    // mean level that is not zero: the energy is that of the filled levels
    // below μ, 2 Σ_{ε_k < μ} w_k ε_k — the kinetic part about the mean level,
    // 2 Σ w_k (ε_k − ε̄), and the level's own term ε̄ n with n = 2 Σ w_k.
    let levels = [-1.3, -0.4, 0.2, 0.9, 1.6];
    let weights = [0.1, 0.3, 0.25, 0.2, 0.15];
    let mu = 0.35;
    let mean: f64 = levels.iter().zip(&weights).fold(0.0, |s, (e, w)| s + e * w);
    assert!(mean.abs() > 0.2, "the case needs a mean level: {mean}");
    let filled = || levels.iter().zip(&weights).filter(|(e, _)| **e < mu);
    let closed = filled().fold(0.0, |s, (e, w)| s + 2.0 * w * e);
    let kinetic = filled().fold(0.0, |s, (e, w)| s + 2.0 * w * (e - mean));
    let occupation = filled().fold(0.0, |s, (_, w)| s + 2.0 * w);
    let lattice = Lattice::Discrete {
        energies: levels.to_vec(),
        weights: weights.to_vec(),
    };
    let r = dmft::run(&Ctx::new(), &lattice, &settings(0.0, mu, 3)).unwrap();
    assert!(r.converged);
    assert!(
        (r.energy_per_site - closed).abs() <= r.energy_uncertainty,
        "{} vs {closed} ± {:?}",
        r.energy_per_site,
        r.uncertainty
    );
    // The parts: the kinetic energy about the mean level, and the level's
    // term with the impurity's occupation, whose distance from the lattice's
    // is the new part of the uncertainty and is not zero for a discrete bath.
    assert!(
        (r.kinetic_energy - kinetic).abs()
            <= r.uncertainty.discretisation + r.uncertainty.truncation,
        "{} vs {kinetic}",
        r.kinetic_energy
    );
    assert!(
        (r.energy_per_site - r.kinetic_energy - mean * r.occupation).abs() < 1e-14,
        "the energy is the kinetic part plus the level's term at U = 0"
    );
    assert!(
        (mean * (r.occupation - occupation)).abs() <= r.uncertainty.occupation + 1e-6,
        "occupation {} vs {occupation}, part {}",
        r.occupation,
        r.uncertainty.occupation
    );
    // On a band centred on zero the part is exactly nothing.
    let bethe = dmft::run(&Ctx::new(), &bethe, &settings(0.0, 0.0, 3)).unwrap();
    assert_eq!(bethe.uncertainty.occupation.to_bits(), 0.0_f64.to_bits());
}
