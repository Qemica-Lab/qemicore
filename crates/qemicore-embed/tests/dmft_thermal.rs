//! The DMFT loop at a physical temperature, the impurity solved by exact
//! diagonalisation's Lehmann sum: without interaction it is the lattice's own
//! Green's function at any temperature; in the atomic limit the self-energy
//! and the thermal double occupancy are the closed forms; across `U` at a
//! fixed temperature the half-filled Bethe lattice goes from a metal to an
//! insulator. Tiny baths and grids throughout.

use qemicore_common::ctx::Ctx;
use qemicore_embed::dmft::{self, DmftResult, Problem, Settings};
use qemicore_embed::impurity::{ExactDiagonalisation, Matsubara};
use qemicore_embed::lattice::Basis;
use qemicore_tensor::complex::Complex;
use qemicore_wannier::solver::Temperature;

fn settings(beta: f64, bath: usize) -> Settings {
    Settings {
        bath_orbitals: bath,
        grid: Matsubara { beta, count: 64 },
        fit_frequencies: 32,
        particle_hole_symmetric: true,
        ..Settings::default()
    }
}

/// The half-filled Bethe lattice of half-bandwidth `d` at `β`.
fn bethe(d: f64, u: f64, beta: f64, bath: usize) -> DmftResult {
    dmft::run_thermal(
        &Ctx::new(),
        &Problem::bethe(d, u, 0.5 * u),
        settings(beta, bath),
        &ExactDiagonalisation::default(),
    )
    .expect("dmft")
}

/// Without interaction the loop stops after one iteration with a vanishing
/// self-energy at every temperature, and the local Green's function on the
/// grid of that temperature is the Bethe lattice's
/// `G(iω) = −2i [(ω² + D²)^½ − ω] / D²`; every spin orbital is half filled
/// and uncorrelated, `⟨n↑n↓⟩ = ¼`.
#[test]
fn without_interaction_the_thermal_loop_is_the_lattice_green_function() {
    for beta in [2.0, 10.0] {
        let result = bethe(1.0, 0.0, beta, 3);
        assert!(result.converged && result.history.len() == 1);
        assert_eq!(result.temperature, Temperature::Finite { beta });
        for (omega, (sigma, green)) in result
            .frequencies
            .iter()
            .zip(result.self_energy.iter().zip(&result.green_local))
        {
            assert!(sigma.abs() < 1e-9, "{beta}: {sigma:?}");
            let exact = Complex::new(0.0, -2.0 * ((omega * omega + 1.0).sqrt() - omega));
            assert!((*green - exact).abs() < 1e-9);
        }
        assert!((result.frequencies[0] - std::f64::consts::PI / beta).abs() < 1e-15);
        assert!((result.filling - 1.0).abs() < 1e-9);
        assert!((result.double_occupancy - 0.25).abs() < 1e-9);
        let names: Vec<&str> = result.errors.iter().map(|e| e.name).collect();
        assert!(names.contains(&"matsubara.temperature"), "{names:?}");
        assert!(!names.contains(&"matsubara.fictitious_temperature"));
        let cutoff = result
            .errors
            .iter()
            .find(|e| e.name == "thermal.boltzmann_cutoff")
            .expect("the solver's own term");
        assert_eq!(cutoff.basis, Basis::Bound);
    }
}

/// The atomic limit: on a Bethe lattice of zero bandwidth the hybridisation
/// vanishes, the impurity is the Hubbard atom at half filling, and at every
/// temperature its self-energy is `U/2 + U²/(4iω_n)` on that temperature's
/// frequencies and its double occupancy the Boltzmann weight of the doubly
/// occupied state, `1/(2 + 2e^{βU/2})` (levels `0`, `−U/2` twice and `0`).
#[test]
fn the_thermal_atomic_limit_is_the_closed_form() {
    let u = 2.0;
    for beta in [1.0, 5.0] {
        let mut settings = settings(beta, 1);
        settings.particle_hole_symmetric = false;
        let result = dmft::run_thermal(
            &Ctx::new(),
            &Problem::bethe(0.0, u, 0.5 * u),
            settings,
            &ExactDiagonalisation::default(),
        )
        .expect("dmft");
        assert!(result.converged && result.history.len() <= 20);
        for (omega, sigma) in result.frequencies.iter().zip(&result.self_energy) {
            let exact = Complex::new(0.5 * u, -0.25 * u * u / omega);
            assert!((*sigma - exact).abs() < 1e-8, "{sigma:?} vs {exact:?}");
        }
        let exact = 1.0 / (2.0 + 2.0 * (0.5 * beta * u).exp());
        assert!(
            (result.double_occupancy - exact).abs() < 1e-10,
            "{beta}: {} vs {exact}",
            result.double_occupancy
        );
        assert!(result.kinetic_energy.abs() < 1e-10);
    }
}

/// At `β = 20` (in units of the half-bandwidth) and three bath levels the
/// half-filled Bethe lattice is a metal at `U = D` and an insulator at
/// `U = 4D`: the quasiparticle weight estimated at `ω₀ = πT` and the double
/// occupancy fall with `U`, the self-energy at `ω₀` grows past the bandwidth,
/// and the self-energy is causal throughout. A qualitative statement about
/// this bath and grid, not a transition point.
#[test]
fn the_thermal_loop_goes_from_metal_to_insulator() {
    let metal = bethe(1.0, 1.0, 20.0, 3);
    let insulator = bethe(1.0, 4.0, 20.0, 3);
    for result in [&metal, &insulator] {
        assert!(result.converged);
        assert!((result.filling - 1.0).abs() < 1e-8);
        for sigma in &result.self_energy {
            assert!(sigma.im <= 1e-12);
        }
    }
    println!(
        "beta = 20: U = 1: Z = {:.5}, d = {:.5}; U = 4: Z = {:.5}, d = {:.5}",
        metal.quasiparticle_weight,
        metal.double_occupancy,
        insulator.quasiparticle_weight,
        insulator.double_occupancy
    );
    assert!(metal.quasiparticle_weight > 0.5);
    assert!(insulator.quasiparticle_weight < 0.1);
    assert!(metal.double_occupancy > insulator.double_occupancy);
    assert!(metal.double_occupancy < 0.25);
    assert!(-insulator.self_energy[0].im > 1.0);
    assert!(-metal.self_energy[0].im < 0.5);
}
