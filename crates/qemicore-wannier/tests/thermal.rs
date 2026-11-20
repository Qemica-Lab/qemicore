//! Exact diagonalisation at a finite temperature against closed forms: the
//! Hubbard atom's Green's function, occupations and thermodynamics at any
//! `β`; a non-interacting dimer, whose Green's function is the one-body
//! resolvent at every temperature and whose density matrix is the Fermi
//! function of the one-body matrix; the interacting dimer's canonical
//! partition function from its four `(1, 1)` levels; the infinite-temperature
//! limit; the zero-temperature result recovered at large `β`; the cutoff's
//! bound; and the refusals.
#![allow(
    clippy::float_cmp,
    clippy::needless_range_loop,
    reason = "a cutoff of zero leaves out exactly nothing; matrix indices read as in the formulas"
)]

use qemicore_common::ctx::Ctx;
use qemicore_corr::active::ActiveHamiltonian;
use qemicore_corr::casci::Sector;
use qemicore_tensor::complex::Complex;
use qemicore_tensor::dense::Matrix;
use qemicore_wannier::active_ed::{self, EdSettings, ExactDiagonalisation};
use qemicore_wannier::model::Basis;
use qemicore_wannier::solver::{
    Axis, GreenRequest, ImpurityModel, Matsubara, Particles, Problem, Request, Solver, Temperature,
};

const ED: ExactDiagonalisation = ExactDiagonalisation(EdSettings {
    sector: None,
    continued_fraction_steps: 200,
    ground_tolerance: 1e-9,
    degeneracy_tolerance: 1e-8,
});

fn inverse(z: Complex) -> Complex {
    let norm = z.norm_sqr();
    Complex::new(z.re / norm, -z.im / norm)
}

/// The impurity problem at the grid's `β` as a physical temperature.
fn hot(model: &ImpurityModel, grid: Matsubara) -> Problem {
    let mut problem = Problem::impurity(model, grid);
    problem.temperature = Temperature::Finite { beta: grid.beta };
    problem
}

/// The Hubbard atom `H = ε n + U n↑n↓` has four states: `0`, `ε` twice and
/// `2ε + U`. With `Z = 1 + 2e^{−βε} + e^{−β(2ε+U)}` and
/// `⟨n_σ̄⟩ = (e^{−βε} + e^{−β(2ε+U)})/Z`, every spin has
/// `G(z) = (1 − ⟨n_σ̄⟩)/(z − ε) + ⟨n_σ̄⟩/(z − ε − U)`, the double occupancy is
/// `e^{−β(2ε+U)}/Z` and the free energy `E₀ − ln(Z e^{βE₀})/β`. Away from half
/// filling, at a temperature comparable to the levels.
#[test]
fn the_hubbard_atom_meets_its_closed_form_at_any_temperature() {
    let ctx = Ctx::new();
    for (level, interaction, beta) in [(-0.3, 1.2, 3.0), (-1.0, 2.0, 0.7), (0.4, 0.5, 12.0)] {
        let model = ImpurityModel {
            level,
            interaction,
            bath_levels: Vec::new(),
            bath_couplings: Vec::new(),
        };
        let grid = Matsubara { beta, count: 24 };
        let solved = active_ed::thermal(&ctx, &hot(&model, grid), EdSettings::default(), 0.0)
            .expect("thermal");
        let energies = [0.0, level, level, 2.0 * level + interaction];
        let lowest = energies.iter().fold(f64::INFINITY, |m, &e| m.min(e));
        let weights = energies.map(|e| (-beta * (e - lowest)).exp());
        let z: f64 = weights.iter().sum();
        let other = (weights[1] + weights[3]) / z;
        let solution = &solved.solution;
        let green = solution.green.as_ref().expect("asked for");
        for (point, value) in green.points.iter().zip(&green.values) {
            let exact = inverse(*point - Complex::real(level)).scale(1.0 - other)
                + inverse(*point - Complex::real(level + interaction)).scale(other);
            assert!(
                (*value - exact).abs() < 1e-13,
                "{point:?}: {value:?} vs {exact:?}"
            );
        }
        let gamma = solution.one_rdm.as_ref().expect("asked for");
        assert!((gamma.get(0, 0) - 2.0 * other).abs() < 1e-13);
        assert!((solution.double_occupancy[0] - weights[3] / z).abs() < 1e-13);
        assert!((solution.energy - lowest).abs() < 1e-14);
        let thermal = solved.thermal;
        assert!((thermal.partition_function - z).abs() < 1e-12 * z);
        assert!((thermal.free_energy - (lowest - z.ln() / beta)).abs() < 1e-12);
        let mean: f64 = energies
            .iter()
            .zip(&weights)
            .map(|(e, w)| e * w)
            .sum::<f64>()
            / z;
        assert!((thermal.internal_energy - mean).abs() < 1e-12);
        assert!((thermal.particles - 2.0 * other).abs() < 1e-12);
        assert_eq!((thermal.states, thermal.kept), (4, 4));
        assert_eq!(thermal.discarded_weight, 0.0);
        assert!(green.exact);
        assert!(green.norm_defect < 1e-14);
    }
}

/// Without interaction the Green's function is the one-body resolvent
/// `[(z − h)⁻¹]₀₀` at every temperature, on both axes, and the spin-summed
/// density matrix is `2 f(h)` with the Fermi function `f(ε) = 1/(1 + e^{βε})`:
/// for the two-level `h` both in closed form.
#[test]
fn a_non_interacting_dimer_is_its_resolvent_and_its_fermi_function() {
    let ctx = Ctx::new();
    let (ed, eb, v) = (-0.4_f64, 0.3_f64, 0.5_f64);
    let model = ImpurityModel {
        level: ed,
        interaction: 0.0,
        bath_levels: vec![eb],
        bath_couplings: vec![v],
    };
    let mean = 0.5 * (ed + eb);
    let half = (0.25 * (ed - eb) * (ed - eb) + v * v).sqrt();
    for beta in [0.5, 4.0, 40.0] {
        let grid = Matsubara { beta, count: 16 };
        let mut problem = hot(&model, grid);
        let solved =
            active_ed::thermal(&ctx, &problem, EdSettings::default(), 0.0).expect("thermal");
        let resolvent = |z: Complex| {
            let det = (z - Complex::real(ed)) * (z - Complex::real(eb)) - Complex::real(v * v);
            (z - Complex::real(eb)) * inverse(det)
        };
        let green = solved.solution.green.as_ref().expect("asked for");
        for (z, g) in green.points.iter().zip(&green.values) {
            assert!((*g - resolvent(*z)).abs() < 1e-12, "{z:?}");
        }
        // f(h) = Σ_k f(e_k) v_k v_kᵀ over the two eigenvectors.
        let gamma = solved.solution.one_rdm.as_ref().expect("asked for");
        let mut exact = [[0.0; 2]; 2];
        for e in [mean - half, mean + half] {
            let occupation = 1.0 / (1.0 + (beta * e).exp());
            let (a, b) = (v, e - ed);
            let norm = a.hypot(b);
            let vector = [a / norm, b / norm];
            for p in 0..2 {
                for q in 0..2 {
                    exact[p][q] += 2.0 * occupation * vector[p] * vector[q];
                }
            }
        }
        for p in 0..2 {
            for q in 0..2 {
                assert!((gamma.get(p, q) - exact[p][q]).abs() < 1e-12, "{p}{q}");
            }
        }
        // The real axis.
        problem.request.green = Some(GreenRequest {
            orbital: 0,
            axis: Axis::Real {
                frequencies: vec![-1.0, -0.2, 0.0, 0.6],
                broadening: 0.05,
            },
        });
        let real = Solver::solve(&ED, &ctx, &problem).expect("real axis");
        let green = real.green.as_ref().expect("asked for");
        for (z, g) in green.points.iter().zip(&green.values) {
            assert!((*g - resolvent(*z)).abs() < 1e-12, "{z:?}");
        }
    }
}

fn dimer(t: f64, u: f64) -> ActiveHamiltonian {
    let mut one_body = Matrix::zeros(2, 2);
    one_body.set(0, 1, -t);
    one_body.set(1, 0, -t);
    let mut two_body = vec![0.0; 16];
    two_body[0] = u;
    two_body[15] = u;
    ActiveHamiltonian {
        one_body,
        two_body,
        core_energy: 0.0,
    }
}

/// The Hubbard dimer's `(1, 1)` sector holds `(U ± √(U² + 16t²))/2`, `0` and
/// `U`: the canonical partition function, free energy and internal energy of
/// that sector are those four levels' at any `β`; its lowest states are
/// returned in order. At `β → 0` grand-canonically every one of the sixteen
/// states is equally likely: the entropy is `ln 16`, each spin orbital is half
/// filled and each site doubly occupied a quarter of the time.
#[test]
fn the_dimer_canonically_and_at_infinite_temperature() {
    let ctx = Ctx::new();
    let (t, u, beta) = (1.0_f64, 4.0_f64, 0.8_f64);
    let root = (u * u + 16.0 * t * t).sqrt();
    let levels = [0.5 * (u - root), 0.0, u, 0.5 * (u + root)];
    let problem = Problem {
        hamiltonian: dimer(t, u),
        particles: Particles::Sector(Sector { alpha: 1, beta: 1 }),
        temperature: Temperature::Finite { beta },
        request: Request {
            states: 4,
            one_rdm: true,
            double_occupancy: vec![0, 1],
            green: None,
        },
    };
    let solved = active_ed::thermal(&ctx, &problem, EdSettings::default(), 0.0).expect("thermal");
    let weights = levels.map(|e| (-beta * (e - levels[0])).exp());
    let z: f64 = weights.iter().sum();
    let thermal = solved.thermal;
    assert!((thermal.partition_function - z).abs() < 1e-12 * z);
    assert!((thermal.free_energy - (levels[0] - z.ln() / beta)).abs() < 1e-12);
    let mean: f64 = levels.iter().zip(&weights).map(|(e, w)| e * w).sum::<f64>() / z;
    assert!((thermal.internal_energy - mean).abs() < 1e-12);
    assert!((thermal.particles - 2.0).abs() < 1e-14);
    for (state, level) in solved.solution.states.iter().zip(&levels) {
        assert!((state.energy - level).abs() < 1e-12);
    }
    // ⟨H⟩ = Σ h γ + U Σ_p ⟨n_p↑ n_p↓⟩ from the averaged density matrix.
    let gamma = solved.solution.one_rdm.as_ref().expect("asked for");
    let d = &solved.solution.double_occupancy;
    let assembled = -t * (gamma.get(0, 1) + gamma.get(1, 0)) + u * (d[0] + d[1]);
    assert!((assembled - mean).abs() < 1e-12, "{assembled} vs {mean}");

    let flat = Problem {
        particles: Particles::GrandCanonical,
        temperature: Temperature::Finite { beta: 1e-9 },
        request: Request {
            states: 1,
            ..problem.request.clone()
        },
        ..problem
    };
    let solved = active_ed::thermal(&ctx, &flat, EdSettings::default(), 0.0).expect("flat");
    assert!((solved.thermal.entropy - 16.0_f64.ln()).abs() < 1e-7);
    assert_eq!(solved.thermal.states, 16);
    let gamma = solved.solution.one_rdm.as_ref().expect("asked for");
    for p in 0..2 {
        assert!((gamma.get(p, p) - 1.0).abs() < 1e-7);
        assert!((solved.solution.double_occupancy[p] - 0.25).abs() < 1e-7);
    }
}

fn anderson() -> ImpurityModel {
    ImpurityModel {
        level: -1.0,
        interaction: 2.0,
        bath_levels: vec![-0.6, 0.0, 0.6],
        bath_couplings: vec![0.4, 0.3, 0.4],
    }
}

/// At a temperature far below the gap the thermal solve is the
/// zero-temperature one: the particle–hole symmetric impurity has a singlet
/// ground state, and at `β = 300` the excited states carry no weight a double
/// can see.
#[test]
fn the_zero_temperature_result_is_recovered_at_large_beta() {
    let ctx = Ctx::new();
    let model = anderson();
    let grid = Matsubara {
        beta: 300.0,
        count: 32,
    };
    let cold = Solver::solve(&ED, &ctx, &Problem::impurity(&model, grid)).expect("zero");
    let warm = Solver::solve(&ED, &ctx, &hot(&model, grid)).expect("finite");
    assert!((cold.energy - warm.energy).abs() < 1e-12);
    let (a, b) = (
        cold.green.as_ref().expect("cold"),
        warm.green.as_ref().expect("warm"),
    );
    for (x, y) in a.values.iter().zip(&b.values) {
        assert!((*x - *y).abs() < 1e-9, "{x:?} vs {y:?}");
    }
    let (ga, gb) = (
        cold.one_rdm.as_ref().expect("cold"),
        warm.one_rdm.as_ref().expect("warm"),
    );
    for p in 0..4 {
        for q in 0..4 {
            assert!((ga.get(p, q) - gb.get(p, q)).abs() < 1e-9);
        }
    }
    assert!((cold.double_occupancy[0] - warm.double_occupancy[0]).abs() < 1e-9);
    assert_eq!(warm.sectors, vec![Sector { alpha: 2, beta: 2 }]);
    assert_eq!(warm.degeneracy, 1);
    let cutoff = warm
        .errors
        .iter()
        .find(|e| e.name == "thermal.boltzmann_cutoff")
        .expect("cutoff term");
    assert_eq!(cutoff.basis, Basis::Bound);
}

/// The cutoff leaves out the states below it, and the Green's function moves
/// by no more than the probability left out over `|Im z|`, the bound the
/// term states; with the cutoff at zero nothing is left out.
#[test]
fn the_boltzmann_cutoff_stays_within_its_bound() {
    let ctx = Ctx::new();
    let grid = Matsubara {
        beta: 4.0,
        count: 16,
    };
    let problem = hot(&anderson(), grid);
    let full = active_ed::thermal(&ctx, &problem, EdSettings::default(), 0.0).expect("full");
    let cut = active_ed::thermal(&ctx, &problem, EdSettings::default(), 1e-3).expect("cut");
    assert_eq!(full.thermal.kept, 256);
    assert!(cut.thermal.kept < 256);
    let left = cut.thermal.discarded_weight;
    assert!(left > 0.0 && left < 256.0 * 1e-3);
    // Z and the thermodynamics run over every state either way.
    assert_eq!(
        full.thermal.free_energy.to_bits(),
        cut.thermal.free_energy.to_bits()
    );
    let (a, b) = (
        full.solution.green.as_ref().expect("full"),
        cut.solution.green.as_ref().expect("cut"),
    );
    for ((x, y), z) in a.values.iter().zip(&b.values).zip(&a.points) {
        assert!((*x - *y).abs() <= left / z.im + 1e-15);
    }
}

/// What is not done is refused by name: a Green's function of a fixed sector,
/// more orbitals than the dense ceiling, a cutoff out of range, and a thermal
/// solve at zero temperature.
#[test]
fn what_the_thermal_solver_does_not_do_is_refused() {
    let ctx = Ctx::new();
    let grid = Matsubara {
        beta: 2.0,
        count: 4,
    };
    let mut fixed = hot(&anderson(), grid);
    fixed.particles = Particles::Sector(Sector { alpha: 2, beta: 2 });
    let error = Solver::solve(&ED, &ctx, &fixed).unwrap_err();
    assert_eq!(error.code(), "UNSUPPORTED", "{error}");
    assert!(ED.admits(&fixed).is_err());
    let wide = ImpurityModel {
        bath_levels: vec![0.0; 6],
        bath_couplings: vec![0.1; 6],
        ..anderson()
    };
    let error = Solver::solve(&ED, &ctx, &hot(&wide, grid)).unwrap_err();
    assert_eq!(error.code(), "UNSUPPORTED", "{error}");
    assert!(error.to_string().contains("finite temperature"), "{error}");
    let problem = hot(&anderson(), grid);
    for cutoff in [-1e-3, 1.0, f64::NAN] {
        let error = active_ed::thermal(&ctx, &problem, EdSettings::default(), cutoff).unwrap_err();
        assert_eq!(error.code(), "INVALID_INPUT");
    }
    let cold = Problem::impurity(&anderson(), grid);
    let error = active_ed::thermal(&ctx, &cold, EdSettings::default(), 0.0).unwrap_err();
    assert_eq!(error.code(), "INVALID_INPUT");
    assert!(ED.admits(&problem).is_ok());
}
