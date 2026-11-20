//! Robust phase estimation against exact diagonalisation.
//!
//! References: the sector ground state of H₂ from `qemicore_ops`, the closed
//! form of the Ising ring, and the dense real eigensolver. Sampled
//! assertions are the method's own guarantee at its stated failure
//! probability, seeds fixed.

mod eft_support;
mod support;

use eft_support::{
    ising_ring, ising_ring_ground_energy, real_eigenpairs, state_of, state_with_overlap,
};
use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_estim::robust_phase_estimation::{
    self as rpe, Evolution, MIN_OVERLAP, Options, Sampling,
};
use qemicore_estim::solver::{Assurance, Overlap, System};
use qemicore_ops::{Complex, PauliString, PauliSum};
use qemicore_sim::statevector::Statevector;
use support::h2;

fn analytic(precision: f64, overlap: f64) -> Options {
    Options {
        sampling: Sampling::Analytic,
        ..Options::new(precision, overlap)
    }
}

/// On an eigenstate, and on a state with 80 % of its weight on one, the
/// exact signal gives the energy within the stated precision at three
/// precisions; the delivered precision, the depth and the generation count
/// are the closed forms of the derivation, and the estimate after each
/// generation is within that generation's bound.
#[test]
fn the_exact_signal_refines_within_the_bound_at_every_generation() {
    let ctx = Ctx::new();
    let molecule = h2(&ctx);
    let ring = ising_ring(4, 0.5, 1.0);
    let cases = [
        (
            molecule.hamiltonian.clone(),
            molecule.state.clone(),
            molecule.energy,
            1.0,
        ),
        (
            ring.clone(),
            state_with_overlap(&ctx, &ring, 0.8, 4),
            ising_ring_ground_energy(4, 0.5, 1.0),
            0.75,
        ),
    ];
    for (h, state, exact, eta) in &cases {
        let system = System::with_spectrum(&ctx, h, state).unwrap();
        let mut depths = Vec::new();
        for precision in [0.1, 0.01, 0.001] {
            let out = rpe::run(&ctx, &system, &analytic(precision, *eta)).unwrap();
            let design = out.design;
            assert!(design.precision <= precision && design.precision > 0.5 * precision);
            assert!((out.solution.energy - exact).abs() < design.precision);
            let tau = std::f64::consts::FRAC_PI_2 / system.radius();
            assert!((design.tau - tau).abs() < 1e-13);
            let mut bound = std::f64::consts::FRAC_PI_3 / tau;
            for (j, energy) in out.generations.iter().enumerate() {
                assert!((energy - exact).abs() < bound, "generation {j}");
                bound *= 0.5;
            }
            let deepest = 1u64 << (design.generations - 1);
            assert_eq!(out.solution.cost.max_depth, deepest);
            assert_eq!(
                out.solution.cost.circuits,
                2 * u64::from(design.generations)
            );
            assert!((design.max_evolution_time - deepest as f64 * tau).abs() < 1e-9);
            assert_eq!(out.solution.assurance, Assurance::Bound);
            assert_eq!(out.solution.error, Some(design.precision));
            assert_eq!(out.solution.overlap, Overlap::AtLeast(*eta));
            depths.push(design.max_evolution_time * design.precision);
        }
        // T_max·ε = π/3 at every scale: the Heisenberg trade, exactly.
        for product in depths {
            assert!((product - std::f64::consts::FRAC_PI_3).abs() < 1e-9);
        }
    }
}

/// The sampled run at the Hoeffding shot count meets its guarantee for five
/// seeds (each may fail with probability at most 0.01), spends exactly the
/// shots and the evolution time the design states, and reproduces bit for
/// bit.
#[test]
fn the_sampled_estimator_meets_its_guarantee() {
    let ctx = Ctx::new();
    let ring = ising_ring(4, 0.5, 1.0);
    let exact = ising_ring_ground_energy(4, 0.5, 1.0);
    let state = state_with_overlap(&ctx, &ring, 0.85, 3);
    let system = System::with_spectrum(&ctx, &ring, &state).unwrap();
    for seed in 0..5u64 {
        let options = Options {
            seed: Some(seed),
            ..Options::new(0.01, 0.8)
        };
        let out = rpe::run(&ctx, &system, &options).unwrap();
        let design = out.design;
        assert!(
            (out.solution.energy - exact).abs() < design.precision,
            "seed {seed}"
        );
        let k = u64::from(design.generations);
        assert_eq!(out.solution.cost.repetitions, 2 * k * design.shots);
        assert!(
            (out.solution.cost.total_evolution_time - design.total_evolution_time).abs()
                < 1e-6 * design.total_evolution_time
        );
        // M = ⌈2 ln(4K/δ)/t²⌉ with t = (η(1 + √3/2) − 1)/√2.
        let t = (0.8 * (1.0 + 0.75f64.sqrt()) - 1.0) / std::f64::consts::SQRT_2;
        assert!((design.tolerance - t).abs() < 1e-14);
        assert_eq!(
            design.shots,
            support::ceil(2.0 * (4.0 * k as f64 / 0.01).ln() / (t * t))
        );
        let again = rpe::run(&ctx, &system, &options).unwrap();
        assert_eq!(
            again.solution.energy.to_bits(),
            out.solution.energy.to_bits()
        );
    }
}

/// The method finds the level that dominates the state, which is the ground
/// level only when the state is dominated by it — and it refuses, by name,
/// the overlaps it has no guarantee for.
#[test]
fn it_finds_the_dominant_level_and_refuses_low_overlap() {
    let ctx = Ctx::new();
    let ring = ising_ring(4, 0.5, 1.0);
    let (energies, columns) = real_eigenpairs(&ctx, &ring);
    // 90 % on the first excited vector, 10 % on the ground vector.
    let raw: Vec<Complex> = columns[0]
        .iter()
        .zip(&columns[1])
        .map(|(g, e)| g.scale(0.1f64.sqrt()) + e.scale(0.9f64.sqrt()))
        .collect();
    let system = System::with_spectrum(&ctx, &ring, &state_of(4, &raw)).unwrap();
    let out = rpe::run(&ctx, &system, &analytic(0.005, 0.85)).unwrap();
    assert!((out.solution.energy - energies[1]).abs() < 0.005);
    assert!((out.solution.classical.unwrap().ground_energy - energies[0]).abs() < 1e-9);
    for overlap in [0.2, 0.5, MIN_OVERLAP, 1.01, f64::NAN] {
        assert!(
            matches!(
                rpe::design(&system, &analytic(0.01, overlap)),
                Err(QError::InvalidInput { .. })
            ),
            "{overlap}"
        );
    }
}

/// A product formula: the estimate is the formula's eigenphase, within the
/// precision plus the measured product-formula bound of the exact energy,
/// and is labelled an estimate.
#[test]
fn a_product_formula_adds_its_own_labelled_term() {
    let ctx = Ctx::new();
    let ring = ising_ring(4, 0.5, 1.0);
    let exact = ising_ring_ground_energy(4, 0.5, 1.0);
    let state = state_with_overlap(&ctx, &ring, 0.9, 2);
    let system = System::with_spectrum(&ctx, &ring, &state).unwrap();
    let options = Options {
        evolution: Evolution::Trotter { order: 2, steps: 2 },
        ..analytic(0.02, 0.85)
    };
    let out = rpe::run(&ctx, &system, &options).unwrap();
    let term = out.solution.trotter.unwrap();
    assert!(term.energy_bound > 1e-6 && term.energy_bound < 0.3);
    assert!((out.solution.energy - exact).abs() < out.design.precision + term.energy_bound);
    // The product-formula shift is really there: it is not rounding.
    assert!((out.solution.energy - exact).abs() > 1e-9);
    assert_eq!(out.solution.assurance, Assurance::Estimate);
}

#[test]
fn refusals_ceilings_and_cancellation() {
    let ctx = Ctx::new();
    let molecule = h2(&ctx);
    let system = System::with_spectrum(&ctx, &molecule.hamiltonian, &molecule.state).unwrap();
    for (precision, failure) in [
        (0.0, 0.01),
        (-1.0, 0.01),
        (f64::NAN, 0.01),
        (0.01, 0.0),
        (0.01, 1.0),
    ] {
        let options = Options {
            failure_probability: failure,
            ..Options::new(precision, 0.9)
        };
        assert!(matches!(
            rpe::design(&system, &options),
            Err(QError::InvalidInput { .. })
        ));
    }
    // More than 2²⁰ applications in one circuit.
    assert!(matches!(
        rpe::design(&system, &Options::new(1e-8, 0.9)),
        Err(QError::Unsupported { .. })
    ));
    let mut constant = PauliSum::new(1).unwrap();
    constant.add(PauliString::IDENTITY, Complex::real(0.3));
    let trivial = System::new(&constant, &Statevector::zero(&ctx, 1).unwrap()).unwrap();
    assert!(matches!(
        rpe::design(&trivial, &Options::new(0.01, 0.9)),
        Err(QError::InvalidInput { .. })
    ));
    // Fewer shots than the bound asks for: no guarantee is claimed.
    let few = Options {
        sampling: Sampling::Fixed(3),
        seed: Some(4),
        ..Options::new(0.01, 0.9)
    };
    let out = rpe::run(&ctx, &system, &few).unwrap();
    assert_eq!(out.solution.assurance, Assurance::Heuristic);
    assert_eq!(out.solution.error, None);
    let none = Options {
        sampling: Sampling::Fixed(0),
        ..Options::new(0.01, 0.9)
    };
    assert!(matches!(
        rpe::run(&ctx, &system, &none),
        Err(QError::InvalidInput { .. })
    ));
    let bare = System::new(&molecule.hamiltonian, &molecule.state).unwrap();
    assert!(matches!(
        rpe::run(&ctx, &bare, &Options::new(0.01, 0.9)),
        Err(QError::Unsupported { .. })
    ));
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert!(matches!(
        rpe::run(&cancelled, &system, &Options::new(0.01, 0.9)),
        Err(QError::Cancelled { .. })
    ));
}
