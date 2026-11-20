//! Multi-level QCELS against exact diagonalisation.
//!
//! References: the sector ground state of H₂ from `qemicore_ops`, the closed
//! form of the Ising ring, and the dense real eigensolver. The exact-signal
//! assertions are the statement of Ding and Lin with every sampling term
//! zero; the sampled ones are a stated tolerance at fixed seeds, because the
//! method has no finite-sample constant.

mod eft_support;
mod support;

use eft_support::{
    ising_ring, ising_ring_ground_energy, real_eigenpairs, state_of, state_with_overlap,
};
use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_estim::qcels::{
    self, DEFAULT_POINTS, Evolution, MIN_DEPTH_CONSTANT, MIN_OVERLAP, Options, Sampling,
};
use qemicore_estim::robust_phase_estimation as rpe;
use qemicore_estim::solver::{Assurance, Overlap, System};
use qemicore_ops::{Complex, PauliString, PauliSum};
use qemicore_sim::statevector::Statevector;
use support::h2;

/// With the exact signal and the proven depth constant the estimate is
/// within the precision asked for at three precisions — on an eigenstate of
/// H₂, on its Hartree–Fock determinant and on a state with 80 % of its
/// weight on the ground level of the Ising ring — every level is within the
/// paper's `δ/(Nτ_j)`, and the schedule and the cost are the closed forms.
#[test]
fn the_exact_signal_gives_the_dominant_level_within_the_stated_precision() {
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
            molecule.hamiltonian.clone(),
            Statevector::basis(&ctx, 4, 0b0011).unwrap(),
            molecule.energy,
            0.95,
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
        let delta = qcels::proven_depth_constant(*eta).unwrap();
        for precision in [0.05, 0.01, 0.001] {
            let out = qcels::run(&ctx, &system, &Options::new(precision, *eta)).unwrap();
            let design = out.design;
            let error = (out.solution.energy - exact).abs();
            assert!(error < precision, "η {eta}, ε {precision}: {error:e}");
            assert_eq!(out.solution.assurance, Assurance::Bound);
            assert_eq!(out.solution.error, Some(precision));
            assert_eq!(out.solution.failure_probability, Some(0.0));
            assert_eq!(out.solution.overlap, Overlap::AtLeast(*eta));
            // J = ⌈log₂(radius/(πε))⌉ + 1, τ_J = δ/(Nε), T_max = δ/ε.
            let doublings = (system.radius() / (std::f64::consts::PI * precision))
                .log2()
                .ceil();
            let n = DEFAULT_POINTS as f64;
            assert!((f64::from(design.levels) - doublings - 1.0).abs() < 1e-12);
            assert!((design.depth_constant - delta).abs() < 1e-15 && design.proven);
            assert!((design.last_time_step - delta / (n * precision)).abs() < 1e-9);
            assert!((design.nominal_max_evolution_time * precision - delta).abs() < 1e-9);
            assert!((design.tau * doublings.exp2() - design.last_time_step).abs() < 1e-9);
            // The first period holds the whole spectral interval.
            assert!(design.tau * system.radius() < std::f64::consts::PI);
            let cost = out.solution.cost;
            assert_eq!(
                cost.max_depth,
                (DEFAULT_POINTS as u64 - 1) << (design.levels - 1)
            );
            assert!(
                (cost.max_evolution_time - design.max_evolution_time).abs()
                    < 1e-9 * design.max_evolution_time
            );
            assert_eq!(
                cost.circuits,
                2 * u64::from(design.levels) * DEFAULT_POINTS as u64
            );
            assert_eq!(cost.repetitions, 0);
            assert_eq!(out.evaluations, u64::from(design.levels) * 5);
            assert_eq!(out.levels.len(), design.levels as usize);
            for (j, level) in out.levels.iter().enumerate() {
                let bound = delta / (n * level.time_step);
                assert!((level.energy - exact).abs() < bound, "level {j}");
                assert!(level.interval.0 < *exact && *exact < level.interval.1);
            }
            assert!((out.residual - out.levels.last().unwrap().residual).abs() < f64::EPSILON);
        }
    }
    // One exponential is fitted exactly: the eigenstate's energy to rounding
    // of the fit, and no misfit, at a circuit of evolution time 0.8·δ/ε.
    let system = System::with_spectrum(&ctx, &molecule.hamiltonian, &molecule.state).unwrap();
    let out = qcels::run(&ctx, &system, &Options::new(0.01, 1.0)).unwrap();
    assert!((out.solution.energy - molecule.energy).abs() < 1e-11);
    assert!(out.residual < 1e-7);
    assert!((out.levels.last().unwrap().amplitude - 1.0).abs() < 1e-12);
    assert!((out.design.depth_constant - MIN_DEPTH_CONSTANT).abs() < f64::EPSILON);
}

/// A hundred shots on five points per level — the paper's experiment — at
/// the proven depth constant: five seeds land within the precision asked
/// for (a stated tolerance, not a guarantee: the result claims none), the
/// accounts are the closed forms, and a run reproduces bit for bit.
#[test]
fn the_sampled_fit_lands_within_the_precision_and_claims_nothing() {
    let ctx = Ctx::new();
    let ring = ising_ring(4, 0.5, 1.0);
    let exact = ising_ring_ground_energy(4, 0.5, 1.0);
    let state = state_with_overlap(&ctx, &ring, 0.85, 3);
    let system = System::with_spectrum(&ctx, &ring, &state).unwrap();
    let shots = 100usize;
    let mut energies = Vec::new();
    for seed in 0..5u64 {
        let options = Options {
            sampling: Sampling::Fixed(shots),
            seed: Some(seed),
            ..Options::new(0.01, 0.8)
        };
        let out = qcels::run(&ctx, &system, &options).unwrap();
        let design = out.design;
        assert!(
            (out.solution.energy - exact).abs() < 0.01,
            "seed {seed}: {:e}",
            (out.solution.energy - exact).abs()
        );
        assert_eq!(out.solution.assurance, Assurance::Heuristic);
        assert_eq!(out.solution.error, None);
        assert_eq!(out.solution.failure_probability, None);
        let circuits = 2 * u64::from(design.levels) * DEFAULT_POINTS as u64;
        assert_eq!(out.solution.cost.circuits, circuits);
        assert_eq!(out.solution.cost.repetitions, circuits * shots as u64);
        assert_eq!(out.shots, shots as u64);
        let total = shots as f64 * design.evolution_time_per_shot;
        assert!((out.solution.cost.total_evolution_time - total).abs() < 1e-9 * total);
        // ρ = √(12N/(N_s(N²−1)))/δ.
        let ratio = (12.0 * 5.0 / (shots as f64 * 24.0)).sqrt() / design.depth_constant;
        assert!((design.shot_noise_ratio.unwrap() - ratio).abs() < 1e-12);
        let again = qcels::run(&ctx, &system, &options).unwrap();
        assert_eq!(
            again.solution.energy.to_bits(),
            out.solution.energy.to_bits()
        );
        energies.push(out.solution.energy.to_bits());
    }
    energies.dedup();
    assert!(energies.len() > 1, "the seed changes the outcome");
}

/// The fit finds the level that dominates the state, which is the ground
/// level only when the state is dominated by it; a smaller depth constant
/// than the proven one is run and labelled heuristic.
#[test]
fn it_finds_the_dominant_level_and_labels_an_unproven_depth() {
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
    let out = qcels::run(&ctx, &system, &Options::new(0.005, 0.85)).unwrap();
    assert!((out.solution.energy - energies[1]).abs() < 0.005);
    assert!((out.solution.classical.unwrap().ground_energy - energies[0]).abs() < 1e-9);
    // |r| estimates the weight of the fitted level.
    assert!((out.levels.last().unwrap().amplitude - 0.9).abs() < 0.1);
    let shorter = Options {
        depth_constant: Some(0.5),
        ..Options::new(0.005, 0.85)
    };
    let out = qcels::run(&ctx, &system, &shorter).unwrap();
    assert!(!out.design.proven);
    assert_eq!(out.solution.assurance, Assurance::Heuristic);
    assert_eq!(out.solution.error, None);
    assert!((out.design.nominal_max_evolution_time - 100.0).abs() < 1e-9);
}

/// A product formula: every level reads powers of one formula, the estimate
/// is its eigenphase, within the precision plus the measured
/// product-formula bound of the exact energy, and is labelled an estimate.
#[test]
fn a_product_formula_adds_its_own_labelled_term() {
    let ctx = Ctx::new();
    let ring = ising_ring(4, 0.5, 1.0);
    let exact = ising_ring_ground_energy(4, 0.5, 1.0);
    let state = state_with_overlap(&ctx, &ring, 0.9, 2);
    let system = System::with_spectrum(&ctx, &ring, &state).unwrap();
    let options = Options {
        evolution: Evolution::Trotter { order: 2, steps: 2 },
        ..Options::new(0.05, 0.85)
    };
    let out = qcels::run(&ctx, &system, &options).unwrap();
    let term = out.solution.trotter.unwrap();
    assert!(term.energy_bound > 1e-6 && term.energy_bound < 0.3);
    let error = (out.solution.energy - exact).abs();
    assert!(error < 0.05 + term.energy_bound, "{error:e}");
    assert!(error > 1e-9);
    assert_eq!(out.solution.assurance, Assurance::Estimate);
}

/// The deepest circuit against robust phase estimation on the same problem,
/// both with the exact signal and both within the precision: far shorter
/// for an eigenstate, where the proven depth constant vanishes, and longer
/// at an overlap bound of 0.8, where it is 3.0 against `π/3` to `2π/3`.
#[test]
fn the_deepest_circuit_against_robust_phase_estimation() {
    let ctx = Ctx::new();
    let molecule = h2(&ctx);
    let system = System::with_spectrum(&ctx, &molecule.hamiltonian, &molecule.state).unwrap();
    let precision = 1e-3;
    let fitted = qcels::run(&ctx, &system, &Options::new(precision, 1.0)).unwrap();
    let robust = rpe::run(
        &ctx,
        &system,
        &rpe::Options {
            sampling: rpe::Sampling::Analytic,
            ..rpe::Options::new(precision, 1.0)
        },
    )
    .unwrap();
    assert!((fitted.solution.energy - molecule.energy).abs() < precision);
    assert!((robust.solution.energy - molecule.energy).abs() < precision);
    assert!(
        100.0 * fitted.solution.cost.max_evolution_time < robust.solution.cost.max_evolution_time
    );
    let ring = ising_ring(4, 0.5, 1.0);
    let exact = ising_ring_ground_energy(4, 0.5, 1.0);
    let state = state_with_overlap(&ctx, &ring, 0.85, 3);
    let system = System::with_spectrum(&ctx, &ring, &state).unwrap();
    let fitted = qcels::run(&ctx, &system, &Options::new(precision, 0.8)).unwrap();
    let robust = rpe::run(
        &ctx,
        &system,
        &rpe::Options {
            sampling: rpe::Sampling::Analytic,
            ..rpe::Options::new(precision, 0.8)
        },
    )
    .unwrap();
    assert!((fitted.solution.energy - exact).abs() < precision);
    assert!((robust.solution.energy - exact).abs() < precision);
    assert!(fitted.solution.cost.max_evolution_time > robust.solution.cost.max_evolution_time);
}

#[test]
fn refusals_ceilings_and_cancellation() {
    let ctx = Ctx::new();
    let molecule = h2(&ctx);
    let system = System::with_spectrum(&ctx, &molecule.hamiltonian, &molecule.state).unwrap();
    let invalid = |options: &Options| {
        matches!(
            qcels::design(&system, options),
            Err(QError::InvalidInput { .. })
        )
    };
    for overlap in [0.2, 0.5, MIN_OVERLAP, 1.01, f64::NAN] {
        assert!(invalid(&Options::new(0.01, overlap)), "{overlap}");
    }
    // Not positive, and not below radius/(2π).
    for precision in [0.0, -1.0, f64::NAN, 0.31] {
        assert!(invalid(&Options::new(precision, 0.9)), "{precision}");
    }
    for points in [0, 1, 5000] {
        assert!(invalid(&Options {
            points,
            ..Options::new(0.01, 0.9)
        }));
    }
    for delta in [0.0, -0.5, 4.5, f64::NAN] {
        assert!(invalid(&Options {
            depth_constant: Some(delta),
            ..Options::new(0.01, 0.9)
        }));
    }
    // δ/N = 0.8 is not below π/4; six points are enough.
    let widest = Options {
        depth_constant: Some(4.0),
        ..Options::new(0.01, 0.9)
    };
    assert!(invalid(&widest));
    assert!(
        qcels::design(
            &system,
            &Options {
                points: 6,
                ..widest
            }
        )
        .is_ok()
    );
    // The shot noise of a hundred shots at δ = 0.01 is sixteen times the
    // precision: refused, not run. Zero shots are no shots.
    let noisy = Options {
        sampling: Sampling::Fixed(100),
        ..Options::new(0.01, 1.0)
    };
    assert!(invalid(&noisy));
    assert!(invalid(&Options {
        sampling: Sampling::Fixed(0),
        ..Options::new(0.01, 0.9)
    }));
    // No count is derivable from the paper's condition.
    assert!(matches!(
        qcels::run(
            &ctx,
            &system,
            &Options {
                sampling: Sampling::Guaranteed,
                ..Options::new(0.01, 0.9)
            }
        ),
        Err(QError::Unsupported { .. })
    ));
    // More than 2²⁰ applications in one circuit.
    assert!(matches!(
        qcels::design(&system, &Options::new(1e-7, 0.9)),
        Err(QError::Unsupported { .. })
    ));
    let mut constant = PauliSum::new(1).unwrap();
    constant.add(PauliString::IDENTITY, Complex::real(0.3));
    let trivial = System::new(&constant, &Statevector::zero(&ctx, 1).unwrap()).unwrap();
    assert!(matches!(
        qcels::design(&trivial, &Options::new(0.01, 0.9)),
        Err(QError::InvalidInput { .. })
    ));
    let bare = System::new(&molecule.hamiltonian, &molecule.state).unwrap();
    assert!(matches!(
        qcels::run(&ctx, &bare, &Options::new(0.01, 0.9)),
        Err(QError::Unsupported { .. })
    ));
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert!(matches!(
        qcels::run(&cancelled, &system, &Options::new(0.01, 0.9)),
        Err(QError::Cancelled { .. })
    ));
}
