//! Observable dynamic mode decomposition against exact diagonalisation.
//!
//! References: the sector ground state of H₂ from `qemicore_ops` and the
//! closed form of the Ising ring. The exact-signal assertions rest on the
//! signal being a finite sum of exponentials, which a linear model with
//! enough delays reproduces; the sampled ones are a stated tolerance at
//! fixed seeds, because the method has no error statement.

mod eft_support;
mod support;

use eft_support::{ising_ring, ising_ring_ground_energy, state_with_overlap};
use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_estim::odmd::{
    self, DEFAULT_THRESHOLD, Evolution, MAX_SNAPSHOTS, Options, STEP_FRACTION, Sampling, Signal,
};
use qemicore_estim::solver::{Assurance, Overlap, System};
use qemicore_estim::{qcels, robust_phase_estimation as rpe};
use qemicore_ops::{Complex, PauliString, PauliSum};
use qemicore_sim::statevector::Statevector;
use support::h2;

/// With the exact signal the ground energy is recovered to rounding once
/// the delays outnumber the levels the state has weight on — on the
/// Hartree–Fock determinant of H₂ (two levels) and on a state with 30 % of
/// its weight on the ground level of the Ising ring (five levels), which
/// robust phase estimation and QCELS both refuse — from the complex signal
/// and from its real part alone, with the cost and the design the closed
/// forms.
#[test]
fn the_exact_signal_gives_the_ground_energy() {
    let ctx = Ctx::new();
    let molecule = h2(&ctx);
    let ring = ising_ring(4, 0.5, 1.0);
    let cases = [
        (
            molecule.hamiltonian.clone(),
            Statevector::basis(&ctx, 4, 0b0011).unwrap(),
            molecule.energy,
        ),
        (
            ring.clone(),
            state_with_overlap(&ctx, &ring, 0.3, 5),
            ising_ring_ground_energy(4, 0.5, 1.0),
        ),
    ];
    for (h, state, exact) in &cases {
        let system = System::with_spectrum(&ctx, h, state).unwrap();
        // The distinct levels the state has weight on: two for the
        // determinant, five for the ring state (two of its six eigenvectors
        // are degenerate).
        let levels = system
            .spectrum()
            .unwrap()
            .levels(state.amplitudes())
            .unwrap()
            .len();
        let radius = system.radius();
        for (signal, snapshots) in [(Signal::Complex, 16), (Signal::Real, 32)] {
            let options = Options {
                signal,
                ..Options::new(snapshots)
            };
            let out = odmd::run(&ctx, &system, &options).unwrap();
            let design = out.design;
            let error = (out.solution.energy - exact).abs();
            assert!(error < 1e-9, "{signal:?}: {error:e}");
            assert_eq!(out.solution.assurance, Assurance::Heuristic);
            assert_eq!(out.solution.error, None);
            assert_eq!(out.solution.failure_probability, None);
            assert_eq!(out.solution.overlap, Overlap::Nonzero);
            // d = ⌊(K + 1)/2⌋, K + d + 1 samples, Δt three quarters of the
            // limit, the shift that puts the spectrum where the signal
            // needs it.
            let (limit, shift, quadratures, modes) = match signal {
                Signal::Complex => (std::f64::consts::PI / radius, system.center(), 1, levels),
                Signal::Real => (
                    std::f64::consts::FRAC_PI_2 / radius,
                    system.center() + radius,
                    0,
                    2 * levels,
                ),
            };
            assert_eq!(design.delays, snapshots / 2);
            assert_eq!(design.observables, snapshots + snapshots / 2);
            assert!((design.time_step_limit - limit).abs() < 1e-12);
            assert!((design.time_step - STEP_FRACTION * limit).abs() < 1e-12);
            assert!((design.shift - shift).abs() < 1e-12);
            assert!((design.threshold - DEFAULT_THRESHOLD).abs() < f64::EPSILON);
            assert_eq!(design.noise_level, None);
            // One exponential per level (a pair for the real part), fitted
            // without residue, the chosen one on the unit circle.
            assert_eq!(out.decomposition.rank, modes);
            assert!(out.decomposition.residual < 1e-9);
            assert!((out.decomposition.modulus - 1.0).abs() < 1e-9);
            let deepest = design.observables as u64 - 1;
            let cost = out.solution.cost;
            assert_eq!(cost.max_depth, deepest);
            assert_eq!(cost.circuits, (quadratures + 1) * design.observables as u64);
            assert_eq!(cost.repetitions, 0);
            assert!(
                (cost.max_evolution_time - deepest as f64 * design.time_step).abs() < 1e-9
                    && (design.max_evolution_time - cost.max_evolution_time).abs() < 1e-9
            );
            assert_eq!(out.evaluations, design.observables as u64);
            let last = out.trace.last().unwrap();
            assert_eq!(last.snapshots, snapshots);
            assert_eq!(last.energy, Some(out.solution.energy));
            assert!(
                out.trace
                    .windows(2)
                    .all(|w| w[0].snapshots < w[1].snapshots)
            );
            assert!(out.drift.unwrap() < 1e-6);
        }
        // Too few delays for the levels: the model cannot hold them, and
        // says so through its residual.
        if levels > 2 {
            let short = odmd::run(&ctx, &system, &Options::new(4)).unwrap();
            assert!(short.decomposition.residual > 1e-6);
            assert!((short.solution.energy - exact).abs() > 1e-6);
        }
    }
    // The overlap the single-exponential methods need is not there.
    let low = System::with_spectrum(&ctx, &ring, &state_with_overlap(&ctx, &ring, 0.3, 5)).unwrap();
    assert!(rpe::design(&low, &rpe::Options::new(0.01, 0.3)).is_err());
    assert!(qcels::design(&low, &qcels::Options::new(0.01, 0.3)).is_err());
}

/// Ten thousand shots per circuit on the Hartree–Fock determinant of H₂:
/// the threshold is the paper's ten times the noise level, four seeds land
/// within 2 mHa (complex) and 5 mHa (real part) — stated tolerances, not
/// guarantees — the accounts are the closed forms, and a run reproduces bit
/// for bit.
#[test]
fn the_sampled_signal_lands_within_a_stated_tolerance() {
    let ctx = Ctx::new();
    let molecule = h2(&ctx);
    let state = Statevector::basis(&ctx, 4, 0b0011).unwrap();
    let system = System::with_spectrum(&ctx, &molecule.hamiltonian, &state).unwrap();
    let shots = 10_000usize;
    for (signal, tolerance, quadratures) in [(Signal::Complex, 2e-3, 2), (Signal::Real, 5e-3, 1)] {
        let mut energies = Vec::new();
        for seed in 0..4u64 {
            let options = Options {
                signal,
                sampling: Sampling::Fixed(shots),
                seed: Some(seed),
                ..Options::new(20)
            };
            let out = odmd::run(&ctx, &system, &options).unwrap();
            let design = out.design;
            let error = (out.solution.energy - molecule.energy).abs();
            assert!(error < tolerance, "{signal:?}, seed {seed}: {error:e}");
            assert_eq!(out.solution.assurance, Assurance::Heuristic);
            assert_eq!(out.solution.error, None);
            // ε = 1/√M = 0.01, δ̃ = 10ε, inside the range of the rule.
            assert!((design.noise_level.unwrap() - 0.01).abs() < 1e-15);
            assert!((design.threshold - 0.1).abs() < 1e-15);
            assert!(design.rule_in_range);
            let circuits = quadratures * design.observables as u64;
            assert_eq!(out.solution.cost.circuits, circuits);
            assert_eq!(out.solution.cost.repetitions, circuits * shots as u64);
            assert_eq!(out.shots, shots as u64);
            let total = shots as f64 * design.evolution_time_per_shot;
            assert!((out.solution.cost.total_evolution_time - total).abs() < 1e-9 * total);
            // The noise is cut: fewer modes are kept than delays.
            assert!(out.decomposition.rank < design.delays);
            let again = odmd::run(&ctx, &system, &options).unwrap();
            assert_eq!(
                again.solution.energy.to_bits(),
                out.solution.energy.to_bits()
            );
            energies.push(out.solution.energy.to_bits());
        }
        energies.dedup();
        assert!(energies.len() > 1, "the seed changes the outcome");
    }
    // A thousand shots: the rule is applied outside the range the paper
    // states it for, and the design says so.
    let coarse = Options {
        sampling: Sampling::Fixed(1000),
        ..Options::new(20)
    };
    assert!(!odmd::design(&system, &coarse).unwrap().rule_in_range);
}

/// A product formula: the decomposition finds the formula's eigenphase,
/// within the measured product-formula bound of the exact energy.
#[test]
fn a_product_formula_adds_its_own_labelled_term() {
    let ctx = Ctx::new();
    let ring = ising_ring(4, 0.5, 1.0);
    let exact = ising_ring_ground_energy(4, 0.5, 1.0);
    let state = state_with_overlap(&ctx, &ring, 0.6, 3);
    let system = System::with_spectrum(&ctx, &ring, &state).unwrap();
    let options = Options {
        evolution: Evolution::Trotter { order: 2, steps: 2 },
        ..Options::new(16)
    };
    let out = odmd::run(&ctx, &system, &options).unwrap();
    let term = out.solution.trotter.unwrap();
    assert!(term.energy_bound > 1e-6 && term.energy_bound < 0.3);
    let error = (out.solution.energy - exact).abs();
    assert!(error < term.energy_bound + 1e-6, "{error:e}");
    assert!(error > 1e-9);
    assert_eq!(out.solution.assurance, Assurance::Heuristic);
}

#[test]
fn refusals_ceilings_and_cancellation() {
    let ctx = Ctx::new();
    let molecule = h2(&ctx);
    let system = System::with_spectrum(&ctx, &molecule.hamiltonian, &molecule.state).unwrap();
    let invalid = |options: &Options| {
        matches!(
            odmd::design(&system, options),
            Err(QError::InvalidInput { .. })
        )
    };
    for snapshots in [0, 1, MAX_SNAPSHOTS + 1] {
        assert!(invalid(&Options::new(snapshots)), "{snapshots}");
    }
    // Outside (0, 1], and ⌊0.2·4⌋ = 0 delays.
    for embedding in [0.0, -0.5, 1.5, f64::NAN, 0.2] {
        assert!(invalid(&Options {
            embedding,
            ..Options::new(4)
        }));
    }
    // The aliasing limit: π/radius for the complex signal and half of it for
    // the real part, which a step fine for the complex signal violates.
    let limit = std::f64::consts::PI / system.radius();
    for step in [0.0, -1.0, f64::NAN, limit, 2.0 * limit] {
        assert!(invalid(&Options {
            time_step: Some(step),
            ..Options::new(8)
        }));
    }
    let between = Options {
        time_step: Some(0.75 * limit),
        ..Options::new(8)
    };
    assert!(odmd::design(&system, &between).is_ok());
    assert!(invalid(&Options {
        signal: Signal::Real,
        ..between
    }));
    for threshold in [0.0, 1.0, -0.1, f64::NAN] {
        assert!(invalid(&Options {
            threshold: Some(threshold),
            ..Options::new(8)
        }));
    }
    // At a hundred shots ten times the noise level is one: nothing would be
    // kept. An explicit threshold is accepted.
    let few = Options {
        sampling: Sampling::Fixed(100),
        ..Options::new(8)
    };
    assert!(invalid(&few));
    assert!(
        odmd::design(
            &system,
            &Options {
                threshold: Some(0.3),
                ..few
            }
        )
        .is_ok()
    );
    assert!(invalid(&Options {
        sampling: Sampling::Fixed(0),
        ..Options::new(8)
    }));
    assert!(matches!(
        odmd::run(
            &ctx,
            &system,
            &Options {
                sampling: Sampling::Guaranteed,
                ..Options::new(8)
            }
        ),
        Err(QError::Unsupported { .. })
    ));
    let mut constant = PauliSum::new(1).unwrap();
    constant.add(PauliString::IDENTITY, Complex::real(0.3));
    let trivial = System::new(&constant, &Statevector::zero(&ctx, 1).unwrap()).unwrap();
    assert!(matches!(
        odmd::design(&trivial, &Options::new(8)),
        Err(QError::InvalidInput { .. })
    ));
    let bare = System::new(&molecule.hamiltonian, &molecule.state).unwrap();
    assert!(matches!(
        odmd::run(&ctx, &bare, &Options::new(8)),
        Err(QError::Unsupported { .. })
    ));
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert!(matches!(
        odmd::run(&cancelled, &system, &Options::new(8)),
        Err(QError::Cancelled { .. })
    ));
}
