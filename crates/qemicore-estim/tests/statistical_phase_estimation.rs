//! Statistical phase estimation against exact diagonalisation.
//!
//! The reference energies come from `qemicore_ops` (the real symmetric
//! eigensolver on the dense matrix, the sector ground state of H₂) and the
//! closed form of the Ising ring. Every sampled assertion is the method's
//! own finite-sample guarantee at its stated failure probability, with the
//! seed fixed.

mod eft_support;
mod support;

use eft_support::{ising_ring, ising_ring_ground_energy, real_eigenpairs, state_with_overlap};
use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_estim::solver::{Assurance, Overlap, System};
use qemicore_estim::statistical_phase_estimation::{
    self as spe, Evolution, Options, Sampling, WINDOW,
};
use qemicore_ops::{Complex, Pauli, PauliString, PauliSum};
use qemicore_sim::statevector::Statevector;
use support::h2;

fn analytic(precision: f64, overlap: f64) -> Options {
    Options {
        sampling: Sampling::Analytic,
        ..Options::new(precision, overlap)
    }
}

/// With the exact signal the estimate is within the stated precision,
/// deterministically, at three precisions on three systems, and the bracket
/// holds the ground level; the deepest circuit doubles as the precision
/// halves, which is the Heisenberg trade the method is built on.
#[test]
fn the_exact_signal_gives_the_ground_energy_within_the_stated_precision() {
    let ctx = Ctx::new();
    let molecule = h2(&ctx);
    let ring = ising_ring(4, 1.0, 0.6);
    let ring6 = ising_ring(6, 1.0, 1.1);
    let cases = [
        (
            molecule.hamiltonian.clone(),
            Statevector::basis(&ctx, 4, 0b0011).unwrap(),
            molecule.energy,
            0.9,
        ),
        (
            ring.clone(),
            state_with_overlap(&ctx, &ring, 0.3, 5),
            ising_ring_ground_energy(4, 1.0, 0.6),
            0.25,
        ),
        (
            ring6.clone(),
            state_with_overlap(&ctx, &ring6, 0.45, 3),
            ising_ring_ground_energy(6, 1.0, 1.1),
            0.4,
        ),
    ];
    for (h, state, exact, eta) in &cases {
        let system = System::with_spectrum(&ctx, h, state).unwrap();
        let mut depths = Vec::new();
        for precision in [0.08, 0.04, 0.02] {
            let out = spe::run(&ctx, &system, &analytic(precision, *eta)).unwrap();
            let error = (out.solution.energy - exact).abs();
            assert!(error <= precision, "ε = {precision}: error {error:e}");
            assert!(out.interval.0 < *exact && *exact <= out.interval.1);
            assert!((out.interval.1 - out.interval.0 - 2.0 * precision).abs() < 1e-9);
            assert_eq!(out.solution.assurance, Assurance::Bound);
            assert_eq!(out.solution.error, Some(precision));
            assert_eq!(out.solution.failure_probability, Some(0.0));
            assert_eq!(out.solution.overlap, Overlap::AtLeast(*eta));
            assert_eq!(out.solution.cost.max_depth, out.design.harmonics);
            assert_eq!(out.solution.cost.repetitions, 0);
            assert!(
                (out.solution.cost.max_evolution_time - out.design.max_evolution_time).abs() < 1e-9
            );
            let classical = out.solution.classical.unwrap();
            assert!((classical.ground_energy - exact).abs() < 1e-9);
            assert!(classical.overlap >= *eta);
            // The design is what the documentation derives.
            assert!((out.design.tau - WINDOW / system.radius()).abs() < 1e-12);
            assert!((out.design.resolution - 2.0 * out.design.tau * precision / 3.0).abs() < 1e-12);
            assert!(out.design.filter_error <= eta / 8.0);
            depths.push(out.design.max_evolution_time);
        }
        for pair in depths.windows(2) {
            let ratio = pair[1] / pair[0];
            assert!(ratio > 1.95 && ratio < 2.05, "T_max ratio {ratio}");
        }
        // T_max·ε is a constant of order π·log(1/η): between 3 and 40 here.
        let product = depths[2] * 0.02;
        assert!(product > 3.0 && product < 40.0, "T_max·ε = {product}");
    }
}

/// The sampled estimator at the Hoeffding sample count meets its guarantee:
/// within `ε` of the exact energy for every one of five seeds (each may fail
/// with probability at most 0.01), with one shot per circuit and the total
/// evolution time the design predicted.
#[test]
fn the_sampled_estimator_meets_its_guarantee() {
    let ctx = Ctx::new();
    let molecule = h2(&ctx);
    let state = state_with_overlap(&ctx, &molecule.hamiltonian, 0.6, 2);
    let system = System::with_spectrum(&ctx, &molecule.hamiltonian, &state).unwrap();
    let precision = 0.06;
    for seed in 0..5u64 {
        let options = Options {
            seed: Some(seed),
            ..Options::new(precision, 0.5)
        };
        let out = spe::run(&ctx, &system, &options).unwrap();
        let error = (out.solution.energy - molecule.energy).abs();
        assert!(error <= precision, "seed {seed}: error {error:e}");
        assert_eq!(out.samples, out.design.samples);
        assert_eq!(out.solution.cost.repetitions, 2 * out.samples);
        assert_eq!(out.solution.failure_probability, Some(0.01));
        assert_eq!(out.solution.assurance, Assurance::Bound);
        assert!(out.solution.cost.max_depth <= out.design.harmonics);
        // Σ J over N samples has a relative spread of a few per cent of
        // 1/√N; five per cent is far outside it.
        let ratio =
            out.solution.cost.total_evolution_time / out.design.expected_total_evolution_time;
        assert!((ratio - 1.0).abs() < 0.05, "total time ratio {ratio}");
        let again = spe::run(&ctx, &system, &options).unwrap();
        assert_eq!(
            again.solution.energy.to_bits(),
            out.solution.energy.to_bits()
        );
    }
}

/// The repetition cost follows `1/η²` and the depth does not: halving the
/// overlap bound multiplies the samples by four and a logarithm, and leaves
/// the deepest circuit within a logarithm.
#[test]
fn samples_grow_as_the_inverse_square_of_the_overlap() {
    let ctx = Ctx::new();
    let ring = ising_ring(4, 1.0, 0.6);
    let state = Statevector::zero(&ctx, 4).unwrap();
    let system = System::new(&ring, &state).unwrap();
    let designs: Vec<_> = [0.4, 0.2, 0.1]
        .iter()
        .map(|eta| spe::design(&system, &Options::new(0.05, *eta)).unwrap())
        .collect();
    for pair in designs.windows(2) {
        let samples = pair[1].samples as f64 / pair[0].samples as f64;
        assert!(samples > 4.0 && samples < 6.5, "samples ratio {samples}");
        let depth = pair[1].max_evolution_time / pair[0].max_evolution_time;
        assert!(depth > 1.0 && depth < 1.35, "depth ratio {depth}");
    }
    // The Hoeffding count, recomputed from the documented formula.
    let d = &designs[0];
    let t: f64 = 0.4 / 8.0;
    let want = 16.0 * d.weight * d.weight * (2.0 * d.grid_points as f64 / 0.01).ln()
        / (std::f64::consts::PI.powi(2) * t * t);
    assert_eq!(d.samples, support::ceil(want));
    let mut weight = 0.0;
    for j in (1..=d.harmonics).step_by(2) {
        weight += (-0.5 * d.width * d.width * (j as f64).powi(2)).exp() / j as f64;
    }
    assert!((weight - d.weight).abs() < 1e-12);
}

/// The reason the method exists: with a ground-state weight of 0.15 it
/// still returns the ground energy within its precision, sampled, at its
/// guaranteed sample count.
#[test]
fn a_low_overlap_state_still_gives_the_ground_energy() {
    let ctx = Ctx::new();
    let ring = ising_ring(4, 1.0, 0.6);
    let state = state_with_overlap(&ctx, &ring, 0.15, 4);
    let system = System::with_spectrum(&ctx, &ring, &state).unwrap();
    let exact = ising_ring_ground_energy(4, 1.0, 0.6);
    let options = Options {
        seed: Some(2024),
        ..Options::new(0.1, 0.12)
    };
    let out = spe::run(&ctx, &system, &options).unwrap();
    assert!((out.solution.energy - exact).abs() <= 0.1);
    assert!((out.solution.classical.unwrap().overlap - 0.15).abs() < 1e-9);
}

/// The overlap bound is an assumption, and the result says so: claim more
/// overlap than the state has and the search walks past the ground level to
/// the first level where the cumulative weight does reach the claim.
#[test]
fn a_false_overlap_claim_finds_a_higher_level() {
    let ctx = Ctx::new();
    let ring = ising_ring(4, 1.0, 0.6);
    let (energies, _) = real_eigenpairs(&ctx, &ring);
    let state = state_with_overlap(&ctx, &ring, 0.05, 1);
    let system = System::with_spectrum(&ctx, &ring, &state).unwrap();
    let out = spe::run(&ctx, &system, &analytic(0.03, 0.4)).unwrap();
    assert!((out.solution.energy - energies[1]).abs() <= 0.03);
    assert!(out.solution.energy > energies[0] + 0.03);
    // The classical default beside it shows the claim was false.
    assert!(out.solution.classical.unwrap().overlap < 0.4);
}

/// A product formula: the search finds the formula's lowest eigenphase, so
/// the energy is within the precision plus the measured product-formula
/// bound of the exact one, and the result is labelled an estimate.
#[test]
fn a_product_formula_adds_its_own_labelled_term() {
    let ctx = Ctx::new();
    let ring = ising_ring(4, 1.0, 0.6);
    let state = state_with_overlap(&ctx, &ring, 0.5, 3);
    let system = System::with_spectrum(&ctx, &ring, &state).unwrap();
    let exact = ising_ring_ground_energy(4, 1.0, 0.6);
    let options = Options {
        evolution: Evolution::Trotter { order: 2, steps: 2 },
        ..analytic(0.08, 0.45)
    };
    let out = spe::run(&ctx, &system, &options).unwrap();
    let term = out.solution.trotter.unwrap();
    assert!(term.energy_bound > 0.0 && term.energy_bound < 0.2);
    assert!((out.solution.energy - exact).abs() <= 0.08 + term.energy_bound);
    assert_eq!(out.solution.assurance, Assurance::Estimate);
    assert_eq!(out.solution.cost.max_depth, out.design.harmonics);
}

#[test]
fn refusals_ceilings_cancellation_and_memory() {
    let ctx = Ctx::new();
    let molecule = h2(&ctx);
    let system = System::with_spectrum(&ctx, &molecule.hamiltonian, &molecule.state).unwrap();
    for (precision, overlap, failure) in [
        (0.0, 0.5, 0.01),
        (-0.1, 0.5, 0.01),
        (f64::NAN, 0.5, 0.01),
        (0.05, 0.0, 0.01),
        (0.05, 1.0, 0.01),
        (0.05, 0.5, 0.0),
        (0.05, 0.5, 1.0),
        // Coarser than three quarters of the radius.
        (system.radius(), 0.5, 0.01),
    ] {
        let options = Options {
            failure_probability: failure,
            ..Options::new(precision, overlap)
        };
        assert!(
            matches!(
                spe::design(&system, &options),
                Err(QError::InvalidInput { .. })
            ),
            "{precision} {overlap} {failure}"
        );
    }
    // A multiple of the identity has nothing to estimate.
    let mut constant = PauliSum::new(1).unwrap();
    constant.add(PauliString::IDENTITY, Complex::real(0.3));
    let trivial = System::new(&constant, &Statevector::zero(&ctx, 1).unwrap()).unwrap();
    assert!(matches!(
        spe::design(&trivial, &Options::new(0.01, 0.5)),
        Err(QError::InvalidInput { .. })
    ));
    // A precision that needs more than 2²⁰ applications in one circuit.
    assert!(matches!(
        spe::design(&system, &Options::new(1e-7, 0.5)),
        Err(QError::Unsupported { .. })
    ));
    // Fewer samples than the bound asks for: no guarantee is claimed.
    let few = Options {
        sampling: Sampling::Fixed(500),
        seed: Some(1),
        ..Options::new(0.05, 0.5)
    };
    let out = spe::run(&ctx, &system, &few).unwrap();
    assert_eq!(out.solution.assurance, Assurance::Heuristic);
    assert_eq!(out.solution.error, None);
    assert_eq!(out.samples, 500);
    let none = Options {
        sampling: Sampling::Fixed(0),
        ..Options::new(0.05, 0.5)
    };
    assert!(matches!(
        spe::run(&ctx, &system, &none),
        Err(QError::InvalidInput { .. })
    ));
    // The exact evolution needs the spectrum.
    let bare = System::new(&molecule.hamiltonian, &molecule.state).unwrap();
    assert!(matches!(
        spe::run(&ctx, &bare, &Options::new(0.05, 0.5)),
        Err(QError::Unsupported { .. })
    ));
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert!(matches!(
        spe::run(&cancelled, &system, &Options::new(0.05, 0.5)),
        Err(QError::Cancelled { .. })
    ));
    // Memory: the per-harmonic tables of a fine precision pass one mebibyte.
    let mut single = PauliSum::new(1).unwrap();
    single.add(PauliString::single(0, Pauli::Z), Complex::ONE);
    let qubit = System::with_spectrum(&ctx, &single, &Statevector::zero(&ctx, 1).unwrap()).unwrap();
    let fine = analytic(1e-4, 0.5);
    assert!(spe::design(&qubit, &fine).unwrap().harmonics > 30_000);
    let tight = Ctx::new().with_memory_limit(1 << 19);
    assert!(matches!(
        spe::run(&tight, &qubit, &fine),
        Err(QError::MemoryExceeded { .. })
    ));
    // With room it resolves the eigenvalue of Z on |0⟩, which is +1.
    let out = spe::run(&ctx, &qubit, &fine).unwrap();
    assert!((out.solution.energy - 1.0).abs() <= 1e-4);
}
