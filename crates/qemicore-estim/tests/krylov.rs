//! Quantum Krylov diagonalisation against classical Rayleigh–Ritz.
//!
//! The reference is independent of the code under test: basis vectors from
//! `qemicore_ops::fock` (exact evolution, the product formula) or from the
//! Chebyshev recurrence with `PauliSum::apply`, orthonormalised explicitly by
//! Gram–Schmidt, and the projected Hamiltonian diagonalised. The crate under
//! test never forms a basis vector: it measures matrix elements by Hadamard
//! tests and solves a thresholded generalised eigenproblem.

mod eft_support;
mod support;

use eft_support::{
    chebyshev_vectors, exact_signal, ising_ring, random_hermitian, random_real_state,
    real_eigenpairs, ritz_values, state_with_overlap,
};
use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_estim::hadamard_test::{Readout, Unitary};
use qemicore_estim::krylov::{self, MAX_DIMENSION, Options};
use qemicore_estim::solver::{Assurance, Overlap, System};
use qemicore_ops::fock::{self, Order};
use qemicore_ops::{Complex, PauliSum};
use qemicore_sim::rng::SplitMix64;
use qemicore_sim::statevector::Statevector;
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::hermitian;
use support::{h2, random_state};

fn exact_vectors(
    ctx: &Ctx,
    h: &PauliSum,
    state: &Statevector,
    dt: f64,
    d: usize,
) -> Vec<Vec<Complex>> {
    (0..d)
        .map(|k| fock::evolve_exact(ctx, h, state.amplitudes(), dt * k as f64).unwrap())
        .collect()
}

/// With exact matrix elements the Ritz values are those of a classical
/// Rayleigh–Ritz in the same subspace, to 1e-10: real-time bases on H₂ and
/// on the Ising ring, with the Toeplitz structure used for both matrices.
#[test]
fn exact_real_time_matrices_reproduce_classical_ritz_values() {
    let ctx = Ctx::new();
    let mut rng = SplitMix64::new(21);
    let cases = [
        (h2(&ctx).hamiltonian, random_real_state(&mut rng, 4), 1.1, 4),
        (ising_ring(4, 1.0, 0.7), random_state(&mut rng, 4), 0.45, 4),
        (
            ising_ring(6, 1.0, 1.2),
            random_real_state(&mut rng, 6),
            0.3,
            3,
        ),
    ];
    for (h, state, dt, d) in &cases {
        let system = System::with_spectrum(&ctx, h, state).unwrap();
        let out = krylov::run(
            &ctx,
            &system,
            &Options::new(Unitary::Exact { time: *dt }, *d),
        )
        .unwrap();
        assert!(out.toeplitz_hamiltonian);
        assert_eq!(out.solved.kept, *d);
        let reference = ritz_values(&ctx, h, &exact_vectors(&ctx, h, state, *dt, *d));
        assert_eq!(out.energies.len(), reference.len());
        for (got, want) in out.energies.iter().zip(&reference) {
            assert!((got - want).abs() < 1e-10, "{got} vs {want}");
        }
        // The overlap matrix is the Toeplitz matrix of the exact signal.
        for j in 0..*d {
            for k in 0..*d {
                let want = exact_signal(&ctx, h, state, dt * (k as f64 - j as f64));
                assert!((out.overlap.get(j, k) - want).abs() < 1e-12);
            }
        }
        // Analytic: no shots, depth D − 1, no error statement.
        assert_eq!(out.solution.cost.repetitions, 0);
        assert_eq!(out.solution.cost.max_depth, *d as u64 - 1);
        assert_eq!(out.solution.assurance, Assurance::Heuristic);
        assert_eq!(out.solution.overlap, Overlap::Nonzero);
        assert!(out.sampling_error.is_none() && out.solution.trotter.is_none());
        // Variational, and the classical default rides along.
        let classical = out.solution.classical.unwrap();
        assert!(out.solution.energy >= classical.ground_energy - 1e-10);
        assert!((classical.lowest_eigenvalue - real_eigenpairs(&ctx, h).0[0]).abs() < 1e-10);
    }
}

/// The Chebyshev basis from walk-operator moments spans the polynomial
/// Krylov space: its Ritz values are classical Lanczos Ritz values, to
/// 1e-10, on H₂, the Ising ring and random Hermitian sums, complex ones
/// included.
#[test]
fn chebyshev_moments_reproduce_lanczos_ritz_values() {
    let ctx = Ctx::new();
    let mut rng = SplitMix64::new(4);
    let cases = [
        (h2(&ctx).hamiltonian, random_real_state(&mut rng, 4), 3),
        (ising_ring(4, 1.0, 0.7), random_state(&mut rng, 4), 4),
        (
            random_hermitian(&mut rng, 3, 10),
            random_state(&mut rng, 3),
            3,
        ),
        (
            random_hermitian(&mut rng, 2, 6),
            random_state(&mut rng, 2),
            2,
        ),
    ];
    for (h, state, d) in &cases {
        let system = System::new(h, state).unwrap();
        let out = krylov::run(&ctx, &system, &Options::new(Unitary::Walk, *d)).unwrap();
        let vectors = chebyshev_vectors(h, h.one_norm(), state.amplitudes(), d - 1);
        let reference = ritz_values(&ctx, h, &vectors);
        assert_eq!(out.solved.kept, *d);
        for (got, want) in out.energies.iter().zip(&reference) {
            assert!((got - want).abs() < 1e-10, "{got} vs {want}");
        }
        // 2D − 1 moments, one real-quadrature circuit each, depth to 2D − 1.
        assert_eq!(out.solution.cost.circuits, 2 * *d as u64 - 1);
        assert_eq!(out.solution.cost.max_depth, 2 * *d as u64 - 1);
        assert!(out.solution.classical.is_none());
        assert_eq!(out.solution.method, "Chebyshev Krylov diagonalisation");
    }
}

/// A product-formula basis is measured pair by pair — the formula does not
/// commute with `H` — and its Ritz values are still Rayleigh quotients of
/// `H`: equal to a classical Rayleigh–Ritz on `fock::evolve_trotter`
/// vectors, and at or above the exact ground energy.
#[test]
fn a_product_formula_basis_is_not_toeplitz_and_stays_variational() {
    let ctx = Ctx::new();
    let h = ising_ring(4, 1.0, 0.8);
    let mut rng = SplitMix64::new(13);
    let state = random_state(&mut rng, 4);
    let system = System::with_spectrum(&ctx, &h, &state).unwrap();
    let unitary = Unitary::Trotter {
        time: 0.5,
        order: 2,
        steps: 1,
    };
    let out = krylov::run(&ctx, &system, &Options::new(unitary, 3)).unwrap();
    assert!(!out.toeplitz_hamiltonian);
    let mut vectors = vec![state.amplitudes().to_vec()];
    for k in 1..3 {
        let next = fock::evolve_trotter(&h, &vectors[k - 1], 0.5, 1, Order::Second).unwrap();
        vectors.push(next);
    }
    let reference = ritz_values(&ctx, &h, &vectors);
    for (got, want) in out.energies.iter().zip(&reference) {
        assert!((got - want).abs() < 1e-9, "{got} vs {want}");
    }
    let classical = out.solution.classical.unwrap();
    assert!(out.solution.energy >= classical.ground_energy - 1e-10);
    // Pairs j ≤ k need depth j + k: the deepest is 2 + 2.
    assert_eq!(out.solution.cost.max_depth, 4);
    let term = out.solution.trotter.unwrap();
    assert!(term.unitary_distance > 1e-4 && term.unitary_distance < 1.0);
    // The Hamiltonian matrix is genuinely not Toeplitz: H₀₀ ≠ H₁₁ would
    // need [H, U] ≠ 0, which a product formula has.
    let spread = (out.hamiltonian.get(0, 0) - out.hamiltonian.get(1, 1)).abs();
    assert!(spread > 1e-6, "diagonal spread {spread:e}");
}

/// The regularisation report is the spectrum of the overlap matrix: on the
/// minimal-basis H₂ determinant, which overlaps two eigenvectors only, a
/// four-vector basis has rank two, the two dropped values are the two
/// smallest eigenvalues of the exact Toeplitz matrix, and the two Ritz
/// values are the two exact levels.
#[test]
fn the_regularisation_report_matches_the_dropped_singular_values() {
    let ctx = Ctx::new();
    let molecule = h2(&ctx);
    let h = &molecule.hamiltonian;
    let state = Statevector::basis(&ctx, 4, 0b0011).unwrap();
    let system = System::with_spectrum(&ctx, h, &state).unwrap();
    let (dt, d) = (1.3, 4);
    let out = krylov::run(&ctx, &system, &Options::new(Unitary::Exact { time: dt }, d)).unwrap();
    // The reference overlap spectrum, from fock's exact signal.
    let mut s = Matrix::zeros(d, d);
    for j in 0..d {
        for k in j..d {
            let z = exact_signal(&ctx, h, &state, dt * (k as f64 - j as f64));
            if j == k {
                s.set(j, j, Complex::ONE);
            } else {
                s.set(j, k, z);
                s.set(k, j, z.conj());
            }
        }
    }
    let (reference, _) = hermitian::eigh(&ctx, &s).unwrap();
    for (got, want) in out.solved.overlap_eigenvalues.iter().zip(&reference) {
        assert!((got - want).abs() < 1e-12);
    }
    assert_eq!(out.solved.kept, 2);
    assert_eq!(out.solved.dropped.len(), 2);
    assert_eq!(out.solved.dropped, out.solved.overlap_eigenvalues[..2]);
    assert!(out.solved.dropped.iter().all(|v| v.abs() < 1e-12));
    assert!((out.solved.cut - 1e-10 * reference[3]).abs() < 1e-18);
    assert!((out.solved.kept_condition - reference[3] / reference[2]).abs() < 1e-6);
    // The determinant lies in the span of the two totally symmetric
    // singlets: both Ritz values are exact eigenvalues.
    let levels = system
        .spectrum()
        .unwrap()
        .levels(state.amplitudes())
        .unwrap();
    assert_eq!(levels.len(), 2);
    assert!((out.energies[0] - molecule.energy).abs() < 1e-9);
    assert!((out.energies[1] - levels[1].energy).abs() < 1e-9);
    // The ladder holds the rank-one and the rank-two answers and descends;
    // the shift is measured against the last rung with a positive eigenvalue.
    assert!(out.solved.ladder.len() >= 2);
    assert!(out.solved.ladder[1].energy <= out.solved.ladder[0].energy + 1e-12);
    assert!((out.solved.ladder[1].energy - out.energies[0]).abs() < 1e-12);
    // A threshold that keeps one direction reports what it cost.
    let coarse = Options {
        threshold: 0.5,
        ..Options::new(Unitary::Exact { time: dt }, d)
    };
    let cut = krylov::run(&ctx, &system, &coarse).unwrap();
    assert_eq!(cut.solved.kept, 1);
    assert!(cut.solution.energy > out.solution.energy + 1e-4);
    assert!((cut.solved.ladder[0].energy - cut.solution.energy).abs() < 1e-12);
}

/// The lowest Ritz value converges on the exact ground energy as the
/// dimension grows — three scales, strictly improving — from a state whose
/// ground overlap is 0.2.
#[test]
fn ritz_values_converge_with_the_dimension_at_low_overlap() {
    let ctx = Ctx::new();
    let h = ising_ring(6, 1.0, 0.9);
    let state = state_with_overlap(&ctx, &h, 0.2, 6);
    let system = System::with_spectrum(&ctx, &h, &state).unwrap();
    let exact = system.classical().unwrap().unwrap();
    assert!((exact.overlap - 0.2).abs() < 1e-9);
    for unitary in [Unitary::Exact { time: 0.35 }, Unitary::Walk] {
        let mut errors = Vec::new();
        for d in [2usize, 4, 7] {
            let out = krylov::run(&ctx, &system, &Options::new(unitary, d)).unwrap();
            errors.push(out.solution.energy - exact.ground_energy);
        }
        assert!(errors.iter().all(|e| *e > -1e-9), "{errors:?}");
        assert!(errors[0] > errors[1] && errors[1] > errors[2], "{errors:?}");
        // Seven vectors hold all seven levels the state has weight on.
        assert!(errors[2] < 1e-7, "{errors:?}");
    }
}

/// Sampled matrices: the thresholded Ritz value lies within four first-order
/// bounds of the analytic one at three shot counts, and the bound falls as
/// `1/√shots`.
///
/// The bound is an upper bound on the first-order standard deviation, so
/// four of it is at least a four-sigma band (6e-5 a comparison under the
/// normal approximation); seeds are fixed.
#[test]
fn sampled_matrices_stay_within_the_first_order_bound() {
    let ctx = Ctx::new();
    let molecule = h2(&ctx);
    let h = &molecule.hamiltonian;
    // Half the weight on the ground state and half on the degenerate
    // one-electron level 0.6 Ha above it: two levels, so two vectors are
    // exact, and at Δt = 4 the overlap |cos(0.6·4/2)| = 0.36 leaves the
    // overlap matrix well conditioned.
    let state = state_with_overlap(&ctx, h, 0.5, 2);
    let system = System::with_spectrum(&ctx, h, &state).unwrap();
    let analytic = Options {
        threshold: 1e-2,
        ..Options::new(Unitary::Exact { time: 4.0 }, 2)
    };
    let reference = krylov::run(&ctx, &system, &analytic).unwrap();
    assert!((reference.solution.energy - molecule.energy).abs() < 1e-9);
    assert!(reference.solved.condition < 3.0);
    let mut bounds = Vec::new();
    for (index, shots) in [2_000usize, 20_000, 200_000].into_iter().enumerate() {
        let options = Options {
            readout: Readout::Sampled { shots },
            seed: Some(50 + index as u64),
            ..analytic
        };
        let out = krylov::run(&ctx, &system, &options).unwrap();
        let bound = out.sampling_error.unwrap();
        assert_eq!(out.solved.kept, 2);
        assert_eq!(out.solution.assurance, Assurance::Estimate);
        assert_eq!(out.solution.error, Some(bound));
        let deviation = (out.solution.energy - reference.solution.energy).abs();
        assert!(
            deviation < 4.0 * bound,
            "{shots}: {deviation:e} vs {bound:e}"
        );
        // One overlap element and two Hamiltonian elements of fourteen
        // strings: shots are spent, and every circuit is at most depth one.
        assert!(out.solution.cost.repetitions >= 6 * shots as u64);
        assert_eq!(out.solution.cost.max_depth, 1);
        bounds.push(bound);
        let again = krylov::run(&ctx, &system, &options).unwrap();
        assert_eq!(
            again.solution.energy.to_bits(),
            out.solution.energy.to_bits()
        );
    }
    for pair in bounds.windows(2) {
        let ratio = pair[0] / pair[1];
        assert!(ratio > 2.5 && ratio < 4.0, "√10 expected, got {ratio}");
    }
    // Sampled Chebyshev moments, the same check.
    let walk = Options {
        readout: Readout::Sampled { shots: 100_000 },
        seed: Some(7),
        threshold: 1e-2,
        ..Options::new(Unitary::Walk, 2)
    };
    let sampled = krylov::run(&ctx, &system, &walk).unwrap();
    let exact = krylov::run(
        &ctx,
        &system,
        &Options {
            readout: Readout::Analytic,
            ..walk
        },
    )
    .unwrap();
    let bound = sampled.sampling_error.unwrap();
    assert!((sampled.solution.energy - exact.solution.energy).abs() < 4.0 * bound);
    assert_eq!(sampled.solution.cost.repetitions, 3 * 100_000);
}

#[test]
fn refusals_ceilings_and_cancellation() {
    let ctx = Ctx::new();
    let molecule = h2(&ctx);
    let system = System::with_spectrum(&ctx, &molecule.hamiltonian, &molecule.state).unwrap();
    let exact = Unitary::Exact { time: 1.0 };
    assert!(matches!(
        krylov::run(&ctx, &system, &Options::new(exact, 0)),
        Err(QError::InvalidInput { .. })
    ));
    assert!(matches!(
        krylov::run(&ctx, &system, &Options::new(exact, MAX_DIMENSION + 1)),
        Err(QError::Unsupported { .. })
    ));
    for threshold in [-1e-3, 1.0, f64::NAN] {
        let options = Options {
            threshold,
            ..Options::new(exact, 2)
        };
        assert!(matches!(
            krylov::run(&ctx, &system, &options),
            Err(QError::InvalidInput { .. })
        ));
    }
    let none = Options {
        readout: Readout::Sampled { shots: 0 },
        ..Options::new(exact, 2)
    };
    assert!(krylov::run(&ctx, &system, &none).is_err());
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert!(matches!(
        krylov::run(&cancelled, &system, &Options::new(exact, 2)),
        Err(QError::Cancelled { .. })
    ));
    // An eigenstate spans one direction: a second vector adds nothing, the
    // report says so, and the energy is the eigenvalue.
    let out = krylov::run(&ctx, &system, &Options::new(exact, 2)).unwrap();
    assert_eq!(out.solved.kept, 1);
    assert!((out.solution.energy - molecule.energy).abs() < 1e-10);
}
