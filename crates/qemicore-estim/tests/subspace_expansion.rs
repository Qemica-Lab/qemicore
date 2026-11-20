//! Quantum subspace expansion against the closed forms of minimal-basis H₂
//! and against exact diagonalisation.
//!
//! In the minimal basis the two-electron `S_z = 0` sector is four
//! determinants and its levels are closed forms of the integrals (Szabo and
//! Ostlund, "Modern Quantum Chemistry", §2.3 and §4.1): the triplet
//! `h₁₁ + h₂₂ + J₁₂ − K₁₂`, the open-shell singlet `h₁₁ + h₂₂ + J₁₂ + K₁₂`,
//! and the two closed-shell singlets, the eigenvalues of
//! `[[2h₁₁ + J₁₁, K₁₂], [K₁₂, 2h₂₂ + J₂₂]]`. None of this uses the code
//! under test.

mod eft_support;
mod support;

use eft_support::{ising_ring, real_eigenpairs};
use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_estim::grouping::{self, Commutation};
use qemicore_estim::pauli_estimation;
use qemicore_estim::solver::{Assurance, System};
use qemicore_estim::subspace_expansion::{self as qse, Options, Pool, Readout};
use qemicore_ops::jordan_wigner;
use qemicore_sim::rng::SplitMix64;
use qemicore_sim::statevector::Statevector;
use support::{
    H2_H11, H2_H22, H2_J11, H2_J12, H2_J22, H2_K12, h2, random_integrals,
    random_real_spin_sector_state,
};

struct Levels {
    ground: f64,
    triplet: f64,
    open_singlet: f64,
    double_singlet: f64,
    hartree_fock: f64,
}

fn levels() -> Levels {
    let (a, b) = (2.0 * H2_H11 + H2_J11, 2.0 * H2_H22 + H2_J22);
    let root = (0.25 * (a - b) * (a - b) + H2_K12 * H2_K12).sqrt();
    Levels {
        ground: 0.5 * (a + b) - root,
        double_singlet: 0.5 * (a + b) + root,
        triplet: H2_H11 + H2_H22 + H2_J12 - H2_K12,
        open_singlet: H2_H11 + H2_H22 + H2_J12 + H2_K12,
        hartree_fock: a,
    }
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() < 1e-9
}

/// Singles on the exact ground state of H₂: the ground state, the triplet
/// and the open-shell singlet, exactly — and nothing else. Two of the five
/// operators are redundant and the report says so. The doubly excited
/// singlet is out of reach until the number operators are added.
#[test]
fn singles_on_the_ground_state_reach_the_singly_excited_states_of_h2() {
    let ctx = Ctx::new();
    let molecule = h2(&ctx);
    let system = System::with_spectrum(&ctx, &molecule.hamiltonian, &molecule.state).unwrap();
    let want = levels();
    assert!(close(molecule.energy, want.ground));
    let out = qse::run(&ctx, &system, &Options::default()).unwrap();
    assert_eq!(out.pool.len(), 5);
    assert_eq!(out.solved.kept, 3);
    assert_eq!(out.solved.dropped.len(), 2);
    assert!(out.solved.dropped.iter().all(|v| v.abs() < 1e-12));
    assert!(out.solved.condition > 1e10);
    assert!(out.solved.kept_condition < 1e3);
    assert_eq!(out.energies.len(), 3);
    assert!(close(out.energies[0], want.ground));
    assert!(close(out.energies[1], want.triplet));
    assert!(close(out.energies[2], want.open_singlet));
    assert!(close(
        out.excitation_energies[1],
        want.triplet - want.ground
    ));
    assert!(close(
        out.excitation_energies[2],
        want.open_singlet - want.ground
    ));
    assert!(out.energies.iter().all(|e| !close(*e, want.double_singlet)));
    // No controlled evolution and, with exact elements, no shots.
    assert_eq!(out.solution.cost.max_depth, 0);
    assert_eq!(out.solution.cost.repetitions, 0);
    assert_eq!(out.solution.assurance, Assurance::Heuristic);
    assert!(close(
        out.solution.classical.unwrap().ground_energy,
        want.ground
    ));
    // The number operators separate the two closed-shell determinants.
    let diagonal = Options {
        pool: Pool {
            diagonal: true,
            ..Pool::default()
        },
        ..Options::default()
    };
    let full = qse::run(&ctx, &system, &diagonal).unwrap();
    assert_eq!(full.solved.kept, 4);
    for (got, want) in full.energies.iter().zip([
        want.ground,
        want.triplet,
        want.open_singlet,
        want.double_singlet,
    ]) {
        assert!(close(*got, want), "{got} vs {want}");
    }
    // Spin-flip singles add the M_s = ±1 components of the triplet: the
    // triplet level appears three times.
    let flips = Options {
        pool: Pool {
            spin_conserving: false,
            ..Pool::default()
        },
        ..Options::default()
    };
    let wide = qse::run(&ctx, &system, &flips).unwrap();
    let triplets = wide
        .energies
        .iter()
        .filter(|e| close(**e, want.triplet))
        .count();
    assert_eq!(triplets, 3);
    assert!(close(wide.energies[0], want.ground));
}

/// Singles on the Hartree–Fock determinant: by Brillouin's theorem the
/// ground Ritz value is the Hartree–Fock energy, not the correlated one;
/// the singly excited levels are still exact (they have another symmetry);
/// and adding the doubles recovers the full-CI ground state.
#[test]
fn singles_on_hartree_fock_cannot_correlate_and_doubles_can() {
    let ctx = Ctx::new();
    let molecule = h2(&ctx);
    let reference = Statevector::basis(&ctx, 4, 0b0011).unwrap();
    let system = System::with_spectrum(&ctx, &molecule.hamiltonian, &reference).unwrap();
    let want = levels();
    let singles = qse::run(&ctx, &system, &Options::default()).unwrap();
    assert_eq!(singles.solved.kept, 3);
    assert!(close(singles.energies[0], want.hartree_fock));
    assert!(singles.energies[0] > want.ground + 1e-3);
    assert!(close(singles.energies[1], want.triplet));
    assert!(close(singles.energies[2], want.open_singlet));
    let doubles = Options {
        pool: Pool {
            doubles: true,
            ..Pool::default()
        },
        ..Options::default()
    };
    let out = qse::run(&ctx, &system, &doubles).unwrap();
    assert!(close(out.energies[0], want.ground));
    assert!(out.energies.iter().any(|e| close(*e, want.double_singlet)));
}

/// On a random three-orbital Hamiltonian and a random state of two α and
/// one β electron, the full spin-conserving pool spans the whole sector the
/// state lives in or less: every Ritz value lies within the exact spectrum,
/// the lowest is at or above the sector's ground energy, and the matrices
/// are the direct inner products `⟨O_i ψ|H|O_j ψ⟩`.
#[test]
fn matrix_elements_are_direct_inner_products() {
    let ctx = Ctx::new();
    let mut rng = SplitMix64::new(31);
    let (one, two) = random_integrals(&mut rng, 3);
    let h = jordan_wigner::hamiltonian(&one, &two).unwrap();
    let state = random_real_spin_sector_state(&mut rng, 6, 2, 1);
    let system = System::new(&h, &state).unwrap();
    let out = qse::run(&ctx, &system, &Options::default()).unwrap();
    let vectors: Vec<Vec<_>> = out
        .pool
        .iter()
        .map(|e| e.operator.apply(state.amplitudes()).unwrap())
        .collect();
    for (i, left) in vectors.iter().enumerate() {
        for (j, right) in vectors.iter().enumerate() {
            let s = eft_support::inner(left, right);
            let hij = eft_support::inner(left, &h.apply(right).unwrap());
            assert!((out.overlap.get(i, j) - s).abs() < 1e-11);
            assert!((out.hamiltonian.get(i, j) - hij).abs() < 1e-11);
        }
    }
    let reference = eft_support::ritz_values(&ctx, &h, &vectors);
    assert_eq!(out.energies.len(), reference.len());
    for (got, want) in out.energies.iter().zip(&reference) {
        assert!((got - want).abs() < 1e-8, "{got} vs {want}");
    }
    let (spectrum, _) = real_eigenpairs(&ctx, &h);
    assert!(out.energies[0] >= spectrum[0] - 1e-9);
    assert!(out.solution.classical.is_none());
}

/// Sampled matrix elements: with a threshold above the noise the ground
/// energy and the first two excitation levels lie within four first-order
/// bounds of the exact ones at three shot counts, and the bound halves when
/// the shots quadruple.
///
/// The bound is an upper bound on the first-order standard deviation, so
/// each of the nine comparisons is at least a four-sigma band (6e-5 under
/// the normal approximation); the seeds are fixed.
#[test]
fn sampled_elements_stay_within_the_first_order_bound() {
    let ctx = Ctx::new();
    let molecule = h2(&ctx);
    let system = System::with_spectrum(&ctx, &molecule.hamiltonian, &molecule.state).unwrap();
    let want = levels();
    let mut bounds = Vec::new();
    for (index, shots) in [250_000usize, 1_000_000, 4_000_000].into_iter().enumerate() {
        let estimator = pauli_estimation::Options {
            seed: Some(17 + index as u64),
            grouping: grouping::Options {
                commutation: Commutation::General,
            },
            ..pauli_estimation::Options::new(shots)
        };
        let options = Options {
            readout: Readout::Sampled(estimator),
            threshold: 0.05,
            ..Options::default()
        };
        let out = qse::run(&ctx, &system, &options).unwrap();
        assert_eq!(out.solved.kept, 3);
        let errors = out.sampling_errors.as_ref().unwrap();
        for (k, exact) in [want.ground, want.triplet, want.open_singlet]
            .into_iter()
            .enumerate()
        {
            let deviation = (out.energies[k] - exact).abs();
            assert!(errors[k] > 0.0 && errors[k] < 0.5, "bound {}", errors[k]);
            assert!(
                deviation < 4.0 * errors[k],
                "{shots}, state {k}: {deviation:e}"
            );
        }
        assert_eq!(out.solution.assurance, Assurance::Estimate);
        assert_eq!(out.solution.error, Some(errors[0]));
        assert_eq!(out.solution.cost.repetitions, shots as u64);
        assert!(out.solution.cost.circuits >= 1);
        // The two redundant directions carry noise-sized overlap
        // eigenvalues, far below the cut, and are the ones dropped.
        assert!(out.solved.dropped.iter().all(|v| v.abs() < 0.02));
        bounds.push(errors[0]);
        if index == 0 {
            let again = qse::run(&ctx, &system, &options).unwrap();
            assert_eq!(again.energies[0].to_bits(), out.energies[0].to_bits());
        }
    }
    for pair in bounds.windows(2) {
        let ratio = pair[0] / pair[1];
        assert!(
            ratio > 1.6 && ratio < 2.5,
            "a factor of two expected, got {ratio}"
        );
    }
}

#[test]
fn refusals_ceilings_cancellation_and_memory() {
    let ctx = Ctx::new();
    let molecule = h2(&ctx);
    let system = System::new(&molecule.hamiltonian, &molecule.state).unwrap();
    for threshold in [-0.1, 1.0, f64::NAN] {
        let options = Options {
            threshold,
            ..Options::default()
        };
        assert!(matches!(
            qse::run(&ctx, &system, &options),
            Err(QError::InvalidInput { .. })
        ));
    }
    // Eight spin orbitals with spin-conserving doubles pass 64 operators.
    let ring = ising_ring(8, 1.0, 0.5);
    let wide = System::new(&ring, &Statevector::zero(&ctx, 8).unwrap()).unwrap();
    let doubles = Options {
        pool: Pool {
            doubles: true,
            ..Pool::default()
        },
        ..Options::default()
    };
    assert!(matches!(
        qse::run(&ctx, &wide, &doubles),
        Err(QError::Unsupported { .. })
    ));
    // Seventeen spin orbitals are past the operator-product ceiling.
    let big = ising_ring(17, 1.0, 0.5);
    let big_system = System::new(&big, &Statevector::zero(&ctx, 17).unwrap()).unwrap();
    assert!(matches!(
        qse::run(&ctx, &big_system, &Options::default()),
        Err(QError::Unsupported { .. })
    ));
    let none = Options {
        readout: Readout::Sampled(pauli_estimation::Options::new(0)),
        ..Options::default()
    };
    assert!(qse::run(&ctx, &system, &none).is_err());
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert!(matches!(
        qse::run(&cancelled, &system, &Options::default()),
        Err(QError::Cancelled { .. })
    ));
    // Memory: the observables of a six-orbital pool do not fit 64 KiB.
    let mut rng = SplitMix64::new(2);
    let (one, two) = random_integrals(&mut rng, 3);
    let h = jordan_wigner::hamiltonian(&one, &two).unwrap();
    let state = random_real_spin_sector_state(&mut rng, 6, 1, 1);
    let six = System::new(&h, &state).unwrap();
    let tight = Ctx::new().with_memory_limit(1 << 16);
    assert!(matches!(
        qse::run(&tight, &six, &Options::default()),
        Err(QError::MemoryExceeded { .. })
    ));
}
