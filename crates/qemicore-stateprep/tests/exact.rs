//! The determinant-space reference against the dense Jordan–Wigner matrix of
//! `qemicore_ops` and against closed forms.

mod support;

use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_stateprep::exact;
use support::{hubbard_sites, hydrogen_chain, pauli_hamiltonian, random_system, sector_spectrum};

#[test]
fn the_action_on_a_determinant_is_a_column_of_the_dense_matrix() {
    let system = random_system(3, 2, 1, 21);
    let dense = pauli_hamiltonian(&system).to_matrix().unwrap();
    // Every basis state of the six qubits, not only the sector's.
    for bits in 0..64_u64 {
        let column = exact::apply_to_determinant(&system, bits);
        let mut found = vec![0.0; 64];
        for (target, value) in column {
            found[usize::try_from(target).unwrap()] = value;
        }
        for (row, value) in found.iter().enumerate() {
            let expected = dense.get(row, usize::try_from(bits).unwrap());
            assert!((value - expected).abs() < 1e-13, "<{row:b}|H|{bits:b}>");
        }
    }
}

#[test]
fn the_two_lowest_levels_match_the_dense_spectrum() {
    let ctx = Ctx::new();
    for system in [
        hydrogen_chain(4, 1.8),
        random_system(4, 2, 1, 22),
        random_system(5, 3, 2, 23),
        hubbard_sites(4, 1.0, 5.0, 2, 2),
    ] {
        let spectrum = sector_spectrum(&system);
        let found = exact::lowest(&ctx, &system, 2).unwrap();
        assert!((found.energies[0] - spectrum[0]).abs() < 1e-10);
        assert!((found.energies[1] - spectrum[1]).abs() < 1e-10);
        assert!(
            found.residuals.iter().all(|r| *r < 1e-9),
            "{:?}",
            found.residuals
        );
        for vector in &found.vectors {
            let norm = vector.iter().fold(0.0, |acc, v| acc + v * v);
            assert!((norm - 1.0).abs() < 1e-12);
        }
    }
}

/// The iterative path, taken above 256 determinants, on the six-site open
/// chain. Without interaction the levels are sums of the orbital energies
/// `−2t cos(kπ/7)`: the ground state fills k = 1, 2, 3 twice and the first
/// excited level of the sector moves one electron from k = 3 to k = 4.
#[test]
fn the_iterative_path_reproduces_the_free_chain_and_a_dense_reference() {
    let ctx = Ctx::new();
    let orbital = |k: usize| -2.0 * (std::f64::consts::PI * k as f64 / 7.0).cos();
    let free = hubbard_sites(6, 1.0, 0.0, 3, 3);
    assert!(exact::sector_dimension(6, 3, 3) > exact::DENSE_DIMENSION as u128);
    let found = exact::lowest(&ctx, &free, 3).unwrap();
    let ground = 2.0 * (orbital(1) + orbital(2) + orbital(3));
    assert!(
        (found.energies[0] - ground).abs() < 1e-9,
        "{}",
        found.energies[0]
    );
    // The first excited level is twofold in this sector: either spin moves.
    let excited = ground - orbital(3) + orbital(4);
    assert!(
        (found.energies[1] - excited).abs() < 1e-9,
        "{}",
        found.energies[1]
    );
    assert!(
        (found.energies[2] - excited).abs() < 1e-9,
        "{}",
        found.energies[2]
    );

    // With interaction, against the dense matrix on twelve qubits.
    let interacting = hubbard_sites(6, 1.0, 4.0, 3, 3);
    let spectrum = sector_spectrum(&interacting);
    let found = exact::lowest(&ctx, &interacting, 2).unwrap();
    assert!((found.energies[0] - spectrum[0]).abs() < 1e-9);
    assert!((found.energies[1] - spectrum[1]).abs() < 1e-9);
    assert!(found.residuals.iter().all(|r| *r < 1e-8));
}

#[test]
fn the_thread_count_does_not_change_a_bit() {
    let system = hubbard_sites(6, 1.0, 3.0, 3, 3);
    let run = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| exact::lowest(&Ctx::new(), &system, 2).unwrap())
    };
    let one = run(1);
    for threads in [2, 8] {
        let other = run(threads);
        assert_eq!(one.energies[0].to_bits(), other.energies[0].to_bits());
        assert_eq!(one.energies[1].to_bits(), other.energies[1].to_bits());
        assert_eq!(one.vectors, other.vectors, "{threads} threads");
    }
}

#[test]
fn ceilings_refusals_cancellation_and_memory() {
    let ctx = Ctx::new();
    let system = hubbard_sites(4, 1.0, 2.0, 2, 2);
    assert!(matches!(
        exact::lowest(&ctx, &system, 0),
        Err(QError::InvalidInput { .. })
    ));
    // Ten orbitals at half filling: 63504 determinants, past the ceiling.
    let wide = hubbard_sites(10, 1.0, 2.0, 5, 5);
    assert!(matches!(
        exact::lowest(&ctx, &wide, 1),
        Err(QError::Unsupported { .. })
    ));
    assert!(exact::sector_dimension(10, 5, 5) > exact::MAX_DETERMINANTS as u128);

    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert!(matches!(
        exact::lowest(&cancelled, &system, 1),
        Err(QError::Cancelled { .. })
    ));

    let eight = hubbard_sites(8, 1.0, 2.0, 4, 4);
    let starved = Ctx::new().with_memory_limit(1 << 20);
    assert!(matches!(
        exact::lowest(&starved, &eight, 1),
        Err(QError::MemoryExceeded { .. })
    ));
    assert_eq!(starved.memory().used(), 0);
}
