//! The native DMRG against exact diagonalisation done another way.
//!
//! The reference for every energy and every wave function here is the dense
//! Jordan–Wigner matrix of `qemicore_ops` restricted to the particle sector,
//! or a closed form. The six-site Hubbard chain, too large for that matrix
//! in a debug build, uses the crate's determinant-space solver, which
//! `tests/exact.rs` validates against the same dense matrix on smaller
//! systems and which shares no code with the DMRG.

mod support;

use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_stateprep::dmrg::{self, Options};
use qemicore_stateprep::{Expansion, exact};

use support::{
    hubbard_sites, hydrogen_chain, hydrogen_square, random_system, reference_ground_state,
};

fn full_bond() -> Options {
    Options {
        max_bond: 256,
        ..Options::default()
    }
}

/// The overlap of an expansion with a reference vector over all basis states.
fn overlap_with(expansion: &Expansion, reference: &[f64]) -> f64 {
    expansion
        .determinants()
        .iter()
        .zip(expansion.coefficients())
        .fold(0.0, |acc, (&bits, c)| {
            acc + c * reference[usize::try_from(bits).unwrap()]
        })
}

/// Minimal-basis H2 at R = 1.4 bohr. Szabo and Ostlund, *Modern Quantum
/// Chemistry* (Dover, 1996), work this model through: the STO-3G
/// Hartree–Fock energy is −1.1167 and the full CI correlation energy −0.0206
/// hartree, a total of −1.1373. The integrals here are the closed forms for
/// s Gaussians, so this also checks the test's own Hamiltonian.
#[test]
fn h2_matches_the_exact_energy_and_the_tabulated_one() {
    let ctx = Ctx::new();
    let system = hydrogen_chain(2, 1.4);
    let (reference, _) = reference_ground_state(&system);
    assert!(
        (reference + 1.1373).abs() < 1e-4,
        "full CI energy {reference}"
    );
    let found = dmrg::run(&ctx, &system, &full_bond()).unwrap();
    assert!(found.converged);
    assert!(
        (found.energy - reference).abs() < 1e-9,
        "{} vs {reference}",
        found.energy
    );
    assert!((found.energy - found.active_energy - system.core_energy).abs() < 1e-14);
}

#[test]
fn h4_chain_and_square_match_exact_diagonalisation() {
    let ctx = Ctx::new();
    for system in [hydrogen_chain(4, 1.8), hydrogen_square(2.4)] {
        let (reference, vector) = reference_ground_state(&system);
        let found = dmrg::run(&ctx, &system, &full_bond()).unwrap();
        assert!(found.converged);
        assert!(
            (found.energy - reference).abs() < 1e-9,
            "{} vs {reference}",
            found.energy
        );
        assert!(
            found
                .sweeps
                .iter()
                .all(|s| s.total_discarded_weight < 1e-20)
        );
        // The state, not only its energy: every amplitude against the exact
        // vector, up to the one overall sign an eigenvector leaves free.
        let expansion = found.mps.expansion(&ctx).unwrap();
        assert!((expansion.norm_squared() - 1.0).abs() < 1e-10);
        assert!(expansion.in_sector(2, 2));
        let overlap = overlap_with(&expansion, &vector);
        assert!((overlap.abs() - 1.0).abs() < 1e-8, "overlap {overlap}");
    }
}

/// Two sites at half filling: `E = (U − √(U² + 16t²))/2`.
#[test]
fn the_hubbard_dimer_has_its_closed_form_energy() {
    let ctx = Ctx::new();
    for (t, u) in [(1.0, 0.0), (1.0, 4.0), (0.7, 9.5)] {
        let system = hubbard_sites(2, t, u, 1, 1);
        let found = dmrg::run(&ctx, &system, &Options::default()).unwrap();
        let closed = 0.5 * (u - (u * u + 16.0 * t * t).sqrt());
        assert!(
            (found.energy - closed).abs() < 1e-11,
            "{} vs {closed}",
            found.energy
        );
    }
}

#[test]
fn hubbard_chains_match_exact_diagonalisation() {
    let ctx = Ctx::new();
    let four = hubbard_sites(4, 1.0, 4.0, 2, 2);
    let (reference, _) = reference_ground_state(&four);
    let found = dmrg::run(&ctx, &four, &full_bond()).unwrap();
    assert!(
        (found.energy - reference).abs() < 1e-9,
        "{} vs {reference}",
        found.energy
    );

    // Away from half filling and with unequal spins.
    let doped = hubbard_sites(4, 1.0, 6.0, 2, 1);
    let (reference, _) = reference_ground_state(&doped);
    let found = dmrg::run(&ctx, &doped, &full_bond()).unwrap();
    assert!(
        (found.energy - reference).abs() < 1e-9,
        "{} vs {reference}",
        found.energy
    );

    let six = hubbard_sites(6, 1.0, 4.0, 3, 3);
    let reference = exact::lowest(&ctx, &six, 1).unwrap().energies[0];
    let found = dmrg::run(&ctx, &six, &full_bond()).unwrap();
    assert!(
        (found.energy - reference).abs() < 1e-9,
        "{} vs {reference}",
        found.energy
    );
}

#[test]
fn random_symmetric_integrals_match_exact_diagonalisation() {
    let ctx = Ctx::new();
    for (n, alpha, beta, seed) in [(3, 2, 1, 5), (4, 2, 2, 6), (5, 3, 2, 7)] {
        let system = random_system(n, alpha, beta, seed);
        let (reference, vector) = reference_ground_state(&system);
        let found = dmrg::run(&ctx, &system, &full_bond()).unwrap();
        assert!(
            (found.energy - reference).abs() < 1e-9,
            "n={n}: {} vs {reference}",
            found.energy
        );
        let overlap = overlap_with(&found.mps.expansion(&ctx).unwrap(), &vector);
        assert!(
            (overlap.abs() - 1.0).abs() < 1e-8,
            "n={n}: overlap {overlap}"
        );
    }
}

/// Eight sites, a sector of 4900 determinants. The energy approaches the
/// exact one from above, and the operator of the nearest-neighbour chain has
/// the bond dimension six it is known to need: the identity on either side
/// and the four hopping operators in flight.
#[test]
fn an_eight_site_chain_approaches_the_exact_energy_from_above() {
    let ctx = Ctx::new();
    let system = hubbard_sites(8, 1.0, 4.0, 4, 4);
    let reference = exact::lowest(&ctx, &system, 1).unwrap().energies[0];
    let found = dmrg::run(&ctx, &system, &Options::default()).unwrap();
    assert!(found.converged);
    assert_eq!(found.operator_bond, 6);
    assert!(
        found.energy >= reference - 1e-10,
        "{} vs {reference}",
        found.energy
    );
    assert!(
        found.energy - reference < 1e-6,
        "{} vs {reference}",
        found.energy
    );
    assert!(found.sweeps.last().unwrap().discarded_weight < 1e-6);
}

/// A truncated run is an upper bound, improves with the bond dimension, and
/// reports what it discarded.
#[test]
fn truncated_runs_are_variational_and_improve_with_the_bond() {
    let ctx = Ctx::new();
    let system = hubbard_sites(6, 1.0, 4.0, 3, 3);
    let reference = exact::lowest(&ctx, &system, 1).unwrap().energies[0];
    let mut previous = f64::INFINITY;
    let mut errors = Vec::new();
    for bond in [2, 4, 8, 16, 32] {
        let options = Options {
            max_bond: bond,
            ..Options::default()
        };
        let found = dmrg::run(&ctx, &system, &options).unwrap();
        assert!(found.mps.max_bond() <= bond);
        assert!(
            found.energy >= reference - 1e-10,
            "bond {bond}: {}",
            found.energy
        );
        assert!(
            found.energy <= previous + 1e-10,
            "bond {bond} is worse than a smaller one"
        );
        let last = found.sweeps.last().unwrap();
        assert!(last.max_bond <= bond);
        if bond <= 8 {
            assert!(
                last.discarded_weight > 1e-8,
                "bond {bond} discarded nothing"
            );
            assert!(last.total_discarded_weight >= last.discarded_weight);
        }
        // The energy reported is that of the state returned.
        let expansion = found.mps.expansion(&ctx).unwrap();
        assert!((expansion.norm_squared() - 1.0).abs() < 1e-10);
        previous = found.energy;
        errors.push(found.energy - reference);
    }
    assert!(
        errors[0] > 1e-3,
        "bond 2 is not expected to be exact: {errors:?}"
    );
    assert!(errors[4] < 1e-4, "{errors:?}");
}

/// The exact energy does not depend on the order of the orbitals along the
/// chain; a truncated one does. And the determinant expansion of a reordered
/// state comes back in the caller's orbital labels with the fermionic sign.
#[test]
fn the_ordering_changes_a_truncated_energy_and_not_the_exact_one() {
    let ctx = Ctx::new();
    let system = hubbard_sites(6, 1.0, 4.0, 3, 3);
    let scrambled = vec![0, 3, 1, 4, 2, 5];
    let exact_natural = dmrg::run(&ctx, &system, &full_bond()).unwrap();
    let exact_scrambled = dmrg::run(
        &ctx,
        &system,
        &Options {
            ordering: Some(scrambled.clone()),
            ..full_bond()
        },
    )
    .unwrap();
    assert!((exact_natural.energy - exact_scrambled.energy).abs() < 1e-9);
    assert_eq!(exact_scrambled.mps.ordering(), scrambled.as_slice());

    let a = exact_natural.mps.expansion(&ctx).unwrap();
    let b = exact_scrambled.mps.expansion(&ctx).unwrap();
    assert!((a.inner(&b).unwrap().abs() - 1.0).abs() < 1e-7);

    let cap = |ordering: Option<Vec<usize>>| Options {
        max_bond: 8,
        ordering,
        ..Options::default()
    };
    let natural = dmrg::run(&ctx, &system, &cap(None)).unwrap();
    let shuffled = dmrg::run(&ctx, &system, &cap(Some(scrambled))).unwrap();
    assert!(
        shuffled.energy - natural.energy > 1e-4,
        "{} vs {}",
        shuffled.energy,
        natural.energy
    );
}

/// Two things a truncated run does that a reader should not have to find
/// out. A cut never splits a degenerate group of singular values, so the
/// bond can end below the cap; and a bond too small for the charge sectors
/// the state needs can settle on a state orthogonal to the ground state —
/// with a true, and therefore visibly poor, variational energy.
#[test]
fn truncation_keeps_multiplets_whole_and_a_starved_bond_shows_in_the_energy() {
    let ctx = Ctx::new();
    let system = support::hubbard_molecular(4, 1.0, 8.0);
    let (reference, vector) = reference_ground_state(&system);
    let capped = |bond: usize| Options {
        max_bond: bond,
        ..Options::default()
    };
    let ten = dmrg::run(&ctx, &system, &capped(10)).unwrap();
    assert!(ten.converged);
    assert_eq!(
        ten.mps.max_bond(),
        8,
        "the ninth and tenth states are a split pair"
    );
    assert!(ten.energy > reference && ten.energy < reference + 0.05);

    let three = dmrg::run(&ctx, &system, &capped(3)).unwrap();
    let overlap = overlap_with(&three.mps.expansion(&ctx).unwrap(), &vector);
    assert!(overlap.abs() < 1e-6, "overlap {overlap}");
    assert!(
        three.energy > reference + 0.5,
        "{} vs {reference}",
        three.energy
    );
    assert!(
        three.converged,
        "converged means the energy stopped changing"
    );
}

#[test]
fn a_run_is_a_function_of_its_seed_and_inputs() {
    let ctx = Ctx::new();
    let system = hubbard_sites(4, 1.0, 3.0, 2, 2);
    let options = Options {
        max_bond: 6,
        seed: Some(17),
        ..Options::default()
    };
    let first = dmrg::run(&ctx, &system, &options).unwrap();
    let second = dmrg::run(&ctx, &system, &options).unwrap();
    assert_eq!(first, second);
}

/// One, two and eight threads give bitwise the same result.
#[test]
fn the_thread_count_does_not_change_a_bit() {
    let system = random_system(4, 2, 2, 9);
    let options = Options {
        max_bond: 10,
        ..Options::default()
    };
    let run = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| dmrg::run(&Ctx::new(), &system, &options).unwrap())
    };
    let one = run(1);
    for threads in [2, 8] {
        let other = run(threads);
        assert_eq!(
            one.energy.to_bits(),
            other.energy.to_bits(),
            "{threads} threads"
        );
        assert_eq!(one, other, "{threads} threads");
    }
}

#[test]
fn malformed_requests_are_refused() {
    let ctx = Ctx::new();
    let good = hubbard_sites(3, 1.0, 2.0, 2, 1);
    let options = Options::default();

    let mut asymmetric = good.clone();
    asymmetric.one_body.set(0, 1, 0.3);
    assert!(matches!(
        dmrg::run(&ctx, &asymmetric, &options),
        Err(QError::InvalidInput { .. })
    ));

    let mut broken = good.clone();
    broken.two_body[1] = 0.2;
    assert!(matches!(
        dmrg::run(&ctx, &broken, &options),
        Err(QError::InvalidInput { .. })
    ));

    let mut overfull = good.clone();
    overfull.alpha = 4;
    assert!(dmrg::run(&ctx, &overfull, &options).is_err());

    let mut nan = good.clone();
    nan.core_energy = f64::NAN;
    assert!(dmrg::run(&ctx, &nan, &options).is_err());

    for bad in [
        Options {
            max_bond: 0,
            ..Options::default()
        },
        Options {
            max_bond: dmrg::MAX_BOND + 1,
            ..Options::default()
        },
        Options {
            cutoff: 1.0,
            ..Options::default()
        },
        Options {
            max_sweeps: 0,
            ..Options::default()
        },
        Options {
            energy_tolerance: 0.0,
            ..Options::default()
        },
        Options {
            ordering: Some(vec![0, 0, 1]),
            ..Options::default()
        },
    ] {
        assert!(
            matches!(
                dmrg::run(&ctx, &good, &bad),
                Err(QError::InvalidInput { .. })
            ),
            "{bad:?}"
        );
    }

    // One orbital and thirteen are outside what the method serves.
    let single = hubbard_sites(2, 1.0, 1.0, 1, 0).reordered(&[0, 1]).unwrap();
    assert!(dmrg::run(&ctx, &single, &options).is_ok());
    let one = support::random_system(1, 1, 0, 3);
    assert!(matches!(
        dmrg::run(&ctx, &one, &options),
        Err(QError::Unsupported { .. })
    ));
    let mut wide = hubbard_sites(dmrg::MAX_ORBITALS + 1, 1.0, 1.0, 1, 1);
    wide.core_energy = 0.0;
    assert!(matches!(
        dmrg::run(&ctx, &wide, &options),
        Err(QError::Unsupported { .. })
    ));
}

#[test]
fn cancellation_and_the_memory_budget_are_honoured() {
    let system = hubbard_sites(4, 1.0, 2.0, 2, 2);
    let ctx = Ctx::new();
    ctx.cancel_token().cancel();
    assert!(matches!(
        dmrg::run(&ctx, &system, &Options::default()),
        Err(QError::Cancelled { .. })
    ));

    let starved = Ctx::new().with_memory_limit(1 << 20);
    assert!(matches!(
        dmrg::run(&starved, &system, &Options::default()),
        Err(QError::MemoryExceeded { .. })
    ));
    assert_eq!(starved.memory().used(), 0, "a refused run holds no memory");

    let roomy = Ctx::new().with_memory_limit(1 << 34);
    dmrg::run(&roomy, &system, &Options::default()).unwrap();
    assert_eq!(
        roomy.memory().used(),
        0,
        "a finished run releases its memory"
    );
}

/// A sweep that is not allowed to finish says so, and its energy is still
/// the energy of the state it returns: an upper bound.
#[test]
fn an_unconverged_run_is_reported_as_one() {
    let ctx = Ctx::new();
    let system = hubbard_sites(6, 1.0, 4.0, 3, 3);
    let reference = exact::lowest(&ctx, &system, 1).unwrap().energies[0];
    let options = Options {
        max_bond: 4,
        max_sweeps: 1,
        ..Options::default()
    };
    let found = dmrg::run(&ctx, &system, &options).unwrap();
    assert!(!found.converged);
    assert_eq!(found.sweeps.len(), 1);
    assert!(found.energy >= reference);
}
