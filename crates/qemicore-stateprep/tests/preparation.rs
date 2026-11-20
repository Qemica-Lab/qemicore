//! Every preparation circuit, run on the statevector simulator.
//!
//! A circuit passes when the full register — system and ancillas — holds the
//! target amplitudes on the basis states whose ancilla bits are zero and
//! nothing anywhere else, to 1e-10, signs and global phase included. For the
//! full CI states of H2 and H4 the energy of the prepared register is then
//! evaluated as the expectation value of the Jordan–Wigner Hamiltonian of
//! `qemicore_ops` and must be the exact ground energy.

mod support;

use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_ops::PauliSum;
use qemicore_qir::circuit::Circuit;
use qemicore_qir::multi_control;
use qemicore_sim::statevector::{self, Options as SimOptions, Statevector};
use qemicore_stateprep::dmrg::{self, Options as DmrgOptions};
use qemicore_stateprep::mps::SiteTensor;
use qemicore_stateprep::{Expansion, Mps, System, mps_prep, sum_of_slaters};

use support::{hydrogen_chain, hydrogen_square, pauli_hamiltonian, reference_ground_state};

fn simulate(circuit: &Circuit) -> Statevector {
    statevector::run(&Ctx::new(), circuit, &SimOptions::default())
        .unwrap()
        .state
}

/// The register holds `target(bits)` on `|bits⟩|0…0⟩` and nothing elsewhere.
fn assert_prepared(state: &Statevector, system_qubits: usize, target: impl Fn(u64) -> f64) {
    let mask = (1_usize << system_qubits) - 1;
    for (index, amplitude) in state.amplitudes().iter().enumerate() {
        let expected = if index & !mask == 0 {
            target(index as u64)
        } else {
            0.0
        };
        assert!(
            (amplitude.re - expected).abs() < 1e-10 && amplitude.im.abs() < 1e-10,
            "basis state {index:#b}: {amplitude:?} vs {expected}"
        );
    }
}

/// `⟨H⟩` of the system register of a wider state.
fn energy(state: &Statevector, hamiltonian: &PauliSum) -> f64 {
    let mut wide = PauliSum::new(state.qubits()).unwrap();
    for (string, coefficient) in hamiltonian.terms() {
        wide.add(*string, *coefficient);
    }
    state.expectation_sum(&Ctx::new(), &wide).unwrap().re
}

/// A fixed pseudo-random normalised expansion of `count` determinants.
fn random_expansion(orbitals: usize, count: usize, seed: u64) -> Expansion {
    let mut state = seed;
    let mut next = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        state >> 11
    };
    let mut terms: Vec<(u64, f64)> = Vec::new();
    while terms.len() < count {
        let bits = next() % (1 << (2 * orbitals));
        if terms.iter().all(|t| t.0 != bits) {
            terms.push((bits, (next() as f64) / ((1_u64 << 53) as f64) - 0.5));
        }
    }
    Expansion::new(orbitals, terms)
        .unwrap()
        .truncated(count)
        .unwrap()
        .expansion
}

/// The exact ground state of a system as a normalised expansion, with the
/// determinants that vanish by symmetry dropped and that weight checked to
/// be nothing.
fn full_ci(system: &System) -> (f64, Expansion) {
    let (reference, vector) = reference_ground_state(system);
    let terms: Vec<(u64, f64)> = vector
        .iter()
        .enumerate()
        .filter(|(_, v)| v.abs() > 1e-12)
        .map(|(bits, &v)| (bits as u64, v))
        .collect();
    let cut = Expansion::new(system.orbitals(), terms)
        .unwrap()
        .truncated(usize::MAX)
        .unwrap();
    assert!((cut.source_norm_squared - 1.0).abs() < 1e-12);
    (reference, cut.expansion)
}

#[test]
fn a_single_determinant_is_its_x_gates() {
    let ctx = Ctx::new();
    let hf = Expansion::hartree_fock(3, 2, 1).unwrap();
    let prepared = sum_of_slaters::run(&ctx, &hf).unwrap();
    assert_eq!(prepared.circuit.qubits(), 6);
    assert_eq!(prepared.counts.total, 3);
    assert_eq!(prepared.counts.one_qubit, 3);
    assert!(prepared.registers.index.is_empty() && prepared.registers.flag.is_none());
    assert_prepared(&simulate(&prepared.circuit), 6, |bits| hf.coefficient(bits));

    // A coefficient of −1 is the global phase, not dropped.
    let negative = Expansion::new(2, vec![(0b0110, -1.0)]).unwrap();
    let prepared = sum_of_slaters::run(&ctx, &negative).unwrap();
    assert_prepared(&simulate(&prepared.circuit), 4, |bits| {
        negative.coefficient(bits)
    });
}

#[test]
fn sums_of_slaters_are_prepared_with_signs_and_clean_ancillas() {
    let ctx = Ctx::new();
    let mut cases = vec![
        Expansion::new(2, vec![(0b0011, 0.6), (0b1100, -0.8)]).unwrap(),
        // A vacuum among the determinants, which must be written last.
        Expansion::new(1, vec![(0b00, 0.6), (0b11, -0.8)]).unwrap(),
        Expansion::new(
            2,
            vec![(0b0000, -0.5), (0b0011, 0.5), (0b0101, 0.5), (0b1111, -0.5)],
        )
        .unwrap(),
    ];
    for (orbitals, count, seed) in [(2, 3, 1), (3, 5, 2), (3, 8, 3), (3, 13, 4), (4, 9, 5)] {
        cases.push(random_expansion(orbitals, count, seed));
    }
    for expansion in &cases {
        let prepared = sum_of_slaters::run(&ctx, expansion).unwrap();
        let system = 2 * expansion.orbitals();
        assert_eq!(prepared.registers.system, 0..system);
        let state = simulate(&prepared.circuit);
        assert_prepared(&state, system, |bits| expansion.coefficient(bits));

        // The counts are the closed forms of the construction.
        let count = expansion.len();
        let index_bits = prepared.registers.index.len();
        assert_eq!(1 << index_bits, count.next_power_of_two());
        assert_eq!(prepared.counts.rotations, (1 << index_bits) - 1);
        let controls = prepared.discriminating_qubits.len();
        let per_determinant = |c: usize| {
            usize::from(c == 2)
                + usize::try_from(multi_control::toffolis(c)).unwrap() * usize::from(c > 2)
        };
        assert_eq!(
            prepared.counts.toffoli,
            count * (per_determinant(index_bits) + per_determinant(controls)),
        );
        assert_eq!(
            prepared.registers.scratch.len(),
            multi_control::scratch(index_bits.max(controls))
        );
        assert_eq!(prepared.order.len(), count);
    }
}

/// Full CI states of H2 and H4 through the sum of Slaters: the prepared
/// register has the exact energy.
#[test]
fn full_ci_states_prepared_as_sums_of_slaters_have_the_exact_energy() {
    let ctx = Ctx::new();
    for system in [
        hydrogen_chain(2, 1.4),
        hydrogen_chain(4, 1.8),
        hydrogen_square(2.4),
    ] {
        let (reference, expansion) = full_ci(&system);
        let prepared = sum_of_slaters::run(&ctx, &expansion).unwrap();
        let state = simulate(&prepared.circuit);
        assert_prepared(&state, 2 * system.orbitals(), |bits| {
            expansion.coefficient(bits)
        });
        let found = energy(&state, &pauli_hamiltonian(&system)) + system.core_energy;
        assert!((found - reference).abs() < 1e-9, "{found} vs {reference}");
    }
}

#[test]
fn matrix_product_states_are_prepared_with_a_clean_bond_register() {
    let ctx = Ctx::new();
    // A product state, a bond of two, and generic states of three orbitals
    // at full and at capped bond dimension.
    let mut cases = vec![
        (Expansion::hartree_fock(3, 2, 1).unwrap(), 4),
        (
            Expansion::new(2, vec![(0b0011, 0.6), (0b1100, -0.8)]).unwrap(),
            4,
        ),
        (random_expansion(3, 12, 11), 64),
        (random_expansion(3, 40, 12), 64),
        (random_expansion(3, 40, 12), 3),
        (random_expansion(4, 30, 13), 5),
    ];
    // A state whose leading amplitude is negative, so the first isometry
    // starts from a vector pointing away from its basis state.
    cases.push((
        Expansion::new(2, vec![(0b0000, -0.9), (0b1111, 0.435_889_894_354_067_4)]).unwrap(),
        4,
    ));
    for (expansion, bond) in &cases {
        let mps = Mps::from_expansion(&ctx, expansion, *bond).unwrap().mps;
        let prepared = mps_prep::run(&ctx, &mps).unwrap();
        let system = 2 * expansion.orbitals();
        assert_eq!(prepared.registers.system, 0..system);
        assert!(prepared.bond_dimensions.iter().all(|d| d <= bond));
        let state = simulate(&prepared.circuit);
        assert_prepared(&state, system, |bits| mps.amplitude(bits).unwrap());
        // Rotations: one tree per site with a trivial left bond, two per
        // reflection otherwise.
        let mut rotations = 0;
        let dims = &prepared.bond_dimensions;
        for k in 0..expansion.orbitals() {
            let width = dims[k]
                .max(dims[k + 1])
                .next_power_of_two()
                .trailing_zeros()
                + 2;
            if dims[k] == 1 {
                rotations += (1 << width) - 1;
            }
        }
        assert!(prepared.counts.rotations >= rotations);
        if prepared.reflections == 0 {
            assert_eq!(prepared.counts.rotations, rotations);
        }
    }
}

/// Full CI states of H2 and H4 through a matrix-product state — from the
/// native DMRG and from a direct compression of the exact vector — prepared
/// and measured: the exact energy.
#[test]
fn full_ci_states_prepared_as_matrix_product_states_have_the_exact_energy() {
    let ctx = Ctx::new();
    for system in [hydrogen_chain(2, 1.4), hydrogen_chain(4, 1.8)] {
        let (reference, expansion) = full_ci(&system);
        let compressed = Mps::from_expansion(&ctx, &expansion, 64).unwrap();
        assert!(compressed.discarded_weight < 1e-20);
        let from_dmrg = dmrg::run(
            &ctx,
            &system,
            &DmrgOptions {
                max_bond: 64,
                ..DmrgOptions::default()
            },
        )
        .unwrap()
        .mps;
        for mps in [compressed.mps, from_dmrg] {
            let prepared = mps_prep::run(&ctx, &mps).unwrap();
            let state = simulate(&prepared.circuit);
            assert_prepared(&state, 2 * system.orbitals(), |bits| {
                mps.amplitude(bits).unwrap()
            });
            let found = energy(&state, &pauli_hamiltonian(&system)) + system.core_energy;
            assert!((found - reference).abs() < 1e-9, "{found} vs {reference}");
        }
    }
}

/// A state from a DMRG run in a permuted orbital order is prepared on the
/// register of that order: the amplitudes are those of the site-order state,
/// which the same tensors with the identity ordering describe.
#[test]
fn a_reordered_state_is_prepared_in_its_site_order() {
    let ctx = Ctx::new();
    let system = hydrogen_chain(3, 1.8);
    let options = DmrgOptions {
        ordering: Some(vec![2, 0, 1]),
        ..DmrgOptions::default()
    };
    let mps = dmrg::run(&ctx, &system, &options).unwrap().mps;
    let prepared = mps_prep::run(&ctx, &mps).unwrap();
    assert_eq!(prepared.ordering, vec![2, 0, 1]);
    let in_site_order = Mps::new(mps.sites().to_vec(), None).unwrap();
    let state = simulate(&prepared.circuit);
    assert_prepared(&state, 6, |bits| in_site_order.amplitude(bits).unwrap());
    // And its energy is exact for the Hamiltonian mapped in the same order.
    let reordered = system.reordered(&[2, 0, 1]).unwrap();
    let (reference, _) = reference_ground_state(&system);
    let found = energy(&state, &pauli_hamiltonian(&reordered)) + system.core_energy;
    assert!((found - reference).abs() < 1e-8, "{found} vs {reference}");
}

#[test]
fn refusals_ceilings_cancellation_and_memory() {
    let ctx = Ctx::new();
    // Not normalised.
    let site = SiteTensor::new(1, 1, vec![0.0, 2.0, 0.0, 0.0]).unwrap();
    let doubled = Mps::new(vec![site.clone(), site], None).unwrap();
    assert!(matches!(
        mps_prep::run(&ctx, &doubled),
        Err(QError::InvalidInput { .. })
    ));
    // A bond past the ceiling. Eight sites with generic tensors and a middle
    // bond of 80 have rank 80 there, which no gauge change removes.
    let dims = [1, 4, 16, 64, 80, 64, 16, 4, 1];
    let mut seed = 77_u64;
    let sites = (0..8)
        .map(|k| {
            let data = (0..4 * dims[k] * dims[k + 1])
                .map(|_| {
                    seed = seed
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1_442_695_040_888_963_407);
                    ((seed >> 11) as f64) / ((1_u64 << 53) as f64) - 0.5
                })
                .collect();
            SiteTensor::new(dims[k], dims[k + 1], data).unwrap()
        })
        .collect();
    let generic = Mps::new(sites, None).unwrap();
    let (canonical, _) = generic.right_canonical(&ctx).unwrap();
    assert_eq!(canonical.max_bond(), 80);
    assert!((canonical.norm_squared() - 1.0).abs() < 1e-12);
    assert!(matches!(
        mps_prep::run(&ctx, &canonical),
        Err(QError::Unsupported { .. })
    ));
    let mps = Mps::from_expansion(&ctx, &random_expansion(4, 250, 21), 256)
        .unwrap()
        .mps;
    assert!(mps.max_bond() <= 16);
    assert!(mps_prep::run(&ctx, &mps).is_ok());

    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    let small = random_expansion(2, 4, 22);
    assert!(matches!(
        sum_of_slaters::run(&cancelled, &small),
        Err(QError::Cancelled { .. })
    ));
    let packed = Mps::from_expansion(&ctx, &small, 4).unwrap().mps;
    assert!(matches!(
        mps_prep::run(&cancelled, &packed),
        Err(QError::Cancelled { .. })
    ));

    // A circuit that does not fit the budget is refused before it is built.
    let starved = Ctx::new().with_memory_limit(1 << 10);
    assert!(matches!(
        sum_of_slaters::run(&starved, &random_expansion(4, 60, 23)),
        Err(QError::MemoryExceeded { .. })
    ));
    assert!(matches!(
        mps_prep::run(&starved, &mps),
        Err(QError::MemoryExceeded { .. })
    ));
}
