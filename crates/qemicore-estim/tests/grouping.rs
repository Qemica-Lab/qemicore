//! Grouping and the Clifford machinery under it, against the statevector
//! simulator and against pairwise commutation checked string by string.
//!
//! Nothing here trusts `qemicore_estim::clifford` to check itself: a group's
//! circuit `U` is run on every computational basis state through
//! `qemicore_sim`, and `U P U†|b⟩` must be the stored sign and character
//! times `|b⟩`.

mod support;

use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_estim::clifford;
use qemicore_estim::grouping::{
    self, Commutation, Group, MAX_GENERAL_TERMS, MAX_TERMS, Options, Output,
};
use qemicore_estim::measure::character;
use qemicore_estim::rdm::{ObservableSet, Request};
use qemicore_ops::{Complex, Pauli, PauliString, PauliSum};
use qemicore_qir::circuit::{Circuit, Gate};
use qemicore_sim::rng::SplitMix64;
use qemicore_sim::statevector::{self, Statevector};
use support::{h2, random_state};

fn apply_string(qubits: usize, string: PauliString, state: &[Complex]) -> Vec<Complex> {
    let mut sum = PauliSum::new(qubits).unwrap();
    sum.add(string, Complex::ONE);
    sum.apply(state).unwrap()
}

fn evolve(ctx: &Ctx, circuit: &Circuit, amplitudes: Vec<Complex>) -> Vec<Complex> {
    let state = Statevector::from_amplitudes(circuit.qubits(), amplitudes).unwrap();
    statevector::evolve(ctx, state, circuit, &statevector::Options::default())
        .unwrap()
        .state
        .amplitudes()
        .to_vec()
}

fn close(a: &[Complex], b: &[Complex]) -> bool {
    a.iter().zip(b).all(|(x, y)| (*x - *y).abs() < 1e-12)
}

/// `G P = ±Q G` on a random state, for every supported gate and every Pauli
/// on its operands with a spectator Pauli on a third qubit: the conjugation
/// table against the simulator's gates.
#[test]
fn the_conjugation_table_agrees_with_the_simulator() {
    let ctx = Ctx::new();
    let mut rng = SplitMix64::new(0x6A7E_0001);
    let state = random_state(&mut rng, 3);
    let paulis = [Pauli::I, Pauli::X, Pauli::Y, Pauli::Z];
    let single = [Gate::H, Gate::S, Gate::Sdg, Gate::X, Gate::Y, Gate::Z];
    let double = [Gate::Cx, Gate::Cz, Gate::Swap];
    let mut cases: Vec<(Gate, Vec<usize>)> = Vec::new();
    for gate in single {
        cases.push((gate, vec![1]));
    }
    for gate in double {
        cases.push((gate, vec![2, 0]));
        cases.push((gate, vec![0, 1]));
    }
    let mut checked = 0;
    for (gate, operands) in &cases {
        let mut circuit = Circuit::new(3, 0).unwrap();
        circuit.gate(*gate, operands).unwrap();
        for code in 0..64 {
            let string = (0..3).fold(PauliString::IDENTITY, |acc, q| {
                let single = PauliString::single(q, paulis[code >> (2 * q) & 3]);
                PauliString {
                    x: acc.x | single.x,
                    z: acc.z | single.z,
                }
            });
            let (negative, image) = clifford::conjugate_gate(*gate, operands, string).unwrap();
            // G P |ψ⟩ against ± Q G |ψ⟩.
            let left = evolve(&ctx, &circuit, apply_string(3, string, state.amplitudes()));
            let moved = evolve(&ctx, &circuit, state.amplitudes().to_vec());
            let sign = if negative { -1.0 } else { 1.0 };
            let right: Vec<Complex> = apply_string(3, image, &moved)
                .iter()
                .map(|z| z.scale(sign))
                .collect();
            assert!(
                close(&left, &right),
                "{} on {operands:?} maps {} to {}{}",
                gate.name(),
                string.label(3),
                if negative { "-" } else { "+" },
                image.label(3)
            );
            checked += 1;
        }
    }
    assert_eq!(checked, 12 * 64);
}

/// For every member `P` of `group` and every basis state `|b⟩`:
/// `U P U† |b⟩ = s (−1)^{|b ∧ m|} |b⟩`, by simulation.
fn assert_group_is_diagonalised(ctx: &Ctx, qubits: usize, group: &Group) {
    let adjoint = group.circuit.adjoint().unwrap();
    for basis in 0..1usize << qubits {
        let mut amplitudes = vec![Complex::ZERO; 1 << qubits];
        amplitudes[basis] = Complex::ONE;
        let back = evolve(ctx, &adjoint, amplitudes.clone());
        for member in &group.members {
            let acted = apply_string(qubits, member.string, &back);
            let forward = evolve(ctx, &group.circuit, acted);
            let eigenvalue = member.image.sign() * character(basis, member.image.mask);
            let expected: Vec<Complex> = amplitudes.iter().map(|z| z.scale(eigenvalue)).collect();
            assert!(
                close(&forward, &expected),
                "{} is not diagonal on |{basis:b}⟩ after its group's circuit",
                member.string.label(qubits)
            );
        }
    }
}

fn qubit_wise_commute(a: &PauliString, b: &PauliString) -> bool {
    (0..64).all(|q| {
        let (pa, pb) = (a.at(q), b.at(q));
        pa == Pauli::I || pb == Pauli::I || pa == pb
    })
}

fn assert_exact_cover(output: &Output, requested: &[PauliString]) {
    let mut seen = std::collections::BTreeMap::new();
    for (g, group) in output.groups.iter().enumerate() {
        assert!(!group.members.is_empty(), "group {g} is empty");
        for (m, member) in group.members.iter().enumerate() {
            assert!(
                seen.insert(member.string, (g, m)).is_none(),
                "measured twice"
            );
            assert_eq!(output.locate(&member.string), Some((g, m)));
        }
    }
    assert_eq!(seen.len(), requested.len());
    assert!(requested.iter().all(|s| seen.contains_key(s)));
    assert_eq!(output.coverage.requested, requested.len());
    assert_eq!(output.coverage.covered, requested.len());
    assert_eq!(output.coverage.groups, output.groups.len());
}

/// All Pauli strings of weight one to three on four qubits, with random
/// weights.
fn low_weight_strings(rng: &mut SplitMix64) -> Vec<(PauliString, f64)> {
    let mut out = Vec::new();
    for code in 1..256u64 {
        let string = PauliString {
            x: code & 15,
            z: code >> 4,
        };
        if string.weight() <= 3 {
            out.push((string, rng.next_f64()));
        }
    }
    out
}

#[test]
fn qubit_wise_groups_cover_exactly_and_single_qubit_rotations_diagonalise_them() {
    let ctx = Ctx::new();
    let mut rng = SplitMix64::new(0x6A7E_0002);
    let terms = low_weight_strings(&mut rng);
    assert_eq!(terms.len(), 12 + 54 + 108);
    let requested: Vec<PauliString> = terms.iter().map(|(s, _)| *s).collect();
    let output = grouping::run(&ctx, 4, &terms, &Options::default()).unwrap();
    assert_exact_cover(&output, &requested);
    for group in &output.groups {
        for a in &group.members {
            for b in &group.members {
                assert!(qubit_wise_commute(&a.string, &b.string));
            }
            // Qubit-wise groups read a string on its own support, unsigned.
            assert_eq!(a.image.mask, a.string.x | a.string.z);
            assert!(!a.image.negative);
        }
        // Single-qubit gates only.
        assert_eq!(group.circuit.count(|g| g.arity() > 1), 0);
        assert_group_is_diagonalised(&ctx, 4, group);
    }
    // Each weight-three string needs a basis fixing three qubits, and one
    // basis of four qubits serves at most four of the 108: at least 27.
    assert!(output.groups.len() >= 27, "{} groups", output.groups.len());
    assert!(output.groups.len() < terms.len());
    assert_eq!(output.verify(&requested).unwrap(), output.coverage);
}

/// The fully commuting relation: every pair in a group commutes, the cover
/// is exact, and the entangling circuits diagonalise their groups.
#[test]
fn commuting_groups_cover_exactly_and_clifford_circuits_diagonalise_them() {
    let ctx = Ctx::new();
    let mut rng = SplitMix64::new(0x6A7E_0003);
    let terms = low_weight_strings(&mut rng);
    let requested: Vec<PauliString> = terms.iter().map(|(s, _)| *s).collect();
    let options = Options {
        commutation: Commutation::General,
    };
    let output = grouping::run(&ctx, 4, &terms, &options).unwrap();
    assert_exact_cover(&output, &requested);
    let mut entangling = 0;
    for group in &output.groups {
        for a in &group.members {
            for b in &group.members {
                assert!(a.string.commutes(&b.string));
            }
        }
        entangling += group.circuit.count(|g| g.arity() > 1);
        assert_group_is_diagonalised(&ctx, 4, group);
    }
    assert!(entangling > 0, "no group needed an entangling gate");
    let qubit_wise = grouping::run(&ctx, 4, &terms, &Options::default()).unwrap();
    assert!(output.groups.len() < qubit_wise.groups.len());
}

/// The qubit Hamiltonian of minimal-basis H₂ has four number-conserving
/// double-excitation strings (XXYY, YYXX, XYYX, YXXY) that pairwise fail to
/// qubit-wise commute, and ten strings of `Z`s: five qubit-wise groups.
/// The four commute as operators and with every `ZZ`, so two fully
/// commuting groups suffice.
#[test]
fn the_hydrogen_hamiltonian_groups_as_counted_by_hand() {
    let ctx = Ctx::new();
    let molecule = h2(&ctx);
    let terms: Vec<(PauliString, f64)> = molecule
        .hamiltonian
        .terms()
        .filter(|(s, _)| **s != PauliString::IDENTITY)
        .map(|(s, c)| (*s, c.abs()))
        .collect();
    assert_eq!(terms.len(), 14);
    assert_eq!(terms.iter().filter(|(s, _)| s.x != 0).count(), 4);
    let qubit_wise = grouping::run(&ctx, 4, &terms, &Options::default()).unwrap();
    assert_eq!(qubit_wise.groups.len(), 5);
    let general = grouping::run(
        &ctx,
        4,
        &terms,
        &Options {
            commutation: Commutation::General,
        },
    )
    .unwrap();
    assert_eq!(general.groups.len(), 2);
    for group in &general.groups {
        assert_group_is_diagonalised(&ctx, 4, group);
    }
}

/// The strings of a two-particle matrix on six qubits: the case the
/// estimators run on.
#[test]
fn the_strings_of_a_two_particle_matrix_are_grouped_and_diagonalised() {
    let ctx = Ctx::new();
    let set = ObservableSet::new(
        6,
        &Request {
            two_body: true,
            spatial_two_body: false,
            imaginary_parts: true,
        },
    )
    .unwrap();
    let mut distinct = std::collections::BTreeSet::new();
    for observable in set.observables() {
        for (string, _) in observable.terms() {
            distinct.insert(*string);
        }
    }
    let terms: Vec<(PauliString, f64)> = distinct.iter().map(|s| (*s, 1.0)).collect();
    let requested: Vec<PauliString> = distinct.into_iter().collect();
    for commutation in [Commutation::QubitWise, Commutation::General] {
        let output = grouping::run(&ctx, 6, &terms, &Options { commutation }).unwrap();
        assert_exact_cover(&output, &requested);
        // Simulating every member on every basis state is the expensive
        // part; three groups of each kind, spread through the list.
        let step = (output.groups.len() / 3).max(1);
        for group in output.groups.iter().step_by(step) {
            assert_group_is_diagonalised(&ctx, 6, group);
        }
    }
}

#[test]
fn the_grouping_does_not_depend_on_the_order_of_the_input() {
    let ctx = Ctx::new();
    let mut rng = SplitMix64::new(0x6A7E_0004);
    let terms = low_weight_strings(&mut rng);
    let mut reversed = terms.clone();
    reversed.reverse();
    for commutation in [Commutation::QubitWise, Commutation::General] {
        let options = Options { commutation };
        let a = grouping::run(&ctx, 4, &terms, &options).unwrap();
        let b = grouping::run(&ctx, 4, &reversed, &options).unwrap();
        assert_eq!(a, b);
    }
    // Equal weights fall back to the canonical order of the strings.
    let flat: Vec<(PauliString, f64)> = terms.iter().map(|(s, _)| (*s, 1.0)).collect();
    let mut flat_reversed = flat.clone();
    flat_reversed.reverse();
    assert_eq!(
        grouping::run(&ctx, 4, &flat, &Options::default()).unwrap(),
        grouping::run(&ctx, 4, &flat_reversed, &Options::default()).unwrap()
    );
}

#[test]
fn malformed_inputs_ceilings_cancellation_and_memory() {
    let ctx = Ctx::new();
    let x0 = PauliString::single(0, Pauli::X);
    let run = |terms: &[(PauliString, f64)]| grouping::run(&ctx, 2, terms, &Options::default());
    assert!(matches!(
        run(&[(PauliString::IDENTITY, 1.0)]),
        Err(QError::InvalidInput { .. })
    ));
    assert!(matches!(
        run(&[(x0, 1.0), (x0, 2.0)]),
        Err(QError::InvalidInput { .. })
    ));
    assert!(run(&[(PauliString::single(2, Pauli::Z), 1.0)]).is_err());
    assert!(run(&[(x0, -1.0)]).is_err());
    assert!(run(&[(x0, f64::NAN)]).is_err());
    assert!(matches!(
        grouping::run(&ctx, 65, &[], &Options::default()),
        Err(QError::Unsupported { .. })
    ));
    // Nothing to group is not an error: there are no settings.
    let empty = run(&[]).unwrap();
    assert!(empty.groups.is_empty());

    // The term ceilings. Strings of X only all qubit-wise commute, so the
    // largest accepted input is one group and quick.
    let many = |count: usize| -> Vec<(PauliString, f64)> {
        (1..=count as u64)
            .map(|x| (PauliString { x, z: 0 }, 1.0))
            .collect()
    };
    let at_ceiling = grouping::run(&ctx, 17, &many(MAX_TERMS), &Options::default()).unwrap();
    assert_eq!(at_ceiling.groups.len(), 1);
    assert_eq!(at_ceiling.coverage.covered, MAX_TERMS);
    assert!(matches!(
        grouping::run(&ctx, 17, &many(MAX_TERMS + 1), &Options::default()),
        Err(QError::Unsupported { .. })
    ));
    let general = Options {
        commutation: Commutation::General,
    };
    assert!(matches!(
        grouping::run(&ctx, 17, &many(MAX_GENERAL_TERMS + 1), &general),
        Err(QError::Unsupported { .. })
    ));

    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert!(matches!(
        grouping::run(&cancelled, 2, &[(x0, 1.0)], &Options::default()),
        Err(QError::Cancelled { .. })
    ));

    // 6000 strings are 1.2 MB of working storage, over a one-mebibyte
    // budget.
    let tight = Ctx::new().with_memory_limit(1 << 20);
    assert!(matches!(
        grouping::run(&tight, 13, &many(6000), &Options::default()),
        Err(QError::MemoryExceeded { .. })
    ));
    assert_eq!(tight.memory().used(), 0);
}

/// A random commuting family that is not qubit-wise commuting: products of
/// a random set of commuting generators, obtained by conjugating `Z` strings
/// through a random Clifford circuit.
#[test]
fn a_random_stabiliser_family_is_diagonalised() {
    let ctx = Ctx::new();
    let mut rng = SplitMix64::new(0x6A7E_0005);
    let qubits = 5;
    for _ in 0..6 {
        let mut scramble = Circuit::new(qubits, 0).unwrap();
        for _ in 0..40 {
            let draw = |rng: &mut SplitMix64, bound: usize| {
                usize::try_from(rng.next_u64() % bound as u64).unwrap()
            };
            let a = draw(&mut rng, qubits);
            let b = (a + 1 + draw(&mut rng, qubits - 1)) % qubits;
            match rng.next_u64() % 4 {
                0 => scramble.gate(Gate::H, &[a]).unwrap(),
                1 => scramble.gate(Gate::S, &[a]).unwrap(),
                2 => scramble.gate(Gate::Cx, &[a, b]).unwrap(),
                _ => scramble.gate(Gate::Cz, &[a, b]).unwrap(),
            };
        }
        // All 31 non-identity products of the five scrambled generators.
        let strings: Vec<PauliString> = (1..32u64)
            .map(|mask| {
                clifford::conjugate(&scramble, PauliString { x: 0, z: mask })
                    .unwrap()
                    .1
            })
            .collect();
        let out = clifford::diagonalise(qubits, &strings).unwrap();
        let group = Group {
            members: strings
                .iter()
                .zip(&out.images)
                .map(|(string, image)| grouping::Member {
                    string: *string,
                    weight: 1.0,
                    image: *image,
                })
                .collect(),
            circuit: out.circuit,
        };
        assert_group_is_diagonalised(&ctx, qubits, &group);
        // A maximal commuting family has 2⁵ − 1 distinct diagonal images.
        let masks: std::collections::BTreeSet<u64> =
            out.images.iter().map(|image| image.mask).collect();
        assert_eq!(masks.len(), 31);
    }
}
