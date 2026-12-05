//! The stabilizer backend against the statevector backend on every random
//! Clifford circuit generated here, and against counts and identities known
//! in closed form.

use std::collections::BTreeSet;

use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_ops::{Pauli, PauliString};
use qemicore_qir::circuit::{Circuit, Gate};
use qemicore_sim::rng::SplitMix64;
use qemicore_sim::stabilizer::{self, MAX_QUBITS, Options, SignedPauli, Tableau};
use qemicore_sim::statevector;

const ONE_QUBIT: [Gate; 8] = [
    Gate::H,
    Gate::X,
    Gate::Y,
    Gate::Z,
    Gate::S,
    Gate::Sdg,
    Gate::Sx,
    Gate::Sxdg,
];
const TWO_QUBIT: [Gate; 4] = [Gate::Cx, Gate::Cy, Gate::Cz, Gate::Swap];

fn below(rng: &mut SplitMix64, bound: usize) -> usize {
    usize::try_from(rng.next_u64() % u64::try_from(bound).unwrap()).unwrap()
}

/// A random Clifford circuit; with `dynamic`, also measurements, resets and
/// classically conditioned gates.
fn random_clifford(rng: &mut SplitMix64, n: usize, length: usize, dynamic: bool) -> Circuit {
    let clbits = 4;
    let mut c = Circuit::new(n, clbits).unwrap();
    for _ in 0..length {
        let kind = below(rng, if dynamic { 10 } else { 6 });
        let a = below(rng, n);
        let b = (a + 1 + below(rng, n.max(2) - 1)) % n.max(2);
        match kind {
            0..=2 => {
                c.gate(ONE_QUBIT[below(rng, 8)], &[a]).unwrap();
            }
            3..=5 if n > 1 => {
                c.gate(TWO_QUBIT[below(rng, 4)], &[a, b]).unwrap();
            }
            6 => {
                c.measure(a, below(rng, clbits)).unwrap();
            }
            7 => {
                c.reset(a).unwrap();
            }
            8 => {
                c.gate_if(below(rng, clbits), ONE_QUBIT[below(rng, 8)], &[a])
                    .unwrap();
            }
            9 if n > 1 => {
                c.gate_if(below(rng, clbits), TWO_QUBIT[below(rng, 4)], &[a, b])
                    .unwrap();
            }
            _ => {
                c.gate(Gate::H, &[a]).unwrap();
            }
        }
    }
    c
}

fn random_pauli(rng: &mut SplitMix64, n: usize) -> SignedPauli {
    let mask = if n == 64 { u64::MAX } else { (1u64 << n) - 1 };
    let string = PauliString {
        x: rng.next_u64() & mask,
        z: rng.next_u64() & mask,
    };
    SignedPauli::from_string(n, &string, rng.next_u64() & 1 == 1).unwrap()
}

/// The signed expectation of a signed string in a statevector.
fn dense_expectation(state: &statevector::Statevector, pauli: &SignedPauli) -> f64 {
    let value = state
        .expectation(&pauli.to_string_unsigned().unwrap())
        .unwrap();
    if pauli.negative() { -value } else { value }
}

/// Everything a tableau says about its state, checked against the amplitudes.
fn assert_same_state(tableau: &Tableau, state: &statevector::Statevector, rng: &mut SplitMix64) {
    let ctx = Ctx::new();
    let n = tableau.qubits();
    // The n generators fix the state: each must have expectation +1.
    let canonical = tableau.canonical_stabilizers().unwrap();
    assert_eq!(canonical.len(), n);
    for generator in canonical.iter().chain(&tableau.stabilizers()) {
        let value = dense_expectation(state, generator);
        assert!(
            (value - 1.0).abs() < 1e-10,
            "{}: {value}",
            generator.label()
        );
        assert_eq!(tableau.expectation(generator).unwrap(), 1);
    }
    // Arbitrary strings: 0 or ±1, and the same number in both.
    for _ in 0..20 {
        let pauli = random_pauli(rng, n);
        let expected = dense_expectation(state, &pauli);
        let found = f64::from(tableau.expectation(&pauli).unwrap());
        assert!((found - expected).abs() < 1e-10, "{}", pauli.label());
    }
    // The measurement distribution: uniform over an affine subspace whose
    // dimension is the number of canonical generators with an X component.
    let z_only = canonical
        .iter()
        .filter(|g| (0..n).all(|q| matches!(g.at(q), Pauli::I | Pauli::Z)))
        .count();
    let support = 1usize << (n - z_only);
    let probabilities = state.probabilities(&ctx).unwrap();
    let nonzero: Vec<f64> = probabilities
        .iter()
        .copied()
        .filter(|p| *p > 1e-12)
        .collect();
    assert_eq!(nonzero.len(), support);
    for p in nonzero {
        assert!((p * support as f64 - 1.0).abs() < 1e-10);
    }
    for q in 0..n {
        let z = SignedPauli::from_sparse(n, &[(q, Pauli::Z)], false).unwrap();
        let from_tableau = (1.0 - f64::from(tableau.expectation(&z).unwrap())) / 2.0;
        assert!((state.probability_one(q).unwrap() - from_tableau).abs() < 1e-10);
    }
}

/// Unitary Clifford circuits on one to ten qubits: the two backends hold the
/// same state after every one of them.
#[test]
fn random_unitary_clifford_circuits_agree_with_the_statevector() {
    let ctx = Ctx::new();
    let mut rng = SplitMix64::new(100);
    let mut gates_seen = BTreeSet::new();
    for n in 1..=10 {
        for _ in 0..12 {
            let circuit = random_clifford(&mut rng, n, 6 * n + 4, false);
            for instruction in circuit.instructions() {
                if let qemicore_qir::Instruction::Gate { gate, .. } = instruction {
                    gates_seen.insert(gate.name());
                }
            }
            let tableau = stabilizer::run(&ctx, &circuit, &Options::default()).unwrap();
            let dense = statevector::run(&ctx, &circuit, &statevector::Options::default()).unwrap();
            assert!(tableau.records.is_empty());
            assert_same_state(&tableau.tableau, &dense.state, &mut rng);
        }
    }
    assert_eq!(gates_seen.len(), 12, "every Clifford gate was exercised");
}

/// With measurements, resets and feed-forward: on one seed the two backends
/// read the same classical bits and end in the same state.
#[test]
fn dynamic_clifford_circuits_agree_outcome_for_outcome() {
    let ctx = Ctx::new();
    let mut rng = SplitMix64::new(200);
    let (mut random, mut determined) = (0, 0);
    for n in 1..=10 {
        for trial in 0..12 {
            let circuit = random_clifford(&mut rng, n, 8 * n + 6, true);
            let seed = Some(1000 * n as u64 + trial);
            let tableau = stabilizer::run(&ctx, &circuit, &Options { seed }).unwrap();
            let dense = statevector::run(
                &ctx,
                &circuit,
                &statevector::Options {
                    seed,
                    ..statevector::Options::default()
                },
            )
            .unwrap();
            assert_eq!(tableau.clbits, dense.clbits, "n = {n}, trial {trial}");
            assert_eq!(tableau.records.len(), dense.measurements + dense.resets);
            for record in &tableau.records {
                if record.measurement.deterministic {
                    determined += 1;
                } else {
                    random += 1;
                }
            }
            assert_same_state(&tableau.tableau, &dense.state, &mut rng);
        }
    }
    assert!(
        random > 100 && determined > 100,
        "{random} random, {determined} determined"
    );
}

/// Whether an outcome is reported as determined is itself checked: it is,
/// exactly when the statevector gives the measured qubit probability 0 or 1.
#[test]
fn determinism_of_an_outcome_is_reported_correctly() {
    let ctx = Ctx::new();
    let mut rng = SplitMix64::new(300);
    for n in 1..=8 {
        for _ in 0..10 {
            let circuit = random_clifford(&mut rng, n, 5 * n + 3, false);
            let mut tableau = stabilizer::run(&ctx, &circuit, &Options::default())
                .unwrap()
                .tableau;
            let dense = statevector::run(&ctx, &circuit, &statevector::Options::default())
                .unwrap()
                .state;
            let q = below(&mut rng, n);
            let p = dense.probability_one(q).unwrap();
            let m = tableau.measure(q, &mut rng).unwrap();
            if m.deterministic {
                assert!((p - f64::from(u8::from(m.outcome))).abs() < 1e-10);
            } else {
                assert!((p - 0.5).abs() < 1e-10);
            }
            // Measuring again is determined and repeats the outcome.
            let again = tableau.measure(q, &mut rng).unwrap();
            assert!(again.deterministic);
            assert_eq!(again.outcome, m.outcome);
        }
    }
}

/// The number of `n`-qubit stabilizer states is `2ⁿ ∏_{k=1}^{n} (2^k + 1)`
/// (Aaronson and Gottesman, Phys. Rev. A 70, 052328 (2004)):
/// 6, 60 and 1080 for one, two and three qubits. `H`, `S` and `CX` generate
/// the Clifford group, so a breadth-first search from `|0…0⟩` must reach
/// exactly that many distinct canonical forms.
#[test]
fn the_clifford_orbit_of_the_zero_state_has_the_known_size() {
    let ctx = Ctx::new();
    for (n, expected) in [(1, 6), (2, 60), (3, 1080)] {
        let mut moves: Vec<(Gate, Vec<usize>)> = Vec::new();
        for a in 0..n {
            moves.push((Gate::H, vec![a]));
            moves.push((Gate::S, vec![a]));
            for b in 0..n {
                if a != b {
                    moves.push((Gate::Cx, vec![a, b]));
                }
            }
        }
        let key = |t: &Tableau| -> Vec<String> {
            t.canonical_stabilizers()
                .unwrap()
                .iter()
                .map(SignedPauli::label)
                .collect()
        };
        let start = Tableau::new(&ctx, n).unwrap();
        let mut seen = BTreeSet::from([key(&start)]);
        let mut frontier = vec![start];
        while let Some(state) = frontier.pop() {
            for (gate, operands) in &moves {
                let mut next = state.clone();
                next.apply_gate(*gate, operands).unwrap();
                if seen.insert(key(&next)) {
                    frontier.push(next);
                }
            }
        }
        assert_eq!(seen.len(), expected, "{n} qubits");
    }
}

/// Group identities among the gates, as equalities of canonical forms on
/// random stabilizer states.
#[test]
fn gate_identities_hold_on_canonical_forms() {
    let ctx = Ctx::new();
    let mut rng = SplitMix64::new(400);
    let n = 5;
    let relations: [(&[(Gate, &[usize])], &[(Gate, &[usize])]); 9] = [
        (&[(Gate::S, &[1]), (Gate::Sdg, &[1])], &[]),
        (&[(Gate::Sx, &[2]), (Gate::Sxdg, &[2])], &[]),
        (&[(Gate::S, &[0]), (Gate::S, &[0])], &[(Gate::Z, &[0])]),
        (&[(Gate::Sx, &[3]), (Gate::Sx, &[3])], &[(Gate::X, &[3])]),
        (&[(Gate::H, &[4]), (Gate::H, &[4])], &[]),
        (&[(Gate::Cy, &[0, 3]), (Gate::Cy, &[0, 3])], &[]),
        // Y = i·X·Z as operators, and a tableau does not see the phase.
        (&[(Gate::Z, &[2]), (Gate::X, &[2])], &[(Gate::Y, &[2])]),
        (
            &[
                (Gate::Cx, &[1, 4]),
                (Gate::Cx, &[4, 1]),
                (Gate::Cx, &[1, 4]),
            ],
            &[(Gate::Swap, &[1, 4])],
        ),
        (&[(Gate::Cz, &[2, 0])], &[(Gate::Cz, &[0, 2])]),
    ];
    for (left, right) in relations {
        for _ in 0..5 {
            let prefix = random_clifford(&mut rng, n, 30, false);
            let start = stabilizer::run(&ctx, &prefix, &Options::default())
                .unwrap()
                .tableau;
            let apply = |gates: &[(Gate, &[usize])]| {
                let mut t = start.clone();
                for (gate, operands) in gates {
                    t.apply_gate(*gate, operands).unwrap();
                }
                t.canonical_stabilizers().unwrap()
            };
            assert_eq!(apply(left), apply(right), "{left:?}");
        }
    }
}

/// Joint Pauli measurements on a Bell pair, in closed form:
/// `(|00⟩ + |11⟩)/√2` is the `+1` eigenstate of `XX` and `ZZ` and the `−1`
/// eigenstate of `YY`.
#[test]
fn pauli_measurements_on_a_bell_pair_have_their_known_outcomes() {
    let ctx = Ctx::new();
    let mut rng = SplitMix64::new(1);
    let mut bell = Tableau::new(&ctx, 2).unwrap();
    bell.apply_gate(Gate::H, &[0]).unwrap();
    bell.apply_gate(Gate::Cx, &[0, 1]).unwrap();
    for (label, outcome) in [("XX", false), ("ZZ", false), ("YY", true), ("-YY", false)] {
        let pauli = SignedPauli::from_label(label).unwrap();
        let m = bell.measure_pauli(&pauli, &mut rng).unwrap();
        assert!(m.deterministic, "{label}");
        assert_eq!(m.outcome, outcome, "{label}");
    }
    assert_eq!(
        bell.expectation(&SignedPauli::from_label("XI").unwrap())
            .unwrap(),
        0
    );
    // A random outcome collapses: X on one half, then the other half agrees
    // through XX = +1, and Z on it has become random.
    let x0 = SignedPauli::from_label("XI").unwrap();
    let x1 = SignedPauli::from_label("IX").unwrap();
    let first = bell.measure_pauli(&x0, &mut rng).unwrap();
    assert!(!first.deterministic);
    let second = bell.measure_pauli(&x1, &mut rng).unwrap();
    assert!(second.deterministic);
    assert_eq!(first.outcome, second.outcome);
    assert_eq!(
        bell.expectation(&SignedPauli::from_label("ZZ").unwrap())
            .unwrap(),
        0
    );
}

/// A random outcome is fair: `|+⟩` measured over many seeds.
/// Shots as they were drawn before the sampler: the named qubits measured
/// one after another on a copy of the tableau, every shot from the one
/// stream.
fn shots_on_copies(
    tableau: &Tableau,
    qubits: &[usize],
    shots: usize,
    rng: &mut SplitMix64,
) -> Vec<Vec<bool>> {
    (0..shots)
        .map(|_| {
            let mut copy = tableau.clone();
            qubits
                .iter()
                .map(|&q| copy.measure(q, rng).unwrap().outcome)
                .collect()
        })
        .collect()
}

#[test]
fn the_shot_sampler_reads_what_measuring_a_copy_reads_draw_for_draw() {
    let ctx = Ctx::new();
    let mut rng = SplitMix64::new(77);
    // Registers under and over a word of the tableau, and over a word of a
    // shot's positions (70 qubits read twice over is 140 positions).
    for n in [1, 2, 5, 13, 64, 70] {
        for round in 0..6 {
            let circuit = random_clifford(&mut rng, n, 5 * n + 3, round % 2 == 1);
            let tableau = stabilizer::run(&ctx, &circuit, &Options { seed: Some(round) })
                .unwrap()
                .tableau;
            // Every qubit in order; a shuffled subset; and every qubit twice,
            // so that the second reading is determined by the first.
            let all: Vec<usize> = (0..n).collect();
            let mut subset: Vec<usize> = (0..n).filter(|_| below(&mut rng, 3) > 0).collect();
            for i in (1..subset.len()).rev() {
                subset.swap(i, below(&mut rng, i + 1));
            }
            let twice: Vec<usize> = all.iter().chain(all.iter().rev()).copied().collect();
            for qubits in [&all, &subset, &twice] {
                let sampler = tableau.shot_sampler(qubits).unwrap();
                assert_eq!(sampler.len(), qubits.len());
                assert_eq!(sampler.is_empty(), qubits.is_empty());
                let seed = 1000 + round;
                let reference = shots_on_copies(&tableau, qubits, 40, &mut SplitMix64::new(seed));
                let mut stream = SplitMix64::new(seed);
                let mut outcome = Vec::new();
                for (shot, expected) in reference.iter().enumerate() {
                    sampler.shot(&mut stream, &mut outcome);
                    assert_eq!(&outcome, expected, "{n} qubits, round {round}, shot {shot}");
                }
                // The stream stands where the copies left it.
                let mut after = SplitMix64::new(seed);
                for _ in 0..40 * qubits.len() {
                    after.next_f64();
                }
                assert_eq!(stream.next_u64(), after.next_u64());
            }
        }
    }
    // A GHZ state: the first qubit is drawn and decides the rest.
    let mut ghz = Circuit::new(40, 0).unwrap();
    ghz.gate(Gate::H, &[0]).unwrap();
    for q in 0..39 {
        ghz.gate(Gate::Cx, &[q, q + 1]).unwrap();
    }
    let tableau = stabilizer::run(&ctx, &ghz, &Options::default())
        .unwrap()
        .tableau;
    let qubits: Vec<usize> = (0..40).collect();
    let sampler = tableau.shot_sampler(&qubits).unwrap();
    let mut stream = SplitMix64::new(5);
    let mut outcome = Vec::new();
    let mut ones = 0;
    for _ in 0..400 {
        sampler.shot(&mut stream, &mut outcome);
        assert!(outcome.iter().all(|&b| b == outcome[0]));
        ones += usize::from(outcome[0]);
    }
    assert!((150..250).contains(&ones), "{ones} of 400");
    assert!(matches!(
        tableau.shot_sampler(&[40]).unwrap_err(),
        QError::InvalidInput { .. }
    ));
}

#[test]
fn random_outcomes_are_fair_and_reproducible() {
    let ctx = Ctx::new();
    let mut c = Circuit::new(1, 1).unwrap();
    c.gate(Gate::H, &[0]).unwrap();
    c.measure(0, 0).unwrap();
    let mut ones = 0_u32;
    for seed in 0..4000 {
        let options = Options { seed: Some(seed) };
        let out = stabilizer::run(&ctx, &c, &options).unwrap();
        assert_eq!(
            out.clbits,
            stabilizer::run(&ctx, &c, &options).unwrap().clbits
        );
        assert!(!out.records[0].measurement.deterministic);
        ones += u32::from(out.clbits[0]);
    }
    // Standard deviation of a fair count over 4000 trials: 31.6.
    assert!((f64::from(ones) - 2000.0).abs() < 5.0 * 31.7, "{ones}");
}

#[test]
fn non_clifford_gates_are_refused_by_name() {
    let ctx = Ctx::new();
    let refused: [(Gate, &[usize]); 8] = [
        (Gate::T, &[0]),
        (Gate::Tdg, &[0]),
        (Gate::Rx(0.3), &[0]),
        (Gate::Ry(0.3), &[0]),
        // Even at a Clifford angle: that decision is a tolerance.
        (Gate::Rz(std::f64::consts::FRAC_PI_2), &[0]),
        (Gate::Phase(std::f64::consts::PI), &[0]),
        (Gate::Ccx, &[0, 1, 2]),
        (Gate::Ccz, &[0, 1, 2]),
    ];
    for (gate, operands) in refused {
        let mut c = Circuit::new(3, 1).unwrap();
        c.gate(Gate::H, &[0]).unwrap();
        c.measure(0, 0).unwrap();
        c.gate(gate, operands).unwrap();
        let err = stabilizer::run(&ctx, &c, &Options::default()).unwrap_err();
        match &err {
            QError::Unsupported { what, .. } => {
                assert!(what.contains(&format!("`{}`", gate.name())), "{what}");
            }
            other => panic!("{other}"),
        }
        let mut t = Tableau::new(&ctx, 3).unwrap();
        assert!(matches!(
            t.apply_gate(gate, operands),
            Err(QError::Unsupported { .. })
        ));
    }
}

#[test]
fn the_ceiling_the_budget_cancellation_and_malformed_input_are_refused() {
    let ctx = Ctx::new();
    let err = Tableau::new(&ctx, MAX_QUBITS + 1).unwrap_err();
    assert!(matches!(err, QError::Unsupported { .. }), "{err}");

    // 2000 qubits is 2·4000·32 words of 8 bytes: about 2 MiB.
    let small = Ctx::new().with_memory_limit(1 << 20);
    let err = Tableau::new(&small, 2000).unwrap_err();
    assert!(matches!(err, QError::MemoryExceeded { .. }), "{err}");
    assert!(Tableau::new(&small, 500).is_ok());

    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    let mut c = Circuit::new(2, 0).unwrap();
    c.gate(Gate::H, &[0]).unwrap();
    let err = stabilizer::run(&cancelled, &c, &Options::default()).unwrap_err();
    assert!(matches!(err, QError::Cancelled { .. }), "{err}");

    let mut t = Tableau::new(&ctx, 3).unwrap();
    let mut rng = SplitMix64::new(0);
    assert!(t.apply_gate(Gate::Cx, &[0]).is_err());
    assert!(t.apply_gate(Gate::Cx, &[2, 2]).is_err());
    assert!(t.apply_gate(Gate::H, &[3]).is_err());
    assert!(t.measure(3, &mut rng).is_err());
    assert!(t.reset(7, &mut rng).is_err());
    let other_register = SignedPauli::from_label("ZZ").unwrap();
    assert!(t.expectation(&other_register).is_err());
    assert!(t.measure_pauli(&other_register, &mut rng).is_err());
    assert!(stabilizer::evolve(&ctx, t, &c, &Options::default()).is_err());

    // Anticommuting strings have no signed product; strings on different
    // registers have none at all.
    let x = SignedPauli::from_label("XI").unwrap();
    let z = SignedPauli::from_label("ZI").unwrap();
    assert!(!x.commutes(&z).unwrap());
    assert!(x.product(&z).is_err());
    assert!(x.product(&SignedPauli::from_label("X").unwrap()).is_err());
    let xx = SignedPauli::from_label("XX").unwrap();
    let zz = SignedPauli::from_label("-ZZ").unwrap();
    // XX · (−ZZ) = −(XZ)⊗(XZ) = −(−iY)⊗(−iY) = +YY.
    assert_eq!(xx.product(&zz).unwrap().label(), "+YY");
}
