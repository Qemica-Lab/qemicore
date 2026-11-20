//! The stabilizer backend as a validator of error-correcting-code circuits:
//! the three-qubit repetition code, the Steane `[[7,1,3]]` code, a round of
//! the distance-3 rotated surface code, and GHZ states on thousands of
//! qubits. Every expected syndrome is computed here from the supports of the
//! checks, not read back from the simulator.

use qemicore_common::ctx::Ctx;
use qemicore_ops::{Pauli, PauliString};
use qemicore_qir::circuit::{Circuit, Gate};
use qemicore_sim::rng::SplitMix64;
use qemicore_sim::stabilizer::{self, MAX_QUBITS, Options, SignedPauli, Tableau};
use qemicore_sim::statevector;

fn pauli_on(n: usize, support: &[usize], pauli: Pauli) -> SignedPauli {
    let factors: Vec<(usize, Pauli)> = support.iter().map(|&q| (q, pauli)).collect();
    SignedPauli::from_sparse(n, &factors, false).unwrap()
}

fn error_gate(pauli: Pauli) -> Gate {
    match pauli {
        Pauli::X => Gate::X,
        Pauli::Y => Gate::Y,
        _ => Gate::Z,
    }
}

/// Measure a `Z`-type check through an ancilla: `CX` from each data qubit.
fn z_check(c: &mut Circuit, support: &[usize], ancilla: usize, clbit: usize) {
    for &q in support {
        c.gate(Gate::Cx, &[q, ancilla]).unwrap();
    }
    c.measure(ancilla, clbit).unwrap();
    c.reset(ancilla).unwrap();
}

/// Measure an `X`-type check: the ancilla in `|+⟩` controls a `CX` onto each
/// data qubit and is read in the `X` basis.
fn x_check(c: &mut Circuit, support: &[usize], ancilla: usize, clbit: usize) {
    c.gate(Gate::H, &[ancilla]).unwrap();
    for &q in support {
        c.gate(Gate::Cx, &[ancilla, q]).unwrap();
    }
    c.gate(Gate::H, &[ancilla]).unwrap();
    c.measure(ancilla, clbit).unwrap();
    c.reset(ancilla).unwrap();
}

// ───────────────────────── repetition code ─────────────────────────

/// Encode, inject, extract the two parities, and return the run.
fn repetition_round(logical_plus: bool, errors: &[(usize, Pauli)]) -> stabilizer::Output {
    let ctx = Ctx::new();
    let mut c = Circuit::new(5, 2).unwrap();
    if logical_plus {
        c.gate(Gate::H, &[0]).unwrap();
    }
    c.gate(Gate::Cx, &[0, 1]).unwrap();
    c.gate(Gate::Cx, &[0, 2]).unwrap();
    for &(q, p) in errors {
        c.gate(error_gate(p), &[q]).unwrap();
    }
    z_check(&mut c, &[0, 1], 3, 0);
    z_check(&mut c, &[1, 2], 4, 1);
    stabilizer::run(&ctx, &c, &Options { seed: Some(5) }).unwrap()
}

/// The lookup decoder of the bit-flip code: which qubit the two parities
/// `(Z₀Z₁, Z₁Z₂)` point at.
fn decode_repetition(syndrome: (bool, bool)) -> Option<usize> {
    match syndrome {
        (false, false) => None,
        (true, false) => Some(0),
        (true, true) => Some(1),
        (false, true) => Some(2),
    }
}

#[test]
fn the_repetition_code_locates_and_corrects_every_single_bit_flip() {
    for logical_plus in [false, true] {
        let clean = repetition_round(logical_plus, &[]);
        assert_eq!(clean.clbits, [false, false]);
        let reference = clean.tableau.canonical_stabilizers().unwrap();
        for error in 0..3 {
            let mut out = repetition_round(logical_plus, &[(error, Pauli::X)]);
            // The syndrome is a property of the state, not a coin.
            assert!(out.records.iter().all(|r| r.measurement.deterministic));
            let located = decode_repetition((out.clbits[0], out.clbits[1]));
            assert_eq!(located, Some(error));
            out.tableau.apply_gate(Gate::X, &[error]).unwrap();
            assert_eq!(out.tableau.canonical_stabilizers().unwrap(), reference);
        }
    }
}

/// What the code does *not* do, which a validator must also reproduce: a
/// phase flip is invisible to it, and two bit flips are mis-corrected into a
/// logical flip.
#[test]
fn the_repetition_code_fails_exactly_where_it_should() {
    let xxx = pauli_on(5, &[0, 1, 2], Pauli::X);
    let clean = repetition_round(true, &[]);
    assert_eq!(clean.tableau.expectation(&xxx).unwrap(), 1);
    let phase = repetition_round(true, &[(1, Pauli::Z)]);
    assert_eq!(phase.clbits, [false, false], "no syndrome");
    assert_eq!(
        phase.tableau.expectation(&xxx).unwrap(),
        -1,
        "logical error"
    );

    let z0 = pauli_on(5, &[0], Pauli::Z);
    let mut double = repetition_round(false, &[(0, Pauli::X), (2, Pauli::X)]);
    let located = decode_repetition((double.clbits[0], double.clbits[1]));
    assert_eq!(located, Some(1), "the decoder blames the qubit in between");
    double.tableau.apply_gate(Gate::X, &[1]).unwrap();
    // |000⟩ has become |111⟩: back in the code space, with the wrong value.
    for q in 0..3 {
        assert_eq!(
            double
                .tableau
                .expectation(&pauli_on(5, &[q], Pauli::Z))
                .unwrap(),
            -1
        );
    }
    assert_eq!(
        repetition_round(false, &[])
            .tableau
            .expectation(&z0)
            .unwrap(),
        1
    );
}

// ───────────────────────── Steane code ─────────────────────────

/// Supports of the three generators of each type: the rows of the parity
/// check matrix of the `[7,4,3]` Hamming code.
const STEANE: [[usize; 4]; 3] = [[3, 4, 5, 6], [1, 2, 5, 6], [0, 2, 4, 6]];

/// `|0_L⟩ ∝ ∏(1 + g_X)|0…0⟩`: a Hadamard on one qubit that belongs to a
/// single generator, then `CX` from it onto the rest of that generator.
fn steane_encoder(c: &mut Circuit) {
    for support in STEANE {
        let pivot = support[0];
        c.gate(Gate::H, &[pivot]).unwrap();
        for &q in &support[1..] {
            c.gate(Gate::Cx, &[pivot, q]).unwrap();
        }
    }
}

#[test]
fn the_steane_encoder_prepares_the_logical_zero() {
    let ctx = Ctx::new();
    let mut c = Circuit::new(7, 0).unwrap();
    steane_encoder(&mut c);
    let tableau = stabilizer::run(&ctx, &c, &Options::default())
        .unwrap()
        .tableau;
    let all: Vec<usize> = (0..7).collect();
    for support in STEANE {
        assert_eq!(
            tableau
                .expectation(&pauli_on(7, &support, Pauli::X))
                .unwrap(),
            1
        );
        assert_eq!(
            tableau
                .expectation(&pauli_on(7, &support, Pauli::Z))
                .unwrap(),
            1
        );
    }
    assert_eq!(
        tableau.expectation(&pauli_on(7, &all, Pauli::Z)).unwrap(),
        1
    );
    assert_eq!(
        tableau.expectation(&pauli_on(7, &all, Pauli::X)).unwrap(),
        0
    );

    // Independently, as amplitudes: the uniform superposition of the eight
    // words spanned by the three generator supports.
    let dense = statevector::run(&ctx, &c, &statevector::Options::default())
        .unwrap()
        .state;
    let masks: Vec<usize> = STEANE
        .iter()
        .map(|s| s.iter().fold(0, |m, q| m | (1 << q)))
        .collect();
    for (index, amplitude) in dense.amplitudes().iter().enumerate() {
        let codeword = (0..8).any(|pick: usize| {
            let word = (0..3)
                .filter(|b| pick >> b & 1 == 1)
                .fold(0, |w, b| w ^ masks[b]);
            word == index
        });
        let expected = if codeword { 1.0 / 8.0_f64.sqrt() } else { 0.0 };
        assert!((amplitude.re - expected).abs() < 1e-14 && amplitude.im.abs() < 1e-14);
    }
}

/// Six ancilla-mediated checks: clbits 0–2 the `Z`-type (which see `X`
/// errors), 3–5 the `X`-type (which see `Z` errors).
fn steane_syndrome(c: &mut Circuit) {
    for (i, support) in STEANE.iter().enumerate() {
        z_check(c, support, 7 + i, i);
        x_check(c, support, 10 + i, 3 + i);
    }
}

#[test]
fn the_steane_code_gives_every_single_qubit_error_its_own_syndrome() {
    let ctx = Ctx::new();
    let mut syndromes = Vec::new();
    for q in 0..7 {
        for error in [Pauli::X, Pauli::Y, Pauli::Z] {
            let mut c = Circuit::new(13, 6).unwrap();
            steane_encoder(&mut c);
            steane_syndrome(&mut c);
            c.gate(error_gate(error), &[q]).unwrap();
            steane_syndrome(&mut c);
            let out = stabilizer::run(&ctx, &c, &Options { seed: Some(3) }).unwrap();
            // Twelve measurements, every one determined: the first round reads
            // the code space, the second the error.
            assert_eq!(out.records.iter().filter(|r| !r.reset).count(), 12);
            assert!(
                out.records
                    .iter()
                    .filter(|r| !r.reset)
                    .all(|r| r.measurement.deterministic)
            );
            let mut expected = [false; 6];
            for (i, support) in STEANE.iter().enumerate() {
                let touches = support.contains(&q);
                expected[i] = touches && matches!(error, Pauli::X | Pauli::Y);
                expected[3 + i] = touches && matches!(error, Pauli::Z | Pauli::Y);
            }
            assert_eq!(out.clbits, expected, "{error:?} on {q}");
            syndromes.push(out.clbits);
        }
    }
    // Distance three: 21 errors, 21 distinct non-trivial syndromes.
    assert!(syndromes.iter().all(|s| s.iter().any(|&b| b)));
    syndromes.sort();
    syndromes.dedup();
    assert_eq!(syndromes.len(), 21);
}

/// The distance is exactly three: `X₀X₁X₂` commutes with every check and
/// flips the logical qubit. And the code's transversal gates stay in the
/// code space: `H⊗⁷` is the logical Hadamard, `S⊗⁷` the logical `S†`.
#[test]
fn the_steane_code_has_a_weight_three_logical_operator_and_transversal_gates() {
    let ctx = Ctx::new();
    let all: Vec<usize> = (0..7).collect();
    let mut c = Circuit::new(13, 6).unwrap();
    steane_encoder(&mut c);
    for q in 0..3 {
        c.gate(Gate::X, &[q]).unwrap();
    }
    steane_syndrome(&mut c);
    let out = stabilizer::run(&ctx, &c, &Options::default()).unwrap();
    assert_eq!(out.clbits, [false; 6], "undetected");
    assert_eq!(
        out.tableau
            .expectation(&pauli_on(13, &all, Pauli::Z))
            .unwrap(),
        -1
    );

    let mut c = Circuit::new(7, 0).unwrap();
    steane_encoder(&mut c);
    for q in 0..7 {
        c.gate(Gate::H, &[q]).unwrap();
    }
    let plus = stabilizer::run(&ctx, &c, &Options::default())
        .unwrap()
        .tableau;
    assert_eq!(plus.expectation(&pauli_on(7, &all, Pauli::X)).unwrap(), 1);
    for q in 0..7 {
        c.gate(Gate::S, &[q]).unwrap();
    }
    let rotated = stabilizer::run(&ctx, &c, &Options::default())
        .unwrap()
        .tableau;
    // S X S† = Y on every qubit, so +X⊗⁷ has become +Y⊗⁷ = −Y_L.
    assert_eq!(
        rotated.expectation(&pauli_on(7, &all, Pauli::Y)).unwrap(),
        1
    );
    for tableau in [&plus, &rotated] {
        for support in STEANE {
            assert_eq!(
                tableau
                    .expectation(&pauli_on(7, &support, Pauli::X))
                    .unwrap(),
                1
            );
            assert_eq!(
                tableau
                    .expectation(&pauli_on(7, &support, Pauli::Z))
                    .unwrap(),
                1
            );
        }
    }
}

// ───────────────────── rotated surface code, d = 3 ─────────────────────

// Data qubits on a 3×3 grid, row-major:
//
//     0 1 2
//     3 4 5
//     6 7 8
//
// Two bulk plaquettes and two boundary pairs of each type.
const SURFACE_X: [&[usize]; 4] = [&[1, 2, 4, 5], &[3, 4, 6, 7], &[0, 1], &[7, 8]];
const SURFACE_Z: [&[usize]; 4] = [&[0, 1, 3, 4], &[4, 5, 7, 8], &[2, 5], &[3, 6]];
/// A data qubit that belongs to X-check `i` and to no other X-check: a `Z`
/// on it flips that check alone.
const SURFACE_X_FIX: [usize; 4] = [2, 6, 0, 8];
const LOGICAL_Z: [usize; 3] = [0, 1, 2];
const LOGICAL_X: [usize; 3] = [0, 3, 6];

/// One syndrome-extraction round into clbits `offset..offset + 8`: the four
/// X-checks, then the four Z-checks. Ancillas are qubits 9–16.
fn surface_round(c: &mut Circuit, offset: usize) {
    for (i, support) in SURFACE_X.iter().enumerate() {
        x_check(c, support, 9 + i, offset + i);
    }
    for (i, support) in SURFACE_Z.iter().enumerate() {
        z_check(c, support, 13 + i, offset + 4 + i);
    }
}

/// `|0…0⟩`, one round to project onto the code, and the feed-forward `Z`
/// corrections that return every X-check to `+1`: the logical `|0⟩`.
fn surface_encode(c: &mut Circuit) {
    surface_round(c, 0);
    for (i, &fix) in SURFACE_X_FIX.iter().enumerate() {
        c.gate_if(i, Gate::Z, &[fix]).unwrap();
    }
}

#[test]
fn the_surface_code_layout_is_a_valid_stabilizer_code() {
    let mask = |support: &[usize]| support.iter().fold(0u64, |m, q| m | (1 << q));
    let x_type = |support: &[usize]| PauliString {
        x: mask(support),
        z: 0,
    };
    let z_type = |support: &[usize]| PauliString {
        x: 0,
        z: mask(support),
    };
    for xs in SURFACE_X {
        for zs in SURFACE_Z {
            assert!(x_type(xs).commutes(&z_type(zs)), "{xs:?} {zs:?}");
        }
        assert!(x_type(xs).commutes(&z_type(&LOGICAL_Z)));
    }
    for zs in SURFACE_Z {
        assert!(z_type(zs).commutes(&x_type(&LOGICAL_X)));
    }
    assert!(!x_type(&LOGICAL_X).commutes(&z_type(&LOGICAL_Z)));
    // Each correction qubit sits in its own X-check and in no other.
    for (i, &fix) in SURFACE_X_FIX.iter().enumerate() {
        for (j, support) in SURFACE_X.iter().enumerate() {
            assert_eq!(support.contains(&fix), i == j);
        }
    }
}

#[test]
fn a_surface_code_round_reads_plus_one_and_an_error_flips_the_adjacent_checks() {
    let ctx = Ctx::new();
    let mut seen_first_round = std::collections::BTreeSet::new();
    for seed in 0..12 {
        // Encoded state, then a second round: every check reads +1, and none
        // of the eight outcomes is random.
        let mut c = Circuit::new(17, 24).unwrap();
        surface_encode(&mut c);
        surface_round(&mut c, 8);
        let out = stabilizer::run(&ctx, &c, &Options { seed: Some(seed) }).unwrap();
        let measured: Vec<_> = out.records.iter().filter(|r| !r.reset).collect();
        assert_eq!(measured.len(), 16);
        // First round: the X-checks of |0…0⟩ are coins, the Z-checks are not.
        assert!(measured[..4].iter().all(|r| !r.measurement.deterministic));
        assert!(measured[4..].iter().all(|r| r.measurement.deterministic));
        assert_eq!(out.clbits[4..16], [false; 12]);
        seen_first_round.insert(out.clbits[..4].to_vec());
        for support in SURFACE_X {
            assert_eq!(
                out.tableau
                    .expectation(&pauli_on(17, support, Pauli::X))
                    .unwrap(),
                1
            );
        }
        for support in SURFACE_Z {
            assert_eq!(
                out.tableau
                    .expectation(&pauli_on(17, support, Pauli::Z))
                    .unwrap(),
                1
            );
        }
        assert_eq!(
            out.tableau
                .expectation(&pauli_on(17, &LOGICAL_Z, Pauli::Z))
                .unwrap(),
            1
        );
        assert_eq!(
            out.tableau
                .expectation(&pauli_on(17, &LOGICAL_X, Pauli::X))
                .unwrap(),
            0
        );
    }
    assert!(
        seen_first_round.len() > 4,
        "the projection outcomes vary with the seed"
    );

    for q in 0..9 {
        for error in [Pauli::X, Pauli::Y, Pauli::Z] {
            let mut c = Circuit::new(17, 24).unwrap();
            surface_encode(&mut c);
            surface_round(&mut c, 8);
            c.gate(error_gate(error), &[q]).unwrap();
            surface_round(&mut c, 16);
            let out = stabilizer::run(&ctx, &c, &Options { seed: Some(9) }).unwrap();
            let mut expected = [false; 8];
            for i in 0..4 {
                expected[i] = SURFACE_X[i].contains(&q) && matches!(error, Pauli::Z | Pauli::Y);
                expected[4 + i] = SURFACE_Z[i].contains(&q) && matches!(error, Pauli::X | Pauli::Y);
            }
            assert_eq!(out.clbits[16..24], expected, "{error:?} on data qubit {q}");
            assert!(
                expected.iter().any(|&b| b),
                "every single error is detected"
            );
            let last_round = out.records.iter().filter(|r| !r.reset).skip(16);
            assert_eq!(last_round.clone().count(), 8);
            assert!(last_round.into_iter().all(|r| r.measurement.deterministic));
        }
    }
}

#[test]
fn a_surface_code_logical_operator_is_undetected_and_flips_the_logical_qubit() {
    let ctx = Ctx::new();
    let mut c = Circuit::new(17, 24).unwrap();
    surface_encode(&mut c);
    for q in LOGICAL_X {
        c.gate(Gate::X, &[q]).unwrap();
    }
    surface_round(&mut c, 8);
    let out = stabilizer::run(&ctx, &c, &Options { seed: Some(2) }).unwrap();
    assert_eq!(out.clbits[8..16], [false; 8]);
    assert_eq!(
        out.tableau
            .expectation(&pauli_on(17, &LOGICAL_Z, Pauli::Z))
            .unwrap(),
        -1
    );
}

/// The same encode-and-check circuit on the statevector backend — seventeen
/// qubits, which it can still hold — reads the same sixteen bits on one seed.
#[test]
fn the_surface_code_round_agrees_with_the_statevector_backend() {
    let ctx = Ctx::new();
    let mut c = Circuit::new(17, 24).unwrap();
    surface_encode(&mut c);
    c.gate(Gate::Y, &[4]).unwrap();
    surface_round(&mut c, 8);
    for seed in [0, 1] {
        let tableau = stabilizer::run(&ctx, &c, &Options { seed: Some(seed) }).unwrap();
        let dense = statevector::run(
            &ctx,
            &c,
            &statevector::Options {
                seed: Some(seed),
                ..statevector::Options::default()
            },
        )
        .unwrap();
        assert_eq!(tableau.clbits, dense.clbits);
        for generator in tableau.tableau.canonical_stabilizers().unwrap() {
            let value = dense
                .state
                .expectation(&generator.to_string_unsigned().unwrap())
                .unwrap();
            let signed = if generator.negative() { -value } else { value };
            assert!((signed - 1.0).abs() < 1e-10);
        }
    }
}

// ───────────────────────── large registers ─────────────────────────

fn ghz(ctx: &Ctx, n: usize) -> Tableau {
    let mut c = Circuit::new(n, 0).unwrap();
    c.gate(Gate::H, &[0]).unwrap();
    for q in 1..n {
        c.gate(Gate::Cx, &[q - 1, q]).unwrap();
    }
    stabilizer::run(ctx, &c, &Options::default())
        .unwrap()
        .tableau
}

/// A GHZ state on 1024 qubits: its stabilizer group in closed form, and the
/// perfect correlation of its measurement outcomes.
#[test]
fn a_thousand_qubit_ghz_state_has_its_known_stabilizers() {
    let ctx = Ctx::new();
    let n = 1024;
    let mut tableau = ghz(&ctx, n);
    let all: Vec<usize> = (0..n).collect();
    assert_eq!(
        tableau.expectation(&pauli_on(n, &all, Pauli::X)).unwrap(),
        1
    );
    assert_eq!(
        tableau.expectation(&pauli_on(n, &[0], Pauli::Z)).unwrap(),
        0
    );
    assert_eq!(
        tableau
            .expectation(&pauli_on(n, &[17, 900], Pauli::Z))
            .unwrap(),
        1
    );
    // n is a multiple of four, so Y⊗ⁿ = (iXZ)⊗ⁿ = X⊗ⁿ·Z⊗ⁿ and has value +1.
    assert_eq!(
        tableau.expectation(&pauli_on(n, &all, Pauli::Y)).unwrap(),
        1
    );

    // The canonical generators: X on everything, then Z_j Z_{n−1}.
    let canonical = tableau.canonical_stabilizers().unwrap();
    assert_eq!(canonical[0], pauli_on(n, &all, Pauli::X));
    for (j, generator) in canonical[1..].iter().enumerate() {
        assert_eq!(*generator, pauli_on(n, &[j, n - 1], Pauli::Z), "row {j}");
    }

    let mut rng = SplitMix64::new(77);
    let first = tableau.measure(511, &mut rng).unwrap();
    assert!(!first.deterministic);
    for q in (0..n).step_by(37) {
        let m = tableau.measure(q, &mut rng).unwrap();
        assert!(m.deterministic);
        assert_eq!(m.outcome, first.outcome);
    }
}

/// The ceiling itself: 4096 qubits.
#[test]
fn a_ghz_state_at_the_qubit_ceiling() {
    let ctx = Ctx::new();
    let n = MAX_QUBITS;
    let mut tableau = ghz(&ctx, n);
    let all: Vec<usize> = (0..n).collect();
    assert_eq!(
        tableau.expectation(&pauli_on(n, &all, Pauli::X)).unwrap(),
        1
    );
    assert_eq!(
        tableau
            .expectation(&pauli_on(n, &[0, n - 1], Pauli::Z))
            .unwrap(),
        1
    );
    assert_eq!(
        tableau
            .expectation(&pauli_on(n, &[n / 2], Pauli::Z))
            .unwrap(),
        0
    );
    let mut rng = SplitMix64::new(4);
    let first = tableau.measure(n - 1, &mut rng).unwrap();
    let other = tableau.measure(0, &mut rng).unwrap();
    assert!(!first.deterministic && other.deterministic);
    assert_eq!(first.outcome, other.outcome);
}
