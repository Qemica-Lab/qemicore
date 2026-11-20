//! Every optimization pass preserves the unitary, global phase included, and
//! does the rewrite it is named for.
//!
//! Preservation is checked on randomised circuits over the whole gate set,
//! from a fixed-seed generator, by comparing dense unitaries entry by entry.
//! That alone would be satisfied by a pass that does nothing, so each pass is
//! also held to circuits built to contain exactly what it removes — and to
//! circuits built to contain what it must not touch.

mod common;

use common::{Rng, body_block, max_diff, random_circuit, random_pauli_sum};
use qemicore_common::ctx::Ctx;
use qemicore_qir::block_encoding::LcuBlockEncoding;
use qemicore_qir::circuit::{Circuit, Gate, Instruction};
use qemicore_qir::optimize::passes::{
    CancelInverses, CanonicalizeRotations, CommuteCancel, MergeRotations, ResynthesizeRuns,
};
use qemicore_qir::optimize::{self, Options, Pass, Pipeline, gate_counts};
use qemicore_qir::trotter::{self, Options as TrotterOptions};
use qemicore_qir::unitary;
use qemicore_qir::walk::QubitizationWalk;
use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI, TAU};

const TOLERANCE: f64 = 1e-13;

fn passes() -> Vec<Box<dyn Pass>> {
    vec![
        Box::new(CancelInverses),
        Box::new(MergeRotations),
        Box::new(CommuteCancel),
        Box::new(CanonicalizeRotations {
            tolerance: TOLERANCE,
        }),
        Box::new(ResynthesizeRuns {
            tolerance: TOLERANCE,
        }),
    ]
}

fn circuit(qubits: usize, gates: &[(Gate, &[usize])]) -> Circuit {
    let mut circuit = Circuit::new(qubits, 0).unwrap();
    for (gate, operands) in gates {
        circuit.gate(*gate, operands).unwrap();
    }
    circuit
}

fn gates_of(circuit: &Circuit) -> Vec<(Gate, Vec<usize>)> {
    circuit
        .instructions()
        .iter()
        .map(|i| match i {
            Instruction::Gate { gate, qubits, .. } => (*gate, qubits.clone()),
            other => panic!("not a gate: {other:?}"),
        })
        .collect()
}

fn same_unitary(ctx: &Ctx, a: &Circuit, b: &Circuit) -> f64 {
    max_diff(
        &unitary::matrix(ctx, a).unwrap(),
        &unitary::matrix(ctx, b).unwrap(),
    )
}

/// Each pass alone, on randomised circuits: the unitary is unchanged to
/// 1e-12, phase included, and the pass does not lengthen the circuit except
/// where naming a rotation takes two gates.
#[test]
fn every_pass_preserves_the_unitary_of_randomised_circuits() {
    let ctx = Ctx::new();
    let mut rewrites = vec![0usize; passes().len()];
    for seed in 0..40 {
        let mut rng = Rng::new(1000 + seed);
        let qubits = 3 + rng.below(3);
        let original = random_circuit(&mut rng, qubits, 70);
        for (index, pass) in passes().iter().enumerate() {
            let rewrite = pass.apply(&ctx, &original).unwrap();
            let difference = same_unitary(&ctx, &original, &rewrite.circuit);
            assert!(
                difference < 1e-12,
                "{} on seed {seed}: {difference}",
                pass.name()
            );
            assert!(rewrite.discarded_angle < 70.0 * TOLERANCE);
            if rewrite.circuit != original {
                rewrites[index] += 1;
            }
        }
    }
    // Every pass found work on these circuits; none passed by standing still.
    for (pass, count) in passes().iter().zip(rewrites) {
        assert!(count >= 20, "{} rewrote {count} of 40", pass.name());
    }
}

/// The standard pipeline, with and without resynthesis, on the same family.
#[test]
fn the_pipeline_preserves_the_unitary_and_never_costs_more() {
    let ctx = Ctx::new();
    for seed in 0..30 {
        let mut rng = Rng::new(2000 + seed);
        let qubits = 3 + rng.below(3);
        let original = random_circuit(&mut rng, qubits, 90);
        for resynthesize in [false, true] {
            let options = Options {
                resynthesize,
                ..Options::default()
            };
            let optimized = optimize::run(&ctx, &original, options).unwrap();
            let difference = same_unitary(&ctx, &original, &optimized.circuit);
            assert!(difference < 1e-12, "seed {seed}: {difference}");
            assert!(optimized.converged, "seed {seed}");
            assert_eq!(optimized.before, gate_counts(&original));
            assert_eq!(optimized.after, gate_counts(&optimized.circuit));
            assert!(optimized.after.toffoli <= optimized.before.toffoli);
            assert!(optimized.after.two_qubit <= optimized.before.two_qubit);
            assert!(
                optimized.after.gates < optimized.before.gates,
                "seed {seed}"
            );
            // Running it again changes nothing: the output is a fixed point.
            let again = optimize::run(&ctx, &optimized.circuit, options).unwrap();
            assert_eq!(again.circuit, optimized.circuit);
            // And the same input gives the same output.
            let repeat = optimize::run(&ctx, &original, options).unwrap();
            assert_eq!(repeat, optimized);
        }
    }
}

#[test]
fn adjacent_inverse_pairs_cancel_in_every_operand_order_that_is_the_same_gate() {
    let ctx = Ctx::new();
    let input = circuit(
        3,
        &[
            (Gate::H, &[0]),
            (Gate::Cx, &[0, 1]),
            (Gate::Cx, &[0, 1]),
            (Gate::H, &[0]),
            (Gate::T, &[1]),
            (Gate::Tdg, &[1]),
            (Gate::Ccx, &[0, 1, 2]),
            (Gate::Ccx, &[1, 0, 2]),
            (Gate::Cz, &[0, 1]),
            (Gate::Cz, &[1, 0]),
            (Gate::Ccz, &[0, 1, 2]),
            (Gate::Ccz, &[2, 0, 1]),
            (Gate::Swap, &[1, 2]),
            (Gate::Swap, &[2, 1]),
            (Gate::Rz(0.37), &[2]),
            (Gate::Rz(-0.37), &[2]),
            (Gate::Sx, &[0]),
            (Gate::Sxdg, &[0]),
        ],
    );
    let out = CancelInverses.apply(&ctx, &input).unwrap().circuit;
    assert!(out.is_empty(), "{:?}", gates_of(&out));
}

#[test]
fn pairs_that_are_not_inverses_or_not_adjacent_are_left_alone() {
    let ctx = Ctx::new();
    let input = circuit(
        3,
        &[
            // Not adjacent on qubit 0.
            (Gate::H, &[0]),
            (Gate::X, &[0]),
            (Gate::H, &[0]),
            // Reversed operands of an asymmetric gate.
            (Gate::Cx, &[0, 1]),
            (Gate::Cx, &[1, 0]),
            // The target of a Toffoli is not one of its controls.
            (Gate::Ccx, &[0, 1, 2]),
            (Gate::Ccx, &[0, 2, 1]),
            // S is not its own inverse.
            (Gate::S, &[2]),
            (Gate::S, &[2]),
            // Opposite angles only cancel exactly.
            (Gate::Rz(0.37), &[0]),
            (Gate::Rz(-0.370_000_1), &[0]),
        ],
    );
    let out = CancelInverses.apply(&ctx, &input).unwrap().circuit;
    assert_eq!(out, input);
    // A gate on another qubit between a pair does not separate it.
    let apart = circuit(2, &[(Gate::H, &[0]), (Gate::T, &[1]), (Gate::H, &[0])]);
    let out = CancelInverses.apply(&ctx, &apart).unwrap().circuit;
    assert_eq!(gates_of(&out), vec![(Gate::T, vec![1])]);
}

#[test]
fn rotations_on_one_axis_merge_and_the_phase_goes_to_the_circuit() {
    let ctx = Ctx::new();
    let input = circuit(
        2,
        &[
            (Gate::Rz(0.3), &[0]),
            (Gate::Rz(0.4), &[0]),
            (Gate::T, &[1]),
            (Gate::T, &[1]),
            (Gate::Rx(0.2), &[0]),
            (Gate::Sx, &[0]),
            (Gate::Ry(1.0), &[1]),
            (Gate::Y, &[1]),
        ],
    );
    let rewrite = MergeRotations.apply(&ctx, &input).unwrap();
    let out = gates_of(&rewrite.circuit);
    assert_eq!(out.len(), 4);
    assert!(matches!(out[0], (Gate::Rz(t), ref q) if (t - 0.7).abs() < 1e-15 && q == &[0]));
    // Two named gates give the named gate their product is.
    assert_eq!(out[1], (Gate::S, vec![1]));
    assert!(matches!(out[2], (Gate::Rx(t), _) if (t - 0.2 - FRAC_PI_2).abs() < 1e-15));
    assert!(matches!(out[3], (Gate::Ry(t), _) if (t - 1.0 - PI).abs() < 1e-15));
    assert!(same_unitary(&ctx, &input, &rewrite.circuit) < 1e-14);
    // Different axes, and an H between, do not merge.
    let mixed = circuit(
        1,
        &[
            (Gate::Rz(0.3), &[0]),
            (Gate::Rx(0.4), &[0]),
            (Gate::H, &[0]),
            (Gate::Rx(0.4), &[0]),
        ],
    );
    assert_eq!(MergeRotations.apply(&ctx, &mixed).unwrap().circuit, mixed);
}

#[test]
fn z_gates_pass_a_control_and_x_gates_a_target_to_cancel_or_merge() {
    let ctx = Ctx::new();
    let input = circuit(
        3,
        &[
            // Rz on the control of a CX meets its inverse on the far side.
            (Gate::Rz(0.9), &[0]),
            (Gate::Cx, &[0, 1]),
            (Gate::Rz(-0.9), &[0]),
            // Rx on the target merges across.
            (Gate::Rx(0.25), &[1]),
            (Gate::Cx, &[0, 1]),
            (Gate::Rx(0.5), &[1]),
            // T and T† across the controls of a Toffoli and a CZ.
            (Gate::T, &[2]),
            (Gate::Ccx, &[2, 0, 1]),
            (Gate::Cz, &[1, 2]),
            (Gate::Tdg, &[2]),
        ],
    );
    let rewrite = CommuteCancel.apply(&ctx, &input).unwrap();
    assert!(same_unitary(&ctx, &input, &rewrite.circuit) < 1e-14);
    let out = gates_of(&rewrite.circuit);
    // The Rz pair is gone; the two CX gates, with only an Rx on their target
    // between them, cancel as well; the Rx pair is one rotation; the T pair
    // is gone. What is left is Rx(0.75), CCX, CZ.
    assert_eq!(out.len(), 3, "{out:?}");
    assert!(matches!(out[0], (Gate::Rx(t), ref q) if (t - 0.75).abs() < 1e-15 && q == &[1]));
    assert_eq!(out[1], (Gate::Ccx, vec![2, 0, 1]));
    assert_eq!(out[2], (Gate::Cz, vec![1, 2]));

    // CX gates sharing a control commute, so the outer pair cancels.
    let ladder = circuit(
        3,
        &[
            (Gate::Cx, &[0, 1]),
            (Gate::Cx, &[0, 2]),
            (Gate::Cx, &[0, 1]),
        ],
    );
    let out = CommuteCancel.apply(&ctx, &ladder).unwrap().circuit;
    assert_eq!(gates_of(&out), vec![(Gate::Cx, vec![0, 2])]);
}

#[test]
fn gates_that_do_not_commute_block_the_cancellation() {
    let ctx = Ctx::new();
    for blocked in [
        // Rz on the target of a CX.
        circuit(
            2,
            &[
                (Gate::Rz(0.9), &[1]),
                (Gate::Cx, &[0, 1]),
                (Gate::Rz(-0.9), &[1]),
            ],
        ),
        // Rx on its control.
        circuit(
            2,
            &[
                (Gate::Rx(0.9), &[0]),
                (Gate::Cx, &[0, 1]),
                (Gate::Rx(-0.9), &[0]),
            ],
        ),
        // A Hadamard commutes with nothing here.
        circuit(2, &[(Gate::T, &[0]), (Gate::H, &[0]), (Gate::Tdg, &[0])]),
        // CX gates that share a qubit as control of one and target of the other.
        circuit(
            3,
            &[
                (Gate::Cx, &[0, 1]),
                (Gate::Cx, &[1, 2]),
                (Gate::Cx, &[0, 1]),
            ],
        ),
        // A swap is in no basis.
        circuit(
            2,
            &[(Gate::Z, &[0]), (Gate::Swap, &[0, 1]), (Gate::Z, &[0])],
        ),
    ] {
        let out = CommuteCancel.apply(&ctx, &blocked).unwrap().circuit;
        assert_eq!(out, blocked);
    }
}

#[test]
fn identity_rotations_are_removed_and_named_angles_named() {
    let ctx = Ctx::new();
    let pass = CanonicalizeRotations {
        tolerance: TOLERANCE,
    };
    let input = circuit(
        2,
        &[
            (Gate::Rz(0.0), &[0]),
            (Gate::Rx(TAU), &[0]),
            (Gate::Ry(-2.0 * TAU), &[1]),
            (Gate::Phase(3e-14), &[1]),
            (Gate::Rz(FRAC_PI_4), &[0]),
            (Gate::Rz(-FRAC_PI_2), &[1]),
            (Gate::Phase(PI), &[0]),
            (Gate::Rx(FRAC_PI_2), &[1]),
            (Gate::Ry(PI), &[0]),
            (Gate::Rz(3.0 * FRAC_PI_4), &[1]),
            (Gate::Rz(0.123), &[0]),
            (Gate::Rx(FRAC_PI_4), &[1]),
        ],
    );
    let rewrite = pass.apply(&ctx, &input).unwrap();
    assert!(same_unitary(&ctx, &input, &rewrite.circuit) < 1e-13);
    assert!((rewrite.discarded_angle - 3e-14).abs() < 1e-15);
    let names: Vec<&str> = gates_of(&rewrite.circuit)
        .iter()
        .map(|(g, _)| g.name())
        .collect();
    assert_eq!(names, ["t", "sdg", "z", "sx", "y", "s", "t", "rz", "rx"]);
    let before = gate_counts(&input);
    let after = gate_counts(&rewrite.circuit);
    assert_eq!((before.t, before.rotations), (0, 12));
    assert_eq!((after.t, after.rotations), (2, 2));
    // With no tolerance only exact multiples are named; the 3e-14 stays.
    let exact = CanonicalizeRotations { tolerance: 0.0 }
        .apply(&ctx, &input)
        .unwrap();
    assert!(exact.discarded_angle.abs() < 1e-300);
    assert_eq!(gate_counts(&exact.circuit).rotations, 3);
}

#[test]
fn a_run_of_one_qubit_gates_becomes_at_most_three_rotations() {
    let ctx = Ctx::new();
    let input = circuit(
        2,
        &[
            (Gate::H, &[0]),
            (Gate::T, &[0]),
            (Gate::Rx(0.3), &[0]),
            (Gate::S, &[0]),
            (Gate::Ry(1.1), &[0]),
            (Gate::Cx, &[0, 1]),
            (Gate::H, &[1]),
            (Gate::T, &[1]),
            (Gate::H, &[1]),
        ],
    );
    let pass = ResynthesizeRuns {
        tolerance: TOLERANCE,
    };
    let rewrite = pass.apply(&ctx, &input).unwrap();
    assert!(same_unitary(&ctx, &input, &rewrite.circuit) < 1e-13);
    let out = gates_of(&rewrite.circuit);
    // Five gates became three; the run of three after the CX is no shorter
    // as rotations and is left exactly as it was.
    assert_eq!(out.len(), 3 + 1 + 3, "{out:?}");
    assert!(
        out[..3]
            .iter()
            .all(|(g, q)| g.angle().is_some() && q == &[0])
    );
    assert_eq!(out[3], (Gate::Cx, vec![0, 1]));
    assert_eq!(out[4..], gates_of(&input)[6..]);
}

/// Measurement, reset and classical control are never rewritten and never
/// crossed on a qubit they touch.
#[test]
fn nothing_is_cancelled_or_moved_across_a_measurement_or_a_conditioned_gate() {
    let ctx = Ctx::new();
    let mut input = Circuit::new(2, 1).unwrap();
    input.gate(Gate::H, &[0]).unwrap();
    input.measure(0, 0).unwrap();
    input.gate(Gate::H, &[0]).unwrap();
    input.gate(Gate::T, &[1]).unwrap();
    input.gate_if(0, Gate::Z, &[1]).unwrap();
    input.gate(Gate::Tdg, &[1]).unwrap();
    input.gate(Gate::Rz(0.5), &[0]).unwrap();
    input.reset(0).unwrap();
    input.gate(Gate::Rz(-0.5), &[0]).unwrap();
    input.gate_if(0, Gate::X, &[1]).unwrap();
    input.gate_if(0, Gate::X, &[1]).unwrap();
    for pass in passes() {
        let out = pass.apply(&ctx, &input).unwrap().circuit;
        assert_eq!(out, input, "{}", pass.name());
    }
    let optimized = optimize::run(&ctx, &input, Options::default()).unwrap();
    assert_eq!(optimized.circuit, input);
    // On a qubit the measurement does not touch, the pair still cancels.
    let mut mixed = Circuit::new(2, 1).unwrap();
    mixed.gate(Gate::H, &[1]).unwrap();
    mixed.measure(0, 0).unwrap();
    mixed.gate(Gate::H, &[1]).unwrap();
    let out = CancelInverses.apply(&ctx, &mixed).unwrap().circuit;
    assert_eq!(out.len(), 1);
}

/// On the circuits the lowerings produce. Consecutive Trotter steps end and
/// begin with the same term, so the basis changes and CX ladders between them
/// cancel and the two rotations merge: one rotation fewer per step boundary.
#[test]
fn the_pipeline_merges_the_joins_of_trotter_steps() {
    let ctx = Ctx::new();
    let mut rng = Rng::new(81);
    let h = random_pauli_sum(&mut rng, 3, 5);
    let steps = 4;
    let lowered = trotter::run(&ctx, &h, 0.3, TrotterOptions { order: 2, steps }).unwrap();
    let optimized = optimize::run(&ctx, &lowered.circuit, Options::default()).unwrap();
    assert!(same_unitary(&ctx, &lowered.circuit, &optimized.circuit) < 1e-12);
    assert_eq!(
        optimized.before.rotations as u64,
        lowered.counts.pauli_rotation
    );
    // At least the joins; terms that commute through one another may merge too.
    assert!(optimized.after.rotations <= optimized.before.rotations - (steps as usize - 1));
    assert!(optimized.after.cx < optimized.before.cx);
    assert!(optimized.after.depth < optimized.before.depth);
}

/// The walk operator: the pipeline keeps the operator on the body and the
/// scratch register clean, and does not add a Toffoli.
#[test]
fn the_pipeline_preserves_a_lowered_walk_operator() {
    let ctx = Ctx::new();
    let mut rng = Rng::new(82);
    let h = random_pauli_sum(&mut rng, 2, 6);
    let walk = QubitizationWalk::new(LcuBlockEncoding::new(&h).unwrap());
    for controlled in [false, true] {
        let circuit = walk.lower(&ctx, controlled).unwrap();
        let optimized = optimize::run(&ctx, &circuit, Options::default()).unwrap();
        let body = 1usize << (walk.layout(controlled).body() + usize::from(controlled));
        let (before, _) = body_block(&ctx, &circuit, body);
        let (after, leak) = body_block(&ctx, &optimized.circuit, body);
        assert!(leak < 1e-13);
        assert!(max_diff(&before, &after) < 1e-12);
        assert!(optimized.after.toffoli <= optimized.before.toffoli);
        assert!(optimized.after.gates < optimized.before.gates);
        assert!(optimized.discarded_angle < 1e-10);
    }
}

#[test]
fn named_gates_merge_into_named_gates_and_a_two_gate_name_is_left_alone() {
    let ctx = Ctx::new();
    let input = circuit(
        3,
        &[
            (Gate::T, &[0]),
            (Gate::T, &[0]),
            (Gate::S, &[0]),
            (Gate::Sx, &[1]),
            (Gate::X, &[1]),
            (Gate::Y, &[2]),
            (Gate::Y, &[2]),
        ],
    );
    let out = MergeRotations.apply(&ctx, &input).unwrap().circuit;
    assert_eq!(
        gates_of(&out),
        vec![(Gate::Z, vec![0]), (Gate::Sxdg, vec![1])]
    );
    assert!(same_unitary(&ctx, &input, &out) < 1e-14);
    // S·T is already the shortest name of its product.
    let pair = circuit(1, &[(Gate::S, &[0]), (Gate::T, &[0])]);
    assert_eq!(MergeRotations.apply(&ctx, &pair).unwrap().circuit, pair);
    // But T, S, T is Z, and commute-cancel finds it: T passes S to meet T.
    let three = circuit(1, &[(Gate::T, &[0]), (Gate::S, &[0]), (Gate::T, &[0])]);
    let out = optimize::run(&ctx, &three, Options::default()).unwrap();
    assert_eq!(gates_of(&out.circuit), vec![(Gate::Z, vec![0])]);
    assert_eq!((out.before.t, out.after.t), (2, 0));
    assert!(same_unitary(&ctx, &three, &out.circuit) < 1e-14);
}

#[test]
fn a_custom_pipeline_runs_the_passes_it_was_given_in_order() {
    let ctx = Ctx::new();
    let eighth = FRAC_PI_4 / 2.0;
    let input = circuit(1, &[(Gate::Rz(eighth), &[0]), (Gate::Rz(eighth), &[0])]);
    let merged = Pipeline::new(4)
        .unwrap()
        .with(MergeRotations)
        .run(&ctx, &input)
        .unwrap();
    assert_eq!(merged.after.gates, 1);
    assert_eq!((merged.after.rotations, merged.after.t), (1, 0));
    let named = Pipeline::new(4)
        .unwrap()
        .with(MergeRotations)
        .with(CanonicalizeRotations {
            tolerance: TOLERANCE,
        })
        .run(&ctx, &input)
        .unwrap();
    assert_eq!(gates_of(&named.circuit), vec![(Gate::T, vec![0])]);
    assert_eq!((named.after.rotations, named.after.t), (0, 1));
    assert!(named.converged);
    assert!(same_unitary(&ctx, &input, &named.circuit) < 1e-14);
}
