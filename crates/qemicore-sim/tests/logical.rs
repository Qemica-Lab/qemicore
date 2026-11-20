//! Logical-level execution: the lowering of rotations against the statevector
//! backend's own rotations, resource traces against circuits counted by hand,
//! and arithmetic circuits against integer arithmetic.

use std::f64::consts::{FRAC_PI_2, FRAC_PI_4};

use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_ops::complex::distance;
use qemicore_qir::circuit::{Circuit, Gate};
use qemicore_sim::logical::{self, ANGLE_TOLERANCE, Backend, FinalState, Options};
use qemicore_sim::{statevector, synthesis};

fn dense(output: &logical::Output) -> &statevector::Statevector {
    match &output.state {
        FinalState::Statevector(state) => state,
        FinalState::Stabilizer(_) => panic!("expected the statevector backend"),
    }
}

/// Every multiple of `π/4` from `−9` to `17`, for each rotation: the lowered
/// program produces the amplitudes the rotation itself does, global phase
/// included, and costs one `T` exactly when the multiple is odd.
#[test]
fn rotations_by_multiples_of_a_quarter_pi_lower_exactly() {
    let ctx = Ctx::new();
    for k in -9_i32..=17 {
        let theta = f64::from(k) * FRAC_PI_4;
        for rotation in [
            Gate::Rx(theta),
            Gate::Ry(theta),
            Gate::Rz(theta),
            Gate::Phase(theta),
        ] {
            // A non-stabilizer state from Clifford+T gates, then the rotation.
            let mut c = Circuit::new(2, 0).unwrap();
            c.gate(Gate::H, &[0]).unwrap();
            c.gate(Gate::T, &[0]).unwrap();
            c.gate(Gate::Cx, &[0, 1]).unwrap();
            c.gate(Gate::H, &[1]).unwrap();
            c.gate(Gate::T, &[1]).unwrap();
            c.gate(Gate::H, &[1]).unwrap();
            c.gate(rotation, &[1]).unwrap();
            c.add_global_phase(0.2).unwrap();
            let reference = statevector::run(&ctx, &c, &statevector::Options::default()).unwrap();
            let out = logical::run(&ctx, &c, &Options::default()).unwrap();
            let error = distance(dense(&out).amplitudes(), reference.state.amplitudes());
            assert!(error < 1e-14, "{rotation:?}: {error:e}");
            assert_eq!(out.trace.rotations_lowered, 1);
            assert!(out.trace.largest_angle_snap < 1e-14);
            assert_eq!(out.trace.t_count, 2 + usize::from(k.rem_euclid(2) == 1));
            // The lowered program holds no rotation.
            assert_eq!(out.program.count(|g| g.angle().is_some()), 0);
        }
    }
}

#[test]
fn other_rotations_are_refused_by_name_and_the_tolerance_is_enforced() {
    let ctx = Ctx::new();
    let program = |gate: Gate| {
        let mut c = Circuit::new(1, 0).unwrap();
        c.gate(gate, &[0]).unwrap();
        c
    };
    for (gate, name) in [
        (Gate::Rz(0.3), "rz"),
        (Gate::Rx(1.0), "rx"),
        (Gate::Ry(FRAC_PI_4 / 2.0), "ry"),
        (Gate::Phase(FRAC_PI_4 + 1e-9), "p"),
    ] {
        let err = logical::run(&ctx, &program(gate), &Options::default()).unwrap_err();
        match &err {
            QError::Unsupported { what, hint } => {
                assert!(what.contains(&format!("{name}(")), "{what}");
                assert!(hint.as_deref().unwrap().contains("π/4"));
            }
            other => panic!("{other}"),
        }
    }
    // Inside the tolerance the angle is taken as the multiple, and the
    // deviation is reported.
    let near = program(Gate::Phase(FRAC_PI_4 + 1e-13));
    let trace = logical::resources(&near, ANGLE_TOLERANCE).unwrap();
    assert_eq!(trace.t_count, 1);
    assert!((trace.largest_angle_snap - 1e-13).abs() < 1e-15);
    // A wider tolerance admits what the default refuses, and says by how much.
    let loose = program(Gate::Phase(FRAC_PI_4 + 1e-9));
    assert!(logical::resources(&loose, ANGLE_TOLERANCE).is_err());
    let trace = logical::resources(&loose, 1e-8).unwrap();
    assert!((trace.largest_angle_snap - 1e-9).abs() < 1e-12);
    // The tolerance itself must make the nearest multiple unique.
    for bad in [-1e-12, FRAC_PI_4 / 2.0, f64::NAN, f64::INFINITY] {
        assert!(matches!(
            logical::resources(&near, bad),
            Err(QError::InvalidInput { .. })
        ));
    }
}

#[test]
fn a_conditioned_rotation_with_a_branch_phase_is_refused() {
    let mut c = Circuit::new(1, 1).unwrap();
    c.gate(Gate::H, &[0]).unwrap();
    c.measure(0, 0).unwrap();
    c.gate_if(0, Gate::Rz(FRAC_PI_2), &[0]).unwrap();
    let err = logical::resources(&c, ANGLE_TOLERANCE).unwrap_err();
    assert!(
        matches!(&err, QError::Unsupported { what, .. } if what.contains("conditioned")),
        "{err}"
    );
    // A conditioned Phase carries no such phase and lowers to a conditioned S.
    let mut c = Circuit::new(1, 1).unwrap();
    c.gate(Gate::H, &[0]).unwrap();
    c.measure(0, 0).unwrap();
    c.gate_if(0, Gate::Phase(FRAC_PI_2), &[0]).unwrap();
    let lowered = logical::lower(&c, ANGLE_TOLERANCE).unwrap();
    assert_eq!(
        lowered.program.instructions()[2],
        qemicore_qir::Instruction::Gate {
            gate: Gate::S,
            qubits: vec![0],
            condition: Some(0)
        }
    );
}

/// The seven-`T` Toffoli of Nielsen and Chuang, Fig. 4.9, on controls
/// `a`, `b` and target `c`.
fn toffoli_from_t(circuit: &mut Circuit, a: usize, b: usize, c: usize) {
    let steps: [(Gate, &[usize]); 15] = [
        (Gate::H, &[c]),
        (Gate::Cx, &[b, c]),
        (Gate::Tdg, &[c]),
        (Gate::Cx, &[a, c]),
        (Gate::T, &[c]),
        (Gate::Cx, &[b, c]),
        (Gate::Tdg, &[c]),
        (Gate::Cx, &[a, c]),
        (Gate::T, &[b]),
        (Gate::T, &[c]),
        (Gate::H, &[c]),
        (Gate::Cx, &[a, b]),
        (Gate::T, &[a]),
        (Gate::Tdg, &[b]),
        (Gate::Cx, &[a, b]),
    ];
    for (gate, operands) in steps {
        circuit.gate(gate, operands).unwrap();
    }
}

/// The Toffoli decomposition, counted by hand: seven `T`, two `H` and six
/// `CX`; under the layering rule the target collects `T` layers 1–4 and the
/// controls reach layer 4 through the `CX` that follow, so the T depth is 4;
/// the longest chain of instructions is 11. And it *is* a Toffoli: the same
/// amplitudes as `Ccx` on every basis state and on a superposition.
#[test]
fn the_seven_t_toffoli_has_its_hand_counted_trace_and_is_a_toffoli() {
    let ctx = Ctx::new();
    let mut c = Circuit::new(3, 0).unwrap();
    toffoli_from_t(&mut c, 0, 1, 2);
    let trace = logical::resources(&c, ANGLE_TOLERANCE).unwrap();
    assert_eq!(trace.t_count, 7);
    assert_eq!(trace.toffoli_count, 0);
    assert_eq!(trace.clifford_count, 8);
    assert_eq!(trace.t_depth, 4);
    assert_eq!(trace.toffoli_depth, 0);
    assert_eq!(trace.logical_depth, 11);
    assert_eq!(trace.peak_live_qubits, 3);
    assert_eq!((trace.measurement_count, trace.reset_count), (0, 0));

    let mut native = Circuit::new(3, 0).unwrap();
    native.gate(Gate::Ccx, &[0, 1, 2]).unwrap();
    let native_trace = logical::resources(&native, ANGLE_TOLERANCE).unwrap();
    assert_eq!((native_trace.t_count, native_trace.toffoli_count), (0, 1));
    assert_eq!((native_trace.t_depth, native_trace.toffoli_depth), (0, 1));

    for prefix in 0..9 {
        let mut prepare = Circuit::new(3, 0).unwrap();
        if prefix == 8 {
            for q in 0..3 {
                prepare.gate(Gate::H, &[q]).unwrap();
                prepare.gate(Gate::T, &[q]).unwrap();
            }
        } else {
            for q in 0..3 {
                if prefix >> q & 1 == 1 {
                    prepare.gate(Gate::X, &[q]).unwrap();
                }
            }
        }
        let mut with_t = prepare.clone();
        with_t.append(&c).unwrap();
        let mut with_ccx = prepare;
        with_ccx.append(&native).unwrap();
        let a = logical::run(&ctx, &with_t, &Options::default()).unwrap();
        let b = logical::run(&ctx, &with_ccx, &Options::default()).unwrap();
        let error = distance(dense(&a).amplitudes(), dense(&b).amplitudes());
        assert!(error < 1e-14, "prefix {prefix}: {error:e}");
    }
}

/// The ripple-carry adder of Cuccaro, Draper, Kutin and Moulton
/// (arXiv:quant-ph/0410184), in its plain MAJ/UMA form: `b ← a + b`, the carry
/// into `z`. Qubit 0 is the borrowed carry, `a_i` is qubit `1 + 2i`, `b_i` is
/// qubit `2 + 2i`, `z` is the last.
fn ripple_adder(n: usize, toffoli: &dyn Fn(&mut Circuit, usize, usize, usize)) -> Circuit {
    let a = |i: usize| 1 + 2 * i;
    let b = |i: usize| 2 + 2 * i;
    let z = 2 * n + 1;
    let mut c = Circuit::new(2 * n + 2, 0).unwrap();
    let carry = |i: usize| if i == 0 { 0 } else { a(i - 1) };
    for i in 0..n {
        // MAJ: a_i becomes the carry out of position i.
        c.gate(Gate::Cx, &[a(i), b(i)]).unwrap();
        c.gate(Gate::Cx, &[a(i), carry(i)]).unwrap();
        toffoli(&mut c, carry(i), b(i), a(i));
    }
    c.gate(Gate::Cx, &[a(n - 1), z]).unwrap();
    for i in (0..n).rev() {
        // UMA: undo the majority and leave the sum bit in b_i.
        toffoli(&mut c, carry(i), b(i), a(i));
        c.gate(Gate::Cx, &[a(i), carry(i)]).unwrap();
        c.gate(Gate::Cx, &[carry(i), b(i)]).unwrap();
    }
    c
}

fn native_toffoli(c: &mut Circuit, a: usize, b: usize, t: usize) {
    c.gate(Gate::Ccx, &[a, b, t]).unwrap();
}

/// The adder's trace, counted by hand — `n` MAJ and `n` UMA blocks of one
/// Toffoli and two `CX` each, and one `CX` for the carry: `2n` Toffolis and
/// `4n + 1` Cliffords, every Toffoli waiting for the one before it — and its
/// output, against integer addition on every pair of three-bit inputs.
#[test]
fn the_ripple_carry_adder_has_its_hand_counted_trace_and_adds() {
    let ctx = Ctx::new();
    for n in 1..=4 {
        let trace = logical::resources(&ripple_adder(n, &native_toffoli), ANGLE_TOLERANCE).unwrap();
        assert_eq!(trace.toffoli_count, 2 * n);
        assert_eq!(trace.clifford_count, 4 * n + 1);
        assert_eq!(trace.t_count, 0);
        assert_eq!(trace.toffoli_depth, 2 * n);
        assert_eq!(trace.t_depth, 0);
        assert_eq!(trace.peak_live_qubits, 2 * n + 2);
    }
    // One bit, instruction by instruction: seven in a single chain.
    let one = logical::resources(&ripple_adder(1, &native_toffoli), ANGLE_TOLERANCE).unwrap();
    assert_eq!(one.logical_depth, 7);

    let n = 3;
    let adder = ripple_adder(n, &native_toffoli);
    for x in 0..1usize << n {
        for y in 0..1usize << n {
            let mut c = Circuit::new(2 * n + 2, 0).unwrap();
            let mut prepared = 0;
            for i in 0..n {
                if x >> i & 1 == 1 {
                    c.gate(Gate::X, &[1 + 2 * i]).unwrap();
                    prepared += 1;
                }
                if y >> i & 1 == 1 {
                    c.gate(Gate::X, &[2 + 2 * i]).unwrap();
                    prepared += 1;
                }
            }
            c.append(&adder).unwrap();
            let out = logical::run(&ctx, &c, &Options::default()).unwrap();
            assert_eq!(out.trace.toffoli_count, 2 * n);
            assert_eq!(out.trace.clifford_count, 4 * n + 1 + prepared);
            let amplitudes = dense(&out).amplitudes();
            let index = amplitudes
                .iter()
                .position(|z| (z.abs() - 1.0).abs() < 1e-12)
                .expect("a basis state");
            let bit = |q: usize| index >> q & 1;
            let a_out = (0..n).fold(0, |acc, i| acc | (bit(1 + 2 * i) << i));
            let sum = (0..n).fold(bit(2 * n + 1) << n, |acc, i| acc | (bit(2 + 2 * i) << i));
            assert_eq!(sum, x + y, "{x} + {y}");
            assert_eq!(a_out, x, "the addend is restored");
            assert_eq!(bit(0), 0, "the borrowed carry is returned");
        }
    }
}

/// The same adder with every Toffoli expanded into seven `T`: `14n` T gates
/// and no Toffoli, and — on a superposition of all inputs — the same state.
#[test]
fn the_adder_compiled_to_clifford_plus_t_is_the_same_unitary() {
    let ctx = Ctx::new();
    let n = 3;
    let mut prepare = Circuit::new(2 * n + 2, 0).unwrap();
    for q in 1..=2 * n {
        prepare.gate(Gate::H, &[q]).unwrap();
        prepare.gate(Gate::T, &[q]).unwrap();
    }
    let mut with_ccx = prepare.clone();
    with_ccx.append(&ripple_adder(n, &native_toffoli)).unwrap();
    let mut with_t = prepare;
    with_t.append(&ripple_adder(n, &toffoli_from_t)).unwrap();
    let a = logical::run(&ctx, &with_ccx, &Options::default()).unwrap();
    let b = logical::run(&ctx, &with_t, &Options::default()).unwrap();
    assert_eq!((a.trace.t_count, a.trace.toffoli_count), (2 * n, 2 * n));
    assert_eq!(
        (b.trace.t_count, b.trace.toffoli_count),
        (2 * n + 14 * n, 0)
    );
    let error = distance(dense(&a).amplitudes(), dense(&b).amplitudes());
    assert!(error < 1e-12, "{error:e}");
}

/// T depth under the layering rule, on cases small enough to do in the head.
#[test]
fn t_depth_follows_the_stated_layering_rule() {
    let depth = |build: &dyn Fn(&mut Circuit)| {
        let mut c = Circuit::new(3, 1).unwrap();
        build(&mut c);
        logical::resources(&c, ANGLE_TOLERANCE).unwrap()
    };
    // Three T gates on three qubits are one layer.
    let parallel = depth(&|c| {
        for q in 0..3 {
            c.gate(Gate::T, &[q]).unwrap();
        }
    });
    assert_eq!(
        (parallel.t_count, parallel.t_depth, parallel.logical_depth),
        (3, 1, 1)
    );
    // Three on one qubit are three.
    let serial = depth(&|c| {
        c.gate(Gate::T, &[0]).unwrap();
        c.gate(Gate::T, &[0]).unwrap();
        c.gate(Gate::Tdg, &[0]).unwrap();
    });
    assert_eq!((serial.t_count, serial.t_depth), (3, 3));
    // A CX carries the dependency from one qubit to the other…
    let chained = depth(&|c| {
        c.gate(Gate::T, &[0]).unwrap();
        c.gate(Gate::Cx, &[0, 1]).unwrap();
        c.gate(Gate::T, &[1]).unwrap();
    });
    assert_eq!(chained.t_depth, 2);
    // …and one that does not touch the first qubit carries nothing.
    let independent = depth(&|c| {
        c.gate(Gate::T, &[0]).unwrap();
        c.gate(Gate::Cx, &[1, 2]).unwrap();
        c.gate(Gate::T, &[1]).unwrap();
    });
    assert_eq!(independent.t_depth, 1);
    // Feed-forward orders a conditioned T after the measurement it reads.
    let fed_forward = depth(&|c| {
        c.gate(Gate::T, &[0]).unwrap();
        c.measure(0, 0).unwrap();
        c.gate_if(0, Gate::T, &[1]).unwrap();
    });
    assert_eq!(fed_forward.t_depth, 2);
    assert_eq!(
        (fed_forward.measurement_count, fed_forward.conditioned_count),
        (1, 1)
    );
    // Sixteen T's on one qubit, written as rotations: Phase(π/4) is a T.
    let rotations = depth(&|c| {
        for _ in 0..16 {
            c.gate(Gate::Phase(FRAC_PI_4), &[2]).unwrap();
        }
    });
    assert_eq!((rotations.t_count, rotations.t_depth), (16, 16));
    assert_eq!(rotations.rotations_lowered, 16);
}

/// Peak live qubits, position by position. With the reset, qubit 1 has two
/// lifetimes (positions 1–2 and 5–8) and no more than two qubits are ever
/// live; without it qubit 1 is live from 1 to 7 and overlaps qubits 0 and 2.
#[test]
fn peak_live_qubits_counts_a_reset_ancilla_once_per_lifetime() {
    let build = |reuse: bool| {
        let mut c = Circuit::new(4, 1).unwrap();
        c.gate(Gate::H, &[0]).unwrap(); // 0
        c.gate(Gate::Cx, &[0, 1]).unwrap(); // 1
        c.measure(1, 0).unwrap(); // 2
        c.gate(Gate::H, &[2]).unwrap(); // 3
        c.gate(Gate::Cx, &[0, 2]).unwrap(); // 4
        if reuse {
            c.reset(1).unwrap(); // 5
        }
        c.gate(Gate::Cx, &[2, 1]).unwrap();
        c.gate(Gate::H, &[3]).unwrap();
        c.gate(Gate::Cx, &[3, 1]).unwrap();
        logical::resources(&c, ANGLE_TOLERANCE).unwrap()
    };
    let reused = build(true);
    assert_eq!(reused.peak_live_qubits, 2);
    assert_eq!(reused.reset_count, 1);
    assert_eq!(build(false).peak_live_qubits, 3);
    assert_eq!(reused.qubits, 4);
    // A qubit never touched is never live.
    let empty = logical::resources(&Circuit::new(5, 0).unwrap(), ANGLE_TOLERANCE).unwrap();
    assert_eq!(empty.peak_live_qubits, 0);
}

/// Magic-state injection, the pattern that makes `T` fault-tolerant: an
/// ancilla in `T|+⟩`, a `CX` from the data qubit, a measurement, and an `S`
/// when it reads `1`. On both branches the data qubit ends in `T|ψ⟩`.
#[test]
fn magic_state_injection_applies_a_t_gate_on_both_branches() {
    let ctx = Ctx::new();
    let mut direct = Circuit::new(1, 0).unwrap();
    direct.gate(Gate::H, &[0]).unwrap();
    direct.gate(Gate::S, &[0]).unwrap();
    direct.gate(Gate::H, &[0]).unwrap();
    direct.gate(Gate::T, &[0]).unwrap();
    direct.gate(Gate::H, &[0]).unwrap();
    direct.gate(Gate::T, &[0]).unwrap();
    let reference = statevector::run(&ctx, &direct, &statevector::Options::default())
        .unwrap()
        .state;

    let mut injected = Circuit::new(2, 1).unwrap();
    injected.gate(Gate::H, &[0]).unwrap();
    injected.gate(Gate::S, &[0]).unwrap();
    injected.gate(Gate::H, &[0]).unwrap();
    injected.gate(Gate::T, &[0]).unwrap();
    injected.gate(Gate::H, &[0]).unwrap();
    // The magic state, and its consumption.
    injected.gate(Gate::H, &[1]).unwrap();
    injected.gate(Gate::T, &[1]).unwrap();
    injected.gate(Gate::Cx, &[0, 1]).unwrap();
    injected.measure(1, 0).unwrap();
    injected.gate_if(0, Gate::S, &[0]).unwrap();
    injected.reset(1).unwrap();

    let mut branches = [false; 2];
    for seed in 0..16 {
        let options = Options {
            seed: Some(seed),
            ..Options::default()
        };
        let out = logical::run(&ctx, &injected, &options).unwrap();
        branches[usize::from(out.clbits[0])] = true;
        // Qubit 1 is back in |0⟩, so the low two amplitudes are the data qubit.
        let amplitudes = dense(&out).amplitudes();
        let overlap = reference.amplitudes()[0].conj() * amplitudes[0]
            + reference.amplitudes()[1].conj() * amplitudes[1];
        assert!((overlap.norm_sqr() - 1.0).abs() < 1e-13, "seed {seed}");
        assert_eq!(out.trace.t_count, 2);
        assert_eq!(out.trace.t_depth, 1, "the two T's are on different qubits");
        assert_eq!(out.trace.measurement_count, 1);
        assert_eq!(out.trace.conditioned_count, 1);
    }
    assert_eq!(branches, [true, true]);
}

#[test]
fn the_backend_follows_the_circuit_and_never_the_memory() {
    let ctx = Ctx::new();
    // Forty qubits, Clifford only: too large for amplitudes, so the tableau.
    let n = 40;
    let mut ghz = Circuit::new(n, n).unwrap();
    ghz.gate(Gate::H, &[0]).unwrap();
    for q in 1..n {
        ghz.gate(Gate::Cx, &[q - 1, q]).unwrap();
    }
    // Written as a rotation: Rz(π/2) lowers to S and stays Clifford.
    ghz.gate(Gate::Rz(FRAC_PI_2), &[7]).unwrap();
    for q in 0..n {
        ghz.measure(q, q).unwrap();
    }
    let out = logical::run(&ctx, &ghz, &Options::default()).unwrap();
    assert!(matches!(out.state, FinalState::Stabilizer(_)));
    assert!(out.clbits.iter().all(|&b| b == out.clbits[0]));
    assert_eq!(out.trace.measurement_count, n);
    assert_eq!(out.trace.clifford_count, n + 1);
    assert_eq!(out.trace.peak_live_qubits, n);

    // One T on forty qubits: no backend, said plainly; the trace still exists.
    let mut with_t = ghz.clone();
    with_t.gate(Gate::T, &[3]).unwrap();
    let err = logical::run(&ctx, &with_t, &Options::default()).unwrap_err();
    assert!(
        matches!(&err, QError::Unsupported { what, .. } if what.contains("1 T gates")),
        "{err}"
    );
    assert_eq!(
        logical::resources(&with_t, ANGLE_TOLERANCE)
            .unwrap()
            .t_count,
        1
    );
    let forced = Options {
        backend: Backend::Statevector,
        ..Options::default()
    };
    assert!(matches!(
        logical::run(&ctx, &ghz, &forced),
        Err(QError::Unsupported { .. })
    ));

    // The stabilizer backend, asked for a program with a T, names the gate.
    let mut small = Circuit::new(2, 2).unwrap();
    small.gate(Gate::H, &[0]).unwrap();
    small.gate(Gate::Cx, &[0, 1]).unwrap();
    small.gate(Gate::Sx, &[1]).unwrap();
    small.measure(0, 0).unwrap();
    small.measure(1, 1).unwrap();
    let on = |backend: Backend, seed: u64, c: &Circuit| {
        logical::run(
            &ctx,
            c,
            &Options {
                seed: Some(seed),
                backend,
                ..Options::default()
            },
        )
    };
    let mut small_t = small.clone();
    small_t.gate(Gate::T, &[0]).unwrap();
    let err = on(Backend::Stabilizer, 0, &small_t).unwrap_err();
    assert!(
        matches!(&err, QError::Unsupported { what, .. } if what.contains("`t`")),
        "{err}"
    );
    // A Clifford program reads the same bits on either backend, seed by seed.
    let mut outcomes = std::collections::BTreeSet::new();
    for seed in 0..24 {
        let dense = on(Backend::Statevector, seed, &small).unwrap();
        let tableau = on(Backend::Stabilizer, seed, &small).unwrap();
        assert!(matches!(tableau.state, FinalState::Stabilizer(_)));
        assert_eq!(dense.clbits, tableau.clbits, "seed {seed}");
        outcomes.insert(dense.clbits);
    }
    assert_eq!(
        outcomes.len(),
        4,
        "√X on half a Bell pair decorrelates the two bits"
    );

    // Twenty-two qubits fit the statevector ceiling, so Auto chooses it even
    // under a budget that cannot hold it — and reports the budget, rather
    // than quietly switching simulators.
    let tight = Ctx::new().with_memory_limit(1 << 20);
    let mut wide = Circuit::new(22, 0).unwrap();
    wide.gate(Gate::H, &[0]).unwrap();
    let err = logical::run(&tight, &wide, &Options::default()).unwrap_err();
    assert!(matches!(err, QError::MemoryExceeded { .. }), "{err}");
    let asked = Options {
        backend: Backend::Stabilizer,
        ..Options::default()
    };
    assert!(logical::run(&tight, &wide, &asked).is_ok());

    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    let err = logical::run(&cancelled, &small, &Options::default()).unwrap_err();
    assert!(matches!(err, QError::Cancelled { .. }), "{err}");
}

/// Off-grid rotations synthesised at a stated error: the lowered program's
/// state is within the reported bound of the original's (computed on the
/// statevector backend with the rotations themselves), every rotation is
/// listed with its T count and error, and the counts add up.
#[test]
fn off_grid_rotations_are_synthesised_within_the_stated_bound() {
    let ctx = Ctx::new();
    let epsilon = 0.05;
    let mut c = Circuit::new(3, 0).unwrap();
    c.gate(Gate::H, &[0]).unwrap();
    c.gate(Gate::Rz(0.3), &[0]).unwrap();
    c.gate(Gate::Cx, &[0, 2]).unwrap();
    c.gate(Gate::Rx(1.1), &[2]).unwrap();
    c.gate(Gate::Ry(-0.7), &[1]).unwrap();
    c.gate(Gate::Phase(0.5), &[1]).unwrap();
    c.gate(Gate::Ccx, &[1, 2, 0]).unwrap();
    // The same angle again: searched once, the same word.
    c.gate(Gate::Rz(0.3), &[1]).unwrap();
    // And an angle on the grid, still lowered exactly.
    c.gate(Gate::Rz(FRAC_PI_4), &[2]).unwrap();
    let exact = statevector::run(&ctx, &c, &statevector::Options::default()).unwrap();

    // Without synthesis the program is refused, as before.
    assert!(logical::run(&ctx, &c, &Options::default()).is_err());

    let options = Options {
        synthesis: Some(synthesis::Options::new(epsilon)),
        ..Options::default()
    };
    let out = logical::run(&ctx, &c, &options).unwrap();
    let lowered =
        logical::lower_synthesising(&ctx, &c, ANGLE_TOLERANCE, &synthesis::Options::new(epsilon))
            .unwrap();
    assert_eq!(lowered.synthesised.len(), 5);
    assert_eq!(out.synthesised, lowered.synthesised);
    let positions: Vec<usize> = lowered.synthesised.iter().map(|r| r.position).collect();
    assert_eq!(positions, [1, 3, 4, 5, 7]);
    assert_eq!(
        lowered.synthesised[0].t_count,
        lowered.synthesised[4].t_count
    );
    let mut bound = 0.0;
    for r in &lowered.synthesised {
        assert!(r.error <= epsilon, "{r:?}");
        bound += r.error;
    }
    let trace = out.trace;
    assert_eq!(trace.rotations_synthesised, 5);
    assert_eq!(trace.rotations_lowered, 1);
    assert!((trace.synthesis_error_bound - bound).abs() < 1e-15);
    let synthesised_t: usize = lowered.synthesised.iter().map(|r| r.t_count).sum();
    assert_eq!(trace.t_count, synthesised_t + 1);
    assert_eq!(trace.toffoli_count, 1);
    // Only named Clifford+T gates remain.
    assert_eq!(
        out.program
            .count(|g| !(g.is_clifford() || matches!(g, Gate::T | Gate::Tdg | Gate::Ccx))),
        0
    );
    // ‖U|0⟩ − V|0⟩‖ ≤ ‖U − V‖ ≤ Σ ε_i, with the aligning phases applied.
    let gap = distance(dense(&out).amplitudes(), exact.state.amplitudes());
    assert!(gap <= bound + 1e-12, "{gap} > {bound}");
    assert!(gap > 0.0, "an approximation, not the rotation itself");
    // The trace alone, without execution, is the same.
    let alone = logical::resources_synthesising(
        &ctx,
        &c,
        ANGLE_TOLERANCE,
        &synthesis::Options::new(epsilon),
    )
    .unwrap();
    assert_eq!(alone, trace);
    // And the lowering with its trace is both at once: the executed program,
    // gate for gate, and the same trace.
    let (program, traced) = logical::lower_synthesising_traced(
        &ctx,
        &c,
        ANGLE_TOLERANCE,
        &synthesis::Options::new(epsilon),
    )
    .unwrap();
    assert_eq!(traced, trace);
    assert_eq!(program.program, out.program);
    assert_eq!(program.synthesised, out.synthesised);
}

/// One rotation at a time on a non-stabilizer input: each kind's
/// conjugation and phase are right to within that rotation's own error,
/// global phase included.
#[test]
fn each_rotation_kind_is_synthesised_with_its_phase() {
    let ctx = Ctx::new();
    for gate in [
        Gate::Rz(0.3),
        Gate::Rx(1.1),
        Gate::Ry(-0.7),
        Gate::Phase(0.5),
        Gate::Phase(-2.2),
    ] {
        let mut c = Circuit::new(1, 0).unwrap();
        c.gate(Gate::H, &[0]).unwrap();
        c.gate(Gate::T, &[0]).unwrap();
        c.gate(Gate::H, &[0]).unwrap();
        c.gate(gate, &[0]).unwrap();
        let exact = statevector::run(&ctx, &c, &statevector::Options::default()).unwrap();
        let options = Options {
            synthesis: Some(synthesis::Options::new(0.06)),
            ..Options::default()
        };
        let out = logical::run(&ctx, &c, &options).unwrap();
        let error = out.trace.synthesis_error_bound;
        assert!(error <= 0.06);
        let gap = distance(dense(&out).amplitudes(), exact.state.amplitudes());
        assert!(gap <= error + 1e-12, "{gate:?}: {gap} > {error}");
    }
}

#[test]
fn synthesis_refuses_what_it_cannot_honour() {
    let ctx = Ctx::new();
    let mut c = Circuit::new(1, 1).unwrap();
    c.gate(Gate::Rz(0.3), &[0]).unwrap();
    // An error the search depth cannot reach: refused, never loosened.
    let shallow = synthesis::Options {
        epsilon: 1e-3,
        max_t_count: 6,
    };
    let err = logical::lower_synthesising(&ctx, &c, ANGLE_TOLERANCE, &shallow).unwrap_err();
    assert!(matches!(err, QError::Unsupported { .. }), "{err}");
    // Invalid options are refused even when nothing needs synthesis.
    let empty = Circuit::new(1, 0).unwrap();
    let bad = synthesis::Options::new(f64::NAN);
    assert!(matches!(
        logical::lower_synthesising(&ctx, &empty, ANGLE_TOLERANCE, &bad),
        Err(QError::InvalidInput { .. })
    ));
    // A conditioned off-grid rotation of any kind, Phase included.
    for gate in [Gate::Rz(0.3), Gate::Phase(0.3)] {
        let mut conditioned = Circuit::new(1, 1).unwrap();
        conditioned.measure(0, 0).unwrap();
        conditioned.gate_if(0, gate, &[0]).unwrap();
        let err = logical::lower_synthesising(
            &ctx,
            &conditioned,
            ANGLE_TOLERANCE,
            &synthesis::Options::new(0.1),
        )
        .unwrap_err();
        assert!(
            matches!(&err, QError::Unsupported { what, .. } if what.contains("conditioned")),
            "{err}"
        );
    }
}
