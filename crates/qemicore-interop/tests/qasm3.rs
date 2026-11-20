//! OpenQASM 3: the exported text, the round trip, what the reader takes
//! beyond it, and every refusal by name and line.

mod common;

use std::f64::consts::{FRAC_PI_2, PI};
use std::fmt::Write as _;

use common::{Kinds, Rng, mutate, random_circuit};
use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_interop::qasm3::{MAX_NESTING, export, run};
use qemicore_interop::text::MAX_SOURCE_BYTES;
use qemicore_ops::Complex;
use qemicore_qir::circuit::{Circuit, Gate, Instruction, MAX_QUBITS};

const HEADER: &str = "OPENQASM 3.0;\ninclude \"stdgates.inc\";\n";

fn read(text: &str) -> Circuit {
    run(&Ctx::new(), text).unwrap_or_else(|e| panic!("{e}\n{text}"))
}

/// The line a refusal names, and its message.
fn refusal(text: &str) -> (usize, String) {
    let error = run(&Ctx::new(), text).expect_err(text);
    let (location, message) = match &error {
        QError::InvalidInput { field, message } => (field.clone(), message.clone()),
        QError::Unsupported { what, hint } => (
            what.clone(),
            format!("{what} {}", hint.clone().unwrap_or_default()),
        ),
        other => panic!("unexpected error {other:?}"),
    };
    let line = location
        .split("line ")
        .nth(1)
        .and_then(|rest| rest.split(|c: char| !c.is_ascii_digit()).next())
        .and_then(|digits| digits.parse().ok())
        .unwrap_or_else(|| panic!("no line in {location:?}"));
    (line, message)
}

/// Bitwise identity: `==` on circuits would let `-0.0` pass for `0.0`.
fn assert_identical(a: &Circuit, b: &Circuit) {
    assert_eq!(a, b);
    assert_eq!(a.global_phase().to_bits(), b.global_phase().to_bits());
    for (x, y) in a.instructions().iter().zip(b.instructions()) {
        if let (Instruction::Gate { gate: g, .. }, Instruction::Gate { gate: h, .. }) = (x, y) {
            assert_eq!(g.angle().map(f64::to_bits), h.angle().map(f64::to_bits));
        }
    }
}

#[test]
fn the_exported_program_is_the_documented_text() {
    let mut circuit = Circuit::new(3, 2).unwrap();
    circuit.add_global_phase(0.25).unwrap();
    circuit.gate(Gate::H, &[0]).unwrap();
    circuit.gate(Gate::Cx, &[0, 1]).unwrap();
    circuit.gate(Gate::Rz(-0.5), &[2]).unwrap();
    circuit.gate(Gate::Phase(1e-7), &[1]).unwrap();
    circuit.gate(Gate::Sxdg, &[2]).unwrap();
    circuit.gate(Gate::Ccz, &[2, 0, 1]).unwrap();
    circuit.measure(1, 0).unwrap();
    circuit.gate_if(0, Gate::X, &[2]).unwrap();
    circuit.reset(0).unwrap();
    let expected = "OPENQASM 3.0;\n\
                    include \"stdgates.inc\";\n\
                    qubit[3] q;\n\
                    bit[2] c;\n\
                    gphase(0.25);\n\
                    h q[0];\n\
                    cx q[0], q[1];\n\
                    rz(-0.5) q[2];\n\
                    p(1e-7) q[1];\n\
                    inv @ sx q[2];\n\
                    ctrl @ cz q[2], q[0], q[1];\n\
                    c[0] = measure q[1];\n\
                    if (c[0]) { x q[2]; }\n\
                    reset q[0];\n";
    assert_eq!(export(&circuit), expected);
    assert_identical(&read(expected), &circuit);
}

/// The export writes a condition as the bare bit, the form the
/// specification states and Qiskit's importer takes; the two comparison
/// spellings other writers use, and this one used before 2026-10-18, still
/// read as the same circuit.
#[test]
fn a_condition_reads_the_same_in_each_spelling() {
    let mut circuit = Circuit::new(2, 1).unwrap();
    circuit.measure(0, 0).unwrap();
    circuit.gate_if(0, Gate::X, &[1]).unwrap();
    let exported = export(&circuit);
    assert!(exported.contains("if (c[0]) { x q[1]; }\n"), "{exported}");
    for spelling in ["c[0] == 1", "c[0] == true"] {
        let text = exported.replace("(c[0])", &format!("({spelling})"));
        assert_identical(&read(&text), &circuit);
    }
}

#[test]
fn empty_registers_are_not_declared() {
    let empty = Circuit::new(0, 0).unwrap();
    assert_eq!(export(&empty), HEADER);
    assert_identical(&read(HEADER), &empty);
    let quantum_only = Circuit::new(2, 0).unwrap();
    assert!(!export(&quantum_only).contains("\nbit["));
    assert_identical(&read(&export(&quantum_only)), &quantum_only);
}

#[test]
fn export_then_import_is_the_identity_on_random_circuits() {
    let mut rng = Rng::new(0x51a5_3301);
    let kinds = Kinds {
        wide_gates: true,
        dynamic: true,
    };
    for round in 0..300 {
        let qubits = 3 + rng.below(5);
        let clbits = 1 + rng.below(4);
        let len = rng.below(40);
        let circuit = random_circuit(&mut rng, qubits, clbits, len, kinds);
        let text = export(&circuit);
        let back = read(&text);
        assert_identical(&back, &circuit);
        // And the text is a fixed point: a second trip changes nothing.
        assert_eq!(export(&back), text, "round {round}");
    }
}

#[test]
fn every_angle_survives_bit_for_bit() {
    // The cases a formatter gets wrong: both zeros, the subnormal and
    // overflow edges, and values with no short decimal form.
    let mut angles = vec![
        0.0,
        -0.0,
        PI,
        -FRAC_PI_2,
        0.1,
        1.0 / 3.0,
        5e-324,
        f64::MIN_POSITIVE,
        f64::MAX,
        f64::MIN,
        1e16,
        1e21,
        123_456.789e-30,
    ];
    let mut rng = Rng::new(7);
    angles.extend((0..500).map(|_| rng.finite()));
    for angle in angles {
        let mut circuit = Circuit::new(1, 0).unwrap();
        circuit.gate(Gate::Rx(angle), &[0]).unwrap();
        circuit.gate(Gate::Phase(angle), &[0]).unwrap();
        let back = read(&export(&circuit));
        assert_identical(&back, &circuit);
    }
}

#[test]
fn a_handwritten_program_reads_as_the_circuit_it_describes() {
    let text = "// a Bell pair with feed-forward\n\
                OPENQASM 3;\n\
                include \"stdgates.inc\";\n\
                qubit[2] a; /* two registers,\n laid out in order */ qreg b[1];\n\
                qubit lone;\n\
                bit[2] m; creg n[1]; bit flag;\n\
                h a[0];\n\
                CX a[0], a[1];\n\
                cnot a[1], b[0];\n\
                rz(pi/2) lone;\n\
                rx(-pi / 4) b[0];\n\
                phase(2*π/4) a[0];\n\
                u1(1.0/2) a[1];\n\
                ry((1 + 2) * 0.25) a[0];\n\
                rz(6/3) a[0];\n\
                p(-(-.5e1)) a[0];\n\
                rx(tau - euler) a[0];\n\
                m[1] = measure a[0];\n\
                measure a[1] -> n[0];\n\
                flag = measure lone;\n\
                if (m[1]) x b[0];\n\
                if (flag == true) { z a[0]; cz a[0], a[1]; }\n\
                reset b[0];;\n";
    let mut expected = Circuit::new(4, 4).unwrap();
    // a = qubits 0-1, b = 2, lone = 3; m = bits 0-1, n = 2, flag = 3.
    expected.gate(Gate::H, &[0]).unwrap();
    expected.gate(Gate::Cx, &[0, 1]).unwrap();
    expected.gate(Gate::Cx, &[1, 2]).unwrap();
    expected.gate(Gate::Rz(FRAC_PI_2), &[3]).unwrap();
    expected.gate(Gate::Rx(-PI / 4.0), &[2]).unwrap();
    expected.gate(Gate::Phase(2.0 * PI / 4.0), &[0]).unwrap();
    expected.gate(Gate::Phase(0.5), &[1]).unwrap();
    expected.gate(Gate::Ry(0.75), &[0]).unwrap();
    expected.gate(Gate::Rz(2.0), &[0]).unwrap();
    expected.gate(Gate::Phase(5.0), &[0]).unwrap();
    expected
        .gate(Gate::Rx(std::f64::consts::TAU - std::f64::consts::E), &[0])
        .unwrap();
    expected.measure(0, 1).unwrap();
    expected.measure(1, 2).unwrap();
    expected.measure(3, 3).unwrap();
    expected.gate_if(1, Gate::X, &[2]).unwrap();
    expected.gate_if(3, Gate::Z, &[0]).unwrap();
    expected.gate_if(3, Gate::Cz, &[0, 1]).unwrap();
    expected.reset(2).unwrap();
    assert_identical(&read(text), &expected);
}

#[test]
fn whole_register_statements_expand_in_index_order() {
    let text =
        format!("{HEADER}qubit[3] q; bit[3] c;\nh q;\nreset q;\nc = measure q;\nmeasure q -> c;\n");
    let mut expected = Circuit::new(3, 3).unwrap();
    for q in 0..3 {
        expected.gate(Gate::H, &[q]).unwrap();
    }
    for q in 0..3 {
        expected.reset(q).unwrap();
    }
    for _ in 0..2 {
        for q in 0..3 {
            expected.measure(q, q).unwrap();
        }
    }
    assert_identical(&read(&text), &expected);
}

#[test]
fn global_phases_accumulate() {
    let text = format!("{HEADER}gphase(0.5);\nqubit q;\ngphase(pi);\n");
    let circuit = read(&text);
    assert_eq!(circuit.global_phase().to_bits(), (0.5 + PI).to_bits());
}

fn dagger(m: [Complex; 4]) -> [Complex; 4] {
    [m[0].conj(), m[2].conj(), m[1].conj(), m[3].conj()]
}

#[test]
fn inv_is_the_conjugate_transpose_of_every_one_qubit_gate() {
    // Checked on the matrices, not on names: `inv @ g` must read as a gate
    // whose matrix is the conjugate transpose of the matrix of `g`.
    let gates = [
        ("h", Gate::H),
        ("x", Gate::X),
        ("y", Gate::Y),
        ("z", Gate::Z),
        ("s", Gate::S),
        ("sdg", Gate::Sdg),
        ("sx", Gate::Sx),
        ("t", Gate::T),
        ("tdg", Gate::Tdg),
        ("rx(0.37)", Gate::Rx(0.37)),
        ("ry(-1.2)", Gate::Ry(-1.2)),
        ("rz(2.9)", Gate::Rz(2.9)),
        ("p(0.61)", Gate::Phase(0.61)),
    ];
    for (spelling, gate) in gates {
        let circuit = read(&format!(
            "{HEADER}qubit q;\ninv @ {spelling} q;\ninv @ inv @ {spelling} q;\n"
        ));
        let [
            Instruction::Gate { gate: inverse, .. },
            Instruction::Gate { gate: twice, .. },
        ] = circuit.instructions()
        else {
            panic!("two gates");
        };
        let want = dagger(gate.matrix().unwrap());
        let got = inverse.matrix().unwrap();
        for (a, b) in got.iter().zip(&want) {
            assert!((*a - *b).abs() < 1e-15, "{spelling}");
        }
        assert_eq!(*twice, gate, "{spelling}");
    }
}

#[test]
fn ctrl_builds_the_controlled_gates_of_the_set() {
    let text = format!(
        "{HEADER}qubit[3] q;\n\
         ctrl @ x q[0], q[1];\n\
         ctrl @ y q[0], q[1];\n\
         ctrl @ z q[0], q[1];\n\
         ctrl @ ctrl @ x q[0], q[1], q[2];\n\
         ctrl @ cx q[0], q[1], q[2];\n\
         ctrl @ ctrl @ z q[0], q[1], q[2];\n\
         inv @ ctrl @ x q[0], q[1];\n\
         ctrl @ inv @ z q[0], q[1];\n\
         sxdg q[0];\n\
         ccz q[0], q[1], q[2];\n"
    );
    let gates: Vec<Gate> = read(&text)
        .instructions()
        .iter()
        .map(|i| match i {
            Instruction::Gate { gate, .. } => *gate,
            other => panic!("{other:?}"),
        })
        .collect();
    assert_eq!(
        gates,
        [
            Gate::Cx,
            Gate::Cy,
            Gate::Cz,
            Gate::Ccx,
            Gate::Ccx,
            Gate::Ccz,
            Gate::Cx,
            Gate::Cz,
            Gate::Sxdg,
            Gate::Ccz
        ]
    );
}

#[test]
fn unsupported_constructs_are_refused_by_name_and_line() {
    // (line the refusal must name, text the message must contain, program)
    let body = |statement: &str| format!("{HEADER}qubit[3] q;\nbit[2] c;\n{statement}\n");
    let cases: Vec<(usize, &str, String)> = vec![
        (5, "subroutine", body("def f() { }")),
        (5, "loop", body("for int i in [0:2] { h q[i]; }")),
        (5, "loop", body("while (c[0]) { h q[0]; }")),
        (5, "delay", body("delay[10] q[0];")),
        (5, "classical declaration", body("float theta = 0.5;")),
        (5, "input parameter", body("input float theta;")),
        (5, "floating-point exponent", body("pow(0.5) @ x q[0];")),
        (5, "floating-point exponent", body("pow(2.0) @ x q[0];")),
        (5, "integer powers stop at", body("pow(1025) @ x q[0];")),
        (5, "integer powers stop at", body("pow(-1025) @ x q[0];")),
        (
            5,
            "already spans three qubits",
            body("ctrl @ ccx q[0], q[1], q[2], q[0];"),
        ),
        (
            5,
            "already spans three qubits",
            body("ctrl(3) @ x q[0], q[1], q[2], q[0];"),
        ),
        (
            5,
            "already spans three qubits",
            body("negctrl @ ctrl @ cz q[0], q[1], q[2], q[0];"),
        ),
        (5, "`ctrl(65) @`", body("ctrl(65) @ x q[0], q[1];")),
        (
            5,
            "global phase, inside an `if`",
            body("if (c[0]) U(0.1, 0.2, 0.3) q[0];"),
        ),
        (
            5,
            "global phase, inside an `if`",
            body("if (c[0]) { inv @ gphase(0.5); }"),
        ),
        (5, "`else`", body("if (c[0]) x q[0]; else z q[0];")),
        (6, "`else`", body("if (c[0]) { x q[0]; }\nelse { z q[0]; }")),
        (5, "== `0`", body("if (c[0] == 0) x q[0];")),
        (5, "negated", body("if (!c[0]) x q[0];")),
        (5, "whole register", body("if (c == 3) x q[0];")),
        (
            5,
            "inside an `if`",
            body("if (c[0]) { c[1] = measure q[0]; }"),
        ),
        (5, "inside an `if`", body("if (c[0]) reset q[0];")),
        (5, "inside an `if`", body("if (c[0]) { if (c[1]) x q[0]; }")),
        (5, "integer division", body("rz(1/2) q[0];")),
        (5, "`**`", body("rz(2**3) q[0];")),
        (5, "function call", body("rz(sin(0.5)) q[0];")),
        (5, "identifier `theta`", body("rz(theta) q[0];")),
        (5, "physical qubit", body("h $0;")),
        (5, "slice", body("h q[0:1];")),
        (5, "index set", body("h q[{0, 1}];")),
        (5, "negative index", body("h q[-1];")),
        (5, "broadcast", body("cx q, q;")),
        (5, "discarded", body("measure q[0];")),
        (5, "classical assignment", body("c[0] = 1;")),
        (5, "initialiser", body("bit d = 1;")),
        (5, "timing", body("rz(10ns) q[0];")),
        (5, "hexadecimal", body("rz(0x10) q[0];")),
        (5, "annotation", body("@noise depolarizing\nh q[0];")),
        (5, "pragma", body("pragma something;")),
        (
            5,
            "not a gate of stdgates.inc",
            body("rxx(0.5) q[0], q[1];"),
        ),
        (1, "OPENQASM version", "OPENQASM 2.0;\n".to_owned()),
        (
            2,
            "include file",
            "OPENQASM 3.0;\ninclude \"qelib1.inc\";\n".to_owned(),
        ),
    ];
    for (line, needle, program) in cases {
        let (at, message) = refusal(&program);
        assert!(message.contains(needle), "{needle:?} not in {message:?}");
        assert_eq!(at, line, "{program}");
    }
}

#[test]
fn malformed_programs_name_the_line_that_is_wrong() {
    let body = |statement: &str| format!("{HEADER}qubit[2] q;\nbit[1] c;\n{statement}\n");
    let cases: Vec<(usize, &str, String)> = vec![
        (5, "not declared", body("h r[0];")),
        (5, "outside a register of 2", body("h q[2];")),
        (5, "outside a register of 1", body("c[1] = measure q[0];")),
        (5, "takes one parameter", body("rz q[0];")),
        (
            5,
            "takes three parameters, 2 given",
            body("U(0.1, 0.2) q[0];"),
        ),
        (
            5,
            "takes two parameters, 3 given",
            body("u2(0.1, 0.2, 0.3) q[0];"),
        ),
        (5, "takes one parameter, 0 given", body("cp q[0], q[1];")),
        (
            5,
            "takes four parameters, 5 given",
            body("cu(1, 2, 3, 4, 5) q[0], q[1];"),
        ),
        (5, "`cp` takes 2 qubits, 1 given", body("cp(0.5) q[0];")),
        (
            5,
            "`cswap` takes 3 qubits, 2 given",
            body("cswap q[0], q[1];"),
        ),
        (5, "`h` takes 2 qubits, 1 given", body("ctrl @ h q[0];")),
        (
            5,
            "`gphase` takes 0 qubits, 1 given",
            body("inv @ gphase(0.5) q[0];"),
        ),
        (5, "`id` takes 1 qubit, 0 given", body("id;")),
        (5, "names qubit 1 twice", body("crz(0.5) q[1], q[1];")),
        (
            5,
            "takes a positive integer",
            body("ctrl(0) @ x q[0], q[1];"),
        ),
        (
            5,
            "takes a positive integer",
            body("ctrl(1.0) @ x q[0], q[1];"),
        ),
        (5, "expected `@`", body("inv(2) @ x q[0];")),
        (
            5,
            "`x` takes 1 qubit, 9 given",
            body("x q[0], q[1], q[0], q[1], q[0], q[1], q[0], q[1], q[0];"),
        ),
        (5, "takes one parameter", body("rz(1.0, 2.0) q[0];")),
        (5, "takes no parameter", body("h(0.5) q[0];")),
        (5, "takes 2 qubits", body("cx q[0];")),
        (5, "twice", body("cx q[0], q[0];")),
        (5, "classical register where a qubit", body("h c[0];")),
        (
            5,
            "quantum register where a classical",
            body("measure q[0] -> q[1];"),
        ),
        (6, "expected `;`", body("h q[0]\nx q[1];")),
        (5, "expected `]`", body("h q[0;")),
        (5, "declared twice", body("qubit q;")),
        (5, "size zero", body("qubit[0] r;")),
        (5, "division by zero", body("rz(1.0/0) q[0];")),
        (5, "not finite", body("rz(1e308*10.0) q[0];")),
        (5, "one qubit and one bit", body("c = measure q;")),
        (5, "first statement", body("OPENQASM 3.0;")),
        (5, "never closed", body("/* open")),
        (6, "ends where", body("h q[0];\nrz(")),
        (5, "cannot start with", body("3 q[0];")),
        (2, "does not include", "qubit q;\nh q;\n".to_owned()),
    ];
    for (line, needle, program) in cases {
        let (at, message) = refusal(&program);
        assert!(message.contains(needle), "{needle:?} not in {message:?}");
        assert_eq!(at, line, "{program}");
    }
}

#[test]
fn nesting_and_register_ceilings_are_enforced() {
    let nested = |depth: usize| {
        format!(
            "{HEADER}qubit q;\nrz({}1.0{}) q;\n",
            "(".repeat(depth),
            ")".repeat(depth)
        )
    };
    assert_eq!(
        read(&nested(MAX_NESTING - 1)).instructions().len(),
        1,
        "just under the ceiling reads"
    );
    let (_, message) = refusal(&nested(MAX_NESTING + 2));
    assert!(message.contains("nested"), "{message}");
    let (_, message) = refusal(&format!(
        "{HEADER}qubit q;\nrz({}1.0) q;\n",
        "-".repeat(500)
    ));
    assert!(message.contains("nested"), "{message}");
    // A depth that would overflow the stack if it were not refused first.
    assert!(run(&Ctx::new(), &nested(200_000)).is_err());

    assert_eq!(
        read(&format!("qubit[{MAX_QUBITS}] q;")).qubits(),
        MAX_QUBITS
    );
    let (line, message) = refusal(&format!("qubit[{MAX_QUBITS}] q;\nqubit r;"));
    assert_eq!(line, 2);
    assert!(message.contains("registers this large"), "{message}");
}

#[test]
fn the_context_is_honoured() {
    let text = export(&random_circuit(
        &mut Rng::new(3),
        4,
        2,
        50,
        Kinds {
            wide_gates: true,
            dynamic: true,
        },
    ));
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert!(matches!(
        run(&cancelled, &text),
        Err(QError::Cancelled { .. })
    ));
    let starved = Ctx::new().with_memory_limit(1024);
    assert!(matches!(
        run(&starved, &text),
        Err(QError::MemoryExceeded { .. })
    ));
    let oversized = " ".repeat(MAX_SOURCE_BYTES + 1);
    assert!(matches!(
        run(&Ctx::new(), &oversized),
        Err(QError::Unsupported { .. })
    ));
}

#[test]
fn mutated_programs_return_and_never_panic() {
    let dictionary = [
        "(",
        ")",
        "[",
        "]",
        "{",
        "}",
        ";",
        ",",
        "@",
        "==",
        "->",
        "**",
        "/*",
        "*/",
        "//",
        "\"",
        "-",
        "inv @ ",
        "ctrl @ ",
        "negctrl @ ",
        "ctrl(2) @ ",
        "pow(3) @ ",
        "pow(-1024) @ ",
        "U(1e308, 2, 3) ",
        "u3(1, 2, 3) ",
        "cswap ",
        "crz(0.5) ",
        "ch ",
        "id ",
        "cu(1, 2, 3, 4) ",
        "if (c[0]) ",
        "measure ",
        "reset ",
        "gphase(",
        "qubit[2] r;",
        "pi",
        "1e400",
        "0x",
        "9999999999999999999999",
        "$1",
        "\n",
        "π",
        "gate ",
        "OPENQASM 3.0;",
        "c = ",
        "1/2",
        "._",
        "e+",
    ];
    let mut rng = Rng::new(0xf022);
    let kinds = Kinds {
        wide_gates: true,
        dynamic: true,
    };
    let ctx = Ctx::new();
    let (mut accepted, mut refused) = (0, 0);
    for _ in 0..4000 {
        let seed = export(&random_circuit(&mut rng, 4, 2, 12, kinds));
        let mutated = mutate(&mut rng, &seed, &dictionary);
        match run(&ctx, &mutated) {
            // Whatever is accepted must itself export and read back.
            Ok(circuit) => {
                accepted += 1;
                assert_identical(&read(&export(&circuit)), &circuit);
            }
            Err(_) => refused += 1,
        }
    }
    // The mutator must exercise both outcomes or it tests nothing.
    assert!(
        accepted > 20 && refused > 1000,
        "{accepted} accepted, {refused} refused"
    );
}

// ─────────────── the standard library against the specification ───────────────
//
// Every expected matrix below is typed from the action the OpenQASM 3
// specification writes out (standard_library.rst and gates.rst, read
// 2026-10-14), not from any decomposition: entry `(row, column)` is
// `⟨row| G |column⟩` with the n-th operand the n-th bit of the index, which is
// the specification's "n places from the right".

type Dense = Vec<Vec<Complex>>;

fn c(re: f64, im: f64) -> Complex {
    Complex::new(re, im)
}

fn expi(angle: f64) -> Complex {
    c(angle.cos(), angle.sin())
}

/// The matrix of a program on `qubits` qubits, global phase included.
fn matrix_of(qubits: usize, statements: &str) -> Dense {
    let circuit = read(&format!("{HEADER}qubit[{qubits}] q;\n{statements}\n"));
    let dense = qemicore_qir::unitary::matrix(&Ctx::new(), &circuit).unwrap();
    (0..dense.rows())
        .map(|i| (0..dense.cols()).map(|j| dense.get(i, j)).collect())
        .collect()
}

fn assert_matrix(got: &Dense, want: &Dense, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        for (j, (a, b)) in g.iter().zip(w).enumerate() {
            assert!(
                (*a - *b).abs() < 1e-14,
                "{what}: entry ({i},{j}) is {a:?}, want {b:?}"
            );
        }
    }
}

/// `|0⟩⟨0|⊗1 + |1⟩⟨1|⊗u` with the control as bit 0 and the target as bit 1:
/// the definition of a controlled gate (gates.rst, "Control modifiers").
fn controlled_matrix(u: &Dense) -> Dense {
    let mut m = vec![vec![c(0.0, 0.0); 4]; 4];
    for row in 0..2 {
        for col in 0..2 {
            // Control 0: the target is untouched.
            if row == col {
                m[2 * row][2 * col] = c(1.0, 0.0);
            }
            // Control 1: the target sees u.
            m[2 * row + 1][2 * col + 1] = u[row][col];
        }
    }
    m
}

/// The built-in `U(θ, φ, λ)` exactly as gates.rst prints it.
fn builtin_u(theta: f64, phi: f64, lambda: f64) -> Dense {
    let one = c(1.0, 0.0);
    let half = c(0.5, 0.0);
    let i = c(0.0, 1.0);
    let e = expi(theta);
    vec![
        vec![
            half * (one + e),
            half * (c(0.0, 0.0) - i) * expi(lambda) * (one - e),
        ],
        vec![
            half * i * expi(phi) * (one - e),
            half * expi(phi + lambda) * (one + e),
        ],
    ]
}

fn scale(factor: Complex, m: &Dense) -> Dense {
    m.iter()
        .map(|row| row.iter().map(|x| factor * *x).collect())
        .collect()
}

fn one_qubit_cases() -> Vec<(String, Dense)> {
    let (t, f, l) = (0.83, -1.91, 2.47);
    let (cos, sin) = ((t / 2.0_f64).cos(), (t / 2.0_f64).sin());
    let r = std::f64::consts::FRAC_1_SQRT_2;
    let z = c(0.0, 0.0);
    let one = c(1.0, 0.0);
    vec![
        // p: |1⟩ → e^{iλ}|1⟩.
        (
            format!("p({l}) q[0];"),
            vec![vec![one, z], vec![z, expi(l)]],
        ),
        (
            format!("phase({l}) q[0];"),
            vec![vec![one, z], vec![z, expi(l)]],
        ),
        (
            format!("u1({l}) q[0];"),
            vec![vec![one, z], vec![z, expi(l)]],
        ),
        ("x q[0];".into(), vec![vec![z, one], vec![one, z]]),
        // y: |0⟩ → i|1⟩, |1⟩ → -i|0⟩.
        (
            "y q[0];".into(),
            vec![vec![z, c(0.0, -1.0)], vec![c(0.0, 1.0), z]],
        ),
        ("z q[0];".into(), vec![vec![one, z], vec![z, c(-1.0, 0.0)]]),
        (
            "h q[0];".into(),
            vec![vec![c(r, 0.0), c(r, 0.0)], vec![c(r, 0.0), c(-r, 0.0)]],
        ),
        ("s q[0];".into(), vec![vec![one, z], vec![z, c(0.0, 1.0)]]),
        (
            "sdg q[0];".into(),
            vec![vec![one, z], vec![z, c(0.0, -1.0)]],
        ),
        (
            "t q[0];".into(),
            vec![vec![one, z], vec![z, expi(PI / 4.0)]],
        ),
        (
            "tdg q[0];".into(),
            vec![vec![one, z], vec![z, expi(-PI / 4.0)]],
        ),
        // sx: |0⟩ → (e^{iπ/4}|0⟩ + e^{-iπ/4}|1⟩)/√2, |1⟩ → (e^{-iπ/4}|0⟩ + e^{iπ/4}|1⟩)/√2.
        (
            "sx q[0];".into(),
            vec![
                vec![c(r, 0.0) * expi(PI / 4.0), c(r, 0.0) * expi(-PI / 4.0)],
                vec![c(r, 0.0) * expi(-PI / 4.0), c(r, 0.0) * expi(PI / 4.0)],
            ],
        ),
        // rx: |0⟩ → cos|0⟩ - i sin|1⟩, |1⟩ → cos|1⟩ - i sin|0⟩.
        (
            format!("rx({t}) q[0];"),
            vec![
                vec![c(cos, 0.0), c(0.0, -sin)],
                vec![c(0.0, -sin), c(cos, 0.0)],
            ],
        ),
        // ry: |0⟩ → cos|0⟩ + sin|1⟩, |1⟩ → cos|1⟩ - sin|0⟩.
        (
            format!("ry({t}) q[0];"),
            vec![
                vec![c(cos, 0.0), c(-sin, 0.0)],
                vec![c(sin, 0.0), c(cos, 0.0)],
            ],
        ),
        // rz: |0⟩ → e^{-iθ/2}|0⟩, |1⟩ → e^{iθ/2}|1⟩.
        (
            format!("rz({t}) q[0];"),
            vec![vec![expi(-t / 2.0), z], vec![z, expi(t / 2.0)]],
        ),
        ("id q[0];".into(), vec![vec![one, z], vec![z, one]]),
        (format!("U({t}, {f}, {l}) q[0];"), builtin_u(t, f, l)),
        // u3 = e^{-i(θ+φ+λ)/2}·U.
        (
            format!("u3({t}, {f}, {l}) q[0];"),
            scale(expi(-(t + f + l) / 2.0), &builtin_u(t, f, l)),
        ),
        // u2(φ, λ) = u3(π/2, φ, λ).
        (
            format!("u2({f}, {l}) q[0];"),
            scale(
                expi(-(FRAC_PI_2 + f + l) / 2.0),
                &builtin_u(FRAC_PI_2, f, l),
            ),
        ),
    ]
}

#[test]
fn every_one_qubit_gate_is_the_matrix_the_specification_writes() {
    for (statement, want) in one_qubit_cases() {
        assert_matrix(&matrix_of(1, &statement), &want, &statement);
    }
}

#[test]
fn the_builtin_u_reproduces_the_definitions_of_stdgates() {
    // Each line of stdgates.inc that defines a gate through `U` and `gphase`
    // must give the same matrix as the gate's own name.
    let (t, l) = (1.37, -0.59);
    let pairs = [
        (
            "x q[0];".to_owned(),
            "U(pi, 0, pi) q[0]; gphase(-pi/2);".to_owned(),
        ),
        (
            "y q[0];".to_owned(),
            "U(pi, pi/2, pi/2) q[0]; gphase(-pi/2);".to_owned(),
        ),
        (
            "h q[0];".to_owned(),
            "U(pi/2, 0, pi) q[0]; gphase(-pi/4);".to_owned(),
        ),
        (
            format!("rx({t}) q[0];"),
            format!("U({t}, -pi/2, pi/2) q[0]; gphase(-{t}/2);"),
        ),
        (
            format!("ry({t}) q[0];"),
            format!("U({t}, 0, 0) q[0]; gphase(-{t}/2);"),
        ),
        (
            format!("rz({l}) q[0];"),
            format!("gphase(-({l})/2); U(0, 0, {l}) q[0];"),
        ),
        (format!("p({l}) q[0];"), format!("ctrl @ gphase({l}) q[0];")),
        (format!("p({l}) q[0];"), format!("U(0, 0, {l}) q[0];")),
        ("id q[0];".to_owned(), "U(0, 0, 0) q[0];".to_owned()),
        ("z q[0];".to_owned(), "p(pi) q[0];".to_owned()),
        ("x q[0];".to_owned(), "pow(2) @ sx q[0];".to_owned()),
        ("z q[0];".to_owned(), "pow(2) @ s q[0];".to_owned()),
        ("s q[0];".to_owned(), "pow(2) @ t q[0];".to_owned()),
        // The base case of `inv`: inv @ U(θ, φ, λ) = U(-θ, -λ, -φ).
        (
            format!("inv @ U({t}, {l}, 0.4) q[0];"),
            format!("U(-{t}, -0.4, -({l})) q[0];"),
        ),
        (
            "inv @ gphase(0.7); id q[0];".to_owned(),
            "gphase(-0.7); id q[0];".to_owned(),
        ),
    ];
    for (name, definition) in pairs {
        assert_matrix(
            &matrix_of(1, &name),
            &matrix_of(1, &definition),
            &definition,
        );
    }
}

#[test]
fn every_controlled_gate_is_the_block_matrix_of_its_definition() {
    // CG = I⊗|0⟩⟨0| + G⊗|1⟩⟨1| with the control first, for each controlled
    // gate of the standard library and for `ctrl @` on every one-qubit gate.
    let named = [
        ("cx q[0], q[1];", "x q[0];"),
        ("CX q[0], q[1];", "x q[0];"),
        ("cy q[0], q[1];", "y q[0];"),
        ("cz q[0], q[1];", "z q[0];"),
        ("cp(0.61) q[0], q[1];", "p(0.61) q[0];"),
        ("cphase(0.61) q[0], q[1];", "p(0.61) q[0];"),
        ("crx(0.61) q[0], q[1];", "rx(0.61) q[0];"),
        ("cry(0.61) q[0], q[1];", "ry(0.61) q[0];"),
        ("crz(0.61) q[0], q[1];", "rz(0.61) q[0];"),
        ("ch q[0], q[1];", "h q[0];"),
    ];
    for (controlled, base) in named {
        let want = controlled_matrix(&matrix_of(1, base));
        assert_matrix(&matrix_of(2, controlled), &want, controlled);
    }
    for (statement, base) in one_qubit_cases() {
        let controlled = format!("ctrl @ {}", statement.replace("q[0];", "q[0], q[1];"));
        assert_matrix(
            &matrix_of(2, &controlled),
            &controlled_matrix(&base),
            &controlled,
        );
        // The inverse of the controlled gate is the controlled inverse.
        let both = format!("{controlled} inv @ {controlled}");
        let identity = matrix_of(2, "id q[0]; id q[1];");
        assert_matrix(&matrix_of(2, &both), &identity, &both);
    }
    // crz and cp are different gates: |01⟩ picks up e^{-iθ/2} under crz only.
    let crz = matrix_of(2, "crz(0.61) q[0], q[1];");
    assert!((crz[1][1] - expi(-0.305)).abs() < 1e-14);
    assert!((crz[3][3] - expi(0.305)).abs() < 1e-14);
    let cp = matrix_of(2, "cp(0.61) q[0], q[1];");
    assert!((cp[1][1] - c(1.0, 0.0)).abs() < 1e-14);
    assert!((cp[3][3] - expi(0.61)).abs() < 1e-14);
}

/// A permutation matrix on three qubits from where each basis state goes.
fn permutation(map: impl Fn(usize) -> usize) -> Dense {
    let mut m = vec![vec![c(0.0, 0.0); 8]; 8];
    for column in 0..8 {
        m[map(column)][column] = c(1.0, 0.0);
    }
    m
}

#[test]
fn three_qubit_gates_and_modifiers_act_as_the_specification_says() {
    // ccx a, b, c: X on c when a and b are both 1 (bits 0 and 1 control bit 2).
    let toffoli = permutation(|s| if s & 3 == 3 { s ^ 4 } else { s });
    assert_matrix(&matrix_of(3, "ccx q[0], q[1], q[2];"), &toffoli, "ccx");
    assert_matrix(
        &matrix_of(3, "ctrl @ ctrl @ x q[0], q[1], q[2];"),
        &toffoli,
        "ctrl ctrl x",
    );
    assert_matrix(
        &matrix_of(3, "ctrl(2) @ x q[0], q[1], q[2];"),
        &toffoli,
        "ctrl(2) x",
    );
    // cswap a, b, c: swap b and c when a is 1.
    let fredkin = permutation(|s| {
        let (b, cc) = ((s >> 1) & 1, (s >> 2) & 1);
        if s & 1 == 1 {
            1 | (cc << 1) | (b << 2)
        } else {
            s
        }
    });
    assert_matrix(&matrix_of(3, "cswap q[0], q[1], q[2];"), &fredkin, "cswap");
    assert_matrix(
        &matrix_of(3, "ctrl @ swap q[0], q[1], q[2];"),
        &fredkin,
        "ctrl swap",
    );
    // negctrl @ x a, b: X on b when a is 0.
    let negative: Dense = (0..4_usize)
        .map(|row| {
            (0..4_usize)
                .map(|column| {
                    let image = if column & 1 == 0 { column ^ 2 } else { column };
                    if image == row {
                        c(1.0, 0.0)
                    } else {
                        c(0.0, 0.0)
                    }
                })
                .collect()
        })
        .collect();
    assert_matrix(
        &matrix_of(2, "negctrl @ x q[0], q[1];"),
        &negative,
        "negctrl x",
    );
    // negctrl @ ctrl @ x a, b, t: X on t when a is 0 and b is 1 — the
    // outermost modifier's control is the first operand.
    let mixed = permutation(|s| if s & 3 == 2 { s ^ 4 } else { s });
    assert_matrix(
        &matrix_of(3, "negctrl @ ctrl @ x q[0], q[1], q[2];"),
        &mixed,
        "negctrl ctrl x",
    );
    // A doubly controlled rotation: Rz(θ) on the target for |11⟩ only.
    let theta = 0.9_f64;
    let mut ccrz = vec![vec![c(0.0, 0.0); 8]; 8];
    for (state, row) in ccrz.iter_mut().enumerate() {
        row[state] = match (state & 3 == 3, state >> 2) {
            (true, 0) => expi(-theta / 2.0),
            (true, _) => expi(theta / 2.0),
            (false, _) => c(1.0, 0.0),
        };
    }
    assert_matrix(
        &matrix_of(3, "ctrl @ ctrl @ rz(0.9) q[0], q[1], q[2];"),
        &ccrz,
        "ccrz",
    );
    assert_matrix(
        &matrix_of(3, "ctrl @ crz(0.9) q[0], q[1], q[2];"),
        &ccrz,
        "ctrl crz",
    );
    // Powers: pow(3) @ rz(θ) is rz(3θ); pow(-2) @ t is sdg; pow(0) is nothing.
    assert_matrix(
        &matrix_of(1, "pow(3) @ rz(0.3) q[0];"),
        &matrix_of(1, "rz(0.9) q[0];"),
        "pow 3",
    );
    assert_matrix(
        &matrix_of(1, "pow(-2) @ t q[0];"),
        &matrix_of(1, "sdg q[0];"),
        "pow -2",
    );
    assert!(read(&format!("{HEADER}qubit q;\npow(0) @ x q;\n")).is_empty());
    // Broadcasting U over a register multiplies the phase once per qubit.
    assert_matrix(
        &matrix_of(2, "U(0.8, 0.1, 0.2) q;"),
        &matrix_of(2, "U(0.8, 0.1, 0.2) q[0]; U(0.8, 0.1, 0.2) q[1];"),
        "broadcast U",
    );
}

#[test]
fn the_builtin_gates_need_no_include_and_the_library_gates_do() {
    let circuit = read("OPENQASM 3.0;\nqubit q;\nU(pi, 0, pi) q;\ngphase(-pi/2);\n");
    assert_eq!(circuit.len(), 3);
    let (line, message) = refusal("OPENQASM 3.0;\nqubit q;\nu3(pi, 0, pi) q;\n");
    assert_eq!(line, 3);
    assert!(message.contains("does not include"), "{message}");
    // A gate that reads as several keeps its condition on each of them, and
    // one that reads as none leaves nothing behind.
    let text = format!(
        "{HEADER}qubit[2] q; bit c;\nc = measure q[0];\nif (c) u3(1, 2, 3) q[1];\nif (c) id q[1];\n"
    );
    let circuit = read(&text);
    assert_eq!(circuit.len(), 4);
    for instruction in &circuit.instructions()[1..] {
        assert!(
            matches!(instruction, Instruction::Gate { condition: Some(0), qubits, .. } if qubits == &[1])
        );
    }
}

#[test]
fn a_statement_that_expands_is_admitted_against_the_budget() {
    // Sixteen bytes of source, a thousand gates: the admission of the source
    // does not cover it, the admission of the expansion does.
    let program = format!("{HEADER}qubit q;\n{}", "pow(1024) @ x q;\n".repeat(40));
    assert_eq!(read(&program).len(), 40 * 1024);
    let starved = Ctx::new().with_memory_limit(64 * 1024);
    assert!(matches!(
        run(&starved, &program),
        Err(QError::MemoryExceeded { .. })
    ));
}

// ── gate definitions and barriers ──

#[test]
fn a_gate_definition_reads_as_its_body_with_its_parameters_bound() {
    // exp(-iθ Z⊗Z/2) is diagonal with e^{-iθ/2} where the two bits agree and
    // e^{iθ/2} where they differ; the body below is the usual cx-rz-cx.
    let theta = 0.8;
    let got = matrix_of(
        2,
        "gate zz(t) a, b { cx a, b; rz(t) b; cx a, b; }\nzz(0.8) q[1], q[0];",
    );
    for (index, row) in got.iter().enumerate() {
        let agree = (index & 1) == (index >> 1);
        let want = expi(if agree { -theta / 2.0 } else { theta / 2.0 });
        for (j, entry) in row.iter().enumerate() {
            let expected = if j == index { want } else { c(0.0, 0.0) };
            assert!((*entry - expected).abs() < 1e-14, "({index},{j})");
        }
    }
    // Arguments are placed in the order the definition declares them.
    assert_matrix(
        &matrix_of(2, "gate g a, b { cx a, b; }\ng q[1], q[0];"),
        &matrix_of(2, "cx q[1], q[0];"),
        "argument order",
    );
    // A body may call a gate defined before it, and the modifiers apply to
    // a defined gate as to any other.
    assert_matrix(
        &matrix_of(
            1,
            "gate h2 a { h a; }\ngate twice a { h2 a; h2 a; }\ntwice q[0];",
        ),
        &matrix_of(1, "id q[0];"),
        "nested",
    );
    assert_matrix(
        &matrix_of(1, "gate r(t) a { rx(t) a; rz(2*t) a; }\ninv @ r(0.3) q[0];"),
        &matrix_of(1, "rz(-0.6) q[0];\nrx(-0.3) q[0];"),
        "inv @ defined",
    );
    assert_matrix(
        &matrix_of(2, "gate r(t) a { ry(t) a; }\nctrl @ r(0.3) q[0], q[1];"),
        &matrix_of(2, "cry(0.3) q[0], q[1];"),
        "ctrl @ defined",
    );
    // gphase in a body is the gate's global phase, and a control turns it
    // into a phase on the control, as for gphase itself.
    assert_matrix(
        &matrix_of(2, "gate ph(t) a { gphase(t); }\nctrl @ ph(0.4) q[0], q[1];"),
        &matrix_of(2, "p(0.4) q[0];"),
        "gphase in a body",
    );
    // A program's own `sxdg` is what it means by that name: Qiskit writes
    // `gate sxdg a { s a; h a; s a; }`, which is e^{iπ/4} times sxdg.
    let defined = matrix_of(1, "gate sxdg a { s a; h a; s a; }\nsxdg q[0];");
    let builtin = matrix_of(1, "sxdg q[0];");
    let phase = expi(std::f64::consts::FRAC_PI_4);
    for (row_d, row_b) in defined.iter().zip(&builtin) {
        for (d, b) in row_d.iter().zip(row_b) {
            assert!((*d - phase * *b).abs() < 1e-14);
        }
    }
}

#[test]
fn gate_definitions_are_refused_where_the_language_forbids_them() {
    let body = |statement: &str| format!("{HEADER}qubit[2] q;\nbit[1] c;\n{statement}\n");
    let cases: Vec<(usize, &str, String)> = vec![
        (5, "defined by stdgates.inc", body("gate h a { x a; }")),
        (5, "keyword or a built-in name", body("gate U a { x a; }")),
        (
            5,
            "keyword or a built-in name",
            body("gate ctrl a { x a; }"),
        ),
        (
            6,
            "defined twice",
            body("gate f a { x a; }\ngate f a { y a; }"),
        ),
        (5, "already a register", body("gate q a { x a; }")),
        (5, "named twice", body("gate f a, a { x a; }")),
        (5, "named twice", body("gate f(t) t { x t; }")),
        (5, "built-in name", body("gate f(pi) a { x a; }")),
        (
            5,
            "no gate of that name is defined before this point",
            body("gate f a { f a; }\nf q[0];"),
        ),
        (
            5,
            "no gate of that name is defined before this point",
            body("gate f a { g a; }\ngate g a { x a; }\nf q[0];"),
        ),
        (
            5,
            "cannot appear in the body",
            body("gate f a { reset a; }\nf q[0];"),
        ),
        (
            5,
            "cannot appear in the body",
            body("gate f a { c[0] = measure a; }\nf q[0];"),
        ),
        (
            5,
            "cannot appear in the body",
            body("gate f a { barrier a; }\nf q[0];"),
        ),
        (
            5,
            "cannot appear in the body",
            body("gate f a { gate g b { x b; } }\nf q[0];"),
        ),
        (
            5,
            "not a qubit argument",
            body("gate f a { x q[0]; }\nf q[0];"),
        ),
        (5, "takes no index", body("gate f a { x a[0]; }\nf q[0];")),
        (
            6,
            "defined with 1 parameter(s), 0 given",
            body("gate f(t) a { rz(t) a; }\nf q[0];"),
        ),
        (
            6,
            "`f` takes 1 qubit, 2 given",
            body("gate f a { x a; }\nf q[0], q[1];"),
        ),
        (5, "identifier `s`", body("gate f a { rz(s) a; }\nf q[0];")),
        (5, "closes the gate body", body("gate f a { x a;")),
        (5, "inside an `if`", body("if (c[0]) barrier q;")),
        (5, "inside an `if`", body("if (c[0]) gate f a { x a; }")),
        (5, "not declared", body("barrier r;")),
    ];
    for (line, needle, program) in cases {
        let (at, message) = refusal(&program);
        assert!(message.contains(needle), "{needle:?} not in {message:?}");
        assert_eq!(at, line, "{program}");
    }
}

#[test]
fn deep_and_wide_definitions_meet_the_ceilings() {
    // A chain of definitions deeper than MAX_NESTING, each calling the one
    // before: refused before the recursion can exhaust the stack.
    let mut chain = format!("{HEADER}qubit q;\ngate g0 a {{ x a; }}\n");
    for k in 1..=MAX_NESTING + 2 {
        let _ = writeln!(chain, "gate g{k} a {{ g{} a; }}", k - 1);
    }
    let _ = writeln!(chain, "g{} q;", MAX_NESTING + 2);
    let (_, message) = refusal(&chain);
    assert!(message.contains("nested this deeply"), "{message}");
    // Eight definitions, each calling the previous eight times: 8^8 gates
    // from a few hundred bytes. Admitted against the budget as it grows.
    let mut wide = format!("{HEADER}qubit q;\ngate w0 a {{ {} }}\n", "x a; ".repeat(8));
    for k in 1..8 {
        let _ = writeln!(
            wide,
            "gate w{k} a {{ {} }}",
            format!("w{} a; ", k - 1).repeat(8)
        );
    }
    wide.push_str("w7 q;\n");
    let starved = Ctx::new().with_memory_limit(1 << 20);
    assert!(matches!(
        run(&starved, &wide),
        Err(QError::MemoryExceeded { .. })
    ));
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert!(matches!(
        run(&cancelled, &wide),
        Err(QError::Cancelled { .. })
    ));
}

#[test]
fn a_barrier_is_checked_and_writes_nothing() {
    let circuit = read(&format!(
        "{HEADER}qubit[2] q;\nh q[0];\nbarrier q[0], q[1];\nbarrier;\nbarrier q;\ncx q[0], q[1];\n"
    ));
    assert_eq!(circuit.len(), 2);
}
