//! OpenQASM 3 written and read by a real third-party program: Qiskit 2.4.2.
//!
//! Everything under `tests/fixtures/qiskit/` was produced once, offline, by
//! the script printed in that directory's `README.md`. Qiskit built small
//! circuits, wrote each with `qiskit.qasm3.dumps` (`qiskit_*.qasm`) and
//! recorded, in `qiskit_results.json`, the circuit's instruction list, its
//! operator and its statevector from `|0…0⟩`. These tests never run Python.
//!
//! Two directions:
//!
//! - **Qiskit writes, this crate reads.** Each file is read by
//!   [`qasm3::run`] and its `2ⁿ × 2ⁿ` matrix, built by
//!   `qemicore_qir::unitary`, is compared entry by entry with the operator
//!   Qiskit computed for the circuit it wrote, to `1e-12`. Two conventions
//!   of Qiskit's exporter put a known global phase between the two, and the
//!   tests require exactly that phase, not "equal up to a phase": the
//!   exporter writes Qiskit's `UGate`, `U3Gate` and `U2Gate`, whose matrices
//!   are OpenQASM 2's `U`, as the OpenQASM 3 `U`, `u3` and `u2`, which the
//!   specification defines as `e^{iθ/2}` and `e^{-i(φ+λ)/2}` times that
//!   matrix; and it does not write a circuit's global phase.
//! - **This crate writes, Qiskit reads.** Two exported programs were placed
//!   in the directory before the script ran. The only OpenQASM 3 reader this
//!   Qiskit installation has, `qasm3.loads_experimental`, refused both (the
//!   other, `qasm3.loads`, needs a package that is not installed). The tests
//!   pin those refusals so the verdict stays attached to the text that
//!   earned it: our export has **not** been read back by Qiskit.

use std::path::{Path, PathBuf};

use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_interop::qasm3::{self, STDGATES, export};
use qemicore_ops::Complex;
use qemicore_qir::circuit::{Circuit, Gate, Instruction};
use serde_json::Value;

/// The unitary programs Qiskit wrote whose operator Qiskit recorded, and
/// whose definitions (if any) carry no global phase of their own.
const UNITARY: [&str; 11] = [
    "bell",
    "ghz3",
    "qft3_gate",
    "qft3_decomposed",
    "rotations",
    "barrier",
    "custom_gates",
    "stdgates",
    "cu",
    "global_phase",
    "registers",
];

type Dense = Vec<Vec<Complex>>;

fn dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qiskit")
}

fn fixture(name: &str) -> String {
    let path = dir().join(name);
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

fn results() -> Value {
    serde_json::from_str(&fixture("qiskit_results.json")).expect("qiskit_results.json")
}

fn number(value: &Value) -> f64 {
    value
        .as_f64()
        .unwrap_or_else(|| panic!("not a number: {value}"))
}

fn read(text: &str) -> Circuit {
    qasm3::run(&Ctx::new(), text).unwrap_or_else(|e| panic!("{e}\n{text}"))
}

fn read_fixture(name: &str) -> Circuit {
    read(&fixture(&format!("qiskit_{name}.qasm")))
}

fn ours(circuit: &Circuit) -> Dense {
    let m = qemicore_qir::unitary::matrix(&Ctx::new(), circuit).expect("unitary");
    (0..m.rows())
        .map(|i| (0..m.cols()).map(|j| m.get(i, j)).collect())
        .collect()
}

/// Qiskit's operator as written by the script: rows of `[re, im]` pairs.
fn qiskit_operator(entry: &Value) -> Dense {
    entry["operator"]
        .as_array()
        .expect("operator")
        .iter()
        .map(|row| {
            row.as_array()
                .unwrap()
                .iter()
                .map(|z| Complex::new(number(&z[0]), number(&z[1])))
                .collect()
        })
        .collect()
}

fn qiskit_statevector(entry: &Value) -> Vec<Complex> {
    entry["statevector"]
        .as_array()
        .expect("statevector")
        .iter()
        .map(|z| Complex::new(number(&z[0]), number(&z[1])))
        .collect()
}

fn expi(angle: f64) -> Complex {
    Complex::new(angle.cos(), angle.sin())
}

fn max_difference(a: &Dense, b: &Dense, phase: Complex) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut worst = 0.0_f64;
    for (row_a, row_b) in a.iter().zip(b) {
        assert_eq!(row_a.len(), row_b.len());
        for (x, y) in row_a.iter().zip(row_b) {
            worst = worst.max((*x - phase * *y).abs());
        }
    }
    worst
}

/// The global phase this reading must sit at relative to Qiskit's operator,
/// read off Qiskit's own instruction list, not off the file.
///
/// Qiskit's `UGate`, `U3Gate` and `U2Gate` are all the OpenQASM 2 matrix
/// `U₂(θ, φ, λ)` (with θ = π/2 for `u2`). The specification reads the
/// built-in `U` as `e^{iθ/2}·U₂` and `u3`, `u2` as `e^{-i(φ+λ)/2}·U₂`, so
/// each such instruction contributes `θ/2` or `-(φ+λ)/2` to ours; `u1` is
/// `p` in both. The circuit's own global phase is not written by the
/// exporter, so ours lacks it.
fn expected_phase(entry: &Value) -> f64 {
    let mut phase = -number(&entry["global_phase"]);
    for instruction in entry["instructions"].as_array().unwrap() {
        let p = &instruction["params"];
        phase += match instruction["name"].as_str().unwrap() {
            "u" => number(&p[0]) / 2.0,
            "u3" => -(number(&p[1]) + number(&p[2])) / 2.0,
            "u2" => -(number(&p[0]) + number(&p[1])) / 2.0,
            _ => 0.0,
        };
    }
    phase
}

#[test]
fn our_stdgates_list_is_the_one_qiskit_maps_to_stdgates_inc() {
    // `qasm3.STDGATES_INC_GATES` is the table Qiskit's exporter writes
    // `include "stdgates.inc"` against; the names must be the same set.
    let results = results();
    let mut theirs: Vec<&str> = results["stdgates_inc_gates"]
        .as_array()
        .unwrap()
        .iter()
        .map(|g| g["name"].as_str().unwrap())
        .collect();
    let mut mine = STDGATES.to_vec();
    theirs.sort_unstable();
    mine.sort_unstable();
    assert_eq!(mine, theirs);
}

#[test]
fn every_unitary_qiskit_program_reads_as_the_operator_qiskit_computed() {
    let results = results();
    let mut phased = Vec::new();
    for name in UNITARY {
        let entry = &results["circuits"][name];
        let circuit = read_fixture(name);
        assert_eq!(
            circuit.qubits(),
            usize::try_from(entry["num_qubits"].as_u64().unwrap()).unwrap(),
            "{name}"
        );
        let mine = ours(&circuit);
        let theirs = qiskit_operator(entry);
        let delta = expected_phase(entry);
        if delta != 0.0 {
            phased.push(name);
        }
        let worst = max_difference(&mine, &theirs, expi(delta));
        assert!(worst < 1e-12, "{name}: |ours − e^(iΔ)·Qiskit| = {worst:e}");
        // The statevector from |0…0⟩ is the first column, and Qiskit
        // computed it separately (Statevector.from_instruction).
        let state = qiskit_statevector(entry);
        for (row, amplitude) in mine.iter().zip(&state) {
            assert!(
                (row[0] - expi(delta) * *amplitude).abs() < 1e-12,
                "{name}: statevector"
            );
        }
    }
    // The phase is not slack: it is non-zero exactly where Qiskit wrote `U`
    // or dropped a global phase, and zero everywhere else.
    assert_eq!(phased, ["rotations", "stdgates", "global_phase"]);
}

#[test]
fn qiskit_writes_its_ugate_as_the_builtin_u_without_the_phase_the_specification_gives_it() {
    let results = results();
    // One `U(0.55, 0.66, 0.77)` in the stdgates program: read by the
    // specification, the file is e^{i·0.275} times what Qiskit computed.
    let entry = &results["circuits"]["stdgates"];
    let mine = ours(&read_fixture("stdgates"));
    let theirs = qiskit_operator(entry);
    assert!(fixture("qiskit_stdgates.qasm").contains("U(0.55, 0.66, 0.77) q[2];"));
    assert!(max_difference(&mine, &theirs, expi(0.275)) < 1e-12);
    assert!(max_difference(&mine, &theirs, expi(0.0)) > 0.1);
    // The circuit's own global phase of 0.25 is not in the file at all.
    let entry = &results["circuits"]["global_phase"];
    assert!((number(&entry["global_phase"]) - 0.25).abs() < 1e-15);
    assert!(!fixture("qiskit_global_phase.qasm").contains("gphase"));
    assert_eq!(read_fixture("global_phase").global_phase().to_bits(), 0);
    // Qiskit's own reader loses it the same way: its round trip of that
    // program is |1 − e^{0.25i}|/√2 away from the circuit.
    let lost = number(&entry["loads_experimental_operator_max_diff"]);
    let expected = (Complex::new(1.0, 0.0) - expi(0.25)).abs() / 2.0_f64.sqrt();
    assert!((lost - expected).abs() < 1e-12, "{lost} {expected}");
}

#[test]
fn qiskits_cu_is_the_stdgates_inc_definition_of_cu() {
    // standard_library.rst describes cu(θ, φ, λ, γ) as e^{iγ}·U(θ, φ, λ) on
    // the controlled branch and stdgates.inc defines it as
    // `p(γ-θ/2) c; ctrl @ U(θ, φ, λ) c, t;`. Qiskit's CUGate, written as
    // `cu(0.3, 0.5, 0.7, 0.9)`, is the second exactly.
    let results = results();
    let entry = &results["circuits"]["cu"];
    assert!(expected_phase(entry).abs() < f64::EPSILON);
    let theirs = qiskit_operator(entry);
    let mine = ours(&read_fixture("cu"));
    assert!(max_difference(&mine, &theirs, expi(0.0)) < 1e-12);
    // The other reading, written out with the built-in U, differs from what
    // Qiskit computed by the relative phase θ/2 = 0.15 on the branch.
    let description = read(
        "OPENQASM 3.0;\ninclude \"stdgates.inc\";\nqubit[2] q;\nh q[0];\nh q[1];\n\
         p(0.9) q[0];\nctrl @ U(0.3, 0.5, 0.7) q[0], q[1];\n",
    );
    let other = ours(&description);
    for phase in [0.0, 0.15, -0.15] {
        assert!(max_difference(&other, &theirs, expi(phase)) > 1e-2);
    }
}

#[test]
fn qiskits_extended_gates_read_as_its_operator_up_to_the_phases_its_definitions_drop() {
    // Gates outside stdgates.inc are written by Qiskit as `gate` definitions
    // (sxdg, ecr, iswap, dcx, cs, csdg, csx, ccz, rccx, rzz, rxx, ryy, rzx,
    // mcx). A Qiskit definition circuit can carry a global phase of its own,
    // and the exporter writes the body without it — `gate sxdg { s; h; s; }`
    // is e^{iπ/4}·sxdg. Nothing in this program is controlled, so those
    // phases add up to one global phase; the test requires a single phase
    // to account for every entry, and records its value.
    let results = results();
    let entry = &results["circuits"]["extended_gates"];
    let text = fixture("qiskit_extended_gates.qasm");
    for name in [
        "sxdg", "ecr", "iswap", "dcx", "cs", "csdg", "csx", "ccz", "rccx", "rzz", "rxx", "ryy",
        "rzx", "mcx",
    ] {
        assert!(
            text.contains(&format!("gate {name} ")) || text.contains(&format!("gate {name}(")),
            "{name}"
        );
    }
    let theirs = qiskit_operator(entry);
    let mine = ours(&read(&text));
    let (i, j) = (0..theirs.len())
        .flat_map(|i| (0..theirs.len()).map(move |j| (i, j)))
        .max_by(|a, b| theirs[a.0][a.1].abs().total_cmp(&theirs[b.0][b.1].abs()))
        .unwrap();
    let ratio = (mine[i][j] * theirs[i][j].conj()).scale(1.0 / theirs[i][j].norm_sqr());
    let phase = ratio.im.atan2(ratio.re);
    assert!((ratio.abs() - 1.0).abs() < 1e-12);
    assert!(max_difference(&mine, &theirs, expi(phase)) < 1e-12);
    // The value, for the record: the file means −1 times Qiskit's circuit.
    // `sxdg` alone, applied three times (once at top level and twice inside
    // `ryy`), accounts for 3π/4 of it.
    let turns = phase.rem_euclid(std::f64::consts::TAU);
    assert!((turns - std::f64::consts::PI).abs() < 1e-9, "{phase}");
}

fn gate_on(instruction: &Instruction) -> (Gate, Vec<usize>, Option<usize>) {
    match instruction {
        Instruction::Gate {
            gate,
            qubits,
            condition,
        } => (*gate, qubits.clone(), *condition),
        other => panic!("not a gate: {other:?}"),
    }
}

#[test]
fn qiskits_dynamic_programs_read_as_the_instructions_qiskit_recorded() {
    let results = results();
    // Measurement and reset: the instruction list Qiskit recorded, one for one.
    let entry = &results["circuits"]["measure_reset"];
    let circuit = read_fixture("measure_reset");
    let theirs = entry["instructions"].as_array().unwrap();
    assert_eq!(circuit.instructions().len(), theirs.len());
    for (mine, theirs) in circuit.instructions().iter().zip(theirs) {
        let qubits: Vec<usize> = theirs["qubits"]
            .as_array()
            .unwrap()
            .iter()
            .map(|q| usize::try_from(q.as_u64().unwrap()).unwrap())
            .collect();
        let clbits: Vec<usize> = theirs["clbits"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| usize::try_from(c.as_u64().unwrap()).unwrap())
            .collect();
        match (theirs["name"].as_str().unwrap(), mine) {
            ("measure", Instruction::Measure { qubit, clbit }) => {
                assert_eq!((vec![*qubit], vec![*clbit]), (qubits, clbits));
            }
            ("reset", Instruction::Reset { qubit }) => assert_eq!(vec![*qubit], qubits),
            (
                name,
                Instruction::Gate {
                    gate, qubits: on, ..
                },
            ) => {
                assert_eq!(gate.name(), name);
                assert_eq!(on, &qubits);
            }
            other => panic!("{other:?}"),
        }
    }
    // A Qiskit `if_test` is written `if (c[0]) { x q[1]; }`: the gate is
    // conditioned on bit 0, between the two measurements.
    let circuit = read_fixture("conditional");
    let names: Vec<&str> = results["circuits"]["conditional"]["instructions"]
        .as_array()
        .unwrap()
        .iter()
        .map(|i| i["name"].as_str().unwrap())
        .collect();
    assert_eq!(names, ["h", "measure", "if_else", "measure"]);
    let ops = circuit.instructions();
    assert_eq!(ops.len(), 4);
    assert_eq!(gate_on(&ops[0]), (Gate::H, vec![0], None));
    assert!(matches!(
        ops[1],
        Instruction::Measure { qubit: 0, clbit: 0 }
    ));
    assert_eq!(gate_on(&ops[2]), (Gate::X, vec![1], Some(0)));
    assert!(matches!(
        ops[3],
        Instruction::Measure { qubit: 1, clbit: 1 }
    ));
}

fn refusal(text: &str) -> String {
    match qasm3::run(&Ctx::new(), text).expect_err(text) {
        QError::InvalidInput { field, message } => format!("{field}: {message}"),
        QError::Unsupported { what, hint } => format!("{what} {}", hint.unwrap_or_default()),
        other => panic!("{other:?}"),
    }
}

#[test]
fn what_qiskit_writes_and_this_reader_refuses_is_refused_by_name() {
    // An `else` branch needs a gate conditioned on a bit holding 0, which the
    // circuit cannot express; an unbound parameter is an `input` declaration.
    let message = refusal(&fixture("qiskit_if_else.qasm"));
    assert!(message.contains("`else`"), "{message}");
    assert!(message.contains("line 9"), "{message}");
    let message = refusal(&fixture("qiskit_parameter_unbound.qasm"));
    assert!(message.contains("input parameter"), "{message}");
    assert!(message.contains("line 3"), "{message}");
}

#[test]
fn qiskit_programs_survive_our_export_and_reimport() {
    for name in UNITARY {
        let first = read_fixture(name);
        let again = read(&export(&first));
        assert_eq!(first, again, "{name}");
    }
}

/// The two circuits whose export was handed to Qiskit, built exactly as
/// they were when the files were written.
fn all_gates() -> Circuit {
    let mut c = Circuit::new(3, 0).unwrap();
    c.add_global_phase(0.3).unwrap();
    let one = [
        Gate::H,
        Gate::X,
        Gate::Y,
        Gate::Z,
        Gate::S,
        Gate::Sdg,
        Gate::Sx,
        Gate::Sxdg,
        Gate::T,
        Gate::Tdg,
        Gate::Rx(0.123_456_789_012_345_6),
        Gate::Ry(-1.234_567_890_123_4),
        Gate::Rz(std::f64::consts::E),
        Gate::Phase(-0.577_215_664_901_532_9),
    ];
    for (i, g) in one.iter().enumerate() {
        c.gate(*g, &[i % 3]).unwrap();
    }
    c.gate(Gate::Cx, &[0, 1]).unwrap();
    c.gate(Gate::Cy, &[1, 2]).unwrap();
    c.gate(Gate::Cz, &[2, 0]).unwrap();
    c.gate(Gate::Swap, &[0, 2]).unwrap();
    c.gate(Gate::H, &[1]).unwrap();
    c.gate(Gate::Ccx, &[0, 1, 2]).unwrap();
    c.gate(Gate::Rx(0.7), &[0]).unwrap();
    c.gate(Gate::Ccz, &[2, 0, 1]).unwrap();
    c.gate(Gate::Sx, &[2]).unwrap();
    c
}

fn dynamic() -> Circuit {
    let mut c = Circuit::new(2, 2).unwrap();
    c.gate(Gate::H, &[0]).unwrap();
    c.gate(Gate::Cx, &[0, 1]).unwrap();
    c.measure(0, 0).unwrap();
    c.reset(0).unwrap();
    c.gate_if(0, Gate::X, &[1]).unwrap();
    c.gate_if(0, Gate::Rz(0.25), &[0]).unwrap();
    c.measure(1, 1).unwrap();
    c
}

#[test]
fn our_export_of_2026_10_15_was_not_read_by_qiskits_experimental_reader() {
    assert_eq!(export(&all_gates()), fixture("ours_all_gates.qasm"));
    // Written on 2026-10-15, when a condition was exported as `c[i] == 1`;
    // the export has written `if (c[i])` since 2026-10-18
    // (`tests/qiskit_reads_ours.rs`, where Qiskit's full reader reads both
    // circuits as exported today).
    assert_eq!(
        export(&dynamic()).replace("if (c[0]) ", "if (c[0] == 1) "),
        fixture("ours_dynamic.qasm")
    );
    let results = results();
    for file in ["ours_all_gates.qasm", "ours_dynamic.qasm"] {
        let entry = &results["ours"][file];
        // `qasm3.loads` needs the `qiskit_qasm3_import` package, which this
        // installation does not have: no verdict.
        assert!(
            entry["loads"]
                .as_str()
                .unwrap()
                .contains("MissingOptionalLibraryError"),
            "{file}"
        );
        assert!(entry.get("operator").is_none(), "{file}");
    }
    // `qasm3.loads_experimental` stopped at `ctrl @ cz q[2], q[0], q[1];`
    // (it counted cz's two qubits and not the control the modifier adds; the
    // console error is quoted in the README) and at `reset`, which it does
    // not implement.
    assert!(
        results["ours"]["ours_all_gates.qasm"]["loads_experimental"]
            .as_str()
            .unwrap()
            .contains("errors during parsing")
    );
    assert!(
        results["ours"]["ours_dynamic.qasm"]["loads_experimental"]
            .as_str()
            .unwrap()
            .contains("Reset")
    );
    assert!(fixture("ours_all_gates.qasm").contains("ctrl @ cz q[2], q[0], q[1];"));
}
