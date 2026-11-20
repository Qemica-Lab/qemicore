//! OpenQASM 3 written by this crate and read by a real third-party reader:
//! Qiskit 2.4.2's `qasm3.loads` (`qiskit_qasm3_import` 0.6.0).
//!
//! Everything under `tests/fixtures/qiskit_loads/` was produced once,
//! offline, on 2026-10-18. The `ours_*.qasm` files are [`export`] of the
//! circuits built below — a Trotter step, a measured phase-estimation
//! fragment, Bell and GHZ states with measurement, every gate of the set
//! with a global phase, and a measure/reset/`if` circuit — written by
//! [`write_the_programs_for_qiskit`] and then read by the script printed in
//! that directory's `README.md`, which recorded in `qiskit_loads.json` what
//! Qiskit built from each: its instruction list and, with the final
//! measurements removed, its `Operator`. These tests never run Python.
//!
//! The first run of that script refused one file. The exporter then wrote a
//! conditioned gate as `if (c[i] == 1) { … }`, and Qiskit's importer takes a
//! condition only as `bit == const bool` or `bitarray == const int`. The
//! specification makes a `bit`-valued expression a legal condition and
//! leaves the comparison of a scalar `bit` with an integer literal
//! unsettled, so the exporter now writes `if (c[i]) { … }`, and the
//! recorded run is of that text. Every program here is read by Qiskit.

use std::path::{Path, PathBuf};

use qemicore_common::ctx::Ctx;
use qemicore_interop::qasm3::{self, export};
use qemicore_ops::{Complex, Pauli, PauliString, PauliSum};
use qemicore_qir::circuit::{Circuit, Gate, Instruction};
use qemicore_qir::program::Node;
use qemicore_qir::qpe;
use qemicore_qir::trotter::{Options as TrotterOptions, ProductFormula};
use serde_json::Value;

type Dense = Vec<Vec<Complex>>;

fn dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qiskit_loads")
}

fn fixture(name: &str) -> String {
    let path = dir().join(name);
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

fn results() -> Value {
    serde_json::from_str(&fixture("qiskit_loads.json")).expect("qiskit_loads.json")
}

fn number(value: &Value) -> f64 {
    value
        .as_f64()
        .unwrap_or_else(|| panic!("not a number: {value}"))
}

fn index(value: &Value) -> usize {
    usize::try_from(value.as_u64().expect("an index")).unwrap()
}

// ───────────────────────────── the circuits ─────────────────────────────

fn bell() -> Circuit {
    let mut c = Circuit::new(2, 2).unwrap();
    c.gate(Gate::H, &[0]).unwrap();
    c.gate(Gate::Cx, &[0, 1]).unwrap();
    c.measure(0, 0).unwrap();
    c.measure(1, 1).unwrap();
    c
}

fn ghz3() -> Circuit {
    let mut c = Circuit::new(3, 3).unwrap();
    c.gate(Gate::H, &[0]).unwrap();
    c.gate(Gate::Cx, &[0, 1]).unwrap();
    c.gate(Gate::Cx, &[1, 2]).unwrap();
    for q in 0..3 {
        c.measure(q, q).unwrap();
    }
    c
}

/// A two-qubit Hamiltonian with non-commuting terms and an identity offset.
fn hamiltonian() -> PauliSum {
    let mut h = PauliSum::new(2).unwrap();
    h.add(PauliString::single(0, Pauli::Z), Complex::real(0.39));
    h.add(PauliString::single(1, Pauli::Z), Complex::real(-0.21));
    h.add(PauliString { x: 0b11, z: 0 }, Complex::real(0.18));
    h.add(PauliString { x: 0b11, z: 0b11 }, Complex::real(0.18));
    h.add(PauliString::IDENTITY, Complex::real(-0.47));
    h
}

/// One second-order Trotter step of [`hamiltonian`] at `t = 0.7`.
fn trotter_step() -> Circuit {
    let options = TrotterOptions { order: 2, steps: 1 };
    let formula = ProductFormula::new(&hamiltonian(), 0.7, options).unwrap();
    formula.lower(&Ctx::new(), false).unwrap()
}

/// Phase estimation with two phase qubits over one first-order step of
/// `0.4 Z + 0.25 X` at `t = 0.5`, the phase register measured.
fn qpe_fragment() -> Circuit {
    let mut h = PauliSum::new(1).unwrap();
    h.add(PauliString::single(0, Pauli::Z), Complex::real(0.4));
    h.add(PauliString::single(0, Pauli::X), Complex::real(0.25));
    let formula = ProductFormula::new(&h, 0.5, TrotterOptions { order: 1, steps: 1 }).unwrap();
    let options = qpe::Options {
        bits: 2,
        measure: true,
    };
    qpe::run(&Ctx::new(), &Node::ProductFormula(formula), options)
        .unwrap()
        .circuit
}

/// Every gate of the set and a global phase: the circuit of
/// `tests/fixtures/qiskit/ours_all_gates.qasm`, which Qiskit's experimental
/// reader refused on 2026-10-15.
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

/// Measurement, reset and two conditioned gates: the circuit of
/// `tests/fixtures/qiskit/ours_dynamic.qasm`.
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

/// Each program handed to Qiskit, by file name.
fn programs() -> Vec<(&'static str, Circuit)> {
    vec![
        ("ours_bell.qasm", bell()),
        ("ours_ghz3.qasm", ghz3()),
        ("ours_trotter_step.qasm", trotter_step()),
        ("ours_qpe_fragment.qasm", qpe_fragment()),
        ("ours_all_gates.qasm", all_gates()),
        ("ours_dynamic.qasm", dynamic()),
    ]
}

/// Writes the programs into the directory named by
/// `QEMICORE_INTEROP_FIXTURE_OUT`. Run once, by hand, before the script;
/// the files it wrote are the ones committed, and the next test holds the
/// exporter to them.
#[test]
#[ignore = "writes fixture files; run by hand when the fixtures are regenerated"]
fn write_the_programs_for_qiskit() {
    let out = std::env::var("QEMICORE_INTEROP_FIXTURE_OUT").expect("QEMICORE_INTEROP_FIXTURE_OUT");
    for (file, circuit) in programs() {
        std::fs::write(Path::new(&out).join(file), export(&circuit)).unwrap();
    }
}

#[test]
fn the_exporter_still_writes_the_text_qiskit_read() {
    for (file, circuit) in programs() {
        assert_eq!(export(&circuit), fixture(file), "{file}");
        // And the text is ours: it reads back to the circuit.
        assert_eq!(
            qasm3::run(&Ctx::new(), &fixture(file)).unwrap(),
            circuit,
            "{file}"
        );
    }
}

#[test]
fn qiskit_read_every_program() {
    let results = results();
    assert_eq!(results["versions"]["qiskit"], "2.4.2");
    for (file, circuit) in programs() {
        let entry = &results["programs"][file];
        assert_eq!(entry["loads"], "parsed", "{file}: {}", entry["loads"]);
        assert_eq!(index(&entry["num_qubits"]), circuit.qubits(), "{file}");
        assert_eq!(index(&entry["num_clbits"]), circuit.clbits(), "{file}");
    }
}

// ─────────────────────────── the operators ───────────────────────────

/// The circuit's gates without its measurements, which in every program
/// compared here come after the last gate on their qubit.
fn unitary_part(circuit: &Circuit) -> Circuit {
    let mut out = Circuit::new(circuit.qubits(), 0).unwrap();
    out.add_global_phase(circuit.global_phase()).unwrap();
    for instruction in circuit.instructions() {
        match instruction {
            Instruction::Gate {
                gate,
                qubits,
                condition: None,
            } => {
                out.gate(*gate, qubits).unwrap();
            }
            Instruction::Measure { .. } => {}
            other => panic!("not a unitary circuit with final measurements: {other:?}"),
        }
    }
    out
}

fn ours(circuit: &Circuit) -> Dense {
    let m = qemicore_qir::unitary::matrix(&Ctx::new(), &unitary_part(circuit)).expect("unitary");
    (0..m.rows())
        .map(|i| (0..m.cols()).map(|j| m.get(i, j)).collect())
        .collect()
}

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

/// Qiskit's operator of each program equals ours entry by entry, global
/// phase included: Qiskit's `Operator` uses the same little-endian order
/// (qubit 0 least significant) and its importer carries `gphase` into the
/// circuit's global phase, so no phase is allowed between the two.
#[test]
fn qiskit_built_the_operator_we_wrote() {
    let results = results();
    for (file, circuit) in programs() {
        if file == "ours_dynamic.qasm" {
            continue;
        }
        let entry = &results["programs"][file];
        let theirs = qiskit_operator(entry);
        let mine = ours(&circuit);
        assert_eq!(theirs.len(), mine.len(), "{file}");
        let mut worst = 0.0_f64;
        for (a, b) in mine.iter().zip(&theirs) {
            for (x, y) in a.iter().zip(b) {
                worst = worst.max((*x - *y).abs());
            }
        }
        assert!(worst < 1e-12, "{file}: {worst:e}");
    }
    // The global phase was carried, not dropped: 0.3 for `ours_all_gates`.
    let phase = number(&results["programs"]["ours_all_gates.qasm"]["global_phase"]);
    assert!((phase - 0.3).abs() < 1e-15, "{phase}");
}

// ─────────────────────────── the dynamic circuit ───────────────────────────

/// Qiskit's instruction list for `ours_dynamic.qasm` is ours one for one,
/// each `if (c[0]) { g }` an `if_else` on clbit 0 equal to 1 whose block is
/// the one gate.
#[test]
fn qiskit_read_the_dynamic_program_as_its_instructions() {
    let results = results();
    let theirs = results["programs"]["ours_dynamic.qasm"]["instructions"]
        .as_array()
        .unwrap();
    let circuit = dynamic();
    assert_eq!(theirs.len(), circuit.instructions().len());
    let bits = |v: &Value| -> Vec<usize> { v.as_array().unwrap().iter().map(index).collect() };
    for (mine, theirs) in circuit.instructions().iter().zip(theirs) {
        let name = theirs["name"].as_str().unwrap();
        match mine {
            Instruction::Measure { qubit, clbit } => {
                assert_eq!(name, "measure");
                assert_eq!(bits(&theirs["qubits"]), [*qubit]);
                assert_eq!(bits(&theirs["clbits"]), [*clbit]);
            }
            Instruction::Reset { qubit } => {
                assert_eq!(name, "reset");
                assert_eq!(bits(&theirs["qubits"]), [*qubit]);
            }
            Instruction::Gate {
                gate,
                qubits,
                condition: None,
            } => {
                assert_eq!(name, gate.name());
                assert_eq!(&bits(&theirs["qubits"]), qubits);
            }
            Instruction::Gate {
                gate,
                qubits,
                condition: Some(c),
            } => {
                assert_eq!(name, "if_else");
                assert_eq!(index(&theirs["condition"]["clbit"]), *c);
                assert_eq!(theirs["condition"]["value"], true);
                let body = theirs["body"].as_array().unwrap();
                assert_eq!(body.len(), 1);
                assert_eq!(body[0]["name"], gate.name());
                assert_eq!(&bits(&body[0]["qubits"]), qubits);
                if let Some(angle) = gate.angle() {
                    assert_eq!(number(&body[0]["params"][0]).to_bits(), angle.to_bits());
                }
            }
        }
    }
}

/// The reproducer: the 2026-10-15 export of [`dynamic`], committed under
/// `tests/fixtures/qiskit/`, differs from today's only in its conditions,
/// and Qiskit's importer refused it there and nowhere else. The 2026-10-15
/// export of [`all_gates`], which the experimental reader refused at
/// `ctrl @ cz`, is the same text as today's and was read.
#[test]
fn the_export_before_2026_10_18_was_refused_at_its_condition() {
    let results = results();
    let old = &results["before_2026_10_18"];
    let verdict = old["ours_dynamic.qasm"]["loads"].as_str().unwrap();
    assert!(verdict.contains("9,4"), "{verdict}");
    assert!(verdict.contains("not 'bit == const int'"), "{verdict}");
    assert_eq!(old["ours_all_gates.qasm"]["loads"], "parsed");
    let path = |file: &str| {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/qiskit")
            .join(file)
    };
    let then = std::fs::read_to_string(path("ours_dynamic.qasm")).unwrap();
    assert_eq!(
        then,
        export(&dynamic()).replace("if (c[0]) ", "if (c[0] == 1) ")
    );
    assert_eq!(then.lines().nth(8), Some("if (c[0] == 1) { x q[1]; }"));
    let then = std::fs::read_to_string(path("ours_all_gates.qasm")).unwrap();
    assert_eq!(then, export(&all_gates()));
}
