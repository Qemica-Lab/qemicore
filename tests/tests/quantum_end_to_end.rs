//! The quantum documents, end to end through the library entry point
//! (`qemicore::workflow::quantum`): a Hamiltonian becomes a circuit, the
//! circuit is simulated, and what comes back is held to something this stack
//! did not compute.
//!
//! The references, in the order the tests use them:
//!
//! - the closed form of minimal-basis H2 — the lower root of the 2×2
//!   configuration-interaction matrix over the integrals of Szabo and
//!   Ostlund, *Modern Quantum Chemistry* (Dover, 1996), chapter 3 — and the
//!   exact diagonalisation of the same Hamiltonian by `qemicore_ops`, which
//!   knows nothing of circuits;
//! - the circuits the constructions of `qemicore_qir` return when called
//!   directly, for the text the documents carry between the verbs;
//! - the closed-form properties of a GHZ state;
//! - the exact statevector, and the error bound a truncation reports;
//! - a resource trace counted by hand.

use qemicore::common::ctx::Ctx;
use qemicore::interop::{qasm3, qir_llvm};
use qemicore::ops::{Complex, PauliSum, fock, jordan_wigner};
use qemicore::qir::circuit::{Circuit, Gate};
use qemicore::qir::{block_encoding, optimize, trotter, walk};
use qemicore::sim::statevector;
use qemicore::tensor::dense::Matrix;
use qemicore::workflow::quantum::{
    self, CompileData, ConvertData, Data, REQUEST_SCHEMA, Response, SimulateData, Status,
};
use serde_json::{Value, json};

/// H2 in STO-3G at R = 1.4 bohr, in its two molecular orbitals: the dump
/// `qemicore_interop` is tested on, from the integrals of Szabo and Ostlund.
const H2: &str = include_str!("../../crates/qemicore-interop/tests/fixtures/h2_sto3g.fcidump");

const H11: f64 = -1.2528;
const H22: f64 = -0.4756;
const J11: f64 = 0.6746;
const J22: f64 = 0.6975;
const J12: f64 = 0.6636;
const K12: f64 = 0.1813;
const CORE: f64 = 1.0 / 1.4;

fn run(task: &Value) -> Response {
    let request = json!({"schema": REQUEST_SCHEMA, "task": task}).to_string();
    quantum::execute(&Ctx::new(), &quantum::parse(&request).expect("parses")).expect("identity")
}

fn compiled(task: &Value) -> CompileData {
    let response = run(task);
    assert_eq!(response.status, Status::Ok, "{:?}", response.error);
    match response.data {
        Some(Data::Compile(data)) => *data,
        other => panic!("not a compile: {other:?}"),
    }
}

fn simulated(task: &Value) -> SimulateData {
    let response = run(task);
    assert_eq!(response.status, Status::Ok, "{:?}", response.error);
    match response.data {
        Some(Data::Simulate(data)) => *data,
        other => panic!("not a simulation: {other:?}"),
    }
}

fn converted(task: &Value) -> ConvertData {
    let response = run(task);
    assert_eq!(response.status, Status::Ok, "{:?}", response.error);
    match response.data {
        Some(Data::Convert(data)) => *data,
        other => panic!("not a conversion: {other:?}"),
    }
}

/// The H2 Hamiltonian with its core energy, built from the six integrals by
/// hand and not from the dump: the total energies are its eigenvalues.
fn h2_by_hand() -> PauliSum {
    let mut one = Matrix::zeros(2, 2);
    one.set(0, 0, H11);
    one.set(1, 1, H22);
    let mut two = vec![0.0; 16];
    let mut put =
        |p: usize, q: usize, r: usize, s: usize, v: f64| two[((p * 2 + q) * 2 + r) * 2 + s] = v;
    put(0, 0, 0, 0, J11);
    put(1, 1, 1, 1, J22);
    put(0, 0, 1, 1, J12);
    put(1, 1, 0, 0, J12);
    for (p, q, r, s) in [(0, 1, 0, 1), (0, 1, 1, 0), (1, 0, 0, 1), (1, 0, 1, 0)] {
        put(p, q, r, s, K12);
    }
    let mut h = jordan_wigner::hamiltonian(&one, &two).expect("maps");
    h.add(qemicore::ops::PauliString::IDENTITY, Complex::real(CORE));
    h
}

/// The full-CI total energy of minimal-basis H2, with no code in it: two
/// electrons in two orbitals of different symmetry mix only the two
/// closed-shell determinants, coupled by `K12`.
fn h2_closed_form() -> f64 {
    let (e1, e2) = (2.0 * H11 + J11, 2.0 * H22 + J22);
    0.5 * (e1 + e2) - (0.25 * (e1 - e2) * (e1 - e2) + K12 * K12).sqrt() + CORE
}

/// The exact ground state by `qemicore_ops`, held to the closed form and to
/// the tabulated value before anything is compared with it.
fn h2_exact() -> (f64, Vec<f64>) {
    let (energy, vector) = fock::ground_state(&Ctx::new(), &h2_by_hand()).expect("diagonalises");
    assert!((energy - h2_closed_form()).abs() < 1e-12, "{energy}");
    // Szabo and Ostlund's full-CI energy, to what four-figure integrals give.
    assert!((energy - (-1.1373)).abs() < 1e-4, "{energy}");
    (energy, vector)
}

fn phase_register(data: &CompileData) -> Vec<usize> {
    let register = data
        .registers
        .iter()
        .find(|r| r.role == "phase")
        .expect("a phase register");
    (register.start..register.start + register.len).collect()
}

/// Simulate a compiled circuit on the statevector backend and return the
/// readout integers of its phase register, most frequent first.
fn readouts(data: &CompileData, shots: usize) -> Vec<(u64, usize)> {
    let simulation = simulated(&json!({"verb": "simulate",
        "circuit": {"format": "qasm3", "text": data.exports.qasm3.as_ref().expect("exported")},
        "backend": "statevector", "seed": 11, "shots": shots,
        "sample_qubits": phase_register(data)}));
    let samples = simulation.samples.expect("samples");
    assert_eq!(samples.counts.iter().map(|c| c.count).sum::<usize>(), shots);
    samples
        .counts
        .iter()
        .map(|c| (c.index.expect("a register under 64 bits"), c.count))
        .collect()
}

fn nearest(x: f64) -> u64 {
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "a rounded readout position, a small non-negative number"
    )]
    let rounded = x.round() as u64;
    rounded
}

fn qpe_over_walk(bits: u32, initial_state: &Value) -> (CompileData, f64, u64) {
    let data = compiled(&json!({"verb": "compile",
        "hamiltonian": {"format": "fcidump", "text": H2},
        "construction": {"kind": "qpe", "bits": bits, "measure": false,
            "over": {"kind": "walk"}},
        "initial_state": initial_state,
        "export": ["qasm3"]}));
    assert_eq!(data.construction, "qpe over walk");
    // λ is the one-norm of the Hamiltonian, core energy included, and that is
    // a property of the operator the hand-built sum has too.
    let lambda = data.lambda.expect("a walk has a normalisation");
    assert!((lambda - h2_by_hand().one_norm()).abs() < 1e-12, "{lambda}");
    let readout = data.readout.clone().expect("a readout");
    assert_eq!((readout.unitary, readout.bits), ("walk", bits as usize));
    let grid = f64::from(1u32 << bits);
    assert!((readout.energy_step - lambda * std::f64::consts::TAU / grid).abs() < 1e-12);
    // The selection register is prepared, by default, because the walk needs it.
    let preparation = data.preparation.clone().expect("a preparation");
    assert!(preparation.selection_prepared);
    // One controlled walk per power of two, and one inverse transform.
    let calls = (1u64 << bits) - 1;
    assert_eq!(data.structure.select, calls);
    assert_eq!(data.structure.prepare, 2 * calls);
    assert_eq!(data.structure.fourier, 1);

    let (energy, _) = h2_exact();
    // The walk's eigenphases for the ground state are ±arccos(E/λ); on the
    // grid of the phase register that is this position and its mirror.
    let position = (energy / lambda).acos() / std::f64::consts::TAU * grid;
    (data, position, nearest(position))
}

/// Phase estimation over the qubitization walk, from the Hartree–Fock
/// determinant `|1100⟩` (α and β of the bonding orbital, qubits 0 and 1),
/// supplied as `initial_state.system.basis`. Its overlap with the ground
/// state is 0.99, so the two most frequent readouts are the two grid points
/// nearest ±arccos(E/λ), and either decodes to the exact energy within one
/// step of the register.
#[test]
fn phase_estimation_over_the_walk_reads_the_h2_energy_from_hartree_fock() {
    let bits = 5;
    let (data, position, expected) = qpe_over_walk(bits, &json!({"system": {"basis": "1100"}}));
    assert_eq!(data.preparation.as_ref().map(|p| p.system), Some("basis"));
    let lambda = data.lambda.unwrap();
    let step = data.readout.as_ref().unwrap().energy_step;
    let (energy, _) = h2_exact();
    let shots = 2048;
    let counts = readouts(&data, shots);
    let mirror = (1 << bits) - expected;
    let top: Vec<u64> = counts.iter().take(2).map(|c| c.0).collect();
    assert!(
        top.contains(&expected) && top.contains(&mirror),
        "{top:?} is not {expected} and {mirror} (the phase sits at {position:.3})"
    );
    // Each sign of the eigenphase takes half the weight.
    for (m, count) in counts.iter().take(2) {
        assert!(*count > shots / 4, "readout {m}: {count} of {shots}");
        #[allow(clippy::cast_precision_loss, reason = "a readout below 2^5")]
        let decoded = lambda * (std::f64::consts::TAU * *m as f64 / f64::from(1u32 << bits)).cos();
        assert!(
            (decoded - energy).abs() <= step,
            "readout {m} decodes to {decoded}, {energy} is exact, a step is {step}"
        );
    }
}

/// The same from the exact ground state, supplied as
/// `initial_state.system.amplitudes` — the real eigenvector `qemicore_ops`
/// returns, prepared by the rotation tree. Nothing but the ground state's two
/// eigenphases is then in the register.
#[test]
fn phase_estimation_over_the_walk_reads_the_h2_energy_from_the_eigenstate() {
    let bits = 5;
    let (_, vector) = h2_exact();
    let (data, position, expected) =
        qpe_over_walk(bits, &json!({"system": {"amplitudes": vector}}));
    assert_eq!(
        data.preparation.as_ref().map(|p| p.system),
        Some("amplitudes")
    );
    let shots = 2048;
    let counts = readouts(&data, shots);
    let mirror = (1 << bits) - expected;
    let on_peaks: usize = counts
        .iter()
        .filter(|c| c.0 == expected || c.0 == mirror)
        .map(|c| c.1)
        .sum();
    // The phase is `offset` of a step from its grid point, and textbook phase
    // estimation then reads that point with probability sinc²(offset) at
    // least (Nielsen and Chuang, Sec. 5.2.1) — for both signs alike.
    let offset = (position - position.round()).abs() * std::f64::consts::PI;
    let floor = (offset.sin() / offset).powi(2) - 0.05;
    #[allow(clippy::cast_precision_loss, reason = "shot counts")]
    let fraction = on_peaks as f64 / shots as f64;
    assert!(
        fraction > floor,
        "{fraction} of the shots on {expected} and {mirror}; at least {floor} expected"
    );
}

/// Phase estimation over a second-order product formula, from Hartree–Fock.
/// The register reads `-E·t/2π`, with the formula's own error in it; two
/// steps at `t = 1` keep that well under a step of a seven-bit register.
#[test]
fn phase_estimation_over_a_product_formula_reads_the_h2_energy() {
    let (bits, time) = (7u32, 1.0);
    let data = compiled(&json!({"verb": "compile",
        "hamiltonian": {"format": "fcidump", "text": H2},
        "construction": {"kind": "qpe", "bits": bits, "measure": false,
            "over": {"kind": "trotter", "time": time, "order": 2, "steps": 2}},
        "initial_state": {"system": {"basis": "1100"}},
        "export": ["qasm3"]}));
    assert_eq!(data.construction, "qpe over trotter");
    assert_eq!(data.lambda, None);
    // A product formula has no selection register to prepare.
    assert_eq!(
        data.preparation.as_ref().map(|p| p.selection_prepared),
        Some(false)
    );
    assert!(data.registers.iter().all(|r| r.role != "selection"));
    let readout = data.readout.clone().expect("a readout");
    let grid = f64::from(1u32 << bits);
    assert!((readout.energy_step - std::f64::consts::TAU / (time * grid)).abs() < 1e-12);

    let (energy, _) = h2_exact();
    let expected = nearest(-energy * time / std::f64::consts::TAU * grid);
    let counts = readouts(&data, 2048);
    let (m, count) = counts[0];
    assert_eq!(m, expected, "{counts:?}");
    assert!(count > 1024, "{counts:?}");
    // Decoded by the formula the result states: m is below half the grid.
    #[allow(clippy::cast_precision_loss, reason = "a readout below 2^7")]
    let decoded = -std::f64::consts::TAU * m as f64 / (time * grid);
    assert!(
        (decoded - energy).abs() <= readout.energy_step,
        "{decoded} against {energy}"
    );
}

/// What the compile verb exports is the circuit the construction returns
/// when called directly, to the bit, and simulating the exported text gives
/// the state of that circuit.
#[test]
fn the_exported_circuit_is_the_one_the_construction_returns() {
    let ctx = Ctx::new();
    let h = h2_by_hand();
    let cases: [(Value, Circuit); 3] = [
        (
            json!({"kind": "trotter", "time": 0.7, "order": 2, "steps": 3}),
            trotter::run(&ctx, &h, 0.7, trotter::Options { order: 2, steps: 3 })
                .unwrap()
                .circuit,
        ),
        (
            json!({"kind": "block_encoding"}),
            block_encoding::run(&ctx, &h).unwrap().circuit,
        ),
        (
            json!({"kind": "walk"}),
            walk::run(&ctx, &h).unwrap().circuit,
        ),
    ];
    for (construction, lowered) in cases {
        // In memory: Hartree–Fock, then the construction, then the standard
        // pipeline — the three things the request below asks for.
        let mut direct = Circuit::new(lowered.qubits(), 0).unwrap();
        direct.gate(Gate::X, &[0]).unwrap();
        direct.gate(Gate::X, &[1]).unwrap();
        direct.append(&lowered).unwrap();
        let direct = optimize::run(&ctx, &direct, optimize::Options::default())
            .unwrap()
            .circuit;

        let data = compiled(&json!({"verb": "compile",
            "hamiltonian": {"format": "fcidump", "text": H2},
            "construction": construction,
            "initial_state": {"system": {"basis": "1100"}, "selection": "zero"},
            "export": ["qasm3"]}));
        let text = data.exports.qasm3.clone().expect("exported");
        let imported = qasm3::run(&ctx, &text).expect("reads back");
        assert_eq!(imported, direct, "{construction}");
        assert_eq!(data.gates_after.gates, direct.len());
        assert_eq!(data.qubits, direct.qubits());

        let options = statevector::Options::default();
        let want = statevector::run(&ctx, &direct, &options).unwrap().state;
        let got = statevector::run(&ctx, &imported, &options).unwrap().state;
        for (a, b) in want.amplitudes().iter().zip(got.amplitudes()) {
            assert_eq!(
                (a.re.to_bits(), a.im.to_bits()),
                (b.re.to_bits(), b.im.to_bits())
            );
        }

        // Through the simulate verb the state is seen by its expectation
        // values; `qemicore_ops` applies the operator to the amplitudes
        // without a simulator. A wider register pads the operator with
        // identities, so its value on the first four qubits is the same.
        if direct.qubits() == h.qubits() {
            let energy = fock::expectation(&h, want.amplitudes()).unwrap();
            let simulation = simulated(&json!({"verb": "simulate",
                "circuit": {"format": "qasm3", "text": text}, "backend": "statevector",
                "observables": [{"name": "energy",
                    "operator": {"format": "fcidump", "text": H2}}]}));
            let value = &simulation.expectations[0];
            assert!(
                (value.value - energy).abs() < 1e-12,
                "{} {energy}",
                value.value
            );
            assert!(value.imaginary.abs() < 1e-12);
            assert_eq!(value.operator.core_energy_included, Some(true));
        }
    }
}

/// A circuit goes from OpenQASM to QIR and back and is the same text, and the
/// QIR in between reads as the same circuit.
#[test]
fn a_circuit_converts_to_qir_and_back_unchanged() {
    let ctx = Ctx::new();
    let mut circuit = Circuit::new(4, 3).unwrap();
    for (gate, qubits) in [
        (Gate::H, &[0][..]),
        (Gate::Cx, &[0, 1]),
        (Gate::Rz(0.3), &[1]),
        (Gate::Ry(-1.25e-3), &[2]),
        (Gate::T, &[2]),
        (Gate::Tdg, &[3]),
        (Gate::S, &[3]),
        (Gate::Ccx, &[0, 1, 2]),
        (Gate::Cz, &[2, 3]),
        (Gate::Swap, &[0, 3]),
    ] {
        circuit.gate(gate, qubits).unwrap();
    }
    circuit.add_global_phase(0.25).unwrap();
    for bit in 0..3 {
        circuit.measure(bit + 1, bit).unwrap();
    }
    let source = qasm3::export(&circuit);

    let to_qir = converted(&json!({"verb": "convert", "from": "qasm3", "text": source}));
    assert_eq!((to_qir.qubits, to_qir.clbits), (Some(4), Some(3)));
    assert_eq!(to_qir.instructions, Some(circuit.len()));
    let module = to_qir.text.expect("QIR text");
    assert!(module.contains("base_profile"), "{module}");
    assert_eq!(qir_llvm::run(&ctx, &module).expect("reads"), circuit);

    let back = converted(&json!({"verb": "convert", "from": "qir", "to": "qasm3",
        "text": module}));
    assert_eq!(back.text.as_deref(), Some(source.as_str()));

    // What the base profile cannot hold is refused by its writer, in its
    // words, and the conversion fails with them.
    let mut conditioned = Circuit::new(1, 1).unwrap();
    conditioned.measure(0, 0).unwrap();
    conditioned.gate_if(0, Gate::X, &[0]).unwrap();
    let refusal = qir_llvm::export(&conditioned).unwrap_err();
    let response = run(&json!({"verb": "convert", "from": "qasm3",
        "text": qasm3::export(&conditioned)}));
    assert_eq!(response.status, Status::Fail);
    assert_eq!(response.error, Some(refusal));

    // Likewise a qubit used again after it was measured, and one measured
    // twice: the base profile places every irreversible operation after
    // every gate and allows one per qubit. OpenQASM holds both circuits; the
    // QIR writer refuses each, and the conversion fails with its words.
    let mut reused = Circuit::new(2, 1).unwrap();
    reused.gate(Gate::H, &[0]).unwrap();
    reused.measure(0, 0).unwrap();
    reused.gate(Gate::Cx, &[0, 1]).unwrap();
    let mut remeasured = Circuit::new(1, 2).unwrap();
    remeasured.measure(0, 0).unwrap();
    remeasured.measure(0, 1).unwrap();
    for (circuit, names) in [
        (&reused, "a gate after a measurement or reset"),
        (&remeasured, "a second measurement or reset of qubit 0"),
    ] {
        let refusal = qir_llvm::export(circuit).unwrap_err();
        assert_eq!(refusal.code(), "UNSUPPORTED", "{refusal}");
        assert!(refusal.to_string().contains(names), "{refusal}");
        let source = qasm3::export(circuit);
        assert_eq!(
            &qasm3::run(&ctx, &source).expect("OpenQASM holds it"),
            circuit
        );
        let response = run(&json!({"verb": "convert", "from": "qasm3", "text": source}));
        assert_eq!(response.status, Status::Fail);
        assert_eq!(response.error, Some(refusal));
    }
}

/// An operator goes between the dialects and keeps its coefficients to the
/// bit; a dump becomes the operator its integrals define.
#[test]
fn operators_convert_between_dialects_and_from_a_dump() {
    let ctx = Ctx::new();
    let labels = converted(&json!({"verb": "convert", "from": "fcidump",
        "to": "qiskit_labels", "text": H2}));
    let summary = labels.operator.clone().expect("a summary");
    assert_eq!(
        (summary.qubits, summary.orbitals, summary.electrons),
        (4, Some(2), Some(2))
    );
    assert_eq!(summary.core_energy, Some(CORE));
    assert!(
        summary
            .mapping
            .expect("stated")
            .starts_with("jordan_wigner")
    );
    assert!(
        labels
            .convention
            .expect("stated")
            .contains("rightmost letter acts on qubit 0")
    );

    // Read back with the interop reader, it is the hand-built Hamiltonian.
    let dialect = qemicore::interop::operator_text::Dialect::QiskitLabels;
    let text = labels.text.expect("text");
    let read = qemicore::interop::operator_text::run(&ctx, &text, dialect, 4).unwrap();
    let by_hand = h2_by_hand();
    assert_eq!(read.len(), by_hand.len());
    for (string, coefficient) in by_hand.terms() {
        let got = read.coefficient(string);
        assert!(
            (got.re - coefficient.re).abs() < 1e-15 && got.im == 0.0,
            "{string:?}"
        );
    }

    // Without the core energy only the identity term moves, by that energy.
    let electronic = converted(&json!({"verb": "convert", "from": "fcidump",
        "to": "qiskit_labels", "text": H2, "core_energy": false}));
    let bare = electronic.operator.expect("a summary");
    assert_eq!(bare.core_energy_included, Some(false));
    assert!((summary.identity_coefficient - bare.identity_coefficient - CORE).abs() < 1e-15);

    // Labels to brackets and back is the identity on the text.
    let brackets = converted(&json!({"verb": "convert", "from": "qiskit_labels",
        "to": "openfermion_qubit", "qubits": 4, "text": text}));
    let again = converted(&json!({"verb": "convert", "from": "openfermion_qubit",
        "to": "qiskit_labels", "qubits": 4, "text": brackets.text.expect("text")}));
    assert_eq!(again.text.as_deref(), Some(text.as_str()));

    // A fermion operator is mapped by Jordan–Wigner: the number operator of
    // mode 1 is (1 - Z1)/2.
    let number = converted(&json!({"verb": "convert", "from": "openfermion_fermion",
        "to": "openfermion_qubit", "qubits": 2, "text": "1.0 [1^ 1]\n"}));
    let read = qemicore::interop::operator_text::run(
        &ctx,
        &number.text.expect("text"),
        qemicore::interop::operator_text::Dialect::OpenFermionQubit,
        2,
    )
    .unwrap();
    let z1 = qemicore::ops::PauliString::single(1, qemicore::ops::Pauli::Z);
    assert_eq!(
        read.coefficient(&qemicore::ops::PauliString::IDENTITY),
        Complex::real(0.5)
    );
    assert_eq!(read.coefficient(&z1), Complex::real(-0.5));
}

fn ghz(qubits: usize, measured: bool) -> String {
    use std::fmt::Write as _;
    let mut text = format!("OPENQASM 3.0;\ninclude \"stdgates.inc\";\nqubit[{qubits}] q;\n");
    if measured {
        let _ = writeln!(text, "bit[{qubits}] c;");
    }
    text.push_str("h q[0];\n");
    for j in 1..qubits {
        let _ = writeln!(text, "cx q[{}], q[{j}];", j - 1);
    }
    if measured {
        text.push_str("c = measure q;\n");
    }
    text
}

/// A GHZ state on 1200 qubits: `auto` sends a Clifford circuit to the
/// stabilizer tableau at a width no amplitude array could hold, and the
/// state has the closed-form properties of `(|0…0⟩ + |1…1⟩)/√2`.
#[test]
fn a_wide_clifford_circuit_is_routed_to_the_stabilizer_backend() {
    let qubits = 1200;
    assert!(qubits > statevector::MAX_QUBITS);
    let observable = |name: &str, text: &str| {
        json!({"name": name, "operator":
            {"format": "openfermion_qubit", "qubits": 64, "text": text}})
    };
    let simulation = simulated(&json!({"verb": "simulate",
    "circuit": {"format": "qasm3", "text": ghz(qubits, false)},
    "seed": 5, "shots": 24, "sample_qubits": [0, 600, 1199],
    "observables": [
        observable("zz", "1.0 [Z0 Z63]\n"),
        observable("z", "1.0 [Z7]\n"),
        observable("x", "1.0 [X0]\n"),
        observable("sum", "0.25 [Z1 Z2] +\n-0.5 [Z3 Z40] +\n3.0 [Y5]\n"),
    ]}));
    assert_eq!(simulation.backend, "stabilizer");
    assert_eq!(simulation.requested, quantum::Backend::Auto);
    assert!(
        simulation.reason.contains("Clifford"),
        "{}",
        simulation.reason
    );
    assert_eq!(
        (simulation.qubits, simulation.instructions),
        (qubits, qubits)
    );
    // Any two qubits agree, no single one is polarised, and X on one qubit
    // of a GHZ state of three or more has no expectation.
    let values: Vec<f64> = simulation.expectations.iter().map(|e| e.value).collect();
    assert_eq!(values, [1.0, 0.0, 0.0, -0.25]);
    // Every shot reads all zeros or all ones, and both occur.
    let samples = simulation.samples.expect("samples");
    let outcomes: Vec<(&str, Option<u64>)> = samples
        .counts
        .iter()
        .map(|c| (c.bits.as_str(), c.index))
        .collect();
    assert_eq!(samples.counts.iter().map(|c| c.count).sum::<usize>(), 24);
    assert_eq!(outcomes.len(), 2, "{outcomes:?}");
    assert!(outcomes.contains(&("000", Some(0))) && outcomes.contains(&("111", Some(7))));

    // Measured, the whole register collapses to one of the two.
    let measured = simulated(&json!({"verb": "simulate",
        "circuit": {"format": "qasm3", "text": ghz(qubits, true)}, "seed": 5}));
    assert_eq!(measured.backend, "stabilizer");
    assert_eq!(measured.measurements, qubits);
    let bits = measured.classical_bits;
    assert_eq!(bits.len(), qubits);
    assert!(bits == "0".repeat(qubits) || bits == "1".repeat(qubits));
    assert_eq!(measured.classical_value, None);
}

/// The four backends read one measurement stream: on one seed a circuit all
/// of them can execute gives the same classical bits on each, and over a few
/// seeds a GHZ state is read as all zeros and as all ones.
#[test]
fn the_backends_agree_outcome_for_outcome_on_one_seed() {
    let text = ghz(12, true);
    let mut seen = std::collections::BTreeSet::new();
    for seed in 0..6 {
        let mut outcomes = Vec::new();
        for backend in ["auto", "stabilizer", "statevector", "mps", "logical"] {
            let simulation = simulated(&json!({"verb": "simulate",
                "circuit": {"format": "qasm3", "text": text}, "backend": backend,
                "seed": seed}));
            assert_eq!(simulation.measurements, 12);
            outcomes.push(simulation.classical_value.expect("twelve bits"));
        }
        assert!(
            outcomes.iter().all(|o| *o == outcomes[0]),
            "seed {seed}: {outcomes:?}"
        );
        assert!(outcomes[0] == 0 || outcomes[0] == 0xFFF, "{outcomes:?}");
        seen.insert(outcomes[0]);
    }
    assert_eq!(seen.len(), 2, "six seeds read only {seen:?}");
}

/// A circuit that entangles more than a bond of two can carry: the
/// matrix-product backend truncates, says how much, and the values it gives
/// are within the bound it reports of the exact ones.
#[test]
fn a_truncated_matrix_product_run_reports_what_it_lost() {
    use std::fmt::Write as _;
    let qubits = 8;
    let mut text = format!("OPENQASM 3.0;\ninclude \"stdgates.inc\";\nqubit[{qubits}] q;\n");
    for layer in 0..3 {
        for j in 0..qubits {
            let angle = 0.3 + 0.17 * f64::from(j) + 0.41 * f64::from(layer);
            let _ = writeln!(text, "ry({angle}) q[{j}];");
        }
        for j in (layer % 2..qubits - 1).step_by(2) {
            let _ = writeln!(text, "cx q[{j}], q[{}];", j + 1);
        }
        for j in ((layer + 1) % 2..qubits - 1).step_by(2) {
            let _ = writeln!(text, "cx q[{j}], q[{}];", j + 1);
        }
    }
    let observables = json!([
        {"name": "z0", "operator": {"format": "qiskit_labels", "qubits": 8, "text": "1.0 * IIIIIIIZ\n"}},
        {"name": "z3z4", "operator": {"format": "qiskit_labels", "qubits": 8, "text": "1.0 * IIIZZIII\n"}},
        {"name": "x7", "operator": {"format": "qiskit_labels", "qubits": 8, "text": "1.0 * XIIIIIII\n"}},
    ]);
    let task = |backend: &str, mps: Value| {
        let mut task = json!({"verb": "simulate", "circuit": {"format": "qasm3", "text": text},
            "backend": backend, "observables": observables});
        if !mps.is_null() {
            task["mps"] = mps;
        }
        task
    };
    let exact = simulated(&task("statevector", Value::Null));
    assert_eq!(exact.truncation, None);

    // Uncapped (the default bond of 64 is past the 16 a cut of 8 qubits can
    // need), nothing is lost and the values are the exact ones.
    let whole = simulated(&task("mps", Value::Null));
    let report = whole.truncation.clone().expect("a report");
    assert_eq!(report.max_bond, qemicore::sim::mps::DEFAULT_MAX_BOND);
    // What the rank rule drops is rounding residue, and is still reported.
    assert_eq!(report.truncations, 0);
    assert!(report.discarded_weight < 1e-24, "{report:?}");
    assert!((report.norm_squared - 1.0).abs() < 1e-12);
    for (a, b) in whole.expectations.iter().zip(&exact.expectations) {
        assert!(
            (a.value - b.value).abs() < 1e-10,
            "{}: {} {}",
            a.name,
            a.value,
            b.value
        );
    }

    let capped = simulated(&task("mps", json!({"max_bond": 2})));
    assert_eq!(capped.backend, "mps");
    let report = capped.truncation.clone().expect("a report");
    assert_eq!((report.max_bond, report.cutoff), (2, 0.0));
    assert!(
        report.truncations > 0 && report.discarded_weight > 1e-6,
        "{report:?}"
    );
    assert!(report.largest_bond <= 2);
    assert!(report.bounds_apply);
    // Each truncation is an orthogonal projection: the norm fell by exactly
    // what was discarded, and the state was not renormalised.
    assert!((report.norm_squared - (1.0 - report.discarded_weight)).abs() < 1e-10);
    assert!(report.error_norm_bound >= report.discarded_weight.sqrt() - 1e-12);
    let infidelity = (report.error_norm_bound.powi(2) / report.norm_squared).min(1.0);
    assert!((report.infidelity_bound - infidelity).abs() < 1e-12);
    // |<phi|P|phi> - <psi|P|psi>| <= (|phi| + |psi|)·|phi - psi| <= 2·bound.
    let mut moved = 0.0_f64;
    for (a, b) in capped.expectations.iter().zip(&exact.expectations) {
        let difference = (a.value - b.value).abs();
        assert!(
            difference <= 2.0 * report.error_norm_bound + 1e-12,
            "{}: {difference} against a bound of {}",
            a.name,
            report.error_norm_bound
        );
        moved = moved.max(difference);
    }
    // The cap did change the answer: the report is not about nothing.
    assert!(moved > 1e-6, "{moved}");
}

/// The logical backend on a program small enough to count by hand.
///
/// ```text
/// h q0 · t q0 · cx q0,q1 · ccx q0,q1,q2 · rz(pi/4) q2 · s q1 · measure q0
/// ```
///
/// `rz(π/4)` is `T` up to a global phase, so the lowered program has two `T`
/// gates, one Toffoli and three Clifford gates (`h`, `cx`, `s`). The first
/// `T` is in layer 1 on `q0`; `cx` and `ccx` carry that layer to `q2`, where
/// the second `T` makes layer 2. The longest chain is `h, t, cx, ccx` and
/// then one more gate on any of the three qubits: depth 5.
#[test]
fn a_logical_run_reports_the_trace_counted_by_hand() {
    let text = "OPENQASM 3.0;\ninclude \"stdgates.inc\";\nqubit[3] q;\nbit[1] c;\n\
                h q[0];\nt q[0];\ncx q[0], q[1];\nccx q[0], q[1], q[2];\n\
                rz(pi/4) q[2];\ns q[1];\nc[0] = measure q[0];\n";
    let simulation = simulated(&json!({"verb": "simulate",
        "circuit": {"format": "qasm3", "text": text}, "backend": "logical", "seed": 3}));
    assert_eq!(simulation.backend, "statevector");
    assert!(
        simulation.reason.contains("statevector"),
        "{}",
        simulation.reason
    );
    let trace = simulation.logical.expect("a trace");
    assert_eq!(
        (
            trace.qubits,
            trace.t_count,
            trace.toffoli_count,
            trace.clifford_count
        ),
        (3, 2, 1, 3)
    );
    assert_eq!(
        (
            trace.measurement_count,
            trace.reset_count,
            trace.conditioned_count
        ),
        (1, 0, 0)
    );
    assert_eq!(
        (trace.t_depth, trace.toffoli_depth, trace.logical_depth),
        (2, 1, 5)
    );
    assert_eq!((trace.peak_live_qubits, trace.rotations_lowered), (3, 1));
    assert!(trace.largest_angle_snap < 1e-15);
    assert_eq!(
        (simulation.measurements, simulation.classical_bits.len()),
        (1, 1)
    );

    // The compile verb gives the same trace for a circuit that is in the
    // gate set, and says why for one that is not.
    let exact = compiled(&json!({"verb": "compile",
        "construction": {"kind": "state_prep", "amplitudes": [0.0, 1.0]}}));
    let trace = exact.logical.trace.expect("X is a logical program");
    assert_eq!(
        (trace.qubits, trace.t_count, trace.toffoli_count),
        (1, 0, 0)
    );
    let generic = compiled(&json!({"verb": "compile",
        "construction": {"kind": "state_prep", "amplitudes": [0.6, 0.8]}}));
    assert_eq!(generic.logical.trace, None);
    let refusal = generic.logical.refusal.expect("a refusal");
    assert!(refusal.to_string().contains("multiple of π/4"), "{refusal}");
    assert_eq!(generic.gates_after.rotations, 1);
}
