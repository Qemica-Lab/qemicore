//! The hardware-result document: the round trip, every refusal by name, the
//! match of a result to its exported program, and documents written by the
//! Qiskit adapter (`adapters/qemicore-qiskit/`) against Qiskit's local
//! simulators.
//!
//! `tests/fixtures/hardware/` holds two programs written by
//! [`Submission::openqasm3`] with their hashes (`programs.json`, by
//! [`write_the_programs_for_the_adapter`]) and the documents the adapter
//! wrote for them, once, offline, on 2026-10-18, as that directory's
//! `README.md` records. These tests never run Python.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_interop::hardware::{
    self, Backend, Calibration, CircuitResult, ClbitOrder, Expectation, GateCalibration,
    HardwareResult, ProgramFormat, QubitCalibration, Refusal, Submission, export, program_hash,
    run, validate,
};
use qemicore_interop::qir_llvm::Version;
use qemicore_qir::circuit::{Circuit, Gate};
use serde_json::{Value, json};

fn dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/hardware")
}

fn fixture(name: &str) -> String {
    let path = dir().join(name);
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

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

/// A circuit whose outcome is not symmetric under reversal of the key:
/// `c[0] = 1`, `c[1] = 0`, `c[2] = 0`, so `c0_rightmost` writes `001`.
fn x_on_zero() -> Circuit {
    let mut c = Circuit::new(3, 3).unwrap();
    c.gate(Gate::X, &[0]).unwrap();
    for q in 0..3 {
        c.measure(q, q).unwrap();
    }
    c
}

/// A complete document exercising every field.
fn sample() -> HardwareResult {
    let (_, bell) = Submission::openqasm3(&bell()).unwrap();
    let mut metadata = BTreeMap::new();
    metadata.insert("transpiled_depth".into(), json!(3));
    let mut extra = BTreeMap::new();
    extra.insert("anharmonicity_hz".into(), json!(-3.1e8));
    HardwareResult {
        backend: Backend {
            vendor: "ibm".into(),
            device: "ibm_example".into(),
            simulator: false,
            software: BTreeMap::from([("qiskit".into(), "2.4.2".into())]),
        },
        job_id: Some("job-1".into()),
        submitted: Some("2026-10-18T09:12:03Z".into()),
        completed: Some("2026-10-18T09:14:41.5+02:00".into()),
        clbit_order: ClbitOrder::C0Rightmost,
        circuits: vec![CircuitResult {
            program: ProgramFormat::Openqasm3,
            circuit_hash: bell.hash,
            qubits: 2,
            clbits: 2,
            shots: 1000,
            counts: BTreeMap::from([
                ("00".into(), 480),
                ("01".into(), 11),
                ("10".into(), 9),
                ("11".into(), 500),
            ]),
            expectation_values: vec![Expectation {
                observable: "[Z0 Z1]".into(),
                value: 0.96,
                standard_error: Some(0.008_763_560_920_082_657),
                shots: None,
            }],
            layout: Some(vec![5, 6]),
            metadata,
        }],
        calibration: Some(Calibration {
            taken: Some("2026-10-18T08:00:00Z".into()),
            qubits: vec![QubitCalibration {
                qubit: 5,
                t1_s: Some(1.9e-4),
                t2_s: Some(1.1e-4),
                frequency_hz: Some(4.9e9),
                readout_error: Some(0.012),
                prob_meas1_prep0: Some(0.008),
                prob_meas0_prep1: Some(0.016),
                readout_duration_s: Some(1.56e-6),
                extra,
            }],
            gates: vec![GateCalibration {
                gate: "cz".into(),
                qubits: vec![5, 6],
                error: Some(0.004),
                duration_s: Some(6.8e-8),
                extra: BTreeMap::new(),
            }],
            extra: BTreeMap::new(),
        }),
    }
}

fn read(text: &str) -> HardwareResult {
    run(&Ctx::new(), text).unwrap_or_else(|e| panic!("{e}\n{text}"))
}

/// The field and message of a refusal.
fn refused(text: &str) -> (String, String) {
    match run(&Ctx::new(), text) {
        Err(QError::InvalidInput { field, message }) => (field, message),
        other => panic!("expected a refusal, got {other:?}"),
    }
}

/// The sample with one edit made to its JSON.
fn edited(edit: impl FnOnce(&mut Value)) -> String {
    let mut value: Value = serde_json::from_str(&export(&sample()).unwrap()).unwrap();
    edit(&mut value);
    serde_json::to_string_pretty(&value).unwrap()
}

// ───────────────────────────── round trip ─────────────────────────────

#[test]
fn export_then_read_is_the_identity_and_the_text_a_fixed_point() {
    let document = sample();
    let text = export(&document).unwrap();
    let back = read(&text);
    assert_eq!(back, document);
    assert_eq!(export(&back).unwrap(), text);
    // Every float bit for bit, not to a tolerance.
    let se = back.circuits[0].expectation_values[0]
        .standard_error
        .unwrap();
    assert_eq!(se.to_bits(), 0.008_763_560_920_082_657_f64.to_bits());
    // The header comes first, as written.
    assert!(text.starts_with("{\n  \"format\": \"qemicore.hardware-result\",\n  \"version\": 1,"));
}

#[test]
fn a_minimal_document_reads() {
    let (_, bell) = Submission::openqasm3(&bell()).unwrap();
    let text = format!(
        r#"{{"format": "qemicore.hardware-result", "version": 1,
            "backend": {{"vendor": "qiskit", "device": "basic_simulator", "simulator": true}},
            "clbit_order": "c0_leftmost",
            "circuits": [{{"program": "openqasm3", "circuit_hash": "{}",
                           "qubits": 2, "clbits": 2, "shots": 3, "counts": {{"00": 1, "11": 2}}}}]}}"#,
        bell.hash
    );
    let doc = read(&text);
    assert_eq!(doc.clbit_order, ClbitOrder::C0Leftmost);
    assert!(doc.calibration.is_none() && doc.job_id.is_none());
    assert_eq!(doc.circuits[0].counts.len(), 2);
}

// ───────────────────────────── refusals ─────────────────────────────

#[test]
fn an_unknown_format_or_version_is_refused_before_anything_else() {
    let (field, message) = refused(&edited(|v| v["format"] = json!("qiskit.result")));
    assert_eq!(field, "hardware_result:format");
    assert!(message.starts_with("unknown_format:"), "{message}");
    let (_, message) = refused(&edited(|v| {
        v.as_object_mut().unwrap().remove("format");
    }));
    assert!(message.contains("missing"), "{message}");
    // A version 2 document with a field version 1 does not have is refused
    // for its version, not for the field.
    let (field, message) = refused(&edited(|v| {
        v["version"] = json!(2);
        v["new_field"] = json!(true);
    }));
    assert_eq!(field, "hardware_result:version");
    assert!(
        message.starts_with("unknown_version: version 2 "),
        "{message}"
    );
    for version in [json!("1"), json!(1.0), json!(null)] {
        let (_, message) = refused(&edited(|v| v["version"] = version));
        assert!(message.starts_with("unknown_version:"), "{message}");
    }
}

#[test]
fn malformed_documents_are_refused_with_serdes_location() {
    for (text, needle) in [
        ("not json".to_owned(), "expected"),
        (
            edited(|v| v["surprise"] = json!(1)),
            "unknown field `surprise`",
        ),
        (
            edited(|v| v["circuits"][0]["counts"]["00"] = json!("480")),
            "invalid type",
        ),
        (
            edited(|v| {
                v["backend"].as_object_mut().unwrap().remove("simulator");
            }),
            "missing field `simulator`",
        ),
        (
            edited(|v| v["clbit_order"] = json!("big_endian")),
            "unknown variant",
        ),
        (
            edited(|v| v["circuits"][0]["program"] = json!("quil")),
            "unknown variant",
        ),
    ] {
        let (field, message) = refused(&text);
        assert_eq!(field, "hardware_result:document", "{message}");
        assert!(message.starts_with("malformed:"), "{message}");
        assert!(message.contains(needle), "{needle}: {message}");
    }
}

#[test]
fn a_key_that_appears_twice_is_refused_not_resolved() {
    let text =
        export(&sample())
            .unwrap()
            .replacen("\"00\": 480,", "\"00\": 480,\n        \"00\": 1,", 1);
    let (_, message) = refused(&text);
    assert!(
        message.contains("the key \"00\" appears twice"),
        "{message}"
    );
}

#[test]
fn counts_are_refused_by_name() {
    let cases: Vec<(String, &str, &str)> = vec![
        (
            edited(|v| v["circuits"][0]["counts"]["00"] = json!(-480)),
            "negative_count",
            "circuits[0].counts[\"00\"]",
        ),
        (
            edited(|v| v["circuits"][0]["counts"]["00"] = json!(480.0)),
            "non_integer_count",
            "circuits[0].counts[\"00\"]",
        ),
        (
            edited(|v| v["circuits"][0]["counts"]["00"] = json!(4.8e2)),
            "non_integer_count",
            "circuits[0].counts[\"00\"]",
        ),
        (
            edited(|v| v["circuits"][0]["counts"]["010"] = json!(0)),
            "bit_width_mismatch",
            "circuits[0].counts[\"010\"]",
        ),
        (
            edited(|v| v["circuits"][0]["counts"]["0x3"] = json!(0)),
            "not_a_bitstring",
            "circuits[0].counts[\"0x3\"]",
        ),
        (
            edited(|v| v["circuits"][0]["counts"]["0 1"] = json!(0)),
            "not_a_bitstring",
            "circuits[0].counts[\"0 1\"]",
        ),
        (
            edited(|v| v["circuits"][0]["shots"] = json!(1001)),
            "shots_mismatch",
            "circuits[0].shots",
        ),
        (
            edited(|v| v["circuits"][0]["shots"] = json!(0)),
            "zero_shots",
            "circuits[0].shots",
        ),
        (
            edited(|v| {
                v["circuits"][0]["counts"] = json!({"00": u64::MAX, "11": 2});
            }),
            "shots_mismatch",
            "circuits[0].shots",
        ),
        (
            edited(|v| {
                let c = v["circuits"][0].as_object_mut().unwrap();
                c.remove("counts");
                c.remove("expectation_values");
            }),
            "nothing_measured",
            "circuits[0]",
        ),
    ];
    for (text, name, at) in cases {
        let (field, message) = refused(&text);
        assert!(
            message.starts_with(&format!("{name}:")),
            "{name}: {message}"
        );
        assert_eq!(field, format!("hardware_result:{at}"), "{name}");
    }
    let (_, message) = refused(&edited(|v| v["circuits"][0]["shots"] = json!(1001)));
    assert!(
        message.contains("add up to 1000 and shots is 1001"),
        "{message}"
    );
}

#[test]
fn every_other_rule_is_refused_by_name() {
    let cases: Vec<(String, &str)> = vec![
        (edited(|v| v["circuits"] = json!([])), "no_circuits"),
        (
            edited(|v| v["backend"]["vendor"] = json!(" ")),
            "empty_name",
        ),
        (
            edited(|v| v["submitted"] = json!("2026-10-18 09:12")),
            "bad_timestamp",
        ),
        (
            edited(|v| v["calibration"]["taken"] = json!("yesterday")),
            "bad_timestamp",
        ),
        (
            edited(|v| v["circuits"][0]["circuit_hash"] = json!("ABC")),
            "bad_hash",
        ),
        (
            edited(|v| v["circuits"][0]["expectation_values"][0]["observable"] = json!("[Z2]")),
            "bad_observable",
        ),
        (
            edited(|v| v["circuits"][0]["expectation_values"][0]["standard_error"] = json!(-0.1)),
            "out_of_range",
        ),
        (
            edited(|v| v["circuits"][0]["layout"] = json!([5])),
            "bad_layout",
        ),
        (
            edited(|v| v["circuits"][0]["layout"] = json!([5, 5])),
            "bad_layout",
        ),
        (
            edited(|v| v["calibration"]["qubits"][0]["readout_error"] = json!(1.5)),
            "out_of_range",
        ),
        (
            edited(|v| v["calibration"]["qubits"][0]["t1_s"] = json!(0.0)),
            "out_of_range",
        ),
        (
            edited(|v| v["calibration"]["gates"][0]["qubits"] = json!([5, 5])),
            "bad_calibration",
        ),
        (
            edited(|v| {
                let q = v["calibration"]["qubits"][0].clone();
                v["calibration"]["qubits"].as_array_mut().unwrap().push(q);
            }),
            "bad_calibration",
        ),
    ];
    for (text, name) in cases {
        let (_, message) = refused(&text);
        assert!(
            message.starts_with(&format!("{name}:")),
            "{name}: {message}"
        );
    }
}

#[test]
fn export_refuses_what_the_reader_would() {
    let mut document = sample();
    document.circuits[0].counts.insert("11".into(), 501);
    assert!(matches!(
        validate(&document),
        Err(Refusal::ShotsMismatch {
            circuit: 0,
            shots: 1000,
            sum: Some(1001)
        })
    ));
    assert!(export(&document).is_err());
    let mut document = sample();
    document.circuits[0].expectation_values[0].value = f64::NAN;
    assert!(matches!(
        validate(&document),
        Err(Refusal::OutOfRange { .. })
    ));
}

#[test]
fn the_reader_is_admitted_against_the_context() {
    let ctx = Ctx::new();
    ctx.cancel_token().cancel();
    assert!(matches!(
        run(&ctx, &export(&sample()).unwrap()),
        Err(QError::Cancelled { .. })
    ));
}

// ───────────────────────────── matching ─────────────────────────────

#[test]
fn a_result_is_matched_to_its_program_by_hash() {
    let document = sample();
    let (text, submitted) = Submission::openqasm3(&bell()).unwrap();
    assert_eq!(
        submitted.hash,
        program_hash(ProgramFormat::Openqasm3, &text)
            .unwrap()
            .to_hex()
    );
    let entry = document.answer(&submitted).unwrap();
    assert_eq!(entry.shots, 1000);

    // Another program: the hash does not match.
    let (_, ghz) = Submission::openqasm3(&ghz3()).unwrap();
    assert!(matches!(
        document.answer(&ghz),
        Err(Refusal::CircuitHashMismatch { .. })
    ));
    // The same circuit as QIR is another program.
    let (_, qir) = Submission::qir(&bell(), Version::V2).unwrap();
    assert_ne!(qir.hash, submitted.hash);
    assert!(document.answer(&qir).is_err());
    // A program text that differs by one byte is another program.
    let one_byte = Submission::new(ProgramFormat::Openqasm3, &format!("{text} "), 2, 2).unwrap();
    assert!(document.answer(&one_byte).is_err());

    // The hash matches but the result disagrees about the registers.
    let mut wrong = document.clone();
    wrong.circuits[0].qubits = 3;
    assert!(matches!(
        wrong.answer(&submitted),
        Err(Refusal::RegisterMismatch { what: "qubits", .. })
    ));
    let mut wrong = document.clone();
    wrong.circuits.push(document.circuits[0].clone());
    assert!(matches!(
        wrong.answer(&submitted),
        Err(Refusal::AmbiguousAnswer { entries: 2, .. })
    ));
    // As an error of the engine, it names the field.
    let error = document.answer(&ghz).unwrap_err().into_error();
    assert!(
        matches!(error, QError::InvalidInput { ref field, .. } if field == "hardware_result:circuit_hash")
    );
}

#[test]
fn outcomes_index_bit_i_as_c_i_in_either_order() {
    let (_, submission) = Submission::openqasm3(&x_on_zero()).unwrap();
    for (order, key) in [
        (ClbitOrder::C0Rightmost, "001"),
        (ClbitOrder::C0Leftmost, "100"),
    ] {
        let mut document = sample();
        document.clbit_order = order;
        document.calibration = None;
        document.circuits = vec![CircuitResult {
            program: ProgramFormat::Openqasm3,
            circuit_hash: submission.hash.clone(),
            qubits: 3,
            clbits: 3,
            shots: 10,
            counts: BTreeMap::from([(key.to_owned(), 10)]),
            expectation_values: Vec::new(),
            layout: None,
            metadata: BTreeMap::new(),
        }];
        let outcomes = read(&export(&document).unwrap())
            .outcomes(&submission)
            .unwrap();
        assert_eq!(outcomes.histogram, [(0b001, 10)], "{order:?}");
        // Z on c[0] reads -1, Z on c[1] reads +1.
        assert_eq!(
            outcomes.parity(0b001).unwrap().value.to_bits(),
            (-1.0_f64).to_bits()
        );
        assert_eq!(
            outcomes.parity(0b010).unwrap().value.to_bits(),
            1.0_f64.to_bits()
        );
    }
}

#[test]
fn parity_is_the_sample_mean_with_the_estimators_standard_error() {
    let document = sample();
    let (_, bell) = Submission::openqasm3(&bell()).unwrap();
    let outcomes = document.outcomes(&bell).unwrap();
    assert_eq!(outcomes.shots, 1000);
    assert_eq!(
        outcomes.histogram,
        [(0b00, 480), (0b01, 11), (0b10, 9), (0b11, 500)]
    );
    // ZZ: (480 + 500 - 11 - 9) / 1000.
    let zz = outcomes.parity(0b11).unwrap();
    assert_eq!(zz.value.to_bits(), 0.96_f64.to_bits());
    let se = ((1.0 - 0.96_f64 * 0.96) / 999.0).sqrt();
    assert!(
        (zz.standard_error - se).abs() < 1e-17,
        "{}",
        zz.standard_error
    );
    // Z on c[0], which is 1 in the key "01": (480 - 11 + 9 - 500) / 1000.
    assert!((outcomes.parity(0b01).unwrap().value - (-0.022)).abs() < 1e-15);
    assert!(matches!(
        outcomes.parity(0b100),
        Err(Refusal::OutOfRange { .. })
    ));
    let single = hardware::Outcomes {
        clbits: 1,
        shots: 1,
        histogram: vec![(1, 1)],
    };
    assert!(matches!(
        single.parity(1),
        Err(Refusal::TooFewShots { shots: 1 })
    ));
}

// ───────────────────────────── the adapter's documents ─────────────────────────────

fn programs() -> Vec<(&'static str, Circuit)> {
    vec![("bell", bell()), ("ghz3", ghz3()), ("x0", x_on_zero())]
}

/// Writes `bell.qasm`, `ghz3.qasm`, `x0.qasm` and `programs.json` (each program's hash
/// and registers) into the directory named by `QEMICORE_INTEROP_FIXTURE_OUT`.
/// Run once, by hand, before the adapter was.
#[test]
#[ignore = "writes fixture files; run by hand when the fixtures are regenerated"]
fn write_the_programs_for_the_adapter() {
    let out = PathBuf::from(std::env::var("QEMICORE_INTEROP_FIXTURE_OUT").unwrap());
    let mut manifest = serde_json::Map::new();
    for (name, circuit) in programs() {
        let (text, submission) = Submission::openqasm3(&circuit).unwrap();
        std::fs::write(out.join(format!("{name}.qasm")), &text).unwrap();
        manifest.insert(
            name.into(),
            json!({
                "file": format!("{name}.qasm"),
                "circuit_hash": submission.hash,
                "qubits": submission.qubits,
                "clbits": submission.clbits,
            }),
        );
    }
    let text = serde_json::to_string_pretty(&Value::Object(manifest)).unwrap();
    std::fs::write(out.join("programs.json"), text + "\n").unwrap();
}

#[test]
fn the_programs_and_hashes_are_the_ones_the_adapter_was_given() {
    let manifest: Value = serde_json::from_str(&fixture("programs.json")).unwrap();
    for (name, circuit) in programs() {
        let (text, submission) = Submission::openqasm3(&circuit).unwrap();
        assert_eq!(text, fixture(&format!("{name}.qasm")), "{name}");
        assert_eq!(
            manifest[name]["circuit_hash"],
            submission.hash.as_str(),
            "{name}"
        );
    }
}

/// `qiskit_basic_simulator.json`: Bell, GHZ and `X` on qubit 0 in one job
/// on Qiskit's `BasicSimulator`, 4000 shots each, seed 20261018. A
/// noiseless simulator: only the two outcomes of each entangled state, near
/// half each, and the one outcome `c[0] = 1` of the third — the program
/// that tells the two bit orders apart, since the other two read the same
/// either way.
#[test]
fn the_adapters_basic_simulator_run_reads_and_answers_every_program() {
    let document = read(&fixture("qiskit_basic_simulator.json"));
    assert_eq!(document.backend.vendor, "qiskit");
    assert_eq!(document.backend.device, "basic_simulator");
    assert!(document.backend.simulator);
    assert_eq!(document.backend.software["qiskit"], "2.4.2");
    assert_eq!(document.clbit_order, ClbitOrder::C0Rightmost);
    assert!(document.calibration.is_none());
    let (_, x0) = Submission::openqasm3(&x_on_zero()).unwrap();
    assert_eq!(
        document.answer(&x0).unwrap().counts,
        BTreeMap::from([("001".to_owned(), 4000)])
    );
    assert_eq!(document.outcomes(&x0).unwrap().histogram, [(0b001, 4000)]);
    for (name, circuit) in [("bell", bell()), ("ghz3", ghz3())] {
        let (_, submission) = Submission::openqasm3(&circuit).unwrap();
        let outcomes = document.outcomes(&submission).unwrap();
        assert_eq!(outcomes.shots, 4000, "{name}");
        let all = (1usize << circuit.clbits()) - 1;
        let support: Vec<usize> = outcomes.histogram.iter().map(|&(b, _)| b).collect();
        assert_eq!(support, [0, all], "{name}");
        let zero = outcomes.histogram[0].1 as f64 / 4000.0;
        assert!((zero - 0.5).abs() < 0.05, "{name}: {zero}");
        // Every pair parity of a GHZ state is +1, exactly.
        for mask in [0b11u64, 0b110] {
            if mask >> circuit.clbits() == 0 {
                let p = outcomes.parity(mask).unwrap();
                assert_eq!(
                    (p.value.to_bits(), p.standard_error.to_bits()),
                    (1.0_f64.to_bits(), 0.0_f64.to_bits()),
                    "{name} {mask:b}"
                );
            }
        }
        // And a single Z is near zero.
        assert!(outcomes.parity(0b1).unwrap().value.abs() < 0.1, "{name}");
    }
    // What this crate writes from it reads back to the same document.
    assert_eq!(read(&export(&document).unwrap()), document);
}

/// `qiskit_generic_backend.json`: GHZ and `X` on qubit 0 on Qiskit's
/// `GenericBackendV2` (five qubits, seed 42), transpiled to its coupling map and basis
/// (`cx id rz sx x`), with the made-up calibration that backend carries.
/// Without `qiskit-aer` it is run noiselessly by `BasicSimulator`, so the
/// counts are still only `000` and `111`.
#[test]
fn the_adapters_generic_backend_run_carries_layout_and_calibration() {
    let document = read(&fixture("qiskit_generic_backend.json"));
    let (_, submission) = Submission::openqasm3(&ghz3()).unwrap();
    let entry = document.answer(&submission).unwrap();
    let layout = entry.layout.as_ref().expect("a layout on a device");
    assert_eq!(layout.len(), 3);
    assert!(layout.iter().all(|&q| q < 5));
    let outcomes = document.outcomes(&submission).unwrap();
    let support: Vec<usize> = outcomes.histogram.iter().map(|&(b, _)| b).collect();
    assert_eq!(support, [0, 0b111]);
    let (_, x0) = Submission::openqasm3(&x_on_zero()).unwrap();
    assert_eq!(document.outcomes(&x0).unwrap().histogram, [(0b001, 4000)]);
    let calibration = document.calibration.as_ref().expect("calibration");
    assert_eq!(calibration.qubits.len(), 5);
    for q in &calibration.qubits {
        assert!(q.t1_s.is_some() && q.t2_s.is_some() && q.readout_error.is_some());
    }
    assert!(
        calibration
            .gates
            .iter()
            .any(|g| g.gate == "cx" && g.qubits.len() == 2)
    );
    // The transpiled gates are the backend's basis.
    let ops = entry.metadata["transpiled_ops"].as_object().unwrap();
    assert!(
        ops.keys()
            .all(|k| ["cx", "id", "rz", "sx", "x", "measure", "barrier"].contains(&k.as_str())),
        "{ops:?}"
    );
}
