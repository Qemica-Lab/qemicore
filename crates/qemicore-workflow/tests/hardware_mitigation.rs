//! Readout mitigation through the quantum documents: `measurement_programs`
//! writes the grouped and calibration programs of a Hamiltonian,
//! `import_results` reads one program's result corrected for readout error,
//! or one Hamiltonian's `⟨H⟩` over several documents.
//!
//! The documents are synthetic, as in `qemicore-interop`'s
//! `tests/hardware_combine.rs`: counts sampled from the prepared state with
//! every bit misread at known asymmetric rates from a seeded stream, keys in
//! Qiskit's `c0_rightmost` order, the calibration by physical qubit an hour
//! before completion. The numbers are the library's own (compared to the
//! bit with a direct call); what is held here is the wiring.

#![allow(
    clippy::float_cmp,
    clippy::cast_precision_loss,
    reason = "the library's figures pass through and are compared to the bit; small counts"
)]

use std::collections::BTreeMap;

use qemicore_common::ctx::Ctx;
use qemicore_estim::measure;
use qemicore_estim::readout_mitigation;
use qemicore_interop::hardware::{
    self, Backend, Calibration, CircuitResult, ClbitOrder, HardwareResult, ProgramFormat,
    QubitCalibration,
};
use qemicore_interop::hardware_combine::{self, Mitigation, Options, Programs, RateSource, Role};
use qemicore_interop::operator_text::{self, Dialect};
use qemicore_ops::{PauliSum, fock, jordan_wigner};
use qemicore_qir::circuit::{Circuit, Gate};
use qemicore_sim::rng::SplitMix64;
use qemicore_sim::statevector::{self, Statevector};
use qemicore_tensor::dense::Matrix;
use qemicore_workflow::quantum;
use serde_json::{Value, json};

const SHOTS: usize = 20_000;
const LAYOUT_A: [usize; 4] = [5, 6, 7, 8];
const LAYOUT_B: [usize; 4] = [0, 1, 2, 3];

/// The minimal-basis H₂ integrals of the interop test (Szabo and Ostlund's
/// R = 1.4 bohr values), as text and read back.
fn h2(ctx: &Ctx) -> (String, PauliSum) {
    let mut one_body = Matrix::zeros(2, 2);
    one_body.set(0, 0, -1.2528);
    one_body.set(1, 1, -0.4756);
    let at = |p: usize, q: usize, r: usize, s: usize| ((p * 2 + q) * 2 + r) * 2 + s;
    let mut two_body = vec![0.0; 16];
    two_body[at(0, 0, 0, 0)] = 0.6746;
    two_body[at(1, 1, 1, 1)] = 0.6975;
    two_body[at(0, 0, 1, 1)] = 0.6636;
    two_body[at(1, 1, 0, 0)] = 0.6636;
    for (p, q, r, s) in [(0, 1, 0, 1), (0, 1, 1, 0), (1, 0, 0, 1), (1, 0, 1, 0)] {
        two_body[at(p, q, r, s)] = 0.1813;
    }
    let sum = jordan_wigner::hamiltonian(&one_body, &two_body).unwrap();
    let text = operator_text::export(&sum, Dialect::OpenFermionQubit).unwrap();
    let read = operator_text::run(ctx, &text, Dialect::OpenFermionQubit, 4).unwrap();
    (text, read)
}

/// The H₂ ground state up to a global sign, its circuit as text, and its
/// energy.
fn preparation(ctx: &Ctx, hamiltonian: &PauliSum) -> (String, Circuit, Statevector, f64) {
    let (_, vector) = fock::ground_state_in_sector(ctx, hamiltonian, 2, 0).unwrap();
    let theta = 2.0 * vector[0b1100].atan2(vector[0b0011]);
    let mut circuit = Circuit::new(4, 0).unwrap();
    circuit.gate(Gate::X, &[0]).unwrap();
    circuit.gate(Gate::X, &[1]).unwrap();
    circuit.gate(Gate::Ry(theta), &[2]).unwrap();
    circuit.gate(Gate::Cx, &[2, 3]).unwrap();
    circuit.gate(Gate::Cx, &[2, 0]).unwrap();
    circuit.gate(Gate::Cx, &[2, 1]).unwrap();
    let text = qemicore_interop::qasm3::export(&circuit);
    let read = qemicore_interop::qasm3::run(ctx, &text).unwrap();
    let state = statevector::run(ctx, &read, &statevector::Options::default())
        .unwrap()
        .state;
    let energy = state.expectation_sum(ctx, hamiltonian).unwrap().re;
    (text, read, state, energy)
}

fn device_rates(physical: usize) -> (f64, f64) {
    let e0 = 0.01 + 0.004 * (physical % 5) as f64;
    let e1 = 0.03 + 0.007 * (physical % 4) as f64;
    (e0, e1)
}

fn read(rng: &mut SplitMix64, x: usize, layout: &[usize]) -> usize {
    let mut y = x;
    for (q, &physical) in layout.iter().enumerate() {
        let (e0, e1) = device_rates(physical);
        let rate = if (x >> q) & 1 == 0 { e0 } else { e1 };
        if rng.next_f64() < rate {
            y ^= 1 << q;
        }
    }
    y
}

fn counts(outcomes: &[usize]) -> BTreeMap<String, u64> {
    let mut out = BTreeMap::new();
    for &b in outcomes {
        let key: String = (0..4)
            .rev()
            .map(|i| if (b >> i) & 1 == 1 { '1' } else { '0' })
            .collect();
        *out.entry(key).or_insert(0) += 1;
    }
    out
}

/// One job's document, as text: the given programs on `layout`.
fn job(
    ctx: &Ctx,
    programs: &Programs,
    which: &[usize],
    state: &Statevector,
    layout: &[usize],
    seed: u64,
) -> String {
    let mut rng = SplitMix64::new(seed);
    let circuits = which
        .iter()
        .map(|&p| {
            let program = &programs.programs[p];
            let ideal = match program.role {
                Role::Group(g) => measure::sample_after(
                    ctx,
                    state,
                    &programs.plan.grouping.groups[g].circuit,
                    SHOTS,
                    seed.wrapping_mul(31).wrapping_add(p as u64),
                )
                .unwrap(),
                Role::Calibration(x) => vec![x; SHOTS],
            };
            let outcomes: Vec<usize> = ideal.iter().map(|&x| read(&mut rng, x, layout)).collect();
            CircuitResult {
                program: ProgramFormat::Openqasm3,
                circuit_hash: program.submission.hash.clone(),
                qubits: 4,
                clbits: 4,
                shots: SHOTS as u64,
                counts: counts(&outcomes),
                expectation_values: Vec::new(),
                layout: Some(layout.to_vec()),
                metadata: BTreeMap::new(),
            }
        })
        .collect();
    let calibration = Calibration {
        taken: Some("2026-10-18T08:14:41Z".into()),
        qubits: layout
            .iter()
            .map(|&physical| {
                let (e0, e1) = device_rates(physical);
                QubitCalibration {
                    qubit: physical,
                    t1_s: None,
                    t2_s: None,
                    frequency_hz: None,
                    readout_error: Some(f64::midpoint(e0, e1)),
                    prob_meas1_prep0: Some(e0),
                    prob_meas0_prep1: Some(e1),
                    readout_duration_s: None,
                    extra: BTreeMap::new(),
                }
            })
            .collect(),
        gates: Vec::new(),
        extra: BTreeMap::new(),
    };
    hardware::export(&HardwareResult {
        backend: Backend {
            vendor: "synthetic".into(),
            device: "seeded_readout_flips".into(),
            simulator: true,
            software: BTreeMap::new(),
        },
        job_id: Some(format!("job-{seed}")),
        submitted: Some("2026-10-18T09:12:03Z".into()),
        completed: Some("2026-10-18T09:14:41Z".into()),
        clbit_order: ClbitOrder::C0Rightmost,
        circuits,
        calibration: Some(calibration),
    })
    .unwrap()
}

fn request(task: &Value) -> Value {
    let text = json!({"schema": quantum::REQUEST_SCHEMA, "task": task}).to_string();
    let response = quantum::execute(&Ctx::new(), &quantum::parse(&text).unwrap()).unwrap();
    serde_json::to_value(&response).unwrap()
}

fn ok(task: &Value) -> Value {
    let response = request(task);
    assert_eq!(response["status"], "ok", "{}", response["error"]);
    response
}

fn hamiltonian_source(text: &str) -> Value {
    json!({"format": "openfermion_qubit", "text": text, "qubits": 4})
}

/// measurement_programs writes the library's programs, text and hash; the
/// several-document import reads `⟨H⟩` from two jobs as the library does,
/// mitigated within four standard errors of the prepared state's energy.
#[test]
fn programs_out_and_one_hamiltonian_back_from_two_jobs() {
    let ctx = Ctx::new();
    let (text, hamiltonian) = h2(&ctx);
    let (prep_text, prep, state, energy) = preparation(&ctx, &hamiltonian);
    for (name, mitigation) in [
        (
            "tensored_programs",
            Mitigation::Tensored(RateSource::Programs),
        ),
        ("tensored", Mitigation::Tensored(RateSource::Reported)),
    ] {
        let options = Options {
            mitigation,
            ..Options::default()
        };
        let programs = hardware_combine::programs(&ctx, &prep, &hamiltonian, &options).unwrap();
        let written = ok(&json!({
            "verb": "measurement_programs",
            "hamiltonian": hamiltonian_source(&text),
            "preparation": {"format": "qasm3", "text": prep_text},
            "mitigation": name,
        }));
        let data = &written["data"];
        assert_eq!(data["verb"], "measurement_programs");
        assert_eq!(data["groups"], programs.plan.groups());
        let listed = data["programs"].as_array().unwrap();
        assert_eq!(listed.len(), programs.programs.len());
        for (doc, program) in listed.iter().zip(&programs.programs) {
            assert_eq!(doc["text"], program.text.as_str());
            assert_eq!(doc["circuit_hash"], program.submission.hash.as_str());
        }
        assert_eq!(
            listed.iter().filter(|p| p["role"] == "calibration").count(),
            if name == "tensored" { 0 } else { 2 }
        );

        let groups: Vec<usize> = (0..programs.programs.len())
            .filter(|&p| matches!(programs.programs[p].role, Role::Group(_)))
            .collect();
        let calibration: Vec<usize> = (0..programs.programs.len())
            .filter(|&p| matches!(programs.programs[p].role, Role::Calibration(_)))
            .collect();
        let half = groups.len() / 2;
        let a: Vec<usize> = groups[..half].iter().chain(&calibration).copied().collect();
        let b: Vec<usize> = groups[half..].iter().chain(&calibration).copied().collect();
        let texts = [
            job(&ctx, &programs, &a, &state, &LAYOUT_A, 41),
            job(&ctx, &programs, &b, &state, &LAYOUT_B, 43),
        ];
        let documents: Vec<HardwareResult> = texts
            .iter()
            .map(|t| hardware::run(&ctx, t).unwrap())
            .collect();
        let direct = hardware_combine::run(&ctx, &programs, &documents, &options).unwrap();
        let combined = ok(&json!({
            "verb": "import_results",
            "hamiltonian": hamiltonian_source(&text),
            "preparation": {"format": "qasm3", "text": prep_text},
            "results": [{"text": texts[0]}, {"text": texts[1]}],
            "mitigation": name,
        }));
        let data = &combined["data"];
        assert_eq!(data["verb"], "import_results");
        assert_eq!(data["mitigation"], name);
        assert_eq!(data["value"].as_f64(), Some(direct.value), "{name}");
        assert_eq!(data["standard_error"].as_f64(), Some(direct.standard_error));
        assert_eq!(data["documents"], 2);
        let value = direct.value;
        assert!(
            (value - energy).abs() < 4.0 * direct.standard_error,
            "{name}: {value} ± {} vs {energy}",
            direct.standard_error
        );
        assert!((direct.raw.value - energy).abs() > (value - energy).abs());
        assert!(!data["error_terms"].as_array().unwrap().is_empty());
        // The defaults are written into the identity.
        assert_eq!(combined["identity"]["task"]["grouping"], "qwc");
        assert_eq!(combined["identity"]["task"]["format"], "qasm3");
    }
}

/// One program's result corrected with the document's calibration: the
/// library's reading, raw beside it; without mitigation the request and
/// result are what they always were; a stale calibration is refused.
#[test]
fn one_program_read_through_the_reported_calibration() {
    let ctx = Ctx::new();
    let (_, hamiltonian) = h2(&ctx);
    let (_, prep, state, _) = preparation(&ctx, &hamiltonian);
    let programs =
        hardware_combine::programs(&ctx, &prep, &hamiltonian, &Options::default()).unwrap();
    // The all-Z group: its program measures every qubit in Z.
    let index = programs
        .programs
        .iter()
        .enumerate()
        .find_map(|(p, program)| match program.role {
            Role::Group(g)
                if programs.plan.grouping.groups[g]
                    .members
                    .iter()
                    .all(|m| m.string.x == 0) =>
            {
                Some(p)
            }
            _ => None,
        })
        .expect("a Z group");
    let document = job(&ctx, &programs, &[index], &state, &LAYOUT_A, 7);
    let program = &programs.programs[index];
    let observable = json!({"name": "zz", "operator": {"format": "openfermion_qubit",
        "text": "0.5 [Z0 Z1] + 0.25 [Z2] + 0.1 []", "qubits": 4}});
    let base = json!({
        "verb": "import_results",
        "result": {"text": document},
        "program": {"format": "qasm3", "text": program.text},
        "observables": [observable],
    });
    let plain = ok(&base);
    let mut spelled = base.clone();
    spelled["mitigation"] = json!("none");
    let none = ok(&spelled);
    assert_eq!(none["content_hash"], plain["content_hash"]);
    assert_eq!(none["data"], plain["data"]);
    assert!(plain["data"].get("mitigation").is_none());
    assert!(plain["data"]["observables"][0].get("mitigated").is_none());

    let mut asked = base.clone();
    asked["mitigation"] = json!("tensored");
    let mitigated = ok(&asked);
    assert_ne!(mitigated["content_hash"], plain["content_hash"]);
    let read = &mitigated["data"]["observables"][0];
    // The library, directly.
    let parsed = hardware::run(&ctx, &document).unwrap();
    let (mitigator, report) = hardware_combine::readout_model(
        &parsed,
        0,
        &[Some(0), Some(1), Some(2), Some(3)],
        &Options {
            mitigation: Mitigation::Tensored(RateSource::Reported),
            ..Options::default()
        },
    )
    .unwrap()
    .unwrap();
    let outcomes = parsed.circuits[0].outcomes(parsed.clbit_order).unwrap();
    let reading = readout_mitigation::run(
        &mitigator,
        0.1,
        &[(0b11, 0.5), (0b100, 0.25)],
        &outcomes.histogram,
    )
    .unwrap();
    assert_eq!(read["value"].as_f64(), Some(reading.estimate.value));
    assert_eq!(
        read["standard_error"].as_f64(),
        Some(reading.estimate.standard_error)
    );
    assert_eq!(
        read["mitigated"]["raw_value"].as_f64(),
        Some(reading.raw.value)
    );
    assert_eq!(
        read["mitigated"]["raw_value"].as_f64(),
        plain["data"]["observables"][0]["value"].as_f64()
    );
    let calibration = &mitigated["data"]["mitigation"]["calibration"];
    assert_eq!(calibration["source"], "reported");
    assert_eq!(calibration["age_s"].as_f64(), report.age_s);
    assert_eq!(calibration["age_s"].as_f64(), Some(3600.0));

    // A calibration an hour old against a one-minute limit.
    asked["max_calibration_age_s"] = json!(60.0);
    let stale = request(&asked);
    assert_eq!(stale["status"], "fail");
    assert!(
        stale["error"].to_string().contains("calibration"),
        "{}",
        stale["error"]
    );
    // The limit reads a reported calibration only.
    let mut misplaced = base;
    misplaced["max_calibration_age_s"] = json!(60.0);
    let text = json!({"schema": quantum::REQUEST_SCHEMA, "task": misplaced}).to_string();
    let error = quantum::execute(&Ctx::new(), &quantum::parse(&text).unwrap()).unwrap_err();
    assert!(
        error.to_string().contains("max_calibration_age_s"),
        "{error}"
    );
}
