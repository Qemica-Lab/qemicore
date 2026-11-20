//! Two quantum-document wirings, through `qemicore_workflow::quantum`:
//!
//! - the compile verb's Trotter steps held to the commutator bound of
//!   `qemicore_resource::dynamics::steps_for` on the H2 STO-3G Hamiltonian
//!   (four qubits under Jordan-Wigner);
//! - the import_results verb reading the Qiskit adapter's committed
//!   hardware-result documents back against the programs exported for them.

#![allow(
    clippy::float_cmp,
    reason = "exact parities and bound counts are compared to the bit"
)]

use qemicore_common::ctx::Ctx;
use qemicore_ops::{Complex, PauliString, jordan_wigner};
use qemicore_resource::dynamics::{self, Order};
use qemicore_workflow::quantum::{REQUEST_SCHEMA, execute_json};
use serde_json::{Value, json};

const H2: &str = include_str!("../../qemicore-interop/tests/fixtures/h2_sto3g.fcidump");
const HW: &str = "../qemicore-interop/tests/fixtures/hardware";

fn fixture(name: &str) -> String {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join(HW)
        .join(name);
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

fn run(task: &Value) -> Value {
    let request = json!({"schema": REQUEST_SCHEMA, "task": task}).to_string();
    let execution = execute_json(&Ctx::new(), &request).expect("an identity");
    serde_json::from_str(&execution.document).unwrap()
}

/// The commutator sums of the same operator the compile verb builds: the
/// dump's Jordan-Wigner Hamiltonian with its core energy as the identity.
fn h2_sums() -> dynamics::CommutatorSums {
    let dump = qemicore_interop::fcidump::run(&Ctx::new(), H2).unwrap();
    let mut sum = jordan_wigner::hamiltonian(&dump.one_body, &dump.two_body).unwrap();
    sum.add(PauliString::IDENTITY, Complex::real(dump.core_energy));
    dynamics::commutator_sums(&sum).unwrap()
}

fn trotter(time: f64, order: u32, steps: u32, error: Option<f64>) -> Value {
    let mut formula = json!({"kind": "trotter", "time": time, "order": order, "steps": steps});
    if let Some(error) = error {
        formula["error"] = error.into();
    }
    json!({"verb": "compile", "hamiltonian": {"format": "fcidump", "text": H2},
           "construction": formula})
}

#[test]
fn emitted_trotter_steps_are_held_to_the_commutator_bound() {
    let sums = h2_sums();
    let (time, error) = (1.0, 1e-3);
    let needed = dynamics::steps_for(Order::Second, time, error, sums).unwrap();
    assert!(
        needed > 1,
        "the fixture must need more than one step: {needed}"
    );
    let needed_u32 = u32::try_from(needed).unwrap();

    // No target: the bound is reported with the error it implies, and the
    // request's identity carries no `error` member.
    let reported = run(&trotter(time, 2, 1, None));
    assert_eq!(reported["status"], "ok", "{reported}");
    let bound = &reported["data"]["trotter_bound"];
    assert_eq!(bound["verdict"], "reported");
    assert_eq!(bound["bound_steps"], Value::Null);
    assert_eq!(bound["first_commutator_sum"].as_f64().unwrap(), sums.first);
    assert_eq!(
        bound["second_commutator_sum"].as_f64().unwrap(),
        sums.second
    );
    let implied = bound["implied_error"].as_f64().unwrap();
    assert_eq!(implied, time.powi(3) * sums.second);
    assert!(implied > error);
    assert!(
        reported["identity"]["task"]["construction"]
            .get("error")
            .is_none()
    );

    // Too few steps for a stated target: a failed result naming the count.
    let short = run(&trotter(time, 2, needed_u32 - 1, Some(error)));
    assert_eq!(short["status"], "fail");
    assert_eq!(short["error_code"], "INVALID_INPUT");
    assert_eq!(
        short["error"]["field"],
        "quantum.compile.construction.steps"
    );
    let message = short["error"]["message"].as_str().unwrap();
    assert!(
        message.contains(&format!("the bound needs {needed} steps")),
        "{message}"
    );
    assert!(
        message.contains(&format!("Set steps = {needed}")),
        "{message}"
    );

    // The bound's own count meets it.
    let met = run(&trotter(time, 2, needed_u32, Some(error)));
    assert_eq!(met["status"], "ok", "{met}");
    let bound = &met["data"]["trotter_bound"];
    assert_eq!(bound["verdict"], "met");
    assert_eq!(bound["bound_steps"].as_u64().unwrap(), needed);
    assert!(bound["implied_error"].as_f64().unwrap() <= error);

    // First order uses its own bound.
    let first = dynamics::steps_for(Order::First, time, 1e-2, sums).unwrap();
    let first_met = run(&trotter(time, 1, u32::try_from(first).unwrap(), Some(1e-2)));
    assert_eq!(
        first_met["data"]["trotter_bound"]["bound_steps"]
            .as_u64()
            .unwrap(),
        first
    );

    // A phase estimation over the formula is checked the same way.
    let qpe = json!({"verb": "compile", "hamiltonian": {"format": "fcidump", "text": H2},
        "construction": {"kind": "qpe", "bits": 2,
            "over": {"kind": "trotter", "time": time, "steps": 1, "error": error}}});
    let refused = run(&qpe);
    assert_eq!(refused["status"], "fail");
    assert_eq!(
        refused["error"]["field"],
        "quantum.compile.construction.steps"
    );

    // An order the bound is not held for: reported as such, and a target
    // on it refused.
    let fourth = run(&trotter(time, 4, 1, None));
    assert_eq!(fourth["status"], "ok");
    assert_eq!(fourth["data"]["trotter_bound"]["verdict"], "no_bound");
    let fourth_target = run(&trotter(time, 4, 1, Some(error)));
    assert_eq!(
        fourth_target["error"]["field"],
        "quantum.compile.construction.error"
    );
    // A target outside (0, 2) is not an operator-norm distance.
    let bad = run(&trotter(time, 2, 1, Some(2.5)));
    assert_eq!(bad["error"]["field"], "quantum.compile.construction.error");

    // A construction with no product formula carries no bound.
    let walk = run(&json!({"verb": "compile",
        "hamiltonian": {"format": "fcidump", "text": H2}, "construction": {"kind": "walk"}}));
    assert_eq!(walk["status"], "ok");
    assert!(walk["data"].get("trotter_bound").is_none());
}

fn import(result: &str, program: &str, observables: &[(&str, &str, usize)]) -> Value {
    let observables: Vec<Value> = observables
        .iter()
        .map(|(name, text, qubits)| {
            json!({"name": name,
                   "operator": {"format": "openfermion_qubit", "text": text, "qubits": qubits}})
        })
        .collect();
    run(&json!({"verb": "import_results",
        "result": {"text": fixture(result)},
        "program": {"format": "qasm3", "text": fixture(program)},
        "observables": observables}))
}

fn observable<'a>(response: &'a Value, name: &str) -> &'a Value {
    response["data"]["observables"]
        .as_array()
        .unwrap()
        .iter()
        .find(|o| o["name"] == name)
        .unwrap()
}

#[test]
fn a_hardware_result_is_read_back_against_its_program() {
    let bell = import(
        "qiskit_basic_simulator.json",
        "bell.qasm",
        &[
            ("zz", "1.0 [Z0 Z1]", 2),
            ("z0", "1.0 [Z0]", 2),
            ("h", "0.5 [] + 0.25 [Z0] + 0.25 [Z1]", 2),
        ],
    );
    assert_eq!(bell["status"], "ok", "{bell}");
    let data = &bell["data"];
    let manifest: Value = serde_json::from_str(&fixture("programs.json")).unwrap();
    assert_eq!(
        data["program"]["circuit_hash"],
        manifest["bell"]["circuit_hash"]
    );
    assert_eq!(data["program"]["format"], "openqasm3");
    assert_eq!(data["backend"]["vendor"], "qiskit");
    assert_eq!(data["clbit_order"], "c0_rightmost");
    assert_eq!(data["shots"], 4000);
    assert_eq!(
        data["measured"],
        json!([{"qubit": 0, "clbit": 0}, {"qubit": 1, "clbit": 1}])
    );
    // Every Bell shot has even parity.
    let zz = observable(&bell, "zz");
    assert_eq!(zz["value"].as_f64().unwrap(), 1.0);
    assert_eq!(zz["standard_error"].as_f64().unwrap(), 0.0);
    // ⟨Z0⟩ from the document's own counts, and the parity's error bar.
    let document: Value = serde_json::from_str(&fixture("qiskit_basic_simulator.json")).unwrap();
    let counts = &document["circuits"][0]["counts"];
    let (n00, n11) = (
        counts["00"].as_f64().unwrap(),
        counts["11"].as_f64().unwrap(),
    );
    let mean = (n00 - n11) / 4000.0;
    let z0 = observable(&bell, "z0");
    assert!((z0["value"].as_f64().unwrap() - mean).abs() < 1e-15);
    let se = ((1.0 - mean * mean) / 3999.0_f64).sqrt();
    assert!((z0["standard_error"].as_f64().unwrap() - se).abs() < 1e-15);
    assert_eq!(z0["strings"][0]["clbit_mask"], 1);
    // Z0 and Z1 are one variable on a Bell pair: the sum's error bar is the
    // covariance-honest half of Z0's, not the independent-terms 0.35.
    let h = observable(&bell, "h");
    assert!((h["value"].as_f64().unwrap() - (0.5 + 0.5 * mean)).abs() < 1e-14);
    assert_eq!(h["constant"], 0.5);
    let ratio = h["standard_error"].as_f64().unwrap() / se;
    assert!((ratio - 0.5).abs() < 1e-9, "{ratio}");

    // `x q[0]` on three qubits: c[0] is 1 in every shot, whichever end of
    // the key the adapter wrote it at.
    let x0 = import(
        "qiskit_basic_simulator.json",
        "x0.qasm",
        &[("z0", "1.0 [Z0]", 3), ("z1z2", "1.0 [Z1 Z2]", 3)],
    );
    assert_eq!(x0["status"], "ok", "{x0}");
    assert_eq!(observable(&x0, "z0")["value"].as_f64().unwrap(), -1.0);
    assert_eq!(observable(&x0, "z1z2")["value"].as_f64().unwrap(), 1.0);

    // The same program on the transpiled device backend: the hash of the
    // text finds its entry there too.
    let ghz = import(
        "qiskit_generic_backend.json",
        "ghz3.qasm",
        &[("z0z1", "1.0 [Z0 Z1]", 3), ("z1z2", "1.0 [Z1 Z2]", 3)],
    );
    assert_eq!(ghz["status"], "ok", "{ghz}");
    assert_eq!(observable(&ghz, "z0z1")["value"].as_f64().unwrap(), 1.0);
    assert_eq!(observable(&ghz, "z1z2")["value"].as_f64().unwrap(), 1.0);
    assert_eq!(ghz["data"]["backend"]["simulator"], true);

    // Byte-identical on a second run.
    let again = import(
        "qiskit_basic_simulator.json",
        "bell.qasm",
        &[
            ("zz", "1.0 [Z0 Z1]", 2),
            ("z0", "1.0 [Z0]", 2),
            ("h", "0.5 [] + 0.25 [Z0] + 0.25 [Z1]", 2),
        ],
    );
    assert_eq!(again, bell);
}

#[test]
fn what_the_counts_cannot_answer_is_refused_by_name() {
    // A program the document holds no entry for.
    let missing = import(
        "qiskit_generic_backend.json",
        "bell.qasm",
        &[("zz", "1.0 [Z0 Z1]", 2)],
    );
    assert_eq!(missing["status"], "fail");
    assert_eq!(missing["error_code"], "INVALID_INPUT");
    let message = missing["error"]["message"].as_str().unwrap();
    let manifest: Value = serde_json::from_str(&fixture("programs.json")).unwrap();
    assert!(
        message.contains(manifest["bell"]["circuit_hash"].as_str().unwrap()),
        "{message}"
    );
    // A string off the measured basis.
    let x = import(
        "qiskit_basic_simulator.json",
        "bell.qasm",
        &[("xx", "1.0 [X0 X1]", 2)],
    );
    assert_eq!(x["status"], "fail");
    assert_eq!(x["error"]["field"], "quantum.import_results.observables.xx");
    assert!(
        x["error"]["message"]
            .as_str()
            .unwrap()
            .contains("X or Y on a qubit")
    );
    // An observable on another register.
    let wide = import(
        "qiskit_basic_simulator.json",
        "bell.qasm",
        &[("z", "1.0 [Z0]", 3)],
    );
    assert_eq!(
        wide["error"]["field"],
        "quantum.import_results.observables.z"
    );
    // No observable, and two of one name, are not requests.
    for task in [
        json!({"verb": "import_results", "result": {"text": "{}"},
               "program": {"format": "qasm3", "text": ""}, "observables": []}),
        json!({"verb": "import_results", "result": {"text": "{}"},
               "program": {"format": "qasm3", "text": ""}, "observables": [
                   {"name": "a", "operator": {"format": "openfermion_qubit", "text": "1.0 [Z0]",
                                              "qubits": 1}},
                   {"name": "a", "operator": {"format": "openfermion_qubit", "text": "1.0 [Z0]",
                                              "qubits": 1}}]}),
    ] {
        let request = json!({"schema": REQUEST_SCHEMA, "task": task}).to_string();
        let refused = execute_json(&Ctx::new(), &request).unwrap_err();
        assert_eq!(refused.code(), "INVALID_INPUT");
    }
}
