//! `qemicore import-results`, `qemicore measurement-programs` and
//! `qemicore circuit --trotter-error`, as a user types them:
//!
//! ```text
//! qemicore import-results --result qiskit_basic_simulator.json --program bell.qasm \
//!     --observable zz.txt --observable-format openfermion_qubit --observable-qubits 2 \
//!     --output imported.json
//! qemicore circuit --hamiltonian h2.fcidump --construction trotter --time 1 \
//!     --steps 1 --trotter-error 1e-3 --output short.json
//! qemicore measurement-programs --hamiltonian h.txt --format openfermion_qubit \
//!     --qubits 2 --preparation prep.qasm --mitigation tensored_programs \
//!     --output programs.json
//! ```

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use serde_json::Value;

const HW: &str = "../../crates/qemicore-interop/tests/fixtures/hardware";
const H2: &str = "../../crates/qemicore-interop/tests/fixtures/h2_sto3g.fcidump";

fn scratch(name: &str) -> PathBuf {
    let root = std::env::temp_dir().join(format!(
        "qemicore-import-{name}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir(&root).unwrap();
    root
}

fn copy(from: &str, root: &Path, name: &str) {
    let source = Path::new(env!("CARGO_MANIFEST_DIR")).join(from);
    std::fs::copy(&source, root.join(name)).unwrap_or_else(|e| panic!("{}: {e}", source.display()));
}

fn qemicore(root: &Path, line: &str) -> Output {
    Command::new(env!("CARGO_BIN_EXE_qemicore"))
        .current_dir(root)
        .env_clear()
        .env("PATH", root.join("no-executables"))
        .env("RAYON_NUM_THREADS", "2")
        .args(line.split_whitespace())
        .output()
        .unwrap()
}

fn read(root: &Path, name: &str) -> Value {
    serde_json::from_str(&std::fs::read_to_string(root.join(name)).unwrap()).unwrap()
}

#[test]
fn a_hardware_result_is_imported_against_its_program() {
    let root = scratch("bell");
    copy(
        &format!("{HW}/qiskit_basic_simulator.json"),
        &root,
        "result.json",
    );
    copy(&format!("{HW}/bell.qasm"), &root, "bell.qasm");
    std::fs::write(root.join("zz.txt"), "1.0 [Z0 Z1]").unwrap();
    std::fs::write(root.join("z0.txt"), "1.0 [Z0]").unwrap();
    let out = qemicore(
        &root,
        "import-results --result result.json --program bell.qasm --observable zz.txt \
         --observable z0.txt --observable-format openfermion_qubit --observable-qubits 2 \
         --output imported.json",
    );
    assert_eq!(
        out.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let document = read(&root, "imported.json");
    assert_eq!(document["status"], "ok");
    let observables = document["data"]["observables"].as_array().unwrap();
    assert_eq!(observables[0]["name"], "zz.txt");
    assert_eq!(observables[0]["value"].as_f64(), Some(1.0));
    assert_eq!(observables[0]["standard_error"].as_f64(), Some(0.0));
    let z0 = observables[1]["value"].as_f64().unwrap();
    assert!((z0 - (1977.0 - 2023.0) / 4000.0).abs() < 1e-15, "{z0}");

    // An X string is refused by name, in the result file.
    std::fs::write(root.join("xx.txt"), "1.0 [X0 X1]").unwrap();
    let refused = qemicore(
        &root,
        "import-results --result result.json --program bell.qasm --observable xx.txt \
         --observable-format openfermion_qubit --observable-qubits 2 --output refused.json",
    );
    assert_ne!(refused.status.code(), Some(0));
    let document = read(&root, "refused.json");
    assert_eq!(document["error_code"], "INVALID_INPUT");
    assert_eq!(
        document["error"]["field"],
        "quantum.import_results.observables.xx.txt"
    );
    std::fs::remove_dir_all(&root).ok();
}

#[test]
fn too_few_trotter_steps_for_a_stated_error_are_refused_with_the_count() {
    let root = scratch("trotter");
    copy(H2, &root, "h2.fcidump");
    let short = qemicore(
        &root,
        "circuit --hamiltonian h2.fcidump --construction trotter --time 1 --steps 1 \
         --trotter-error 1e-3 --output short.json",
    );
    assert_ne!(short.status.code(), Some(0));
    let document = read(&root, "short.json");
    assert_eq!(
        document["error"]["field"],
        "quantum.compile.construction.steps"
    );
    let message = document["error"]["message"].as_str().unwrap();
    let needed: u32 = message
        .split("the bound needs ")
        .nth(1)
        .and_then(|rest| rest.split(' ').next())
        .and_then(|n| n.parse().ok())
        .unwrap_or_else(|| panic!("{message}"));
    let met = qemicore(
        &root,
        &format!(
            "circuit --hamiltonian h2.fcidump --construction trotter --time 1 --steps {needed} \
             --trotter-error 1e-3 --output met.json"
        ),
    );
    assert_eq!(
        met.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&met.stderr)
    );
    let document = read(&root, "met.json");
    assert_eq!(document["data"]["trotter_bound"]["verdict"], "met");
    assert_eq!(
        document["data"]["trotter_bound"]["bound_steps"].as_u64(),
        Some(u64::from(needed))
    );
    std::fs::remove_dir_all(&root).ok();
}

/// `qemicore measurement-programs`: one program per measurement setting and
/// the two calibration programs `tensored_programs` reads, each with its
/// hash.
#[test]
fn measurement_programs_are_written_with_their_hashes() {
    let root = scratch("programs");
    std::fs::write(root.join("h.txt"), "0.5 [Z0 Z1] +\n0.25 [X0 X1]").unwrap();
    std::fs::write(
        root.join("prep.qasm"),
        "OPENQASM 3.0;\ninclude \"stdgates.inc\";\nqubit[2] q;\nh q[0];\ncx q[0], q[1];\n",
    )
    .unwrap();
    let out = qemicore(
        &root,
        "measurement-programs --hamiltonian h.txt --format openfermion_qubit --qubits 2 \
         --preparation prep.qasm --mitigation tensored_programs --output programs.json",
    );
    assert_eq!(
        out.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let document = read(&root, "programs.json");
    assert_eq!(document["status"], "ok", "{}", document["error"]);
    let data = &document["data"];
    assert_eq!(data["groups"], 2, "ZZ and XX do not commute qubit-wise");
    let programs = data["programs"].as_array().unwrap();
    assert_eq!(programs.len(), 4);
    assert_eq!(programs[2]["role"], "calibration");
    assert_eq!(programs[3]["index"], 3);
    for program in programs {
        assert_eq!(program["circuit_hash"].as_str().unwrap().len(), 64);
        assert!(program["text"].as_str().unwrap().contains("measure"));
    }
    std::fs::remove_dir_all(&root).unwrap();
}
