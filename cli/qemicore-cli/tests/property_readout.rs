//! `qemicore run --operators` and `qemicore estimate --properties`, as a
//! user types them: a job writes the property operators of its active space
//! beside the FCIDUMP, and the estimate verb reads both.
//!
//! The chain held here is the one the manual gives:
//!
//! ```text
//! qemicore run -r casscf.json -o casscf.out.json --fcidump h.fcidump --operators ops.json
//! qemicore prepare --hamiltonian h.fcidump --state ci --source casci \
//!                  --write-state state.json --output prepare.json
//! qemicore estimate --hamiltonian h.fcidump --state-file state.json \
//!                   --properties ops.json --output exact.json
//! qemicore estimate --hamiltonian h.fcidump --state-file state.json \
//!                   --properties ops.json --select dipole_z,mulliken_charge_0 \
//!                   --covariance --target dipole_z=0.01 \
//!                   --estimator grouped-pauli --shots 20000 --output sampled.json
//! ```
//!
//! What it is held to: the molecule is neutral water, so the charges of
//! either scheme sum to zero and the electron count is ten whatever the
//! state; the two hydrogens are images of each other; and the sampled
//! figures sit within their own error bars of the exact ones.

#![allow(
    clippy::float_cmp,
    clippy::too_many_lines,
    reason = "tests compare engine output to the bit and keep one scenario per function"
)]

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use serde_json::Value;

/// A fresh directory for one test.
fn scratch(name: &str) -> PathBuf {
    let root = std::env::temp_dir().join(format!(
        "qemicore-readout-{name}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir(&root).unwrap();
    root
}

/// Run `qemicore <line>` in `root`, the line split at white space as a shell
/// would split it.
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

fn code(output: &Output) -> i32 {
    output.status.code().expect("exited")
}

fn read_json(path: &Path) -> Value {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    serde_json::from_slice(&bytes).unwrap()
}

fn number(value: &Value) -> f64 {
    value
        .as_f64()
        .unwrap_or_else(|| panic!("not a number: {value}"))
}

/// Run a quantum verb that must succeed and return the `data` of its result.
fn verb(root: &Path, line: &str, output: &str) -> Value {
    let ran = qemicore(root, line);
    assert_eq!(code(&ran), 0, "{line}: {ran:?}");
    let mut document = read_json(&root.join(output));
    assert_eq!(document["schema"], "qemicore.quantum-result/1");
    assert_eq!(document["status"], "ok", "{line}");
    document["data"].take()
}

/// Run a job that must succeed and return its result document.
fn job(root: &Path, line: &str, output: &str) -> Value {
    let ran = qemicore(root, line);
    assert_eq!(code(&ran), 0, "{line}: {ran:?}");
    let document = read_json(&root.join(output));
    assert!(document["error"].is_null(), "{line}: {}", document["error"]);
    document
}

const WATER: &str = r#""mol":{"geom":"O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587"}"#;

fn property(data: &Value, name: &str) -> Value {
    data["properties"]["properties"]
        .as_array()
        .expect("the properties")
        .iter()
        .find(|p| p["name"] == name)
        .unwrap_or_else(|| panic!("no property {name}"))
        .clone()
}

/// **The chain, as typed.**
#[test]
fn a_casscf_job_hands_its_property_operators_to_estimate() {
    let root = scratch("chain");
    std::fs::write(
        root.join("casscf.json"),
        format!(
            r#"{{{WATER},"method":{{"method":"CASSCF","basis":"STO-3G"}},"task":{{"active_space":{{"electrons":4,"orbitals":4}}}}}}"#
        ),
    )
    .unwrap();
    let result = job(
        &root,
        "run -r casscf.json -o casscf.out.json --fcidump h.fcidump --operators ops.json",
        "casscf.out.json",
    );
    let energy = number(&result["energy"]["total"]);
    // The flag asked for the default families, and the file is paired with
    // the dump written beside it.
    let operators = read_json(&root.join("ops.json"));
    assert_eq!(operators["schema"], "qemicore.active-operators/1");
    assert_eq!(operators["orbitals"], 4);
    assert_eq!(operators["core_orbitals"], 3);
    assert_eq!(operators["fcidump_hash"].as_str().unwrap().len(), 64);
    let names: Vec<&str> = operators["operators"]
        .as_array()
        .unwrap()
        .iter()
        .map(|o| o["name"].as_str().unwrap())
        .collect();
    assert_eq!(names.len(), 2 + 3 + 2 * 9);
    assert_eq!(
        &names[..5],
        ["electrons", "spin_z", "dipole_x", "dipole_y", "dipole_z"]
    );

    let prepared = verb(
        &root,
        "prepare --hamiltonian h.fcidump --state ci --source casci --write-state state.json --output prepare.json",
        "prepare.json",
    );
    assert!((number(&prepared["state"]["energy"]) - energy).abs() < 1e-8);

    let exact = verb(
        &root,
        "estimate --hamiltonian h.fcidump --state-file state.json --properties ops.json --output exact.json",
        "exact.json",
    );
    assert_eq!(exact["properties"]["estimator"], "exact");
    assert_eq!(
        exact["properties"]["orbital_hash"],
        operators["orbital_hash"]
    );
    let value = |name: &str| number(&property(&exact, name)["value"]);
    assert!((value("electrons") - 10.0).abs() < 1e-9);
    assert!(value("spin_z").abs() < 1e-9);
    for scheme in ["mulliken", "lowdin"] {
        let charges: Vec<f64> = (0..3)
            .map(|a| value(&format!("{scheme}_charge_{a}")))
            .collect();
        assert!(
            charges.iter().sum::<f64>().abs() < 1e-8,
            "{scheme}: {charges:?}"
        );
        assert!(
            (charges[1] - charges[2]).abs() < 1e-8,
            "{scheme}: {charges:?}"
        );
        assert!(
            charges[0] < 0.0 && charges[1] > 0.0,
            "{scheme}: {charges:?}"
        );
    }
    // The molecule lies in the yz plane with its axis along z.
    assert!(value("dipole_x").abs() < 1e-9 && value("dipole_y").abs() < 1e-8);
    assert!(value("dipole_z") > 0.1, "{}", value("dipole_z"));
    println!(
        "water/STO-3G CASSCF(4,4): dipole_z = {:.6} e*bohr, q(O) Mulliken = {:.6}, Lowdin = {:.6}",
        value("dipole_z"),
        value("mulliken_charge_0"),
        value("lowdin_charge_0"),
    );

    let sampled = verb(
        &root,
        "estimate --hamiltonian h.fcidump --state-file state.json --properties ops.json --select dipole_z,mulliken_charge_0 --covariance --target dipole_z=0.01 --estimator grouped-pauli --shots 20000 --seed 5 --output sampled.json",
        "sampled.json",
    );
    let block = &sampled["properties"];
    assert_eq!(block["shots"], 20000);
    let listed = block["properties"].as_array().unwrap();
    assert_eq!(listed.len(), 2);
    for p in listed {
        let (estimate, error) = (number(&p["value"]), number(&p["standard_error"]));
        let truth = value(p["name"].as_str().unwrap());
        assert!(
            error > 0.0 && (estimate - truth).abs() <= 5.0 * error,
            "{p}"
        );
    }
    assert_eq!(block["covariance"].as_array().unwrap().len(), 2);
    assert!(
        !listed[0]["account"]["counts"]
            .as_array()
            .unwrap()
            .is_empty()
    );
    assert!(listed[1]["account"].is_null());
    std::fs::remove_dir_all(&root).unwrap();
}

/// **What does not belong together is refused**, and nothing is written for
/// a refused export.
#[test]
fn a_readout_or_an_export_that_cannot_be_made_is_refused_by_name() {
    let root = scratch("refusals");
    for (name, method, space) in [
        (
            "casscf",
            "CASSCF",
            r#""active_space":{"electrons":4,"orbitals":4}"#,
        ),
        (
            "sci",
            "SCI",
            r#""active_space":{"electrons":4,"orbitals":4}"#,
        ),
    ] {
        std::fs::write(
            root.join(format!("{name}.json")),
            format!(r#"{{{WATER},"method":{{"method":"{method}","basis":"STO-3G"}},"task":{{{space}}}}}"#),
        )
        .unwrap();
        job(
            &root,
            &format!(
                "run -r {name}.json -o {name}.out.json --fcidump {name}.fcidump --operators {name}.ops.json"
            ),
            &format!("{name}.out.json"),
        );
    }
    // The operators of one job against the Hamiltonian of another.
    let ran = qemicore(
        &root,
        "estimate --hamiltonian sci.fcidump --state hf --properties casscf.ops.json --output mixed.json",
    );
    assert_eq!(code(&ran), 2, "{ran:?}");
    let document = read_json(&root.join("mixed.json"));
    assert_eq!(document["status"], "fail");
    assert!(
        document["error"]
            .to_string()
            .contains("was written beside an FCIDUMP with hash"),
        "{}",
        document["error"]
    );
    // The estimator the readout does not have.
    let ran = qemicore(
        &root,
        "estimate --hamiltonian casscf.fcidump --state hf --properties casscf.ops.json --estimator pauli-shadows --snapshots 100 --output shadows.json",
    );
    assert_eq!(code(&ran), 3, "{ran:?}");
    assert!(
        read_json(&root.join("shadows.json"))["error"]
            .to_string()
            .contains("a property readout with the pauli_shadows estimator")
    );
    // Flags of a readout without its file.
    let ran = qemicore(
        &root,
        "estimate --hamiltonian casscf.fcidump --state hf --covariance --output loose.json",
    );
    assert_eq!(code(&ran), 2, "{ran:?}");
    assert!(String::from_utf8_lossy(&ran.stderr).contains("--properties"));
    let ran = qemicore(
        &root,
        "estimate --hamiltonian casscf.fcidump --state hf --properties casscf.ops.json --target dipole_z --output bad.json",
    );
    assert_eq!(code(&ran), 2, "{ran:?}");
    assert!(String::from_utf8_lossy(&ran.stderr).contains("<name>=<epsilon>"));

    // The operators without the dump they are paired with: refused, and no
    // file is written.
    let ran = qemicore(
        &root,
        "run -r casscf.json -o alone.out.json --operators alone.ops.json",
    );
    assert_eq!(code(&ran), 3, "{ran:?}");
    let document = read_json(&root.join("alone.out.json"));
    assert!(
        document["error"]
            .to_string()
            .contains("task.operators without task.fcidump"),
        "{}",
        document["error"]
    );
    assert!(!root.join("alone.ops.json").exists());
    // A document that asks for the operators and is given no place for them.
    std::fs::write(
        root.join("asks.json"),
        format!(
            r#"{{{WATER},"method":{{"method":"CASSCF","basis":"STO-3G"}},"task":{{"fcidump":true,"operators":{{"families":["dipole"]}},"active_space":{{"electrons":4,"orbitals":4}}}}}}"#
        ),
    )
    .unwrap();
    let ran = qemicore(
        &root,
        "run -r asks.json -o asks.out.json --fcidump asks.fcidump",
    );
    assert_eq!(code(&ran), 2, "{ran:?}");
    assert!(
        read_json(&root.join("asks.out.json"))["error"]
            .to_string()
            .contains("no --operators <path> was given")
    );
    // Given one, the document's own families are what is written.
    job(
        &root,
        "run -r asks.json -o asks.out.json --fcidump asks.fcidump --operators asks.ops.json",
        "asks.out.json",
    );
    let written = read_json(&root.join("asks.ops.json"));
    assert_eq!(written["operators"].as_array().unwrap().len(), 3);
    std::fs::remove_dir_all(&root).unwrap();
}
