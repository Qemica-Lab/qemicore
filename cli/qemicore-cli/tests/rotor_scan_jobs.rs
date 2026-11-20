//! Fresh native scan jobs through a standalone executable without an executable PATH.
use serde_json::Value;
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
};

fn command(root: &Path, workers: &str) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_qemicore"));
    command
        .current_dir(root)
        .env_clear()
        .env("PATH", "")
        .env("TMPDIR", root)
        .env("RAYON_NUM_THREADS", workers);
    command
}

fn temporary_root() -> PathBuf {
    let root = std::env::temp_dir().join(format!(
        "qemicore-fresh-rotor-cli-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir(&root).unwrap();
    root
}

fn run(root: &Path, workers: &str, cached: bool, audited: bool) -> Value {
    let mut c = command(root, workers);
    c.args(["run", "--request"])
        .arg(root.join("request.toml"))
        .arg("--output")
        .arg(root.join("result.json"))
        .arg("--report")
        .arg(root.join("report.md"));
    if cached {
        c.arg("--store").arg(root.join("results.qdb"));
    }
    if audited {
        c.arg("--verify-cache");
    }
    let done = c.output().unwrap();
    assert!(done.status.success(), "{done:?}");
    let result: Value =
        serde_json::from_slice(&fs::read(root.join("result.json")).unwrap()).unwrap();
    assert_ne!(result["status"], "fail");
    result
}

#[test]
fn native_scan_capabilities_distinguish_explicit_rigid_jobs_from_automatic_perception() {
    let root = std::env::temp_dir();
    let output = command(&root, "2")
        .args(["capabilities", "--json"])
        .output()
        .unwrap();
    assert!(output.status.success(), "{output:?}");
    let value: Value = serde_json::from_slice(&output.stdout).unwrap();
    let scans = &value["hindered_rotors"]["fresh_scan_jobs"];
    assert_eq!(scans["request"], "engine.thermo.rotor_scans");
    assert_eq!(scans["result"], "thermo.rotor_scans");
    assert_eq!(scans["max_models"], 8);
    assert_eq!(scans["automatic_assignment"], false);
    assert_eq!(scans["relaxed_scans"], true);
    assert_eq!(
        scans["end_to_end_tested_references"],
        serde_json::json!(["RHF"])
    );
    assert_eq!(scans["physical_accuracy_certified"], false);
    assert_eq!(scans["verification_in_progress"], false);
    assert_eq!(
        value["hindered_rotors"]["external_resources_required"],
        false
    );
}

#[test]
fn standalone_fresh_scans_are_thread_identical_reported_cached_and_fully_audited() {
    let root = temporary_root();
    fs::write(
        root.join("request.toml"),
        include_str!("../../../doc/examples/rigid-rotor-scan.toml"),
    )
    .unwrap();
    let mut previous = None;
    let mut identity = None;
    for workers in ["1", "2", "8"] {
        let output = command(&root, workers)
            .args(["plan", "--request"])
            .arg(root.join("request.toml"))
            .output()
            .unwrap();
        assert!(output.status.success(), "{output:?}");
        let planned: Value = serde_json::from_slice(&output.stdout).unwrap();
        let result = run(&root, workers, false, false);
        assert_eq!(result["run"]["id"], planned["run_id"]);
        if let Some(old) = identity.replace(result["run"]["id"].clone()) {
            assert_eq!(old, result["run"]["id"]);
        }
        let record = &result["thermo"]["rotor_scans"]["records"][0];
        assert_eq!(record["evaluations"].as_array().unwrap().len(), 201);
        assert_eq!(
            record["history"].as_array().unwrap().last().unwrap()["stable_intervals"],
            2
        );
        assert_eq!(
            result["thermo"]["rotor_scans"]["molecular_reference_energy_hartree"],
            result["energy"]["scf"]
        );
        let scientific = (
            result["energy"].clone(),
            result["freq_analytic"].clone(),
            result["thermo"].clone(),
        );
        if let Some(old) = previous.replace(scientific.clone()) {
            assert_eq!(old, scientific);
        }
    }
    for index in 0..3 {
        let result = run(&root, "2", true, index == 2);
        assert_eq!(Some(&result["run"]["id"]), identity.as_ref());
        if index == 1 {
            assert_eq!(result["run"]["cached"], true);
        }
        if index == 2 {
            assert_eq!(result["cache_audit"]["outcome"], "matched");
            assert_eq!(
                result["cache_audit"]["cached_digest"],
                result["cache_audit"]["recomputed_digest"]
            );
        }
    }
    let report = fs::read_to_string(root.join("report.md")).unwrap();
    for phrase in [
        "Fresh scan-derived",
        "remaining harmonic ZPE",
        "not a total harmonic ZPE",
        "No automatic bond",
    ] {
        assert!(report.contains(phrase), "{phrase}");
    }
    for entry in fs::read_dir(&root).unwrap() {
        fs::remove_file(entry.unwrap().path()).unwrap();
    }
    fs::remove_dir(&root).unwrap();
}
