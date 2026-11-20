//! Standalone supplied-model plumbing, not physical validation of a torsion.
use serde_json::Value;
use std::{fs, path::Path, process::Command};

#[test]
fn standalone_rotor_capabilities_are_bounded_and_have_no_runtime_resources() {
    let completed = Command::new(env!("CARGO_BIN_EXE_qemicore"))
        .current_dir(std::env::temp_dir())
        .env_clear()
        .env("PATH", "")
        .args(["capabilities", "--json"])
        .output()
        .unwrap();
    assert!(completed.status.success(), "{completed:?}");
    let document: Value = serde_json::from_slice(&completed.stdout).unwrap();
    let rotor = &document["hindered_rotors"];
    assert_eq!(rotor["verification_in_progress"], false);
    assert_eq!(rotor["external_resources_required"], false);
    assert_eq!(rotor["physical_accuracy_certified"], false);
    assert_eq!(rotor["max_cutoff"], 128);
    assert_eq!(rotor["max_rotors"], 64);
    assert_eq!(rotor["automatic_torsion_or_inertia"], false);
    assert_eq!(rotor["request"], "engine.thermo.rotors");
}

#[test]
fn standalone_models_are_thread_identical_reported_cached_and_auditable() {
    let root = std::env::temp_dir().join(format!(
        "qemicore-rotors-cli-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir(&root).unwrap();
    let request = root.join("request.toml");
    let output = root.join("result.json");
    let report = root.join("report.md");
    let store = root.join("results.qdb");
    fs::write(
        &request,
        include_str!("../../../doc/examples/supplied-rotor.toml"),
    )
    .unwrap();
    let command = |threads: &str| {
        let mut c = Command::new(env!("CARGO_BIN_EXE_qemicore"));
        c.current_dir(&root)
            .env_clear()
            .env("PATH", "")
            .env("TMPDIR", &root)
            .env("RAYON_NUM_THREADS", threads);
        c
    };
    let mut previous = None;
    let mut identity = None;
    for threads in ["1", "2", "8"] {
        let planned = command(threads)
            .args(["plan", "--request"])
            .arg(&request)
            .output()
            .unwrap();
        assert!(planned.status.success(), "{planned:?}");
        let plan: Value = serde_json::from_slice(&planned.stdout).unwrap();
        if let Some(old) = identity.replace(plan["run_id"].clone()) {
            assert_eq!(old, plan["run_id"]);
        }
        let completed = command(threads)
            .args(["run", "--request"])
            .arg(&request)
            .arg("--output")
            .arg(&output)
            .arg("--report")
            .arg(&report)
            .output()
            .unwrap();
        assert!(completed.status.success(), "{completed:?}");
        let result: Value = serde_json::from_slice(&fs::read(&output).unwrap()).unwrap();
        assert_ne!(result["status"], "fail");
        assert_eq!(result["run"]["id"], plan["run_id"]);
        assert_eq!(
            result["thermo"]["rotors"]["records"][0]["status"],
            "observed-convergence"
        );
        assert_eq!(result["thermo"]["zero_point_energy"], 0.);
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
        let mut c = command("2");
        c.args(["run", "--request"])
            .arg(&request)
            .arg("--output")
            .arg(&output)
            .arg("--store")
            .arg(&store);
        if index == 2 {
            c.arg("--verify-cache");
        }
        let completed = c.output().unwrap();
        assert!(completed.status.success(), "{completed:?}");
        let result: Value = serde_json::from_slice(&fs::read(&output).unwrap()).unwrap();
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
    assert_report(&report);
    for entry in fs::read_dir(&root).unwrap() {
        fs::remove_file(entry.unwrap().path()).unwrap();
    }
    fs::remove_dir(&root).unwrap();
}

fn assert_report(report: &Path) {
    let text = fs::read_to_string(report).unwrap();
    for phrase in [
        "Explicit hindered-rotor replacements",
        "remaining harmonic ZPE",
        "not a total harmonic ZPE",
        "No inferred torsion",
    ] {
        assert!(text.contains(phrase), "{phrase}");
    }
}
