//! Standalone independently relaxed rotor jobs, with no external executable PATH.
use qemicore_common::schema::job::JobSpec;
use serde_json::{Value, json};
use std::{
    fmt::Write as _,
    fs,
    path::{Path, PathBuf},
    process::Command,
};

fn command(root: &Path, workers: &str) -> Command {
    let mut c = Command::new(env!("CARGO_BIN_EXE_qemicore"));
    c.current_dir(root)
        .env_clear()
        .env("PATH", "")
        .env("TMPDIR", root)
        .env("RAYON_NUM_THREADS", workers);
    c
}

fn root() -> PathBuf {
    let p = std::env::temp_dir().join(format!(
        "qemicore-relaxed-rotor-cli-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir(&p).unwrap();
    p
}

fn run(root: &Path, spec: &Value, workers: &str, cached: bool, audit: bool) -> Value {
    fs::write(root.join("request.json"), serde_json::to_vec(spec).unwrap()).unwrap();
    let mut c = command(root, workers);
    c.args(["run", "--request"])
        .arg(root.join("request.json"))
        .arg("--output")
        .arg(root.join("result.json"))
        .arg("--report")
        .arg(root.join("report.md"));
    if cached {
        c.arg("--store").arg(root.join("results.qdb"));
    }
    if audit {
        c.arg("--verify-cache");
    }
    let done = c.output().unwrap();
    assert!(done.status.success(), "{done:?}");
    let result: Value =
        serde_json::from_slice(&fs::read(root.join("result.json")).unwrap()).unwrap();
    assert_ne!(result["status"], "fail", "{result}");
    result
}

fn prepared(root: &Path) -> Value {
    let spec = JobSpec::from_toml(include_str!(
        "../../../doc/examples/relaxed-rotor-scan.toml"
    ))
    .unwrap();
    let mut relaxed = serde_json::to_value(spec).unwrap();
    let mut optimize = relaxed.clone();
    optimize["task"]["prop"] = json!("optimize");
    optimize["engine"] = json!({"convergence":1e-11,"max_iterations":200,"opt":{
        "max_cycles":1000,"max_force":1e-9,"rms_force":1e-9,"max_displacement":1e-8,"rms_displacement":1e-8
    }});
    let result = run(root, &optimize, "2", false, false);
    assert_eq!(result["opt"]["converged"], true);
    let mut xyz = String::new();
    for (symbol, r) in result["opt"]["symbols"]
        .as_array()
        .unwrap()
        .iter()
        .zip(result["opt"]["geometry"].as_array().unwrap())
    {
        let a: [f64; 3] = std::array::from_fn(|k| {
            r[k].as_f64().unwrap() / qemicore_common::units::BOHR_PER_ANGSTROM
        });
        writeln!(
            xyz,
            "{} {:.15} {:.15} {:.15}",
            symbol.as_str().unwrap(),
            a[0],
            a[1],
            a[2]
        )
        .unwrap();
    }
    relaxed["mol"]["geom"] = json!(xyz);
    relaxed
}

#[test]
fn relaxed_capabilities_keep_reference_and_correspondence_limits_explicit() {
    let done = command(&std::env::temp_dir(), "2")
        .args(["capabilities", "--json"])
        .output()
        .unwrap();
    assert!(done.status.success(), "{done:?}");
    let caps: Value = serde_json::from_slice(&done.stdout).unwrap();
    let c = &caps["hindered_rotors"]["fresh_scan_jobs"]["relaxation"];
    assert_eq!(c["request"], "engine.thermo.rotor_scans[].relaxation");
    assert_eq!(c["max_atoms"], 32);
    assert_eq!(c["fresh_derivative_audit"], true);
    assert_eq!(c["primary_reference_geometry_checked"], true);
    assert_eq!(c["explicit_modes_and_divisors_required"], false);
    assert_eq!(
        c["explicit_modes_required_without_model_path_matching"],
        true
    );
    assert_eq!(c["explicit_divisors_required"], true);
    assert_eq!(c["rigid_mode_matching"], false);
    assert_eq!(c["rigid_joint_counting"], false);
    assert_eq!(c["physical_accuracy_certified"], false);
    assert_eq!(c["end_to_end_tested_references"], json!(["RHF"]));
    assert_eq!(c["verification_in_progress"], false);
    let matching = &caps["hindered_rotors"]["fresh_scan_jobs"]["mode_matching"];
    assert_eq!(matching["default_tangent_source"], "rigid-fragment");
    let paths = &matching["model_path"];
    assert_eq!(
        paths["request"],
        "engine.thermo.rotor_matching.tangent_source"
    );
    assert_eq!(paths["value"], "model-path");
    assert_eq!(
        paths["method"],
        "native-model-path-matched-rotor-thermochemistry/1"
    );
    assert_eq!(paths["sources"], json!(["rigid", "relaxed"]));
    assert_eq!(paths["relaxed_joint_counting"], false);
    assert_eq!(paths["external_resources_required"], false);
    assert_eq!(paths["end_to_end_tested_references"], json!(["RHF"]));
    assert_eq!(paths["verification_in_progress"], false);
    assert_eq!(
        caps["hindered_rotors"]["fresh_scan_jobs"]["relaxed_scans"],
        true
    );
    assert_eq!(
        caps["hindered_rotors"]["external_resources_required"],
        false
    );
}

#[test]
fn standalone_relaxed_jobs_are_thread_identical_reported_cached_and_audited() {
    let root = root();
    let spec = prepared(&root);
    let mut previous = None;
    for workers in ["1", "2", "8"] {
        let result = run(&root, &spec, workers, false, false);
        let block = &result["thermo"]["rotor_scans"];
        assert_eq!(
            block["method"],
            "native-fresh-relaxed-rotor-thermochemistry/1"
        );
        let record = &block["records"][0];
        assert!(record["relaxation"]["training"].as_array().unwrap().len() >= 17);
        assert!(
            record["history"]
                .as_array()
                .unwrap()
                .iter()
                .all(|s| s["sampling"].is_null() && s["relaxed_sampling"].is_object())
        );
        let scientific = (
            result["run"]["id"].clone(),
            result["energy"].clone(),
            result["freq_analytic"].clone(),
            result["thermo"].clone(),
        );
        if let Some(old) = previous.replace(scientific.clone()) {
            assert_eq!(old, scientific);
        }
    }
    for i in 0..3 {
        let result = run(&root, &spec, "2", true, i == 2);
        assert_eq!(result["thermo"], previous.as_ref().unwrap().3);
        if i == 1 {
            assert_eq!(result["run"]["cached"], true);
        }
        if i == 2 {
            assert_eq!(result["cache_audit"]["outcome"], "matched");
        }
    }
    let report = fs::read_to_string(root.join("report.md")).unwrap();
    assert!(report.contains("Relaxed sources"));
    assert!(report.contains("not all optimizer trials"));
    assert!(report.contains("not global-branch or physical rotor certification"));
    for entry in fs::read_dir(&root).unwrap() {
        fs::remove_file(entry.unwrap().path()).unwrap();
    }
    fs::remove_dir(root).unwrap();
}
