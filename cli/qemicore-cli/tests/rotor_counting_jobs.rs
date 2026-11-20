//! Prepare, match and jointly count native rotor jobs with no executables available on PATH.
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
        "qemicore-counted-rotor-cli-{}-{}",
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
        "../../../doc/examples/joint-counted-rotor-scan.toml"
    ))
    .unwrap();
    let mut matching = serde_json::to_value(spec).unwrap();
    let mut optimization = matching.clone();
    optimization["task"]["prop"] = json!("optimize");
    optimization["engine"] = json!({"convergence":1e-11,"max_iterations":200,"opt":{
        "max_cycles":400,
        "max_force":1e-7,"rms_force":1e-7,"max_displacement":1e-6,"rms_displacement":1e-6
    }});
    let result = run(root, &optimization, "2", false, false);
    assert_eq!(result["opt"]["converged"], true);
    let coordinates = result["opt"]["geometry"].as_array().unwrap();
    let mut xyz = String::new();
    for (symbol, r) in result["opt"]["symbols"]
        .as_array()
        .unwrap()
        .iter()
        .zip(coordinates)
    {
        let xyz_a: [f64; 3] = std::array::from_fn(|k| {
            r[k].as_f64().unwrap() / qemicore_common::units::BOHR_PER_ANGSTROM
        });
        writeln!(
            xyz,
            "{} {:.15} {:.15} {:.15}",
            symbol.as_str().unwrap(),
            xyz_a[0],
            xyz_a[1],
            xyz_a[2]
        )
        .unwrap();
    }
    matching["mol"]["geom"] = json!(xyz);
    matching["engine"]["thermo"]["rotor_scans"][0]
        .as_object_mut()
        .unwrap()
        .remove("mode");
    matching["engine"]["thermo"]["rotor_matching"] = json!({
        "degeneracy_tolerance_cm1":1.,"minimum_support":0.8,"minimum_margin":0.5,"maximum_coupling":0.2
    });
    matching
}

#[test]
fn joint_counting_capabilities_keep_physical_and_discovery_limits_explicit() {
    let done = command(&std::env::temp_dir(), "2")
        .args(["capabilities", "--json"])
        .output()
        .unwrap();
    assert!(done.status.success(), "{done:?}");
    let caps: Value = serde_json::from_slice(&done.stdout).unwrap();
    let c = &caps["hindered_rotors"]["fresh_scan_jobs"]["joint_counting"];
    assert_eq!(c["request"], "engine.thermo.rotor_counting");
    assert_eq!(c["full_circle_individual_spectra"], true);
    assert_eq!(c["whole_group_model_correspondence_required"], true);
    assert_eq!(c["chemical_candidate_discovery"], false);
    assert_eq!(c["physical_accuracy_certified"], false);
    assert_eq!(c["end_to_end_tested_references"], json!(["RHF"]));
    assert_eq!(c["verification_in_progress"], false);
    assert_eq!(
        caps["hindered_rotors"]["external_resources_required"],
        false
    );
}

#[test]
fn standalone_joint_counting_is_thread_identical_reported_cached_and_audited() {
    let root = root();
    let spec = prepared(&root);
    let mut previous = None;
    for workers in ["1", "2", "8"] {
        let result = run(&root, &spec, workers, false, false);
        let block = &result["thermo"]["rotor_scans"];
        assert_eq!(
            block["counting"]["group"]["orders"],
            json!({"external":6,"joint":18,"internal_index":3})
        );
        assert_eq!(block["counting"]["actions"].as_array().unwrap().len(), 18);
        assert!(block["records"][0]["request"].get("symmetry").is_none());
        assert!(
            block["counting"]["checks"]
                .as_array()
                .unwrap()
                .iter()
                .all(|c| c["accepted"] == true)
        );
        assert!(block["records"][0]["request"].get("mode").is_none());
        assert_eq!(
            block["records"][0]["assigned_mode"],
            block["matching"]["candidates"][0]["mode"]
        );
        let scientific = (
            result["run"]["id"].clone(),
            result["freq_analytic"].clone(),
            result["thermo"].clone(),
        );
        if let Some(old) = previous.replace(scientific.clone()) {
            assert_eq!(old, scientific);
        }
    }
    for i in 0..3 {
        let result = run(&root, &spec, "2", true, i == 2);
        assert_eq!(result["thermo"], previous.as_ref().unwrap().2);
        if i == 1 {
            assert_eq!(result["run"]["cached"], true);
        }
        if i == 2 {
            assert_eq!(result["cache_audit"]["outcome"], "matched");
        }
    }
    let report = fs::read_to_string(root.join("report.md")).unwrap();
    assert!(report.contains("Native mode matching"));
    assert!(report.contains("not physical rotor certification"));
    assert!(report.contains("Joint configurational counting"));
    assert!(report.contains("applied once"));
    for bad_divisor in [0, 3] {
        let mut bad = spec.clone();
        bad["engine"]["thermo"]["rotor_scans"][0]["symmetry"] = json!(bad_divisor);
        fs::write(root.join("invalid.json"), serde_json::to_vec(&bad).unwrap()).unwrap();
        let done = command(&root, "2")
            .args(["run", "--request"])
            .arg(root.join("invalid.json"))
            .output()
            .unwrap();
        assert!(!done.status.success(), "{done:?}");
    }
    for entry in fs::read_dir(&root).unwrap() {
        fs::remove_file(entry.unwrap().path()).unwrap();
    }
    fs::remove_dir(root).unwrap();
}
