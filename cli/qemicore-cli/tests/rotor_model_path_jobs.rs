//! Standalone model-path adoption, native fixture preparation and full audit.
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
        "qemicore-model-path-cli-{}-{}",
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
    let mut requested = serde_json::to_value(spec).unwrap();
    let mut optimize = requested.clone();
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
    requested["mol"]["geom"] = json!(xyz);
    requested["engine"]["thermo"]["rotor_scans"][0]
        .as_object_mut()
        .unwrap()
        .remove("mode");
    requested["engine"]["thermo"]["rotor_matching"] = json!({
        "tangent_source":"model-path", "degeneracy_tolerance_cm1":1.,
        "minimum_support":0.8,"minimum_margin":0.5,"maximum_coupling":0.2
    });
    requested
}

#[test]
fn standalone_model_path_jobs_preserve_workers_reports_cache_and_full_audit() {
    let root = root();
    let spec = prepared(&root);
    let mut previous = None;
    for workers in ["1", "2", "8"] {
        let result = run(&root, &spec, workers, false, false);
        let block = &result["thermo"]["rotor_scans"];
        assert_eq!(
            block["method"],
            "native-model-path-matched-rotor-thermochemistry/1"
        );
        assert!(block["records"][0]["request"]["mode"].is_null());
        assert_eq!(block["records"][0]["assigned_mode"], 0);
        let paths = &block["matching"]["model_paths"];
        assert_eq!(paths["sources"][0]["kind"], "relaxed");
        assert_eq!(
            paths["sources"][0]["analysis"]["status"],
            "resolved-minimum"
        );
        assert_eq!(
            paths["reference"]["hessian_hartree_per_bohr2"],
            result["freq_analytic"]["hessian_hartree_per_bohr2"]
        );
        assert_eq!(
            paths["reference"]["geometry_bohr"],
            result["freq_analytic"]["normal_modes"]["geometry_bohr"]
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
    assert!(report.contains("Model-path tangent policy"));
    assert!(report.contains("fresh primary-frame derivative reference verified"));
    assert!(report.contains("Relaxed whole-group counting is not inferred"));
    // Keep only this test's uniquely created temporary directory in scope.
    for entry in fs::read_dir(&root).unwrap() {
        fs::remove_file(entry.unwrap().path()).unwrap();
    }
    fs::remove_dir(root).unwrap();
}
