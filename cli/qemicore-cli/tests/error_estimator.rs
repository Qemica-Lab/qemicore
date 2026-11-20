//! Embedded estimators, recorded uncertainty and cache reuse need no external runtime.
use serde_json::{Value, json};
use std::{fs, process::Command};

#[test]
fn native_dft_ladder_functionals_run_without_external_runtime() {
    let root = std::env::temp_dir().join(format!("qemicore-dft-cli-{}", std::process::id()));
    fs::create_dir(&root).unwrap();
    let request = root.join("request.json");
    let output = root.join("result.json");
    let store = root.join("cache.qdb");
    let run = |threads: &str, cached: bool| -> Value {
        let mut command = Command::new(env!("CARGO_BIN_EXE_qemicore"));
        command
            .current_dir(&root)
            .env_clear()
            .env("PATH", "")
            .env("RAYON_NUM_THREADS", threads)
            .args(["run", "--request"])
            .arg(&request)
            .arg("--output")
            .arg(&output);
        if cached {
            command.arg("--store").arg(&store);
        }
        let result = command.output().unwrap();
        assert!(result.status.success(), "{result:?}");
        serde_json::from_slice(&fs::read(&output).unwrap()).unwrap()
    };
    for functional in ["SVWN", "PBE", "BLYP", "PBE0", "B3LYP"] {
        fs::write(
            &request,
            json!({"mol":{"geom":"H 0 0 0\nH 0 0 0.74"},
            "method":{"method":"RHF","basis":"6-31G*","functional":functional}})
            .to_string(),
        )
        .unwrap();
        let first = run("1", false);
        assert_eq!(first["diag"]["converged"], true);
        assert!(first["diag"]["xc_electrons"].as_f64().unwrap().is_finite());
        let second = run("2", true);
        assert_eq!(first["run"]["id"], second["run"]["id"]);
        assert_eq!(first["energy"], second["energy"]);
        let hit = run("8", true);
        assert_eq!(hit["run"]["cached"], true);
        assert_eq!(hit["energy"], first["energy"]);
        let fresh = run("8", false);
        assert_eq!(fresh["energy"], first["energy"]);
        assert_eq!(fresh["unc"], first["unc"]);
    }
    // An explicit default grid excludes wavefunction candidates, exercising
    // real automatic DFT resolution and embedded-estimator cache validation.
    fs::write(
        &request,
        json!({"mol":{"geom":"H 0 0 0\nH 0 0 0.74"},
        "task":{"target":"40 kcal/mol"},"engine":{"grid":{}}})
        .to_string(),
    )
    .unwrap();
    let automatic = run("1", true);
    let level = &automatic["plan"]["contract"]["level"];
    assert_eq!(
        level["calibration"]["dataset"],
        "data/benchmarks/dft-ladder-reactions.json"
    );
    assert_eq!(level["calibration"]["status"], "unverified");
    assert!(level["coverage"].is_null());
    let hit = run("8", true);
    assert_eq!(hit["run"]["cached"], true);
    assert_eq!(hit["plan"]["contract"], automatic["plan"]["contract"]);
    assert_eq!(run("2", false)["energy"], automatic["energy"]);
    for path in [&request, &output, &store] {
        fs::remove_file(path).unwrap();
    }
    fs::remove_dir(root).unwrap();
}

#[test]
fn native_estimators_json_toml_threads_reports_and_cache_are_standalone() {
    let root = std::env::temp_dir().join(format!("qemicore-estimator-cli-{}", std::process::id()));
    fs::create_dir(&root).unwrap();
    let request = root.join("request.json");
    let toml = root.join("request.toml");
    let output = root.join("result.json");
    let report = root.join("report.md");
    let store = root.join("cache.qdb");
    fs::write(&request, json!({"mol":{"geom":"H 0 0 0\nH 0 0 0.74"},"method":{"method":"MP2","basis":"6-31G"},"engine":{"stability":{"mode":"off"}}}).to_string()).unwrap();
    fs::write(&toml, "[mol]\ngeom = \"H 0 0 0\\nH 0 0 0.74\"\n[method]\nmethod = \"MP2\"\nbasis = \"6-31G\"\n[engine.stability]\nmode = \"off\"\n").unwrap();
    let run = |path: &std::path::Path, threads: &str, cached: bool| -> Value {
        let mut command = Command::new(env!("CARGO_BIN_EXE_qemicore"));
        command
            .current_dir(&root)
            .env_clear()
            .env("PATH", "")
            .env("RAYON_NUM_THREADS", threads)
            .args(["run", "--request"])
            .arg(path)
            .arg("--output")
            .arg(&output)
            .arg("--report")
            .arg(&report);
        if cached {
            command.arg("--store").arg(&store);
        }
        let result = command.output().unwrap();
        assert!(result.status.success(), "{result:?}");
        serde_json::from_slice(&fs::read(&output).unwrap()).unwrap()
    };
    let first = run(&request, "1", false);
    let term = first["unc"]["terms"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["kind"] == "method")
        .unwrap();
    assert_eq!(
        term["calibration"]["estimator"]["implementation"],
        "native-empirical-interval/1"
    );
    assert_eq!(
        term["calibration"]["estimator"]["residual_units"],
        "dimensionless"
    );
    assert_eq!(term["calibration"]["status"], "unverified");
    assert!(term["coverage"].is_null());
    let second = run(&toml, "2", true);
    assert_eq!(second["unc"], first["unc"]);
    assert_eq!(second["run"]["id"], first["run"]["id"]);
    assert_eq!(run(&request, "8", false)["unc"], first["unc"]);
    let hit = run(&request, "8", true);
    assert_eq!(hit["run"]["cached"], true);
    assert_eq!(hit["unc"], first["unc"]);
    assert!(
        fs::read_to_string(&report)
            .unwrap()
            .contains("Estimator `native-empirical-interval/1`")
    );
    let capabilities = Command::new(env!("CARGO_BIN_EXE_qemicore"))
        .current_dir(&root)
        .env_clear()
        .env("PATH", "")
        .arg("capabilities")
        .output()
        .unwrap();
    assert!(capabilities.status.success());
    let capabilities: Value = serde_json::from_slice(&capabilities.stdout).unwrap();
    assert_eq!(
        capabilities["error_estimators"]["external_runtime_required"],
        false
    );
    assert_eq!(
        capabilities["error_estimators"]["job_coverage_certified"],
        false
    );
    for path in [&request, &toml, &output, &report, &store] {
        fs::remove_file(path).unwrap();
    }
    fs::remove_dir(root).unwrap();
}
