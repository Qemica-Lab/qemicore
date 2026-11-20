//! Encoding budgets on the standalone command path, without external executables.
use serde_json::{Value, json};
use std::{fs, process::Command};

#[test]
fn selected_correction_capability_does_not_require_cholesky_or_an_external_engine() {
    let done = Command::new(env!("CARGO_BIN_EXE_qemicore"))
        .current_dir(std::env::temp_dir())
        .env_clear()
        .env("PATH", "")
        .args(["capabilities", "--json"])
        .output()
        .unwrap();
    assert!(done.status.success(), "{done:?}");
    let document: Value = serde_json::from_slice(&done.stdout).unwrap();
    let correction = &document["active_correction"];
    assert_eq!(correction["path"], "task.active_space.diagnostic");
    assert_eq!(correction["options"], json!(["mp2", "nevpt2"]));
    assert_eq!(correction["requires_cholesky"], false);
    assert_eq!(correction["external_runtime"], false);
    assert_eq!(correction["verification_in_progress"], false);
    assert_eq!(correction["confidence"], "Heuristic");
    assert_eq!(correction["max_full_orbitals"], 32);
    assert_eq!(correction["max_cas_determinants"], 4096);
    assert!(correction.get("max_support").is_none());
    assert_eq!(
        correction["library"],
        "qemicore_corr::mrpt::nevpt2 (strongly contracted, factored evaluation)"
    );
}

#[test]
fn selected_correction_json_toml_reports_cache_and_threads_are_standalone() {
    let root = std::env::temp_dir().join(format!(
        "qemicore-active-correction-cli-{}",
        std::process::id()
    ));
    fs::create_dir(&root).unwrap();
    let request = root.join("request.json");
    let toml = root.join("request.toml");
    let output = root.join("result.json");
    let report = root.join("report.md");
    let store = root.join("cache.qdb");
    let spec = qemicore::common::schema::job::JobSpec::from_json(&json!({
        "mol":{"geom":"Li 0 0 0\nH 0 0 1.6"},
        "method":{"method":"RHF","basis":"STO-3G"},
        "engine":{"fock":"direct","cholesky_threshold":1e-10,"stability":{"mode":"off"}},
        "task":{"prop":"resource","active_space":{"electrons":2,"orbitals":2,"diagnostic":"nevpt2"}}
    }).to_string()).unwrap();
    fs::write(&request, spec.to_json().unwrap()).unwrap();
    fs::write(&toml, spec.to_toml().unwrap()).unwrap();
    let run = |input: &std::path::Path, threads: &str, cached: bool| {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_qemicore"));
        cmd.current_dir(&root)
            .env_clear()
            .env("PATH", "")
            .env("RAYON_NUM_THREADS", threads)
            .args(["run", "--request"])
            .arg(input)
            .arg("--output")
            .arg(&output)
            .arg("--report")
            .arg(&report);
        if cached {
            cmd.arg("--store").arg(&store);
        }
        let done = cmd.output().unwrap();
        assert!(done.status.success(), "{done:?}");
        serde_json::from_slice::<Value>(&fs::read(&output).unwrap()).unwrap()
    };
    let first = run(&request, "1", true);
    let correction = &first["resource"]["active_space"]["correction"];
    assert_eq!(correction["method"], "native-fixed-orbital-sc-nevpt2/2");
    assert_eq!(correction["input"]["kind"], "orbital_pair_factors");
    assert_eq!(correction["alpha_electrons"], 1);
    assert_eq!(correction["beta_electrons"], 1);
    assert!(correction["correction_energy_ha"].as_f64().unwrap() < 0.0);
    assert_correlated_budget(&first);
    let model = first["resource"]["model"].as_str().unwrap();
    assert!(model.contains("reconstructs the full selected-frame MO n^4 tensor"));
    assert!(model.contains("budget uses the absolute native fixed-orbital SC-NEVPT2"));
    assert!(!model.contains("never held"));
    let rendered = fs::read_to_string(&report).unwrap();
    assert!(rendered.contains("Selected-space correlated diagnostic"));
    assert!(rendered.contains("not a rigorous/calibrated truncation bound"));
    let cached = run(&toml, "2", true);
    assert_eq!(cached["run"]["cached"], true);
    assert_eq!(cached["run"]["id"], first["run"]["id"]);
    assert_eq!(cached["resource"], first["resource"]);
    for threads in ["1", "2", "8"] {
        let fresh = run(&request, threads, false);
        assert!(fresh["run"]["cached"].is_null());
        assert_eq!(fresh["resource"], first["resource"]);
        assert_eq!(fresh["energy"], first["energy"]);
    }
    for file in [&request, &toml, &output, &report, &store] {
        fs::remove_file(file).unwrap();
    }
    fs::remove_dir(root).unwrap();
}

fn assert_correlated_budget(value: &Value) {
    use qemicore_common::schema::error_term::{ConfidenceBasis, TermKind};
    let parsed: qemicore_common::schema::result::CalcResult =
        serde_json::from_value(value.clone()).unwrap();
    let resource = parsed.resource.as_ref().unwrap();
    let correction = resource
        .active_space
        .as_ref()
        .unwrap()
        .correction
        .as_ref()
        .unwrap();
    correction.validate().unwrap();
    let magnitude = correction.correction_energy_ha.abs().to_bits();
    assert!(!resource.encodings.is_empty());
    for budget in std::iter::once(resource.budget.as_ref().unwrap()).chain(
        resource
            .encodings
            .iter()
            .map(|row| row.budget.as_ref().unwrap()),
    ) {
        let terms: Vec<_> = budget
            .terms
            .iter()
            .filter(|t| t.kind == TermKind::ActiveSpace)
            .collect();
        assert_eq!(terms.len(), 1);
        let term = terms[0];
        assert_eq!(term.basis, ConfidenceBasis::Heuristic);
        assert_eq!(term.minus.to_bits(), magnitude);
        assert_eq!(term.plus.to_bits(), magnitude);
        assert!(term.coverage.is_none());
        assert!(term.calibration.is_none());
        assert!(
            term.source
                .as_ref()
                .unwrap()
                .contains("actual supplied orbital-pair factors")
        );
    }
}

#[test]
fn standalone_spectral_report_cache_and_fresh_threads_need_no_external_executable() {
    let root = std::env::temp_dir().join(format!("qemicore-spectral-cli-{}", std::process::id()));
    fs::create_dir(&root).unwrap();
    let request = root.join("request.json");
    let output = root.join("result.json");
    let report = root.join("report.md");
    let store = root.join("cache.qdb");
    fs::write(&request, json!({"mol":{"geom":"H 0 0 0\nH 0 0 0.74"},"method":{"method":"RHF","basis":"STO-3G"},"engine":{"fock":"direct","cholesky_threshold":1e-12,"stability":{"mode":"off"}},"task":{"prop":"resource","spectral":{}}}).to_string()).unwrap();
    let run = |threads: &str, cached: bool| {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_qemicore"));
        cmd.current_dir(&root)
            .env_clear()
            .env("PATH", "")
            .env("RAYON_NUM_THREADS", threads)
            .args(["run", "--request"])
            .arg(&request)
            .arg("--output")
            .arg(&output)
            .arg("--report")
            .arg(&report);
        if cached {
            cmd.arg("--store").arg(&store);
        }
        let done = cmd.output().unwrap();
        assert!(done.status.success(), "{done:?}");
        serde_json::from_slice::<Value>(&fs::read(&output).unwrap()).unwrap()
    };
    let first = run("1", true);
    let info = &first["resource"]["spectral"];
    assert_eq!(info["method"], "native-fixed-h-spectral-ritz/1");
    assert_eq!(info["stop"], "residual_converged");
    assert_eq!(info["determinants"], 4);
    assert_eq!(info["settings"]["max_iterations"], 500);
    assert!(info["total_energy_ha"].as_f64().unwrap() < -1.13);
    let rendered = fs::read_to_string(&report).unwrap();
    assert!(rendered.contains("Native spectral-sector diagnostic"));
    assert!(rendered.contains("not a global ground-state"));
    assert!(rendered.contains("not the fixed-T-prime"));
    let cached = run("2", true);
    assert_eq!(cached["run"]["cached"], true);
    assert_eq!(cached["resource"], first["resource"]);
    for threads in ["1", "2", "8"] {
        let fresh = run(threads, false);
        assert!(fresh["run"]["cached"].is_null());
        assert_eq!(fresh["resource"]["spectral"], *info);
        assert_eq!(fresh["energy"], first["energy"]);
    }
    for file in [&request, &output, &report, &store] {
        fs::remove_file(file).unwrap();
    }
    fs::remove_dir(root).unwrap();
}

#[test]
fn standalone_thc_report_and_cache_need_no_external_executable() {
    let root = std::env::temp_dir().join(format!("qemicore-thc-cli-{}", std::process::id()));
    fs::create_dir(&root).unwrap();
    let request = root.join("request.json");
    let output = root.join("result.json");
    let report = root.join("report.md");
    let store = root.join("cache.qdb");
    fs::write(&request, json!({"mol":{"geom":"H 0 0 0\nH 0 0 0.74"},"method":{"method":"RHF","basis":"STO-3G"},"engine":{"cholesky_threshold":0.01,"stability":{"mode":"off"}},"task":{"prop":"resource","precision":0.001,"encoding":{"thc":{"rank":3}}}}).to_string()).unwrap();
    let run = |threads: &str| {
        Command::new(env!("CARGO_BIN_EXE_qemicore"))
            .current_dir(&root)
            .env_clear()
            .env("PATH", root.join("empty-path"))
            .env("RAYON_NUM_THREADS", threads)
            .args(["run", "--request"])
            .arg(&request)
            .arg("--output")
            .arg(&output)
            .arg("--report")
            .arg(&report)
            .arg("--store")
            .arg(&store)
            .output()
            .unwrap()
    };
    let first = run("1");
    assert!(first.status.success(), "{first:?}");
    let result: Value = serde_json::from_slice(&fs::read(&output).unwrap()).unwrap();
    assert_ne!(result["status"], "fail");
    let encodings = result["resource"]["encodings"].as_array().unwrap();
    assert_eq!(encodings.len(), 3);
    let thc = &encodings[2];
    assert_eq!(thc["encoding"], "tensor-hypercontraction");
    assert_eq!(thc["thc_fit"]["stop"], "residual_target");
    assert_eq!(thc["thc_fit"]["settings"]["rank"], 3);
    assert_eq!(thc["energy_offset"]["amplification"], 0.0);
    assert_eq!(thc["factory"]["status"], "estimated");
    let rendered = fs::read_to_string(&report).unwrap();
    assert!(rendered.contains("Native THC fit"));
    assert!(rendered.contains("tensor-hypercontraction energy budget"));
    let second = run("1");
    assert!(second.status.success(), "{second:?}");
    let cached: Value = serde_json::from_slice(&fs::read(&output).unwrap()).unwrap();
    assert_eq!(cached["run"]["cached"], true);
    assert_eq!(cached["resource"], result["resource"]);
    // Force a new calculation under another thread count, not a cached comparison.
    fs::remove_file(&store).unwrap();
    let third = run("3");
    assert!(third.status.success(), "{third:?}");
    let threaded: Value = serde_json::from_slice(&fs::read(&output).unwrap()).unwrap();
    assert!(
        threaded["run"]["cached"].is_null(),
        "false cache flags are omitted"
    );
    assert_eq!(threaded["resource"], result["resource"]);
    for file in [&request, &output, &report, &store] {
        fs::remove_file(file).unwrap();
    }
    fs::remove_dir(root).unwrap();
}

#[test]
fn standalone_resource_report_and_cache_preserve_encoding_budgets() {
    let root = std::env::temp_dir().join(format!(
        "qemicore-resource-budget-cli-{}",
        std::process::id()
    ));
    fs::create_dir(&root).unwrap();
    let request = root.join("request.json");
    let output = root.join("result.json");
    let report = root.join("report.md");
    let store = root.join("cache.qdb");
    fs::write(&request, json!({"mol":{"geom":"H 0 0 0\nH 0 0 0.74"},"method":{"method":"RHF","basis":"STO-3G"},"engine":{"cholesky_threshold":0.01,"stability":{"mode":"off"}},"task":{"prop":"resource","precision":0.001}}).to_string()).unwrap();
    let run = || {
        Command::new(env!("CARGO_BIN_EXE_qemicore"))
            .current_dir(&root)
            .env_clear()
            .env("PATH", root.join("empty-path"))
            .env("RAYON_NUM_THREADS", "2")
            .args(["run", "--request"])
            .arg(&request)
            .arg("--output")
            .arg(&output)
            .arg("--report")
            .arg(&report)
            .arg("--store")
            .arg(&store)
            .output()
            .unwrap()
    };
    let first = run();
    assert!(first.status.success(), "{first:?}");
    let result: Value = serde_json::from_slice(&fs::read(&output).unwrap()).unwrap();
    assert_ne!(result["status"], "fail");
    let encodings = result["resource"]["encodings"].as_array().unwrap();
    assert_eq!(encodings.len(), 2);
    for e in encodings {
        assert!(!e["budget"]["terms"].as_array().unwrap().is_empty());
        assert!(!e["budget"]["omitted"].as_array().unwrap().is_empty());
        assert_eq!(e["factory"]["status"], "estimated");
        assert_eq!(e["factory"]["resources"]["factory_tiles"], 11);
        assert_eq!(e["energy_offset"]["amplification"], e["lambda_two_body"]);
        assert!(e["energy_offset"]["total"].as_f64().unwrap().is_finite());
        assert!(
            e["energy_offset"]["convention"]
                .as_str()
                .unwrap()
                .starts_with("amplified-sf-df/1:")
        );
        assert_eq!(
            e["factory"]["resources"]["t_states"].as_u64().unwrap(),
            4 * e["toffolis"].as_u64().unwrap()
        );
    }
    let rendered = fs::read_to_string(&report).unwrap();
    assert!(rendered.contains("double-factorization energy budget"));
    assert!(rendered.contains("double-factorization magic-state factory scenario"));
    assert!(rendered.contains("double-factorization energy restoration"));
    assert!(rendered.contains("Overall encoding-energy uncertainty: **not estimated**"));
    let second = run();
    assert!(second.status.success(), "{second:?}");
    let cached: Value = serde_json::from_slice(&fs::read(&output).unwrap()).unwrap();
    assert_eq!(cached["run"]["cached"], true);
    assert_eq!(cached["resource"], result["resource"]);
    for file in [&request, &output, &report, &store] {
        fs::remove_file(file).unwrap();
    }
    fs::remove_dir(root).unwrap();
}
