//! Full standalone isotope spectrum, with no external executable/data search.
use serde_json::Value;
use std::{fs, path::Path, process::Command};

#[test]
fn standalone_capabilities_preserve_verified_ir_and_raman_scopes() {
    let output = Command::new(env!("CARGO_BIN_EXE_qemicore"))
        .current_dir(std::env::temp_dir())
        .env_clear()
        .env("PATH", "")
        .args(["capabilities", "--json"])
        .output()
        .unwrap();
    assert!(output.status.success(), "{output:?}");
    let caps: Value = serde_json::from_slice(&output.stdout).unwrap();
    let spectrum = &caps["isotope_spectrum"];
    assert_eq!(spectrum["verification_in_progress"], false);
    assert_eq!(spectrum["external_resources_required"], false);
    assert_eq!(spectrum["raman"], false);
    assert_eq!(spectrum["mixture_thermochemistry"], false);
    assert_eq!(spectrum["full_fresh_cache_replay"], true);
    assert_eq!(
        spectrum["end_to_end_tested_references"],
        serde_json::json!(["RHF", "UHF", "ROHF", "RKS", "UKS"])
    );
    assert_eq!(spectrum["data_license"], "CC-BY-3.0; attribution required");
    let raman = &caps["isotope_raman"];
    assert_eq!(raman["request"], "engine.isotope_spectrum.raman");
    assert_eq!(raman["verification_in_progress"], false);
    assert_eq!(
        raman["end_to_end_tested_references"],
        serde_json::json!(["RHF", "UHF", "ROHF", "RKS", "UKS"])
    );
    assert_eq!(raman["external_resources_required"], false);
    assert_eq!(raman["analytic_nuclear_polarizability_derivative"], false);
    assert_eq!(raman["mixture_thermochemistry"], false);
    let thermo = &caps["isotope_thermochemistry"];
    assert_eq!(thermo["request"], "engine.isotope_spectrum.thermo");
    assert_eq!(thermo["result"], "freq_analytic.isotope_thermo");
    assert_eq!(thermo["verification_in_progress"], false);
    assert_eq!(thermo["external_resources_required"], false);
    assert_eq!(
        thermo["end_to_end_tested_references"],
        serde_json::json!(["RHF", "UHF", "ROHF", "RKS", "UKS"])
    );
    assert_eq!(
        thermo["standalone_worker_cache_audit_tested_references"],
        serde_json::json!(["RHF"])
    );
}

fn run(root: &Path, workers: &str, cached: bool, audit: bool) -> Value {
    let mut command = Command::new(env!("CARGO_BIN_EXE_qemicore"));
    command
        .current_dir(root)
        .env_clear()
        .env("PATH", "")
        .env("TMPDIR", root)
        .env("RAYON_NUM_THREADS", workers)
        .args(["run", "--request"])
        .arg(root.join("request.toml"))
        .arg("--output")
        .arg(root.join("result.json"))
        .arg("--report")
        .arg(root.join("report.md"));
    if cached {
        command.arg("--store").arg(root.join("cache.qdb"));
    }
    if audit {
        command.arg("--verify-cache");
    }
    let output = command.output().unwrap();
    assert!(output.status.success(), "{output:?}");
    let result: Value =
        serde_json::from_slice(&fs::read(root.join("result.json")).unwrap()).unwrap();
    assert_ne!(result["status"], "fail", "{result}");
    result
}

#[test]
fn standalone_complete_spectrum_is_thread_identical_cached_and_audited() {
    standalone(
        include_str!("../../../doc/examples/isotope-spectrum.toml"),
        false,
        false,
    );
}

#[test]
fn standalone_complete_raman_is_thread_identical_cached_and_audited() {
    standalone(
        include_str!("../../../doc/examples/isotope-raman.toml"),
        true,
        false,
    );
}

#[test]
fn standalone_complete_mixture_thermo_is_thread_identical_cached_and_audited() {
    standalone(
        include_str!("../../../doc/examples/isotope-thermo.toml"),
        false,
        true,
    );
}

fn standalone(request: &str, raman: bool, thermo: bool) {
    // Three tests share this helper and one process; the clock alone does not
    // separate their directories when they start in the same tick.
    let root = std::env::temp_dir().join(format!(
        "qemicore-isotope-ir-{raman}-{thermo}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir(&root).unwrap();
    fs::write(root.join("request.toml"), request).unwrap();
    let mut previous = None;
    for workers in ["1", "2", "8"] {
        let result = run(&root, workers, false, false);
        let spectrum = &result["freq_analytic"]["isotope_spectrum"];
        assert_eq!(spectrum["components"].as_array().unwrap().len(), 4);
        if thermo {
            let b = &result["freq_analytic"]["isotope_thermo"];
            assert_eq!(b["components"].as_array().unwrap().len(), 4);
            assert_eq!(b["species"].as_array().unwrap().len(), 3);
            assert_eq!(b["operations"].as_array().unwrap().len(), 2);
            assert_eq!(b["additional_scf_evaluations"], 0);
            assert!(b["correction"]["entropy_mixing"].as_f64().unwrap() > 0.);
        } else {
            assert!(result["freq_analytic"].get("isotope_thermo").is_none());
        }
        assert_eq!(spectrum["cartesian_responses"].as_array().unwrap().len(), 6);
        assert_eq!(spectrum["additional_scf_evaluations"], 0);
        if raman {
            let r = &result["freq_analytic"]["isotope_raman"];
            assert_eq!(r["components"].as_array().unwrap().len(), 4);
            assert_eq!(r["cartesian_responses"].as_array().unwrap().len(), 12);
            assert_eq!(r["additional_scf_evaluations"], 12);
            assert_eq!(r["response"], "static-rhf-cphf");
        } else {
            assert!(result["freq_analytic"].get("isotope_raman").is_none());
        }
        let scientific = (
            result["run"]["id"].clone(),
            result["energy"].clone(),
            result["freq_analytic"].clone(),
        );
        if let Some(old) = previous.replace(scientific.clone()) {
            assert_eq!(old, scientific);
        }
    }
    for iteration in 0..3 {
        let result = run(&root, "2", true, iteration == 2);
        assert_eq!(result["freq_analytic"], previous.as_ref().unwrap().2);
        assert_eq!(
            result["run"]["cached"].as_bool().unwrap_or(false),
            iteration == 1
        );
        if iteration == 2 {
            assert_eq!(result["cache_audit"]["outcome"], "matched");
        }
    }
    let report = fs::read_to_string(root.join("report.md")).unwrap();
    assert!(report.contains("Complete isotope-resolved harmonic IR"));
    assert!(report.contains("not mixture thermochemistry"));
    assert!(report.contains("CC-BY-3.0"));
    if raman {
        assert!(report.contains("Complete isotope-resolved harmonic Raman"));
        assert!(report.contains("12 additional displaced SCFs"));
    }
    if thermo {
        assert!(report.contains("Fixed-composition isotope mixture thermochemistry"));
        assert!(report.contains("species mixing entropy (once)"));
    }
    for entry in fs::read_dir(&root).unwrap() {
        fs::remove_file(entry.unwrap().path()).unwrap();
    }
    fs::remove_dir(root).unwrap();
}
