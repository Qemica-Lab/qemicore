//! Standalone isotope jobs retain attribution, identity and cache/audit behavior.
use serde_json::Value;
use std::{fs, path::Path, process::Command};

#[test]
fn standalone_capabilities_report_verified_bounded_isotope_support() {
    let completed = Command::new(env!("CARGO_BIN_EXE_qemicore"))
        .current_dir(std::env::temp_dir())
        .env_clear()
        .env("PATH", "")
        .args(["capabilities", "--json"])
        .output()
        .unwrap();
    assert!(completed.status.success(), "{completed:?}");
    let document: Value = serde_json::from_slice(&completed.stdout).unwrap();
    let isotope = &document["named_isotopes"];
    assert_eq!(isotope["verification_in_progress"], false);
    assert_eq!(isotope["external_resources_required"], false);
    assert_eq!(isotope["dataset"], "ame2020-h-ar/1");
    assert_eq!(isotope["entries"], 40);
    assert_eq!(isotope["license"], "CC-BY-3.0");
    assert_eq!(isotope["natural_abundances"], false);
    assert_eq!(isotope["uncertainty_propagation"], false);
    assert_eq!(isotope["requires"], "task.prop = frequencies");
}

#[test]
fn standalone_named_masses_are_thread_identical_cached_and_auditable() {
    let root = std::env::temp_dir().join(format!(
        "qemicore-isotopes-cli-{}-{}",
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
        include_str!("../../../doc/examples/named-isotopes.toml"),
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
        // Each thread count computes a fresh result; cached repeats alone would
        // not test numerical thread independence.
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
        assert_eq!(result["thermo"]["isotopes"]["atoms"][0]["label"], "H-2");
        assert_eq!(result["thermo"]["isotopes"]["license"], "CC-BY-3.0");
        let numerical = (
            result["energy"].clone(),
            result["freq_analytic"].clone(),
            result["thermo"].clone(),
        );
        if let Some(old) = previous.replace(numerical.clone()) {
            assert_eq!(old, numerical);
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
    assert_attributed_report(&report);
    // Remove only this uniquely created test directory's generated files.
    for entry in fs::read_dir(&root).unwrap() {
        fs::remove_file(entry.unwrap().path()).unwrap();
    }
    fs::remove_dir(&root).unwrap();
}

fn assert_attributed_report(report: &Path) {
    let text = fs::read_to_string(report).unwrap();
    for required in [
        "Named-isotope masses",
        "Meng Wang",
        "CC-BY-3.0",
        "not propagated",
        "030003-2",
    ] {
        assert!(text.contains(required));
    }
}
