//! Standalone native V3000 import through real JSON/TOML CLI requests.
use super::*;
use qemicore_common::schema::{job::JobSpec, result::RespResult};
use std::path::Path;

#[test]
fn native_v3000_example_keeps_json_toml_thread_cache_and_audit_results() {
    let root = std::env::temp_dir().join(format!(
        "qemicore-v3000-cli-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir(&root).unwrap();
    let example = include_str!("../../../../doc/examples/resp-import-v3000.toml");
    let spec = JobSpec::from_toml(example).unwrap();
    fs::write(root.join("request.toml"), example).unwrap();
    fs::write(root.join("request.json"), spec.to_json().unwrap()).unwrap();
    let first = run(&root, "request.toml", "1", false, false);
    let other = run(&root, "request.json", "3", true, false);
    assert_eq!(first["props"], other["props"]);
    assert_eq!(first["energy"], other["energy"]);
    let fit = &first["props"]["resp"];
    assert_eq!(fit["status"], "computed");
    assert_eq!(fit["method"], "topological-two-stage-resp/1");
    // False is omitted by the result schema, then restored by deserialization.
    assert!(fit.get("stage_two_skipped").is_none());
    let RespResult::Computed { data } = serde_json::from_value(fit.clone()).unwrap() else {
        panic!("missing computed V3000 fit")
    };
    assert!(!data.stage_two_skipped);
    assert!(data.stage_two.conditioning.is_some());
    assert_eq!(
        fit["topology"]["input"]["isotopes"],
        json!([0, 0, 0, 0, 0, 2])
    );
    let hit = run(&root, "request.toml", "2", true, false);
    assert_eq!(hit["run"]["cached"], true);
    assert_eq!(hit["props"], first["props"]);
    let audit = run(&root, "request.json", "2", true, true);
    assert_eq!(audit["cache_audit"]["outcome"], "matched");
    assert_eq!(
        audit["cache_audit"]["cached_digest"],
        audit["cache_audit"]["recomputed_digest"]
    );
    assert_eq!(audit["props"], first["props"]);
    assert!(
        fs::read_to_string(root.join("report.md"))
            .unwrap()
            .contains("Stage-two charges are final")
    );
    let completed = command(&root, "1")
        .args(["capabilities", "--json"])
        .output()
        .unwrap();
    assert!(completed.status.success(), "{completed:?}");
    let capabilities: Value = serde_json::from_slice(&completed.stdout).unwrap();
    let import = &capabilities["resp"]["topology_import"];
    assert_eq!(import["molfile_versions"], json!(["V2000", "V3000"]));
    assert_eq!(import["v3000"]["external_resources_required"], false);
    assert_eq!(import["v3000"]["maximum_atoms"], 256);
    assert_eq!(import["v3000"]["verification_in_progress"], false);
    for entry in fs::read_dir(&root).unwrap() {
        fs::remove_file(entry.unwrap().path()).unwrap();
    }
    fs::remove_dir(root).unwrap();
}

fn command(root: &Path, threads: &str) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_qemicore"));
    command
        .current_dir(root)
        .env_clear()
        .env("PATH", "")
        .env("RAYON_NUM_THREADS", threads);
    command
}

fn run(root: &Path, request: &str, threads: &str, cache: bool, audit: bool) -> Value {
    let mut command = command(root, threads);
    command
        .args(["run", "--request"])
        .arg(root.join(request))
        .arg("--output")
        .arg(root.join("result.json"))
        .arg("--report")
        .arg(root.join("report.md"));
    if cache {
        command.arg("--store").arg(root.join("cache.qdb"));
    }
    if audit {
        command.arg("--verify-cache");
    }
    let completed = command.output().unwrap();
    assert!(completed.status.success(), "{completed:?}");
    serde_json::from_slice(&fs::read(root.join("result.json")).unwrap()).unwrap()
}
