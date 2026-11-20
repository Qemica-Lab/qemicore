//! No-environment CLI cross sections, ordinary cache reuse and native audit.
use serde_json::Value;
use std::{fs, process::Command};

#[test]
fn standalone_cross_sections_match_across_threads_cache_and_full_native_audit() {
    let root = std::env::temp_dir().join(format!(
        "qemicore-raman-intensity-cli-{}-{}",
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
        include_str!("../../../doc/examples/raman-intensity.toml"),
    )
    .unwrap();
    let command = |threads: &str| {
        let mut command = Command::new(env!("CARGO_BIN_EXE_qemicore"));
        command
            .current_dir(&root)
            .env_clear()
            .env("PATH", "")
            .env("TMPDIR", &root)
            .env("RAYON_NUM_THREADS", threads);
        command
    };
    let mut previous = None;
    let mut identity = None;
    for (index, threads) in ["1", "2", "8"].into_iter().enumerate() {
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
        let mut run = command(threads);
        run.args(["run", "--request"])
            .arg(&request)
            .arg("--output")
            .arg(&output)
            .arg("--report")
            .arg(&report)
            .arg("--store")
            .arg(&store);
        if index == 2 {
            run.arg("--verify-cache");
        }
        let completed = run.output().unwrap();
        assert!(completed.status.success(), "{completed:?}");
        let result: Value = serde_json::from_slice(&fs::read(&output).unwrap()).unwrap();
        assert_ne!(result["status"], "fail");
        assert_eq!(result["run"]["id"], plan["run_id"]);
        assert_eq!(
            result["freq"]["raman"]["intensity"]["method"],
            "native-harmonic-raman-cross-section/1"
        );
        assert!(
            result["freq"]["raman"]["intensity"]["lines"][0]["stokes"]["photon_m2_sr"]
                .as_f64()
                .unwrap()
                > 0.
        );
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
        if let Some(old) = previous.replace(result["freq"].clone()) {
            assert_eq!(old, result["freq"]);
        }
    }
    let text = fs::read_to_string(&report).unwrap();
    assert!(text.contains("Harmonic Raman cross sections"));
    assert!(text.contains("photon cross section / m^2 sr^-1"));
    assert!(text.contains("not measured counts"));
    // Only this unique test-owned directory's generated files are removed.
    for entry in fs::read_dir(&root).unwrap() {
        fs::remove_file(entry.unwrap().path()).unwrap();
    }
    fs::remove_dir(&root).unwrap();
}
