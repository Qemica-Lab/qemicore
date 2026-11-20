//! Standalone automatic diagnostics, quota identity and full native cache audit.
use super::*;

#[test]
fn standalone_automatic_diagnostics_preserve_ewald_across_quota_changes_and_cache_audit() {
    let root = std::env::temp_dir().join(format!(
        "qemicore-automatic-cli-{}-{}",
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
    let mut spec = qemicore::common::schema::job::JobSpec::from_toml(include_str!(
        "../../../../doc/examples/automatic-symmetry.toml"
    ))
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
        fs::write(&request, spec.to_toml().unwrap()).unwrap();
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
        check(&result, &plan, index);
        if let Some(old) = previous.replace(result["cell"].clone()) {
            assert_eq!(old, result["cell"]);
        }
        spec.cell
            .as_mut()
            .unwrap()
            .automatic_symmetry
            .as_mut()
            .unwrap()
            .workspace_bytes *= 2;
    }
    let text = fs::read_to_string(&report).unwrap();
    assert!(text.contains("Automatic symmetry diagnostics"));
    assert!(text.contains("ordered charges, energy, forces and stress are unchanged"));
    // Remove only artifacts inside this unique test-owned directory.
    for entry in fs::read_dir(&root).unwrap() {
        fs::remove_file(entry.unwrap().path()).unwrap();
    }
    fs::remove_dir(&root).unwrap();
}

fn check(result: &Value, plan: &Value, index: usize) {
    assert_eq!(result["status"], "warn");
    assert_eq!(result["run"]["id"], plan["run_id"]);
    assert_eq!(result["cell"]["ewald"]["charges_e"], json!([1., -1.]));
    assert_eq!(result["cell"]["sites"].as_array().unwrap().len(), 2);
    let automatic = &result["cell"]["automatic_symmetry"];
    assert_eq!(automatic["decision"]["status"], "selected");
    assert_eq!(
        automatic["source_crystal_hash"],
        result["cell"]["crystal_hash"]
    );
    assert_eq!(
        automatic["decision"]["witness"]["operation_basis"],
        "selected_supplied_primitive"
    );
    if index == 1 {
        assert_eq!(result["run"]["cached"], true);
    } else if index == 2 {
        assert_eq!(result["cache_audit"]["outcome"], "matched");
        assert_eq!(
            result["cache_audit"]["cached_digest"],
            result["cache_audit"]["recomputed_digest"]
        );
    }
}
