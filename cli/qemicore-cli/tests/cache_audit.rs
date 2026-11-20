//! Full native CLI audit with no subprocess tools on PATH.
use qemicore::{
    common::schema::{job::JobSpec, result::CalcResult},
    workflow::store::{CacheKey, ResultStore, SqliteStore},
};
use std::{fs, process::Command};

#[test]
fn native_cli_audits_across_threads_and_preserves_mismatched_store() {
    let root =
        std::env::temp_dir().join(format!("qemicore-cache-audit-cli-{}", std::process::id()));
    fs::create_dir(&root).unwrap();
    let request = root.join("request.json");
    let output = root.join("result.json");
    let report = root.join("report.md");
    let path = root.join("cache.qdb");
    let document = r#"{"mol":{"geom":"H 0 0 0\nH 0 0 0.74"},"method":{"method":"RHF","basis":"STO-3G"},"engine":{"stability":{"mode":"off"}}}"#;
    fs::write(&request, document).unwrap();
    let run = |threads: &str| {
        let done = Command::new(env!("CARGO_BIN_EXE_qemicore"))
            .current_dir(&root)
            .env_clear()
            .env("PATH", "")
            .env("RAYON_NUM_THREADS", threads)
            .args(["run", "--request"])
            .arg(&request)
            .arg("--output")
            .arg(&output)
            .arg("--report")
            .arg(&report)
            .arg("--store")
            .arg(&path)
            .arg("--verify-cache")
            .output()
            .unwrap();
        let result = CalcResult::from_json(&fs::read_to_string(&output).unwrap()).unwrap();
        (done, result)
    };
    let (done, first) = run("1");
    assert!(done.status.success(), "{done:?}");
    assert_eq!(
        serde_json::to_value(&first.cache_audit).unwrap()["outcome"],
        "not_reused"
    );
    for threads in ["2", "8"] {
        let (done, fresh) = run(threads);
        assert!(done.status.success(), "{done:?}");
        assert!(!fresh.run.cached);
        assert_eq!(fresh.energy.total.to_bits(), first.energy.total.to_bits());
        assert_eq!(
            serde_json::to_value(&fresh.cache_audit).unwrap()["outcome"],
            "matched"
        );
    }
    let key = CacheKey::of(&JobSpec::from_json(document).unwrap()).unwrap();
    let evidence = {
        let mut store = SqliteStore::open(&path).unwrap();
        let mut stale = store.lookup(&key).unwrap().unwrap();
        stale.energy.total = f64::from_bits(stale.energy.total.to_bits() + 1);
        store.record(&key, &stale, None).unwrap();
        store.lookup(&key).unwrap().unwrap().to_json().unwrap()
    };
    let (done, fresh) = run("1");
    assert_eq!(done.status.code(), Some(20), "{done:?}");
    assert_eq!(fresh.error.as_ref().unwrap().code(), "NUMERIC");
    assert_eq!(fresh.energy.total.to_bits(), first.energy.total.to_bits());
    assert_eq!(
        fresh.cache_audit.as_ref().unwrap().differing_fields,
        ["/energy"]
    );
    assert!(
        fs::read_to_string(&report)
            .unwrap()
            .contains("stored entry left intact")
    );
    {
        let store = SqliteStore::open(&path).unwrap();
        assert_eq!(
            store.lookup(&key).unwrap().unwrap().to_json().unwrap(),
            evidence
        );
    }
    for file in [&request, &output, &report, &path] {
        fs::remove_file(file).unwrap();
    }
    fs::remove_dir(root).unwrap();
}
