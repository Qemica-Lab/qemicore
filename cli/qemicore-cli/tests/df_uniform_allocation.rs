//! Standalone preparation-aware DF jobs use no executable or data lookup.
use qemicore::common::schema::{job::JobSpec, result::CalcResult};
use std::{fs, process::Command};

#[test]
fn standalone_df_preparation_search_round_trips_and_audits_thread_histories() {
    let root = std::env::temp_dir().join(format!("qemicore-df-uniform-cli-{}", std::process::id()));
    fs::create_dir(&root).unwrap();
    let input = root.join("request.json");
    let toml = root.join("request.toml");
    let output = root.join("result.json");
    let report = root.join("report.md");
    let store = root.join("cache.qdb");
    let value = serde_json::json!({"mol":{"geom":"H 0 0 0\nH 0 0 0.74"},"method":{"method":"RHF","basis":"STO-3G"},
        "engine":{"fock":"direct","cholesky_threshold":0.01,"stability":{"mode":"off"}},
        "task":{"prop":"resource","encoding":{"df_allocation":{"algorithm_target_ha":1.0,"thresholds_ha":[0.0,0.01,1_000_000.0],
            "min_bits":8,"max_bits":9,"min_rotation_bits":8,"max_rotation_bits":9,
            "uniform_preparation":{"min_root_bits":6,"max_root_bits":7,"min_conditional_bits":6,"max_conditional_bits":7}}}}});
    let spec = JobSpec::from_json(&value.to_string()).unwrap();
    fs::write(&input, value.to_string()).unwrap();
    fs::write(&toml, spec.to_toml().unwrap()).unwrap();
    let run = |input: &std::path::Path, threads: &str| {
        let done = Command::new(env!("CARGO_BIN_EXE_qemicore"))
            .current_dir(&root)
            .env_clear()
            .env("PATH", "")
            .env("RAYON_NUM_THREADS", threads)
            .args(["run", "--request"])
            .arg(input)
            .arg("--output")
            .arg(&output)
            .arg("--report")
            .arg(&report)
            .arg("--store")
            .arg(&store)
            .arg("--verify-cache")
            .output()
            .unwrap();
        assert!(done.status.success(), "{done:?}");
        CalcResult::from_json(&fs::read_to_string(&output).unwrap()).unwrap()
    };
    let first = run(&input, "1");
    let r = first.resource.as_ref().unwrap();
    let a = r.df_allocation.as_ref().unwrap();
    assert_eq!(a.candidates.len(), 48);
    let c = &a.candidates[a.selected.expect("selected preparation family")];
    let df = r
        .encodings
        .iter()
        .find(|r| r.encoding == "double-factorization")
        .unwrap();
    assert_eq!(
        df.uniform_preparation.as_ref().unwrap().bound.to_bits(),
        c.uniform_preparation.unwrap().bound.unwrap().to_bits()
    );
    assert!(c.non_qpe_bound.unwrap() + c.qpe_precision.unwrap() <= a.target);
    for (path, threads) in [(&input, "2"), (&toml, "8")] {
        let next = run(path, threads);
        assert_eq!(next.run.id, first.run.id);
        assert_eq!(next.resource, first.resource);
        assert_eq!(
            serde_json::to_value(next.cache_audit).unwrap()["outcome"],
            "matched"
        );
    }
    assert!(
        fs::read_to_string(&report)
            .unwrap()
            .contains("Preparation-width search")
    );
    for path in [&input, &toml, &output, &report, &store] {
        fs::remove_file(path).unwrap();
    }
    fs::remove_dir(root).unwrap();
}
