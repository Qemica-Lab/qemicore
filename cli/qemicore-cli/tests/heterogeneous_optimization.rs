//! Public optimized scenarios, standalone JSON/TOML and exact cache audits.
use qemicore::common::schema::{job::JobSpec, result::CalcResult};
use std::{fs, process::Command};

#[test]
fn optimized_factory_cli_is_standalone_worker_repeatable_and_audited() {
    let root = std::env::temp_dir().join(format!(
        "qemicore-heterogeneous-optimization-cli-{}",
        std::process::id()
    ));
    fs::create_dir(&root).unwrap();
    let input = root.join("request.json");
    let toml = root.join("request.toml");
    let output = root.join("result.json");
    let report = root.join("report.md");
    let store = root.join("cache.qdb");
    let mut value = serde_json::json!({"mol":{"geom":"H 0 0 0\nH 0 0 0.74"},"method":{"method":"RHF","basis":"STO-3G"},
        "engine":{"fock":"direct","cholesky_threshold":0.01,"stability":{"mode":"off"}},
        "task":{"prop":"resource","encoding":{"heterogeneous_optimization":{"factories":[1,3],"levels":[1,2],"distances":[3,5],"data_distances":[3,7],"objective":"expected_seconds","model":{"error_rate":0.0,"injection_error":0.0}}}}});
    let run = |path: &std::path::Path, workers: &str| {
        let done = Command::new(env!("CARGO_BIN_EXE_qemicore"))
            .current_dir(&root)
            .env_clear()
            .env("PATH", "")
            .env("RAYON_NUM_THREADS", workers)
            .args(["run", "--request"])
            .arg(path)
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
    for exhausted in [false, true] {
        if exhausted {
            value["task"]["encoding"]["heterogeneous_optimization"]["max_qubits"] =
                serde_json::json!(0);
        }
        let s = JobSpec::from_json(&value.to_string()).unwrap();
        fs::write(&input, s.to_json().unwrap()).unwrap();
        fs::write(&toml, s.to_toml().unwrap()).unwrap();
        let first = run(&input, "1");
        for workers in ["1", "2", "8"] {
            let next = run(&toml, workers);
            assert_eq!(
                serde_json::to_vec(&first.resource).unwrap(),
                serde_json::to_vec(&next.resource).unwrap()
            );
            // Verified reuse returns the fresh native result, not a cache hit.
            assert!(!next.run.cached);
            assert_eq!(
                serde_json::to_value(next.cache_audit).unwrap()["outcome"],
                "matched"
            );
        }
        let markdown = fs::read_to_string(&report).unwrap();
        assert!(markdown.contains("heterogeneous optimized factory scenario"));
        assert_eq!(
            markdown.contains("No feasible heterogeneous factory candidate"),
            exhausted
        );
    }
    for file in [&input, &toml, &output, &report, &store] {
        fs::remove_file(file).unwrap();
    }
    fs::remove_dir(root).unwrap();
}
