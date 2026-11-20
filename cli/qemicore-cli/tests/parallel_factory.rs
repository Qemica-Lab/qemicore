//! Standalone JSON/TOML scenarios and native cache audits at 1/2/8 threads.
use qemicore::common::schema::{job::JobSpec, result::CalcResult};
use std::{fs, process::Command};

#[test]
fn parallel_factory_jobs_are_standalone_reproducible_and_audited() {
    let root = std::env::temp_dir().join(format!(
        "qemicore-parallel-factory-cli-{}",
        std::process::id()
    ));
    fs::create_dir(&root).unwrap();
    let input = root.join("request.json");
    let toml = root.join("request.toml");
    let output = root.join("result.json");
    let report = root.join("report.md");
    let store = root.join("cache.qdb");
    let mut value = serde_json::json!({"mol":{"geom":"H 0 0 0\nH 0 0 0.74"},
        "method":{"method":"RHF","basis":"STO-3G"},
        "engine":{"fock":"direct","cholesky_threshold":0.01,"stability":{"mode":"off"}},
        "task":{"prop":"resource","precision":0.001,"encoding":{"parallel_factory":{"factories":3}}}});
    let run = |path: &std::path::Path, threads: &str| {
        let done = Command::new(env!("CARGO_BIN_EXE_qemicore"))
            .current_dir(&root)
            .env_clear()
            .env("PATH", "")
            .env("RAYON_NUM_THREADS", threads)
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
    for feasible in [true, false] {
        value["task"]["encoding"]["parallel_factory"]["error_rate"] =
            serde_json::json!(if feasible { 0.001 } else { 0.01 });
        let spec = JobSpec::from_json(&value.to_string()).unwrap();
        fs::write(&input, spec.to_json().unwrap()).unwrap();
        fs::write(&toml, spec.to_toml().unwrap()).unwrap();
        let first = run(&input, "1");
        let resource = serde_json::to_value(first.resource.as_ref().unwrap()).unwrap();
        for row in resource["encodings"].as_array().unwrap() {
            let info = &row["parallel_factory"];
            assert_eq!(info["controls"]["factories"], 3);
            assert_eq!(
                info["estimate"]["status"],
                if feasible { "estimated" } else { "unavailable" }
            );
            assert_eq!(info["estimate"].get("resources").is_some(), feasible);
            assert!(row.get("factory").is_some());
        }
        for (path, threads) in [(&toml, "2"), (&input, "8")] {
            let next = run(path, threads);
            assert_eq!(next.run.id, first.run.id);
            assert_eq!(
                serde_json::to_vec(&next.resource).unwrap(),
                serde_json::to_vec(&first.resource).unwrap()
            );
            assert_eq!(
                serde_json::to_value(next.cache_audit).unwrap()["outcome"],
                "matched"
            );
        }
        let markdown = fs::read_to_string(&report).unwrap();
        assert!(markdown.contains("parallel magic-state factory scenario"));
        assert_eq!(
            markdown.contains("Parallel factory scenario unavailable"),
            !feasible
        );
    }
    for file in [&input, &toml, &output, &report, &store] {
        fs::remove_file(file).unwrap();
    }
    fs::remove_dir(root).unwrap();
}
