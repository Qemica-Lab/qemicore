//! Native convergence requests and audited JSON/TOML replay with empty PATH.
use qemicore::common::schema::{job::JobSpec, result::CalcResult};
use std::{fs, process::Command};

fn plan(
    binary: &std::ffi::OsStr,
    root: &std::path::Path,
    input: &std::path::Path,
) -> serde_json::Value {
    let planned = Command::new(binary)
        .current_dir(root)
        .env_clear()
        .env("PATH", "")
        .env("TMPDIR", root)
        .args(["plan", "--request"])
        .arg(input)
        .output()
        .unwrap();
    assert!(planned.status.success(), "{planned:?}");
    serde_json::from_slice(&planned.stdout).unwrap()
}

#[test]
fn independent_convergence_is_standalone_and_audited_across_threads() {
    let root = std::env::temp_dir().join(format!(
        "qemicore-bader-convergence-cli-{}",
        std::process::id()
    ));
    fs::create_dir(&root).unwrap();
    let input = root.join("request.json");
    let toml = root.join("request.toml");
    let output = root.join("result.json");
    let report = root.join("report.md");
    let store = root.join("cache.qdb");
    let binary = std::env::var_os("QEMICORE_TEST_CLI")
        .unwrap_or_else(|| env!("CARGO_BIN_EXE_qemicore").into());
    let mut value = serde_json::json!({"mol":{"geom":"He 0 0 0"},"method":{"method":"RHF","basis":"STO-3G"},
        "engine":{"fock":"direct","stability":{"mode":"off"}},"task":{"charges":"bader",
        "bader":{"spacing":0.6,"padding":2.4,"association_radius":0.6},
        "bader_convergence":{"population_tolerance":0.5,"count_tolerance":0.5,
            "expansion_cells":2,"max_rounds":1,"consecutive_rounds":1}}});
    let run = |path: &std::path::Path, threads: &str| {
        let output_process = Command::new(&binary)
            .current_dir(&root)
            .env_clear()
            .env("PATH", "")
            .env("RAYON_NUM_THREADS", threads)
            .env("TMPDIR", &root)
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
        assert!(output_process.status.success(), "{output_process:?}");
        CalcResult::from_json(&fs::read_to_string(&output).unwrap()).unwrap()
    };
    for tolerance in [0.5, 1e-30, 0.] {
        value["task"]["bader_convergence"]["count_tolerance"] = serde_json::json!(tolerance);
        if tolerance == 0. {
            value["task"]
                .as_object_mut()
                .unwrap()
                .remove("bader_convergence");
        }
        let spec = JobSpec::from_json(&value.to_string()).unwrap();
        fs::write(&input, spec.to_json().unwrap()).unwrap();
        fs::write(&toml, spec.to_toml().unwrap()).unwrap();
        let plan = plan(&binary, &root, &input);
        let first = run(&input, "1");
        assert_eq!(plan["run_id"], first.run.id);
        let info = serde_json::to_value(&first).unwrap()["props"]["bader"]["convergence"].clone();
        assert_eq!(
            info["stop"]["status"],
            if tolerance == 0. {
                serde_json::Value::Null
            } else if tolerance > 0.1 {
                serde_json::json!("converged")
            } else {
                serde_json::json!("round_limit")
            }
        );
        for (path, threads) in [(&toml, "2"), (&input, "8")] {
            let replay = run(path, threads);
            assert_eq!(replay.run.id, first.run.id);
            assert_eq!(replay.props, first.props);
            assert_eq!(
                serde_json::to_value(replay.cache_audit).unwrap()["outcome"],
                if tolerance == 0. || tolerance > 0.1 {
                    "matched"
                } else {
                    "not_reused"
                }
            );
        }
        let markdown = fs::read_to_string(&report).unwrap();
        assert_eq!(
            markdown.contains("Independent Bader grid/box convergence"),
            tolerance != 0.
        );
        assert!(markdown.contains("Bader attraction-basin populations"));
        assert_eq!(
            markdown.contains("not converged: round limit"),
            tolerance != 0. && tolerance < 0.1
        );
    }
    for path in [&input, &toml, &output, &report, &store] {
        fs::remove_file(path).unwrap();
    }
    fs::remove_dir(root).unwrap();
}
