//! Standalone rotation-aware allocation, selected/unmet JSON/TOML and audits.
use qemicore::common::schema::{job::JobSpec, result::CalcResult};
use std::{fs, process::Command};

#[test]
fn standalone_joint_rotation_search_round_trips_and_audits_without_external_executables() {
    let root = std::env::temp_dir().join(format!(
        "qemicore-joint-rotation-cli-{}",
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
        "task":{"prop":"resource","precision":0.001,"encoding":{"rotation_bits":12,"df_allocation":{"algorithm_target_ha":100.0,
            "thresholds_ha":[0.0,0.01,1_000_000.0],"max_bits":6,"min_rotation_bits":3,"max_rotation_bits":5}}}});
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
    for target in [100.0, 1e-300] {
        value["task"]["encoding"]["df_allocation"]["algorithm_target_ha"] =
            serde_json::json!(target);
        let spec = JobSpec::from_json(&value.to_string()).unwrap();
        fs::write(&input, spec.to_json().unwrap()).unwrap();
        fs::write(&toml, spec.to_toml().unwrap()).unwrap();
        let first = run(&input, "1");
        let r = first.resource.as_ref().unwrap();
        assert_eq!(
            r.df_allocation.as_ref().unwrap().selected.is_some(),
            target > 1.0
        );
        let angle = r.encodings[1]
            .df_rotation_precision
            .as_ref()
            .unwrap()
            .rotation_bits;
        assert!(if target > 1.0 {
            (3..=5).contains(&angle)
        } else {
            angle == 12
        });
        for (path, threads) in [(&input, "2"), (&toml, "8")] {
            let replay = run(path, threads);
            assert_eq!(replay.run.id, first.run.id);
            assert_eq!(replay.resource, first.resource);
            assert_eq!(
                serde_json::to_value(replay.cache_audit).unwrap()["outcome"],
                "matched"
            );
        }
        assert!(
            fs::read_to_string(&report)
                .unwrap()
                .contains("rotation-width search")
        );
    }
    for file in [&input, &toml, &output, &report, &store] {
        fs::remove_file(file).unwrap();
    }
    fs::remove_dir(root).unwrap();
}
