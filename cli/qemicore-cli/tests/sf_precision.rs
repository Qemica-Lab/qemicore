//! Standalone JSON/TOML SF/DF precision budgets and audited cache recomputation.
use qemicore::common::schema::result::CalcResult;
use std::{fs, process::Command};

#[test]
fn native_sf_coefficient_budget_round_trips_json_toml_and_audits_at_all_thread_counts() {
    let root =
        std::env::temp_dir().join(format!("qemicore-sf-precision-cli-{}", std::process::id()));
    fs::create_dir(&root).unwrap();
    let input = root.join("request.json");
    let toml = root.join("request.toml");
    let output = root.join("result.json");
    let report = root.join("report.md");
    let store = root.join("cache.qdb");
    let mut request = serde_json::json!({"mol":{"geom":"H 0 0 0\nH 0 0 0.74"},"method":{"method":"RHF","basis":"STO-3G"},"engine":{"fock":"direct","cholesky_threshold":0.01,"stability":{"mode":"off"}},"task":{"prop":"resource","precision":0.001,"encoding":{"coefficient_bits":1}}});
    fs::write(&input, request.to_string()).unwrap();
    let run = |request: &std::path::Path, threads: &str| {
        let done = Command::new(env!("CARGO_BIN_EXE_qemicore"))
            .current_dir(&root)
            .env_clear()
            .env("PATH", "")
            .env("RAYON_NUM_THREADS", threads)
            .args(["run", "--request"])
            .arg(request)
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
    let coefficient = &first.resource.as_ref().unwrap().encodings[0]
        .coefficient_precision
        .as_ref()
        .unwrap();
    assert_eq!(coefficient.coefficient_bits, 1);
    assert!(coefficient.bound > 0.0);
    let df = first.resource.as_ref().unwrap().encodings[1]
        .df_coefficient_precision
        .as_ref()
        .unwrap();
    assert_eq!(df.coefficient_bits, 1);
    assert_eq!(
        df.root_labels.len(),
        first.resource.as_ref().unwrap().encodings[1].rank + 1
    );
    assert!(df.bound > 0.0);
    for threads in ["2", "8"] {
        let next = run(&input, threads);
        assert_eq!(next.resource, first.resource);
        assert_eq!(
            serde_json::to_value(next.cache_audit).unwrap()["outcome"],
            "matched"
        );
    }
    fs::write(&toml,"[mol]\ngeom = \"H 0 0 0\\nH 0 0 0.74\"\n[method]\nmethod = \"RHF\"\nbasis = \"STO-3G\"\n[engine]\nfock = \"direct\"\ncholesky_threshold = 0.01\n[engine.stability]\nmode = \"off\"\n[task]\nprop = \"resource\"\nprecision = 0.001\n[task.encoding]\ncoefficient_bits = 1\n").unwrap();
    assert_eq!(run(&toml, "2").resource, first.resource);
    assert!(
        fs::read_to_string(&report)
            .unwrap()
            .contains("single-factorization coefficient precision")
    );
    assert!(
        fs::read_to_string(&report)
            .unwrap()
            .contains("double-factorization coefficient precision")
    );
    request["task"]["encoding"]["coefficient_bits"] = serde_json::json!(64);
    fs::write(&input, request.to_string()).unwrap();
    let fine = run(&input, "2");
    assert_eq!(fine.energy, first.energy);
    assert!(
        fine.resource.as_ref().unwrap().encodings[1]
            .df_coefficient_precision
            .as_ref()
            .unwrap()
            .bound
            < df.bound
    );
    assert!(
        fine.resource.as_ref().unwrap().encodings[0]
            .coefficient_precision
            .as_ref()
            .unwrap()
            .bound
            < coefficient.bound
    );
    for file in [&input, &toml, &output, &report, &store] {
        fs::remove_file(file).unwrap();
    }
    fs::remove_dir(root).unwrap();
}
