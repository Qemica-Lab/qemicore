//! Standalone native DF allocation through JSON/TOML and audited 1/2/8 threads.
use qemicore::common::schema::result::CalcResult;
use std::{fs, process::Command};

#[test]
fn standalone_df_allocation_and_failed_search_round_trip_and_audit() {
    let root =
        std::env::temp_dir().join(format!("qemicore-df-allocation-cli-{}", std::process::id()));
    fs::create_dir(&root).unwrap();
    let input = root.join("request.json");
    let toml = root.join("request.toml");
    let output = root.join("result.json");
    let report = root.join("report.md");
    let store = root.join("cache.qdb");
    let mut value = serde_json::json!({"mol":{"geom":"H 0 0 0\nH 0 0 0.74"},"method":{"method":"RHF","basis":"STO-3G"},"engine":{"fock":"direct","cholesky_threshold":0.01,"stability":{"mode":"off"}},"task":{"prop":"resource","precision":0.001,"encoding":{"df_allocation":{"algorithm_target_ha":100.0,"thresholds_ha":[0.0,0.01,1_000_000.0],"max_bits":6}}}});
    fs::write(&input, value.to_string()).unwrap();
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
    let resource = first.resource.as_ref().unwrap();
    let info = resource.df_allocation.as_ref().unwrap();
    let selected = &info.candidates[info.selected.unwrap()];
    let df = resource
        .encodings
        .iter()
        .find(|e| e.encoding == "double-factorization")
        .unwrap();
    assert_eq!(df.rank, selected.rank);
    assert_eq!(df.coefficient_bits, Some(selected.coefficient_bits));
    assert_eq!(df.toffolis, selected.counts.unwrap().toffolis);
    assert_eq!(resource.precision.to_bits(), 0.001_f64.to_bits());
    for threads in ["2", "8"] {
        let next = run(&input, threads);
        assert_eq!(next.resource, first.resource);
        assert!(!next.run.cached);
        assert_eq!(
            serde_json::to_value(next.cache_audit).unwrap()["outcome"],
            "matched"
        );
    }
    fs::write(&toml,"[mol]\ngeom = \"H 0 0 0\\nH 0 0 0.74\"\n[method]\nmethod = \"RHF\"\nbasis = \"STO-3G\"\n[engine]\nfock = \"direct\"\ncholesky_threshold = 0.01\n[engine.stability]\nmode = \"off\"\n[task]\nprop = \"resource\"\nprecision = 0.001\n[task.encoding.df_allocation]\nalgorithm_target_ha = 100.0\nthresholds_ha = [0.0,0.01,1000000.0]\nmax_bits = 6\n").unwrap();
    let from_toml = run(&toml, "2");
    assert_eq!(from_toml.run.id, first.run.id);
    assert_eq!(from_toml.resource, first.resource);
    assert!(
        fs::read_to_string(&report)
            .unwrap()
            .contains("DF joint algorithmic allocation")
    );
    value["task"]["encoding"]["df_allocation"]["algorithm_target_ha"] = serde_json::json!(1e-300);
    fs::write(&input, value.to_string()).unwrap();
    let failed = run(&input, "2");
    assert_eq!(failed.energy, first.energy);
    assert!(
        failed
            .resource
            .as_ref()
            .unwrap()
            .df_allocation
            .as_ref()
            .unwrap()
            .selected
            .is_none()
    );
    assert!(
        failed
            .warnings
            .iter()
            .any(|w| w.code == "DF_ALLOCATION_UNMET")
    );
    let audited = run(&input, "8");
    assert_eq!(audited.resource, failed.resource);
    assert_eq!(
        serde_json::to_value(audited.cache_audit).unwrap()["outcome"],
        "matched"
    );
    for file in [&input, &toml, &output, &report, &store] {
        fs::remove_file(file).unwrap();
    }
    fs::remove_dir(root).unwrap();
}
