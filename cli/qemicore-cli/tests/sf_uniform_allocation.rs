//! Standalone SF preparation-aware allocation with JSON/TOML and audited threads.
use qemicore::common::schema::result::CalcResult;
use std::{fs, process::Command};

#[test]
fn standalone_sf_uniform_search_round_trips_and_audits_without_external_executables() {
    let root = std::env::temp_dir().join(format!("qemicore-sf-uniform-cli-{}", std::process::id()));
    fs::create_dir(&root).unwrap();
    let input = root.join("request.json");
    let toml = root.join("request.toml");
    let output = root.join("result.json");
    let report = root.join("report.md");
    let store = root.join("cache.qdb");
    let value = serde_json::json!({"mol":{"geom":"H 0 0 0\nH 0 0 0.74"},"method":{"method":"RHF","basis":"STO-3G"},
        "engine":{"fock":"direct","cholesky_threshold":0.01,"stability":{"mode":"off"}},
        "task":{"prop":"resource","precision":0.001,"encoding":{"sf_allocation":{"algorithm_target_ha":1.0,"min_bits":8,"max_bits":10,
            "uniform_preparation":{"min_root_bits":6,"max_root_bits":8,"min_conditional_bits":6,"max_conditional_bits":8}}}}});
    fs::write(&input, value.to_string()).unwrap();
    fs::write(&toml, "[mol]\ngeom = \"H 0 0 0\\nH 0 0 0.74\"\n[method]\nmethod = \"RHF\"\nbasis = \"STO-3G\"\n[engine]\nfock = \"direct\"\ncholesky_threshold = 0.01\n[engine.stability]\nmode = \"off\"\n[task]\nprop = \"resource\"\nprecision = 0.001\n[task.encoding.sf_allocation]\nalgorithm_target_ha = 1.0\nmin_bits = 8\nmax_bits = 10\n[task.encoding.sf_allocation.uniform_preparation]\nmin_root_bits = 6\nmax_root_bits = 8\nmin_conditional_bits = 6\nmax_conditional_bits = 8\n").unwrap();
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
    let sf = &first.resource.as_ref().unwrap().encodings[0];
    let allocation = sf.allocation.as_ref().unwrap();
    let candidate = &allocation.candidates[allocation
        .selected
        .expect("selected native preparation family")];
    let preparation = candidate.uniform_preparation.unwrap();
    assert_eq!(
        sf.uniform_preparation.as_ref().unwrap().bound.to_bits(),
        preparation.bound.to_bits()
    );
    assert!(candidate.non_qpe_bound + candidate.qpe_precision.unwrap() <= allocation.target);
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
            .contains("Selected preparation bits")
    );
    for path in [&input, &toml, &output, &report, &store] {
        fs::remove_file(path).unwrap();
    }
    fs::remove_dir(root).unwrap();
}
