//! Empty-PATH JSON/TOML joint SF allocation and audited cache replay.
use qemicore::common::schema::result::CalcResult;
use std::{fs, process::Command};

#[test]
fn standalone_joint_allocation_and_unmet_reference_round_trip_and_audit() {
    let root = std::env::temp_dir().join(format!("qemicore-allocation-cli-{}", std::process::id()));
    fs::create_dir(&root).unwrap();
    let input = root.join("request.json");
    let toml = root.join("request.toml");
    let output = root.join("result.json");
    let report = root.join("report.md");
    let store = root.join("cache.qdb");
    let mut request = serde_json::json!({"mol":{"geom":"H 0 0 0\nH 0 0 0.74"},"method":{"method":"RHF","basis":"STO-3G"},"engine":{"fock":"direct","cholesky_threshold":0.01,"stability":{"mode":"off"}},"task":{"prop":"resource","precision":0.001,"encoding":{"sf_allocation":{"algorithm_target_ha":100.0,"max_bits":6}}}});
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
    let sf = &first.resource.as_ref().unwrap().encodings[0];
    let allocation = sf.allocation.as_ref().unwrap();
    let choice = &allocation.candidates[allocation.selected.unwrap()];
    assert_eq!(sf.rank, choice.rank);
    assert_eq!(sf.steps, choice.counts.unwrap().steps);
    assert_ne!(choice.qpe_precision.unwrap().to_bits(), 0.001_f64.to_bits());
    for threads in ["2", "8"] {
        let next = run(&input, threads);
        assert_eq!(next.resource, first.resource);
        // Verified hits return the independently recomputed result, not a
        // cached payload. The matched audit records that the cache was reused
        // for comparison; ordinary warm-hit behavior is tested in the workflow.
        assert!(!next.run.cached);
        assert_eq!(
            serde_json::to_value(next.cache_audit).unwrap()["outcome"],
            "matched"
        );
    }
    fs::write(&toml, "[mol]\ngeom = \"H 0 0 0\\nH 0 0 0.74\"\n[method]\nmethod = \"RHF\"\nbasis = \"STO-3G\"\n[engine]\nfock = \"direct\"\ncholesky_threshold = 0.01\n[engine.stability]\nmode = \"off\"\n[task]\nprop = \"resource\"\nprecision = 0.001\n[task.encoding.sf_allocation]\nalgorithm_target_ha = 100.0\nmax_bits = 6\n").unwrap();
    let from_toml = run(&toml, "2");
    assert_eq!(from_toml.run.id, first.run.id);
    assert_eq!(from_toml.resource, first.resource);
    assert!(
        fs::read_to_string(&report)
            .unwrap()
            .contains("SF joint algorithmic allocation")
    );
    request["task"]["encoding"]["sf_allocation"] =
        serde_json::json!({"algorithm_target_ha":1e-15,"max_bits":1});
    fs::write(&input, request.to_string()).unwrap();
    let unmet = run(&input, "2");
    assert_eq!(unmet.energy, first.energy);
    assert!(
        unmet.resource.as_ref().unwrap().encodings[0]
            .allocation
            .as_ref()
            .unwrap()
            .selected
            .is_none()
    );
    assert!(
        unmet
            .warnings
            .iter()
            .any(|w| w.code == "SF_ALLOCATION_UNMET")
    );
    let audited = run(&input, "8");
    assert_eq!(audited.resource, unmet.resource);
    assert!(!audited.run.cached);
    assert_eq!(
        serde_json::to_value(audited.cache_audit).unwrap()["outcome"],
        "matched"
    );
    for file in [&input, &toml, &output, &report, &store] {
        fs::remove_file(file).unwrap();
    }
    fs::remove_dir(root).unwrap();
}
