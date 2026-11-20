//! Standalone automatic THC rank selection and audited JSON/TOML identity.
use qemicore::common::schema::result::CalcResult;
use std::{fs, process::Command};

#[test]
fn standalone_rank_search_json_toml_audit_and_unmet_allowance() {
    let root = std::env::temp_dir().join(format!("qemicore-thc-rank-cli-{}", std::process::id()));
    fs::create_dir(&root).unwrap();
    let input = root.join("request.json");
    let toml = root.join("request.toml");
    let output = root.join("result.json");
    let report = root.join("report.md");
    let store = root.join("cache.qdb");
    let mut request = serde_json::json!({"mol":{"geom":"H 0 0 0\nH 0 0 0.74"},"method":{"method":"RHF","basis":"STO-3G"},"engine":{"fock":"direct","cholesky_threshold":0.01,"stability":{"mode":"off"}},"task":{"prop":"resource","precision":0.001,"encoding":{"thc":{"rank":3,"objective":"integrals","replacement_target_ha":1e-8}}}});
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
    let search = first.resource.as_ref().unwrap().encodings[2]
        .thc_fit
        .as_ref()
        .unwrap()
        .rank_search
        .as_ref()
        .unwrap();
    assert!(search.met);
    assert_eq!(search.selected_rank, 3);
    assert_eq!(search.candidates.len(), 2);
    for threads in ["2", "8"] {
        let result = run(&input, threads);
        assert_eq!(result.resource, first.resource);
        assert_eq!(
            serde_json::to_value(result.cache_audit).unwrap()["outcome"],
            "matched"
        );
    }
    fs::write(&toml,"[mol]\ngeom = \"H 0 0 0\\nH 0 0 0.74\"\n[method]\nmethod = \"RHF\"\nbasis = \"STO-3G\"\n[engine]\nfock = \"direct\"\ncholesky_threshold = 0.01\n[engine.stability]\nmode = \"off\"\n[task]\nprop = \"resource\"\nprecision = 0.001\n[task.encoding.thc]\nrank = 3\nobjective = \"integrals\"\nreplacement_target_ha = 1e-8\n").unwrap();
    assert_eq!(run(&toml, "2").resource, first.resource);
    assert!(
        fs::read_to_string(&report)
            .unwrap()
            .contains("THC rank search")
    );
    request["task"]["encoding"]["thc"]["rank"] = serde_json::json!(2);
    request["task"]["encoding"]["thc"]["max_iterations"] = serde_json::json!(0);
    fs::write(&input, request.to_string()).unwrap();
    let unmet = run(&input, "2");
    assert!(
        !unmet.resource.as_ref().unwrap().encodings[2]
            .thc_fit
            .as_ref()
            .unwrap()
            .rank_search
            .as_ref()
            .unwrap()
            .met
    );
    assert!(
        unmet
            .warnings
            .iter()
            .any(|w| w.code == "THC_RANK_TARGET_NOT_REACHED")
    );
    assert!(fs::read_to_string(&report).unwrap().contains("**not met**"));
    for file in [&input, &toml, &output, &report, &store] {
        fs::remove_file(file).unwrap();
    }
    fs::remove_dir(root).unwrap();
}
