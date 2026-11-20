//! Native multi-root profiles through the standalone binary with empty PATH.
use qemicore::common::schema::result::CalcResult;
use std::{fs, process::Command};

#[test]
fn standalone_json_toml_and_audited_thread_counts_agree() {
    let root = std::env::temp_dir().join(format!(
        "qemicore-spectral-roots-cli-{}",
        std::process::id()
    ));
    fs::create_dir(&root).unwrap();
    let request = root.join("request.json");
    let output = root.join("result.json");
    let report = root.join("report.md");
    let store = root.join("cache.qdb");
    fs::write(&request,r#"{"mol":{"geom":"H 0 0 0\nH 0 0 0.74"},"method":{"method":"RHF","basis":"STO-3G"},"engine":{"fock":"direct","cholesky_threshold":1e-12,"stability":{"mode":"off"}},"task":{"prop":"resource","spectral":{"roots":3,"max_subspace":4}}}"#).unwrap();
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
    let first = run(&request, "1");
    assert_eq!(
        first
            .resource
            .as_ref()
            .unwrap()
            .spectral
            .as_ref()
            .unwrap()
            .roots
            .as_ref()
            .unwrap()
            .states
            .len(),
        3
    );
    for threads in ["2", "8"] {
        let next = run(&request, threads);
        assert_eq!(next.resource, first.resource);
        assert_eq!(
            serde_json::to_value(next.cache_audit).unwrap()["outcome"],
            "matched"
        );
    }
    let toml = root.join("request.toml");
    fs::write(&toml,"[mol]\ngeom = \"H 0 0 0\\nH 0 0 0.74\"\n[method]\nmethod = \"RHF\"\nbasis = \"STO-3G\"\n[engine]\nfock = \"direct\"\ncholesky_threshold = 1e-12\n[engine.stability]\nmode = \"off\"\n[task]\nprop = \"resource\"\n[task.spectral]\nroots = 3\nmax_subspace = 4\n").unwrap();
    assert_eq!(run(&toml, "2").resource, first.resource);
    assert!(
        fs::read_to_string(&report)
            .unwrap()
            .contains("Native spectral roots")
    );
    for path in [&request, &output, &report, &store, &toml] {
        fs::remove_file(path).unwrap();
    }
    fs::remove_dir(root).unwrap();
}
