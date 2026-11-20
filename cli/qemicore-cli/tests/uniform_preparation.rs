//! Standalone uniform preparation, JSON/TOML and audited thread identity.
use qemicore::common::schema::result::CalcResult;
use std::{fs, process::Command};

#[test]
fn standalone_uniform_preparation_round_trips_and_audits_without_external_executables() {
    let root = std::env::temp_dir().join(format!(
        "qemicore-uniform-preparation-cli-{}",
        std::process::id()
    ));
    fs::create_dir(&root).unwrap();
    let input = root.join("request.json");
    let toml = root.join("request.toml");
    let output = root.join("result.json");
    let report = root.join("report.md");
    let store = root.join("cache.qdb");
    let value = serde_json::json!({"mol":{"geom":"H 0 0 0\nH 0 0 0.74"},"method":{"method":"RHF","basis":"STO-3G"},"engine":{"fock":"direct","cholesky_threshold":0.01,"stability":{"mode":"off"}},"task":{"prop":"resource","precision":0.001,"encoding":{"df_rotation_precision":true,"rotation_bits":3,"uniform_preparation":{"root_bits":8,"conditional_bits":9}}}});
    fs::write(&input, value.to_string()).unwrap();
    fs::write(&toml, "[mol]\ngeom = \"H 0 0 0\\nH 0 0 0.74\"\n[method]\nmethod = \"RHF\"\nbasis = \"STO-3G\"\n[engine]\nfock = \"direct\"\ncholesky_threshold = 0.01\n[engine.stability]\nmode = \"off\"\n[task]\nprop = \"resource\"\nprecision = 0.001\n[task.encoding]\ndf_rotation_precision = true\nrotation_bits = 3\n[task.encoding.uniform_preparation]\nroot_bits = 8\nconditional_bits = 9\n").unwrap();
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
    assert_eq!(
        first.resource.as_ref().unwrap().encodings[1]
            .uniform_preparation
            .as_ref()
            .unwrap()
            .root_bits,
        8
    );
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
            .contains("double-factorization uniform preparation")
    );
    for path in [&input, &toml, &output, &report, &store] {
        fs::remove_file(path).unwrap();
    }
    fs::remove_dir(root).unwrap();
}
