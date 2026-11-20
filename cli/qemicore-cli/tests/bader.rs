//! Native molecular basin populations without executable search paths.
use serde_json::{Value, json};
use std::{fs, process::Command};

#[test]
fn bader_json_toml_threads_reports_and_cache_are_standalone() {
    let root = std::env::temp_dir().join(format!("qemicore-bader-cli-{}", std::process::id()));
    fs::create_dir(&root).unwrap();
    let request = root.join("request.json");
    let toml = root.join("request.toml");
    let output = root.join("result.json");
    let report = root.join("report.md");
    let store = root.join("cache.qdb");
    let value = json!({"mol":{"geom":"H 0 0 -0.37\nH 0 0 0.37"},"method":{"method":"RHF","basis":"STO-3G"},"engine":{"fock":"dense","stability":{"mode":"off"}},"task":{"charges":"bader","bader":{"spacing":0.3,"padding":5.0,"association_radius":0.5}}});
    fs::write(&request, value.to_string()).unwrap();
    fs::write(&toml,"[mol]\ngeom = \"H 0 0 -0.37\\nH 0 0 0.37\"\n[method]\nmethod = \"RHF\"\nbasis = \"STO-3G\"\n[engine]\nfock = \"dense\"\n[engine.stability]\nmode = \"off\"\n[task]\ncharges = \"bader\"\n[task.bader]\nspacing = 0.3\npadding = 5.0\nassociation_radius = 0.5\n").unwrap();
    let run = |path: &std::path::Path, threads: &str, cached: bool| -> Value {
        let mut command = Command::new(env!("CARGO_BIN_EXE_qemicore"));
        command
            .current_dir(&root)
            .env_clear()
            .env("PATH", "")
            .env("RAYON_NUM_THREADS", threads)
            .args(["run", "--request"])
            .arg(path)
            .arg("--output")
            .arg(&output)
            .arg("--report")
            .arg(&report);
        if cached {
            command.arg("--store").arg(&store);
        }
        let result = command.output().unwrap();
        assert!(result.status.success(), "{result:?}");
        serde_json::from_slice(&fs::read(&output).unwrap()).unwrap()
    };
    let first = run(&request, "1", false);
    assert_eq!(first["props"]["bader"]["status"], "computed");
    assert!(
        first["props"]["bader"]["charges"]
            .as_array()
            .unwrap()
            .iter()
            .all(Value::is_number)
    );
    let second = run(&toml, "2", true);
    assert_eq!(second["props"], first["props"]);
    let hit = run(&request, "8", true);
    assert_eq!(hit["run"]["cached"], true);
    assert_eq!(hit["props"], first["props"]);
    assert!(
        fs::read_to_string(&report)
            .unwrap()
            .contains("Bader attraction-basin populations")
    );
    let capabilities = Command::new(env!("CARGO_BIN_EXE_qemicore"))
        .current_dir(&root)
        .env_clear()
        .env("PATH", "")
        .arg("capabilities")
        .output()
        .unwrap();
    assert!(capabilities.status.success());
    let capabilities: Value = serde_json::from_slice(&capabilities.stdout).unwrap();
    assert_eq!(
        capabilities["bader_populations"]["external_atomic_data_required"],
        false
    );
    for path in [&request, &toml, &output, &report, &store] {
        fs::remove_file(path).unwrap();
    }
    fs::remove_dir(root).unwrap();
}
