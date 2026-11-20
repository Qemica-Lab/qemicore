//! The embedded native fragment workflow needs no external runtime or data.
use serde_json::{Value, json};
use std::{fs, process::Command};

#[test]
fn counterpoise_json_toml_threads_reports_and_cache_are_standalone() {
    let root =
        std::env::temp_dir().join(format!("qemicore-counterpoise-cli-{}", std::process::id()));
    fs::create_dir(&root).unwrap();
    let request = root.join("request.json");
    let toml = root.join("request.toml");
    let output = root.join("result.json");
    let report = root.join("report.md");
    let store = root.join("cache.qdb");
    let value = json!({"mol":{"geom":"He 0 0 0\nHe 0 0 2.5"},"method":{"method":"HF","basis":"6-31G"},"engine":{"stability":{"mode":"off"}},"task":{"counterpoise":{"fragments":[{"atoms":[0],"charge":0,"multiplicity":1},{"atoms":[1],"charge":0,"multiplicity":1}]}}});
    fs::write(&request, value.to_string()).unwrap();
    fs::write(&toml, "[mol]\ngeom = \"He 0 0 0\\nHe 0 0 2.5\"\n[method]\nmethod = \"HF\"\nbasis = \"6-31G\"\n[engine.stability]\nmode = \"off\"\n[[task.counterpoise.fragments]]\natoms = [0]\ncharge = 0\nmultiplicity = 1\n[[task.counterpoise.fragments]]\natoms = [1]\ncharge = 0\nmultiplicity = 1\n").unwrap();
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
    assert_eq!(first["counterpoise"]["status"], "computed");
    let second = run(&toml, "2", true);
    assert_eq!(second["counterpoise"], first["counterpoise"]);
    assert_eq!(second["run"]["id"], first["run"]["id"]);
    let oversubscribed = run(&request, "8", false);
    assert_eq!(oversubscribed["counterpoise"], first["counterpoise"]);
    let hit = run(&request, "8", true);
    assert_eq!(hit["run"]["cached"], true);
    assert_eq!(hit["counterpoise"], first["counterpoise"]);
    assert!(
        fs::read_to_string(&report)
            .unwrap()
            .contains("Fixed-geometry counterpoise")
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
        capabilities["counterpoise"]["external_runtime_required"],
        false
    );
    for path in [&request, &toml, &output, &report, &store] {
        fs::remove_file(path).unwrap();
    }
    fs::remove_dir(root).unwrap();
}
