//! Native high-rank properties work outside the checkout with an empty PATH.
use serde_json::{Value, json};
use std::{fs, process::Command};

#[test]
fn standalone_compact_multipoles_reports_threads_and_cache() {
    let root = std::env::temp_dir().join(format!("qemicore-multipoles-cli-{}", std::process::id()));
    fs::create_dir(&root).unwrap();
    let request = root.join("request.json");
    let output = root.join("result.json");
    let report = root.join("report.md");
    let store = root.join("cache.qdb");
    fs::write(
        &request,
        json!({"mol":{"geom":"H 0 0 0\nH 0 0 0.74"},
        "method":{"method":"RHF","basis":"STO-3G"},"engine":{"stability":{"mode":"off"}},
        "task":{"prop":"energy","multipoles":{"ranks":[6,5]}}})
        .to_string(),
    )
    .unwrap();
    let run = |threads: &str, cached: bool| {
        let mut command = Command::new(env!("CARGO_BIN_EXE_qemicore"));
        command
            .current_dir(&root)
            .env_clear()
            .env("PATH", root.join("empty-path"))
            .env("RAYON_NUM_THREADS", threads)
            .args(["run", "--request"])
            .arg(&request)
            .arg("--output")
            .arg(&output)
            .arg("--report")
            .arg(&report);
        if cached {
            command.arg("--store").arg(&store);
        }
        let result = command.output().unwrap();
        assert!(result.status.success(), "{result:?}");
        serde_json::from_slice::<Value>(&fs::read(&output).unwrap()).unwrap()
    };
    let first = run("1", false);
    let third = run("3", true);
    assert_eq!(first["props"]["multipoles"], third["props"]["multipoles"]);
    let block = &first["props"]["multipoles"];
    assert_eq!(block["status"], "computed");
    assert_eq!(block["density"], "scf-spin-summed");
    assert_eq!(block["moments"][0]["rank"], 5);
    assert_eq!(block["moments"][1]["rank"], 6);
    assert_eq!(
        block["moments"][1]["components"].as_array().unwrap().len(),
        28
    );
    let rendered = fs::read_to_string(&report).unwrap();
    assert!(rendered.contains("Requested compact multipoles"));
    assert!(rendered.contains("Rank 6"));
    let hit = run("2", true);
    assert_eq!(hit["run"]["cached"], true);
    assert_eq!(hit["props"], first["props"]);
    for path in [&request, &output, &report, &store] {
        fs::remove_file(path).unwrap();
    }
    fs::remove_dir(root).unwrap();
}
