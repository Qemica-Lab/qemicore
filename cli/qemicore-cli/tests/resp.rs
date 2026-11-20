//! Two-stage fitting is standalone, with canonical cache and report support.
use serde_json::{Value, json};
use std::{fs, process::Command};

#[path = "resp/mapped.rs"]
mod mapped;
#[path = "resp/v3000.rs"]
mod v3000;

#[test]
fn explicit_two_stage_resp_runs_with_empty_path_and_reuses_valid_cache() {
    standalone(false, false, false);
}

#[test]
fn topology_resp_runs_with_empty_path_and_preserves_skipped_stage_on_cache_hit() {
    standalone(true, false, false);
}

#[test]
fn imported_mol2_topology_runs_without_external_resources() {
    standalone(true, true, false);
}

#[test]
fn shared_conformer_resp_runs_with_empty_path_and_reuses_valid_cache() {
    standalone(true, true, true);
}

fn request_value(topological: bool, imported: bool) -> Value {
    let mut value = json!({
        "mol":{"geom":"C 0 0 0\nO 1.43 0 0\nH -0.36 1.03 0\nH -0.36 -0.515 0.892\nH -0.36 -0.515 -0.892\nH 1.75 0.90 0"},
        "method":{"method":"RHF","basis":"STO-3G"},"engine":{"stability":{"mode":"off"}},
        "task":{"charges":"resp-two-stage","resp":{"stage_two_free":[0,2,3,4],"stage_two_equivalences":[[2,3,4]]}}
    });
    if topological {
        value["mol"]["geom"] = json!("O 0 0 0\nH 0.7586 0 0.5043\nH -0.7586 0 0.5043");
        value["task"] =
            json!({"charges":"resp-two-stage","resp_topology":{"bonds":[[0,1,1],[0,2,1]]}});
    }
    if imported {
        value["mol"] = json!({"format":"mol2","geom":"@<TRIPOS>MOLECULE\nwater\n3 2\nSMALL\nNO_CHARGES\n@<TRIPOS>ATOM\n10 O1 0 0 0 O.3\n40 H1 0.7586 0 0.5043 H\n20 H2 -0.7586 0 0.5043 H\n@<TRIPOS>BOND\n1 10 40 1\n2 10 20 1\n"});
        value["task"] = json!({"charges":"resp-two-stage","resp_import":{}});
    }
    value
}

fn standalone(topological: bool, imported: bool, ensemble: bool) {
    let root = std::env::temp_dir().join(format!(
        "qemicore-resp-cli-{}-{topological}-{imported}-{ensemble}",
        std::process::id()
    ));
    fs::create_dir(&root).unwrap();
    let request = root.join("request.json");
    let output = root.join("result.json");
    let report = root.join("report.md");
    let store = root.join("cache.qdb");
    let mut value = request_value(topological, imported);
    if ensemble {
        value["task"]["resp_ensemble"] = json!({"weights":[1.0,3.0],"conformers":[{"geom":"O 0 0 0\nH 0.78 0 0.53\nH -0.78 0 0.53"}]});
    }
    fs::write(&request, value.to_string()).unwrap();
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
        let completed = command.output().unwrap();
        assert!(completed.status.success(), "{completed:?}");
        serde_json::from_slice::<Value>(&fs::read(&output).unwrap()).unwrap()
    };
    let first = run("1", false);
    let third = run("3", true);
    assert_eq!(first["props"], third["props"]);
    assert_eq!(first["props"]["resp"]["status"], "computed");
    assert_eq!(
        first["props"]["resp"]["method"],
        if ensemble {
            "shared-conformer-two-stage-resp/1"
        } else if topological {
            "topological-two-stage-resp/1"
        } else {
            "explicit-two-stage-resp/1"
        }
    );
    if topological {
        assert_eq!(first["props"]["resp"]["stage_two_skipped"], true);
        assert!(
            first["props"]["resp"]["stage_two"]
                .get("conditioning")
                .is_none()
        );
    }
    let hit = run("2", true);
    assert_eq!(hit["run"]["cached"], true);
    assert_eq!(hit["props"], first["props"]);
    if ensemble {
        assert_eq!(
            first["props"]["resp"]["ensemble"]["conformers"]
                .as_array()
                .unwrap()
                .len(),
            2
        );
        assert_eq!(
            first["props"]["resp"]["ensemble"]["conformers"][1]["weight"],
            0.75
        );
        assert!(
            fs::read_to_string(&report)
                .unwrap()
                .contains("Shared-conformer fit")
        );
    }
    check_capabilities(&root);
    assert!(
        fs::read_to_string(&report)
            .unwrap()
            .contains("Stage-two charges are final")
    );
    for path in [&request, &output, &report, &store] {
        fs::remove_file(path).unwrap();
    }
    fs::remove_dir(root).unwrap();
}

fn check_capabilities(root: &std::path::Path) {
    let capabilities = Command::new(env!("CARGO_BIN_EXE_qemicore"))
        .current_dir(root)
        .env_clear()
        .env("PATH", root.join("empty-path"))
        .arg("capabilities")
        .output()
        .unwrap();
    assert!(capabilities.status.success(), "{capabilities:?}");
    let capabilities: Value = serde_json::from_slice(&capabilities.stdout).unwrap();
    assert_eq!(capabilities["resp"]["external_resources_required"], false);
    assert_eq!(capabilities["resp"]["topological_assignment"], true);
    assert_eq!(
        capabilities["resp"]["topology_import"]["request"],
        "task.resp_import"
    );
    assert!(
        capabilities["methods"]
            .as_array()
            .unwrap()
            .iter()
            .any(|m| m["module"] == "qemicore_props::esp::resp")
    );
}
