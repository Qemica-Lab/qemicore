//! Standalone mapped requests retain typed per-conformer results in JSON/TOML.
use super::*;
use qemicore_common::schema::{job::JobSpec, result::RespResult};

#[test]
fn mapped_resp_json_toml_reports_and_cache_run_without_external_resources() {
    let root =
        std::env::temp_dir().join(format!("qemicore-mapped-resp-cli-{}", std::process::id()));
    fs::create_dir(&root).unwrap();
    let output = root.join("result.json");
    let report = root.join("report.md");
    let store = root.join("cache.qdb");
    let site = |c, a| json!({"conformer":c,"atom":a});
    let mut value = request_value(true, false);
    value["task"] = json!({"charges":"resp-two-stage","resp_ensemble":{
        "weights":[1.,3.],"conformers":[{"geom":"O 0.2 0 0\nH 0.95 0.1 0.56\nH -0.53 -0.1 0.56"}],
        "variables":{"stage_one_equivalences":[[site(0,0),site(1,0)]],
            "stage_two_free":[site(0,1),site(0,2),site(1,1),site(1,2)],
            "stage_two_equivalences":[[site(0,1),site(1,1)],[site(0,2),site(1,2)]]}}});
    let spec = JobSpec::from_json(&value.to_string()).unwrap();
    let mut expected = None;
    for extension in ["json", "toml"] {
        let request = root.join(format!("request.{extension}"));
        fs::write(
            &request,
            if extension == "json" {
                value.to_string()
            } else {
                spec.to_toml().unwrap()
            },
        )
        .unwrap();
        for threads in ["1", "3"] {
            let completed = Command::new(env!("CARGO_BIN_EXE_qemicore"))
                .current_dir(&root)
                .env_clear()
                .env("PATH", "")
                .env("RAYON_NUM_THREADS", threads)
                .args(["run", "--request"])
                .arg(&request)
                .arg("--output")
                .arg(&output)
                .arg("--report")
                .arg(&report)
                .arg("--store")
                .arg(&store)
                .output()
                .unwrap();
            assert!(completed.status.success(), "{completed:?}");
            let result: Value = serde_json::from_slice(&fs::read(&output).unwrap()).unwrap();
            let fit = result["props"]["resp"].clone();
            assert_eq!(fit["status"], "computed_mapped");
            let RespResult::ComputedMapped { data } = serde_json::from_value(fit.clone()).unwrap()
            else {
                panic!();
            };
            assert_eq!(data.stage_two.charges.len(), 2);
            assert!(data.stage_two.charges.iter().all(|q| q.len() == 3));
            for c in 0..2 {
                assert_eq!(
                    data.stage_one.charges[c][0].to_bits(),
                    data.stage_two.charges[c][0].to_bits()
                );
            }
            assert_eq!(data.stage_two.charges[0], data.stage_two.charges[1]);
            if let Some(previous) = &expected {
                assert_eq!(&fit, previous);
                assert_eq!(result["run"]["cached"], true);
            } else {
                expected = Some(fit);
            }
            let text = fs::read_to_string(&report).unwrap();
            assert!(
                text.contains("weighted global RMS") && text.contains("numerical constraint rank")
            );
            assert!(!text.contains("All atomic charges are shared"));
        }
    }
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn mapped_resp_capabilities_name_both_provider_paths_without_external_resources() {
    let completed = Command::new(env!("CARGO_BIN_EXE_qemicore"))
        .current_dir(std::env::temp_dir())
        .env_clear()
        .env("PATH", "")
        .arg("capabilities")
        .output()
        .unwrap();
    assert!(completed.status.success(), "{completed:?}");
    let document: Value = serde_json::from_slice(&completed.stdout).unwrap();
    let mapped = &document["resp"]["ensemble"]["mapped_variables"];
    assert_eq!(mapped["method"], "mapped-conformer-two-stage-resp/1");
    assert_eq!(mapped["request"], "task.resp_ensemble.variables");
    assert_eq!(mapped["result_status"], "computed_mapped");
    assert_eq!(mapped["maximum_variables_per_stage"], 512);
    assert_eq!(mapped["external_resources_required"], false);
    assert_eq!(mapped["physical_accuracy_certified"], false);
    assert_eq!(mapped["verification_in_progress"], false);
    assert_eq!(
        mapped,
        &document["retained_interaction"]["reference_resp_mapped"]
    );
}
