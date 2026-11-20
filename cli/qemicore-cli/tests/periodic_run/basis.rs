//! A requested Hall axis change through the standalone CLI and audited cache.
use super::*;

#[test]
fn standalone_requested_hall_axis_setting_preserves_input_and_audited_identity() {
    let root = std::env::temp_dir().join(format!(
        "qemicore-hall-axis-cli-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir(&root).unwrap();
    let request = root.join("request.json");
    let output = root.join("result.json");
    let report = root.join("report.md");
    let store = root.join("results.qdb");
    let mut value = symmetry_request(true, true);
    value["mol"]["geom"] = json!(
        "twofold\n1\n3 0 0\n0 3 0\n0 0 3\nH O\n2 1\nDirect\n.137 .271 .419\n-.137 .271 -.419\n0 0 0\n"
    );
    value["cell"]["charges_e"] = json!([1., 1., -2.]);
    value["cell"]["symmetry"]["space_group"]["preferred_hall_index"] = json!(4);
    fs::write(&request, value.to_string()).unwrap();
    let command = |threads: &str| {
        let mut c = Command::new(env!("CARGO_BIN_EXE_qemicore"));
        c.current_dir(&root)
            .env_clear()
            .env("PATH", "")
            .env("TMPDIR", &root)
            .env("RAYON_NUM_THREADS", threads);
        c
    };
    let planned = command("2")
        .args(["plan", "--request"])
        .arg(&request)
        .output()
        .unwrap();
    assert!(planned.status.success(), "{planned:?}");
    let plan: Value = serde_json::from_slice(&planned.stdout).unwrap();
    let mut previous = None;
    for threads in ["1", "2", "8"] {
        let completed = command(threads)
            .args(["run", "--request"])
            .arg(&request)
            .arg("--output")
            .arg(&output)
            .arg("--report")
            .arg(&report)
            .arg("--store")
            .arg(&store)
            .arg("--verify-cache")
            .output()
            .unwrap();
        assert!(completed.status.success(), "{completed:?}");
        let result: Value = serde_json::from_slice(&fs::read(&output).unwrap()).unwrap();
        check_axis_result(&result, &plan, threads);
        if let Some(old) = previous.replace(result["cell"].clone()) {
            assert_eq!(old, result["cell"]);
        }
    }
    assert!(
        fs::read_to_string(&report)
            .unwrap()
            .contains("f_reference = P*f_conventional - origin")
    );
    assert!(
        fs::read_to_string(&report)
            .unwrap()
            .contains("Independent parameters (axis=value)")
    );
    assert_toml_plan(&root, &value, &plan, command("2"));
    let caps = command("2")
        .args(["capabilities", "--json"])
        .output()
        .unwrap();
    assert!(caps.status.success());
    let caps: Value = serde_json::from_slice(&caps.stdout).unwrap();
    assert_eq!(
        caps["periodic"]["symmetry"]["space_group"]["max_basis_trials"],
        24
    );
    assert_eq!(
        caps["periodic"]["symmetry"]["space_group"]["external_resources_required"],
        false
    );
    assert_eq!(
        caps["periodic"]["symmetry"]["space_group"]["minimal_parameters"],
        true
    );
    for entry in fs::read_dir(&root).unwrap() {
        fs::remove_file(entry.unwrap().path()).unwrap();
    }
    fs::remove_dir(&root).unwrap();
}

fn check_axis_result(result: &Value, plan: &Value, threads: &str) {
    assert_eq!(result["status"], "warn");
    assert_eq!(result["run"]["id"], plan["run_id"]);
    assert_eq!(result["cell"]["sites"].as_array().unwrap().len(), 3);
    assert_eq!(result["cell"]["ewald"]["charges_e"], json!([1., 1., -2.]));
    let diagnostic = &result["cell"]["symmetry"];
    let sg = &diagnostic["space_group"];
    check_parameters(sg);
    assert_eq!(sg["international_number"], 3);
    assert_eq!(sg["selected"]["hall_index"], 4);
    assert_ne!(
        sg["reference_basis_transform"],
        json!([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
    );
    assert!(sg["work"]["basis_trials"].as_u64().unwrap() > 1);
    assert_eq!(
        sg["source_conventional_hash"],
        diagnostic["conventional"]["crystal_hash"]
    );
    assert_eq!(
        result["cache_audit"]["outcome"],
        if threads == "1" {
            "not_reused"
        } else {
            "matched"
        }
    );
    if threads != "1" {
        assert!(result["cache_audit"]["compared_fields"].as_u64().unwrap() > 0);
        assert_eq!(
            result["cache_audit"]["cached_digest"],
            result["cache_audit"]["recomputed_digest"]
        );
    }
}

fn check_parameters(sg: &Value) {
    assert_eq!(sg["method"], "native-conventional-hall-assignment/3");
    let labels = sg["wyckoff"].as_array().unwrap();
    assert!(labels.iter().any(|p| p["rank"] == 1));
    assert!(labels.iter().any(|p| p["rank"] == 3));
    for label in labels {
        let p = &label["parameterization"];
        assert_eq!(p["method"], "native-wyckoff-parameters/1");
        let values = p["parameters"].as_array().unwrap();
        assert_eq!(
            values.len(),
            usize::try_from(label["rank"].as_u64().unwrap()).unwrap()
        );
        assert!(p["max_residual"].as_f64().unwrap() <= 1e-10);
        for i in 0..3 {
            let reconstructed = values
                .iter()
                .map(|u| u["direction"][i].as_f64().unwrap() * u["value"].as_f64().unwrap())
                .sum::<f64>()
                + p["offset_twenty_fourths"][i].as_f64().unwrap() / 24.;
            let d = reconstructed - label["representative"][i].as_f64().unwrap();
            assert!((d - d.round()).abs() <= 1e-10);
        }
    }
}
