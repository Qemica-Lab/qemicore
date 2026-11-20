//! Standalone supplied-frame fitting with empty environment and audited cache.
use super::*;

#[test]
fn standalone_fitting_keeps_calculation_geometry_and_audited_identity() {
    let root = std::env::temp_dir().join(format!(
        "qemicore-fit-cli-{}-{}",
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
    let mut value = symmetry_request(false, false);
    value["mol"]["geom"] = json!(
        "noisy screw\n1\n2.01 .0015 .01\n.0002 3.01 .0011\n.02 .0013 4.02\nSi\n2\nDirect\n.13701 .233 .419\n.863 .733 .58098\n"
    );
    value["cell"]["symmetry"]["fit"] = json!({"hall_index":6,
        "matching_tolerance_bohr":0.01,"validation_tolerance_bohr":1e-9,
        "max_principal_strain":0.05,"max_site_displacement_bohr":0.01,
        "max_site_tests":16,"max_permutation_products":16});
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
        check(&result, &plan, threads);
        if let Some(old) = previous.replace(result["cell"].clone()) {
            assert_eq!(old, result["cell"]);
        }
    }
    let report = fs::read_to_string(&report).unwrap();
    assert!(report.contains("Separate fitted geometry"));
    assert!(report.contains("refer to fitted source"));
    assert_toml_plan(&root, &value, &plan, command("2"));
    let caps = command("2")
        .args(["capabilities", "--json"])
        .output()
        .unwrap();
    assert!(caps.status.success());
    let caps: Value = serde_json::from_slice(&caps.stdout).unwrap();
    let fit = &caps["periodic"]["symmetry"]["fit"];
    assert_eq!(fit["request"], "cell.symmetry.fit");
    assert_eq!(fit["automatic_frame_discovery"], false);
    assert_eq!(fit["external_resources_required"], false);
    assert_eq!(fit["verification_in_progress"], false);
    // Only files created under this unique test-owned directory are removed.
    for entry in fs::read_dir(&root).unwrap() {
        fs::remove_file(entry.unwrap().path()).unwrap();
    }
    fs::remove_dir(&root).unwrap();
}

fn check(result: &Value, plan: &Value, threads: &str) {
    assert_eq!(result["status"], "warn");
    assert_eq!(result["run"]["id"], plan["run_id"]);
    assert_eq!(
        result["cache_audit"]["outcome"],
        if threads == "1" {
            "not_reused"
        } else {
            "matched"
        }
    );
    if threads != "1" {
        assert_eq!(
            result["cache_audit"]["cached_digest"],
            result["cache_audit"]["recomputed_digest"]
        );
        assert!(result["cache_audit"]["compared_fields"].as_u64().unwrap() > 0);
    }
    let cell = &result["cell"];
    let s = &cell["symmetry"];
    let f = &s["fit"];
    assert_eq!(f["method"], "native-hall-frame-fit/1");
    assert_eq!(f["hall_index"], 6);
    assert_eq!(f["site_tests"], 16);
    assert_eq!(f["permutation_products"], 16);
    assert_eq!(f["source_crystal_hash"], cell["crystal_hash"]);
    assert_eq!(s["input_crystal_hash"], cell["crystal_hash"]);
    assert_ne!(f["crystal_hash"], cell["crystal_hash"]);
    assert_eq!(s["primitive"]["source_crystal_hash"], f["crystal_hash"]);
    assert_eq!(s["analyzed_crystal_hash"], s["primitive"]["crystal_hash"]);
    assert_eq!(s["operations"].as_array().unwrap().len(), 4);
    assert_eq!(cell["ewald"]["charges_e"], json!([1., -1.]));
    assert_eq!(
        cell["sites"][0]["fractional"],
        json!([0.13701, 0.233, 0.419])
    );
    assert_eq!(
        cell["sites"][1]["fractional"],
        json!([0.863, 0.733, 0.58098])
    );
    assert!(f["principal_strain"].as_f64().unwrap() > 0.);
    assert!(f["output_residual_bohr"].as_f64().unwrap() <= 1e-9);
}
