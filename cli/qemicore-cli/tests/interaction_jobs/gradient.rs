//! Native complete-energy gradients through the real standalone executable.
use super::*;

#[test]
fn standalone_gradient_capability_is_explicit_about_scope_and_verification() {
    let output = command(&std::env::temp_dir(), "2")
        .args(["capabilities", "--json"])
        .output()
        .unwrap();
    assert!(output.status.success(), "{output:?}");
    let document: Value = serde_json::from_slice(&output.stdout).unwrap();
    let g = &document["retained_interaction"]["nuclear_gradient"];
    assert_eq!(g["method"], "finite-difference");
    assert_eq!(g["provenance"], "gradient.retained");
    assert_eq!(g["default_step_bohr"], 0.001);
    assert_eq!(
        g["cache_validation"],
        "complete-native-primary-and-stencil-replay"
    );
    assert_eq!(g["external_resources_required"], false);
    assert_eq!(g["physical_accuracy_certified"], false);
    assert_eq!(g["verification_in_progress"], false);
}

#[test]
fn gradient_example_and_open_selected_thc_keep_json_toml_thread_and_cache_bits() {
    for open in [false, true] {
        let root = std::env::temp_dir().join(format!(
            "qemicore-gradient-cli-{}-{open}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir(&root).unwrap();
        let mut spec = JobSpec::from_toml(include_str!(
            "../../../../doc/examples/shared-interaction-gradient.toml"
        ))
        .unwrap();
        if open {
            spec.mol.geom = "H 0 0 0\nH 0 0 0.85\nH 0 0 1.8".into();
            spec.mol.charge = 0;
            spec.mol.mult = 2;
            spec.method.method = "UHF".into();
            spec.engine.interaction = Some(serde_json::from_value(json!({"kind":"thc","cholesky_threshold":1e-12,"rank":6,"max_iterations":0,"replacement_target_ha":100.0})).unwrap());
        }
        fs::write(root.join("request.json"), spec.to_json().unwrap()).unwrap();
        fs::write(root.join("request.toml"), spec.to_toml().unwrap()).unwrap();
        fresh_threads(&root);
        let actual = result(&root);
        let g = &actual["gradient"];
        assert_eq!(g["method"], "finite-difference");
        assert_eq!(g["step"], 0.001);
        assert_eq!(
            g["retained"]["records"].as_array().unwrap().len(),
            if open { 18 } else { 12 }
        );
        let report = fs::read_to_string(root.join("report.md")).unwrap();
        assert!(report.contains("Retained nuclear gradient"));
        assert!(report.contains("displacement `0.001` bohr;"));
        assert!(!report.contains("Some(0.001)"));
        cache_and_audit(&root);
        assert_eq!(result(&root)["gradient"], *g);
        for entry in fs::read_dir(&root).unwrap() {
            fs::remove_file(entry.unwrap().path()).unwrap();
        }
        fs::remove_dir(&root).unwrap();
    }
}
