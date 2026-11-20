//! Standalone response example, real CLI cache audit and scope metadata.
use super::*;

#[test]
fn standalone_static_response_capabilities_keep_native_limits_explicit() {
    let completed = command(&std::env::temp_dir(), "2")
        .args(["capabilities", "--json"])
        .output()
        .unwrap();
    assert!(completed.status.success(), "{completed:?}");
    let document: Value = serde_json::from_slice(&completed.stdout).unwrap();
    let response = &document["retained_interaction"]["static_response"];
    assert_eq!(response["methods"], json!(["HF", "RHF", "UHF", "ROHF"]));
    assert_eq!(response["kinds"], json!(["spectral", "thc"]));
    assert_eq!(
        response["provenance"],
        "factorization.interaction.properties.response"
    );
    assert_eq!(response["same_interaction"], true);
    assert_eq!(response["additional_scf"], false);
    assert_eq!(response["physical_accuracy_certified"], false);
    assert_eq!(response["external_resources_required"], false);
    assert_eq!(response["verification_in_progress"], false);
}

#[test]
fn static_response_example_and_open_shell_thc_are_standalone_and_auditable() {
    for thc in [false, true] {
        let root = std::env::temp_dir().join(format!(
            "qemicore-response-cli-{}-{thc}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir(&root).unwrap();
        let mut wire = serde_json::to_value(
            JobSpec::from_toml(include_str!(
                "../../../../doc/examples/shared-interaction-response.toml"
            ))
            .unwrap(),
        )
        .unwrap();
        if thc {
            wire["engine"]["interaction"] =
                json!({"kind":"thc","cholesky_threshold":1e-12,"rank":6,"max_iterations":0});
            wire["method"]["method"] = json!("UHF");
            wire["mol"]["geom"] = json!("H 0 0 0\nH 0.2 0.8 0.3\nH -0.5 0.1 1.4");
            wire["mol"]["charge"] = json!(0);
            wire["mol"]["mult"] = json!(2);
        }
        let spec: JobSpec = serde_json::from_value(wire.clone()).unwrap();
        fs::write(root.join("request.json"), wire.to_string()).unwrap();
        fs::write(root.join("request.toml"), spec.to_toml().unwrap()).unwrap();
        fresh_threads(&root);
        let actual = result(&root);
        assert_eq!(actual["polarizability"]["method"], "analytic");
        let response = &actual["factorization"]["interaction"]["properties"]["response"];
        assert_eq!(
            response["electronic"]["reference"],
            if thc { "UHF" } else { "RHF" }
        );
        assert_eq!(response["frame_hash"].as_str().unwrap().len(), 64);
        assert!(
            fs::read_to_string(root.join("report.md"))
                .unwrap()
                .contains("Retained static response")
        );
        cache_and_audit(&root);
        assert_eq!(result(&root)["polarizability"], actual["polarizability"]);
        for entry in fs::read_dir(&root).unwrap() {
            fs::remove_file(entry.unwrap().path()).unwrap();
        }
        fs::remove_dir(&root).unwrap();
    }
}
