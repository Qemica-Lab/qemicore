//! Standalone named-frequency JSON/TOML, thread identity and native cache audit.
use super::*;

#[test]
fn standalone_named_frequencies_replay_without_external_tools() {
    let root = std::env::temp_dir().join(format!(
        "qemicore-frequencies-cli-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir(&root).unwrap();
    let spec = JobSpec::from_toml(include_str!(
        "../../../../doc/examples/shared-interaction-frequencies.toml"
    ))
    .unwrap();
    fs::write(root.join("request.json"), spec.to_json().unwrap()).unwrap();
    fs::write(root.join("request.toml"), spec.to_toml().unwrap()).unwrap();
    fresh_threads(&root);
    let actual = result(&root);
    let frequencies = &actual["freq"];
    let thermal = &actual["thermo"];
    let journal = &frequencies["retained"];
    let report = fs::read_to_string(root.join("report.md")).unwrap();
    assert!(
        actual["warnings"]
            .as_array()
            .unwrap()
            .iter()
            .any(|warning| warning["code"] == "FREQ_NOT_STATIONARY")
    );
    assert!(report.contains("Mode signs alone do not establish stationarity"));
    assert!(report.contains("### Retained-interaction Hessian"));
    assert!(report.contains("inner gradient step `1.000000e-3`"));
    assert!(report.contains("outer Hessian step `5.000000e-3`"));
    assert!(report.contains("not total numerical-error bounds"));
    assert!(!report.contains("A **minimum**"));
    assert_eq!(journal["gradient_step_bohr"], 0.001);
    assert_eq!(journal["hessian_step_bohr"], 0.005);
    assert_eq!(journal["evaluations"].as_array().unwrap().len(), 12);
    assert_eq!(
        journal["hessian_hartree_per_bohr2"]
            .as_array()
            .unwrap()
            .len(),
        6
    );
    assert_eq!(frequencies["wavenumbers"].as_array().unwrap().len(), 1);
    assert_eq!(journal["report_hash"].as_str().unwrap().len(), 64);
    assert_eq!(thermal["isotopes"]["license"], "CC-BY-3.0");
    assert_eq!(thermal["isotopes"]["atoms"][1]["label"], "H-2");
    assert!(
        !thermal["isotopes"]["source_citation"]
            .as_str()
            .unwrap()
            .is_empty()
    );
    assert!(
        journal["limitations"]
            .as_str()
            .unwrap()
            .contains("Zero imaginary modes")
    );
    cache_and_audit(&root);
    assert_eq!(result(&root)["freq"], *frequencies);
    assert_eq!(result(&root)["thermo"], *thermal);
    let output = command(&root, "2")
        .args(["capabilities", "--json"])
        .output()
        .unwrap();
    assert!(output.status.success());
    let caps: Value = serde_json::from_slice(&output.stdout).unwrap();
    let frequency = &caps["retained_interaction"]["frequencies"];
    assert_eq!(frequency["provenance"], "freq.retained");
    assert_eq!(frequency["external_resources_required"], false);
    assert_eq!(frequency["analytic"], false);
    assert_eq!(frequency["ir_raman"], false);
    assert_eq!(frequency["minimum_saddle"], false);
    assert_eq!(frequency["verification_in_progress"], false);
    assert_eq!(
        frequency["cache_validation"],
        "complete-native-primary-inner-outer-modes-thermochemistry-replay"
    );
    assert_mp2_catalogue_scope(&caps);
    for entry in fs::read_dir(&root).unwrap() {
        fs::remove_file(entry.unwrap().path()).unwrap();
    }
    fs::remove_dir(&root).unwrap();
}

fn assert_mp2_catalogue_scope(caps: &Value) {
    let mp2 = caps["methods"]
        .as_array()
        .unwrap()
        .iter()
        .find(|method| method["module"] == "qemicore_corr::mp2")
        .expect("MP2 catalogue in the actual standalone binary");
    let domain = mp2["validity"]["domain"].to_string();
    let limits = mp2["validity"]["limitations"].to_string();
    assert!(domain.contains("ordinary executor differentiates MP2 numerically"));
    assert!(domain.contains("complete displaced MP2 energies"));
    assert!(domain.contains("numerical frequencies"));
    assert!(limits.contains("No analytic MP2 derivatives"));
    assert!(limits.contains("not an MP2 correlated density"));
    assert!(!domain.contains("Energies only."));
    assert!(!limits.contains("No gradient."));
}
