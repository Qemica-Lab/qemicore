use super::*;

#[test]
fn retained_localization_is_standalone_in_json_toml_threads_and_audit() {
    for scheme in ["boys", "pipek-mezey"] {
        let root = std::env::temp_dir().join(format!(
            "qemicore-retained-localization-{}-{}-{scheme}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir(&root).unwrap();
        let mut spec = JobSpec::from_toml(include_str!(
            "../../../../doc/examples/shared-interaction-localization.toml"
        ))
        .unwrap();
        spec.task.localize = Some(scheme.into());
        fs::write(root.join("request.json"), spec.to_json().unwrap()).unwrap();
        fs::write(root.join("request.toml"), spec.to_toml().unwrap()).unwrap();
        fresh_threads(&root);
        let actual = result(&root);
        assert_eq!(actual["props"]["localized"]["scheme"], scheme);
        assert_eq!(
            actual["props"]["localized"]["orbitals"]
                .as_array()
                .unwrap()
                .len(),
            5
        );
        assert_eq!(
            actual["factorization"]["interaction"]["properties"]["occupied_orbitals_hash"]
                .as_str()
                .unwrap()
                .len(),
            64
        );
        assert!(
            fs::read_to_string(root.join("report.md"))
                .unwrap()
                .contains("Localization starting occupied frame")
        );
        cache_and_audit(&root);
        for entry in fs::read_dir(&root).unwrap() {
            fs::remove_file(entry.unwrap().path()).unwrap();
        }
        fs::remove_dir(&root).unwrap();
    }
}

#[test]
fn retained_partitions_are_standalone_in_json_toml_threads_and_audit() {
    for scheme in ["becke", "bader", "hirshfeld", "hirshfeld-i", "cm5"] {
        let root = std::env::temp_dir().join(format!(
            "qemicore-retained-partition-{}-{}-{scheme}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir(&root).unwrap();
        let mut spec = JobSpec::from_toml(if scheme == "cm5" {
            include_str!("../../../../doc/examples/shared-interaction-cm5.toml")
        } else if scheme == "hirshfeld-i" {
            include_str!("../../../../doc/examples/shared-interaction-hirshfeld-i.toml")
        } else if scheme == "hirshfeld" {
            include_str!("../../../../doc/examples/shared-interaction-hirshfeld.toml")
        } else {
            include_str!("../../../../doc/examples/shared-interaction-partition.toml")
        })
        .unwrap();
        if scheme == "becke" {
            spec.task.charges = Some(scheme.into());
            spec.task.bader = None;
            spec.task.charge_grid =
                Some(serde_json::from_value(json!({"preset":"coarse"})).unwrap());
        } else if matches!(scheme, "hirshfeld" | "cm5") {
            spec.task.charges = Some(scheme.into());
            spec.task.bader = None;
            spec.task.charge_grid = None;
        }
        fs::write(root.join("request.json"), spec.to_json().unwrap()).unwrap();
        fs::write(root.join("request.toml"), spec.to_toml().unwrap()).unwrap();
        fresh_threads(&root);
        let actual = result(&root);
        if matches!(scheme, "hirshfeld" | "cm5") {
            let partition = &actual["props"]["hirshfeld"];
            assert_eq!(partition["scheme"], scheme);
            assert_eq!(partition["cm5"].is_array(), scheme == "cm5");
            if scheme == "cm5" {
                assert_ne!(partition["cm5"], partition["charges"]);
            }
            assert!(
                partition["promolecule_electrons"].as_f64().unwrap()
                    > partition["electrons"].as_f64().unwrap() + 0.5
            );
        } else if scheme == "hirshfeld-i" {
            assert_eq!(actual["props"]["hirshfeld_i"]["status"], "computed");
            assert_eq!(actual["props"]["hirshfeld_i"]["converged"], true);
            assert!(actual["props"]["hirshfeld"].is_null());
        } else {
            assert_eq!(actual["props"][scheme]["status"], "computed");
        }
        assert_eq!(
            actual["factorization"]["interaction"]["properties"]["failures"],
            json!([])
        );
        let report = fs::read_to_string(root.join("report.md")).unwrap();
        assert!(report.contains(if scheme == "becke" {
            "Becke fuzzy-cell"
        } else if scheme == "hirshfeld" {
            "retained-native-neutral-stockholder/1"
        } else if scheme == "cm5" {
            "retained-native-cm5/1"
        } else if scheme == "hirshfeld-i" {
            "retained-native-ionic-stockholder/1"
        } else {
            "Bader"
        }));
        cache_and_audit(&root);
        for entry in fs::read_dir(&root).unwrap() {
            fs::remove_file(entry.unwrap().path()).unwrap();
        }
        fs::remove_dir(&root).unwrap();
    }
}

#[test]
fn retained_resp_ensemble_is_standalone_in_json_toml_threads_and_audit() {
    let root = std::env::temp_dir().join(format!(
        "qemicore-retained-ensemble-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir(&root).unwrap();
    let spec = JobSpec::from_toml(include_str!(
        "../../../../doc/examples/shared-interaction-ensemble.toml"
    ))
    .unwrap();
    fs::write(root.join("request.json"), spec.to_json().unwrap()).unwrap();
    fs::write(root.join("request.toml"), spec.to_toml().unwrap()).unwrap();
    fresh_threads(&root);
    let actual = result(&root);
    let provenance = &actual["props"]["resp"]["ensemble"]["retained"];
    assert_eq!(
        provenance["convention"],
        "retained-full-scf-resp-ensemble/1"
    );
    assert_eq!(provenance["references"].as_array().unwrap().len(), 2);
    assert!(
        fs::read_to_string(root.join("report.md"))
            .unwrap()
            .contains("Retained-reference ensemble")
    );
    cache_and_audit(&root);
    for entry in fs::read_dir(&root).unwrap() {
        fs::remove_file(entry.unwrap().path()).unwrap();
    }
    fs::remove_dir(&root).unwrap();
}

#[test]
fn standalone_capabilities_report_verified_native_charge_fits() {
    let completed = command(&std::env::temp_dir(), "2")
        .args(["capabilities", "--json"])
        .output()
        .unwrap();
    assert!(completed.status.success(), "{completed:?}");
    let document: Value = serde_json::from_slice(&completed.stdout).unwrap();
    let interaction = &document["retained_interaction"];
    assert_eq!(
        interaction["reference_charge_schemes"],
        json!([
            "chelpg",
            "mk",
            "resp",
            "resp-two-stage",
            "becke",
            "bader",
            "hirshfeld",
            "hirshfeld-i",
            "cm5"
        ])
    );
    stockholder_capabilities(&interaction["reference_stockholder"]);
    ionic_stockholder_capabilities(&interaction["reference_ionic_stockholder"]);
    let partitions = &interaction["reference_partitions"];
    assert_eq!(partitions["schemes"], json!(["becke", "bader"]));
    assert_eq!(partitions["verification_in_progress"], false);
    assert_eq!(partitions["becke_independent_grid"], true);
    assert_eq!(partitions["bader_box_spacing_refinement"], true);
    assert_eq!(
        partitions["family_cache"],
        "complete-native-replay-preserving-refinement-stop"
    );
    assert_eq!(partitions["bader_max_grid_points"], 2_097_152);
    assert_eq!(partitions["additional_scf"], false);
    assert_eq!(partitions["physical_accuracy_certified"], false);
    assert_eq!(
        interaction["reference_resp_constraints"],
        json!([
            "manual",
            "labelled-topology",
            "native-sdf-mol2-import",
            "mapped-conformer-sites"
        ])
    );
    assert_eq!(
        interaction["reference_resp_mapped"],
        document["resp"]["ensemble"]["mapped_variables"]
    );
    assert_eq!(
        interaction["reference_resp_mapped"]["result_status"],
        "computed_mapped"
    );
    assert_eq!(interaction["reference_resp_ensemble"], true);
    assert_eq!(
        interaction["reference_resp_ensemble_verification_in_progress"],
        false
    );
    let ensemble = &interaction["reference_resp_ensemble_limits"];
    assert_eq!(ensemble["maximum_conformers"], 64);
    assert_eq!(ensemble["maximum_additional_geometry_bytes"], 1 << 20);
    assert_eq!(
        ensemble["cache_validation"],
        "complete-native-ensemble-replay"
    );
    assert_eq!(
        interaction["reference_charges_verification_in_progress"],
        false
    );
    assert_eq!(interaction["external_resources_required"], false);
    assert_eq!(interaction["physical_accuracy_certified"], false);
    assert_eq!(
        interaction["property_density"],
        "full retained SCF reference, not correlated or active-space density"
    );
}

fn ionic_stockholder_capabilities(ionic: &Value) {
    assert_eq!(ionic["request"], "task.charges");
    assert_eq!(ionic["schemes"], json!(["hirshfeld-i"]));
    assert_eq!(ionic["result"], "props.hirshfeld_i");
    assert_eq!(ionic["convention"], "retained-native-ionic-stockholder/1");
    assert_eq!(
        ionic["atomic_method"],
        "hirshfeld-i-native-rohf-spherical/1"
    );
    assert_eq!(ionic["grid"], "task.charge_grid");
    assert_eq!(ionic["controls"], "task.hirshfeld_i");
    assert_eq!(
        ionic["family_cache"],
        "complete-native-replay-preserving-convergence"
    );
    for field in [
        "additional_atomic_scf",
        "independent_grid",
        "whole_workspace_admission",
        "cycle_limited_results",
        "self_consistent_corruption_requires_native_audit",
    ] {
        assert_eq!(ionic[field], true, "{field}");
    }
    for field in [
        "additional_molecular_scf",
        "fixed_cache_nonconverged_reuse",
        "renormalized",
        "cm5",
        "external_resources_required",
        "physical_accuracy_certified",
        "verification_in_progress",
    ] {
        assert_eq!(ionic[field], false, "{field}");
    }
}

fn stockholder_capabilities(stockholder: &Value) {
    assert_eq!(stockholder["request"], "task.charges");
    assert_eq!(stockholder["result"], "props.hirshfeld");
    assert_eq!(stockholder["schemes"], json!(["hirshfeld", "cm5"]));
    assert_eq!(stockholder["cm5"], true);
    assert_eq!(
        stockholder["cm5_correction"],
        json!({
            "convention": "retained-native-cm5/1", "elements": "H-Ar",
            "raw_result": "props.hirshfeld.charges",
            "corrected_result": "props.hirshfeld.cm5",
            "additional_atomic_scf": false, "additional_molecular_scf": false,
            "cm5m": false, "parameter_provenance": "data/cm5",
        })
    );
    assert_eq!(
        stockholder["methods"],
        json!(["HF", "RHF", "UHF", "ROHF", "MP2"])
    );
    assert_eq!(stockholder["additional_molecular_scf"], false);
    assert_eq!(stockholder["additional_atomic_scf"], true);
    assert_eq!(stockholder["grid"], "ordinary non-DFT default");
    assert_eq!(
        stockholder["self_consistent_corruption_requires_native_audit"],
        true
    );
    for field in [
        "independent_grid",
        "renormalized",
        "hirshfeld_i",
        "physical_accuracy_certified",
        "external_resources_required",
        "verification_in_progress",
    ] {
        assert_eq!(stockholder[field], false, "{field}");
    }
}

#[test]
fn retained_charge_fits_are_standalone_in_json_toml_threads_and_cache_audit() {
    for two_stage in [false, true] {
        let root = std::env::temp_dir().join(format!(
            "qemicore-retained-charges-{}-{}-{two_stage}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir(&root).unwrap();
        let mut wire = json!({
            "mol":{"geom":"He 0 0 0\nH 0 0 0.77","charge":1},
            "method":{"method":"MP2","basis":"STO-3G"},
            "task":{"prop":"resource","charges":if two_stage {"resp-two-stage"} else {"chelpg"}},
            "engine":{"interaction":{"kind":"spectral","cholesky_threshold":1e-12,"spectral_threshold":0.02},"stability":{"mode":"off"}}
        });
        if two_stage {
            let example = JobSpec::from_toml(include_str!(
                "../../../../doc/examples/shared-interaction-charges.toml"
            ))
            .unwrap();
            wire = serde_json::to_value(example).unwrap();
            wire["task"]["prop"] = json!("resource");
            wire["method"]["method"] = json!("MP2");
        }
        let spec: JobSpec = serde_json::from_value(wire.clone()).unwrap();
        fs::write(root.join("request.json"), wire.to_string()).unwrap();
        fs::write(root.join("request.toml"), spec.to_toml().unwrap()).unwrap();
        fresh_threads(&root);
        let actual = result(&root);
        assert_eq!(
            actual["factorization"]["interaction"]["properties"]["convention"],
            "retained-full-scf-reference-properties/2"
        );
        assert_eq!(
            actual["factorization"]["interaction"]["properties"]["failures"],
            json!([])
        );
        assert!(actual["props"][if two_stage { "resp" } else { "esp" }].is_object());
        let rendered = fs::read_to_string(root.join("report.md")).unwrap();
        assert!(rendered.contains(if two_stage {
            "RESP"
        } else {
            "Electrostatic-potential charges"
        }));
        cache_and_audit(&root);
        for entry in fs::read_dir(&root).unwrap() {
            fs::remove_file(entry.unwrap().path()).unwrap();
        }
        fs::remove_dir(&root).unwrap();
    }
}
