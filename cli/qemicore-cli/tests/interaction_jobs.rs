//! Native retained-interaction JSON/TOML jobs without environment resources.
use qemicore::common::schema::job::JobSpec;
use serde_json::{Value, json};
use std::{fs, path::Path, process::Command};

const PROPERTIES: &[&str] = &[
    "energy",
    "resource",
    "polarizability",
    "gradient",
    "optimize",
    "frequencies",
];

#[path = "interaction_jobs/automatic.rs"]
mod automatic;
#[path = "interaction_jobs/charges.rs"]
mod charges;
#[path = "interaction_jobs/exports.rs"]
mod exports;
#[path = "interaction_jobs/frequencies.rs"]
mod frequencies;
#[path = "interaction_jobs/gradient.rs"]
mod gradient;
#[path = "interaction_jobs/optimization.rs"]
mod optimization;
#[path = "interaction_jobs/response.rs"]
mod response;

#[test]
fn standalone_capabilities_keep_verified_interaction_limits() {
    let completed = command(&std::env::temp_dir(), "2")
        .args(["capabilities", "--json"])
        .output()
        .unwrap();
    assert!(completed.status.success(), "{completed:?}");
    let document: Value = serde_json::from_slice(&completed.stdout).unwrap();
    let interaction = &document["retained_interaction"];
    assert_eq!(interaction["verification_in_progress"], false);
    assert_eq!(interaction["energy_verification_in_progress"], false);
    assert_eq!(interaction["same_interaction_scf_resource"], true);
    assert_eq!(interaction["resource_active_space"], true);
    assert_eq!(interaction["resource_active_space_open_shell"], false);
    assert_eq!(
        interaction["resource_active_space_selections"],
        json!(["window", "natural", "entropy", "avas"])
    );
    assert_eq!(interaction["resource_allocation"], true);
    assert_eq!(interaction["resource_allocation_max_df_thresholds"], 128);
    assert_eq!(interaction["resource_parallel_factory"], true);
    assert_eq!(interaction["resource_spectral"], true);
    assert_eq!(
        interaction["resource_spectral_methods"],
        json!(["HF", "RHF", "MP2"])
    );
    assert_eq!(interaction["resource_spectral_additional_threshold"], 0.0);
    assert_eq!(interaction["resource_sparsity"], true);
    assert_eq!(interaction["resource_sparsity_max_thresholds"], 64);
    assert_eq!(interaction["resource_sparsity_prunes_hamiltonian"], false);
    assert_eq!(interaction["reference_density_properties"], true);
    assert_eq!(
        interaction["reference_properties_verification_in_progress"],
        false
    );
    assert_eq!(interaction["property_max_electric_rank"], 4);
    let local = &interaction["reference_localization"];
    assert_eq!(local["schemes"], json!(["boys", "pipek-mezey"]));
    assert_eq!(local["methods"], json!(["HF", "RHF", "MP2"]));
    assert_eq!(
        local["frame"],
        "actual full occupied restricted SCF reference"
    );
    assert_eq!(
        local["starting_frame_hash"],
        "factorization.interaction.properties.occupied_orbitals_hash"
    );
    assert_eq!(local["open_shell"], false);
    assert_eq!(local["additional_scf"], false);
    assert_eq!(local["correlated_or_active_only_orbitals"], false);
    assert_eq!(
        local["self_consistent_corruption_requires_native_audit"],
        true
    );
    assert_eq!(local["global_optimum_certified"], false);
    assert_eq!(local["physical_accuracy_certified"], false);
    assert_eq!(local["external_resources_required"], false);
    assert_eq!(local["verification_in_progress"], false);
    assert_eq!(
        interaction["resource_parallel_factory_counts"],
        json!([1, 2, 3, 4])
    );
    assert_eq!(interaction["external_resources_required"], false);
    assert_eq!(
        interaction["kinds"],
        json!(["spectral", "thc", "automatic"])
    );
    assert_eq!(interaction["properties"], json!(PROPERTIES));
    assert_eq!(interaction["max_aos"], 128);
    assert_eq!(interaction["max_atoms"], 128);
    assert_eq!(interaction["same_interaction_scf_mp2"], true);
    assert_eq!(interaction["restricted_fno"], true);
    assert_eq!(interaction["unrestricted_fno"], false);
    assert_eq!(interaction["rohf_mp2"], false);
    assert_eq!(interaction["physical_accuracy_certified"], false);
    assert_eq!(interaction["thc_rank_search"], true);
    assert_eq!(
        interaction["thc_rank_search_verification_in_progress"],
        false
    );
    assert_eq!(
        interaction["thc_rank_search_requires_full_overlap_rank"],
        true
    );
    assert_eq!(interaction["automatic_interaction_family_selection"], true);
    assert_eq!(
        interaction["automatic_family_verification_in_progress"],
        false
    );
    let family = &interaction["automatic_family"];
    assert_eq!(family["objective"], "logical_toffolis");
    assert_eq!(family["max_candidates"], 128);
    assert_eq!(family["properties"], json!(["resource"]));
    assert_eq!(family["requires_full_overlap_rank"], true);
    assert_eq!(
        family["cache_validation"],
        "complete-native-candidate-replay"
    );
}

#[test]
fn retained_rank_selection_is_standalone_and_auditable() {
    for (rank, target, selected, met) in
        [(3, 100., 2, true), (3, 1e-8, 3, true), (2, 1e-12, 2, false)]
    {
        let root = std::env::temp_dir().join(format!(
            "qemicore-rank-cli-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir(&root).unwrap();
        let mut wire = serde_json::to_value(
            JobSpec::from_toml(include_str!(
                "../../../doc/examples/shared-interaction-rank.toml"
            ))
            .unwrap(),
        )
        .unwrap();
        wire["engine"]["interaction"]["rank"] = json!(rank);
        wire["engine"]["interaction"]["replacement_target_ha"] = json!(target);
        let spec: JobSpec = serde_json::from_value(wire.clone()).unwrap();
        fs::write(root.join("request.json"), wire.to_string()).unwrap();
        fs::write(root.join("request.toml"), spec.to_toml().unwrap()).unwrap();
        fresh_threads(&root);
        let actual = result(&root);
        let search = &actual["factorization"]["interaction"]["selection"]["rank_search"];
        assert_eq!(search["selected_rank"], selected);
        assert_eq!(search["met"], met);
        let cost = actual["resource"]["encodings"]
            .as_array()
            .unwrap()
            .iter()
            .find(|row| row["encoding"] == "tensor-hypercontraction")
            .unwrap();
        assert_eq!(cost["rank"], selected);
        assert!(
            fs::read_to_string(root.join("report.md"))
                .unwrap()
                .contains("Full canonical overlap rank search")
        );
        cache_and_audit(&root);
        for entry in fs::read_dir(&root).unwrap() {
            fs::remove_file(entry.unwrap().path()).unwrap();
        }
        fs::remove_dir(&root).unwrap();
    }
}

#[test]
fn spectral_and_thc_jobs_are_standalone_thread_identical_and_auditable() {
    for (thc, resources, selection) in [
        (false, false, None),
        (true, false, None),
        (false, true, None),
        (true, true, None),
        (false, true, Some("window")),
        (true, true, Some("window")),
        (false, true, Some("natural")),
        (true, true, Some("natural")),
        (false, true, Some("entropy")),
        (true, true, Some("entropy")),
        (false, true, Some("avas")),
        (true, true, Some("avas")),
    ] {
        let root = std::env::temp_dir().join(format!(
            "qemicore-interaction-cli-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir(&root).unwrap();
        let mut wire = serde_json::to_value(
            JobSpec::from_toml(include_str!(
                "../../../doc/examples/shared-interaction.toml"
            ))
            .unwrap(),
        )
        .unwrap();
        if thc {
            wire["engine"]["interaction"] =
                json!({"kind":"thc","cholesky_threshold":1e-12,"rank":3,"max_iterations":0});
        }
        if resources {
            wire["task"]["prop"] = json!("resource");
        }
        if let Some(selection) = selection {
            wire["mol"]["geom"] = json!("O 0 0 0\nH 0 -0.757 0.587\nH 0 0.757 0.587");
            if thc {
                wire["engine"]["interaction"]["rank"] = json!(28);
            }
            wire["task"]["active_space"] = match selection {
                "avas" => json!({"selection":"avas","atomic_orbitals":["O p"],"threshold":0.2}),
                "entropy" => json!({"selection":"entropy","threshold":0.1}),
                name => json!({"selection":name,"electrons":2,"orbitals":2}),
            };
        }
        let spec: JobSpec = serde_json::from_value(wire.clone()).unwrap();
        fs::write(root.join("request.json"), wire.to_string()).unwrap();
        fs::write(root.join("request.toml"), spec.to_toml().unwrap()).unwrap();
        fresh_threads(&root);
        if resources {
            let result = result(&root);
            assert!(result["resource"].is_object());
            assert_eq!(
                result["factorization"]["interaction"]["resource"]["frame"],
                "restricted"
            );
            if let Some(selection) = selection {
                assert_eq!(result["resource"]["active_space"]["selection"], selection);
                assert!(result["factorization"]["interaction"]["resource"]["active"].is_object());
            }
        }
        cache_and_audit(&root);
        for entry in fs::read_dir(&root).unwrap() {
            fs::remove_file(entry.unwrap().path()).unwrap();
        }
        fs::remove_dir(&root).unwrap();
    }
}

fn command(root: &Path, threads: &str) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_qemicore"));
    command
        .current_dir(root)
        .env_clear()
        .env("PATH", "")
        .env("TMPDIR", root)
        .env("RAYON_NUM_THREADS", threads);
    command
}

#[test]
fn retained_allocations_are_standalone_and_auditable() {
    for thc in [false, true] {
        for active in [false, true] {
            for uniform in [false, true] {
                let root = std::env::temp_dir().join(format!(
                    "qemicore-allocation-cli-{}-{}-{thc}-{active}-{uniform}",
                    std::process::id(),
                    std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .unwrap()
                        .as_nanos()
                ));
                fs::create_dir(&root).unwrap();
                let mut wire = serde_json::to_value(
                    JobSpec::from_toml(include_str!(
                        "../../../doc/examples/shared-interaction-active.toml"
                    ))
                    .unwrap(),
                )
                .unwrap();
                if !active {
                    wire["task"].as_object_mut().unwrap().remove("active_space");
                }
                if thc {
                    wire["engine"]["interaction"] = json!({"kind":"thc","cholesky_threshold":1e-12,"rank":28,"max_iterations":0});
                }
                wire["task"]["encoding"] = allocation_controls(uniform);
                let spec: JobSpec = serde_json::from_value(wire.clone()).unwrap();
                fs::write(root.join("request.json"), wire.to_string()).unwrap();
                fs::write(root.join("request.toml"), spec.to_toml().unwrap()).unwrap();
                fresh_threads(&root);
                let result = result(&root);
                assert!(result["resource"]["df_allocation"]["candidates"].is_array());
                assert!(result["resource"]["encodings"][0]["allocation"]["candidates"].is_array());
                cache_and_audit(&root);
                for entry in fs::read_dir(&root).unwrap() {
                    fs::remove_file(entry.unwrap().path()).unwrap();
                }
                fs::remove_dir(&root).unwrap();
            }
        }
    }
}

fn allocation_controls(uniform: bool) -> Value {
    let mut controls = json!({
        "sf_allocation":{"algorithm_target_ha":1.0,"min_bits":14,"max_bits":15},
        "df_allocation":{"algorithm_target_ha":1.0,"thresholds_ha":[0.0,0.01],"min_bits":14,"max_bits":15,
            "min_rotation_bits":14,"max_rotation_bits":15}
    });
    if uniform {
        let window = json!({"min_root_bits":14,"max_root_bits":14,
            "min_conditional_bits":14,"max_conditional_bits":15});
        controls["sf_allocation"]["uniform_preparation"] = window.clone();
        controls["df_allocation"]["uniform_preparation"] = window;
    }
    controls
}

#[test]
fn retained_parallel_factories_are_standalone_and_auditable() {
    for thc in [false, true] {
        for active in [false, true] {
            let root = std::env::temp_dir().join(format!(
                "qemicore-factory-cli-{}-{thc}-{active}-{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
            fs::create_dir(&root).unwrap();
            let mut wire = serde_json::to_value(
                JobSpec::from_toml(include_str!(
                    "../../../doc/examples/shared-interaction-active.toml"
                ))
                .unwrap(),
            )
            .unwrap();
            if !active {
                wire["task"].as_object_mut().unwrap().remove("active_space");
            }
            if thc {
                wire["engine"]["interaction"] =
                    json!({"kind":"thc","cholesky_threshold":1e-12,"rank":28,"max_iterations":0});
            }
            wire["task"]["encoding"] = allocation_controls(true);
            wire["task"]["encoding"]["parallel_factory"] = json!({"factories":3});
            let spec: JobSpec = serde_json::from_value(wire.clone()).unwrap();
            fs::write(root.join("request.json"), wire.to_string()).unwrap();
            fs::write(root.join("request.toml"), spec.to_toml().unwrap()).unwrap();
            fresh_threads(&root);
            for row in result(&root)["resource"]["encodings"].as_array().unwrap() {
                assert_eq!(row["parallel_factory"]["controls"]["factories"], 3);
                assert!(row["factory"].is_object());
            }
            cache_and_audit(&root);
            for entry in fs::read_dir(&root).unwrap() {
                fs::remove_file(entry.unwrap().path()).unwrap();
            }
            fs::remove_dir(&root).unwrap();
        }
    }
}

#[test]
fn retained_spectral_diagnostics_are_standalone_and_auditable() {
    for thc in [false, true] {
        for active in [false, true] {
            for roots in [1, 3] {
                let root = std::env::temp_dir().join(format!(
                    "qemicore-spectral-cli-{}-{thc}-{active}-{roots}-{}",
                    std::process::id(),
                    std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .unwrap()
                        .as_nanos()
                ));
                fs::create_dir(&root).unwrap();
                let mut wire = serde_json::to_value(
                    JobSpec::from_toml(include_str!(
                        "../../../doc/examples/shared-interaction-active.toml"
                    ))
                    .unwrap(),
                )
                .unwrap();
                if !active {
                    wire["task"].as_object_mut().unwrap().remove("active_space");
                    wire["mol"]["geom"] = json!("H 0 0 0\nH 0 0 0.74");
                }
                if thc {
                    wire["engine"]["interaction"] = json!({"kind":"thc","cholesky_threshold":1e-12,"rank":if active {28} else {3},"max_iterations":0});
                }
                wire["task"]["encoding"] = allocation_controls(true);
                wire["task"]["encoding"]["parallel_factory"] = json!({"factories":2});
                wire["task"]["spectral"] =
                    json!({"roots":roots,"max_subspace":4,"residual_tolerance_ha":1e-11});
                let spec: JobSpec = serde_json::from_value(wire.clone()).unwrap();
                fs::write(root.join("request.json"), wire.to_string()).unwrap();
                fs::write(root.join("request.toml"), spec.to_toml().unwrap()).unwrap();
                fresh_threads(&root);
                let result = result(&root);
                let info = &result["resource"]["spectral"];
                assert_eq!(info["alpha_electrons"], 1);
                assert_eq!(info["beta_electrons"], 1);
                assert_eq!(info["factor_threshold"], 0.0);
                assert_eq!(info["stop"], "residual_converged");
                assert!(
                    fs::read_to_string(root.join("report.md"))
                        .unwrap()
                        .contains("zero additional requested spectral threshold")
                );
                cache_and_audit(&root);
                for entry in fs::read_dir(&root).unwrap() {
                    fs::remove_file(entry.unwrap().path()).unwrap();
                }
                fs::remove_dir(&root).unwrap();
            }
        }
    }
}

#[test]
fn retained_sparsity_profiles_are_standalone_and_auditable() {
    for thc in [false, true] {
        for active in [false, true] {
            let root = std::env::temp_dir().join(format!(
                "qemicore-sparsity-cli-{}-{thc}-{active}-{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
            fs::create_dir(&root).unwrap();
            let mut wire = serde_json::to_value(
                JobSpec::from_toml(include_str!(
                    "../../../doc/examples/shared-interaction-active.toml"
                ))
                .unwrap(),
            )
            .unwrap();
            if !active {
                wire["task"].as_object_mut().unwrap().remove("active_space");
                wire["mol"]["geom"] = json!("H 0 0 0\nH 0 0 0.74");
            }
            if thc {
                wire["engine"]["interaction"] = json!({"kind":"thc",
                    "cholesky_threshold":1e-12,"rank":if active {28} else {3},"max_iterations":0});
            }
            wire["task"]["encoding"] = allocation_controls(true);
            wire["task"]["encoding"]["parallel_factory"] = json!({"factories":2});
            wire["task"]["spectral"] = json!({"roots":3,"max_subspace":4});
            wire["task"]["sparsity"] = json!({"thresholds_ha":[100.0,0.1,0.0],"max_entries":20});
            let spec: JobSpec = serde_json::from_value(wire.clone()).unwrap();
            fs::write(root.join("request.json"), wire.to_string()).unwrap();
            fs::write(root.join("request.toml"), spec.to_toml().unwrap()).unwrap();
            fresh_threads(&root);
            let result = result(&root);
            let info = &result["resource"]["sparsity"];
            assert_eq!(info["source"], "factor-reconstructed-mo");
            assert_eq!(info["orbitals"], 2);
            assert_eq!(info["one_body"]["entries"], 4);
            assert_eq!(info["two_body"]["entries"], 16);
            assert_eq!(info["settings"]["thresholds_ha"], json!([0.0, 0.1, 100.0]));
            assert!(
                fs::read_to_string(root.join("report.md"))
                    .unwrap()
                    .contains("No coefficient is pruned")
            );
            cache_and_audit(&root);
            for entry in fs::read_dir(&root).unwrap() {
                fs::remove_file(entry.unwrap().path()).unwrap();
            }
            fs::remove_dir(&root).unwrap();
        }
    }
}

#[test]
fn retained_reference_properties_are_standalone_and_auditable() {
    for thc in [false, true] {
        for method in ["RHF", "UHF", "ROHF", "ROHF-davidson"] {
            let root = std::env::temp_dir().join(format!(
                "qemicore-reference-properties-cli-{}-{thc}-{method}-{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
            fs::create_dir(&root).unwrap();
            let open = method != "RHF";
            let mut wire = json!({
                "mol":{"geom":"H 0 0 0\nH 0 0 0.85\nH 0 0 1.8","charge":i32::from(!open),"mult":if open {2} else {1}},
                "method":{"method":if method=="ROHF-davidson" {"ROHF"} else {method},"basis":"STO-3G"},
                "task":{"prop":"energy"},
                "engine":{"convergence":1e-10,"max_iterations":256,"stability":{"mode":"off"},
                    "interaction":if thc {json!({"kind":"thc","cholesky_threshold":1e-12,"rank":6,"max_iterations":0})}
                        else {json!({"kind":"spectral","cholesky_threshold":1e-12,"spectral_threshold":0.02})}}
            });
            if method == "ROHF-davidson" {
                wire["engine"]["rohf_convention"] = json!("davidson");
            }
            let spec: JobSpec = serde_json::from_value(wire.clone()).unwrap();
            fs::write(root.join("request.json"), wire.to_string()).unwrap();
            fs::write(root.join("request.toml"), spec.to_toml().unwrap()).unwrap();
            fresh_threads(&root);
            let result = result(&root);
            let binding = &result["factorization"]["interaction"]["properties"];
            assert_eq!(binding["atoms"], 3);
            assert_eq!(binding["failures"], json!([]));
            assert_eq!(result["props"]["mulliken"].as_array().unwrap().len(), 3);
            assert_eq!(result["props"]["spin"].is_array(), open);
            assert!(result["props"]["hexadecapole"]["au"].is_array());
            assert!(
                fs::read_to_string(root.join("report.md"))
                    .unwrap()
                    .contains("full retained SCF reference density")
            );
            cache_and_audit(&root);
            for entry in fs::read_dir(&root).unwrap() {
                fs::remove_file(entry.unwrap().path()).unwrap();
            }
            fs::remove_dir(&root).unwrap();
        }
    }
}

fn fresh_threads(root: &Path) {
    let mut previous = None;
    let mut identity = None;
    for (index, threads) in ["1", "2", "8"].into_iter().enumerate() {
        let request = if index == 1 {
            "request.toml"
        } else {
            "request.json"
        };
        let planned = command(root, threads)
            .args(["plan", "--request", request])
            .output()
            .unwrap();
        assert!(planned.status.success(), "{planned:?}");
        let plan: Value = serde_json::from_slice(&planned.stdout).unwrap();
        if let Some(old) = identity.replace(plan["run_id"].clone()) {
            assert_eq!(old, plan["run_id"]);
        }
        let ran = command(root, threads)
            .args([
                "run",
                "--request",
                request,
                "--output",
                "result.json",
                "--report",
                "report.md",
            ])
            .output()
            .unwrap();
        assert!(ran.status.success(), "{ran:?}");
        let result = result(root);
        assert_ne!(result["status"], "fail");
        assert_eq!(result["run"]["id"], plan["run_id"]);
        assert_eq!(result["run"]["engine"], "native-md/shared-interaction");
        assert_eq!(
            result["factorization"]["interaction"]["retained_hash"]
                .as_str()
                .unwrap()
                .len(),
            64
        );
        assert!(!result["unc"]["omitted"].as_array().unwrap().is_empty());
        let values = (
            result["energy"].clone(),
            result["diag"].clone(),
            result["correlation"].clone(),
            result["factorization"].clone(),
            result["resource"].clone(),
            result["props"].clone(),
            result["gradient"].clone(),
            result["opt"].clone(),
            result["freq"].clone(),
            result["thermo"].clone(),
        );
        if let Some(old) = previous.replace(values.clone()) {
            assert_eq!(old, values);
        }
    }
    let report = fs::read_to_string(root.join("report.md")).unwrap();
    assert!(report.contains("Retained SCF/correlation interaction"));
    assert!(report.contains("not molecular energy error bounds"));
}

fn cache_and_audit(root: &Path) {
    for i in 0..3 {
        let mut run = command(root, "2");
        run.args([
            "run",
            "--request",
            "request.json",
            "--output",
            "result.json",
            "--store",
            "results.qdb",
        ]);
        if i == 2 {
            run.arg("--verify-cache");
        }
        let completed = run.output().unwrap();
        assert!(completed.status.success(), "{completed:?}");
        let result = result(root);
        if i == 1 {
            assert_eq!(result["run"]["cached"], true);
        }
        if i == 2 {
            assert_eq!(result["cache_audit"]["outcome"], "matched");
            assert_eq!(
                result["cache_audit"]["cached_digest"],
                result["cache_audit"]["recomputed_digest"]
            );
        }
    }
}

fn result(root: &Path) -> Value {
    serde_json::from_slice(&fs::read(root.join("result.json")).unwrap()).unwrap()
}
