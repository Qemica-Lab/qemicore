//! Ordinary plan/run commands for native periodic point-charge jobs.
use serde_json::{Value, json};
use std::{fs, path::Path, process::Command};
#[path = "periodic_run/automatic.rs"]
mod automatic;
#[path = "periodic_run/basis.rs"]
mod basis;
#[path = "periodic_run/fitting.rs"]
mod fitting;

fn assert_primitive_result(result: &Value, plan: &Value, threads: &str) {
    assert_eq!(result["status"], "warn");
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
        assert!(result["cache_audit"]["cached_digest"].as_str().is_some());
    }
    assert_eq!(result["run"]["id"], plan["run_id"]);
    assert_eq!(result["cell"]["sites"].as_array().unwrap().len(), 2);
    assert_eq!(result["cell"]["ewald"]["charges_e"], json!([1., -1.]));
    let diagnostic = &result["cell"]["symmetry"];
    assert_eq!(diagnostic["point_group"]["symbol"], "m-3m");
    assert_eq!(diagnostic["primitive"]["multiplicity"], 2);
    assert_eq!(diagnostic["primitive"]["mapping"], json!([0, 0]));
    assert_eq!(
        diagnostic["primitive"]["sites"].as_array().unwrap().len(),
        1
    );
}

fn assert_conventional_result(result: &Value, conventional: bool) {
    let diagnostic = &result["cell"]["symmetry"];
    if conventional {
        let c = &diagnostic["conventional"];
        assert_eq!(c["centering"], "I");
        assert_eq!(c["index"], 2);
        assert_eq!(c["sites"].as_array().unwrap().len(), 2);
        assert_eq!(c["operations"].as_array().unwrap().len(), 96);
        assert_eq!(
            c["source_primitive_hash"],
            diagnostic["primitive"]["crystal_hash"]
        );
        assert_eq!(
            c["sources"],
            json!([
                {"primitive_site":0,"centering_index":0},
                {"primitive_site":0,"centering_index":1}
            ])
        );
        assert_eq!(diagnostic["operations"].as_array().unwrap().len(), 48);
    } else {
        assert!(diagnostic.get("conventional").is_none());
    }
}

fn assert_toml_plan(root: &Path, value: &Value, plan: &Value, mut command: Command) {
    let toml = root.join("request.toml");
    let spec = qemicore::common::schema::job::JobSpec::from_json(&value.to_string()).unwrap();
    fs::write(&toml, spec.to_toml().unwrap()).unwrap();
    let planned_toml = command
        .args(["plan", "--request"])
        .arg(&toml)
        .output()
        .unwrap();
    assert!(planned_toml.status.success(), "{planned_toml:?}");
    assert_eq!(
        serde_json::from_slice::<Value>(&planned_toml.stdout).unwrap()["run_id"],
        plan["run_id"]
    );
}

#[test]
fn standalone_primitive_diagnostics_keep_ewald_and_survive_audited_cache() {
    standalone_symmetry(false, false);
}

#[test]
fn standalone_conventional_diagnostics_keep_ewald_and_survive_audited_cache() {
    standalone_symmetry(true, false);
}

#[test]
fn standalone_hall_wyckoff_diagnostics_keep_ewald_and_survive_audited_cache() {
    standalone_symmetry(true, true);
}

fn assert_space_group_result(result: &Value, requested: bool) {
    let diagnostic = &result["cell"]["symmetry"];
    if !requested {
        assert!(diagnostic.get("space_group").is_none());
        return;
    }
    let sg = &diagnostic["space_group"];
    assert_eq!(sg["international_number"], 229);
    assert_eq!(sg["selected"]["hall_index"], 529);
    assert_eq!(
        sg["source_conventional_hash"],
        diagnostic["conventional"]["crystal_hash"]
    );
    assert_eq!(
        sg["vectors_bohr"],
        diagnostic["conventional"]["vectors_bohr"]
    );
    assert_eq!(sg["operations"].as_array().unwrap().len(), 96);
    assert_eq!(sg["sites"].as_array().unwrap().len(), 2);
    let labels = sg["wyckoff"].as_array().unwrap();
    assert_eq!(labels.len(), 2);
    for (i, label) in labels.iter().enumerate() {
        assert_eq!(label["multiplicity"], 2);
        assert_eq!(label["equivalent_site"], 0);
        assert_eq!(label["source"], diagnostic["conventional"]["sources"][i]);
    }
    assert_eq!(labels[0]["letter"], labels[1]["letter"]);
    assert_eq!(sg["hall_data_blake3"].as_str().unwrap().len(), 64);
    assert_eq!(sg["wyckoff_data_blake3"].as_str().unwrap().len(), 64);
}

fn symmetry_request(conventional: bool, space_group: bool) -> Value {
    let mut value = json!({
        "mol":{"geom":"centered\n1\n2 0 0\n0 2 0\n0 0 2\nNa\n2\nDirect\n0 0 0\n.5 .5 .5\n","format":"poscar"},
        "method":{"method":"EWALD","basis":"none"},
        "cell":{"periodic":[true,true,true],"charges_e":[1,-1],
            "ewald":{"screening_length_bohr":1,"real_cutoff_bohr":6,"reciprocal_cutoff_hartree":12,"charge_policy":"require_neutral","max_real_trials":1_000_000,"max_reciprocal_trials":1_000_000},
            "symmetry":{"tolerance_bohr":1e-7,"primitive":true,"max_vector_trials":1_000_000,"max_rotation_trials":1_000_000,"max_site_tests":100_000}}
    });
    if conventional {
        value["cell"]["symmetry"]["conventional"] = json!({
            "relative_metric_tolerance":1e-10,"max_niggli_steps":10000,
            "max_plane_steps":10000,"site_tolerance_bohr":1e-9,
            "max_matching_steps":1_000_000_000
        });
    }
    if space_group {
        value["cell"]["symmetry"]["space_group"] = json!({
            "origin_tolerance_fractional":1e-10,"max_origin_candidates":2_000_000,
            "max_origin_pair_tests":2_000_000_000_u64,"point_tolerance_fractional":1e-10,
            "max_point_pair_tests":1_000_000,"max_projector_tests":100_000,
            "cartesian_tolerance_bohr":1e-9,"max_validation_steps":1_000_000_000_u64,
            "max_site_tests":1_000_000,"max_permutation_products":10_000_000
        });
    }
    value
}

fn standalone_symmetry(conventional: bool, space_group: bool) {
    // Three tests share this helper and one process; the clock alone does not
    // separate their directories when they start in the same tick.
    let root = std::env::temp_dir().join(format!(
        "qemicore-periodic-symmetry-cli-{conventional}-{space_group}-{}-{}",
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
    let value = symmetry_request(conventional, space_group);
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
    let mut reference = None;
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
        assert_primitive_result(&result, &plan, threads);
        assert_conventional_result(&result, conventional);
        assert_space_group_result(&result, space_group);
        if let Some(first) = &reference {
            assert_eq!(&result["cell"], first);
        } else {
            reference = Some(result["cell"].clone());
        }
    }
    let report_text = fs::read_to_string(&report).unwrap();
    assert!(report_text.contains("separate primitive basis"));
    assert!(report_text.contains("not point-charge"));
    assert_eq!(
        report_text.contains("Separate conventional basis"),
        conventional
    );
    assert_eq!(
        report_text.contains("Selected reference space group"),
        space_group
    );
    assert_toml_plan(&root, &value, &plan, command("2"));
    let caps = command("2")
        .args(["capabilities", "--json"])
        .output()
        .unwrap();
    assert!(caps.status.success(), "{caps:?}");
    assert_eq!(
        serde_json::from_slice::<Value>(&caps.stdout).unwrap()["periodic"]["symmetry"]["request"],
        "cell.symmetry"
    );
    // Every file is owned by this unique test directory, including SQLite sidecars.
    for entry in fs::read_dir(&root).unwrap() {
        fs::remove_file(entry.unwrap().path()).unwrap();
    }
    fs::remove_dir(&root).unwrap();
}

#[test]
fn standalone_periodic_plan_run_report_and_toml_share_the_native_job() {
    let root = std::env::temp_dir().join(format!(
        "qemicore-periodic-cli-{}-{}",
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
    fs::write(&request,json!({"mol":{"geom":"salt\n1\n2 0 0\n0 2 0\n0 0 2\nNa Cl\n1 1\nDirect\n0 0 0\n.5 .5 .5\n","format":"poscar"},"method":{"method":"EWALD","basis":"none"},"cell":{"periodic":[true,true,true],"charges_e":[1,-1],"ewald":{"screening_length_bohr":1,"real_cutoff_bohr":6,"reciprocal_cutoff_hartree":12,"charge_policy":"require_neutral","max_real_trials":1_000_000,"max_reciprocal_trials":1_000_000}}}).to_string()).unwrap();
    let command = || {
        let mut c = Command::new(env!("CARGO_BIN_EXE_qemicore"));
        c.current_dir(&root)
            .env_clear()
            .env("PATH", root.join("no-executables"))
            .env("RAYON_NUM_THREADS", "2");
        c
    };
    let planned = command()
        .args(["plan", "--request"])
        .arg(&request)
        .output()
        .unwrap();
    assert!(planned.status.success(), "{planned:?}");
    let plan: Value = serde_json::from_slice(&planned.stdout).unwrap();
    let completed = command()
        .args(["run", "--request"])
        .arg(&request)
        .arg("--output")
        .arg(&output)
        .arg("--report")
        .arg(&report)
        .output()
        .unwrap();
    assert!(completed.status.success(), "{completed:?}");
    let result: Value = serde_json::from_slice(&fs::read(&output).unwrap()).unwrap();
    assert_eq!(result["run"]["id"], plan["run_id"]);
    assert_eq!(result["run"]["engine"], "native-ewald");
    assert_eq!(result["status"], "warn");
    assert!(result["energy"]["total"].as_f64().unwrap().is_finite());
    assert!(result["energy"]["scf"].is_null());
    assert_eq!(result["cell"]["ewald"]["charges_e"], json!([1., -1.]));
    let stress = &result["cell"]["ewald"]["stress"];
    assert_eq!(stress["algorithm"], "native-ewald-strain-v1");
    assert_eq!(
        stress["convention"],
        "positive_dE_dstrain_over_volume_fixed_fractional"
    );
    assert!(
        stress["pressure_hartree_per_bohr3"]
            .as_f64()
            .unwrap()
            .is_finite()
    );
    assert_eq!(
        stress["tensor_hartree_per_bohr3"].as_array().unwrap().len(),
        3
    );
    assert_eq!(result["cell"]["sites"].as_array().unwrap().len(), 2);
    assert_eq!(result["unc"]["omitted"].as_array().unwrap().len(), 1);
    let text = fs::read_to_string(&report).unwrap();
    assert!(text.contains("not estimated"));
    assert!(text.contains("Point-charge cell stress"));
    assert!(text.contains("excludes electronic and kinetic"));
    assert!(!text.contains("| E(scf)"));
    let s =
        qemicore::common::schema::job::JobSpec::from_json(&fs::read_to_string(&request).unwrap())
            .unwrap();
    let toml = root.join("job.toml");
    fs::write(&toml, s.to_toml().unwrap()).unwrap();
    let planned_toml = command()
        .args(["plan", "--request"])
        .arg(&toml)
        .output()
        .unwrap();
    assert!(planned_toml.status.success(), "{planned_toml:?}");
    assert_eq!(
        serde_json::from_slice::<Value>(&planned_toml.stdout).unwrap()["run_id"],
        plan["run_id"]
    );
    for file in [&request, &output, &report, &toml] {
        fs::remove_file(file).unwrap();
    }
    fs::remove_dir(&root).unwrap();
}

fn assert_kmesh_result(result: &Value, plan: &Value, threads: &str) {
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
    assert_eq!(result["cell"]["ewald"]["charges_e"], json!([1., -1.]));
    // The fcc lattice has eight special points on a 4 x 4 x 4 Gamma mesh.
    let mesh = &result["cell"]["kmesh"];
    assert_eq!(mesh["mesh_schema"], "kmesh/0.1");
    assert_eq!(mesh["full_points"], 64);
    assert_eq!(mesh["operations"], 48);
    let points = mesh["points"].as_array().unwrap();
    assert_eq!(points.len(), 8);
    assert_eq!(
        points
            .iter()
            .map(|p| p["multiplicity"].as_u64().unwrap())
            .sum::<u64>(),
        64
    );
    assert_eq!(mesh["full_to_irreducible"].as_array().unwrap().len(), 64);
    assert_eq!(mesh["mesh_hash"].as_str().unwrap().len(), 64);
}

fn assert_kmesh_capabilities(caps: &Value) {
    assert_eq!(caps["periodic"]["kmesh"]["request"], "cell.kmesh");
    assert_eq!(caps["periodic"]["kmesh"]["electronic_sampling"], false);
    let registry = &caps["periodic"]["pseudopotentials"];
    assert_eq!(registry["elements"].as_array().unwrap().len(), 18);
    assert_eq!(registry["format"], "qemicore-pseudo/0.1");
    assert!(
        registry["consumed_by"]
            .as_str()
            .unwrap()
            .contains("plane-wave engine")
    );
}

// Shifting every axis of the even Monkhorst-Pack mesh back by its half step
// spells the example's own Gamma-centred mesh: the same job, planned under the
// same identity and resolved to the same request.
fn assert_respelled_plan(root: &Path, example: &str, plan: &Value, mut command: Command) {
    let respelled = root.join("respelled.toml");
    let shift = "half_shift = [false, false, false]";
    assert!(example.contains(shift));
    fs::write(
        &respelled,
        example
            .replace("centering = \"gamma\"", "centering = \"monkhorst_pack\"")
            .replace(shift, "half_shift = [true, true, true]"),
    )
    .unwrap();
    let planned = command
        .args(["plan", "--request"])
        .arg(&respelled)
        .output()
        .unwrap();
    assert!(planned.status.success(), "{planned:?}");
    let same: Value = serde_json::from_slice(&planned.stdout).unwrap();
    assert_eq!(same["run_id"], plan["run_id"]);
    assert_eq!(same["spec"]["cell"]["kmesh"], plan["spec"]["cell"]["kmesh"]);
    assert_eq!(same["spec"]["cell"]["kmesh"]["centering"], "gamma");
}

#[test]
fn standalone_kmesh_example_reduces_by_detected_symmetry_and_survives_audited_cache() {
    let root = std::env::temp_dir().join(format!(
        "qemicore-periodic-kmesh-cli-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir(&root).unwrap();
    let request = root.join("request.toml");
    let output = root.join("result.json");
    let report = root.join("report.md");
    let store = root.join("results.qdb");
    let example = include_str!("../../../doc/examples/periodic-kmesh.toml");
    fs::write(&request, example).unwrap();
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
    let mut reference = None;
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
        assert_kmesh_result(&result, &plan, threads);
        if let Some(first) = &reference {
            assert_eq!(&result["cell"], first);
        } else {
            reference = Some(result["cell"].clone());
        }
    }
    let report_text = fs::read_to_string(&report).unwrap();
    assert!(report_text.contains("## Reciprocal mesh diagnostic"));
    assert!(report_text.contains("`64` points reduce to `8` irreducible representatives"));
    assert!(report_text.contains("no electronic calculation samples these points"));

    // The even Monkhorst-Pack mesh the cubic group does not preserve fails by name.
    let incompatible = root.join("incompatible.toml");
    assert!(example.contains("centering = \"gamma\""));
    fs::write(
        &incompatible,
        example.replace("centering = \"gamma\"", "centering = \"monkhorst_pack\""),
    )
    .unwrap();
    let failed_output = root.join("failed.json");
    let failed = command("2")
        .args(["run", "--request"])
        .arg(&incompatible)
        .arg("--output")
        .arg(&failed_output)
        .output()
        .unwrap();
    assert!(!failed.status.success(), "{failed:?}");
    let mut said = String::from_utf8_lossy(&failed.stderr).into_owned();
    said.push_str(&String::from_utf8_lossy(&failed.stdout));
    if let Ok(document) = fs::read_to_string(&failed_output) {
        said.push_str(&document);
    }
    assert!(said.contains("does not preserve this grid/shift"), "{said}");

    assert_respelled_plan(&root, example, &plan, command("2"));

    let caps = command("2")
        .args(["capabilities", "--json"])
        .output()
        .unwrap();
    assert!(caps.status.success(), "{caps:?}");
    assert_kmesh_capabilities(&serde_json::from_slice(&caps.stdout).unwrap());
    // Every file is owned by this unique test directory, including SQLite sidecars.
    for entry in fs::read_dir(&root).unwrap() {
        fs::remove_file(entry.unwrap().path()).unwrap();
    }
    fs::remove_dir(&root).unwrap();
}
