//! Exercise standalone native commands without executables/data on PATH.

use std::{fs, process::Command};

#[test]
fn standalone_irc_retains_step_limited_trajectories() {
    let root = std::env::temp_dir().join(format!(
        "qemicore-irc-cli-{}-{}",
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
    fs::write(
        &request,
        serde_json::json!({
            "mol":{"geom":"H 0 0 0.03683\nH 0 0 0.95003\nH 0 0 1.86323","mult":2},
            "method":{"method":"UHF","basis":"STO-3G"},
            "task":{"prop":"irc"},
            "engine":{"irc":{"max_steps":2,"gradient_threshold":1e-12,"recompute_hessian":1,"complete_hessians":true,"endpoint_opt":{"max_cycles":1,"verify":true,"max_force":1e6,"rms_force":1e6}}}
        })
        .to_string(),
    )
    .unwrap();
    let completed = Command::new(env!("CARGO_BIN_EXE_qemicore"))
        .current_dir(&root)
        .env_clear()
        .env("PATH", root.join("no-executables"))
        .env("RAYON_NUM_THREADS", "2")
        .args(["run", "--request"])
        .arg(&request)
        .arg("--output")
        .arg(&output)
        .arg("--report")
        .arg(&report)
        .output()
        .unwrap();
    assert!(completed.status.success(), "{completed:?}");
    let document: serde_json::Value = serde_json::from_slice(&fs::read(&output).unwrap()).unwrap();
    assert!(
        document["warnings"]
            .as_array()
            .unwrap()
            .iter()
            .any(|w| w["code"] == "IRC_INCOMPLETE")
    );
    for direction in ["forward", "reverse"] {
        let end = &document["irc"][direction];
        assert_eq!(document["irc"]["recompute_hessian"], 1);
        assert_eq!(end["hessian_recomputations"], 1);
        assert_eq!(end["refinement"]["converged"], true);
        assert_eq!(end["refinement"]["cycles"], 0);
        assert_eq!(end["refinement"]["verification"]["imaginary"], 1);
        assert_eq!(end["refinement"]["verification"]["expected"], 0);
        let points = end["trajectory"].as_array().unwrap();
        assert_eq!(points.len(), 3);
        assert_eq!(document["irc"]["retain_hessians"], true);
        for point in points {
            let matrix = point["hessian"].as_array().unwrap();
            assert_eq!(matrix.len(), 9);
            assert!(matrix.iter().all(|row| row.as_array().unwrap().len() == 9));
        }
        assert_eq!(end["hessian_completions"], 1);
        for point in points {
            let gradient = point["gradient"].as_array().unwrap();
            assert_eq!(gradient.len(), 3);
            assert!(gradient.iter().all(|g| g.as_array().unwrap().len() == 3));
            assert!(
                gradient
                    .iter()
                    .flat_map(|g| g.as_array().unwrap())
                    .all(|v| v.as_f64().unwrap().is_finite())
            );
        }
        assert_eq!(end["reached_basin"], false);
        assert_eq!(points[0]["energy"], document["irc"]["transition_energy"]);
        assert_eq!(points[2]["geometry"], end["geometry"]);
        assert_eq!(points[2]["energy"], end["energy"]);
        assert_eq!(points[2]["arclength"], end["arclength"]);
        assert!(
            points
                .iter()
                .all(|p| p["gradient_norm"].as_f64().unwrap().is_finite())
        );
    }
    let rendered = fs::read_to_string(&report).unwrap();
    assert!(rendered.contains("Retained trajectory: `3` evaluated points"));
    assert!(rendered.contains("Hessian recomputation every `1`"));
    assert!(rendered.contains("Retained Cartesian Hessians: `3`"));
    assert!(rendered.contains("Cartesian energy gradients: `3` points in Eh/bohr"));
    assert!(rendered.contains("\"trajectory\""));
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn standalone_neb_prunes_images_without_external_executables() {
    let root = std::env::temp_dir().join(format!(
        "qemicore-neb-prune-cli-{}-{}",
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
    fs::write(&request, serde_json::json!({
        "mol":{"geom":"H 0 0 0\nH 0 0 0.712\nH 0 0 2.8","mult":2},
        "product":{"geom":"H 0 0 0\nH 0 0 2.088\nH 0 0 2.8","mult":2},
        "method":{"method":"UHF","basis":"STO-3G"},
        "task":{"prop":"neb"},
        "engine":{"neb":{"images":5,"max_iterations":3,"adaptive":{"max_images":5,"max_spacing":100.0,"prune":{"min_images":1,"min_spacing":10.0}}}}
    }).to_string()).unwrap();
    let completed = Command::new(env!("CARGO_BIN_EXE_qemicore"))
        .current_dir(&root)
        .env_clear()
        .env("PATH", root.join("no-executables"))
        .env("RAYON_NUM_THREADS", "2")
        .args(["run", "--request"])
        .arg(&request)
        .arg("--output")
        .arg(&output)
        .arg("--report")
        .arg(&report)
        .output()
        .unwrap();
    assert!(completed.status.success(), "{completed:?}");
    let document: serde_json::Value = serde_json::from_slice(&fs::read(&output).unwrap()).unwrap();
    assert!(document["error"].is_null());
    let band = &document["neb"];
    assert_eq!(band["images"].as_array().unwrap().len(), 5);
    assert_eq!(band["iterations"], 3);
    assert_eq!(band["adaptive"]["initial_images"], 5);
    assert_eq!(band["adaptive"]["insertions"], 0);
    assert_eq!(band["adaptive"]["prune"]["min_images"], 1);
    assert_eq!(band["adaptive"]["prune"]["min_spacing"], 10.0);
    assert_eq!(band["adaptive"]["prune"]["removals"], 2);
    for image in band["images"].as_array().unwrap() {
        assert!(image["energy"].as_f64().unwrap().is_finite());
        assert!(image["max_force"].as_f64().unwrap().is_finite());
    }
    assert!(
        fs::read_to_string(&report)
            .unwrap()
            .contains("Native image pruning: `2` removed")
    );
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn standalone_neb_inserts_images_without_external_executables() {
    run_adaptive_neb_cli(false);
}

#[test]
fn standalone_neb_refines_energy_gaps_without_external_executables() {
    run_adaptive_neb_cli(true);
}

fn run_adaptive_neb_cli(energy_aware: bool) {
    // Two tests share this helper and one process; the clock alone does not
    // separate their directories when they start in the same tick.
    let root = std::env::temp_dir().join(format!(
        "qemicore-neb-adaptive-cli-{energy_aware}-{}-{}",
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
    let mut adaptive = serde_json::json!({"max_images":3,"max_spacing":0.1});
    if energy_aware {
        adaptive["max_spacing"] = serde_json::json!(100.0);
        adaptive["max_energy_gap"] = serde_json::json!(1e-6);
    }
    fs::write(
        &request,
        serde_json::json!({
            "mol":{"geom":"H 0 0 0\nH 0 0 0.712\nH 0 0 2.8","mult":2},
            "product":{"geom":"H 0 0 0\nH 0 0 2.088\nH 0 0 2.8","mult":2},
            "method":{"method":"UHF","basis":"STO-3G"},
            "task":{"prop":"neb"},
            "engine":{"neb":{"images":1,"max_iterations":3,"adaptive":adaptive}}
        })
        .to_string(),
    )
    .unwrap();
    let completed = Command::new(env!("CARGO_BIN_EXE_qemicore"))
        .current_dir(&root)
        .env_clear()
        .env("PATH", root.join("no-executables"))
        .env("RAYON_NUM_THREADS", "2")
        .args(["run", "--request"])
        .arg(&request)
        .arg("--output")
        .arg(&output)
        .arg("--report")
        .arg(&report)
        .output()
        .unwrap();
    assert!(completed.status.success(), "{completed:?}");
    let document: serde_json::Value = serde_json::from_slice(&fs::read(&output).unwrap()).unwrap();
    let band = &document["neb"];
    assert_eq!(band["images"].as_array().unwrap().len(), 5);
    assert_eq!(band["iterations"], 3);
    let a = &band["adaptive"];
    assert_eq!(a["initial_images"], 1);
    assert_eq!(a["max_images"], 3);
    assert_eq!(a["insertions"], 2);
    assert_eq!(a["spacing_satisfied"], energy_aware);
    if energy_aware {
        assert_eq!(a["max_energy_gap"], 1e-6);
        assert_eq!(a["energy_gap_satisfied"], false);
        assert!(a["largest_energy_gap"].as_f64().unwrap() > 1e-6);
        assert!(
            fs::read_to_string(&report)
                .unwrap()
                .contains("Energy-aware insertion:")
        );
    }
    assert!(a["largest_spacing"].as_f64().unwrap() > 0.1);
    assert!(
        document["warnings"]
            .as_array()
            .unwrap()
            .iter()
            .any(|w| w["code"]
                == if energy_aware {
                    "NEB_ENERGY_GAP_UNRESOLVED"
                } else {
                    "NEB_SPACING_UNRESOLVED"
                })
    );
    for image in band["images"].as_array().unwrap() {
        assert!(image["energy"].as_f64().unwrap().is_finite());
        assert!(image["max_force"].as_f64().unwrap().is_finite());
    }
    assert!(
        fs::read_to_string(report)
            .unwrap()
            .contains("Geometric adaptive insertion:")
    );
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn standalone_neb_verifies_endpoint_hessians_without_external_executables() {
    let root = std::env::temp_dir().join(format!(
        "qemicore-neb-verify-cli-{}-{}",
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
    // An atom has no non-rigid modes; it still requires an actual Hessian check.
    fs::write(&request, serde_json::json!({
        "mol":{"geom":"He 0 0 0"},
        "product":{"geom":"He 0 0 1"},
        "method":{"method":"RHF","basis":"STO-3G"},
        "task":{"prop":"neb"},
        "engine":{"hessian_step":0.003,"neb":{"images":1,"max_iterations":1,"endpoint_opt":{"verify":true}}}
    }).to_string()).unwrap();
    let completed = Command::new(env!("CARGO_BIN_EXE_qemicore"))
        .current_dir(&root)
        .env_clear()
        .env("PATH", root.join("no-executables"))
        .env("RAYON_NUM_THREADS", "2")
        .args(["run", "--request"])
        .arg(&request)
        .arg("--output")
        .arg(&output)
        .arg("--report")
        .arg(&report)
        .output()
        .unwrap();
    assert!(completed.status.success(), "{completed:?}");
    let document: serde_json::Value = serde_json::from_slice(&fs::read(&output).unwrap()).unwrap();
    let endpoints = &document["neb"]["endpoint_opt"];
    assert_eq!(endpoints["settings"]["verify"], true);
    for name in ["reactant", "product"] {
        let end = &endpoints[name];
        assert_eq!(end["evaluations"], 1);
        assert_eq!(end["verification_evaluations"], 6);
        assert_eq!(end["optimization"]["converged"], true);
        assert_eq!(end["optimization"]["cycles"], 0);
        let v = &end["optimization"]["verification"];
        assert_eq!(v["imaginary"], 0);
        assert_eq!(v["expected"], 0);
        assert_eq!(v["step"], 0.003);
        assert_eq!(v["lowest_wavenumbers"], serde_json::json!([]));
    }
    let markdown = fs::read_to_string(report).unwrap();
    assert!(markdown.contains("Endpoint Hessian character:"));
    assert!(!markdown.contains("Hessian check skipped"));
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn standalone_neb_retains_endpoint_optimizations_without_external_executables() {
    let root = std::env::temp_dir().join(format!(
        "qemicore-neb-endpoints-cli-{}-{}",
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
    fs::write(
        &request,
        serde_json::json!({
            "mol":{"geom":"H 0 0 0\nH 0 0 0.9\nH 0 0 2.8","mult":2},
            "product":{"geom":"H 0 0 0\nH 0 0 1.9\nH 0 0 2.8","mult":2},
            "method":{"method":"UHF","basis":"STO-3G"}, "task":{"prop":"neb"},
            "engine":{"neb":{"images":1,"max_iterations":1,"endpoint_opt":{"max_cycles":1}}}
        })
        .to_string(),
    )
    .unwrap();
    let completed = Command::new(env!("CARGO_BIN_EXE_qemicore"))
        .current_dir(&root)
        .env_clear()
        .env("PATH", root.join("no-executables"))
        .env("RAYON_NUM_THREADS", "2")
        .args(["run", "--request"])
        .arg(&request)
        .arg("--output")
        .arg(&output)
        .arg("--report")
        .arg(&report)
        .output()
        .unwrap();
    assert!(completed.status.success(), "{completed:?}");
    let result: serde_json::Value = serde_json::from_slice(&fs::read(&output).unwrap()).unwrap();
    let endpoints = &result["neb"]["endpoint_opt"];
    assert_eq!(endpoints["settings"]["max_cycles"], 1);
    for name in ["reactant", "product"] {
        let endpoint = &endpoints[name];
        assert_eq!(endpoint["optimization"]["cycles"], 1);
        assert_eq!(endpoint["optimization"]["converged"], false);
        assert!(endpoint["evaluations"].as_u64().unwrap() >= 2);
        assert_eq!(endpoint["gradient"].as_array().unwrap().len(), 3);
        assert_ne!(
            endpoint["initial_geometry"],
            endpoint["optimization"]["geometry"]
        );
    }
    assert_eq!(
        result["warnings"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|w| w["code"] == "NEB_ENDPOINT_NOT_CONVERGED")
            .count(),
        2
    );
    assert_eq!(
        result["neb"]["images"][0]["geometry"],
        endpoints["reactant"]["optimization"]["geometry"]
    );
    let rendered = fs::read_to_string(report).unwrap();
    assert!(rendered.contains("Native RFO endpoint optimization"));
    assert!(rendered.contains("Cycle-limited endpoints remain in the band"));
    assert!(!rendered.contains("A climbing image converged at the top"));
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn standalone_frequencies_include_normal_mode_vectors() {
    let root = std::env::temp_dir().join(format!(
        "qemicore-modes-cli-{}-{}",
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
    fs::write(
        &request,
        serde_json::json!({
            "mol":{"geom":"H 0 0 0\nH 0 0 0.74"},
            "method":{"method":"RHF","basis":"STO-3G"},
            "task":{"prop":"frequencies"},
            "engine":{"ir_step":0.005,"raman_step":0.005,"raman_field":0.001,"thermo":{"frequency_scale":0.8,"zpe_scale":0.9,"thermal_scale":0.1,"entropy_scale":0.02,"masses_u":[2.0,2.0]}}
        })
        .to_string(),
    )
    .unwrap();
    let completed = Command::new(env!("CARGO_BIN_EXE_qemicore"))
        .current_dir(&root)
        .env_clear()
        .env("PATH", root.join("no-executables"))
        .env("RAYON_NUM_THREADS", "2")
        .args(["run", "--request"])
        .arg(&request)
        .arg("--output")
        .arg(&output)
        .arg("--report")
        .arg(&report)
        .output()
        .unwrap();
    assert!(completed.status.success(), "{completed:?}");
    let document: serde_json::Value = serde_json::from_slice(&fs::read(&output).unwrap()).unwrap();
    let normal = &document["freq"]["normal_modes"];
    let ir = &document["freq"]["infrared"];
    let raman = &document["freq"]["raman"];
    assert_eq!(raman["response"], "static-finite-field");
    assert_eq!(raman["field_au"], 0.001);
    assert_eq!(raman["scf_evaluations"], 12);
    assert_eq!(raman["polarizability_evaluations"], 2);
    assert!(raman["activities_angstrom4_u"][0].as_f64().unwrap() > 0.0);
    assert!((0.0..=0.75).contains(&raman["depolarization_ratios"][0].as_f64().unwrap()));
    assert_eq!(ir["dipole_evaluations"], 2);
    assert_eq!(ir["step_bohr"], 0.005);
    assert!(ir["intensities_km_mol"][0].as_f64().unwrap() < 1e-10);
    assert_eq!(normal["masses_u"], serde_json::json!([2.0, 2.0]));
    assert_eq!(document["thermo"]["masses_u"], normal["masses_u"]);
    assert_eq!(document["thermo"]["symmetry_number"], 2);
    assert_eq!(document["thermo"]["frequency_scale"], 0.8);
    assert_eq!(document["thermo"]["zpe_scale"], 0.9);
    assert_eq!(document["thermo"]["thermal_scale"], 0.1);
    assert_eq!(document["thermo"]["entropy_scale"], 0.02);
    assert_eq!(
        document["thermo"]["low_frequencies"]
            .as_array()
            .unwrap()
            .len(),
        1
    );
    assert!(
        (document["thermo"]["zero_point_energy"].as_f64().unwrap()
            - 0.9 * document["freq"]["zero_point_energy"].as_f64().unwrap())
        .abs()
            < 1e-14
    );
    assert_eq!(normal["symbols"], serde_json::json!(["H", "H"]));
    assert_eq!(normal["modes"].as_array().unwrap().len(), 1);
    assert_eq!(normal["geometry_bohr"].as_array().unwrap().len(), 2);
    let mode = &normal["modes"][0];
    let d = &mode["displacements"];
    assert!((d[0][2].as_f64().unwrap().abs() - std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-12);
    assert!((d[0][2].as_f64().unwrap() + d[1][2].as_f64().unwrap()).abs() < 1e-12);
    assert!(
        (mode["reduced_mass_u"].as_f64().unwrap() - normal["masses_u"][0].as_f64().unwrap()).abs()
            < 1e-12
    );
    let rendered = fs::read_to_string(&report).unwrap();
    assert!(rendered.contains("Normal-mode vectors") && rendered.contains("effective mass / u"));
    assert!(rendered.contains("User-supplied vibrational frequency scale: `0.8`"));
    assert!(rendered.contains("Independent zero-point-energy scale: `0.9`"));
    assert!(rendered.contains("Independent thermal vibrational frequency scale: `0.1`"));
    assert!(rendered.contains("Independent vibrational entropy frequency scale: `0.02`"));
    assert!(rendered.contains("Harmonic infrared intensities"));
    assert!(rendered.contains("Static harmonic Raman activities"));
    assert!(rendered.contains("`12` additional field-perturbed SCFs"));
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn standalone_hyperpolarizability_command_matches_plan_and_reports_limits() {
    let root = std::env::temp_dir().join(format!(
        "qemicore-beta-cli-{}-{}",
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
    fs::write(
        &request,
        serde_json::json!({
            "mol":{"geom":"O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587"},
            "method":{"method":"RHF","basis":"STO-3G"},
            "task":{"prop":"hyperpolarizability"},
            "engine":{"field":0.004,"convergence":1e-11}
        })
        .to_string(),
    )
    .unwrap();
    let command = || {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_qemicore"));
        cmd.current_dir(&root)
            .env_clear()
            .env("PATH", root.join("no-executables"))
            .env("RAYON_NUM_THREADS", "2");
        cmd
    };
    let planned = command()
        .args(["plan", "--request"])
        .arg(&request)
        .output()
        .unwrap();
    assert!(planned.status.success(), "{planned:?}");
    let plan: serde_json::Value = serde_json::from_slice(&planned.stdout).unwrap();
    assert_eq!(plan["spec"]["engine"]["field"], 0.004);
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
    let result: serde_json::Value = serde_json::from_slice(&fs::read(&output).unwrap()).unwrap();
    assert_eq!(plan["run_id"], result["run"]["id"]);
    assert_eq!(result["hyperpolarizability"]["evaluations"], 19);
    assert_eq!(result["hyperpolarizability"]["field_au"], 0.004);
    assert!(
        result["hyperpolarizability"]["au"][2][2][2]
            .as_f64()
            .unwrap()
            .abs()
            > 0.1
    );
    let rendered = fs::read_to_string(&report).unwrap();
    assert!(rendered.contains("Static first hyperpolarizability"));
    assert!(rendered.contains("xyz") && rendered.contains("1/F²"));
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn standalone_resource_encoding_command_preserves_plan_and_result_settings() {
    let root = std::env::temp_dir().join(format!(
        "qemicore-encoding-cli-{}-{}",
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
    let mut document = serde_json::json!({
        "mol":{"geom":"H 0 0 0\nH 0 0 0.74"},
        "method":{"method":"RHF","basis":"STO-3G"},
        "task":{"prop":"resource","encoding":{"coefficient_bits":12,"rotation_bits":20}},
        "engine":{"cholesky_threshold":1e-8}
    });
    fs::write(&request, document.to_string()).unwrap();
    let command = || {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_qemicore"));
        cmd.current_dir(&root)
            .env_clear()
            .env("PATH", root.join("no-executables"))
            .env("RAYON_NUM_THREADS", "2");
        cmd
    };
    let planned = command()
        .args(["plan", "--request"])
        .arg(&request)
        .output()
        .unwrap();
    assert!(planned.status.success(), "{planned:?}");
    let plan: serde_json::Value = serde_json::from_slice(&planned.stdout).unwrap();
    assert_eq!(
        plan["spec"]["task"]["encoding"],
        document["task"]["encoding"]
    );
    let run = || {
        command()
            .args(["run", "--request"])
            .arg(&request)
            .arg("--output")
            .arg(&output)
            .arg("--report")
            .arg(&report)
            .output()
            .unwrap()
    };
    let completed = run();
    assert!(completed.status.success(), "{completed:?}");
    let result: serde_json::Value = serde_json::from_slice(&fs::read(&output).unwrap()).unwrap();
    assert_eq!(plan["run_id"], result["run"]["id"]);
    let hexadecapole = &result["props"]["hexadecapole"];
    assert_eq!(hexadecapole["au"].as_array().unwrap().len(), 3);
    assert!(hexadecapole["au"][2][2][2][2].as_f64().unwrap().abs() > 1e-3);
    assert_eq!(hexadecapole["origin_bohr"].as_array().unwrap().len(), 3);
    let rendered = fs::read_to_string(&report).unwrap();
    assert!(rendered.contains("Hexadecapole moment (traceless, Buckingham)"));
    assert!(rendered.contains("D·Å³") && rendered.contains("zzzz"));
    let encodings = result["resource"]["encodings"].as_array().unwrap();
    assert_eq!(encodings.len(), 2);
    for e in encodings {
        assert_eq!(e["coefficient_bits"], 12);
    }
    assert_eq!(encodings[1]["rotation_bits"], 20);
    assert!(encodings[0]["rotation_bits"].is_null());
    assert!(
        result["resource"]["budget_omits"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v
                .as_str()
                .unwrap()
                .contains("finite coefficient and rotation precision"))
    );
    document["task"]["encoding"]["coefficient_bits"] = serde_json::json!(0);
    fs::write(&request, document.to_string()).unwrap();
    let invalid = run();
    assert_eq!(invalid.status.code(), Some(2), "{invalid:?}");
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn standalone_model_command_preserves_exit_codes_and_json_contract() {
    let root = std::env::temp_dir().join(format!(
        "qemicore-model-cli-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir(&root).unwrap();
    let request = root.join("request.json");
    let output = root.join("result.json");
    let document = serde_json::json!({ "schema":"qemicore.model-job/0.1",
        "model_status":"unvalidated-model", "charge":0, "multiplicity":1,
        "atoms":[{"z":1,"position":[0.0,0.0,0.0]}, {"z":1,"position":[0.0,0.0,1.4]}],
        "basis_qbas":qemicore::basis::loader::STO3G_TEXT, "ecps":[],
        "task":{"kind":"gradient"} })
    .to_string();
    fs::write(&request, &document).unwrap();
    let run = |extra: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_qemicore"))
            .current_dir(&root)
            .env_clear()
            .env("PATH", root.join("no-executables"))
            .env("RAYON_NUM_THREADS", "2")
            .args(["model-run", "--request"])
            .arg(&request)
            .arg("--output")
            .arg(&output)
            .args(extra)
            .output()
            .unwrap()
    };
    let completed = run(&["--memory-gib", "1"]);
    assert!(completed.status.success(), "{completed:?}");
    assert!(completed.stdout.is_empty());
    let got: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&output).unwrap()).unwrap();
    assert_eq!(got["schema"], "qemicore.model-result/0.1");
    assert_eq!(got["model_status"], "unvalidated-model");
    assert_eq!(got["status"], "ok");
    assert!(got["content_hash"].as_str().is_some_and(|s| s.len() == 64));
    assert_eq!(fs::read_to_string(&request).unwrap(), document);

    let store = root.join("models.sqlite");
    let extra = ["--model-store", store.to_str().unwrap()];
    let first = run(&extra);
    assert!(first.status.success(), "{first:?}");
    let fresh: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&output).unwrap()).unwrap();
    assert!(fresh["run"]["cached"].is_null());
    let second = run(&extra);
    assert!(second.status.success(), "{second:?}");
    let cached: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&output).unwrap()).unwrap();
    assert_eq!(cached["run"]["cached"], true);
    assert_eq!(cached["model_status"], "unvalidated-model");
    assert_eq!(cached["content_hash"], got["content_hash"]);
    assert_eq!(cached["data"], fresh["data"]);
    let preserved = fs::read(&output).unwrap();
    let collision = run(&["--model-store", output.to_str().unwrap()]);
    assert_eq!(collision.status.code(), Some(2));
    assert_eq!(fs::read(&output).unwrap(), preserved);

    fs::write(&request, "{invalid}").unwrap();
    let failed = run(&[]);
    assert_eq!(failed.status.code(), Some(2));
    let got: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&output).unwrap()).unwrap();
    assert_eq!(got["status"], "fail");
    assert_eq!(got["error_code"], "INVALID_INPUT");
    assert!(got["content_hash"].is_null());
    assert!(!root.join("result.json.part").exists());
    fs::remove_dir_all(&root).unwrap();
}
