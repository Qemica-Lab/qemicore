//! Public X2C resource planning and delivery without a chemistry executable PATH.
use super::{Scratch, Value, fs, json};

#[test]
fn standalone_resources_json_toml_plan_reports_workers_and_full_cache_replay() {
    for family in ["X2C-RHF", "X2C-UHF", "X2C-ROHF", "X2C-RKS", "X2C-UKS"] {
        let scratch = Scratch::new(&format!("{family}-resource"));
        let open = matches!(family, "X2C-UHF" | "X2C-ROHF" | "X2C-UKS");
        let mut request = json!({"mol":{"geom":"He 0.1 -0.2 -0.4\nH 0.3 -0.1 0.4","charge":i32::from(!open),"mult":if open {2}else{1}},
            "method":{"method":family,"basis":"STO-3G","nuclei":{"model":"gaussian","rms_radii_bohr":[0.4,0.7]}},
            "task":{"prop":"resource","precision":0.001,"encoding":{"coefficient_bits":12,"rotation_bits":18}},
            "engine":{"convergence":1e-12,"max_iterations":256,"fock":"direct","cholesky_threshold":1e-8}});
        if family.ends_with("KS") {
            request["method"]["functional"] = json!("PBE0");
            request["engine"]["grid"] = json!({"radial":12,"angular_degree":9,"prune":true});
        }
        if family == "X2C-ROHF" {
            request["engine"]["rohf_convention"] = json!("davidson");
        }
        scratch.request(&request);
        let output = scratch
            .command("2")
            .args(["plan", "--request", "request.json"])
            .output()
            .unwrap();
        assert!(output.status.success(), "{output:?}");
        let plan: Value = serde_json::from_slice(&output.stdout).unwrap();
        assert_eq!(plan["x2c"]["resource"]["coefficient_bits"], 12);
        assert!(plan["memory"]["required_bytes"].as_u64().unwrap() > 400 << 20);
        let fresh = scratch.run("1", true);
        assert_eq!(fresh["status"], "warn");
        assert_eq!(fresh["x2c"]["plan"], plan["x2c"]);
        assert_eq!(fresh["resource"]["encodings"].as_array().unwrap().len(), 2);
        assert_eq!(fresh["resource"]["precision_is_dominant"], false);
        for threads in ["2", "8"] {
            let repeated = scratch.run(threads, false);
            assert_eq!(repeated["energy"], fresh["energy"]);
            assert_eq!(repeated["resource"], fresh["resource"]);
            assert_eq!(repeated["x2c"], fresh["x2c"]);
        }
        let warm = scratch.run("2", true);
        assert_eq!(warm["run"]["cached"], true);
        assert_eq!(warm["resource"], fresh["resource"]);
        let spec = qemicore_common::schema::job::JobSpec::from_json(&request.to_string()).unwrap();
        fs::write(scratch.0.join("request.toml"), spec.to_toml().unwrap()).unwrap();
        let got = scratch
            .command("2")
            .args(["run", "--request", "request.toml", "--output", "toml.json"])
            .output()
            .unwrap();
        assert!(got.status.success(), "{got:?}");
        let toml: Value =
            serde_json::from_slice(&fs::read(scratch.0.join("toml.json")).unwrap()).unwrap();
        assert_eq!(toml["run"]["id"], fresh["run"]["id"]);
        assert_eq!(toml["resource"], fresh["resource"]);
        let audited = scratch
            .command("2")
            .args([
                "run",
                "--request",
                "request.json",
                "--output",
                "audit.json",
                "--store",
                "cache.qdb",
                "--verify-cache",
            ])
            .output()
            .unwrap();
        assert!(audited.status.success(), "{audited:?}");
        let audit: Value =
            serde_json::from_slice(&fs::read(scratch.0.join("audit.json")).unwrap()).unwrap();
        assert_eq!(audit["cache_audit"]["outcome"], "matched");
        assert_eq!(audit["resource"], fresh["resource"]);
        let report = fs::read_to_string(scratch.0.join("report.md")).unwrap();
        assert!(report.contains("X2C full-space resource Hamiltonian"));
        assert!(report.contains("single-factorization") && report.contains("double-factorization"));
    }
}

#[test]
fn resource_example_capabilities_and_failure_exit_are_standalone() {
    let scratch = Scratch::new("resource-example");
    let example: Value = serde_json::from_str(include_str!(
        "../../../../doc/examples/x2c-heh-resource.json"
    ))
    .unwrap();
    scratch.request(&example);
    let r = scratch.run("2", false);
    assert_eq!(r["resource"]["system_qubits"], 4);
    let caps = scratch.command("2").arg("capabilities").output().unwrap();
    assert!(caps.status.success());
    let caps: Value = serde_json::from_slice(&caps.stdout).unwrap();
    assert_eq!(caps["x2c"]["resource"]["scf_evaluations"], 1);
    assert_eq!(caps["x2c"]["resource"]["external_runtime"], false);
    let active = &caps["x2c"]["resource"]["active_space"];
    assert_eq!(active["nevpt2"], true);
    assert_eq!(active["enclosed"], true);
    assert_eq!(active["diagnostics"], json!(["mp2", "nevpt2", "enclosed"]));
    assert_eq!(active["enclosed_limits"]["full_orbitals"], 8);
    assert_eq!(active["nevpt2_limits"]["full_orbitals"], 32);
    let mut failed = example;
    failed["engine"]["max_iterations"] = json!(1);
    scratch.request(&failed);
    let out = scratch
        .command("2")
        .args([
            "run",
            "--request",
            "request.json",
            "--output",
            "failed.json",
        ])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(10));
    let r: Value =
        serde_json::from_slice(&fs::read(scratch.0.join("failed.json")).unwrap()).unwrap();
    assert_eq!(r["status"], "fail");
    assert!(r.get("resource").is_none() && r.get("x2c").is_none());
}

#[test]
fn active_resource_example_selectors_reports_and_replay_are_standalone() {
    active_delivery(false);
}

#[test]
fn correlated_resource_example_selectors_reports_and_replay_are_standalone() {
    active_delivery(true);
}

#[test]
fn enclosed_resource_example_binds_its_ao_source_reports_and_replays_standalone() {
    for family in ["X2C-RHF", "X2C-RKS"] {
        let scratch = Scratch::new(&format!("enclosed-{family}"));
        let mut request: Value = serde_json::from_str(include_str!(
            "../../../../doc/examples/x2c-lih-enclosed-resource.json"
        ))
        .unwrap();
        request["method"]["method"] = json!(family);
        if family == "X2C-RKS" {
            request["method"]["functional"] = json!("PBE0");
            request["engine"]["grid"] = json!({"radial":12,"angular_degree":9,"prune":true});
        }
        scratch.request(&request);
        let cold = scratch.run("1", true);
        assert_eq!(cold["status"], "warn");
        let bound = &cold["resource"]["active_space"]["bound"];
        assert!(bound["minus_ha"].as_f64().unwrap() >= bound["plus_ha"].as_f64().unwrap());
        assert_eq!(bound["full_dimension"], 225);
        assert_eq!(bound["selected_dimension"], 9);
        let source = cold["x2c"]["resource"]["active"]["ao_source_hash"]
            .as_str()
            .unwrap();
        assert_eq!(source.len(), 64);
        assert!(cold["resource"]["active_space"]["correction"].is_null());
        for worker in ["2", "8"] {
            let fresh = scratch.run(worker, false);
            assert_eq!(fresh["resource"], cold["resource"]);
            assert_eq!(fresh["x2c"], cold["x2c"]);
        }
        let warm = scratch.run("2", true);
        assert_eq!(warm["run"]["cached"], true);
        assert_eq!(warm["resource"], cold["resource"]);
        let report = fs::read_to_string(scratch.0.join("report.md")).unwrap();
        assert!(report.contains("X2C active-space resource Hamiltonian"));
        assert!(report.contains(source));
        assert!(report.contains("Bare SF-X2C-1e AO finite-input model"));
    }
}

fn active_delivery(correlated: bool) {
    for family in ["X2C-RHF", "X2C-RKS"] {
        for selection in ["window", "natural", "entropy", "avas"] {
            let scratch = Scratch::new(&format!("active-{correlated}-{family}-{selection}"));
            let example = if correlated {
                include_str!("../../../../doc/examples/x2c-lih-nevpt2-resource.json")
            } else {
                include_str!("../../../../doc/examples/x2c-lih-active-resource.json")
            };
            let mut request: Value = serde_json::from_str(example).unwrap();
            request["method"]["method"] = json!(family);
            if family == "X2C-RKS" {
                request["method"]["functional"] = json!("PBE0");
                request["engine"]["grid"] = json!({"radial":12,"angular_degree":9,"prune":true});
            }
            request["task"]["active_space"] = match selection {
                "avas" => json!({"selection":"avas","atomic_orbitals":["H s"],"threshold":0.1}),
                "entropy" => json!({"selection":"entropy","threshold":0.1}),
                _ => json!({"selection":selection,"electrons":2,"orbitals":3}),
            };
            if correlated {
                request["task"]["active_space"]["diagnostic"] = json!("nevpt2");
            }
            scratch.request(&request);
            let cold = scratch.run("1", true);
            assert_eq!(cold["status"], "warn");
            assert_eq!(cold["resource"]["active_space"]["selection"], selection);
            assert!(cold["x2c"]["resource"]["active"]["selected"].is_array());
            assert_eq!(
                cold["resource"]["active_space"]["correction"].is_object(),
                correlated
            );
            for worker in ["2", "8"] {
                let fresh = scratch.run(worker, false);
                assert_eq!(fresh["resource"], cold["resource"]);
                assert_eq!(fresh["x2c"], cold["x2c"]);
            }
            let warm = scratch.run("2", true);
            assert_eq!(warm["run"]["cached"], true);
            let spec =
                qemicore_common::schema::job::JobSpec::from_json(&request.to_string()).unwrap();
            fs::write(scratch.0.join("request.toml"), spec.to_toml().unwrap()).unwrap();
            let audit = scratch
                .command("2")
                .args([
                    "run",
                    "--request",
                    "request.toml",
                    "--output",
                    "audit.json",
                    "--store",
                    "cache.qdb",
                    "--verify-cache",
                ])
                .output()
                .unwrap();
            assert!(audit.status.success(), "{audit:?}");
            let audited: Value =
                serde_json::from_slice(&fs::read(scratch.0.join("audit.json")).unwrap()).unwrap();
            assert_eq!(audited["cache_audit"]["outcome"], "matched");
            assert_eq!(audited["resource"], cold["resource"]);
            let report = fs::read_to_string(scratch.0.join("report.md")).unwrap();
            assert!(report.contains("X2C active-space resource Hamiltonian"));
            assert!(report.contains(if correlated {
                "SC-NEVPT2"
            } else {
                "not discarded correlation"
            }));
        }
    }
}
