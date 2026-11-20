use super::*;

#[test]
fn quadrupole_capability_declares_verified_fixed_decoupling_scope() {
    let scratch = Scratch::new("quadrupole-capability");
    let output = scratch
        .command("2")
        .args(["capabilities", "--json"])
        .output()
        .unwrap();
    assert!(output.status.success(), "{output:?}");
    let cap: Value = serde_json::from_slice(&output.stdout).unwrap();
    let q = &cap["x2c"]["electric_quadrupole"];
    assert_eq!(q["result"], "x2c.quadrupole");
    assert_eq!(q["convention"], "sf-x2c-rkb-second-moment/1");
    assert_eq!(q["interpretation"], "fixed-decoupling-expectation");
    assert_eq!(q["additional_memory_bytes"], 5 * 1024 * 1024);
    assert_eq!(q["relaxed_field_gradient_response"], false);
    assert_eq!(q["accuracy_certified"], false);
    assert_eq!(q["verification_in_progress"], false);
    assert!(
        cap["x2c"]["properties"]
            .as_array()
            .unwrap()
            .contains(&json!("quadrupole"))
    );
}

#[test]
fn quadrupole_json_toml_reports_cache_audit_and_worker_runs_are_standalone() {
    let example = qemicore::common::schema::job::JobSpec::from_toml(include_str!(
        "../../../../doc/examples/x2c-quadrupole.toml"
    ))
    .unwrap();
    for method in ["X2C-RHF", "X2C-UHF", "X2C-ROHF", "X2C-RKS", "X2C-UKS"] {
        let scratch = Scratch::new(&format!("quadrupole-{method}"));
        let open = ["X2C-UHF", "X2C-ROHF", "X2C-UKS"].contains(&method);
        let mut value = serde_json::to_value(&example).unwrap();
        value["method"]["method"] = json!(method);
        value["mol"]["charge"] = json!(if open { 2 } else { 1 });
        value["mol"]["mult"] = json!(if open { 2 } else { 1 });
        value["engine"]["fock"] = json!(if open { "dense" } else { "direct" });
        if open {
            value["method"]["nuclei"] = json!({"model":"gaussian","rms_radii_bohr":[0.1,0.2]});
        }
        if method.ends_with("KS") {
            value["method"]["functional"] = json!("PBE0");
            value["engine"]["grid"] = json!({"preset":"coarse"});
        }
        scratch.request(&value);
        let planned = scratch
            .command("2")
            .args(["plan", "--request", "request.json"])
            .output()
            .unwrap();
        assert!(planned.status.success(), "{planned:?}");
        let planned: Value = serde_json::from_slice(&planned.stdout).unwrap();
        let first = scratch.run("1", false);
        assert_eq!(first["status"], "warn");
        assert_eq!(first["run"]["id"], planned["run_id"]);
        assert_eq!(
            first["x2c"]["quadrupole"]["convention"],
            "sf-x2c-rkb-second-moment/1"
        );
        for threads in ["2", "8"] {
            let repeated = scratch.run(threads, false);
            assert_eq!(repeated["energy"], first["energy"]);
            assert_eq!(repeated["x2c"], first["x2c"]);
        }
        let cold = scratch.run("2", true);
        // RunInfo preserves the legacy document by omitting a false cache flag.
        assert!(cold["run"].get("cached").is_none());
        let warm = scratch.run("8", true);
        assert_eq!(warm["run"]["cached"], true);
        assert_eq!(warm["x2c"], first["x2c"]);
        let job = qemicore::common::schema::job::JobSpec::from_json(&value.to_string()).unwrap();
        fs::write(scratch.0.join("request.toml"), job.to_toml().unwrap()).unwrap();
        let output = scratch
            .command("2")
            .args([
                "run",
                "--request",
                "request.toml",
                "--output",
                "toml.json",
                "--report",
                "quadrupole.md",
                "--store",
                "cache.qdb",
                "--verify-cache",
            ])
            .output()
            .unwrap();
        assert!(output.status.success(), "{output:?}");
        let audited: Value =
            serde_json::from_slice(&fs::read(scratch.0.join("toml.json")).unwrap()).unwrap();
        assert_eq!(audited["run"]["id"], first["run"]["id"]);
        assert_eq!(audited["cache_audit"]["outcome"], "matched");
        assert_eq!(audited["x2c"], first["x2c"]);
        let report = fs::read_to_string(scratch.0.join("quadrupole.md")).unwrap();
        assert!(
            report.contains("Picture-changed electric quadrupole") && report.contains("Buckingham")
        );
        assert!(
            report.contains("not a relaxed field-gradient response")
                && report.contains("does not bound this quadrupole")
        );
    }
}
