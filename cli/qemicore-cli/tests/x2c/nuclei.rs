use super::*;

#[test]
fn standalone_gaussian_jobs_record_radii_and_preserve_thread_and_cache_identity() {
    for method in ["X2C-RHF", "X2C-UHF", "X2C-ROHF", "X2C-RKS", "X2C-UKS"] {
        let scratch = Scratch::new(&format!("gaussian-{method}"));
        let open = ["X2C-UHF", "X2C-ROHF", "X2C-UKS"].contains(&method);
        let mut value = json!({"mol":{"geom":"H 0 0 0\nH 0 0 0.74","charge":i32::from(open),"mult":if open {2} else {1}},"method":{"method":method,"basis":"STO-3G","nuclei":{"model":"gaussian","rms_radii_bohr":[0.4,0.6]}},"engine":{"max_iterations":256}});
        if method.ends_with("KS") {
            value["method"]["functional"] = json!("PBE0");
            value["engine"]["grid"] = json!({"preset":"coarse"});
        }
        scratch.request(&value);
        let output = scratch
            .command("2")
            .args(["plan", "--request", "request.json"])
            .output()
            .unwrap();
        assert!(output.status.success(), "{output:?}");
        let planned: Value = serde_json::from_slice(&output.stdout).unwrap();
        assert_eq!(planned["x2c"]["nuclei"], value["method"]["nuclei"]);
        let first = scratch.run("1", true);
        assert_eq!(first["status"], "warn");
        assert_eq!(first["run"]["id"], planned["run_id"]);
        assert_eq!(first["x2c"]["nuclear_model"], "gaussian");
        for threads in ["2", "8"] {
            let repeated = scratch.run(threads, false);
            assert_eq!(first["energy"], repeated["energy"]);
            assert_eq!(first["x2c"], repeated["x2c"]);
        }
        assert_eq!(scratch.run("2", true)["run"]["cached"], true);
        let report = fs::read_to_string(scratch.0.join("report.md")).unwrap();
        assert!(report.contains("Gaussian RMS charge radii (Bohr, atom order)"));
        let job = qemicore::common::schema::job::JobSpec::from_json(&value.to_string()).unwrap();
        fs::write(scratch.0.join("request.toml"), job.to_toml().unwrap()).unwrap();
        let toml = scratch
            .command("2")
            .args(["plan", "--request", "request.toml"])
            .output()
            .unwrap();
        assert!(toml.status.success(), "{toml:?}");
        assert_eq!(
            serde_json::from_slice::<Value>(&toml.stdout).unwrap()["run_id"],
            planned["run_id"]
        );
        value["method"]["nuclei"]["rms_radii_bohr"] = json!([0.4, 0.5]);
        scratch.request(&value);
        let changed = scratch.run("2", true);
        assert_ne!(changed["run"]["id"], first["run"]["id"]);
        assert!(!changed["run"]["cached"].as_bool().unwrap_or(false));
    }
}

#[test]
fn standalone_nuclear_input_refuses_bad_units_unknown_fields_and_non_x2c() {
    let scratch = Scratch::new("gaussian-refusals");
    for nuclei in [
        json!({"model":"gaussian","rms_radii_angstrom":[0.1]}),
        json!({"model":"point","rms_radii_bohr":[0.1]}),
        json!({"model":"gaussian","rms_radii_bohr":[0.0]}),
    ] {
        let value =
            json!({"mol":{"geom":"He 0 0 0"},"method":{"method":"X2C-RHF","nuclei":nuclei}});
        scratch.request(&value);
        let output = scratch
            .command("2")
            .args(["plan", "--request", "request.json"])
            .output()
            .unwrap();
        assert!(!output.status.success(), "{value}: {output:?}");
    }
    scratch.request(&json!({"mol":{"geom":"He 0 0 0"},"method":{"method":"RHF","nuclei":{"model":"gaussian","rms_radii_bohr":[0.1]}}}));
    let output = scratch
        .command("2")
        .args(["plan", "--request", "request.json"])
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("method.nuclei"));
}
