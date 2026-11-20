use super::*;

#[test]
fn standalone_ks_json_toml_reports_cache_and_thread_bits_are_self_contained() {
    for (label, symbol, mult, method) in [("rks", "He", 1, "X2C-RKS"), ("uks", "Li", 2, "X2C-UKS")]
    {
        let scratch = Scratch::new(label);
        let mut value = json!({"mol":{"geom":format!("{symbol} 0 0 0"),"mult":mult},"method":{"method":method,"basis":"STO-3G","functional":"PBE0"},"engine":{"fock":"direct","max_iterations":256,"grid":{"preset":"coarse"}}});
        scratch.request(&value);
        let output = scratch
            .command("2")
            .args(["plan", "--request", "request.json"])
            .output()
            .unwrap();
        assert!(output.status.success(), "{output:?}");
        let planned: Value = serde_json::from_slice(&output.stdout).unwrap();
        assert_eq!(planned["x2c"]["ks"]["functional"], "PBE0");
        let first = scratch.run("1", false);
        assert_eq!(first["status"], "warn");
        assert_eq!(first["run"]["id"], planned["run_id"]);
        assert_eq!(first["x2c"]["ks"]["exact_exchange"], 0.25);
        assert_eq!(
            first["x2c"]["ks"]["density_model"],
            "untransformed-two-component-ao-density/1"
        );
        assert!(first["diag"].get("homo").is_none() && first["diag"].get("lumo").is_none());
        for threads in ["2", "8"] {
            let repeated = scratch.run(threads, false);
            assert_eq!(repeated["energy"], first["energy"]);
            assert_eq!(repeated["diag"], first["diag"]);
            assert_eq!(repeated["x2c"], first["x2c"]);
        }
        assert!(
            !scratch.run("2", true)["run"]["cached"]
                .as_bool()
                .unwrap_or(false)
        );
        assert_eq!(scratch.run("8", true)["run"]["cached"], true);
        let report = fs::read_to_string(scratch.0.join("report.md")).unwrap();
        assert!(
            report.contains("KS functional `PBE0`") && report.contains("not ionization energies")
        );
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
        value["engine"]["grid"] = json!({"preset":"medium"});
        scratch.request(&value);
        let changed = scratch.run("2", true);
        assert_ne!(changed["run"]["id"], first["run"]["id"]);
        assert!(!changed["run"]["cached"].as_bool().unwrap_or(false));
    }
}

#[test]
fn custom_ks_job_runs_and_unsupported_relativistic_properties_are_refused() {
    let scratch = Scratch::new("custom-ks");
    let mut value = json!({"mol":{"geom":"He 0 0 0"},"method":{"method":"X2C-RKS","basis":"STO-3G","xc":{"exact":0.25,"label":"example","terms":[[0.75,"pbe-x"],[1.0,"pbe-c"]]}},"engine":{"grid":{"preset":"coarse"}}});
    scratch.request(&value);
    let got = scratch.run("2", false);
    assert_eq!(got["status"], "warn");
    assert_eq!(got["x2c"]["plan"]["ks"]["functional"], "example");
    value["task"] = json!({"prop":"gradient","step":0.001});
    scratch.request(&value);
    let rejected = scratch
        .command("2")
        .args(["plan", "--request", "request.json"])
        .output()
        .unwrap();
    assert!(!rejected.status.success());
    let message = String::from_utf8_lossy(&rejected.stderr);
    assert!(message.contains("numerical steps"));
}

#[test]
fn standalone_ks_gradients_preserve_json_toml_cache_audit_and_thread_results() {
    for open in [false, true] {
        let scratch = Scratch::new(if open { "uks-gradient" } else { "rks-gradient" });
        let mut value = json!({"mol":{"geom":if open {"Li 0 0 0\nH 0.2 0 1.4"}else{"He 0 0 0\nH 0.2 0 1.0"},"charge":1,"mult":if open {2}else{1}},
            "method":{"method":if open {"X2C-UKS"}else{"X2C-RKS"},"basis":"STO-3G","functional":"SVWN"},
            "engine":{"fock":if open {"direct"}else{"dense"},"convergence":1e-11,"max_iterations":256,"grid":{"radial":15,"angular_degree":7,"prune":false}},"task":{"prop":"gradient"}});
        if open {
            value["method"]
                .as_object_mut()
                .unwrap()
                .remove("functional");
            value["method"]["xc"] = json!({"exact":0.25,"label":"gradient-custom","terms":[[0.75,"pbe-x"],[1.0,"pbe-c"]]});
            value["method"]["nuclei"] = json!({"model":"gaussian","rms_radii_bohr":[0.1,0.2]});
        }
        scratch.request(&value);
        let planned = scratch
            .command("2")
            .args(["plan", "--request", "request.json"])
            .output()
            .unwrap();
        assert!(planned.status.success(), "{planned:?}");
        let first = scratch.run("1", true);
        assert_eq!(first["status"], "warn");
        assert_eq!(first["gradient"]["method"], "analytic");
        assert_eq!(
            first["x2c"]["gradient"]["convention"],
            "sf-x2c-1e-stationary-ks-ao-density-gradient/1"
        );
        for threads in ["2", "8"] {
            let repeated = scratch.run(threads, false);
            for field in ["energy", "gradient", "x2c"] {
                assert_eq!(repeated[field], first[field]);
            }
        }
        let warm = scratch.run("2", true);
        assert_eq!(warm["run"]["cached"], true);
        assert_eq!(warm["gradient"], first["gradient"]);
        let job = qemicore_common::schema::job::JobSpec::from_json(&value.to_string()).unwrap();
        fs::write(scratch.0.join("request.toml"), job.to_toml().unwrap()).unwrap();
        let toml = scratch
            .command("2")
            .args(["run", "--request", "request.toml", "--output", "toml.json"])
            .output()
            .unwrap();
        assert!(toml.status.success(), "{toml:?}");
        let got: Value =
            serde_json::from_slice(&fs::read(scratch.0.join("toml.json")).unwrap()).unwrap();
        assert_eq!(got["run"]["id"], first["run"]["id"]);
        assert_eq!(got["gradient"], first["gradient"]);
        let audit = scratch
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
        assert!(audit.status.success(), "{audit:?}");
        let got: Value =
            serde_json::from_slice(&fs::read(scratch.0.join("audit.json")).unwrap()).unwrap();
        assert_eq!(got["cache_audit"]["outcome"], "matched");
        assert_eq!(got["cache_audit"]["compared_fields"], 51);
        assert_eq!(got["gradient"], first["gradient"]);
        assert_eq!(got["x2c"], first["x2c"]);
        let report = fs::read_to_string(scratch.0.join("report.md")).unwrap();
        assert!(
            report.contains("XC basis/grid response")
                && report.contains("does not bound the gradient")
        );
    }
}
