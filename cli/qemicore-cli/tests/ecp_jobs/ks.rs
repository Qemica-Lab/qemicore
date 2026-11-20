use super::*;

#[test]
fn native_valence_ks_json_toml_reports_cache_and_workers_agree() {
    for (restricted, prop) in [
        (true, "energy"),
        (false, "energy"),
        (true, "gradient"),
        (false, "gradient"),
        (true, "dipole"),
        (false, "dipole"),
        (true, "quadrupole"),
        (false, "quadrupole"),
    ] {
        let gradient = prop == "gradient";
        let scratch = Scratch::new(&format!("ks-{restricted}-{prop}"));
        let value = json!({"mol":{"geom":if restricted {"Na 0 0 0\nH 1.85 .1 -.05"} else {"Na 0 0 0"},"mult":if restricted {1} else {2}},
            "method":{"method":if restricted {"ECP-RKS"} else {"ECP-UKS"},"basis":"LANL2DZ+6-31G","functional":"B3LYP"},
            "task":{"prop":prop},
            "engine":{"convergence":if gradient {1e-11} else {1e-10},"grid":{"preset":"coarse"}}});
        scratch.write(&value);
        let output = scratch
            .command("1")
            .args(["plan", "--request", "request.json"])
            .output()
            .unwrap();
        assert!(output.status.success(), "{output:?}");
        let plan: Value = serde_json::from_slice(&output.stdout).unwrap();
        assert_eq!(plan["ecp"]["ks"]["restricted"], restricted);
        assert_eq!(plan["spec"]["engine"]["level_shift"], 0.0);
        let fresh = scratch.run("1", true);
        assert_eq!(fresh["status"], "warn");
        assert_eq!(fresh["run"]["id"], plan["run_id"]);
        assert_eq!(fresh["ecp"]["plan"], plan["ecp"]);
        assert_property(&fresh, &plan, prop);
        assert!(fresh["ecp"]["ks"]["grid_points"].as_u64().unwrap() > 0);
        for workers in ["2", "8"] {
            let next = scratch.run(workers, false);
            for field in ["energy", "gradient", "ecp", "unc"] {
                assert_eq!(next[field], fresh[field]);
            }
        }
        assert_eq!(scratch.run("2", true)["run"]["cached"], true);
        let report = fs::read_to_string(scratch.0.join("report.md")).unwrap();
        assert_report(&report, prop);
        let job = qemicore_common::schema::job::JobSpec::from_json(&value.to_string()).unwrap();
        fs::write(scratch.0.join("request.toml"), job.to_toml().unwrap()).unwrap();
        let output = scratch
            .command("2")
            .args(["run", "--request", "request.toml", "--output", "toml.json"])
            .output()
            .unwrap();
        assert!(output.status.success(), "{output:?}");
        let toml: Value =
            serde_json::from_slice(&fs::read(scratch.0.join("toml.json")).unwrap()).unwrap();
        assert_eq!(toml["ecp"], fresh["ecp"]);
        assert_eq!(toml["gradient"], fresh["gradient"]);
        let output = scratch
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
        assert!(output.status.success(), "{output:?}");
        let audit: Value =
            serde_json::from_slice(&fs::read(scratch.0.join("audit.json")).unwrap()).unwrap();
        assert_eq!(audit["cache_audit"]["outcome"], "matched");
        let output = scratch.command("1").arg("capabilities").output().unwrap();
        let caps: Value = serde_json::from_slice(&output.stdout).unwrap();
        assert_eq!(
            caps["ecp"]["ks"]["properties"],
            json!([
                "energy",
                "gradient",
                "dipole",
                "quadrupole",
                "octupole",
                "hexadecapole",
                "optimize",
                "frequencies",
                "resource"
            ])
        );
        let mut bad = value.clone();
        bad["task"] = json!({"prop":"frequency"});
        scratch.write(&bad);
        assert!(
            !scratch
                .command("1")
                .args(["plan", "--request", "request.json"])
                .output()
                .unwrap()
                .status
                .success()
        );
    }
}

fn assert_report(report: &str, prop: &str) {
    assert!(report.contains("Valence ECP-DFT") && report.contains("No reconstructed core density"));
    if prop == "gradient" {
        assert!(report.contains("Becke-weight response"));
    }
    if matches!(prop, "dipole" | "quadrupole") {
        assert!(
            report.contains("physical nuclear charge centre")
                && report.contains("energy budget does not bound these moments")
        );
    }
}

fn assert_property(fresh: &Value, plan: &Value, prop: &str) {
    if prop == "gradient" {
        assert_eq!(fresh["gradient"]["method"], "analytic");
        assert!(fresh["gradient"].get("step").is_none());
        assert_eq!(
            fresh["ecp"]["gradient"]["convention"],
            "native-paired-valence-ks-stationary-finest-mesh/1"
        );
        assert_eq!(
            plan["ecp"]["identity"]["convention"],
            "native-paired-valence-ks-gradient/1"
        );
    }
    if matches!(prop, "dipole" | "quadrupole") {
        assert_eq!(
            fresh["ecp"][prop]["convention"],
            "paired-ecp-frozen-spherical-core-moments/1"
        );
        assert_eq!(
            plan["ecp"]["identity"]["convention"],
            "native-paired-valence-ks-moments/1"
        );
        assert!(fresh["gradient"].is_null());
        assert_eq!(fresh["ecp"]["dipole"].is_null(), prop != "dipole");
        assert_eq!(fresh["ecp"]["quadrupole"].is_null(), prop != "quadrupole");
    }
}
