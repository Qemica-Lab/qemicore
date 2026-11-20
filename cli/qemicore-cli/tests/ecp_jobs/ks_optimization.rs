use super::*;

fn request(restricted: bool) -> Value {
    json!({"mol":{"geom":if restricted {"Na 0 0 0\nH 1.85 0.1 -0.05"} else {"Na 0 0 0"},"mult":if restricted {1}else{2}},
        "method":{"method":if restricted {"ECP-RKS"}else{"ECP-UKS"},"basis":"LANL2DZ+6-31G","functional":"PBE0"},
        "task":{"prop":"optimize"},"engine":{"grid":{"preset":"coarse"},"opt":{"max_cycles":32}}})
}

#[test]
fn native_ks_optimization_json_toml_workers_reports_and_full_cache_audit() {
    for restricted in [true, false] {
        let scratch = Scratch::new(&format!("ks-opt-{restricted}"));
        let value = request(restricted);
        scratch.write(&value);
        let plan = scratch
            .command("1")
            .args(["plan", "--request", "request.json"])
            .output()
            .unwrap();
        assert!(plan.status.success(), "{plan:?}");
        let plan: Value = serde_json::from_slice(&plan.stdout).unwrap();
        assert_eq!(
            plan["ecp"]["identity"]["convention"],
            "native-paired-valence-ks-optimization/1"
        );
        let first = scratch.run("1", true);
        assert_eq!(first["status"], "warn");
        assert_eq!(first["opt"]["converged"], true);
        assert_eq!(first["run"]["id"], plan["run_id"]);
        assert_eq!(
            first["ecp"]["optimization"]["convention"],
            "paired-ecp-valence-ks-cartesian-optimization/1"
        );
        assert!(first["ecp"]["ks"].is_object());
        if restricted {
            assert!(first["opt"]["cycles"].as_u64().unwrap() > 0);
        }
        for workers in ["2", "8"] {
            let next = scratch.run(workers, false);
            for field in ["ecp", "opt", "energy", "gradient", "unc"] {
                assert_eq!(first[field], next[field]);
            }
        }
        assert_eq!(scratch.run("2", true)["run"]["cached"], true);
        let report = fs::read_to_string(scratch.0.join("report.md")).unwrap();
        assert!(
            report.contains("Valence ECP-DFT")
                && report.contains("independent exact final-state replay")
        );
        let job = qemicore_common::schema::job::JobSpec::from_json(&value.to_string()).unwrap();
        fs::write(scratch.0.join("request.toml"), job.to_toml().unwrap()).unwrap();
        let output = scratch
            .command("2")
            .args([
                "run",
                "--request",
                "request.toml",
                "--output",
                "toml.json",
                "--store",
                "cache.qdb",
                "--verify-cache",
            ])
            .output()
            .unwrap();
        assert!(output.status.success(), "{output:?}");
        let got: Value =
            serde_json::from_slice(&fs::read(scratch.0.join("toml.json")).unwrap()).unwrap();
        assert_eq!(got["cache_audit"]["outcome"], "matched");
        assert_eq!(got["ecp"], first["ecp"]);
    }
}

#[test]
fn ks_cycle_exhaustion_retains_final_native_geometry_and_failure_exit() {
    for restricted in [true, false] {
        let scratch = Scratch::new(&format!("ks-opt-limit-{restricted}"));
        let mut value = request(true);
        value["engine"]["opt"]["max_cycles"] = json!(1);
        if !restricted {
            value["method"]["method"] = json!("ECP-UKS");
            value["mol"]["charge"] = json!(1);
            value["mol"]["mult"] = json!(2);
        }
        scratch.write(&value);
        let output = scratch
            .command("2")
            .args([
                "run",
                "--request",
                "request.json",
                "--output",
                "result.json",
                "--report",
                "report.md",
                "--store",
                "cache.qdb",
            ])
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(10), "{output:?}");
        let got: Value =
            serde_json::from_slice(&fs::read(scratch.0.join("result.json")).unwrap()).unwrap();
        assert_eq!(got["error"]["code"], "OPT_NO_CONV");
        assert_eq!(got["opt"]["cycles"], 1);
        assert_eq!(
            got["opt"]["geometry"],
            got["ecp"]["optimization"]["final_evaluation"]["geometry"]
        );
        assert!(got["ecp"]["ks"].is_object());
        let report = fs::read_to_string(scratch.0.join("report.md")).unwrap();
        assert!(
            report.contains("Valence ECP-DFT")
                && report.contains("independent exact final-state replay")
        );
    }
}
