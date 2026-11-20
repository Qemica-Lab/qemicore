//! Standalone opt-in harmonic verification and unchanged search documents.
use super::{Scratch, Value, fs, json};

#[test]
fn standalone_verified_optimizations_plan_json_toml_workers_and_cache_agree() {
    for family in ["X2C-RHF", "X2C-UHF", "X2C-ROHF", "X2C-RKS", "X2C-UKS"] {
        let scratch = Scratch::new(&format!("{family}-verified"));
        let open = matches!(family, "X2C-UHF" | "X2C-ROHF" | "X2C-UKS");
        let mut request = json!({"mol":{"geom":"H 0 0 0\nH 0 0 0.9", "charge":i32::from(open), "mult":if open {2}else{1}},
            "method":{"method":family,"basis":"STO-3G","nuclei":{"model":"gaussian","rms_radii_bohr":[0.1,0.2]}},
            "task":{"prop":"optimize"}, "engine":{"convergence":1e-10,"max_iterations":128,"fock":"direct","opt":{"verify":true,"max_cycles":32}}});
        if family.ends_with("KS") {
            request["method"]["functional"] = json!("PBE0");
            request["engine"]["grid"] = json!({"radial":12,"angular_degree":9,"prune":false});
        }
        if family == "X2C-ROHF" {
            request["engine"]["rohf_convention"] = json!("davidson");
        }
        scratch.request(&request);
        let planned = scratch
            .command("2")
            .args(["plan", "--request", "request.json"])
            .output()
            .unwrap();
        assert!(planned.status.success(), "{planned:?}");
        let plan: Value = serde_json::from_slice(&planned.stdout).unwrap();
        assert_eq!(plan["x2c"]["frequencies"]["coordinates"], 6);
        assert_eq!(plan["spec"]["engine"]["hessian_response"], "analytic");
        let fresh = scratch.run("1", true);
        assert_eq!(fresh["status"], "warn");
        assert_eq!(fresh["x2c"]["optimization"]["minimum_verified"], true);
        assert_eq!(
            fresh["x2c"]["optimization"]["verification"]["frequencies"]["harmonic"]["reference"],
            family
        );
        for threads in ["2", "8"] {
            let r = scratch.run(threads, false);
            assert_eq!(r["x2c"], fresh["x2c"]);
            assert_eq!(r["energy"], fresh["energy"]);
        }
        let warm = scratch.run("2", true);
        assert_eq!(warm["run"]["cached"], true);
        assert_eq!(warm["x2c"], fresh["x2c"]);
        let job = qemicore_common::schema::job::JobSpec::from_json(&request.to_string()).unwrap();
        fs::write(scratch.0.join("request.toml"), job.to_toml().unwrap()).unwrap();
        let got = scratch
            .command("2")
            .args(["run", "--request", "request.toml", "--output", "toml.json"])
            .output()
            .unwrap();
        assert!(got.status.success(), "{got:?}");
        let toml: Value =
            serde_json::from_slice(&fs::read(scratch.0.join("toml.json")).unwrap()).unwrap();
        assert_eq!(toml["run"]["id"], fresh["run"]["id"]);
        assert_eq!(toml["x2c"], fresh["x2c"]);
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
        let audit: Value =
            serde_json::from_slice(&fs::read(scratch.0.join("audit.json")).unwrap()).unwrap();
        assert_eq!(audit["cache_audit"]["outcome"], "matched");
        assert_eq!(audit["x2c"], fresh["x2c"]);
        assert!(
            fs::read_to_string(scratch.0.join("report.md"))
                .unwrap()
                .contains("X2C full-space harmonic verification")
        );
    }
}
