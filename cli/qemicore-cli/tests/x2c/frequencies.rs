//! JSON/TOML and copied-process harmonic jobs without a chemistry executable PATH.
use super::{Scratch, Value, fs, json};

#[test]
fn standalone_native_harmonics_plan_json_toml_workers_and_cache_agree() {
    exercise(false);
}

#[test]
fn standalone_native_analytic_ir_plan_json_toml_workers_and_cache_agree() {
    exercise(true);
}

fn exercise(analytic_ir: bool) {
    for family in ["X2C-RHF", "X2C-UHF", "X2C-ROHF", "X2C-RKS", "X2C-UKS"] {
        let scratch = Scratch::new(&format!("{family}-harmonics-ir-{analytic_ir}"));
        let open = matches!(family, "X2C-UHF" | "X2C-ROHF" | "X2C-UKS");
        let mut request = json!({"mol":{"geom":"He 0.1 -0.2 -0.4\nH 0.3 0.1 0.7", "charge":if open {2}else{1}, "mult":if open {2}else{1}},
            "method":{"method":family,"basis":"STO-3G","nuclei":{"model":"gaussian","rms_radii_bohr":[0.1,0.2]}},
            "task":{"prop":"frequencies"}, "engine":{"convergence":1e-12,"max_iterations":256,"fock":"direct"}});
        if family.ends_with("KS") {
            request["method"]["functional"] = json!("PBE0");
            request["engine"]["grid"] = json!({"radial":24,"angular_degree":11,"prune":false});
        }
        if family == "X2C-ROHF" {
            request["engine"]["rohf_convention"] = json!("davidson");
        }
        if analytic_ir {
            request["engine"]["ir_response"] = json!("analytic");
            request["mol"]["geom"] = json!(if open {
                "Li 0.1 -0.2 -0.4\nH 0.3 -0.1 0.4"
            } else {
                "He 0.1 -0.2 -0.4\nH 0.3 -0.1 0.4"
            });
            request["mol"]["charge"] = json!(1);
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
        if analytic_ir {
            check_ir(&plan, &fresh);
        }
        assert_eq!(fresh["status"], "warn");
        assert_eq!(fresh["x2c"]["frequencies"]["harmonic"]["reference"], family);
        assert_eq!(
            fresh["x2c"]["frequencies"]["harmonic"]["scf_evaluations"],
            1
        );
        assert!(fresh.get("freq").is_none() && fresh.get("freq_analytic").is_none());
        for threads in ["2", "8"] {
            let repeated = scratch.run(threads, false);
            assert_eq!(repeated["energy"], fresh["energy"]);
            assert_eq!(repeated["x2c"], fresh["x2c"]);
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
                .contains("Native X2C analytic harmonic")
        );
        if analytic_ir {
            assert!(
                fs::read_to_string(scratch.0.join("report.md"))
                    .unwrap()
                    .contains("Native analytic harmonic IR intensities")
            );
        }
    }
}

fn check_ir(plan: &Value, fresh: &Value) {
    assert_eq!(
        plan["x2c"]["frequencies"]["infrared"]["additional_bytes"],
        53 << 20
    );
    let bands = &fresh["x2c"]["frequencies"]["harmonic"]["infrared"];
    assert_eq!(bands["response_evaluations"], 1);
    assert!(bands["intensities_km_mol"][0].as_f64().unwrap() >= 0.);
    assert_eq!(
        fresh["x2c"]["frequencies"]["infrared"]["convention"],
        "sf-x2c-rkb-dipole-nuclear-response/1"
    );
}
