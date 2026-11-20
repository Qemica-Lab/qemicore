use super::*;

#[test]
fn explicit_iron_moments_plan_report_cache_and_worker_identity() {
    for prop in ["dipole", "quadrupole"] {
        let scratch = Scratch::new(&format!("fe-{prop}"));
        scratch.write(&json!({"mol":{"geom":"Fe 0 0 0\nCl 0 0 2.38","mult":6},
            "method":{"method":"ECP-UHF","basis":"LANL2DZ"},"task":{"prop":prop}}));
        let output = scratch
            .command("2")
            .args(["plan", "--request", "request.json"])
            .output()
            .unwrap();
        assert!(output.status.success(), "{output:?}");
        let plan: Value = serde_json::from_slice(&output.stdout).unwrap();
        assert_eq!(plan["spec"]["task"]["prop"], prop);
        assert_eq!(plan["basis"]["functions"], 30);
        let first = scratch.run("1", true);
        assert_eq!(first["status"], "warn");
        assert_eq!(first["run"]["id"], plan["run_id"]);
        assert_eq!(first["ecp"]["plan"]["effective_charges"], json!([16, 7]));
        let value = &first["ecp"][prop];
        assert!((value["electron_count"].as_f64().unwrap() - 23.).abs() < 1e-7);
        assert_eq!(
            value["convention"],
            "paired-ecp-frozen-spherical-core-moments/1"
        );
        let other = if prop == "dipole" {
            "quadrupole"
        } else {
            "dipole"
        };
        assert!(first["ecp"].get(other).is_none());
        for workers in ["2", "8"] {
            let repeated = scratch.run(workers, false);
            for key in ["energy", "ecp", "unc"] {
                assert_eq!(first[key], repeated[key]);
            }
        }
        assert_eq!(scratch.run("2", true)["run"]["cached"], true);
        let report = fs::read_to_string(scratch.0.join("report.md")).unwrap();
        assert!(report.contains(&format!("Frozen-core ECP electric {prop}")));
        assert!(
            report.contains("physical nuclear charge centre")
                && report.contains("energy budget does not bound these moments")
        );
    }
}
