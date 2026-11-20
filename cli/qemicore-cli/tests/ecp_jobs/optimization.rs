use super::{Scratch, Value, fs, json};

#[test]
fn named_optimization_json_toml_reports_audits_and_child_workers() {
    for method in ["ECP-RHF", "ECP-UHF", "ECP-ROHF"] {
        let scratch = Scratch::new(&format!("opt-{method}"));
        let closed = method == "ECP-RHF";
        let mut value = json!({"mol":{"geom":if closed{"Na 0 0 0\nCl 0 0 2.6"}else{"Na 0 0 0"},"mult":if closed{1}else{2}},
            "method":{"method":method,"basis":"LANL2DZ"},"task":{"prop":"optimize"}});
        if closed {
            value["engine"] =
                json!({"opt":{"constraints":[{"kind":"bond","atoms":[1,2],"value":2.38}]}});
        }
        scratch.write(&value);
        let plan = scratch
            .command("2")
            .args(["plan", "--request", "request.json"])
            .output()
            .unwrap();
        assert!(plan.status.success(), "{plan:?}");
        let plan: Value = serde_json::from_slice(&plan.stdout).unwrap();
        let first = scratch.run("1", true);
        assert_eq!(first["status"], "warn");
        assert_eq!(first["opt"]["converged"], true);
        assert_eq!(first["run"]["id"], plan["run_id"]);
        assert_eq!(first["ecp"]["optimization"]["minimum_verified"], false);
        for workers in ["2", "8"] {
            let result = scratch.run(workers, false);
            for field in ["ecp", "opt", "energy", "gradient", "unc"] {
                assert_eq!(result[field], first[field]);
            }
        }
        assert_eq!(scratch.run("2", true)["run"]["cached"], true);
        assert!(
            fs::read_to_string(scratch.0.join("report.md"))
                .unwrap()
                .contains("independent exact final-state replay")
        );
        let spec = qemicore_common::schema::job::JobSpec::from_json(&value.to_string()).unwrap();
        fs::write(scratch.0.join("request.toml"), spec.to_toml().unwrap()).unwrap();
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
        let result: Value =
            serde_json::from_slice(&fs::read(scratch.0.join("toml.json")).unwrap()).unwrap();
        assert_eq!(result["cache_audit"]["outcome"], "matched");
        assert_eq!(result["ecp"], first["ecp"]);
    }
}

#[test]
fn cycle_limit_writes_restartable_geometry_with_failure_exit() {
    let scratch = Scratch::new("opt-limit");
    scratch.write(&json!({"mol":{"geom":"Na 0 0 0\nCl 0 0 2.6"},
        "method":{"method":"ECP-RHF","basis":"LANL2DZ"},"task":{"prop":"optimize"},"engine":{"opt":{"max_cycles":1}}}));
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
    let result: Value =
        serde_json::from_slice(&fs::read(scratch.0.join("result.json")).unwrap()).unwrap();
    assert_eq!(result["status"], "fail");
    assert_eq!(result["error"]["code"], "OPT_NO_CONV");
    assert_eq!(result["opt"]["converged"], false);
    assert_eq!(result["opt"]["cycles"], 1);
    assert!(
        result["ecp"]["optimization"]["evaluations"]
            .as_array()
            .unwrap()
            .len()
            >= 2
    );
    assert_eq!(
        result["opt"]["geometry"],
        result["ecp"]["optimization"]["final_evaluation"]["geometry"]
    );
}

#[test]
fn unsupported_optimizer_requests_are_explicit_cli_refusals() {
    let scratch = Scratch::new("opt-refusal");
    for opt in [
        json!({"coordinates":"internal"}),
        // `verify` is now the opt-in harmonic check; saddle controls stay refused.
        json!({"follow":0}),
        json!({"max_cycles":257}),
        json!({"constraints":[{"kind":"bond","atoms":[1,3]}]}),
    ] {
        scratch.write(&json!({"mol":{"geom":"Na 0 0 0\nCl 0 0 2.6"},"method":{"method":"ECP-RHF","basis":"LANL2DZ"},"task":{"prop":"optimize"},"engine":{"opt":opt}}));
        let output = scratch
            .command("2")
            .args(["plan", "--request", "request.json"])
            .output()
            .unwrap();
        assert!(!output.status.success());
    }
}
