use super::*;

/// The documented NaCl request through the standalone binary. What the tensor
/// is held against lives in `tests/tests/ecp_polarizability_jobs.rs`; this is
/// the command-line path to it, and what the result says the number is.
#[test]
fn documented_valence_polarizability_plans_runs_reports_and_replays() {
    let scratch = Scratch::new("polarizability");
    let request: Value = serde_json::from_str(include_str!(
        "../../../../doc/examples/ecp-nacl-polarizability.json"
    ))
    .unwrap();
    scratch.write(&request);
    let output = scratch
        .command("2")
        .args(["plan", "--request", "request.json"])
        .output()
        .unwrap();
    assert!(output.status.success(), "{output:?}");
    let plan: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(plan["run_id"], "bac342aa");
    assert_eq!(plan["spec"]["engine"]["response"], "analytic");
    assert_eq!(
        plan["spec"]["method"]["ecp"]["convention"],
        "native-paired-valence-hf-polarizability/1"
    );

    let first = scratch.run("1", true);
    assert_eq!(first["status"], "warn");
    assert_eq!(first["run"]["id"], plan["run_id"]);
    assert_ne!(first["run"]["cached"], true);
    // The all-electron slot stays empty: this is not that quantity.
    assert!(first.get("polarizability").is_none());
    let block = &first["ecp"]["polarizability"];
    assert_eq!(
        block["convention"],
        "paired-ecp-valence-static-dipole-polarizability/1"
    );
    assert_eq!(block["reference"], "RHF");
    assert_eq!(block["core_response"], false);
    assert_eq!(block["replaced_core_electrons"], 20);
    let codes: Vec<_> = first["warnings"]
        .as_array()
        .unwrap()
        .iter()
        .map(|w| w["code"].as_str().unwrap())
        .collect();
    for code in ["ECP_ACCURACY_UNCALIBRATED", "BASIS_NOT_DIFFUSE"] {
        assert!(codes.contains(&code), "{code}: {codes:?}");
    }
    assert!(!codes.contains(&"RESPONSE_SPACE_EMPTY"), "{codes:?}");
    // A linear molecule on z: two equal components across the bond, a larger
    // one along it, and nothing between them.
    let au = |i: usize, j: usize| block["au"][i][j].as_f64().unwrap();
    assert!((au(0, 0) - au(1, 1)).abs() < 1e-7);
    assert!(au(2, 2) > au(0, 0) && au(0, 0) > 0.);
    for (i, j) in [(0, 1), (0, 2), (1, 2)] {
        assert!(au(i, j).abs() < 1e-7, "({i},{j})");
    }

    for workers in ["2", "8"] {
        let repeated = scratch.run(workers, false);
        for key in ["energy", "ecp", "unc", "warnings"] {
            assert_eq!(first[key], repeated[key], "{key} at {workers} workers");
        }
    }
    let replayed = scratch.run("2", true);
    assert_eq!(replayed["run"]["cached"], true);
    assert_eq!(replayed["ecp"], first["ecp"]);
    let report = fs::read_to_string(scratch.0.join("report.md")).unwrap();
    assert!(
        report.contains("Valence-model ECP static polarizability")
            && report.contains("the 20 electrons the potentials replace do not respond")
            && report.contains("Not an all-electron or experimental polarizability")
    );

    // Without the analytic route the request is refused, by field: the schema
    // default is the finite-field route, and the paired SCF takes no field.
    let mut bare = request.clone();
    bare.as_object_mut().unwrap().remove("engine");
    scratch.write(&bare);
    for arguments in [
        &["plan", "--request", "request.json"][..],
        &["run", "--request", "request.json", "--output", "bare.json"],
    ] {
        let command = arguments[0];
        let output = scratch.command("1").args(arguments).output().unwrap();
        assert!(!output.status.success(), "{command}");
        let said = [output.stdout, output.stderr].concat();
        assert!(
            String::from_utf8_lossy(&said).contains("ecp.engine.response"),
            "{command}: {}",
            String::from_utf8_lossy(&said)
        );
    }
}
