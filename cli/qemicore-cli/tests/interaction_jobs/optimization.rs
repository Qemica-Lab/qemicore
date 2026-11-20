//! Public optimize JSON/TOML, native cache replay and thread-identical results.
use super::*;

#[test]
fn standalone_optimization_example_converges_and_replays_without_external_tools() {
    let root = std::env::temp_dir().join(format!(
        "qemicore-optimization-cli-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir(&root).unwrap();
    let spec = JobSpec::from_toml(include_str!(
        "../../../../doc/examples/shared-interaction-optimization.toml"
    ))
    .unwrap();
    fs::write(root.join("request.json"), spec.to_json().unwrap()).unwrap();
    fs::write(root.join("request.toml"), spec.to_toml().unwrap()).unwrap();
    fresh_threads(&root);
    let actual = result(&root);
    let opt = &actual["opt"];
    assert_eq!(opt["converged"], true);
    assert!(opt["cycles"].as_u64().unwrap() > 0);
    assert!(opt.get("verification").is_none());
    assert!(opt["retained"]["evaluations"].as_array().unwrap().len() > 1);
    assert_eq!(opt["retained"]["request"]["step_bohr"], 0.001);
    assert_eq!(
        opt["geometry"],
        actual["gradient"]["retained"]["primary_geometry"]["positions_bohr"]
    );
    cache_and_audit(&root);
    assert_eq!(result(&root)["opt"], *opt);
    let output = command(&root, "2")
        .args(["capabilities", "--json"])
        .output()
        .unwrap();
    assert!(output.status.success());
    let caps: Value = serde_json::from_slice(&output.stdout).unwrap();
    let opt = &caps["retained_interaction"]["optimization"];
    assert_eq!(opt["coordinates"], "cartesian");
    assert_eq!(opt["max_cycles"], 256);
    assert_eq!(opt["hessian"], false);
    assert_eq!(opt["external_resources_required"], false);
    assert_eq!(opt["verification_in_progress"], false);
    assert_eq!(
        opt["cache_validation"],
        "complete-native-trajectory-and-final-result-replay"
    );
    for entry in fs::read_dir(&root).unwrap() {
        fs::remove_file(entry.unwrap().path()).unwrap();
    }
    fs::remove_dir(&root).unwrap();
}
