//! Standalone extended-envelope analytic-angular model jobs with no executables on PATH.
use qemicore::basis::{
    ecp::{GaussianTerm, LocalEcp, ProjectorChannel, SemilocalEcp},
    ecp_format::{EcpFile, Provenance},
    loader,
};
use serde_json::{Value, json};
use std::{fs, process::Command};

fn request() -> Value {
    let basis = loader::load_str("native bundled basis", loader::STO3G_TEXT).unwrap();
    let model = SemilocalEcp::new(
        LocalEcp::new(1, 0, vec![]).unwrap(),
        vec![
            ProjectorChannel::new(
                0,
                vec![
                    GaussianTerm::new(0, 0.6, 0.01).unwrap(),
                    GaussianTerm::new(0, 4096., 0.02).unwrap(),
                    GaussianTerm::new(0, 0.004, 0.001).unwrap(),
                ],
            )
            .unwrap(),
        ],
    )
    .unwrap();
    let file = EcpFile::new(
        "synthetic standalone model".into(),
        Provenance {
            upstream: "native synthetic fixture".into(),
            upstream_version: "1".into(),
            citation: "no physical validation".into(),
            license: "synthetic test data".into(),
        },
        model,
        &basis,
    )
    .unwrap();
    json!({"schema":"qemicore.model-job/0.1","model_status":"unvalidated-model",
        "atoms":[{"z":1,"position":[0.,0.,0.]},{"z":1,"position":[0.,0.,2.2]}],
        "charge":0,"multiplicity":1,"basis_qbas":loader::STO3G_TEXT,
        "ecps":[{"atom":0,"qecp":file.render().unwrap()}],"task":{"kind":"gradient"}})
}

#[test]
fn standalone_extended_model_selection_reports_cache_and_optimization() {
    let root = std::env::temp_dir().join(format!(
        "qemicore-extended-model-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir(&root).unwrap();
    let input = root.join("request.json");
    let output = root.join("result.json");
    let store = root.join("models.sqlite");
    let run = |request: &Value, expected: i32| {
        let text = request.to_string();
        fs::write(&input, &text).unwrap();
        let completed = Command::new(env!("CARGO_BIN_EXE_qemicore"))
            .current_dir(&root)
            .env_clear()
            .env("PATH", root.join("no-executables"))
            .env("RAYON_NUM_THREADS", "2")
            .args(["model-run", "--request"])
            .arg(&input)
            .arg("--output")
            .arg(&output)
            .arg("--model-store")
            .arg(&store)
            .output()
            .unwrap();
        assert_eq!(completed.status.code(), Some(expected), "{completed:?}");
        assert!(completed.stdout.is_empty());
        assert_eq!(fs::read_to_string(&input).unwrap(), text);
        serde_json::from_slice::<Value>(&fs::read(&output).unwrap()).unwrap()
    };
    let mut request = request();
    let reference = run(&request, 2);
    assert_eq!(reference["error_code"], "INVALID_INPUT");
    request["projector"] = json!("analytic_angular");
    assert_eq!(run(&request, 2)["error_code"], "INVALID_INPUT");
    request["projector"] = json!("analytic_angular_wide");
    assert_eq!(run(&request, 2)["error_code"], "INVALID_INPUT");
    request["projector"] = json!("analytic_angular_extended");
    let native = run(&request, 0);
    assert_ne!(native["content_hash"], reference["content_hash"]);
    assert_eq!(
        native["identity"]["algorithm"],
        "native-model-surface/analytic-angular-extended/1"
    );
    assert_eq!(native["model_status"], "unvalidated-model");
    assert_eq!(
        native["data"]["envelope"],
        json!({"exponent_ratio":1_048_576,"scaled_displacement":512})
    );
    assert_eq!(native["data"]["envelope"], native["identity"]["envelope"]);
    let report = &native["data"]["value_refinement"][0];
    assert!(report["radial_order"].as_u64().unwrap() > 2000);
    assert!(report.get("angular_change").is_none());
    assert!(report.get("polar_order").is_none());
    assert!(report["terms"][0].get("angular_change").is_none());
    let cached = run(&request, 0);
    assert_eq!(cached["run"]["cached"], true);
    assert_eq!(cached["data"], native["data"]);
    request["task"] = json!({"kind":"optimize","max_cycles":1});
    let limited = run(&request, 10);
    assert_eq!(limited["error_code"], "OPT_NO_CONV");
    assert_eq!(limited["data"]["optimization"]["converged"], false);
    assert!(limited["run"]["cached"].is_null());
    request["task"] = json!({"kind":"optimize","max_cycles":64,
        "constraints":[{"kind":"bond","atoms":[0,1],"target":1.8}]});
    let optimized = run(&request, 0);
    assert_eq!(optimized["data"]["optimization"]["converged"], true);
    let cached = run(&request, 0);
    assert_eq!(cached["run"]["cached"], true);
    assert_eq!(cached["data"], optimized["data"]);
    check_spin_limits(&run, &mut request);
    request["projector"] = json!("unknown");
    let rejected = run(&request, 2);
    assert_eq!(rejected["error_code"], "INVALID_INPUT");
    assert!(rejected["content_hash"].is_null());
    fs::remove_dir_all(root).unwrap();
}

fn check_spin_limits(run: &impl Fn(&Value, i32) -> Value, request: &mut Value) {
    request["task"] = json!({"kind":"gradient"});
    request["charge"] = json!(1);
    request["multiplicity"] = json!(2);
    for family in ["uhf", "rohf_roothaan", "rohf_davidson"] {
        request["reference"] = json!(family);
        request["envelope"] = json!({"exponent_ratio":1_048_576,"scaled_displacement":256});
        let fresh = run(request, 0);
        let cached = run(request, 0);
        assert_eq!(cached["data"], fresh["data"]);
        assert_eq!(cached["run"]["cached"], true);
        assert_eq!(fresh["data"]["envelope"], request["envelope"]);
        assert_eq!(fresh["data"]["valence_occupation"], json!([1, 0]));
        assert_eq!(fresh["identity"]["scf"]["reference"], family);
    }
}
