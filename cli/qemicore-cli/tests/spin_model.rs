//! Standalone explicit native spin model jobs, with no executables on PATH.
use qemicore::basis::{
    ecp::{GaussianTerm, LocalEcp, ProjectorChannel, SemilocalEcp},
    ecp_format::{EcpFile, Provenance},
    loader,
};
use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
};

fn request() -> Value {
    let basis = loader::load_str("native bundled basis", loader::STO3G_TEXT).unwrap();
    let model = SemilocalEcp::new(
        LocalEcp::new(1, 0, vec![]).unwrap(),
        vec![
            ProjectorChannel::new(
                0,
                vec![
                    GaussianTerm::new(0, 0.6, 0.01).unwrap(),
                    GaussianTerm::new(0, 256., 0.02).unwrap(),
                    GaussianTerm::new(0, 0.004, 0.001).unwrap(),
                ],
            )
            .unwrap(),
        ],
    )
    .unwrap();
    let file = EcpFile::new(
        "synthetic standalone spin model".into(),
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
        "charge":1,"multiplicity":2,"basis_qbas":loader::STO3G_TEXT,
        "ecps":[{"atom":0,"qecp":file.render().unwrap()}],"projector":"analytic_angular_wide",
        "reference":"uhf","task":{"kind":"gradient"}})
}

fn run(root: &Path, request: &Value, expected: i32) -> Value {
    let input = root.join("request.json");
    let output = root.join("result.json");
    let text = request.to_string();
    fs::write(&input, &text).unwrap();
    let completed = Command::new(env!("CARGO_BIN_EXE_qemicore"))
        .current_dir(root)
        .env_clear()
        .env("PATH", root.join("no-executables"))
        .env("RAYON_NUM_THREADS", "2")
        .args(["model-run", "--request"])
        .arg(&input)
        .arg("--output")
        .arg(&output)
        .arg("--model-store")
        .arg(root.join("models.sqlite"))
        .output()
        .unwrap();
    assert_eq!(completed.status.code(), Some(expected), "{completed:?}");
    assert!(completed.stdout.is_empty());
    assert_eq!(fs::read_to_string(&input).unwrap(), text);
    serde_json::from_slice(&fs::read(&output).unwrap()).unwrap()
}

fn directory() -> PathBuf {
    let root = std::env::temp_dir().join(format!(
        "qemicore-spin-model-cli-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir(&root).unwrap();
    root
}

#[test]
fn standalone_spin_model_families_cache_and_optimization_have_distinct_identities() {
    let root = directory();
    let mut hashes = std::collections::BTreeSet::new();
    for (reference, algorithm) in [
        ("uhf", "native-model-surface/analytic-angular-wide/uhf/1"),
        (
            "rohf_roothaan",
            "native-model-surface/analytic-angular-wide/rohf-roothaan/1",
        ),
        (
            "rohf_davidson",
            "native-model-surface/analytic-angular-wide/rohf-davidson/2",
        ),
    ] {
        let mut r = request();
        r["reference"] = json!(reference);
        let fresh = run(&root, &r, 0);
        assert_eq!(fresh["identity"]["algorithm"], algorithm);
        assert_eq!(fresh["identity"]["scf"]["reference"], reference);
        assert_eq!(fresh["identity"]["scf"]["max_iterations"], 256);
        assert_eq!(fresh["model_status"], "unvalidated-model");
        assert_eq!(fresh["data"]["valence_occupation"], json!([1, 0]));
        assert!(hashes.insert(fresh["content_hash"].as_str().unwrap().to_owned()));
        let report = &fresh["data"]["value_refinement"][0];
        assert!(report.get("angular_change").is_none());
        assert!(report.get("polar_order").is_none());
        let hit = run(&root, &r, 0);
        assert_eq!(hit["run"]["cached"], true);
        assert_eq!(hit["data"], fresh["data"]);
        r["task"] = json!({"kind":"optimize","max_cycles":1});
        let limited = run(&root, &r, 10);
        assert_eq!(limited["error_code"], "OPT_NO_CONV");
        assert_eq!(limited["data"]["optimization"]["converged"], false);
        r["task"] = json!({"kind":"optimize","max_cycles":64,
            "constraints":[{"kind":"bond","atoms":[0,1],"target":1.8}]});
        let optimized = run(&root, &r, 0);
        assert_eq!(optimized["data"]["optimization"]["converged"], true);
        let hit = run(&root, &r, 0);
        assert_eq!(hit["run"]["cached"], true);
        assert_eq!(hit["data"], optimized["data"]);
    }
    let mut r = request();
    r["projector"] = json!("analytic_angular");
    let rejected = run(&root, &r, 2);
    assert_eq!(rejected["error_code"], "INVALID_INPUT");
    assert!(rejected["content_hash"].is_null());
    r["projector"] = json!("analytic_angular_wide");
    r["reference"] = json!("auto");
    let rejected = run(&root, &r, 2);
    assert_eq!(rejected["error_code"], "INVALID_INPUT");
    assert!(rejected["content_hash"].is_null());
    fs::remove_dir_all(root).unwrap();
}
