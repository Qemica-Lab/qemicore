//! Providers named on the command line, as a user runs them:
//!
//! ```text
//! qemicore run --request h2o.json --output out.json --provider initial_guess=learned:v3
//! qemicore plan --request h2.json --provider planner=learned:v1
//! ```
//!
//! The flag is the request: the provider's name is written into
//! `task.providers` and so into the run id, and each decision is in the
//! result's `decisions` block.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use serde_json::{Value, json};

fn scratch(name: &str) -> PathBuf {
    let root = std::env::temp_dir().join(format!(
        "qemicore-providers-{name}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir(&root).unwrap();
    root
}

fn qemicore(root: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_qemicore"))
        .current_dir(root)
        .env_clear()
        .env("PATH", root.join("no-executables"))
        .env("RAYON_NUM_THREADS", "2")
        .args(args)
        .output()
        .unwrap()
}

fn water() -> Value {
    json!({
        "mol": {"geom": "O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587", "mult": 1},
        "method": {"method": "RHF", "basis": "STO-3G"}
    })
}

fn run(root: &Path, name: &str, extra: &[&str]) -> Value {
    let mut args = vec![
        "run".to_owned(),
        "--request".to_owned(),
        "job.json".to_owned(),
        "--output".to_owned(),
        format!("{name}.json"),
    ];
    args.extend(extra.iter().map(|s| (*s).to_owned()));
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let output = qemicore(root, &args);
    assert!(output.status.success(), "{output:?}");
    serde_json::from_str(&std::fs::read_to_string(root.join(format!("{name}.json"))).unwrap())
        .unwrap()
}

#[test]
fn a_learned_guess_named_by_flag_is_recorded_and_hashed() {
    let root = scratch("guess");
    std::fs::write(root.join("job.json"), water().to_string()).unwrap();
    let plain = run(&root, "plain", &[]);
    let learned = run(
        &root,
        "learned",
        &["--provider", "initial_guess=learned:v3"],
    );
    assert!(plain.get("decisions").is_none(), "no provider, no block");
    assert_ne!(learned["run"]["id"], plain["run"]["id"]);
    let decision = &learned["decisions"][0];
    assert_eq!(decision["site"], "initial_guess");
    assert_eq!(
        decision["provider"]["id"],
        qemicore::ai::pair_density::PROVIDER_ID
    );
    assert_eq!(decision["provider"]["kind"], "learned");
    assert!(decision["provider"]["model_card"]["card_hash"].is_string());
    // Accepted or not, the same state is reached.
    let (a, b) = (
        plain["energy"]["total"].as_f64().unwrap(),
        learned["energy"]["total"].as_f64().unwrap(),
    );
    assert!((a - b).abs() < 1e-7, "{a} vs {b}");
    // `default` spelled out is the job without it.
    let default = run(&root, "default", &["--provider", "initial_guess=default"]);
    assert_eq!(default["run"]["id"], plain["run"]["id"]);
    assert!(default.get("decisions").is_none());
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn an_unknown_provider_or_site_is_refused_by_name() {
    let root = scratch("refused");
    std::fs::write(root.join("job.json"), water().to_string()).unwrap();
    let output = qemicore(
        &root,
        &[
            "run",
            "--request",
            "job.json",
            "--output",
            "out.json",
            "--provider",
            "initial_guess=learned:v9",
        ],
    );
    assert!(!output.status.success());
    let result: Value =
        serde_json::from_str(&std::fs::read_to_string(root.join("out.json")).unwrap()).unwrap();
    assert_eq!(result["error"]["code"], "UNSUPPORTED", "{result}");
    // The first learned guess and the learned active-space selector were
    // removed (2026-11-18), and version 2 of the guess was dropped for
    // version 3: their names are unknown providers now.
    for removed in [
        "initial_guess=learned:v1",
        "initial_guess=learned:v2",
        "active_space=learned:v1",
    ] {
        let output = qemicore(
            &root,
            &[
                "run",
                "--request",
                "job.json",
                "--output",
                "removed.json",
                "--provider",
                removed,
            ],
        );
        assert!(!output.status.success(), "{removed}");
        let result: Value =
            serde_json::from_str(&std::fs::read_to_string(root.join("removed.json")).unwrap())
                .unwrap();
        assert_eq!(
            result["error"]["code"], "UNSUPPORTED",
            "{removed}: {result}"
        );
        assert!(
            result["error"].to_string().contains("no such provider"),
            "{removed}: {result}"
        );
    }
    let output = qemicore(
        &root,
        &[
            "plan",
            "--request",
            "job.json",
            "--provider",
            "guess=learned:v3",
        ],
    );
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("initial_guess"));
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn a_learned_planner_decides_the_plan() {
    let root = scratch("planner");
    let job = json!({
        "mol": {"geom": "H 0 0 0\nH 0 0 0.7414"},
        "task": {"target": "20 kcal/mol"}
    });
    std::fs::write(root.join("job.json"), job.to_string()).unwrap();
    let output = qemicore(
        &root,
        &[
            "plan",
            "--request",
            "job.json",
            "--provider",
            "planner=learned:v1",
        ],
    );
    assert!(output.status.success(), "{output:?}");
    let plan: Value = serde_json::from_slice(&output.stdout).unwrap();
    let decision = &plan["decisions"][0];
    assert_eq!(decision["site"], "workflow_plan", "{plan}");
    assert_eq!(decision["provider"]["id"], "qemicore.ai.planner.next-knob");
    assert_eq!(plan["spec"]["task"]["providers"]["planner"], "learned:v1");
    let _ = std::fs::remove_dir_all(&root);
}

const WATER: &str = "O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587";
const H2: &str = "H 0 0 0\nH 0 0 0.74";

/// A campaign of finished jobs, run in-process, at `path`.
fn campaign(path: &Path, geometries: &[&str]) {
    use qemicore::workflow::container::sqlite::Campaign;
    let ctx = qemicore::common::ctx::Ctx::new();
    let mut campaign = Campaign::open(path).unwrap();
    for geom in geometries {
        let spec = qemicore::common::schema::job::JobSpec::from_json(
            &json!({"mol": {"geom": geom}, "method": {"method": "RHF", "basis": "STO-3G"}})
                .to_string(),
        )
        .unwrap();
        let id = campaign.add(&spec).unwrap();
        let result = qemicore::workflow::execute(&ctx, &spec).unwrap();
        campaign.finish(id, &result).unwrap();
    }
}

fn train(root: &Path, store: &str, version: &str, out: &str) -> Value {
    let output = qemicore(
        root,
        &[
            "train",
            "--store",
            store,
            "--version",
            version,
            "--out",
            out,
        ],
    );
    assert!(output.status.success(), "{output:?}");
    serde_json::from_slice(&output.stdout).unwrap()
}

/// `learned:v3` names the committed pair-density guess: accepted, recorded,
/// the default's energy. `qemicore train` retrains it on a tiny campaign;
/// `--weights` runs the file under its version, and its hash keys the cache:
/// a second file of the same version is not served the first one's result.
#[test]
#[allow(clippy::too_many_lines)] // one scenario: run, retrain, rerun, re-key
fn the_v3_guess_and_a_locally_retrained_one_run_through_the_job() {
    let root = scratch("flywheel");
    std::fs::write(root.join("job.json"), water().to_string()).unwrap();
    let plain = run(&root, "plain", &[]);
    let v3 = run(&root, "v3", &["--provider", "initial_guess=learned:v3"]);
    let energy = |doc: &Value| doc["energy"]["total"].as_f64().unwrap();
    assert!((energy(&v3) - energy(&plain)).abs() < 1e-7);
    assert_eq!(v3["decisions"][0]["site"], "initial_guess");
    assert_eq!(
        v3["decisions"][0]["provider"]["id"],
        qemicore::ai::pair_density::PROVIDER_ID
    );

    campaign(&root.join("a.qdb"), &[WATER, H2]);
    campaign(&root.join("b.qdb"), &[H2]);
    let first = train(&root, "a.qdb", "v3-test", "a.json");
    assert_eq!(first["retrained"], true);
    assert_eq!(first["name"], "learned:v3-test");
    assert_eq!(first["runs"], 2);
    assert_eq!(first["records"], 2);
    let second = train(&root, "b.qdb", "v3-test", "b.json");
    assert_ne!(first["weights_hash"], second["weights_hash"]);
    assert_ne!(first["store_hash"], second["store_hash"]);
    // Every provider at once: the guess retrained into the directory, the
    // three the store gave nothing to skipped by name.
    let output = qemicore(
        &root,
        &[
            "train",
            "--store",
            "a.qdb",
            "--provider",
            "all",
            "--out",
            "all",
        ],
    );
    assert!(output.status.success(), "{output:?}");
    let all: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(all["trained"][0]["provider"], "initial_guess");
    assert_eq!(all["trained"][0]["name"], "learned:v3-local");
    assert!(root.join("all/initial_guess.json").is_file());
    let skipped: Vec<&str> = all["not_retrained"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| s["provider"].as_str().unwrap())
        .collect();
    assert_eq!(skipped, ["overlap", "planner"]);
    // One provider the store gave nothing is a refusal, not an empty file.
    let output = qemicore(
        &root,
        &["train", "--store", "a.qdb", "--provider", "planner"],
    );
    assert!(!output.status.success());

    let local = |name: &str, weights: &str| {
        run(
            &root,
            name,
            &[
                "--weights",
                weights,
                "--provider",
                "initial_guess=learned:v3-test",
                "--store",
                "cache.qdb",
            ],
        )
    };
    let cached = |doc: &Value| doc["run"]["cached"].as_bool().unwrap_or(false);
    let a = local("a1", "a.json");
    assert!((energy(&a) - energy(&plain)).abs() < 1e-7);
    assert!(!cached(&a));
    assert!(cached(&local("a2", "a.json")));
    // The site may be named before the file.
    let b = local("b1", "initial_guess=b.json");
    assert!(!cached(&b), "another file of one version");
    assert_eq!(
        b["run"]["id"], a["run"]["id"],
        "the run id names the version"
    );
    // Without the file the version is not a provider of this build.
    let output = qemicore(
        &root,
        &[
            "run",
            "--request",
            "job.json",
            "--output",
            "missing.json",
            "--provider",
            "initial_guess=learned:v3-test",
        ],
    );
    assert!(!output.status.success());

    // The store keeps each recorded job's resolved specification beside it.
    let cache = root.join("cache.qdb");
    let rows = qemicore::workflow::query::query(
        &cache,
        &qemicore::workflow::query::Query {
            origin: Some("store".into()),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(rows.len(), 2);
    for row in rows {
        let spec =
            qemicore::workflow::query::stored_spec(&cache, &row.spec_hash, &row.engine_version)
                .unwrap()
                .expect("a stored specification");
        assert!(spec.mol.geom.contains('O'));
    }
    std::fs::remove_dir_all(&root).unwrap();
}
