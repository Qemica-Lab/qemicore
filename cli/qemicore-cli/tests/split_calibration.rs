//! Self-contained explicit calibration survives the real CLI boundary offline.
use qemicore_common::schema::job::JobSpec;
use serde_json::{Value, json};
use std::{
    fs,
    path::PathBuf,
    process::{Command, Output},
};

struct Scratch(PathBuf);
impl Drop for Scratch {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}
impl Scratch {
    fn command(&self, workers: usize, args: &[&str]) -> Output {
        let binary = std::env::var_os("QEMICORE_TEST_CLI")
            .unwrap_or_else(|| env!("CARGO_BIN_EXE_qemicore").into());
        Command::new(binary)
            .current_dir(&self.0)
            .env_clear()
            .env("PATH", "")
            .env("RAYON_NUM_THREADS", workers.to_string())
            .env("TMPDIR", &self.0)
            .args(args)
            .output()
            .unwrap()
    }
    fn read(&self, name: &str) -> Value {
        serde_json::from_slice(&fs::read(self.0.join(name)).unwrap()).unwrap()
    }
}

fn scratch() -> (Scratch, JobSpec) {
    // Two tests share this helper and one process, and the clock is coarser
    // than its unit, so the time alone does not make a name unique.
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let next = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let stamp = format!("{stamp}-{next}");
    let scratch = Scratch(
        std::env::temp_dir().join(format!("qemicore-split-job-{}-{stamp}", std::process::id())),
    );
    fs::create_dir(&scratch.0).unwrap();
    let artifact: Value = serde_json::from_str(include_str!(
        "../../../tests/fixtures/split-calibration-synthetic.json"
    ))
    .unwrap();
    let spec: JobSpec = serde_json::from_value(json!({
        "mol":{"geom":"H 0 0 0\nH 0 0 0.74"},
        "method":{"method":"RHF","basis":"STO-3G"},
        "engine":{"stability":{"mode":"off"}},
        "task":{"split_calibration":{"artifact":artifact}}
    }))
    .unwrap();
    fs::write(scratch.0.join("request.json"), spec.to_json().unwrap()).unwrap();
    fs::write(scratch.0.join("request.toml"), spec.to_toml().unwrap()).unwrap();
    (scratch, spec)
}

#[test]
fn inline_artifact_plans_runs_reports_and_caches_without_checkout_or_executables() {
    let (scratch, _) = scratch();
    let capabilities = scratch.command(1, &["capabilities", "--json"]);
    assert!(capabilities.status.success(), "{capabilities:?}");
    let capabilities: Value = serde_json::from_slice(&capabilities.stdout).unwrap();
    assert!(
        capabilities
            .to_string()
            .contains("task.split_calibration.artifact")
    );
    let mut reference = None;
    for workers in [1, 2, 8] {
        for request in ["request.json", "request.toml"] {
            let plan = scratch.command(workers, &["plan", "--request", request]);
            assert!(plan.status.success(), "{plan:?}");
            let plan: Value = serde_json::from_slice(&plan.stdout).unwrap();
            assert_eq!(plan["calibration"][0]["status"], "unverified");
            assert_eq!(
                plan["calibration"][0]["split_artifact"]["validation_count"],
                8
            );
            let output = scratch.command(
                workers,
                &[
                    "run",
                    "--request",
                    request,
                    "--output",
                    "result.json",
                    "--report",
                    "report.md",
                ],
            );
            assert!(output.status.success(), "{output:?}");
            let mut value = scratch.read("result.json");
            assert_eq!(value["run"]["id"], plan["run_id"]);
            assert_eq!(value["status"], "ok");
            value["run"].as_object_mut().unwrap().remove("wall_seconds");
            let value = serde_json::to_vec(&value).unwrap();
            if let Some(reference) = &reference {
                assert_eq!(&value, reference);
            } else {
                reference = Some(value);
            }
            let report = fs::read_to_string(scratch.0.join("report.md")).unwrap();
            assert!(report.contains("Explicit split artifact"));
            assert!(report.contains("not certified job coverage"));
        }
    }
    let args = [
        "run",
        "--request",
        "request.json",
        "--output",
        "cached.json",
        "--store",
        "cache.qdb",
    ];
    assert!(scratch.command(1, &args).status.success());
    // The wire schema omits false; cache hits explicitly serialize true.
    assert!(scratch.read("cached.json")["run"].get("cached").is_none());
    assert!(scratch.command(8, &args).status.success());
    assert_eq!(scratch.read("cached.json")["run"]["cached"], true);
}

#[test]
fn altered_artifact_refuses_plan_and_run_without_success_output() {
    let (scratch, mut spec) = scratch();
    spec.task.split_calibration.as_mut().unwrap().artifact["models"]["RHF/STO-3G"]["median"] =
        0.0.into();
    fs::write(scratch.0.join("bad.json"), spec.to_json().unwrap()).unwrap();
    assert!(
        !scratch
            .command(1, &["plan", "--request", "bad.json"])
            .status
            .success()
    );
    assert!(
        !scratch
            .command(
                1,
                &[
                    "run",
                    "--request",
                    "bad.json",
                    "--output",
                    "bad-result.json"
                ]
            )
            .status
            .success()
    );
    if scratch.0.join("bad-result.json").exists() {
        assert_ne!(scratch.read("bad-result.json")["status"], "ok");
    }
}
