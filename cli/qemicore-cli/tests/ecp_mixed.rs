//! Embedded composite jobs through a standalone executable with no runtime PATH.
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
        Command::new(
            std::env::var_os("QEMICORE_TEST_CLI")
                .unwrap_or_else(|| env!("CARGO_BIN_EXE_qemicore").into()),
        )
        .current_dir(&self.0)
        .env_clear()
        .env("PATH", "")
        .env("RAYON_NUM_THREADS", workers.to_string())
        .env("TMPDIR", &self.0)
        .args(args)
        .output()
        .unwrap()
    }
    fn read(&self) -> Value {
        serde_json::from_slice(&fs::read(self.0.join("result.json")).unwrap()).unwrap()
    }
}

#[test]
fn mixed_jobs_plan_run_report_and_refuse_implicit_fallback_without_external_resources() {
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let scratch = Scratch(
        std::env::temp_dir().join(format!("qemicore-mixed-{}-{stamp}", std::process::id())),
    );
    fs::create_dir(&scratch.0).unwrap();
    let request = include_str!("../../../doc/examples/ecp-nah-mixed-gradient.json");
    fs::write(scratch.0.join("request.json"), request).unwrap();
    let caps = scratch.command(1, &["capabilities", "--json"]);
    assert!(caps.status.success(), "{caps:?}");
    let caps: Value = serde_json::from_slice(&caps.stdout).unwrap();
    assert_eq!(
        caps["ecp"]["composite"]["all_electron_elements"],
        json!(["H", "He"])
    );
    assert_eq!(caps["ecp"]["composite"]["arbitrary_assignments"], false);
    let mut reference = None;
    for workers in [1, 2, 8] {
        let plan = scratch.command(workers, &["plan", "--request", "request.json"]);
        assert!(plan.status.success(), "{plan:?}");
        let plan: Value = serde_json::from_slice(&plan.stdout).unwrap();
        assert_eq!(plan["basis"]["name"], "LANL2DZ+6-31G");
        assert_eq!(plan["ecp"]["effective_charges"], json!([1, 1]));
        let output = scratch.command(
            workers,
            &[
                "run",
                "--request",
                "request.json",
                "--output",
                "result.json",
                "--report",
                "report.md",
            ],
        );
        assert!(output.status.success(), "{output:?}");
        let result = scratch.read();
        assert_eq!(result["status"], "warn");
        assert_eq!(result["ecp"]["plan"]["removed_core_electrons"], 10);
        assert_eq!(result["ecp"]["physical_accuracy_certified"], false);
        assert_eq!(result["ecp"]["plan"]["identity"], plan["ecp"]["identity"]);
        let science =
            json!({"energy":result["energy"],"ecp":result["ecp"],"gradient":result["gradient"]});
        if let Some(expected) = reference.as_ref() {
            assert_eq!(&science, expected);
        }
        reference = Some(science);
        let report = fs::read_to_string(scratch.0.join("report.md")).unwrap();
        assert!(report.contains("LANL2DZ+6-31G"));
        assert!(report.contains("BSD-3-Clause"));
    }
    let mut plain: Value = serde_json::from_str(request).unwrap();
    plain["method"]["basis"] = json!("LANL2DZ");
    fs::write(scratch.0.join("plain.json"), plain.to_string()).unwrap();
    let output = scratch.command(
        1,
        &["run", "--request", "plain.json", "--output", "refused.json"],
    );
    assert!(!output.status.success());
}
