//! Ordinary Hirshfeld-I populations remain standalone across requests and cache replay.
use qemicore_common::schema::job::JobSpec;
use serde_json::{Value, json};
use std::{fs, path::PathBuf, process::Command};

struct Scratch(PathBuf);
impl Scratch {
    fn new(scheme: &str) -> Self {
        let path =
            std::env::temp_dir().join(format!("qemicore-ionic-{scheme}-{}", std::process::id()));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
    fn command(&self, workers: &str) -> Command {
        let binary = std::env::var_os("QEMICORE_TEST_CLI")
            .unwrap_or_else(|| env!("CARGO_BIN_EXE_qemicore").into());
        let mut cmd = Command::new(binary);
        cmd.current_dir(&self.0)
            .env_clear()
            .env("PATH", "")
            .env("RAYON_NUM_THREADS", workers)
            .env("TMPDIR", &self.0);
        cmd
    }
    fn run(&self, file: &str, workers: &str, cached: bool, audit: bool) -> Value {
        let mut cmd = self.command(workers);
        cmd.args([
            "run",
            "--request",
            file,
            "--output",
            "result.json",
            "--report",
            "report.md",
        ]);
        if cached {
            cmd.args(["--store", "cache.qdb"]);
        }
        if audit {
            cmd.arg("--verify-cache");
        }
        let output = cmd.output().unwrap();
        assert!(output.status.success(), "{output:?}");
        serde_json::from_slice(&fs::read(self.0.join("result.json")).unwrap()).unwrap()
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}

#[test]
fn hirshfeld_i_json_toml_plans_reports_cache_audits_and_workers_agree() {
    let scratch = Scratch::new("hirshfeld-i");
    let spec: JobSpec =
            serde_json::from_value(json!({"mol":{"geom":"H 0 0 0", "mult":2},
            "method":{"method":"UHF","basis":"6-31G"}, "task":{"charges":"hirshfeld-i","charge_grid":{"preset":"medium"}}}))
            .unwrap();
    fs::write(scratch.0.join("request.json"), spec.to_json().unwrap()).unwrap();
    fs::write(scratch.0.join("request.toml"), spec.to_toml().unwrap()).unwrap();
    let output = scratch
        .command("1")
        .args(["plan", "--request", "request.json"])
        .output()
        .unwrap();
    assert!(output.status.success(), "{output:?}");
    let plan: Value = serde_json::from_slice(&output.stdout).unwrap();
    let first = scratch.run("request.json", "1", true, false);
    assert_eq!(plan["run_id"], first["run"]["id"]);
    let p = &first["props"]["hirshfeld_i"];
    assert_eq!(p["status"], "computed");
    assert_eq!(p["charges"].as_array().unwrap().len(), 1);
    assert_eq!(p["converged"], true);
    assert!(!p["references"].as_array().unwrap().is_empty());
    for workers in ["2", "8"] {
        let fresh = scratch.run("request.toml", workers, false, false);
        for field in ["energy", "props", "unc"] {
            assert_eq!(first[field], fresh[field]);
        }
        assert_eq!(first["run"]["id"], fresh["run"]["id"]);
    }
    let hit = scratch.run("request.toml", "2", true, false);
    assert_eq!(hit["run"]["cached"], true);
    assert_eq!(hit["props"], first["props"]);
    let audited = scratch.run("request.json", "8", true, true);
    assert_eq!(audited["props"], first["props"]);
    let report = fs::read_to_string(scratch.0.join("report.md")).unwrap();
    assert!(report.contains("### Iterative Hirshfeld populations"));
    assert!(report.contains("hirshfeld-i-native-rohf-spherical/1"));
    assert!(report.contains("Raw, unrenormalized quadrature"));
    assert!(!report.contains("Hirshfeld-I populations unavailable"));
}
