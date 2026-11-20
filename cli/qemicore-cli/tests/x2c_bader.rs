//! Executable-only X2C Bader JSON/TOML/report/cache contract.
use serde_json::{Value, json};
use std::{fs, path::PathBuf, process::Command};

struct Scratch(PathBuf);
impl Scratch {
    fn new() -> Self {
        let path =
            std::env::temp_dir().join(format!("qemicore-x2c-bader-cli-{}", std::process::id()));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
    fn command(&self) -> Command {
        let executable = std::env::var_os("QEMICORE_TEST_BINARY")
            .unwrap_or_else(|| env!("CARGO_BIN_EXE_qemicore").into());
        let mut command = Command::new(executable);
        command
            .current_dir(&self.0)
            .env_clear()
            .env("PATH", "")
            .env(
                "RAYON_NUM_THREADS",
                std::env::var("RAYON_NUM_THREADS").unwrap_or_else(|_| "2".into()),
            );
        command
    }
    fn run(&self, request: &str, audit: bool) -> Value {
        let mut command = self.command();
        command.args([
            "run",
            "--request",
            request,
            "--output",
            "result.json",
            "--report",
            "report.md",
            "--store",
            "cache.qdb",
        ]);
        if audit {
            command.arg("--verify-cache");
        }
        let output = command.output().unwrap();
        assert!(output.status.success(), "{output:?}");
        serde_json::from_slice(&fs::read(self.0.join("result.json")).unwrap()).unwrap()
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        // Only this test's exclusively-created requests/results/database.
        fs::remove_dir_all(&self.0).unwrap();
    }
}

#[test]
fn all_families_json_toml_reports_capabilities_and_native_cache_audit() {
    let scratch = Scratch::new();
    let output = scratch
        .command()
        .args(["capabilities", "--json"])
        .output()
        .unwrap();
    assert!(output.status.success());
    let cap: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(cap["x2c"]["bader"]["result"], "x2c.bader");
    assert_eq!(cap["x2c"]["bader"]["physical_spin_populations"], false);
    assert_eq!(cap["x2c"]["bader"]["additional_scf_solves"], 0);
    assert_eq!(cap["x2c"]["bader"]["verification_in_progress"], false);
    for method in ["X2C-RHF", "X2C-UHF", "X2C-ROHF", "X2C-RKS", "X2C-UKS"] {
        let mut job = qemicore_common::schema::job::JobSpec::from_toml(include_str!(
            "../../../doc/examples/x2c-bader.toml"
        ))
        .unwrap();
        job.method.method = method.into();
        let open = ["X2C-UHF", "X2C-ROHF", "X2C-UKS"].contains(&method);
        if open {
            job.mol.geom = "Li 0 0 0".into();
            job.mol.mult = 2;
        }
        let mut value = serde_json::to_value(&job).unwrap();
        if method.ends_with("KS") {
            value["method"]["functional"] = json!("PBE0");
            value["engine"]["grid"] = json!({"preset":"coarse"});
        }
        fs::write(scratch.0.join("request.json"), value.to_string()).unwrap();
        let output = scratch
            .command()
            .args(["plan", "--request", "request.json"])
            .output()
            .unwrap();
        assert!(output.status.success(), "{output:?}");
        let planned: Value = serde_json::from_slice(&output.stdout).unwrap();
        let first = scratch.run("request.json", false);
        assert_eq!(first["status"], "warn");
        assert_eq!(first["run"]["id"], planned["run_id"]);
        assert_eq!(
            first["x2c"]["bader"]["populations"]["density"],
            "sf-x2c-rkb-spin-summed/1"
        );
        assert!(first["x2c"]["bader"]["populations"].get("spin").is_none());
        let warm = scratch.run("request.json", false);
        assert_eq!(warm["run"]["cached"], true);
        let job = qemicore_common::schema::job::JobSpec::from_json(&value.to_string()).unwrap();
        fs::write(scratch.0.join("request.toml"), job.to_toml().unwrap()).unwrap();
        let audit = scratch.run("request.toml", true);
        assert_eq!(audit["cache_audit"]["outcome"], "matched");
        assert_eq!(audit["x2c"], first["x2c"]);
        let report = fs::read_to_string(scratch.0.join("report.md")).unwrap();
        assert!(
            report.contains("Picture-changed scalar-density populations")
                && report.contains("does not bound these charges")
        );
    }
}
