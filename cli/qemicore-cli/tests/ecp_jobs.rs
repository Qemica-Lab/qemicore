//! Ordinary standalone CLI paths for embedded paired ECP energy/gradient jobs.
use serde_json::{Value, json};
use std::{fs, path::PathBuf, process::Command};

#[path = "ecp_jobs/optimization.rs"]
mod optimization;

#[path = "ecp_jobs/moments.rs"]
mod moments;

#[path = "ecp_jobs/ks.rs"]
mod ks;

#[path = "ecp_jobs/ks_optimization.rs"]
mod ks_optimization;

#[path = "ecp_jobs/polarizability.rs"]
mod polarizability;

struct Scratch(PathBuf);
impl Scratch {
    fn new(label: &str) -> Self {
        let path =
            std::env::temp_dir().join(format!("qemicore-ecp-{label}-{}", std::process::id()));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
    fn command(&self, workers: &str) -> Command {
        let binary = std::env::var_os("QEMICORE_TEST_CLI")
            .unwrap_or_else(|| env!("CARGO_BIN_EXE_qemicore").into());
        let mut command = Command::new(binary);
        command
            .current_dir(&self.0)
            .env_clear()
            .env("PATH", "")
            .env("RAYON_NUM_THREADS", workers)
            .env("TMPDIR", &self.0);
        command
    }
    fn write(&self, value: &Value) {
        fs::write(self.0.join("request.json"), value.to_string()).unwrap();
    }
    fn run(&self, workers: &str, cached: bool) -> Value {
        let mut cmd = self.command(workers);
        cmd.args([
            "run",
            "--request",
            "request.json",
            "--output",
            "result.json",
            "--report",
            "report.md",
        ]);
        if cached {
            cmd.args(["--store", "cache.qdb"]);
        }
        let output = cmd.output().unwrap();
        assert!(output.status.success(), "{output:?}");
        serde_json::from_slice(&fs::read(self.0.join("result.json")).unwrap()).unwrap()
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        // Exclusively created test directory containing only this test's outputs.
        fs::remove_dir_all(&self.0).unwrap();
    }
}

#[test]
fn plans_gradients_json_toml_reports_cache_audits_and_child_workers_agree() {
    for method in ["ECP-RHF", "ECP-UHF", "ECP-ROHF"] {
        let scratch = Scratch::new(method);
        let closed = method == "ECP-RHF";
        let value = json!({"mol":{"geom":if closed{"Na 0 0 0\nCl 0 0 2.38"}else{"Na 0 0 0"},"mult":if closed{1}else{2}},
            "method":{"method":method,"basis":"LANL2DZ"},"task":{"prop":"gradient"}});
        scratch.write(&value);
        let output = scratch
            .command("2")
            .args(["plan", "--request", "request.json"])
            .output()
            .unwrap();
        assert!(output.status.success(), "{output:?}");
        let plan: Value = serde_json::from_slice(&output.stdout).unwrap();
        assert_eq!(
            plan["ecp"]["identity"]["data_hash"].as_str().unwrap().len(),
            64
        );
        let fresh = scratch.run("1", true);
        assert_eq!(fresh["status"], "warn");
        assert_eq!(fresh["run"]["id"], plan["run_id"]);
        assert_eq!(fresh["gradient"]["method"], "analytic");
        assert!(fresh["gradient"].get("step").is_none());
        for workers in ["2", "8"] {
            let repeated = scratch.run(workers, false);
            for field in ["energy", "gradient", "ecp", "unc"] {
                assert_eq!(repeated[field], fresh[field]);
            }
        }
        assert_eq!(scratch.run("2", true)["run"]["cached"], true);
        let report = fs::read_to_string(scratch.0.join("report.md")).unwrap();
        assert!(report.contains("effective-ion repulsion"));
        let job = qemicore_common::schema::job::JobSpec::from_json(&value.to_string()).unwrap();
        fs::write(scratch.0.join("request.toml"), job.to_toml().unwrap()).unwrap();
        let output = scratch
            .command("2")
            .args(["run", "--request", "request.toml", "--output", "toml.json"])
            .output()
            .unwrap();
        assert!(output.status.success(), "{output:?}");
        let from_toml: Value =
            serde_json::from_slice(&fs::read(scratch.0.join("toml.json")).unwrap()).unwrap();
        assert_eq!(from_toml["run"]["id"], fresh["run"]["id"]);
        assert_eq!(from_toml["ecp"], fresh["ecp"]);
        let output = scratch
            .command("2")
            .args([
                "run",
                "--request",
                "request.json",
                "--output",
                "audit.json",
                "--store",
                "cache.qdb",
                "--verify-cache",
            ])
            .output()
            .unwrap();
        assert!(output.status.success(), "{output:?}");
        let audit: Value =
            serde_json::from_slice(&fs::read(scratch.0.join("audit.json")).unwrap()).unwrap();
        assert_eq!(audit["cache_audit"]["outcome"], "matched");
    }
}

#[test]
fn iron_symbols_pair_identity_and_native_child_workers_reach_standalone_jobs() {
    let scratch = Scratch::new("iron");
    let request = json!({"mol":{"geom":"Fe 0 0 0\nCl 0 0 2.38","mult":6},
        "method":{"method":"ECP-UHF","basis":"LANL2DZ"}});
    scratch.write(&request);
    let output = scratch
        .command("2")
        .args(["plan", "--request", "request.json"])
        .output()
        .unwrap();
    assert!(output.status.success(), "{output:?}");
    let plan: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(plan["formula"], "ClFe");
    assert_eq!(plan["basis"]["functions"], 30);
    assert_eq!(plan["ecp"]["physical_electrons"], 43);
    assert_eq!(plan["ecp"]["removed_core_electrons"], 20);
    let first = scratch.run("1", true);
    assert_eq!(first["status"], "warn");
    assert_eq!(first["formula"], "ClFe");
    assert_eq!(first["run"]["id"], plan["run_id"]);
    assert_eq!(first["ecp"]["plan"]["effective_charges"], json!([16, 7]));
    for workers in ["2", "8"] {
        let next = scratch.run(workers, false);
        for key in ["energy", "ecp", "unc"] {
            assert_eq!(first[key], next[key]);
        }
    }
    assert_eq!(scratch.run("2", true)["run"]["cached"], true);
    let report = fs::read_to_string(scratch.0.join("report.md")).unwrap();
    assert!(report.contains("ClFe") && report.contains("effective-ion repulsion"));
}

#[test]
fn capabilities_and_refusals_do_not_offer_general_ecp_or_all_electron_fallback() {
    let scratch = Scratch::new("scope");
    let output = scratch.command("1").arg("capabilities").output().unwrap();
    assert!(output.status.success());
    let caps: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(caps["ecp"]["elements"], json!(["Na", "Cl", "Fe"]));
    assert_eq!(caps["ecp"]["external_runtime"], false);
    for (method, basis, prop) in [
        ("RHF", "LANL2DZ", "energy"),
        ("ECP-RHF", "STO-3G", "energy"),
        ("ECP-RHF", "LANL2DZ", "hyperpolarizability"),
    ] {
        scratch.write(&json!({"mol":{"geom":"Na 0 0 0\nCl 0 0 2.38"},"method":{"method":method,"basis":basis},"task":{"prop":prop}}));
        let output = scratch
            .command("1")
            .args(["plan", "--request", "request.json"])
            .output()
            .unwrap();
        assert!(!output.status.success());
    }
}
