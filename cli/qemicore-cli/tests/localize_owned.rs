//! Ordinary localized descriptors remain standalone across formats and cache.
use qemicore_common::schema::job::JobSpec;
use serde_json::{Value, json};
use std::{fs, path::PathBuf, process::Command};

struct Scratch(PathBuf);
impl Scratch {
    fn new(scheme: &str) -> Self {
        let path = std::env::temp_dir().join(format!(
            "qemicore-localized-{scheme}-{}",
            std::process::id()
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
    fn command(&self, workers: &str) -> Command {
        let binary = std::env::var_os("QEMICORE_TEST_CLI")
            .unwrap_or_else(|| env!("CARGO_BIN_EXE_qemicore").into());
        let mut c = Command::new(binary);
        c.current_dir(&self.0)
            .env_clear()
            .env("PATH", "")
            .env("RAYON_NUM_THREADS", workers)
            .env("TMPDIR", &self.0);
        c
    }
    fn run(&self, file: &str, workers: &str, cached: bool, audit: bool) -> Value {
        let mut c = self.command(workers);
        c.args([
            "run",
            "--request",
            file,
            "--output",
            "result.json",
            "--report",
            "report.md",
        ]);
        if cached {
            c.args(["--store", "cache.qdb"]);
        }
        if audit {
            c.arg("--verify-cache");
        }
        let result = c.output().unwrap();
        assert!(result.status.success(), "{result:?}");
        serde_json::from_slice(&fs::read(self.0.join("result.json")).unwrap()).unwrap()
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}

#[test]
fn both_localizers_json_toml_plans_reports_cache_audits_and_workers_agree() {
    for scheme in ["boys", "pipek-mezey"] {
        let scratch = Scratch::new(scheme);
        let spec: JobSpec = serde_json::from_value(
            json!({"mol":{"geom":"O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587"},
            "method":{"method":"RHF","basis":"6-31G"},"engine":{"stability":{"mode":"off"}},
            "task":{"localize":scheme}}),
        )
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
        let p = &first["props"]["localized"];
        assert_eq!(p["scheme"], scheme);
        assert_eq!(p["orbitals"].as_array().unwrap().len(), 5);
        assert!(p["functional_after"].as_f64().unwrap() > p["functional_before"].as_f64().unwrap());
        for workers in ["2", "8"] {
            let fresh = scratch.run("request.toml", workers, false, false);
            for field in ["energy", "props", "unc"] {
                assert_eq!(fresh[field], first[field]);
            }
            assert_eq!(fresh["run"]["id"], first["run"]["id"]);
        }
        let hit = scratch.run("request.toml", "2", true, false);
        assert_eq!(hit["run"]["cached"], true);
        assert_eq!(hit["props"], first["props"]);
        let audit = scratch.run("request.json", "8", true, true);
        assert_eq!(audit["props"], first["props"]);
        assert!(
            fs::read_to_string(scratch.0.join("report.md"))
                .unwrap()
                .contains("Localized orbitals")
        );
    }
}
