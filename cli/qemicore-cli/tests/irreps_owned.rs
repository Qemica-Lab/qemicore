//! Standalone orbital labels, including unrestricted spin delivery.
use qemicore_common::schema::job::JobSpec;
use serde_json::{Value, json};
use std::{fs, path::PathBuf, process::Command};

struct Scratch(PathBuf);
impl Scratch {
    fn new(name: &str) -> Self {
        let path =
            std::env::temp_dir().join(format!("qemicore-irreps-{name}-{}", std::process::id()));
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
fn restricted_and_unrestricted_labels_are_standalone_across_formats_reports_cache_and_workers() {
    for (name, geom, method, mult, count) in [
        (
            "water",
            "O 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692",
            "RHF",
            1,
            7,
        ),
        ("radical", "O 0 0 0\nH 0 0 0.97", "UHF", 2, 6),
    ] {
        let scratch = Scratch::new(name);
        let spec: JobSpec = serde_json::from_value(json!({"mol":{"geom":geom,"mult":mult},
            "method":{"method":method,"basis":"STO-3G"},"engine":{"stability":{"mode":"off"}},"task":{"irreps":true}})).unwrap();
        fs::write(scratch.0.join("request.json"), spec.to_json().unwrap()).unwrap();
        fs::write(scratch.0.join("request.toml"), spec.to_toml().unwrap()).unwrap();
        let planned = scratch
            .command("1")
            .args(["plan", "--request", "request.json"])
            .output()
            .unwrap();
        assert!(planned.status.success(), "{planned:?}");
        let plan: Value = serde_json::from_slice(&planned.stdout).unwrap();
        let first = scratch.run("request.json", "1", true, false);
        assert_eq!(plan["run_id"], first["run"]["id"]);
        let b = &first["props"]["irreps"];
        assert_eq!(b["group"], "C2v");
        assert_eq!(b["labels"].as_array().unwrap().len(), count);
        assert_eq!(b["beta_labels"].is_array(), method == "UHF");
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
                .contains("Orbital symmetry in C2v")
        );
    }
}
