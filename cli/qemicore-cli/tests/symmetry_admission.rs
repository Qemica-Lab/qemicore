//! Native symmetry reporting and thermal delivery without external executables.
use qemicore_common::schema::job::JobSpec;
use serde_json::{Value, json};
use std::{fs, path::PathBuf, process::Command};

struct Scratch(PathBuf);
impl Drop for Scratch {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}
impl Scratch {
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
    fn run(&self, file: &str, workers: &str, cache: bool) -> Value {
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
        if cache {
            c.args(["--store", "cache.qdb"]);
        }
        let out = c.output().unwrap();
        assert!(out.status.success(), "{out:?}");
        serde_json::from_slice(&fs::read(self.0.join("result.json")).unwrap()).unwrap()
    }
}

#[test]
fn ordinary_symmetry_and_thermochemistry_survive_formats_reports_cache_and_workers() {
    for thermal in [false, true] {
        let scratch = Scratch(std::env::temp_dir().join(format!(
            "qemicore-symmetry-{thermal}-{}",
            std::process::id()
        )));
        fs::create_dir(&scratch.0).unwrap();
        let spec: JobSpec = serde_json::from_value(json!({
            "mol":{"geom":if thermal {"H 0 0 0\nH 0 0 0.74"} else {"O 0 0 0\nH 0 0.757 0.587\nH 0 -0.75702 0.58701"}},
            "method":{"method":"RHF","basis":"STO-3G"},
            "engine":{"stability":{"mode":"off"}},
            "task":{"prop":if thermal {"frequencies"} else {"energy"}}
        })).unwrap();
        fs::write(scratch.0.join("request.json"), spec.to_json().unwrap()).unwrap();
        fs::write(scratch.0.join("request.toml"), spec.to_toml().unwrap()).unwrap();
        let planned = scratch
            .command("1")
            .args(["plan", "--request", "request.json"])
            .output()
            .unwrap();
        assert!(planned.status.success(), "{planned:?}");
        let plan: Value = serde_json::from_slice(&planned.stdout).unwrap();
        let first = scratch.run("request.json", "1", true);
        assert_eq!(plan["run_id"], first["run"]["id"]);
        if thermal {
            assert_eq!(first["thermo"]["symmetry_number"], 2);
        } else {
            assert_eq!(first["symmetry"]["point_group"], "Cs");
            assert_eq!(first["symmetry"]["nearly"]["point_group"], "C2v");
        }
        for workers in ["2", "8"] {
            let fresh = scratch.run("request.toml", workers, false);
            for field in ["energy", "symmetry", "thermo", "warnings", "unc"] {
                assert_eq!(fresh[field], first[field]);
            }
        }
        let hit = scratch.run("request.toml", "2", true);
        assert_eq!(hit["run"]["cached"], true);
        assert_eq!(hit["symmetry"], first["symmetry"]);
        assert_eq!(hit["thermo"], first["thermo"]);
        let report = fs::read_to_string(scratch.0.join("report.md")).unwrap();
        assert!(report.contains(if thermal { "Dinfh" } else { "C2v" }));
    }
}
