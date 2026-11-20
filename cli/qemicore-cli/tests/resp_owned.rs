//! Complete ordinary RESP delivery without external executables or data.
use qemicore_common::schema::job::JobSpec;
use serde_json::{Value, json};
use std::{fs, path::PathBuf, process::Command};

struct Scratch(PathBuf);
impl Scratch {
    fn new(kind: usize) -> Self {
        let path =
            std::env::temp_dir().join(format!("qemicore-resp-owned-{kind}-{}", std::process::id()));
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
    fn run(&self, file: &str, workers: &str, cached: bool, audit: bool) -> Value {
        let mut command = self.command(workers);
        command.args([
            "run",
            "--request",
            file,
            "--output",
            "result.json",
            "--report",
            "report.md",
        ]);
        if cached {
            command.args(["--store", "cache.qdb"]);
        }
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
        fs::remove_dir_all(&self.0).unwrap();
    }
}

fn spec(kind: usize) -> JobSpec {
    let mut value = json!({"mol":{"geom":"O 0 0 0\nH 0.7586 0 0.5043\nH -0.7586 0 0.5043"},
        "method":{"method":"RHF","basis":"6-31G"},"engine":{"stability":{"mode":"off"}},
        "task":{"charges":"resp-two-stage","resp":{"stage_two_free":[0,1,2],"stage_two_equivalences":[[1,2]]}}});
    if kind == 1 || kind == 3 {
        value["task"].as_object_mut().unwrap().remove("resp");
        value["task"]["resp_topology"] = json!({"bonds":[[0,1,1],[0,2,1]]});
    }
    if kind >= 2 {
        value["task"]["resp_ensemble"] = json!({"conformers":[{"geom":"O 0.2 0 0\nH 0.95 0.1 0.56\nH -0.53 -0.1 0.56"}],"weights":[1.0,3.0]});
    }
    if kind == 4 {
        value["task"].as_object_mut().unwrap().remove("resp");
        let sites: Vec<_> = (0..2)
            .flat_map(|conformer| {
                (0..3).map(move |atom| json!({"conformer":conformer,"atom":atom}))
            })
            .collect();
        value["task"]["resp_ensemble"]["variables"] =
            json!({"stage_one_equivalences":[],"stage_two_equivalences":[],"stage_two_free":sites});
    }
    serde_json::from_value(value).unwrap()
}

#[test]
fn all_resp_variants_json_toml_plans_reports_cache_audits_and_workers_agree() {
    for kind in 0..5 {
        let scratch = Scratch::new(kind);
        let spec = spec(kind);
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
        assert_eq!(
            first["props"]["resp"]["status"],
            if kind == 4 {
                "computed_mapped"
            } else {
                "computed"
            }
        );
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
        assert!(report.contains("RESP"));
        assert!(!report.contains("RESP unavailable"));
    }
}
