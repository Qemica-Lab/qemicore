//! `qemicore worker` and a job naming its workers, as a user runs them:
//!
//! ```text
//! QEMICORE_DIST_TOKEN=<64 hex> qemicore worker --listen 127.0.0.1:0 &
//! QEMICORE_DIST_TOKEN=<64 hex> qemicore run --request water.json --output out.json
//! ```
//!
//! with `engine.workers` naming the addresses the workers printed. The
//! energy and the run id are those of the same job without workers, to the
//! bit.

use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};

use serde_json::{Value, json};

/// A fixed token: the test's workers and coordinator share it.
const TOKEN: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

fn scratch(name: &str) -> PathBuf {
    let root = std::env::temp_dir().join(format!(
        "qemicore-worker-{name}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir(&root).unwrap();
    root
}

fn command(root: &Path) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_qemicore"));
    command
        .current_dir(root)
        .env_clear()
        .env("PATH", root.join("no-executables"))
        .env("RAYON_NUM_THREADS", "2");
    command
}

/// A worker process and the address it printed; killed on drop.
struct Worker {
    child: Child,
    address: String,
}

impl Worker {
    fn start(root: &Path) -> Self {
        let mut child = command(root)
            .env("QEMICORE_DIST_TOKEN", TOKEN)
            .args(["worker", "--listen", "127.0.0.1:0"])
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let mut line = String::new();
        BufReader::new(child.stdout.as_mut().unwrap())
            .read_line(&mut line)
            .unwrap();
        let address = line
            .trim()
            .strip_prefix("listening on ")
            .unwrap_or_else(|| panic!("unexpected first line {line:?}"))
            .to_owned();
        Self { child, address }
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn run(root: &Path, name: &str, job: &Value) -> (Output, Value) {
    std::fs::write(root.join(format!("{name}.json")), job.to_string()).unwrap();
    let output = command(root)
        .env("QEMICORE_DIST_TOKEN", TOKEN)
        .args([
            "run",
            "--request",
            &format!("{name}.json"),
            "--output",
            &format!("{name}.out.json"),
        ])
        .output()
        .unwrap();
    let text = std::fs::read_to_string(root.join(format!("{name}.out.json"))).unwrap();
    (output, serde_json::from_str(&text).unwrap())
}

fn water() -> Value {
    json!({
        "mol": {"geom": "O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587"},
        "method": {"method": "RHF", "basis": "STO-3G"},
        "engine": {"fock": "direct"}
    })
}

#[test]
fn two_worker_processes_reproduce_the_in_process_energy_and_run_id() {
    let root = scratch("water");
    let workers = [Worker::start(&root), Worker::start(&root)];
    let mut distributed = water();
    distributed["engine"]["workers"] =
        json!(workers.iter().map(|w| &w.address).collect::<Vec<_>>());
    let (output, with) = run(&root, "with", &distributed);
    assert!(output.status.success(), "{output:?}");
    let (output, without) = run(&root, "without", &water());
    assert!(output.status.success(), "{output:?}");
    let total = |v: &Value| v["energy"]["total"].as_f64().unwrap().to_bits();
    assert_eq!(total(&with), total(&without));
    assert_eq!(with["run"]["id"], without["run"]["id"]);
    let record = &with["run"]["distributed"];
    assert_eq!(record["tile_tasks"], 1);
    assert_eq!(record["tiles_local"], 0, "{record}");
    assert_eq!(record["tiles_remote"].as_array().unwrap().len(), 2);
    assert!(without["run"].get("distributed").is_none());
}

#[test]
fn a_worker_without_a_token_refuses_to_start() {
    let root = scratch("token");
    let output = command(&root)
        .args(["worker", "--listen", "127.0.0.1:0"])
        .output()
        .unwrap();
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("QEMICORE_DIST_TOKEN"), "{stderr}");
    // And a coordinator without one refuses the job by name, as a result.
    let mut job = water();
    job["engine"]["workers"] = json!(["127.0.0.1:9"]);
    std::fs::write(root.join("job.json"), job.to_string()).unwrap();
    let output = command(&root)
        .args(["run", "--request", "job.json", "--output", "out.json"])
        .output()
        .unwrap();
    assert!(!output.status.success());
    let result: Value =
        serde_json::from_str(&std::fs::read_to_string(root.join("out.json")).unwrap()).unwrap();
    assert!(
        result["error"].to_string().contains("QEMICORE_DIST_TOKEN"),
        "{}",
        result["error"]
    );
}
