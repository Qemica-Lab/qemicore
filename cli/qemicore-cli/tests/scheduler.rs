//! Cluster batch schedulers, on text only (no cluster):
//!
//! ```text
//! qemicore submit --scheduler slurm job.json --dry-run
//! qemicore jobs status --scheduler pbs --from qstat.txt --json
//! ```

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use serde_json::{Value, json};

fn scratch(name: &str) -> PathBuf {
    let root = std::env::temp_dir().join(format!(
        "qemicore-scheduler-{name}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir(&root).unwrap();
    root
}

fn qemicore(root: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_qemicore"))
        .current_dir(root)
        .env_clear()
        .env("PATH", root.join("no-executables"))
        .args(args)
        .output()
        .unwrap()
}

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../crates/qemicore-workflow/src/scheduler/fixtures")
        .join(name)
}

#[test]
fn a_dry_run_prints_the_script_and_submits_nothing() {
    let root = scratch("dry");
    let job = json!({"mol": {"geom": "H 0 0 0\nH 0 0 0.74"}, "method": {"method": "HF", "basis": "STO-3G"}});
    std::fs::write(root.join("h2.json"), job.to_string()).unwrap();
    let output = qemicore(
        &root,
        &[
            "submit",
            "--scheduler",
            "slurm",
            "h2.json",
            "--time",
            "00:10:00",
            "--partition",
            "debug",
            "--dry-run",
            "--qemicore",
            "/opt/qemicore/bin/qemicore",
        ],
    );
    assert!(output.status.success(), "{output:?}");
    let script = String::from_utf8(output.stdout).unwrap();
    assert!(script.starts_with("#!/bin/sh\n"), "{script}");
    assert!(
        script.contains("#SBATCH --job-name=qemicore-h2\n"),
        "{script}"
    );
    assert!(script.contains("#SBATCH --nodes=1\n"), "{script}");
    assert!(
        script.contains("#SBATCH --exclusive\n"),
        "no --cpus: a whole node, not one core: {script}"
    );
    assert!(script.contains("#SBATCH --partition=debug\n"), "{script}");
    assert!(
        script.contains("QEMICORE='/opt/qemicore/bin/qemicore'"),
        "{script}"
    );
    assert!(script.contains("h2.result.json'"), "{script}");
    assert!(
        !root.join("h2.slurm.sh").exists(),
        "a dry run writes nothing"
    );
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn a_distributed_job_gets_its_workers_and_refuses_a_single_node() {
    let root = scratch("workers");
    let job = json!({
        "mol": {"geom": "H 0 0 0\nH 0 0 0.74"},
        "method": {"method": "RHF", "basis": "STO-3G"},
        "engine": {"fock": "direct", "workers": ["placeholder:1", "placeholder:2"]}
    });
    std::fs::write(root.join("dist.json"), job.to_string()).unwrap();
    let output = qemicore(
        &root,
        &[
            "submit",
            "--scheduler",
            "pbs",
            "dist.json",
            "--queue",
            "workq",
            "--cpus",
            "32",
            "--memory-gib",
            "16",
            "--dry-run",
        ],
    );
    assert!(output.status.success(), "{output:?}");
    let script = String::from_utf8(output.stdout).unwrap();
    assert!(
        script.contains("#PBS -l select=3:ncpus=32:mem=19gb\n"),
        "one node per worker and the coordinator: {script}"
    );
    assert!(script.contains("pbsdsh -h \"$host\""), "{script}");
    assert!(
        script.contains("--workers \"$WORKERS\" --memory-gib 16"),
        "{script}"
    );
    assert!(
        script.contains("worker --listen 0.0.0.0:$PORT --memory-gib 16\""),
        "{script}"
    );
    let coreless = qemicore(
        &root,
        &["submit", "--scheduler", "pbs", "dist.json", "--dry-run"],
    );
    assert!(!coreless.status.success());
    assert!(String::from_utf8_lossy(&coreless.stderr).contains("--cpus"));
    let refused = qemicore(
        &root,
        &[
            "submit",
            "--scheduler",
            "slurm",
            "dist.json",
            "--nodes",
            "1",
            "--dry-run",
        ],
    );
    assert!(!refused.status.success());
    assert!(String::from_utf8_lossy(&refused.stderr).contains("two"));
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn several_job_files_are_one_array_and_torque_has_its_own_syntax() {
    let root = scratch("array");
    for name in ["a", "b", "c"] {
        let job = json!({"mol": {"geom": "H 0 0 0\nH 0 0 0.74"}, "method": {"method": "HF", "basis": "STO-3G"}});
        std::fs::write(root.join(format!("{name}.json")), job.to_string()).unwrap();
    }
    let output = qemicore(
        &root,
        &[
            "submit",
            "--scheduler",
            "torque",
            "a.json",
            "b.json",
            "c.json",
            "--cpus",
            "8",
            "--memory-gib",
            "4",
            "--dry-run",
        ],
    );
    assert!(output.status.success(), "{output:?}");
    let script = String::from_utf8(output.stdout).unwrap();
    assert!(script.contains("#PBS -t 0-2\n"), "{script}");
    assert!(script.contains("#PBS -l nodes=1:ppn=8\n"), "{script}");
    assert!(script.contains("#PBS -l mem=5gb\n"), "{script}");
    assert!(script.contains("case \"$PBS_ARRAYID\" in\n"), "{script}");
    for (n, name) in ["a", "b", "c"].iter().enumerate() {
        assert!(
            script.lines().any(|l| l.starts_with(&format!("{n}) JOB='"))
                && l.contains(&format!("{name}.json'; OUTPUT='"))
                && l.ends_with(&format!("{name}.result.json' ;;"))),
            "element {n}: {script}"
        );
    }
    // One --output cannot name three results.
    let refused = qemicore(
        &root,
        &[
            "submit",
            "--scheduler",
            "slurm",
            "a.json",
            "b.json",
            "--output",
            "r.json",
            "--dry-run",
        ],
    );
    assert!(!refused.status.success());
    assert!(String::from_utf8_lossy(&refused.stderr).contains("array"));
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn threads_is_a_flag_of_any_command_and_wants_a_positive_count() {
    let root = scratch("threads");
    let about = qemicore(&root, &["about", "--threads", "2"]);
    assert!(about.status.success(), "{about:?}");
    for bad in [&["about", "--threads", "0"][..], &["about", "--threads"]] {
        let refused = qemicore(&root, bad);
        assert!(!refused.status.success(), "{bad:?}");
        assert!(
            String::from_utf8_lossy(&refused.stderr).contains("--threads"),
            "{refused:?}"
        );
    }
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn a_saved_queue_listing_is_read_back() {
    let root = scratch("status");
    let output = qemicore(
        &root,
        &[
            "jobs",
            "status",
            "--scheduler",
            "slurm",
            "--json",
            "--from",
            fixture("squeue.txt").to_str().unwrap(),
        ],
    );
    assert!(output.status.success(), "{output:?}");
    let listing: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(listing["jobs"][0]["state"], "running");
    assert_eq!(listing["jobs"][1]["state"], "pending");
    let output = qemicore(
        &root,
        &[
            "jobs",
            "status",
            "--scheduler",
            "pbs",
            "--from",
            fixture("qstat.txt").to_str().unwrap(),
        ],
    );
    assert!(output.status.success(), "{output:?}");
    let text = String::from_utf8(output.stdout).unwrap();
    assert!(
        text.contains("1001.pbs01") && text.contains("held"),
        "{text}"
    );
    // Without a cluster and without --from, the command says where to run.
    let output = qemicore(&root, &["jobs", "status", "--scheduler", "slurm"]);
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("--from"));
    let _ = std::fs::remove_dir_all(&root);
}
