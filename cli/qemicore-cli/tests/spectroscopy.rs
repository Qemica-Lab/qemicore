//! Spectroscopy jobs as a user runs them:
//!
//! ```text
//! qemicore plan --request nmr.json
//! qemicore run --request nmr.json --output nmr.out.json --report nmr.md
//! ```
//!
//! The property's block reaches the result file and the report, and the
//! plan names the run id the run carries.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use serde_json::{Value, json};

fn scratch(name: &str) -> PathBuf {
    let root = std::env::temp_dir().join(format!(
        "qemicore-spectroscopy-{name}-{}-{}",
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
        .env("RAYON_NUM_THREADS", "2")
        .args(args)
        .output()
        .unwrap()
}

fn run(root: &Path, name: &str, job: &Value) -> (Value, String) {
    std::fs::write(root.join(format!("{name}.json")), job.to_string()).unwrap();
    let output = qemicore(
        root,
        &[
            "run",
            "--request",
            &format!("{name}.json"),
            "--output",
            &format!("{name}.out.json"),
            "--report",
            &format!("{name}.md"),
        ],
    );
    assert!(output.status.success(), "{output:?}");
    let result = serde_json::from_str(
        &std::fs::read_to_string(root.join(format!("{name}.out.json"))).unwrap(),
    )
    .unwrap();
    let report = std::fs::read_to_string(root.join(format!("{name}.md"))).unwrap();
    (result, report)
}

#[test]
fn an_nmr_job_is_planned_run_and_reported() {
    let root = scratch("nmr");
    let job = json!({
        "mol": {"geom": "O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587"},
        "method": {"method": "RHF", "basis": "STO-3G"},
        "task": {"prop": "nmr"}
    });
    let (result, report) = run(&root, "nmr", &job);
    let nuclei = result["spectroscopy"]["nmr"]["nuclei"].as_array().unwrap();
    assert_eq!(nuclei.len(), 3);
    assert_eq!(result["spectroscopy"]["nmr"]["gauge"], "giao");
    assert!(report.contains("## NMR shieldings"), "{report}");
    let plan = qemicore(&root, &["plan", "--request", "nmr.json"]);
    assert!(plan.status.success(), "{plan:?}");
    let plan: Value = serde_json::from_slice(&plan.stdout).unwrap();
    assert_eq!(plan["run_id"], result["run"]["id"]);
}

#[test]
fn a_hyperfine_job_of_a_radical_is_run_and_a_closed_shell_one_refused() {
    let root = scratch("hfc");
    let methyl = json!({
        "mol": {"geom": "C 0 0 0\nH 1.079 0 0\nH -0.5395 0.93444 0\nH -0.5395 -0.93444 0", "mult": 2},
        "method": {"method": "UHF", "basis": "STO-3G"},
        "task": {"prop": "hyperfine"}
    });
    let (result, report) = run(&root, "methyl", &methyl);
    let carbon = &result["spectroscopy"]["hyperfine"]["nuclei"][0];
    assert_eq!(carbon["element"], "C");
    assert_eq!(carbon["isotope"], 13);
    assert!(report.contains("## Hyperfine coupling"), "{report}");
    let mut water = methyl.clone();
    water["mol"] = json!({"geom": "O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587"});
    std::fs::write(root.join("water.json"), water.to_string()).unwrap();
    let output = qemicore(
        &root,
        &[
            "run",
            "--request",
            "water.json",
            "--output",
            "water.out.json",
        ],
    );
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("closed-shell molecule"), "{stderr}");
}
