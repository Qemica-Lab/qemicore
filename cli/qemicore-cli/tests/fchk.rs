//! `qemicore run --fchk`, as a user types it: the orbitals of a
//! Hartree-Fock or Kohn-Sham single point as a formatted checkpoint file.
//!
//! ```text
//! qemicore run -r water.json -o water.out.json --fchk water.fchk
//! ```
//!
//! The file's contents are held to an independent reconstruction of its
//! basis in the workspace test `fchk_export_jobs`; here the command is held
//! to writing the file the request describes, with the job's energy in it.

#![allow(
    clippy::float_cmp,
    clippy::too_many_lines,
    reason = "tests compare engine output to the bit and keep one scenario per function"
)]

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use serde_json::Value;

/// A fresh directory for one test.
fn scratch(name: &str) -> PathBuf {
    let root = std::env::temp_dir().join(format!(
        "qemicore-fchk-{name}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir(&root).unwrap();
    root
}

/// Run `qemicore <line>` in `root`, the line split at white space as a shell
/// would split it.
fn qemicore(root: &Path, line: &str) -> Output {
    Command::new(env!("CARGO_BIN_EXE_qemicore"))
        .current_dir(root)
        .env_clear()
        .env("PATH", root.join("no-executables"))
        .env("RAYON_NUM_THREADS", "2")
        .args(line.split_whitespace())
        .output()
        .unwrap()
}

fn code(output: &Output) -> i32 {
    output.status.code().expect("exited")
}

fn read_json(path: &Path) -> Value {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    serde_json::from_slice(&bytes).unwrap()
}

fn number(value: &Value) -> f64 {
    value
        .as_f64()
        .unwrap_or_else(|| panic!("not a number: {value}"))
}

/// Run a job that must succeed and return its result document.
fn job(root: &Path, line: &str, output: &str) -> Value {
    let ran = qemicore(root, line);
    assert_eq!(code(&ran), 0, "{line}: {ran:?}");
    let document = read_json(&root.join(output));
    assert!(document["error"].is_null(), "{line}: {}", document["error"]);
    document
}

const WATER: &str = r#""mol":{"geom":"O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587"}"#;

/// The value of a scalar entry of a checkpoint file.
fn scalar(text: &str, name: &str) -> f64 {
    let line = text
        .lines()
        .find(|line| line.len() > 49 && line[..40].trim_end() == name)
        .unwrap_or_else(|| panic!("no entry {name}"));
    line[49..].trim().parse().unwrap()
}

#[test]
fn a_job_writes_its_orbitals_as_a_formatted_checkpoint() {
    let root = scratch("write");
    std::fs::write(
        root.join("water.json"),
        format!(r#"{{{WATER},"method":{{"method":"RHF","basis":"6-31G*"}}}}"#),
    )
    .unwrap();
    let result = job(
        &root,
        "run -r water.json -o water.out.json --fchk water.fchk",
        "water.out.json",
    );
    let text = std::fs::read_to_string(root.join("water.fchk")).unwrap();
    assert!(text.starts_with("qemicore RHF/6-31G*"), "{}", &text[..60]);
    for (name, expected) in [
        ("Number of atoms", 3.0_f64),
        ("Number of electrons", 10.0),
        ("Number of basis functions", 19.0),
    ] {
        assert_eq!(scalar(&text, name).to_bits(), expected.to_bits(), "{name}");
    }
    assert_eq!(
        scalar(&text, "Total Energy").to_bits(),
        number(&result["energy"]["total"]).to_bits()
    );
    assert!(text.contains("Alpha MO coefficients") && !text.contains("Beta MO coefficients"));

    // The flag is the request: the same job without it has another id.
    let plain = job(
        &root,
        "run -r water.json -o plain.out.json",
        "plain.out.json",
    );
    assert_ne!(plain["run"]["id"], result["run"]["id"]);
    assert_eq!(plain["energy"]["total"], result["energy"]["total"]);

    // A document that asks and is given no place for the file.
    std::fs::write(
        root.join("asks.json"),
        format!(
            r#"{{{WATER},"method":{{"method":"RHF","basis":"STO-3G"}},"task":{{"fchk":true}}}}"#
        ),
    )
    .unwrap();
    let ran = qemicore(&root, "run -r asks.json -o asks.out.json");
    assert_eq!(code(&ran), 2, "{ran:?}");
    assert!(
        read_json(&root.join("asks.out.json"))["error"]
            .to_string()
            .contains("no --fchk <path> was given")
    );

    // A wavefunction the file cannot hold: refused by name, and no file.
    std::fs::write(
        root.join("mp2.json"),
        format!(r#"{{{WATER},"method":{{"method":"MP2","basis":"STO-3G"}}}}"#),
    )
    .unwrap();
    let ran = qemicore(&root, "run -r mp2.json -o mp2.out.json --fchk mp2.fchk");
    assert_eq!(code(&ran), 3, "{ran:?}");
    assert!(
        read_json(&root.join("mp2.out.json"))["error"]
            .to_string()
            .contains("task.fchk on a MP2 job")
    );
    assert!(!root.join("mp2.fchk").exists());
    std::fs::remove_dir_all(&root).unwrap();
}
