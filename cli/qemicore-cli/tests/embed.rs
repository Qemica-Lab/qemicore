//! `qemicore embed`, as a user types it: a Hubbard-class lattice model
//! embedded, and its quantum region handed to the other quantum commands.
//!
//! ```text
//! qemicore embed --model hubbard --cells 6,1,1 --hopping 1 --u 4 --fragment 2,1,1 \
//!                --method dmet --fcidump cluster.fcidump --output dmet.json
//! qemicore prepare --hamiltonian cluster.fcidump --state ci --source casci \
//!                  --write-state state.json --output prepare.json
//! qemicore solve --hamiltonian cluster.fcidump --state-file state.json \
//!                --method krylov --dimension 2 --step 0.3 --output solve.json
//! qemicore embed --model hubbard --cells 6,1,1 --hopping 1 --u 2 --method dmft \
//!                --chemical-potential 1 --bath-orbitals 3 --beta 50 --frequencies 64 \
//!                --particle-hole-symmetric --fcidump impurity.fcidump --output dmft.json
//! ```
//!
//! What it is held to: one-site DMET of a half-filled ring in closed form
//! (a two-site Anderson model), and the energy of each exported region
//! agreeing between the command that wrote it and the commands that read
//! it.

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
        "qemicore-embed-{name}-{}-{}",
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

/// Run a quantum verb that must succeed and return the `data` of its result.
fn verb(root: &Path, line: &str, output: &str) -> Value {
    let ran = qemicore(root, line);
    assert_eq!(code(&ran), 0, "{line}: {ran:?}");
    let mut document = read_json(&root.join(output));
    assert_eq!(document["schema"], "qemicore.quantum-result/1");
    assert_eq!(document["status"], "ok", "{line}");
    document["data"].take()
}

fn number(value: &Value) -> f64 {
    value
        .as_f64()
        .unwrap_or_else(|| panic!("not a number: {value}"))
}

#[test]
fn an_embedding_hands_its_region_to_the_other_commands() {
    let root = scratch("chain");
    let data = verb(
        &root,
        "embed --model hubbard --cells 6,1,1 --hopping 1 --u 4 --fragment 2,1,1 --method dmet --fcidump cluster.fcidump --output dmet.json",
        "dmet.json",
    );
    assert_eq!(data["method"], "dmet");
    assert_eq!(data["converged"], true);
    assert_eq!(data["details"]["cluster"]["orbitals"], 4);
    assert_eq!(data["details"]["cluster"]["fragment_orbitals"], 2);
    let energy = number(&data["energy_per_site"]);
    let mean_field = number(&data["details"]["mean_field_energy_per_cell"]) / 2.0;
    assert!(energy < mean_field, "{energy} against {mean_field}");
    println!("6-site ring, U = 4, two-site fragment: E/site = {energy:.8} (HF {mean_field:.8})");
    let text = std::fs::read_to_string(root.join("cluster.fcidump")).unwrap();
    assert_eq!(text, data["fcidump"]["text"].as_str().unwrap());
    assert!(
        text.trim_start().starts_with("&FCI NORB="),
        "{}",
        &text[..40]
    );
    assert_eq!(data["fcidump"]["orbitals"], 4);
    assert_eq!(data["fcidump"]["alpha"], 2);

    // The region through prepare, and through a solver starting from it.
    let prepared = verb(
        &root,
        "prepare --hamiltonian cluster.fcidump --state ci --source casci --write-state state.json --output prepare.json",
        "prepare.json",
    );
    let cluster = number(&prepared["state"]["energy"]);
    assert!(cluster < number(&data["fcidump"]["mean_field_energy"]));
    let solved = verb(
        &root,
        "solve --hamiltonian cluster.fcidump --state-file state.json --method krylov --dimension 2 --step 0.3 --output solve.json",
        "solve.json",
    );
    let found = number(&solved["solution"]["energy"]);
    assert!((found - cluster).abs() < 1e-6, "{found} against {cluster}");

    // One site of a ten-site ring, in closed form.
    let data = verb(
        &root,
        "embed --model hubbard --cells 10,1,1 --hopping 1 --u 4 --method dmet --output site.json",
        "site.json",
    );
    let v = -4.0 / (10.0 * (std::f64::consts::PI / 10.0).sin());
    let r = (1.0_f64 + 4.0 * v * v).sqrt();
    let doubles = 0.25 * (1.0 - 1.0 / r);
    assert!((number(&data["double_occupancy"][0]) - doubles).abs() < 1e-8);
    assert!((number(&data["energy_per_site"]) - (-2.0 * v * v / r + 4.0 * doubles)).abs() < 1e-8);
    assert!(data["fcidump"].is_null());

    // DMFT, and its impurity model through prepare.
    let data = verb(
        &root,
        "embed --model hubbard --cells 6,1,1 --hopping 1 --u 2 --method dmft --chemical-potential 1 --bath-orbitals 3 --beta 50 --frequencies 64 --particle-hole-symmetric --fcidump impurity.fcidump --output dmft.json",
        "dmft.json",
    );
    assert_eq!(data["method"], "dmft");
    let z = number(&data["quasiparticle_weight"]);
    assert!(z > 0.0 && z < 1.0, "{z}");
    let prepared = verb(
        &root,
        "prepare --hamiltonian impurity.fcidump --state ci --source casci --output impurity.json",
        "impurity.json",
    );
    let exact = number(&data["fcidump"]["exact_energy"]);
    assert!((number(&prepared["state"]["energy"]) - exact).abs() < 1e-8);
    std::fs::remove_dir_all(&root).unwrap();
}

#[test]
fn what_cannot_be_embedded_is_refused_and_no_region_is_written() {
    let root = scratch("refusals");
    for (line, exit, needle) in [
        (
            "embed --model hubbard --cells 4,1,1 --hopping 1 --u 4 --method dmet --fcidump r.fcidump --output a.json",
            3,
            "an open-shell lattice reference",
        ),
        (
            "embed --model hubbard --cells 6,1,1 --hopping 1 --u 2 --fragment 2,1,1 --method dmft --chemical-potential 1 --output a.json",
            2,
            "cluster DMFT is not implemented",
        ),
        (
            "embed --model hubbard --cells 6,1,1 --hopping 1 --u 2 --method dmft --output a.json",
            2,
            "chemical_potential",
        ),
        (
            "embed --model hubbard --cells 6,1,1 --hopping 1 --u 2 --method dmet --bath-orbitals 3 --output a.json",
            2,
            "bath_orbitals",
        ),
        (
            "embed --model kagome --cells 6,1,1 --method dmet --output a.json",
            2,
            "kagome",
        ),
    ] {
        let ran = qemicore(&root, line);
        assert_eq!(code(&ran), exit, "{line}: {ran:?}");
        let document = read_json(&root.join("a.json"));
        assert_eq!(document["status"], "fail", "{line}");
        assert!(
            document["error"].to_string().contains(needle),
            "{line}: {}",
            document["error"]
        );
        assert!(!root.join("r.fcidump").exists(), "{line}");
    }
    let ran = qemicore(&root, "embed --model hubbard --cells 6,1,1 --output a.json");
    assert_eq!(code(&ran), 2, "{ran:?}");
    assert!(String::from_utf8_lossy(&ran.stderr).contains("--method is required"));
    // The four-site ring is a closed shell when closed antiperiodically.
    let data = verb(
        &root,
        "embed --model hubbard --cells 4,1,1 --boundary a,p,p --hopping 1 --u 4 --method dmet --output b.json",
        "b.json",
    );
    assert_eq!(data["converged"], true);
    assert_eq!(data["lattice"]["boundary"][0], "antiperiodic");
    std::fs::remove_dir_all(&root).unwrap();
}
