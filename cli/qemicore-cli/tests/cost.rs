//! `qemicore cost`, as a user types it: the published fault-tolerant cost
//! of a materials model from its parameters.
//!
//! ```text
//! qemicore cost --model hubbard --side 8 --hopping 1 --interaction 4 \
//!               --scheme qubitization --precision 0.01 --output hubbard.json
//! qemicore cost --model hubbard --side 8 --hopping 1 --interaction 4 \
//!               --scheme plaquette --precision 0.3264 --hwp-ancillas 32 \
//!               --output plaquette.json
//! qemicore cost --model first-quantized --electrons 10 --nuclear-charge 10 \
//!               --volume 1000 --momentum-bits 4 --precision 0.0016 --output fq.json
//! qemicore cost --model bloch --representation sf --spin-orbitals 116 \
//!               --mesh 2,2,2 --lambda 183778.821 --precision 0.0016 \
//!               --auxiliary-rank 464 --output bloch.json
//! qemicore cost --construct hubbard --chain 2 --hopping 1 --interaction 4 \
//!               --output chain.json --qasm chain.qasm
//! ```
//!
//! The figures held here are the printed ones: Babbush et al. (2018), Table
//! VI (2.3e5 walk queries at 8 x 8) and Table IV (2.9e8 T gates); Campbell
//! (2022), Table II (162 logical qubits at 8 x 8); Rubin et al. (2023),
//! Table VI (89,162 logical qubits and 7.86e13 Toffolis for R-3m on a
//! 2 x 2 x 2 mesh).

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
        "qemicore-cost-{name}-{}-{}",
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

#[allow(clippy::cast_precision_loss)]
fn figures(value: &Value, digits: usize) -> String {
    format!("{:.*e}", digits, value.as_u64().unwrap() as f64)
}

#[test]
fn published_rows_come_back_from_the_command_line() {
    let root = scratch("rows");
    let data = verb(
        &root,
        "cost --model hubbard --side 8 --hopping 1 --interaction 4 --scheme qubitization --precision 0.01 --output hubbard.json",
        "hubbard.json",
    );
    assert_eq!(figures(&data["logical"]["steps"], 1), "2.3e5");
    assert_eq!(figures(&data["logical"]["t_gates"], 1), "2.9e8");
    assert_eq!(data["table_check"]["status"], "partly_unverified");
    assert_eq!(data["table_check"]["unverified"], true);
    assert!(
        data["table_check"]["statement"]
            .as_str()
            .unwrap()
            .contains("UNVERIFIED AGAINST TABLE")
    );
    assert!(
        data["citations"][0]
            .as_str()
            .unwrap()
            .contains("Phys. Rev. X 8, 041015 (2018)")
    );
    let physical = &data["physical"];
    assert_eq!(physical["achievable"], true);
    assert!(physical["code_distance"].as_u64().unwrap() >= 3);
    assert_eq!(physical["factory"]["status"], "estimated");

    let data = verb(
        &root,
        "cost --model hubbard --side 8 --hopping 1 --interaction 4 --scheme plaquette --precision 0.3264 --hwp-ancillas 32 --output plaquette.json",
        "plaquette.json",
    );
    assert_eq!(data["logical"]["logical_qubits"], 162);
    assert_eq!(data["encoding"], "hubbard-plaquette-trotter");
    assert_eq!(data["table_check"]["status"], "unverified");

    let data = verb(
        &root,
        "cost --model first-quantized --electrons 10 --nuclear-charge 10 --volume 1000 --momentum-bits 4 --precision 0.0016 --output fq.json",
        "fq.json",
    );
    assert_eq!(data["details"]["plane_waves"], 3375);
    assert_eq!(data["table_check"]["status"], "unverified");
    assert!(data["logical"]["toffolis"].as_u64().unwrap() > 0);

    let data = verb(
        &root,
        "cost --model bloch --representation sf --spin-orbitals 116 --mesh 2,2,2 --lambda 183778.821 --precision 0.0016 --auxiliary-rank 464 --output bloch.json",
        "bloch.json",
    );
    assert_eq!(data["logical"]["logical_qubits"], 89_162);
    assert_eq!(figures(&data["logical"]["toffolis"], 2), "7.86e13");

    // The same model from a file of its members, and a device of the
    // caller's.
    std::fs::write(
        root.join("model.json"),
        r#"{"side":8,"hopping":1.0,"interaction":4.0,"scheme":"qubitization","precision":0.01}"#,
    )
    .unwrap();
    let from_file = verb(
        &root,
        "cost --model hubbard --parameters model.json --output file.json",
        "file.json",
    );
    assert_eq!(from_file, read_json(&root.join("hubbard.json"))["data"]);
    let better = verb(
        &root,
        "cost --model hubbard --parameters model.json --error-rate 1e-4 --output better.json",
        "better.json",
    );
    assert!(
        better["physical"]["code_distance"].as_u64().unwrap()
            < from_file["physical"]["code_distance"].as_u64().unwrap()
    );
    std::fs::remove_dir_all(&root).unwrap();
}

#[test]
fn what_no_model_costs_is_refused_in_the_models_words() {
    let root = scratch("refusals");
    let ran = qemicore(
        &root,
        "cost --model bloch --representation thc --spin-orbitals 116 --mesh 2,2,2 --lambda 10 --precision 0.0016 --output thc.json",
    );
    assert_eq!(code(&ran), 3, "{ran:?}");
    let document = read_json(&root.join("thc.json"));
    assert_eq!(document["status"], "fail");
    assert_eq!(
        document["error"]["what"],
        "a Bloch-orbital tensor-hypercontraction cost"
    );
    assert!(
        document["error"]["hint"]
            .as_str()
            .unwrap()
            .contains("Appendix D")
    );

    for (line, exit, needle) in [
        (
            "cost --model hubbard --side 5 --hopping 1 --interaction 4 --scheme plaquette --precision 0.1 --output a.json",
            2,
            "hubbard",
        ),
        (
            "cost --model hubbard --side 8 --hopping 1 --interaction 4 --scheme qubitization --precision 0.01 --hwp-ancillas 4 --output a.json",
            2,
            "`hwp_ancillas` is read by the Trotter schemes",
        ),
        ("cost --model ising --side 8 --output a.json", 2, "ising"),
        (
            "cost --model hubbard --side 8 --hopping 1 --interaction 4 --scheme plaquette --precision 0.3 --nonzero 4 --output a.json",
            2,
            "nonzero",
        ),
    ] {
        let ran = qemicore(&root, line);
        assert_eq!(code(&ran), exit, "{line}: {ran:?}");
        let document = read_json(&root.join("a.json"));
        assert!(
            document["error"].to_string().contains(needle),
            "{line}: {}",
            document["error"]
        );
    }
    let ran = qemicore(&root, "cost --side 8 --output a.json");
    assert_eq!(code(&ran), 2, "{ran:?}");
    assert!(String::from_utf8_lossy(&ran.stderr).contains("--model is required"));
    let ran = qemicore(
        &root,
        "cost --model hubbard --parameters model.json --side 8 --output a.json",
    );
    assert_eq!(code(&ran), 2, "{ran:?}");
    std::fs::remove_dir_all(&root).unwrap();
}

/// **`--construct hubbard` emits the lowered block encoding**: the circuit
/// file is the result's circuit, its registers hold the `2S` system qubits,
/// its Toffolis sit beside the cost model's `10N/4`, and `λ` is the
/// Eq. (60) one-norm `2Bt + Su`. A chain above the lowering ceiling is the
/// module's refusal, and `--construct` with `--model` is refused.
#[test]
fn a_constructed_block_encoding_comes_back_with_its_circuit() {
    let root = scratch("construct");
    let data = verb(
        &root,
        "cost --construct hubbard --chain 2 --hopping 1 --interaction 4 --output chain.json --qasm chain.qasm",
        "chain.json",
    );
    assert_eq!(data["model"], "hubbard_block_encoding");
    let written = std::fs::read_to_string(root.join("chain.qasm")).unwrap();
    assert_eq!(data["circuit"]["qasm3"].as_str().unwrap(), written);
    assert!(written.starts_with("OPENQASM 3"), "{written}");
    let system = data["circuit"]["registers"]
        .as_array()
        .unwrap()
        .iter()
        .find(|r| r["role"] == "system")
        .expect("the system register");
    assert_eq!(system["len"], 4);
    assert_eq!(data["logical"]["system_qubits"], 4);
    // λ = 2Bt + Su = 2·1·1 + 2·4.
    assert_eq!(data["logical"]["lambda"].as_f64().unwrap(), 10.0);
    assert_eq!(data["details"]["lambda_formula"].as_f64().unwrap(), 10.0);
    // The cost model's 10N T gates per query at four per Toffoli, N = 4.
    assert_eq!(
        data["details"]["model_toffolis_per_query"]
            .as_f64()
            .unwrap(),
        10.0
    );
    assert_eq!(
        data["circuit"]["gates"]["toffoli"],
        data["logical"]["toffolis"]
    );
    assert!(data["physical"].is_null());
    assert!(data["physical_omitted"].as_str().is_some());

    let ran = qemicore(
        &root,
        "cost --construct hubbard --chain 9 --hopping 1 --interaction 4 --output big.json",
    );
    assert_eq!(code(&ran), 3, "{ran:?}");
    let document = read_json(&root.join("big.json"));
    assert_eq!(document["status"], "fail");
    assert!(
        document["error"].to_string().contains("9 sites"),
        "{}",
        document["error"]
    );
    let ran = qemicore(
        &root,
        "cost --construct hubbard --model hubbard --chain 2 --output a.json",
    );
    assert_eq!(code(&ran), 2, "{ran:?}");
    assert!(String::from_utf8_lossy(&ran.stderr).contains("--model and --construct"));
    std::fs::remove_dir_all(&root).unwrap();
}
