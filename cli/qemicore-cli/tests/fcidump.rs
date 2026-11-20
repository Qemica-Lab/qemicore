//! `qemicore run --fcidump`, as a user types it: a classical job writes the
//! Hamiltonian of its active space as an FCIDUMP, and the quantum verbs read
//! that file.
//!
//! The chain held here is the one the manual gives:
//!
//! ```text
//! qemicore run -r casscf.json -o casscf.out.json --fcidump h2.fcidump
//! qemicore prepare --hamiltonian h2.fcidump --state ci --source casci \
//!                  --write-state state.json --output prepare.json
//! qemicore solve --hamiltonian h2.fcidump --state-file state.json \
//!                --method krylov --dimension 2 --step 0.7 --output solve.json
//! ```
//!
//! and the energy at the end of it is the energy the job reported at the
//! start — which for H₂ in a minimal basis is also the closed form of Szabo
//! and Ostlund's chapter 3.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use serde_json::Value;

/// A fresh directory for one test.
fn scratch(name: &str) -> PathBuf {
    let root = std::env::temp_dir().join(format!(
        "qemicore-fcidump-{name}-{}-{}",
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

/// Run a quantum verb that must succeed and return the `data` of its result.
fn verb(root: &Path, line: &str, output: &str) -> Value {
    let ran = qemicore(root, line);
    assert_eq!(code(&ran), 0, "{line}: {ran:?}");
    let mut document = read_json(&root.join(output));
    assert_eq!(document["schema"], "qemicore.quantum-result/1");
    assert_eq!(document["status"], "ok", "{line}");
    document["data"].take()
}

/// The full-CI total energy of minimal-basis H2 at 1.4 bohr from its
/// integrals (Szabo and Ostlund, *Modern Quantum Chemistry*, chapter 3): the
/// lower root of the 2×2 matrix over the two closed-shell determinants, plus
/// `1/R`.
fn h2_exact() -> f64 {
    let (h11, h22, j11, j22, k12) = (-1.2528_f64, -0.4756, 0.6746, 0.6975, 0.1813);
    let (e1, e2) = (2.0 * h11 + j11, 2.0 * h22 + j22);
    0.5 * (e1 + e2) - (0.25 * (e1 - e2) * (e1 - e2) + k12 * k12).sqrt() + 1.0 / 1.4
}

/// H2 at 1.4 bohr, in Angstrom as a job document takes it.
const H2: &str = r#""mol":{"geom":"H 0 0 0\nH 0 0 0.7408480952642"}"#;
const WATER: &str = r#""mol":{"geom":"O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587"}"#;

/// **The chain, as typed.** A CASSCF job writes its dump; `prepare` reads it
/// and finds the job's energy; `solve` starts from that state and finds it
/// again.
#[test]
fn a_casscf_job_hands_its_hamiltonian_to_the_quantum_verbs() {
    let root = scratch("chain");
    std::fs::write(
        root.join("casscf.json"),
        format!(
            r#"{{{H2},"method":{{"method":"CASSCF","basis":"STO-3G"}},"task":{{"active_space":{{"electrons":2,"orbitals":2}}}}}}"#
        ),
    )
    .unwrap();
    let result = job(
        &root,
        "run -r casscf.json -o casscf.out.json --fcidump h2.fcidump --report casscf.md",
        "casscf.out.json",
    );
    let energy = number(&result["energy"]["total"]);
    println!(
        "H2/STO-3G CASSCF(2,2) = {energy:.8}; Szabo-Ostlund {:.8}",
        h2_exact()
    );
    // Four-figure integrals in the closed form.
    assert!((energy - h2_exact()).abs() < 2e-4, "{energy}");
    assert_eq!(result["multireference"]["method"], "CASSCF");
    assert_eq!(result["plan"]["level"], "CASSCF/STO-3G");

    let dump = std::fs::read_to_string(root.join("h2.fcidump")).unwrap();
    assert!(
        dump.starts_with(" &FCI NORB=  2,NELEC=  2,MS2=  0,"),
        "{dump}"
    );
    assert!(dump.contains("ISYM=1"), "{dump}");
    // The last record is the constant: nuclear repulsion, with no core here.
    let constant: f64 = dump
        .lines()
        .last()
        .and_then(|line| line.split_whitespace().next())
        .and_then(|value| value.parse().ok())
        .expect("the core-energy record");
    assert!((constant - 1.0 / 1.4).abs() < 1e-7, "{constant}");
    assert_eq!(
        constant.to_bits(),
        number(&result["energy"]["nuclear"]).to_bits()
    );

    let prepared = verb(
        &root,
        "prepare --hamiltonian h2.fcidump --state ci --source casci --write-state state.json \
         --output prepare.json",
        "prepare.json",
    );
    let state = &prepared["state"];
    assert_eq!(
        (&state["orbitals"], &state["alpha"], &state["beta"]),
        (&Value::from(2), &Value::from(1), &Value::from(1))
    );
    assert!((number(&state["source"]["energy"]) - energy).abs() < 1e-10);
    assert!((number(&state["energy"]) - energy).abs() < 1e-10);

    let solved = verb(
        &root,
        "solve --hamiltonian h2.fcidump --state-file state.json --method krylov --dimension 2 \
         --step 0.7 --output solve.json",
        "solve.json",
    );
    assert!((number(&solved["solution"]["energy"]) - energy).abs() < 1e-8);
    assert!((number(&solved["classical"]["ground_energy"]) - energy).abs() < 1e-9);

    // The flag is the request: the export is in the run id, as --molden is,
    // and the result is otherwise the job's own.
    let plain = job(
        &root,
        "run -r casscf.json -o plain.out.json",
        "plain.out.json",
    );
    assert_ne!(plain["run"]["id"], result["run"]["id"]);
    assert_eq!(
        number(&plain["energy"]["total"]).to_bits(),
        energy.to_bits()
    );
    assert_eq!(plain["multireference"], result["multireference"]);
    std::fs::remove_dir_all(&root).unwrap();
}

/// **A resource estimate's dump is the Hamiltonian it was made for.** The
/// same window as a selected-CI job at `ε₁ = 0`: the dump's lowest
/// eigenvalue is that job's energy.
#[test]
fn a_resource_job_exports_the_hamiltonian_it_estimated() {
    let root = scratch("resource");
    let space = r#""active_space":{"electrons":4,"orbitals":4}"#;
    std::fs::write(
        root.join("resource.json"),
        format!(
            r#"{{{WATER},"method":{{"method":"RHF","basis":"STO-3G"}},"task":{{"prop":"resource",{space}}}}}"#
        ),
    )
    .unwrap();
    std::fs::write(
        root.join("sci.json"),
        format!(
            r#"{{{WATER},"method":{{"method":"SCI","basis":"STO-3G","multireference":{{"epsilon1":0}}}},"task":{{{space}}}}}"#
        ),
    )
    .unwrap();
    let estimate = job(
        &root,
        "run -r resource.json -o resource.out.json --fcidump water.fcidump",
        "resource.out.json",
    );
    assert_eq!(estimate["resource"]["active_space"]["orbitals"], 4);
    let selected = job(
        &root,
        "run -r sci.json -o sci.out.json --fcidump sci.fcidump",
        "sci.out.json",
    );
    let energy = number(&selected["energy"]["total"]);
    for file in ["water.fcidump", "sci.fcidump"] {
        let dump = std::fs::read_to_string(root.join(file)).unwrap();
        assert!(
            dump.starts_with(" &FCI NORB=  4,NELEC=  4,MS2=  0,"),
            "{dump}"
        );
        let prepared = verb(
            &root,
            &format!("prepare --hamiltonian {file} --state ci --source casci --output p.json"),
            "p.json",
        );
        let found = number(&prepared["state"]["source"]["energy"]);
        println!("{file}: casci − SCI(ε₁ = 0) = {:+.3e}", found - energy);
        assert!(
            (found - energy).abs() < 1e-9,
            "{file}: {found} against {energy}"
        );
    }
    std::fs::remove_dir_all(&root).unwrap();
}

/// **Refusals.** A job with no active-space Hamiltonian is refused by name
/// and writes no file; a document that asks for the export with no path to
/// write is refused rather than given one; and the flag does not combine
/// with a cache audit.
#[test]
fn an_export_that_cannot_be_written_is_refused_and_leaves_no_file() {
    let root = scratch("refusals");
    std::fs::write(
        root.join("hf.json"),
        format!(r#"{{{H2},"method":{{"method":"RHF","basis":"STO-3G"}}}}"#),
    )
    .unwrap();
    let ran = qemicore(&root, "run -r hf.json -o hf.out.json --fcidump hf.fcidump");
    assert_eq!(code(&ran), 3, "UNSUPPORTED: {ran:?}");
    let document = read_json(&root.join("hf.out.json"));
    assert_eq!(document["status"], "fail");
    let said = document["error"].to_string();
    assert!(said.contains("UNSUPPORTED"), "{said}");
    assert!(said.contains("task.fcidump"), "{said}");
    assert!(said.contains("RHF"), "{said}");
    assert!(!root.join("hf.fcidump").exists());
    // The way through is on the result: take the export out.
    assert!(
        document["remediation"]
            .to_string()
            .contains("/task/fcidump"),
        "{}",
        document["remediation"]
    );

    std::fs::write(
        root.join("asks.json"),
        format!(
            r#"{{{H2},"method":{{"method":"CASSCF","basis":"STO-3G"}},"task":{{"fcidump":true,"active_space":{{"electrons":2,"orbitals":2}}}}}}"#
        ),
    )
    .unwrap();
    let ran = qemicore(&root, "run -r asks.json -o asks.out.json");
    assert_eq!(code(&ran), 2, "INVALID_INPUT: {ran:?}");
    let said = read_json(&root.join("asks.out.json"))["error"].to_string();
    assert!(said.contains("--fcidump"), "{said}");

    let ran = qemicore(
        &root,
        "run -r asks.json -o asks.out.json --fcidump a.fcidump --store s.qdb --verify-cache",
    );
    assert_eq!(code(&ran), 2, "INVALID_INPUT: {ran:?}");
    let said = read_json(&root.join("asks.out.json"))["error"].to_string();
    assert!(said.contains("FCIDUMP"), "{said}");
    assert!(!root.join("a.fcidump").exists());

    // A flag with nothing after it is not a request for a default name.
    let ran = qemicore(&root, "run -r asks.json -o asks.out.json --fcidump");
    assert_eq!(code(&ran), 2, "{ran:?}");
    // And the model runner does not take it.
    let ran = qemicore(
        &root,
        "model-run --request asks.json --output m.json --fcidump x",
    );
    assert_eq!(code(&ran), 2, "{ran:?}");
    std::fs::remove_dir_all(&root).unwrap();
}
