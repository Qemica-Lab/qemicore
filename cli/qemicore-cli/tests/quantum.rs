//! `qemicore circuit`, `simulate` and `convert`, as a user types them: files
//! in, a result document out, the exit code a pipeline branches on.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use serde_json::{Value, json};

const H2: &str = include_str!("../../../crates/qemicore-interop/tests/fixtures/h2_sto3g.fcidump");
const DECK: &str = include_str!("../../../crates/qemicore-interop/tests/fixtures/water_b3lyp.gjf");
const LOG: &str =
    include_str!("../../../crates/qemicore-interop/tests/fixtures/water_opt_freq.log");

/// A Bell pair, spelled the way the exporter spells a circuit.
const BELL: &str = "OPENQASM 3.0;\ninclude \"stdgates.inc\";\nqubit[2] q;\nbit[2] c;\n\
                    h q[0];\ncx q[0], q[1];\nc[0] = measure q[0];\nc[1] = measure q[1];\n";

/// A fresh directory for one test.
fn scratch(name: &str) -> PathBuf {
    let root = std::env::temp_dir().join(format!(
        "qemicore-quantum-{name}-{}-{}",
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

fn read_text(path: &Path) -> String {
    std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// The full-CI total energy of minimal-basis H2 from its integrals (Szabo and
/// Ostlund, *Modern Quantum Chemistry*, chapter 3): the lower root of the
/// 2×2 matrix over the two closed-shell determinants, plus `1/R`.
fn h2_energy() -> f64 {
    let (h11, h22, j11, j22, k12) = (-1.2528_f64, -0.4756, 0.6746, 0.6975, 0.1813);
    let (e1, e2) = (2.0 * h11 + j11, 2.0 * h22 + j22);
    0.5 * (e1 + e2) - (0.25 * (e1 - e2) * (e1 - e2) + k12 * k12).sqrt() + 1.0 / 1.4
}

/// A dump on disk becomes a phase-estimation circuit on disk, and simulating
/// that file reads the energy of the molecule: the chain a user runs, with
/// nothing between the commands but files.
#[test]
fn a_dump_becomes_a_circuit_and_the_circuit_reads_the_energy() {
    let root = scratch("chain");
    std::fs::write(root.join("h2.fcidump"), H2).unwrap();
    let (bits, time) = (5u32, 1.0_f64);
    let compiled = qemicore(
        &root,
        "circuit --hamiltonian h2.fcidump --construction qpe-trotter --time 1.0 --steps 2 \
         --bits 5 --no-measure --initial-basis 1100 --qasm qpe.qasm --output circuit.json",
    );
    assert_eq!(code(&compiled), 0, "{compiled:?}");
    // stdout stays clean: the result is the file.
    assert!(compiled.stdout.is_empty());
    let circuit = read_json(&root.join("circuit.json"));
    assert_eq!(circuit["schema"], "qemicore.quantum-result/1");
    assert_eq!(circuit["status"], "ok");
    let data = &circuit["data"];
    assert_eq!(data["construction"], "qpe over trotter");
    assert_eq!(data["hamiltonian"]["qubits"], 4);
    assert_eq!(
        data["registers"][1],
        json!({"role": "phase", "start": 4, "len": 5})
    );
    // The file --qasm named is the export in the result, byte for byte.
    let qasm = read_text(&root.join("qpe.qasm"));
    assert_eq!(data["exports"]["qasm3"], qasm.as_str());
    assert!(qasm.starts_with("OPENQASM 3.0;"));
    // No path entered the request: the identity names the dump by digest.
    let identity = circuit["identity"].to_string();
    assert!(!identity.contains("h2.fcidump") && !identity.contains("qpe.qasm"));

    let simulated = qemicore(
        &root,
        "simulate --circuit qpe.qasm --shots 1024 --sample-qubits 4-8 --seed 7 \
         --observable h2.fcidump --output simulation.json",
    );
    assert_eq!(code(&simulated), 0, "{simulated:?}");
    let simulation = read_json(&root.join("simulation.json"));
    let data = &simulation["data"];
    assert_eq!(data["requested"], "auto");
    assert_eq!(data["backend"], "statevector");
    assert_eq!(data["samples"]["qubits"], json!([4, 5, 6, 7, 8]));
    // The register reads -E·t/2π on a grid of 2^bits; the most frequent
    // readout is the grid point nearest the exact energy's.
    let grid = f64::from(1u32 << bits);
    let position = -h2_energy() * time / std::f64::consts::TAU * grid;
    let top = &data["samples"]["counts"][0];
    let readout = top["index"].as_f64().expect("an integer readout");
    assert!(
        (readout - position.round()).abs() < 0.5,
        "{top} against {position}"
    );
    assert!(top["count"].as_u64().unwrap() > 512, "{top}");
    let decoded = -std::f64::consts::TAU * readout / (time * grid);
    let step = circuit["data"]["readout"]["energy_step"].as_f64().unwrap();
    assert!((decoded - h2_energy()).abs() <= step, "{decoded}");
    // The observable is named by its file name and nothing of its directory.
    assert_eq!(data["expectations"][0]["name"], "h2.fcidump");

    // The request form: the same request written out by hand gives the same
    // id and the same bytes as the flags did.
    let request = json!({"schema": "qemicore.quantum-request/1", "task": {
        "verb": "simulate", "circuit": {"format": "qasm3", "text": qasm},
        "shots": 1024, "sample_qubits": [4, 5, 6, 7, 8], "seed": 7,
        "observables": [{"name": "h2.fcidump",
            "operator": {"format": "fcidump", "text": H2}}]}});
    std::fs::write(root.join("request.json"), request.to_string()).unwrap();
    for _ in 0..2 {
        // Twice: the second run replaces its own stale output.
        let again = qemicore(&root, "simulate --request request.json --output again.json");
        assert_eq!(code(&again), 0, "{again:?}");
        assert_eq!(
            std::fs::read(root.join("again.json")).unwrap(),
            std::fs::read(root.join("simulation.json")).unwrap()
        );
        assert!(!root.join("again.json.part").exists());
    }
    std::fs::remove_dir_all(&root).unwrap();
}

/// A circuit file goes to QIR and back and is the file it was, and the QIR
/// file simulates as the circuit it came from.
#[test]
fn a_circuit_file_converts_to_qir_and_back() {
    let root = scratch("circuits");
    std::fs::write(root.join("bell.qasm"), BELL).unwrap();
    let to_qir = qemicore(
        &root,
        "convert --from qasm3 --input bell.qasm --output a.json --write bell.ll",
    );
    assert_eq!(code(&to_qir), 0, "{to_qir:?}");
    let result = read_json(&root.join("a.json"));
    // The one target of a circuit was written into the request.
    assert_eq!(result["identity"]["task"]["to"], "qir");
    let module = read_text(&root.join("bell.ll"));
    assert_eq!(result["data"]["text"], module.as_str());
    assert!(module.contains("__quantum__qis__h__body"), "{module}");
    let back = qemicore(
        &root,
        "convert --from qir --to qasm3 -i bell.ll -o b.json --write back.qasm",
    );
    assert_eq!(code(&back), 0, "{back:?}");
    assert_eq!(read_text(&root.join("back.qasm")), BELL);

    // On one seed the two formats read the same classical bits, and a Bell
    // pair reads 00 or 11.
    let mut registers = Vec::new();
    for (file, name) in [("bell.qasm", "q.json"), ("bell.ll", "l.json")] {
        let run = qemicore(
            &root,
            &format!("simulate --circuit {file} --seed 4 -o {name}"),
        );
        assert_eq!(code(&run), 0, "{run:?}");
        let data = read_json(&root.join(name))["data"].clone();
        assert_eq!(data["backend"], "stabilizer");
        registers.push(data["classical_bits"].as_str().unwrap().to_owned());
    }
    assert_eq!(registers[0], registers[1]);
    assert!(
        registers[0] == "00" || registers[0] == "11",
        "{registers:?}"
    );
    std::fs::remove_dir_all(&root).unwrap();
}

/// An operator goes from a dump to labels, and a log becomes a record.
#[test]
fn operators_and_logs_convert_from_files() {
    let root = scratch("operators");
    std::fs::write(root.join("h2.fcidump"), H2).unwrap();
    std::fs::write(root.join("water.log"), LOG).unwrap();
    let labels = qemicore(
        &root,
        "convert --from fcidump --to qiskit_labels --input h2.fcidump --output o.json \
         --write h2.labels",
    );
    assert_eq!(code(&labels), 0, "{labels:?}");
    let text = read_text(&root.join("h2.labels"));
    assert_eq!(text.lines().count(), 15);
    assert!(text.lines().all(|line| line.contains(" * ")), "{text}");
    let convention = read_json(&root.join("o.json"))["data"]["convention"].clone();
    assert!(convention.as_str().unwrap().contains("rightmost"));
    // The same text without --qubits has no register width, and is refused.
    let narrow = qemicore(
        &root,
        "convert --from qiskit_labels --to openfermion_qubit --input h2.labels --output n.json",
    );
    assert_eq!(code(&narrow), 2);
    let error = read_json(&root.join("n.json"))["error"].to_string();
    assert!(error.contains("qubits"), "{error}");

    let log = qemicore(
        &root,
        "convert --from gaussian_log --input water.log --output log.json --write record.json",
    );
    assert_eq!(code(&log), 0, "{log:?}");
    let record = read_json(&root.join("record.json"));
    assert_eq!(record, read_json(&root.join("log.json"))["data"]["log"]);
    assert_eq!(record["program"], "gaussian");
    assert_eq!(record["normal_termination"], true);
    std::fs::remove_dir_all(&root).unwrap();
}

/// A deck with keywords that were not understood exits 3 with the
/// translation and the list in the result and writes no job file; with
/// `--accept-unmapped` it exits 0 and writes it.
#[test]
fn a_deck_with_unmapped_keywords_needs_the_accept_flag() {
    let root = scratch("deck");
    std::fs::write(root.join("water.gjf"), DECK).unwrap();
    let base = "convert --from gaussian_input --input water.gjf --output job.json \
                --write job-only.json";
    let refused = qemicore(&root, base);
    assert_eq!(code(&refused), 3, "{refused:?}");
    let stderr = String::from_utf8_lossy(&refused.stderr);
    assert!(
        stderr.contains("UNSUPPORTED") && stderr.contains("job.json"),
        "{stderr}"
    );
    let result = read_json(&root.join("job.json"));
    assert_eq!(result["status"], "fail");
    assert_eq!(result["error_code"], "UNSUPPORTED");
    assert_eq!(
        result["data"]["job"]["unmapped"],
        json!(["SCF=Tight", "EmpiricalDispersion=GD3BJ"])
    );
    let hint = result["error"]["hint"].as_str().unwrap();
    assert!(hint.contains("--accept-unmapped"), "{hint}");
    assert!(!root.join("job-only.json").exists());

    let accepted = qemicore(&root, &format!("{base} --accept-unmapped"));
    assert_eq!(code(&accepted), 0, "{accepted:?}");
    let job = read_json(&root.join("job-only.json"));
    assert_eq!(job, read_json(&root.join("job.json"))["data"]["job"]);
    assert_eq!(job["method"], "b3lyp");
    assert_eq!(job["basis"], "6-31g(d)");
    assert_eq!(job["unmapped"].as_array().map(Vec::len), Some(2));
    // The deck is where it was.
    assert_eq!(read_text(&root.join("water.gjf")), DECK);
    std::fs::remove_dir_all(&root).unwrap();
}

/// An output that is an input — under either spelling, as the result or as
/// an artifact — or another output is refused before anything is touched.
#[test]
fn an_output_path_that_is_an_input_is_refused_and_the_input_kept() {
    let root = scratch("aliases");
    std::fs::write(root.join("bell.qasm"), BELL).unwrap();
    std::fs::write(root.join("h2.fcidump"), H2).unwrap();
    for line in [
        "simulate --circuit bell.qasm --output bell.qasm",
        "simulate --circuit bell.qasm --output ./bell.qasm",
        "simulate --request bell.qasm --output bell.qasm",
        "convert --from qasm3 --input bell.qasm --output r.json --write bell.qasm",
        "circuit --hamiltonian h2.fcidump --construction walk --output h2.fcidump",
        "circuit --hamiltonian h2.fcidump --construction walk --output r.json --qasm r.json",
        "simulate --circuit bell.qasm --observable h2.fcidump --output h2.fcidump",
    ] {
        let refused = qemicore(&root, line);
        assert_eq!(code(&refused), 2, "{line}: {refused:?}");
        let stderr = String::from_utf8_lossy(&refused.stderr);
        assert!(stderr.contains("aliases"), "{line}: {stderr}");
        assert_eq!(read_text(&root.join("bell.qasm")), BELL, "{line}");
        assert_eq!(read_text(&root.join("h2.fcidump")), H2, "{line}");
        assert!(!root.join("r.json").exists(), "{line}");
    }
    std::fs::remove_dir_all(&root).unwrap();
}

/// A command line that names no request is refused on `argv`, exit 2, with
/// nothing written.
#[test]
fn a_command_line_that_names_no_request_is_refused() {
    let root = scratch("argv");
    std::fs::write(root.join("bell.qasm"), BELL).unwrap();
    std::fs::write(root.join("bell.txt"), BELL).unwrap();
    std::fs::write(root.join("h2.fcidump"), H2).unwrap();
    for (line, part) in [
        ("simulate --circuit bell.qasm", "--output is required"),
        ("simulate --output r.json", "--circuit is required"),
        (
            "simulate --circuit bell.qasm --output r.json --speed 9",
            "--speed",
        ),
        (
            "simulate --request bell.qasm --output r.json --shots 9",
            "whole request",
        ),
        (
            "simulate --circuit bell.txt --output r.json",
            "never guessed",
        ),
        (
            "simulate --circuit bell.qasm --output r.json --shots",
            "needs a value",
        ),
        (
            "simulate --circuit bell.qasm --output r.json --shots -3",
            "non-negative integer",
        ),
        (
            "simulate --circuit bell.qasm --output r.json --sample-qubits 3-1",
            "ascending range",
        ),
        (
            "simulate --circuit bell.qasm --output r.json --observable-qubits 2",
            "--observable",
        ),
        (
            "circuit --hamiltonian h2.fcidump --output r.json",
            "--construction is required",
        ),
        (
            "circuit --hamiltonian h2.fcidump --construction walk --bits 4 --output r.json",
            "phase estimation",
        ),
        (
            "circuit --construction state-prep --output r.json",
            "needs --amplitudes",
        ),
        (
            "convert --input bell.qasm --output r.json",
            "--from is required",
        ),
        (
            "convert --from qasm3 --output r.json",
            "--input is required",
        ),
    ] {
        let refused = qemicore(&root, line);
        assert_eq!(code(&refused), 2, "{line}: {refused:?}");
        let stderr = String::from_utf8_lossy(&refused.stderr);
        assert!(
            stderr.contains("INVALID_INPUT") && stderr.contains(part),
            "{line}: {stderr}"
        );
        assert!(!root.join("r.json").exists(), "{line}");
    }
    std::fs::remove_dir_all(&root).unwrap();
}

/// What the library refuses is written as a result, with its exit code: the
/// flags are passed through as typed, so the one resolver refuses a
/// misspelling in its own words.
#[test]
fn a_refused_request_is_a_result_file_and_an_exit_code() {
    let root = scratch("refusals");
    std::fs::write(root.join("bell.qasm"), BELL).unwrap();
    std::fs::write(root.join("bell.txt"), BELL).unwrap();
    std::fs::write(root.join("h2.fcidump"), H2).unwrap();
    std::fs::write(
        root.join("t.qasm"),
        BELL.replace("h q[0];", "h q[0];\nt q[0];"),
    )
    .unwrap();
    for (line, exit, error_code, part) in [
        (
            "simulate --circuit bell.qasm --backend gpu",
            2,
            "INVALID_INPUT",
            "variant `gpu`",
        ),
        (
            "simulate --circuit t.qasm --backend stabilizer",
            3,
            "UNSUPPORTED",
            "Clifford",
        ),
        (
            "simulate --circuit bell.txt --format qir",
            2,
            "INVALID_INPUT",
            "line",
        ),
        (
            "simulate --circuit bell.txt --format quil",
            2,
            "INVALID_INPUT",
            "variant `quil`",
        ),
        (
            "simulate --circuit bell.qasm --max-bond 4",
            2,
            "INVALID_INPUT",
            "mps backend only",
        ),
        ("simulate --circuit missing.qasm", 74, "IO", "missing.qasm"),
        (
            "circuit --hamiltonian h2.fcidump --construction qsvt",
            2,
            "INVALID_INPUT",
            "variant `qsvt`",
        ),
        (
            "circuit --hamiltonian h2.fcidump --construction walk --time 1",
            2,
            "INVALID_INPUT",
            "unknown field `time`",
        ),
        (
            "circuit --hamiltonian bell.txt --format openfermion_qubit --construction walk",
            2,
            "INVALID_INPUT",
            "qubits",
        ),
        (
            "circuit --hamiltonian bell.txt --format openfermion_qubit --qubits 2 \
             --construction walk",
            2,
            "INVALID_INPUT",
            "line 1",
        ),
        (
            "convert --from qasm3 --to fcidump --input bell.qasm",
            3,
            "UNSUPPORTED",
            "qasm3 converts to: qir",
        ),
        (
            "convert --from cirq --input bell.qasm",
            2,
            "INVALID_INPUT",
            "variant `cirq`",
        ),
    ] {
        let refused = qemicore(&root, &format!("{line} --output r.json"));
        assert_eq!(code(&refused), exit, "{line}: {refused:?}");
        let result = read_json(&root.join("r.json"));
        assert_eq!(result["schema"], "qemicore.quantum-result/1", "{line}");
        assert_eq!(result["status"], "fail", "{line}");
        assert_eq!(
            result["error_code"], error_code,
            "{line}: {}",
            result["error"]
        );
        let error = result["error"].to_string();
        assert!(error.contains(part), "{line}: {error}");
        std::fs::remove_file(root.join("r.json")).unwrap();
    }
    std::fs::remove_dir_all(&root).unwrap();
}

/// Both artifacts of the walk are written: its `cy` gates leave in QIR as an
/// exact native sequence (until 2026-10-29 the QIR export was refused, the
/// request failed with exit 3 and no artifact was written).
#[test]
fn the_walk_writes_both_artifacts() {
    let root = scratch("exports");
    std::fs::write(root.join("h2.fcidump"), H2).unwrap();
    let base = "circuit --hamiltonian h2.fcidump --construction walk --output r.json";
    let both = qemicore(&root, &format!("{base} --qasm walk.qasm --qir walk.ll"));
    assert_eq!(code(&both), 0, "{both:?}");
    let result = read_json(&root.join("r.json"));
    assert!(result["data"]["exports"]["qir_refusal"].is_null());
    assert!(result["data"]["exports"]["qasm3"].is_string());
    // λ of minimal-basis H2 with its core energy.
    assert!((result["data"]["lambda"].as_f64().unwrap() - 1.984_064_285_714_285_6).abs() < 1e-12);
    assert!(root.join("walk.qasm").exists() && root.join("walk.ll").exists());
    std::fs::remove_file(root.join("walk.qasm")).unwrap();
    std::fs::remove_file(root.join("walk.ll")).unwrap();
    // The QASM alone is the same circuit.
    let whole = qemicore(&root, &format!("{base} --qasm walk.qasm"));
    assert_eq!(code(&whole), 0, "{whole:?}");
    assert_eq!(
        read_text(&root.join("walk.qasm")),
        result["data"]["exports"]["qasm3"].as_str().unwrap()
    );
    // An artifact flag with a request that did not ask for the export has
    // nothing to write, and says so after the result is written.
    let request = json!({"schema": "qemicore.quantum-request/1", "task": {"verb": "compile",
        "construction": {"kind": "state_prep", "amplitudes": [0.6, 0.8]}}});
    std::fs::write(root.join("request.json"), request.to_string()).unwrap();
    let missing = qemicore(
        &root,
        "circuit --request request.json -o p.json --qasm p.qasm",
    );
    assert_eq!(code(&missing), 2, "{missing:?}");
    assert_eq!(read_json(&root.join("p.json"))["status"], "ok");
    assert!(!root.join("p.qasm").exists());
    std::fs::remove_dir_all(&root).unwrap();
}

/// The usage text names the three commands, and the capability document the
/// CLI serves has the block that describes them.
#[test]
fn the_commands_are_listed_where_a_user_looks() {
    let root = scratch("usage");
    let help = qemicore(&root, "help");
    let text = String::from_utf8_lossy(&help.stdout);
    for part in [
        "qemicore circuit",
        "qemicore simulate",
        "qemicore convert",
        "--accept-unmapped",
        "--request <req.json>",
    ] {
        assert!(text.contains(part), "{part}");
    }
    let capabilities = qemicore(&root, "capabilities");
    assert_eq!(code(&capabilities), 0);
    let document: Value = serde_json::from_slice(&capabilities.stdout).unwrap();
    let block = &document["quantum"];
    assert_eq!(block["entry_points"]["cli"]["compile"], "qemicore circuit");
    assert_eq!(
        block["simulate"]["backends"]["statevector"]["max_qubits"],
        30
    );
    std::fs::remove_dir_all(&root).unwrap();
}
