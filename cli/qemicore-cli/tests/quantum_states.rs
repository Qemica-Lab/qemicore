//! `qemicore prepare`, `estimate` and `solve`, as a user types them: a dump
//! on disk becomes a state, the state's specification is handed from one
//! command to the next as a file, and every command reads the same state.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use serde_json::{Value, json};

const H2: &str = include_str!("../../../crates/qemicore-interop/tests/fixtures/h2_sto3g.fcidump");

/// A fresh directory for one test.
fn scratch(name: &str) -> PathBuf {
    let root = std::env::temp_dir().join(format!(
        "qemicore-quantum-states-{name}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir(&root).unwrap();
    std::fs::write(root.join("h2.fcidump"), H2).unwrap();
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

/// Run a command that must succeed and return the `data` of its result.
fn ok(root: &Path, line: &str, output: &str) -> Value {
    let ran = qemicore(root, line);
    assert_eq!(code(&ran), 0, "{line}: {ran:?}");
    // stdout stays clean: the result is the file.
    assert!(ran.stdout.is_empty(), "{line}");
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

/// The full-CI total energy of minimal-basis H2 from its integrals (Szabo and
/// Ostlund, *Modern Quantum Chemistry*, chapter 3): the lower root of the
/// 2×2 matrix over the two closed-shell determinants, plus `1/R`; and the
/// weight of the Hartree–Fock determinant in that root.
fn h2_exact() -> (f64, f64) {
    let (h11, h22, j11, j22, k12) = (-1.2528_f64, -0.4756, 0.6746, 0.6975, 0.1813);
    let (e1, e2) = (2.0 * h11 + j11, 2.0 * h22 + j22);
    let lower = 0.5 * (e1 + e2) - (0.25 * (e1 - e2) * (e1 - e2) + k12 * k12).sqrt();
    let ratio = (lower - e1) / k12;
    (lower + 1.0 / 1.4, 1.0 / (1.0 + ratio * ratio))
}

/// The first command of a chain: the two leading determinants of the CAS
/// vector of H2, with the overlap analysis, its circuit and its
/// specification each in a file of its own.
fn prepare_state(root: &Path) -> Value {
    ok(
        root,
        "prepare --hamiltonian h2.fcidump --state ci --source casci --max-determinants 2 \
         --overlap --qasm prep.qasm --write-state state.json --output prepare.json",
        "prepare.json",
    )
}

/// **A dump becomes a state, and the state goes from command to command as a
/// file.** `prepare --state ci` writes the resolved specification;
/// `estimate` and `solve` read it; all three report the same state, and its
/// energy is the closed form of H2.
#[test]
fn a_state_specification_is_handed_from_prepare_to_estimate_and_solve() {
    let root = scratch("chain");
    let (exact, hf_weight) = h2_exact();
    let prepared = prepare_state(&root);
    assert!((number(&prepared["state"]["energy"]) - exact).abs() < 1e-9);
    assert_eq!(prepared["state"]["cut"]["kept_determinants"], 2);
    assert!(number(&prepared["state"]["cut"]["dropped_weight"]) < 1e-12);
    let leading = &prepared["state"]["determinants"][0];
    assert_eq!(leading["bits"], "1100");
    assert!((number(&leading["coefficient"]).powi(2) - hf_weight).abs() < 1e-9);
    let overlap = &prepared["state"]["overlap"]["exact"]["overlap"];
    assert_eq!(overlap["kind"], "exact");
    assert!((number(&overlap["value"]) - 1.0).abs() < 1e-9);
    // The circuit was asked for by naming its file, and is that file.
    let qasm = std::fs::read_to_string(root.join("prep.qasm")).unwrap();
    assert_eq!(prepared["circuit"]["exports"]["qasm3"], qasm.as_str());
    assert_eq!(prepared["circuit"]["construction"], "sum_of_slaters");
    // The state file is the resolved specification, every default written in.
    let state = read_json(&root.join("state.json"));
    assert_eq!(
        state,
        json!({"kind": "ci", "source": {"kind": "casci"}, "max_determinants": 2})
    );
    // No path entered the request.
    let identity = read_json(&root.join("prepare.json"))["identity"].to_string();
    for name in ["h2.fcidump", "prep.qasm", "state.json"] {
        assert!(!identity.contains(name), "{name}");
    }

    let estimated = ok(
        &root,
        "estimate --hamiltonian h2.fcidump --state-file state.json --estimator grouped-pauli \
         --shots 40000 --seed 7 --two-body --epsilon 0.01 --delta 0.05 --output estimate.json",
        "estimate.json",
    );
    assert_eq!(estimated["state"], {
        // The same state, without the overlap analysis only prepare ran.
        let mut state = prepared["state"].clone();
        state["overlap"] = Value::Null;
        state
    });
    let energy = &estimated["energy"];
    let (value, error) = (number(&energy["value"]), number(&energy["standard_error"]));
    assert!(error > 0.0 && error < 0.02, "{energy}");
    assert!(
        (value - exact).abs() <= 5.0 * error,
        "{energy} against {exact}"
    );
    // The occupation of the bonding orbital is the Hartree-Fock weight.
    let alpha = &estimated["one_rdm"]["alpha"];
    let alpha_error = &estimated["one_rdm"]["alpha_error"];
    assert!(
        (number(&alpha[0]) - hf_weight).abs() <= 5.0 * number(&alpha_error[0]) + 1e-12,
        "{alpha}"
    );
    assert_eq!(estimated["two_rdm"]["values"].as_array().unwrap().len(), 16);
    let counts = estimated["account"]["counts"].as_array().unwrap();
    assert_eq!(counts[0]["basis"], "bound");
    assert_eq!(counts[1]["basis"], "estimate");

    let solved = ok(
        &root,
        "solve --hamiltonian h2.fcidump --state-file state.json --method krylov --dimension 2 \
         --step 0.7 --output solve.json",
        "solve.json",
    );
    assert!((number(&solved["solution"]["energy"]) - exact).abs() < 1e-8);
    assert!((number(&solved["classical"]["ground_energy"]) - exact).abs() < 1e-9);
    assert!((number(&solved["classical"]["overlap"]) - 1.0).abs() < 1e-9);
    assert_eq!(solved["state"], estimated["state"]);

    std::fs::remove_dir_all(&root).unwrap();
}

/// **Phase estimation starts from the prepared state.** `circuit
/// --initial-state` reads the specification `prepare` wrote; the register
/// reads `-E·t/2π` on a grid of `2^bits`, and from an eigenstate nearly every
/// shot reads the grid point nearest the closed-form energy — more often
/// than from the Hartree–Fock determinant.
#[test]
fn a_phase_estimation_circuit_starts_from_the_prepared_state() {
    let root = scratch("qpe");
    let (exact, _) = h2_exact();
    let prepared = prepare_state(&root);
    let compiled = ok(
        &root,
        "circuit --hamiltonian h2.fcidump --construction qpe-trotter --time 1.0 --steps 2 \
         --bits 5 --no-measure --initial-state state.json --qasm qpe.qasm --output circuit.json",
        "circuit.json",
    );
    assert_eq!(compiled["preparation"]["system"], "prepared");
    assert_eq!(compiled["preparation"]["construction"], "sum_of_slaters");
    // The same state, without the overlap analysis only prepare ran.
    let mut state = prepared["state"].clone();
    state["overlap"] = Value::Null;
    assert_eq!(compiled["preparation"]["state"], state);
    assert_eq!(
        compiled["registers"],
        json!([{"role": "system", "start": 0, "len": 4},
               {"role": "phase", "start": 4, "len": 5},
               {"role": "preparation", "start": 9, "len": 2}])
    );
    let simulated = ok(
        &root,
        "simulate --circuit qpe.qasm --shots 1024 --sample-qubits 4-8 --seed 7 \
         --output simulation.json",
        "simulation.json",
    );
    let position = -exact / std::f64::consts::TAU * 32.0;
    let top = &simulated["samples"]["counts"][0];
    assert!(
        (number(&top["index"]) - position.round()).abs() < 0.5,
        "{top} against {position}"
    );
    assert!(top["count"].as_u64().unwrap() > 700, "{top}");
    // The same circuit from the Hartree-Fock determinant is less sure of it.
    ok(
        &root,
        "circuit --hamiltonian h2.fcidump --construction qpe-trotter --time 1.0 --steps 2 \
         --bits 5 --no-measure --initial-basis 1100 --qasm hf.qasm --output hf.json",
        "hf.json",
    );
    let from_hf = ok(
        &root,
        "simulate --circuit hf.qasm --shots 1024 --sample-qubits 4-8 --seed 7 --output hfsim.json",
        "hfsim.json",
    );
    assert!(
        from_hf["samples"]["counts"][0]["count"].as_u64().unwrap()
            <= top["count"].as_u64().unwrap()
    );
    std::fs::remove_dir_all(&root).unwrap();
}

/// **The flags form and the request form are one request**: the same id and
/// the same bytes, for each new command; and the other kinds of state are
/// reached from the flags.
#[test]
#[allow(
    clippy::too_many_lines,
    reason = "one table of command lines and the requests they must build"
)]
fn the_flags_build_the_request_the_library_would_be_given() {
    let root = scratch("forms");
    let wrap = |task: Value| json!({"schema": "qemicore.quantum-request/1", "task": task});
    let hamiltonian = json!({"format": "fcidump", "text": H2});
    let cases = [
        (
            "prepare --hamiltonian h2.fcidump --state mps --max-bond 4 --sweeps 6 --state-seed 3 \
             --entropies --circuit",
            wrap(json!({"verb": "prepare", "hamiltonian": hamiltonian,
                "state": {"kind": "mps", "max_bond": 4, "sweeps": 6, "seed": 3},
                "entropies": true, "circuit": true})),
            "prepare",
        ),
        (
            "prepare --hamiltonian h2.fcidump --state determinants \
             --determinants 1100:0.6,0011:-0.8 --overlap --confidence 0.9 --no-exact \
             --ground-estimate -1.13 --gap-estimate 0.6",
            wrap(json!({"verb": "prepare", "hamiltonian": hamiltonian,
                "state": {"kind": "determinants", "terms": [
                    {"bits": "1100", "coefficient": 0.6},
                    {"bits": "0011", "coefficient": -0.8}]},
                "overlap": {"confidence": 0.9, "exact": false, "ground_estimate": -1.13,
                    "gap_estimate": 0.6}})),
            "prepare",
        ),
        (
            "estimate --hamiltonian h2.fcidump --state ci --source sci --epsilon1 1e-5 \
             --estimator fermionic-shadows --snapshots 500 --batches 5 --seed 4",
            wrap(json!({"verb": "estimate", "hamiltonian": hamiltonian,
                "state": {"kind": "ci", "source": {"kind": "sci", "epsilon1": 1e-5}},
                "estimator": {"kind": "fermionic_shadows", "snapshots": 500, "batches": 5},
                "seed": 4})),
            "estimate",
        ),
        (
            // No estimator named: the exact one.
            "estimate --hamiltonian h2.fcidump --state mp2 --two-body",
            wrap(json!({"verb": "estimate", "hamiltonian": hamiltonian,
                "state": {"kind": "mp2"}, "estimator": {"kind": "exact"},
                "two_body": true})),
            "estimate",
        ),
        (
            "solve --hamiltonian h2.fcidump --state hf --method gaussian-filter --precision 0.02 \
             --unitary trotter --steps 2 --sampling 3000 --seed 5 --overlap-floor 0.9 --gap 0.5 \
             --prior-energy -1.13 --prior-radius 0.02",
            wrap(json!({"verb": "solve", "hamiltonian": hamiltonian,
                "initial_state": {"prepared": {"kind": "hf"}},
                "method": {"kind": "gaussian_filter", "precision": 0.02},
                "unitary": {"kind": "trotter", "steps": 2},
                "sampling": {"fixed": 3000}, "seed": 5,
                "assumptions": {"overlap": 0.9, "gap": 0.5,
                    "prior": {"energy": -1.13, "radius": 0.02}}})),
            "solve",
        ),
        (
            "solve --hamiltonian h2.fcidump --initial-basis 1100 --method subspace-expansion \
             --doubles --spin-flip --threshold 1e-8",
            wrap(json!({"verb": "solve", "hamiltonian": hamiltonian,
                "initial_state": {"basis": "1100"},
                "method": {"kind": "subspace_expansion", "threshold": 1e-8,
                    "pool": {"doubles": true, "spin_conserving": false}}})),
            "solve",
        ),
        (
            "solve --hamiltonian h2.fcidump --state hf --method sample-based-diagonalisation \
             --samples-per-batch 10 --batches 2 --iterations 2 --no-spin-symmetrise \
             --max-space 100 --sampling 50 --seed 2",
            wrap(json!({"verb": "solve", "hamiltonian": hamiltonian,
                "initial_state": {"prepared": {"kind": "hf"}},
                "method": {"kind": "sample_based_diagonalisation", "samples_per_batch": 10,
                    "batches": 2, "iterations": 2, "spin_symmetrise": false,
                    "max_determinants": 100},
                "sampling": {"fixed": 50}, "seed": 2})),
            "solve",
        ),
        (
            // The options of the sample-based diagonalisation: the
            // time-evolution sampler, the determinant selection and the
            // diagnostics.
            "solve --hamiltonian h2.fcidump --initial-basis 1100 --method sqd \
             --sampler time-evolution --krylov-dimension 2 --evolution-time-step 3.0 \
             --shots-per-state 200 --evolution-tolerance 1e-9 --selection determinants \
             --diagnostics --no-classical-comparison --reference casci --seed 4",
            wrap(json!({"verb": "solve", "hamiltonian": hamiltonian,
                "initial_state": {"basis": "1100"},
                "method": {"kind": "sqd", "sampler": "time_evolution",
                    "selection": "determinants",
                    "time_evolution": {"krylov_dimension": 2, "time_step": 3.0,
                        "shots_per_state": 200, "tolerance": 1e-9},
                    "diagnostics": {"enabled": true, "classical_comparison": false,
                        "reference": "casci"}},
                "seed": 4})),
            "solve",
        ),
    ];
    for (index, (line, request, command)) in cases.iter().enumerate() {
        let flags = qemicore(&root, &format!("{line} --output flags.json"));
        assert_eq!(code(&flags), 0, "{line}: {flags:?}");
        std::fs::write(root.join("request.json"), request.to_string()).unwrap();
        let document = qemicore(
            &root,
            &format!("{command} --request request.json --output request-result.json"),
        );
        assert_eq!(code(&document), 0, "{line}: {document:?}");
        let (a, b) = (
            std::fs::read(root.join("flags.json")).unwrap(),
            std::fs::read(root.join("request-result.json")).unwrap(),
        );
        assert!(a == b, "case {index}: the two forms differ: {line}");
        assert_eq!(
            read_json(&root.join("flags.json"))["status"],
            "ok",
            "{line}"
        );
    }
    std::fs::remove_dir_all(&root).unwrap();
}

/// **A force cost is read from a file, and its refusal is the result.** The
/// request fails with the module's refusal, exit 3, and the matrices that
/// were estimated are still in the file.
#[test]
fn a_force_cost_file_is_counted_or_refused_in_the_result() {
    let root = scratch("force");
    let derivative = json!({"one_body": [[0.2, 0.0], [0.0, -0.1]],
        "two_body": [0.1, 0.0, 0.0, 0.05, 0.0, 0.02, 0.02, 0.0,
                     0.0, 0.02, 0.02, 0.0, 0.05, 0.0, 0.0, 0.1]});
    let force = |estimator: &str| {
        json!({"components": [derivative], "epsilon": 1e-3, "delta": 0.01,
            "estimator": {"kind": estimator}})
    };
    std::fs::write(root.join("force.json"), force("grouped_pauli").to_string()).unwrap();
    let counted = ok(
        &root,
        "estimate --hamiltonian h2.fcidump --state hf --force-cost force.json --output r.json",
        "r.json",
    );
    let report = &counted["force_cost"]["report"];
    assert_eq!(report["basis"], "bound");
    assert!(report["state_preparations"].as_u64().unwrap() > 1000);
    assert!(
        report["excluded"]
            .as_str()
            .unwrap()
            .contains("NOT included")
    );

    std::fs::write(
        root.join("force.json"),
        force("number_conserving_shadows").to_string(),
    )
    .unwrap();
    let refused = qemicore(
        &root,
        "estimate --hamiltonian h2.fcidump --state hf --force-cost force.json --output r.json",
    );
    assert_eq!(code(&refused), 3, "{refused:?}");
    let document = read_json(&root.join("r.json"));
    assert_eq!(document["error_code"], "UNSUPPORTED");
    assert_eq!(document["data"]["force_cost"]["refusal"], document["error"]);
    assert!(document["data"]["one_rdm"]["alpha"].is_array());
    assert!(
        document["error"]
            .to_string()
            .contains("number-conserving shadows")
    );
    std::fs::remove_dir_all(&root).unwrap();
}

/// **An energy readout is read from a file** and is the `energy` object of
/// the request: the flag and the whole request give the same bytes, the
/// result carries the readout with both bootstrap intervals, and a block
/// out of range is refused in the result file.
#[test]
fn an_energy_readout_file_is_the_energy_object_of_the_request() {
    let root = scratch("energy-readout");
    let block = json!({"scheme": {"kind": "grouped"}, "shots": 2000,
        "bootstrap": {"replicas": 20}});
    std::fs::write(root.join("energy.json"), block.to_string()).unwrap();
    let flags = ok(
        &root,
        "estimate --hamiltonian h2.fcidump --state hf --seed 5 --energy-readout energy.json \
         --output flags.json",
        "flags.json",
    );
    let readout = &flags["energy_readout"];
    assert_eq!(readout["scheme"], "grouped");
    assert_eq!(readout["shots"], 2000);
    let interval = &readout["bootstrap"]["intervals"][0];
    assert_eq!(interval["headline"], "percentile");
    assert!(interval["percentile"].is_array() && interval["basic"].is_array());

    let request = json!({"schema": "qemicore.quantum-request/1", "task": {
        "verb": "estimate", "hamiltonian": {"format": "fcidump", "text": H2},
        "state": {"kind": "hf"}, "estimator": {"kind": "exact"}, "seed": 5,
        "energy": block}});
    std::fs::write(root.join("request.json"), request.to_string()).unwrap();
    let document = qemicore(
        &root,
        "estimate --request request.json --output request-result.json",
    );
    assert_eq!(code(&document), 0, "{document:?}");
    assert!(
        std::fs::read(root.join("flags.json")).unwrap()
            == std::fs::read(root.join("request-result.json")).unwrap(),
        "the two forms differ"
    );

    std::fs::write(
        root.join("energy.json"),
        json!({"scheme": {"kind": "grouped"}, "shots": 0}).to_string(),
    )
    .unwrap();
    let refused = qemicore(
        &root,
        "estimate --hamiltonian h2.fcidump --state hf --energy-readout energy.json \
         --output refused.json",
    );
    assert_ne!(code(&refused), 0, "{refused:?}");
    assert!(
        String::from_utf8_lossy(&refused.stderr).contains("quantum.estimate.energy.shots")
            || read_json(&root.join("refused.json"))
                .to_string()
                .contains("quantum.estimate.energy.shots"),
        "{refused:?}"
    );
    std::fs::remove_dir_all(&root).unwrap();
}

/// A command line that names no request is refused on `argv`, exit 2, with
/// nothing written.
#[test]
fn a_command_line_that_names_no_request_is_refused() {
    let root = scratch("argv");
    std::fs::write(root.join("state.json"), r#"{"kind": "hf"}"#).unwrap();
    std::fs::write(root.join("h2.txt"), H2).unwrap();
    for (line, part) in [
        (
            "prepare --hamiltonian h2.fcidump --state hf",
            "--output is required",
        ),
        (
            "prepare --state hf --output r.json",
            "--hamiltonian is required",
        ),
        (
            "prepare --hamiltonian h2.fcidump --output r.json",
            "--state or --state-file",
        ),
        (
            "prepare --hamiltonian h2.txt --state hf --output r.json",
            "never guessed",
        ),
        (
            "prepare --hamiltonian h2.fcidump --state hf --state-file state.json --output r.json",
            "both name the state",
        ),
        (
            "prepare --hamiltonian h2.fcidump --state-file state.json --max-bond 4 \
             --output r.json",
            "whole state specification",
        ),
        (
            "prepare --hamiltonian h2.fcidump --state hf --confidence 0.9 --output r.json",
            "--overlap",
        ),
        (
            "prepare --hamiltonian h2.fcidump --state determinants --determinants 1100 \
             --output r.json",
            "<bits>:<coefficient>",
        ),
        (
            "prepare --request state.json --state hf --output r.json",
            "whole request",
        ),
        (
            "estimate --hamiltonian h2.fcidump --state hf --shots 100 --output r.json",
            "--estimator",
        ),
        (
            "estimate --hamiltonian h2.fcidump --state hf --shot 100 --output r.json",
            "--shot",
        ),
        (
            "solve --hamiltonian h2.fcidump --state hf --output r.json",
            "--method is required",
        ),
        (
            "solve --hamiltonian h2.fcidump --method krylov --output r.json",
            "exactly one initial state",
        ),
        (
            "solve --hamiltonian h2.fcidump --state hf --initial-basis 1100 --method krylov \
             --output r.json",
            "exactly one initial state",
        ),
        (
            "solve --hamiltonian h2.fcidump --state hf --method krylov --steps 2 --output r.json",
            "--unitary trotter",
        ),
        (
            "solve --hamiltonian h2.fcidump --state hf --method gaussian-filter \
             --prior-energy -1.1 --output r.json",
            "give both",
        ),
        (
            "circuit --hamiltonian h2.fcidump --construction walk --initial-basis 1100 \
             --initial-state state.json --output r.json",
            "both name",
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

/// A state file that is not JSON is read when the request is built: the
/// refusal is a result file with no identity, and still exit 2.
#[test]
fn a_state_file_that_is_not_a_specification_is_refused_in_the_result() {
    let root = scratch("statefile");
    std::fs::write(root.join("bad.json"), "not json").unwrap();
    let refused = qemicore(
        &root,
        "prepare --hamiltonian h2.fcidump --state-file bad.json --output r.json",
    );
    assert_eq!(code(&refused), 2, "{refused:?}");
    let document = read_json(&root.join("r.json"));
    assert!(document["content_hash"].is_null());
    assert!(
        document["error"]
            .to_string()
            .contains("not a state specification")
    );
    std::fs::remove_dir_all(&root).unwrap();
}

/// What the library refuses is written as a result, with its exit code: the
/// flags are passed through as typed, so the one resolver refuses a
/// misspelling in its own words, and a ceiling is named by the crate that
/// holds it.
#[test]
fn a_refused_request_is_a_result_file_and_an_exit_code() {
    let root = scratch("refusals");
    // Eight electrons in eight orbitals: 4900 determinants, above the dense
    // CI; and thirteen orbitals, above the DMRG.
    std::fs::write(root.join("eight.fcidump"), wide(8, 8)).unwrap();
    std::fs::write(root.join("thirteen.fcidump"), wide(13, 2)).unwrap();
    std::fs::write(root.join("chain.txt"), CHAIN).unwrap();
    for (line, exit, error_code, part) in REFUSALS.iter().copied() {
        let refused = qemicore(&root, &format!("{line} --output r.json"));
        assert_eq!(code(&refused), exit, "{line}: {refused:?}");
        let document = read_json(&root.join("r.json"));
        assert_eq!(document["status"], "fail", "{line}");
        assert_eq!(document["error_code"], error_code, "{line}");
        assert!(
            document["error"].to_string().contains(part),
            "{line}: {}",
            document["error"]
        );
        std::fs::remove_file(root.join("r.json")).unwrap();
    }
    std::fs::remove_dir_all(&root).unwrap();
}

/// `-ZZ - X/2` on the left qubit, as Qiskit labels.
const CHAIN: &str = "-1.0 * ZZ\n-0.5 * XI\n";

/// A dump of `orbitals` orbitals whose only integrals are a diagonal
/// one-body term: enough to have a register of a given width.
fn wide(orbitals: usize, electrons: usize) -> String {
    let mut text = format!(" &FCI NORB={orbitals},NELEC={electrons},MS2=0,\n  ISYM=1,\n &END\n");
    for p in 1..=orbitals {
        let _ = writeln!(text, " -0.{p:02} {p} {p} 0 0");
    }
    text.push_str(" 0.0 0 0 0 0\n");
    text
}

/// Command lines the library refuses: the line, its exit code, the error
/// code, and a part of the message.
const REFUSALS: &[(&str, i32, &str, &str)] = &[
    (
        "prepare --hamiltonian h2.fcidump --state cc",
        2,
        "INVALID_INPUT",
        "variant `cc`",
    ),
    (
        "prepare --hamiltonian h2.fcidump --state hf --max-bond 4",
        2,
        "INVALID_INPUT",
        "unknown field `max_bond`",
    ),
    (
        "prepare --hamiltonian h2.fcidump --state ci",
        2,
        "INVALID_INPUT",
        "missing field `source`",
    ),
    (
        "prepare --hamiltonian h2.fcidump --state hf --entropies",
        2,
        "INVALID_INPUT",
        "matrix-product state",
    ),
    (
        "prepare --hamiltonian eight.fcidump --state ci --source casci",
        3,
        "UNSUPPORTED",
        "MAX_DETERMINANTS is 4096",
    ),
    (
        "prepare --hamiltonian thirteen.fcidump --state mps",
        3,
        "UNSUPPORTED",
        "stops at 12 orbitals",
    ),
    (
        "prepare --hamiltonian h2.fcidump --state determinants --determinants 1000:1.0",
        2,
        "INVALID_INPUT",
        "outside the sector",
    ),
    (
        "prepare --hamiltonian chain.txt --format qiskit_labels --qubits 2 --state hf",
        2,
        "INVALID_INPUT",
        "FCIDUMP",
    ),
    (
        "estimate --hamiltonian h2.fcidump --state hf --estimator tomography",
        2,
        "INVALID_INPUT",
        "variant `tomography`",
    ),
    (
        "estimate --hamiltonian h2.fcidump --state hf --epsilon 0.01 --delta 0.05",
        2,
        "INVALID_INPUT",
        "samples nothing",
    ),
    (
        "estimate --hamiltonian thirteen.fcidump --state hf",
        3,
        "UNSUPPORTED",
        "MAX_SPIN_ORBITALS is 16",
    ),
    (
        "solve --hamiltonian h2.fcidump --state hf --method vqe",
        2,
        "INVALID_INPUT",
        "variant `vqe`",
    ),
    (
        "solve --hamiltonian h2.fcidump --state hf --method krylov --dimension 2",
        2,
        "INVALID_INPUT",
        "give `step`",
    ),
    (
        "solve --hamiltonian h2.fcidump --state hf --method statistical-phase-estimation \
             --precision 0.01",
        2,
        "INVALID_INPUT",
        "does not make it",
    ),
    (
        "solve --hamiltonian h2.fcidump --state hf --method robust-phase-estimation \
             --precision 0.01 --overlap-floor 0.3",
        2,
        "INVALID_INPUT",
        "0.5359",
    ),
    (
        "solve --hamiltonian chain.txt --format qiskit_labels --qubits 2 --state hf \
             --method subspace-expansion",
        2,
        "INVALID_INPUT",
        "FCIDUMP",
    ),
    (
        "solve --hamiltonian chain.txt --format qiskit_labels --qubits 2 --initial-basis 101 \
             --method subspace-expansion",
        2,
        "INVALID_INPUT",
        "each of the 2 qubits",
    ),
];

/// An operator text is a Hamiltonian for `solve`, with a plain initial
/// state: the Chebyshev Krylov basis on a two-qubit chain reads its ground
/// energy, `-sqrt(1 + 1/4)`.
#[test]
fn an_operator_text_is_solved_from_a_basis_state() {
    let root = scratch("chain-text");
    std::fs::write(root.join("chain.txt"), CHAIN).unwrap();
    let solved = ok(
        &root,
        "solve --hamiltonian chain.txt --format qiskit_labels --qubits 2 --initial-basis 00 \
         --method krylov --basis chebyshev --dimension 4 --output chain.json",
        "chain.json",
    );
    assert!((number(&solved["solution"]["energy"]) + 1.25_f64.sqrt()).abs() < 1e-8);
    assert_eq!(solved["unitary"], "walk");
    std::fs::remove_dir_all(&root).unwrap();
}

/// The usage text names the three commands, and the capability document the
/// CLI serves describes them.
#[test]
fn the_commands_are_listed_where_a_user_looks() {
    let root = scratch("usage");
    let help = qemicore(&root, "help");
    let text = String::from_utf8_lossy(&help.stdout);
    for part in [
        "qemicore prepare",
        "qemicore estimate",
        "qemicore solve",
        "--write-state",
        "--state-file <state.json>",
        "--initial-state <state.json>",
    ] {
        assert!(text.contains(part), "{part}");
    }
    let capabilities = qemicore(&root, "capabilities");
    assert_eq!(code(&capabilities), 0);
    let document: Value = serde_json::from_slice(&capabilities.stdout).unwrap();
    let block = &document["quantum"];
    assert_eq!(
        block["verbs"],
        json!([
            "compile",
            "simulate",
            "convert",
            "prepare",
            "estimate",
            "solve",
            "cost",
            "embed",
            "import_results",
            "measurement_programs"
        ])
    );
    assert_eq!(block["entry_points"]["cli"]["solve"], "qemicore solve");
    assert_eq!(block["states"]["kinds"]["mps"]["max_orbitals"], 12);
    assert_eq!(block["estimate"]["max_qubits"], 16);
    assert_eq!(block["solve"]["classical_default"]["max_qubits"], 10);
    std::fs::remove_dir_all(&root).unwrap();
}

/// **Measured counts reach a sample-based diagonalisation as a file.** The
/// preparation circuit of the two leading CI determinants of H2 is sampled by
/// `simulate` on the four system qubits; `solve --method sqd --counts` reads
/// that result. Both closed-shell determinants are in the samples, and with
/// spin symmetrisation they span the sector: the closed-form energy.
#[test]
fn simulated_counts_feed_a_sample_based_diagonalisation() {
    let root = scratch("sqd");
    prepare_state(&root);
    ok(
        &root,
        "simulate --circuit prep.qasm --shots 400 --sample-qubits 0-3 --seed 9 \
         --output samples.json",
        "samples.json",
    );
    let out = ok(
        &root,
        "solve --hamiltonian h2.fcidump --initial-basis 1100 --method sqd --counts samples.json \
         --output sqd.json",
        "sqd.json",
    );
    let (exact, _) = h2_exact();
    assert!((number(&out["solution"]["energy"]) - exact).abs() < 1e-9);
    assert_eq!(out["detail"]["source"], "counts");
    assert_eq!(out["detail"]["shots"], 400);
    // Counts and shots drawn here are two sources of samples, not one.
    let both = qemicore(
        &root,
        "solve --hamiltonian h2.fcidump --initial-basis 1100 --method sqd --counts samples.json \
         --sampling 10 --output both.json",
    );
    assert_ne!(code(&both), 0);
    std::fs::remove_dir_all(&root).unwrap();
}
