//! `qemicore convert`, beyond circuits and operators, as a user types it:
//! a foreign deck translated into a native job, plane-wave and Wannier
//! files read into records, a downfolded model written as `_hr.dat`, and
//! the QIR version of an export.
//!
//! ```text
//! qemicore convert --from gaussian_input --to jobspec --input water.gjf \
//!                  --output translate.json --write water.job.json
//! qemicore run -r water.job.json -o water.out.json
//! qemicore convert --from vasprun --input vasprun.xml --output vasprun.json
//! qemicore convert --from tight_binding --input model.json \
//!                  --output hr.json --write model_hr.dat
//! qemicore convert --from wannier90_hr --input model_hr.dat --output record.json
//! qemicore convert --from qasm3 --to qir --qir-version 2 --input bell.qasm \
//!                  --output qir.json --write bell.ll
//! ```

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
        "qemicore-convert-{name}-{}-{}",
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

/// Run a quantum verb that must succeed and return the `data` of its result.
fn verb(root: &Path, line: &str, output: &str) -> Value {
    let ran = qemicore(root, line);
    assert_eq!(code(&ran), 0, "{line}: {ran:?}");
    let mut document = read_json(&root.join(output));
    assert_eq!(document["schema"], "qemicore.quantum-result/1");
    assert_eq!(document["status"], "ok", "{line}");
    document["data"].take()
}

const FIXTURES: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../crates/qemicore-interop/tests/fixtures"
);

fn fixture(root: &Path, relative: &str, name: &str) {
    std::fs::copy(Path::new(FIXTURES).join(relative), root.join(name))
        .unwrap_or_else(|e| panic!("{relative}: {e}"));
}

const WATER_HF: &str = "%nprocshared=4\n# HF/STO-3G\n\nwater\n\n0 1\nO 0.0 0.0 0.11779\nH 0.0 0.755453 -0.471161\nH 0.0 -0.755453 -0.471161\n\n";
const WATER_B3LYP: &str = "# B3LYP/6-31G(d)\n\nwater\n\n0 1\nO 0.0 0.0 0.11779\nH 0.0 0.755453 -0.471161\nH 0.0 -0.755453 -0.471161\n\n";

/// **A deck becomes a job the same binary runs.**
#[test]
fn a_gaussian_deck_is_translated_and_the_job_runs() {
    let root = scratch("deck");
    std::fs::write(root.join("water.gjf"), WATER_HF).unwrap();
    let data = verb(
        &root,
        "convert --from gaussian_input --to jobspec --input water.gjf --output translate.json --write water.job.json",
        "translate.json",
    );
    let report = &data["translation"];
    assert!(report["blocking"].as_array().unwrap().is_empty());
    assert!(!report["mapped"].as_array().unwrap().is_empty());
    assert!(!report["ignored"].as_array().unwrap().is_empty());
    assert!(!report["differences"].as_array().unwrap().is_empty());
    assert!(report["defaults"].is_array());
    // The file written is the job, and the engine runs it.
    let job = read_json(&root.join("water.job.json"));
    assert_eq!(job, data["jobspec"]);
    assert_eq!(
        job["method"],
        serde_json::json!({"method": "HF", "basis": "STO-3G"})
    );
    let planned = qemicore(&root, "plan -r water.job.json");
    assert_eq!(code(&planned), 0, "{planned:?}");
    let ran = qemicore(&root, "run -r water.job.json -o water.out.json");
    assert_eq!(code(&ran), 0, "{ran:?}");
    let result = read_json(&root.join("water.out.json"));
    assert!(result["error"].is_null());
    // RHF/STO-3G water at this geometry: a number any program gives.
    let energy = number(&result["energy"]["total"]);
    assert!((energy + 74.96).abs() < 0.02, "{energy}");

    // Gaussian's B3LYP is not the native one, with or without the flag, and
    // no job is written for it.
    std::fs::write(root.join("b3lyp.gjf"), WATER_B3LYP).unwrap();
    for extra in ["", " --accept-unmapped"] {
        let ran = qemicore(
            &root,
            &format!(
                "convert --from gaussian_input --to jobspec --input b3lyp.gjf --output blocked.json --write b3lyp.job.json{extra}"
            ),
        );
        assert_eq!(code(&ran), 3, "{ran:?}");
        let document = read_json(&root.join("blocked.json"));
        assert_eq!(document["status"], "fail");
        assert!(
            document["error"].to_string().contains("VWN functional III"),
            "{}",
            document["error"]
        );
        assert!(
            !document["data"]["translation"]["blocking"]
                .as_array()
                .unwrap()
                .is_empty()
        );
        assert!(document["data"].get("jobspec").is_none());
        assert!(!root.join("b3lyp.job.json").exists());
    }
    // Without a target a deck is still the neutral foreign job.
    let data = verb(
        &root,
        "convert --from gaussian_input --input water.gjf --output foreign.json",
        "foreign.json",
    );
    assert_eq!(data["to"], "foreign_job");
    assert_eq!(data["job"]["method"], "hf");
    std::fs::remove_dir_all(&root).unwrap();
}

/// **Plane-wave and Wannier files, each read into its reader's record.**
#[test]
fn materials_files_are_read_into_records() {
    let root = scratch("materials");
    for (format, relative, file, check) in [
        (
            "vasprun",
            "materials/vasprun_si2.xml",
            "vasprun.xml",
            "/final_structure/lattice_angstrom",
        ),
        (
            "outcar",
            "materials/outcar_two_steps.txt",
            "OUTCAR",
            "/energies/free_energy_toten_ev",
        ),
        (
            "chgcar",
            "materials/chgcar_eight_electrons.vasp",
            "CHGCAR",
            "/electrons",
        ),
        (
            "qe_xml",
            "materials/qe_si2.xml",
            "qe.xml",
            "/total_energy_hartree",
        ),
        (
            "wannier90_win",
            "wannier90/chain.win",
            "chain.win",
            "/num_wann",
        ),
        (
            "wannier90_eig",
            "wannier90/chain.eig",
            "chain.eig",
            "/energies_ev",
        ),
        (
            "wannier90_mmn",
            "wannier90/chain.mmn",
            "chain.mmn",
            "/blocks",
        ),
        (
            "wannier90_amn",
            "wannier90/chain.amn",
            "chain.amn",
            "/projections",
        ),
        (
            "wannier90_hr",
            "wannier90/chain_hr.dat",
            "chain_hr.dat",
            "/hoppings_ev",
        ),
    ] {
        fixture(&root, relative, file);
        let data = verb(
            &root,
            &format!(
                "convert --from {format} --input {file} --output {format}.json --write {format}.record.json"
            ),
            &format!("{format}.json"),
        );
        assert_eq!(data["to"], "record");
        assert_eq!(data["record"]["file"], format);
        assert!(
            !data["record"].pointer(check).unwrap().is_null(),
            "{format}{check}"
        );
        assert_eq!(
            read_json(&root.join(format!("{format}.record.json"))),
            data["record"]
        );
    }
    assert_eq!(
        read_json(&root.join("chgcar.record.json"))["electrons"],
        8.0
    );
    std::fs::remove_dir_all(&root).unwrap();
}

/// **A downfolded model is written as `_hr.dat` and read back.**
#[test]
fn a_tight_binding_model_round_trips_through_hr_dat() {
    let root = scratch("model");
    // A model as a downfold job writes it: one orbital, a hop of -1 eV.
    let ha = 1.0 / 27.211_386_245_988_f64;
    let model = serde_json::json!({
        "schema": "qemicore.tight-binding/1",
        "lattice": [[4.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]],
        "mesh": [2, 1, 1],
        "wannier": 1,
        "vectors": [[0, 0, 0], [1, 0, 0], [-1, 0, 0]],
        "degeneracy": [1, 2, 2],
        "hoppings": [[[0.5 * ha, 0.0]], [[-ha, 0.0]], [[-ha, 0.0]]],
        "centres": [[0.0, 0.0, 0.0]],
        "spreads": [1.0],
        "decay": [{"distance": 0.0, "largest": 0.5 * ha}],
        "hermiticity": 0.0,
    });
    std::fs::write(root.join("model.json"), model.to_string()).unwrap();
    let data = verb(
        &root,
        "convert --from tight_binding --input model.json --output hr.json --write model_hr.dat",
        "hr.json",
    );
    assert_eq!(data["to"], "wannier90_hr");
    let text = std::fs::read_to_string(root.join("model_hr.dat")).unwrap();
    assert_eq!(text, data["text"].as_str().unwrap());
    let record = verb(
        &root,
        "convert --from wannier90_hr --input model_hr.dat --output back.json",
        "back.json",
    );
    let hoppings = &record["record"]["hoppings_ev"];
    assert!((number(&hoppings[0][0][0]) - 0.5).abs() < 1e-14);
    assert!((number(&hoppings[1][0][0]) + 1.0).abs() < 1e-14);
    assert_eq!(record["record"]["degeneracy"], serde_json::json!([1, 2, 2]));
    std::fs::remove_dir_all(&root).unwrap();
}

/// **The QIR version of an export is a flag.**
#[test]
fn the_qir_version_is_chosen_on_the_command_line() {
    let root = scratch("qir");
    std::fs::write(
        root.join("bell.qasm"),
        "OPENQASM 3.0;\ninclude \"stdgates.inc\";\nqubit[2] q;\nbit[2] c;\nh q[0];\ncx q[0], q[1];\nc[0] = measure q[0];\nc[1] = measure q[1];\n",
    )
    .unwrap();
    verb(
        &root,
        "convert --from qasm3 --to qir --input bell.qasm --output v1.json --write bell.v1.ll",
        "v1.json",
    );
    verb(
        &root,
        "convert --from qasm3 --to qir --qir-version 2 --input bell.qasm --output v2.json --write bell.ll",
        "v2.json",
    );
    let (first, second) = (
        std::fs::read_to_string(root.join("bell.v1.ll")).unwrap(),
        std::fs::read_to_string(root.join("bell.ll")).unwrap(),
    );
    assert!(first.contains("!\"qir_major_version\", i32 1") && first.contains("%Qubit*"));
    assert!(second.contains("!\"qir_major_version\", i32 2") && !second.contains("%Qubit*"));
    // Either reads back to the circuit, and simulates to a Bell pair.
    for file in ["bell.v1.ll", "bell.ll"] {
        let back = verb(
            &root,
            &format!("convert --from qir --input {file} --output back.json"),
            "back.json",
        );
        assert_eq!(back["instructions"], 4);
        let simulated = verb(
            &root,
            &format!("simulate --circuit {file} --shots 64 --seed 3 --output sim.json"),
            "sim.json",
        );
        assert_eq!(simulated["qubits"], 2);
    }
    // The compile and prepare commands take the same flag.
    fixture(&root, "h2_sto3g.fcidump", "h2.fcidump");
    verb(
        &root,
        "circuit --hamiltonian h2.fcidump --construction trotter --time 0.5 --qir trotter.ll --qir-version 2 --output circuit.json",
        "circuit.json",
    );
    assert!(
        std::fs::read_to_string(root.join("trotter.ll"))
            .unwrap()
            .contains("!\"qir_major_version\", i32 2")
    );
    verb(
        &root,
        "prepare --hamiltonian h2.fcidump --state hf --qir hf.ll --qir-version 2 --output prepare.json",
        "prepare.json",
    );
    assert!(
        std::fs::read_to_string(root.join("hf.ll"))
            .unwrap()
            .contains("!\"qir_major_version\", i32 2")
    );
    // A version with nothing to write, and a version that does not exist.
    let ran = qemicore(
        &root,
        "convert --from qir --to qasm3 --qir-version 2 --input bell.ll --output none.json",
    );
    assert_eq!(code(&ran), 2, "{ran:?}");
    assert!(
        read_json(&root.join("none.json"))["error"]
            .to_string()
            .contains("the request asks for none")
    );
    let ran = qemicore(
        &root,
        "convert --from qasm3 --to qir --qir-version 3 --input bell.qasm --output three.json",
    );
    assert_eq!(code(&ran), 2, "{ran:?}");
    std::fs::remove_dir_all(&root).unwrap();
}
