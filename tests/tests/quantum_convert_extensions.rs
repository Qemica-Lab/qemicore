//! The convert verb beyond circuits and operators: a foreign deck translated
//! into a native job, the output files of plane-wave and Wannier programs as
//! records, a tight-binding model as `_hr.dat`, and the QIR version of an
//! export.
//!
//! What is held here, and against what:
//!
//! - **A translated deck is a job this engine plans.** The `JobSpec` in the
//!   result is the one `qemicore_interop::chem::translate` returns, it is
//!   read back by the workflow's own reader, and the planner accepts it. A
//!   Hartree–Fock deck is also compared with the job written by hand.
//! - **A name is translated only where it is the same thing.** Gaussian's
//!   `B3LYP` is refused with the VWN III explanation, and
//!   `accept_unmapped` does not accept what blocks.
//! - **A record is the reader's structure.** Every fixture the readers are
//!   tested on comes back through the verb with the numbers the reader
//!   holds, to the bit, and with the anchors those fixtures were written
//!   around (eight electrons in a `CHGCAR`, a hand-typed `_hr.dat`).
//! - **`_hr.dat` is electronvolts, first index fastest**, checked on the
//!   text itself and by reading it back.
//! - **QIR 1 and QIR 2** are the writer's two spellings, each read back to
//!   the same circuit.

#![allow(
    clippy::float_cmp,
    clippy::too_many_lines,
    reason = "tests compare engine output to the bit and keep one scenario per function"
)]

use qemicore::common::ctx::Ctx;
use qemicore::common::schema::job::JobSpec;
use qemicore::workflow::{plan, quantum};
use qemicore_common::units::HARTREE_PER_EV;
use qemicore_interop::chem::{gaussian_input, orca_input, translate};
use qemicore_interop::materials::wannier90::{amn, eig, hr, mmn, win};
use qemicore_interop::materials::{chgcar, outcar, qe_xml, vasprun};
use qemicore_interop::{qasm3, qir_llvm};
use qemicore_wannier::interpolate::{SCHEMA, Shell, TightBinding};
use serde_json::{Value, json};

const WATER: &str = "O 0.0 0.0 0.11779\nH 0.0 0.755453 -0.471161\nH 0.0 -0.755453 -0.471161\n";
const GIB: u64 = 1 << 30;

fn run(task: &Value) -> Value {
    let request = json!({"schema": quantum::REQUEST_SCHEMA, "task": task}).to_string();
    let execution = quantum::execute_json(&Ctx::new(), &request).expect("a result");
    serde_json::from_str(&execution.document).expect("JSON")
}

fn ok(task: &Value) -> Value {
    let document = run(task);
    assert_eq!(document["status"], "ok", "{}", document["error"]);
    document
}

fn refused(task: &Value) -> String {
    let request = json!({"schema": quantum::REQUEST_SCHEMA, "task": task}).to_string();
    quantum::execute_json(&Ctx::new(), &request)
        .expect_err("refused before an identity exists")
        .to_string()
}

fn gaussian(route: &str) -> String {
    format!("{route}\n\ntitle\n\n0 1\n{WATER}\n")
}

fn orca(head: &str) -> String {
    format!("{head}\n* xyz 0 1\n{WATER}*\n")
}

fn has(list: &Value, keyword: &str, needle: &str) -> bool {
    list.as_array().expect("a list").iter().any(|entry| {
        entry["keyword"] == keyword && entry["note"].as_str().expect("note").contains(needle)
    })
}

/// The job of a successful translation, read by the workflow's own reader.
fn job_of(document: &Value) -> JobSpec {
    let text = serde_json::to_string(&document["data"]["jobspec"]).expect("text");
    JobSpec::from_json(&text).expect("the workflow reads the translated job")
}

/// **A Hartree–Fock deck is the job written by hand**, the translator's own
/// result to the last member, and a job the planner accepts.
#[test]
fn a_gaussian_deck_becomes_a_job_the_engine_plans() {
    let deck = gaussian("%nprocshared=4\n%mem=2GB\n# HF/STO-3G");
    let document = ok(&json!({
        "verb": "convert", "from": "gaussian_input", "to": "jobspec", "text": deck,
    }));
    let data = &document["data"];
    assert_eq!(data["to"], "jobspec");
    assert!(data["job"].is_null(), "the foreign job is the other target");

    // The library called directly.
    let ctx = Ctx::new();
    let foreign = gaussian_input::run(&ctx, &deck).expect("deck");
    let direct = translate::run(&ctx, &foreign).expect("translation");
    assert_eq!(
        data["jobspec"],
        serde_json::to_value(direct.job.as_ref().expect("a job")).expect("JSON")
    );
    // Written by hand: every key the document has, and no other.
    assert_eq!(
        data["jobspec"],
        json!({
            "schema": "job/0.1",
            "mol": {"geom": direct.job.as_ref().expect("job").mol.geom,
                    "charge": 0, "mult": 1, "format": "xyz"},
            "task": {"prop": "energy"},
            "method": {"method": "HF", "basis": "STO-3G"},
            "rng_seed": 0,
        })
    );
    // The five lists, each as the translator wrote it.
    let report = &data["translation"];
    assert!(has(&report["mapped"], "hf", "method.method = \"HF\""));
    assert!(has(
        &report["mapped"],
        "sto-3g",
        "method.basis = \"STO-3G\""
    ));
    assert!(has(&report["ignored"], "%nprocshared=4", "resource"));
    assert!(has(
        &report["differences"],
        "SCF convergence",
        "engine.convergence"
    ));
    assert_eq!(report["defaults"], json!([]));
    assert_eq!(report["blocking"], json!([]));
    for (list, held) in [
        ("mapped", &direct.report.mapped),
        ("ignored", &direct.report.ignored),
        ("defaults", &direct.report.defaults),
        ("differences", &direct.report.differences),
        ("blocking", &direct.report.blocking),
    ] {
        let written = report[list].as_array().expect("list");
        assert_eq!(written.len(), held.len(), "{list}");
        for (doc, entry) in written.iter().zip(held) {
            assert_eq!(doc["keyword"], entry.keyword.as_str());
            assert_eq!(doc["note"], entry.note.as_str());
        }
    }

    // The workflow reads it and plans it.
    let spec = job_of(&document);
    let planned = plan::plan(&spec, 4 * GIB).expect("the planner accepts the job");
    let resolved = qemicore::workflow::resolve(&spec).expect("the job resolves");
    assert_eq!(
        planned.run_id,
        resolved.spec.content_hash().expect("hash").short(),
        "the plan is of the job the deck became"
    );
}

/// **A correlated deck carries its program's frozen core**, and a functional
/// that is the same functional carries over: ORCA's `B3LYP` uses VWN5, as
/// the native one does. Both are planned.
#[test]
fn an_mp2_deck_and_an_orca_functional_translate_and_plan() {
    let mp2 = ok(&json!({
        "verb": "convert", "from": "gaussian_input", "to": "jobspec",
        "text": gaussian("# MP2/STO-3G"),
    }));
    assert_eq!(mp2["data"]["jobspec"]["method"]["method"], "MP2");
    assert!(
        !mp2["data"]["translation"]["defaults"]
            .as_array()
            .expect("defaults")
            .is_empty(),
        "the frozen core is the program's default, written into the job"
    );
    plan::plan(&job_of(&mp2), 4 * GIB).expect("the planner accepts the MP2 job");

    let deck = orca("! B3LYP cc-pVDZ NORI NOCOSX");
    let ks = ok(&json!({"verb": "convert", "from": "orca_input", "to": "jobspec", "text": deck}));
    assert_eq!(
        ks["data"]["jobspec"]["method"]["functional"], "B3LYP",
        "{}",
        ks["data"]["jobspec"]["method"]
    );
    let ctx = Ctx::new();
    let direct = translate::run(&ctx, &orca_input::run(&ctx, &deck).expect("deck"))
        .expect("translation")
        .into_job()
        .expect("a job");
    assert_eq!(job_of(&ks), direct);
    assert!(has(
        &ks["data"]["translation"]["differences"],
        "integration grid",
        "DEFGRID2"
    ));
    plan::plan(&job_of(&ks), 4 * GIB).expect("the planner accepts the Kohn-Sham job");
}

/// **Gaussian's `B3LYP` is not the native one**, and nothing the request
/// says makes it so: the refusal is the translator's, the report is kept,
/// and there is no job.
#[test]
fn a_blocking_keyword_fails_the_translation_whatever_is_accepted() {
    let deck = gaussian("# B3LYP/6-31G(d)");
    let direct = {
        let ctx = Ctx::new();
        translate::run(&ctx, &gaussian_input::run(&ctx, &deck).expect("deck"))
            .expect("translation")
            .into_job()
            .expect_err("blocked")
    };
    for accept in [false, true] {
        let document = run(&json!({
            "verb": "convert", "from": "gaussian_input", "to": "jobspec", "text": deck,
            "accept_unmapped": accept,
        }));
        assert_eq!(document["status"], "fail", "accept_unmapped = {accept}");
        assert_eq!(document["error_code"], "UNSUPPORTED");
        assert_eq!(
            document["error"],
            serde_json::to_value(&direct).expect("JSON"),
            "the refusal is the translator's, verbatim"
        );
        let message = document["error"].to_string();
        assert!(
            message.contains("VWN functional III") && message.contains("VWN5"),
            "{message}"
        );
        let data = &document["data"];
        assert!(
            data.get("jobspec").is_none(),
            "no job while anything blocks"
        );
        assert!(
            has(
                &data["translation"]["blocking"],
                "b3lyp",
                "VWN functional III"
            ),
            "{}",
            data["translation"]["blocking"]
        );
    }

    // A deck with keywords its reader left unmapped: accepted as a foreign
    // job, and still blocked as a native one.
    let fixture = include_str!("../../crates/qemicore-interop/tests/fixtures/water_b3lyp.gjf");
    let foreign = run(&json!({
        "verb": "convert", "from": "gaussian_input", "text": fixture, "accept_unmapped": true,
    }));
    assert_eq!(foreign["status"], "ok", "{}", foreign["error"]);
    assert_eq!(
        foreign["identity"]["task"]["to"], "foreign_job",
        "the default target"
    );
    assert!(
        !foreign["data"]["job"]["unmapped"]
            .as_array()
            .expect("unmapped")
            .is_empty()
    );
    let native = run(&json!({
        "verb": "convert", "from": "gaussian_input", "to": "jobspec", "text": fixture,
        "accept_unmapped": true,
    }));
    assert_eq!(native["status"], "fail");
    let message = native["error"].to_string();
    for needle in [
        "VWN functional III",
        "one task",
        "EmpiricalDispersion=GD3BJ",
    ] {
        assert!(message.contains(needle), "{needle:?} not in {message}");
    }
    assert!(native["data"].get("jobspec").is_none());

    // A job is written from a deck and from nothing else.
    let message = refused(&json!({
        "verb": "convert", "from": "gaussian_log", "to": "jobspec", "text": "x",
    }));
    assert!(
        message.contains("gaussian_log converts to: log_record"),
        "{message}"
    );
    let message = refused(&json!({"verb": "convert", "from": "jobspec", "text": "{}"}));
    assert!(
        message.contains("jobspec is written, never read"),
        "{message}"
    );
}

fn record(from: &str, text: &str) -> Value {
    let document = ok(&json!({"verb": "convert", "from": from, "text": text}));
    assert_eq!(document["identity"]["task"]["to"], "record");
    assert_eq!(document["data"]["record"]["file"], from);
    document["data"]["record"].clone()
}

fn bits(value: &Value) -> u64 {
    value
        .as_f64()
        .unwrap_or_else(|| panic!("not a number: {value}"))
        .to_bits()
}

/// **A plane-wave file comes back as its reader holds it.**
#[test]
fn vasp_and_quantum_espresso_files_are_read_into_their_readers_records() {
    let ctx = Ctx::new();

    let text =
        include_str!("../../crates/qemicore-interop/tests/fixtures/materials/vasprun_si2.xml");
    let held = vasprun::run(&ctx, text).expect("vasprun");
    let written = record("vasprun", text);
    assert_eq!(
        written["atoms"].as_array().expect("atoms").len(),
        held.atoms.len()
    );
    assert_eq!(written["ionic_steps"], held.ionic_steps);
    assert_eq!(
        written["final_structure"]["lattice_angstrom"],
        json!(held.final_structure.lattice_angstrom)
    );
    let step = held.final_step.as_ref().expect("a final step");
    for (doc, energy) in written["final_step"]["energies_ev"]
        .as_array()
        .expect("energies")
        .iter()
        .zip(&step.energies_ev)
    {
        assert_eq!(doc["name"], energy.name.as_str());
        assert_eq!(bits(&doc["value_ev"]), energy.value_ev.to_bits());
    }
    let eigenvalues = step.eigenvalues.as_ref().expect("eigenvalues");
    assert_eq!(
        written["final_step"]["eigenvalues"]["energies_ev"],
        json!(eigenvalues.energies_ev)
    );
    assert_eq!(
        written["parameters"]["nelect"],
        json!(held.parameters.nelect)
    );

    let text =
        include_str!("../../crates/qemicore-interop/tests/fixtures/materials/outcar_two_steps.txt");
    let held = outcar::run(&ctx, text).expect("outcar");
    let written = record("outcar", text);
    assert_eq!(written["ionic_steps"], 2);
    assert_eq!(written["ionic_steps"], held.ionic_steps);
    let energies = held.energies.expect("energies");
    assert_eq!(
        bits(&written["energies"]["free_energy_toten_ev"]),
        energies.free_energy_toten_ev.to_bits()
    );
    assert_eq!(
        written["forces"]["total_force_ev_per_angstrom"],
        json!(
            held.forces
                .as_ref()
                .expect("forces")
                .total_force_ev_per_angstrom
        )
    );
    assert_eq!(
        written["stress"]["in_kb"],
        json!(held.stress.expect("stress").in_kb)
    );
    assert_eq!(written["flags"], json!(held.flags));

    // The fixture written to hold exactly eight electrons.
    let text = include_str!(
        "../../crates/qemicore-interop/tests/fixtures/materials/chgcar_eight_electrons.vasp"
    );
    let held = chgcar::run(&ctx, text).expect("chgcar");
    let written = record("chgcar", text);
    assert_eq!(bits(&written["electrons"]), 8.0_f64.to_bits());
    assert_eq!(written["scaling"], json!({"kind": "uniform", "value": 2.0}));
    assert_eq!(written["coordinate_mode"], "cartesian");
    assert_eq!(written["species"], json!(["Ne"]));
    assert_eq!(written["grid"], json!(held.grid));
    assert_eq!(
        written["density_times_volume"],
        json!(held.density_times_volume)
    );
    assert_eq!(
        bits(&written["cell_volume_angstrom3"]),
        held.cell_volume_angstrom3().to_bits()
    );

    let text = include_str!("../../crates/qemicore-interop/tests/fixtures/materials/qe_si2.xml");
    let held = qe_xml::run(&ctx, text).expect("qe");
    let written = record("qe_xml", text);
    assert_eq!(
        bits(&written["total_energy_hartree"]),
        held.total_energy_hartree.to_bits()
    );
    assert_eq!(written["cell_bohr"], json!(held.cell_bohr));
    assert_eq!(
        written["atoms"].as_array().expect("atoms").len(),
        held.atoms.len()
    );
    let kpoints = written["bands"]["kpoints"].as_array().expect("k-points");
    assert_eq!(kpoints.len(), held.bands.kpoints.len());
    assert_eq!(
        kpoints[0]["eigenvalues_hartree"],
        json!(held.bands.kpoints[0].eigenvalues_hartree)
    );
    assert_eq!(written["scf_converged"], json!(held.scf_converged));

    // A file that is not what its format says is the reader's refusal.
    let document = run(&json!({"verb": "convert", "from": "vasprun", "text": "not xml"}));
    assert_eq!(document["status"], "fail");
    assert_eq!(
        document["error"],
        serde_json::to_value(vasprun::run(&ctx, "not xml").expect_err("refused")).expect("JSON")
    );
    let message = refused(&json!({
        "verb": "convert", "from": "outcar", "to": "log_record", "text": "x",
    }));
    assert!(message.contains("outcar converts to: record"), "{message}");
}

/// **The five Wannier90 files**, each as its reader holds it.
#[test]
fn wannier90_files_are_read_into_their_readers_records() {
    let ctx = Ctx::new();
    let text = include_str!("../../crates/qemicore-interop/tests/fixtures/wannier90/chain.win");
    let held = win::run(&ctx, text).expect("win");
    let written = record("wannier90_win", text);
    assert_eq!(written["num_wann"], 2);
    assert_eq!(written["mp_grid"], json!([2, 1, 1]));
    assert_eq!(written["unit_cell"]["unit"], "bohr");
    assert_eq!(
        written["unit_cell"]["vectors"],
        json!([[4.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]])
    );
    assert_eq!(
        written["atoms"]["coordinates"],
        json!({"kind": "fractional"})
    );
    assert_eq!(written["atoms"]["sites"][1]["symbol"], "He");
    assert_eq!(written["kpoints"], json!(held.kpoints));
    assert_eq!(
        written["unread"].as_array().expect("unread").len(),
        held.unread.len()
    );

    let text = include_str!("../../crates/qemicore-interop/tests/fixtures/wannier90/chain.eig");
    let held = eig::run(&ctx, text).expect("eig");
    let written = record("wannier90_eig", text);
    assert_eq!(written["num_kpts"], held.num_kpts());
    assert_eq!(written["energies_ev"], json!(held.energies_ev));

    let text = include_str!("../../crates/qemicore-interop/tests/fixtures/wannier90/chain.mmn");
    let held = mmn::run(&ctx, text).expect("mmn");
    let written = record("wannier90_mmn", text);
    assert_eq!(written["nntot"], held.nntot);
    let blocks = written["blocks"].as_array().expect("blocks");
    assert_eq!(blocks.len(), held.blocks.len());
    for (doc, block) in blocks.iter().zip(&held.blocks) {
        assert_eq!(doc["k"], block.k);
        assert_eq!(doc["neighbour"], block.neighbour);
        assert_eq!(doc["g"], json!(block.g));
        assert_eq!(doc["overlap"], json!(block.overlap));
    }

    let text = include_str!("../../crates/qemicore-interop/tests/fixtures/wannier90/chain.amn");
    let held = amn::run(&ctx, text).expect("amn");
    let written = record("wannier90_amn", text);
    assert_eq!(written["num_wann"], held.num_wann);
    assert_eq!(written["projections"], json!(held.projections));

    // The hand-typed `_hr.dat`: H_21(-1,0,0) = 0.125 - 0.5i eV, written on
    // its second matrix line with the first index fastest.
    let text = include_str!("../../crates/qemicore-interop/tests/fixtures/wannier90/chain_hr.dat");
    let written = record("wannier90_hr", text);
    assert_eq!(written["num_wann"], 2);
    assert_eq!(written["vectors"][0], json!([-1, 0, 0]));
    assert_eq!(written["degeneracy"], json!([2, 1, 2]));
    assert_eq!(written["hoppings_ev"][0][2], json!([0.125, -0.5]));
    assert_eq!(written["hoppings_ev"][0][1], json!([0.0625, 0.0]));
    assert_eq!(written["hoppings_ev"][1][3], json!([1.5, 0.0]));
}

/// A two-orbital chain written by hand: `H(0)` Hermitian, `H(±1)` each
/// other's adjoint, every element a round number of electronvolts.
fn chain() -> TightBinding {
    let ev = |re: f64, im: f64| [re * HARTREE_PER_EV, im * HARTREE_PER_EV];
    TightBinding {
        schema: SCHEMA.into(),
        lattice: [[4.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]],
        mesh: [2, 1, 1],
        wannier: 2,
        vectors: vec![[0, 0, 0], [1, 0, 0], [-1, 0, 0]],
        degeneracy: vec![1, 2, 2],
        hoppings: vec![
            vec![ev(-1.0, 0.0), ev(0.25, -0.5), ev(0.25, 0.5), ev(1.5, 0.0)],
            vec![
                ev(-0.25, 0.0),
                ev(0.0625, 0.0),
                ev(0.125, 0.5),
                ev(0.375, 0.0),
            ],
            vec![
                ev(-0.25, 0.0),
                ev(0.125, -0.5),
                ev(0.0625, 0.0),
                ev(0.375, 0.0),
            ],
        ],
        centres: vec![[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
        spreads: vec![1.0, 1.5],
        // Not read by the conversion; any well-formed list will do.
        decay: vec![Shell {
            distance: 0.0,
            largest: 1.5 * HARTREE_PER_EV,
        }],
        hermiticity: 0.0,
    }
}

/// **A downfolded model is written as `_hr.dat` and read back.** The text
/// is in electronvolts with the first index fastest, which is checked on a
/// line of the text itself, and the record of the text is the model.
#[test]
fn a_tight_binding_model_round_trips_through_hr_dat() {
    let model = chain();
    let json = model
        .to_json()
        .expect("the model as a downfold job writes it");
    let document = ok(&json!({"verb": "convert", "from": "tight_binding", "text": json}));
    assert_eq!(document["identity"]["task"]["to"], "wannier90_hr");
    let text = document["data"]["text"].as_str().expect("the _hr.dat text");

    // The layout, read here and not by the reader: a comment, the two
    // counts, the degeneracies, then `R1 R2 R3 m n Re Im`.
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines[1].trim(), "2");
    assert_eq!(lines[2].trim(), "3");
    assert_eq!(
        lines[3].split_whitespace().collect::<Vec<_>>(),
        ["1", "2", "2"]
    );
    let fields = |line: &str| -> Vec<f64> {
        line.split_whitespace()
            .map(|field| field.parse().expect("a number"))
            .collect()
    };
    // H_21(0) = 0.25 + 0.5i eV is the second element: m = 2, n = 1.
    let second = fields(lines[5]);
    assert_eq!(&second[..5], [0.0, 0.0, 0.0, 2.0, 1.0]);
    assert!((second[5] - 0.25).abs() < 1e-14 && (second[6] - 0.5).abs() < 1e-14);
    // H_12(0) = 0.25 - 0.5i eV is the third: m = 1, n = 2.
    let third = fields(lines[6]);
    assert_eq!(&third[..5], [0.0, 0.0, 0.0, 1.0, 2.0]);
    assert!((third[5] - 0.25).abs() < 1e-14 && (third[6] + 0.5).abs() < 1e-14);
    assert_eq!(lines.len(), 4 + 3 * 4);

    // The writer called directly gives the same matrices.
    let ctx = Ctx::new();
    let read = hr::run(&ctx, text).expect("the reader takes the text");
    assert_eq!(read.vectors, model.vectors);
    assert_eq!(read.degeneracy, model.degeneracy);

    // And back through the verb: the record is the model, in electronvolts.
    let written = record("wannier90_hr", text);
    assert_eq!(written["num_wann"], 2);
    assert_eq!(written["vectors"], json!(model.vectors));
    assert_eq!(written["degeneracy"], json!(model.degeneracy));
    for (r, matrix) in model.hoppings.iter().enumerate() {
        for (at, element) in matrix.iter().enumerate() {
            for part in 0..2 {
                let found = written["hoppings_ev"][r][at][part]
                    .as_f64()
                    .expect("number");
                let expected = element[part] / HARTREE_PER_EV;
                assert!(
                    (found - expected).abs() <= 1e-14,
                    "R {r}, element {at}: {found} against {expected}"
                );
            }
        }
    }
    // The same request, the same bytes: no run id and no time in the text.
    let again = ok(&json!({"verb": "convert", "from": "tight_binding", "text": json}));
    assert_eq!(again, document);

    // What is not a model is refused in the model reader's words.
    let broken = run(&json!({
        "verb": "convert", "from": "tight_binding",
        "text": json.replace("tight-binding/1", "tight-binding/0"),
    }));
    assert_eq!(broken["status"], "fail");
    assert!(
        broken["error"].to_string().contains("wrong schema"),
        "{}",
        broken["error"]
    );
}

const BELL: &str = "OPENQASM 3.0;\ninclude \"stdgates.inc\";\nqubit[2] q;\nbit[2] c;\nh q[0];\n\
                    cx q[0], q[1];\nc[0] = measure q[0];\nc[1] = measure q[1];\n";

/// **The QIR version is the writer's**, on every verb that writes QIR.
#[test]
fn the_qir_version_of_an_export_is_chosen_by_the_request() {
    let ctx = Ctx::new();
    let circuit = qasm3::run(&ctx, BELL).expect("circuit");
    let v1 = qir_llvm::export_version(&circuit, qir_llvm::Version::V1).expect("QIR 1");
    let v2 = qir_llvm::export_version(&circuit, qir_llvm::Version::V2).expect("QIR 2");
    assert_ne!(v1, v2);
    assert!(v1.contains("!\"qir_major_version\", i32 1") && v1.contains("%Qubit*"));
    assert!(v2.contains("!\"qir_major_version\", i32 2") && !v2.contains("%Qubit*"));

    let convert = |version: Option<u8>| {
        let mut task = json!({"verb": "convert", "from": "qasm3", "to": "qir", "text": BELL});
        if let Some(version) = version {
            task["qir_version"] = version.into();
        }
        ok(&task)
    };
    let default = convert(None);
    assert_eq!(
        default["identity"]["task"]["qir_version"], 1,
        "the default is written in"
    );
    assert_eq!(default["data"]["text"], v1.as_str());
    assert_eq!(
        convert(Some(1)),
        default,
        "the default spelled out is the same request"
    );
    let second = convert(Some(2));
    assert_eq!(second["data"]["text"], v2.as_str());
    assert_ne!(second["content_hash"], default["content_hash"]);
    // Either spelling reads back to the circuit it was written from.
    for text in [&v1, &v2] {
        let back = ok(&json!({"verb": "convert", "from": "qir", "text": text}));
        assert_eq!(back["data"]["text"], qasm3::export(&circuit).as_str());
        assert!(back["identity"]["task"].get("qir_version").is_none());
    }

    // The compile and prepare verbs write the same two spellings.
    let h2 = include_str!("../../crates/qemicore-interop/tests/fixtures/h2_sto3g.fcidump");
    let compile = |version: u8| {
        ok(&json!({
            "verb": "compile",
            "hamiltonian": {"format": "fcidump", "text": h2},
            "construction": {"kind": "trotter", "time": 0.5},
            "export": ["qasm3", "qir"],
            "qir_version": version,
        }))
    };
    let (first, second) = (compile(1), compile(2));
    for (document, major) in [(&first, 1), (&second, 2)] {
        let exports = &document["data"]["exports"];
        let text = exports["qir"].as_str().expect("QIR");
        assert!(
            text.contains(&format!("!\"qir_major_version\", i32 {major}")),
            "{text}"
        );
        assert_eq!(text.contains("%Qubit*"), major == 1);
        // Read back by the convert verb, it is the circuit the same compile
        // wrote as OpenQASM.
        let back = ok(&json!({"verb": "convert", "from": "qir", "text": text}));
        assert_eq!(back["data"]["text"], exports["qasm3"]);
    }
    assert_eq!(
        first["data"]["exports"]["qasm3"],
        second["data"]["exports"]["qasm3"]
    );
    assert_ne!(first["content_hash"], second["content_hash"]);

    let prepared = ok(&json!({
        "verb": "prepare",
        "hamiltonian": {"format": "fcidump", "text": h2},
        "state": {"kind": "hf"},
        "circuit": true,
        "export": ["qir"],
        "qir_version": 2,
    }));
    let text = prepared["data"]["circuit"]["exports"]["qir"]
        .as_str()
        .expect("QIR");
    assert!(text.contains("!\"qir_major_version\", i32 2"), "{text}");

    // A version that is not written, and a version with nothing to write.
    for (task, needle) in [
        (
            json!({"verb": "convert", "from": "qasm3", "to": "qir", "text": BELL,
                   "qir_version": 3}),
            "QIR version 3 is not written",
        ),
        (
            json!({"verb": "convert", "from": "qir", "to": "qasm3", "text": v1,
                   "qir_version": 2}),
            "the request asks for none",
        ),
        (
            json!({"verb": "compile",
                   "hamiltonian": {"format": "fcidump", "text": h2},
                   "construction": {"kind": "trotter", "time": 0.5},
                   "export": ["qasm3"], "qir_version": 2}),
            "the request asks for none",
        ),
        (
            json!({"verb": "prepare",
                   "hamiltonian": {"format": "fcidump", "text": h2},
                   "state": {"kind": "hf"}, "qir_version": 1}),
            "the request asks for none",
        ),
    ] {
        let message = refused(&task);
        assert!(message.contains(needle), "{needle:?} not in {message}");
    }
}

/// **The capability document lists every conversion** with its default.
#[test]
fn the_capability_document_lists_the_new_conversions() {
    let capabilities = quantum::capabilities();
    let conversions = capabilities["convert"]["conversions"]
        .as_array()
        .expect("list");
    let of = |from: &str| {
        conversions
            .iter()
            .find(|entry| entry["from"] == from)
            .unwrap_or_else(|| panic!("no conversion from {from}"))
            .clone()
    };
    assert_eq!(
        of("gaussian_input")["to"],
        json!(["foreign_job", "jobspec"])
    );
    assert_eq!(of("gaussian_input")["default"], "foreign_job");
    assert_eq!(of("tight_binding")["to"], json!(["wannier90_hr"]));
    for from in [
        "vasprun",
        "outcar",
        "chgcar",
        "qe_xml",
        "wannier90_win",
        "wannier90_eig",
        "wannier90_mmn",
        "wannier90_amn",
        "wannier90_hr",
    ] {
        assert_eq!(of(from)["to"], json!(["record"]), "{from}");
    }
    assert_eq!(
        of("fcidump")["default"],
        Value::Null,
        "two targets and no default"
    );
    assert_eq!(capabilities["convert"]["qir"]["default_version"], 1);
    assert_eq!(
        capabilities["convert"]["decks"]["jobspec"]["accept_unmapped"],
        "does not accept a blocking keyword"
    );
}
