//! Automatic auxiliary sets through a job: `engine.auxiliary` and
//! `engine.auxiliary_correlation` naming `"auto"` and its pruned presets.
//!
//! The generator is validated where it lives (`qemicore_ints::autoaux`).
//! What is held here is the wiring, and the one measurement the library
//! could not make because it sits below the drivers:
//!
//! - **The real drivers against the dense reference.** Water in cc-pVDZ:
//!   RI-JK RHF and DF-MP2 over the generated set, through the job's own SCF
//!   and MP2, against the same jobs on the exact integrals.
//! - **The record.** The generated basis's name and the per-atom counts are
//!   the generator's own, and the fit's offered count is the set's size.
//! - **Identity.** A job that names a vendored set is the job it was.
//! - **Refusals by name**: an orbital basis without polarization functions,
//!   the unpruned set of a basis with `g` functions (with the pruned
//!   spellings in the hint), and every route the sets were not measured on.

#![allow(
    clippy::float_cmp,
    clippy::too_many_lines,
    reason = "tests compare method output to the bit and keep one scenario per function"
)]

use qemicore::common::QError;
use qemicore::common::ctx::Ctx;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::{CalcResult, Status};
use qemicore::workflow;
use qemicore_basis::BasisSet;
use qemicore_ints::autoaux::{self, Options};
use qemicore_mol::{Atom, Molecule, Point};
use serde_json::{Value, json};

const WATER: &str = "O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587";

fn document(method: &str, basis: &str, engine: &Value) -> Value {
    json!({
        "mol": {"geom": WATER},
        "method": {"method": method, "basis": basis},
        "engine": engine
    })
}

fn spec(document: &Value) -> JobSpec {
    JobSpec::from_json(&document.to_string()).expect("a job document")
}

fn run(document: &Value) -> CalcResult {
    let result = workflow::execute(&Ctx::new(), &spec(document)).expect("execute");
    assert_eq!(result.status, Status::Ok, "{:?}", result.error);
    result
}

fn run_id(document: &Value) -> String {
    workflow::plan(&spec(document), u64::MAX)
        .expect("plan")
        .run_id
}

fn canonical(document: &Value) -> Value {
    serde_json::to_value(workflow::settings::canonical_spec(&spec(document)).expect("canonical"))
        .expect("json")
}

/// The run, the plan and the canonical document refuse `document` in the
/// same words.
fn refused(document: &Value) -> QError {
    let spec = spec(document);
    let ran = match workflow::execute(&Ctx::new(), &spec) {
        Err(error) => error,
        Ok(result) => result.error.expect("the job was refused"),
    };
    let planned = workflow::plan(&spec, u64::MAX).expect_err("the plan refuses it too");
    let canonical = workflow::settings::canonical_spec(&spec).expect_err("no canonical document");
    assert_eq!(ran.to_string(), planned.to_string());
    assert_eq!(ran.to_string(), canonical.to_string());
    ran
}

fn molecule() -> Molecule {
    Molecule::new(
        vec![
            Atom::new("O", Point::angstrom(0.0, 0.0, 0.0)).expect("atom"),
            Atom::new("H", Point::angstrom(0.0, 0.757, 0.587)).expect("atom"),
            Atom::new("H", Point::angstrom(0.0, -0.757, 0.587)).expect("atom"),
        ],
        0,
        1,
    )
    .expect("molecule")
}

fn generated(options: &Options) -> autoaux::Generated {
    let mol = molecule();
    let basis = BasisSet::build("cc-pVDZ", &mol).expect("basis");
    autoaux::generate(&Ctx::new(), &mol, &basis, options).expect("set")
}

/// **RI-JK RHF and DF-MP2 through the real drivers, against the dense
/// reference.** Water in cc-pVDZ with the default generated set in both
/// slots: the Hartree–Fock energy and the MP2 correlation energy are within
/// the bounds below of the same jobs on the exact integrals (the library
/// measured `1.1e-5` and `2.3e-6` Hartree with its own Roothaan loop), and
/// the vendored sets are printed beside them.
#[test]
fn rhf_and_mp2_over_the_generated_set_against_the_dense_reference() {
    let dense_hf = run(&document("RHF", "cc-pVDZ", &json!({"fock": "dense"})));
    let dense_mp2 = run(&document("MP2", "cc-pVDZ", &json!({"fock": "dense"})));
    let auto_hf = run(&document(
        "RHF",
        "cc-pVDZ",
        &json!({"fock": "df", "auxiliary": "auto"}),
    ));
    let auto_mp2 = run(&document(
        "MP2",
        "cc-pVDZ",
        &json!({"fock": "df", "auxiliary": "auto", "auxiliary_correlation": "auto"}),
    ));
    let vendored_hf = run(&document("RHF", "cc-pVDZ", &json!({"fock": "df"})));
    let vendored_mp2 = run(&document("MP2", "cc-pVDZ", &json!({"fock": "df"})));
    let correlation = |r: &CalcResult| r.energy.correlation.expect("MP2 correlation energy");

    let hf = auto_hf.energy.scf - dense_hf.energy.scf;
    let mp2 = correlation(&auto_mp2) - correlation(&dense_mp2);
    println!(
        "water cc-pVDZ, generated set (auto): E_HF - dense = {hf:+.3e} Ha, E_c(MP2) - dense = \
         {mp2:+.3e} Ha; vendored sets (def2-universal-JKFIT, cc-pVDZ-RIFIT): {:+.3e} and {:+.3e}",
        vendored_hf.energy.scf - dense_hf.energy.scf,
        correlation(&vendored_mp2) - correlation(&dense_mp2)
    );
    assert!(hf.abs() < 5e-5, "{hf:e}");
    assert!(mp2.abs() < 1e-5, "{mp2:e}");
    // The MP2 job's reference is the fitted Hartree-Fock job's.
    assert_eq!(auto_mp2.energy.scf.to_bits(), auto_hf.energy.scf.to_bits());

    // The record: the generator's own name and counts.
    let set = generated(&Options::default());
    let fitting = auto_mp2.fitting.as_ref().expect("the fitting block");
    assert_eq!(fitting.auxiliary, "auto");
    assert_eq!(fitting.offered, set.basis.n_functions());
    assert_eq!(fitting.generated.len(), 2);
    for (record, slot) in fitting
        .generated
        .iter()
        .zip(["engine.auxiliary", "engine.auxiliary_correlation"])
    {
        assert_eq!(record.slot, slot);
        assert_eq!(record.requested, "auto");
        assert_eq!(record.name, set.basis.name);
        assert_eq!(record.name, "autoaux(cholesky 1e-7) of cc-pVDZ");
        assert_eq!(record.functions, set.basis.n_functions());
        assert_eq!(record.atoms.len(), 3);
        for (atom, direct) in record.atoms.iter().zip(&set.atoms) {
            assert_eq!(atom.atom, direct.atom);
            assert_eq!(atom.candidates, direct.candidates);
            assert_eq!(atom.primitives, direct.primitives);
            assert_eq!(atom.shells, direct.shells);
        }
        assert_eq!(record.atoms[0].element, "O");
        // Oxygen: d orbital shells, products to g; hydrogen: p, to d.
        assert_eq!(record.atoms[0].shells.len(), 5);
        assert_eq!(record.atoms[1].shells.len(), 3);
    }
    assert_eq!(
        fitting.correlation.as_ref().expect("RI block").auxiliary,
        "auto"
    );
    assert_eq!(auto_hf.fitting.as_ref().expect("block").generated.len(), 1);
    let vendored = vendored_mp2.fitting.as_ref().expect("block");
    assert!(vendored.generated.is_empty());
    assert!(
        !serde_json::to_string(&vendored_mp2)
            .expect("json")
            .contains("\"generated\"")
    );
    println!(
        "water cc-pVDZ: generated {} functions against {} (JKFIT) and {} (RIFIT)",
        set.basis.n_functions(),
        vendored.offered,
        vendored.correlation.as_ref().expect("RI").offered
    );
}

/// **The pruned and contracted presets** are the generator's with the
/// published options: smaller sets, each within `1e-4` Hartree of the dense
/// Hartree–Fock energy on water in cc-pVDZ.
#[test]
fn the_pruned_presets_are_the_published_options() {
    let dense = run(&document("RHF", "cc-pVDZ", &json!({"fock": "dense"})));
    let mut sizes = Vec::new();
    for (name, options) in [
        ("auto-small", Options::small()),
        ("auto-large", Options::large()),
        ("auto-very-large", Options::very_large()),
    ] {
        let result = run(&document(
            "RHF",
            "cc-pVDZ",
            &json!({"fock": "df", "auxiliary": name}),
        ));
        let set = generated(&options);
        let record = &result.fitting.as_ref().expect("block").generated[0];
        let error = result.energy.scf - dense.energy.scf;
        println!(
            "water cc-pVDZ {name}: {} functions, E_HF - dense = {error:+.3e} Ha",
            record.functions
        );
        assert_eq!(record.requested, name);
        assert_eq!(record.name, set.basis.name);
        assert_eq!(record.functions, set.basis.n_functions());
        assert!(error.abs() < 1e-4, "{name}: {error:e}");
        sizes.push(record.functions);
    }
    let unpruned = generated(&Options::default()).basis.n_functions();
    assert!(
        sizes[0] < sizes[1] && sizes[1] <= sizes[2] && sizes[2] < unpruned,
        "{sizes:?}"
    );
}

/// **Identity.** The ids of the fitted jobs recorded before the spellings
/// existed are unchanged; a spelling is written back in lower case and is
/// its own job.
#[test]
fn a_vendored_set_is_the_job_it_was() {
    // Recorded by the CLI built before the spellings existed.
    assert_eq!(
        run_id(&document("RHF", "cc-pVDZ", &json!({"fock": "df"}))),
        "b703320e"
    );
    assert_eq!(
        run_id(&document("MP2", "cc-pVDZ", &json!({"fock": "df"}))),
        "d6596e38"
    );
    let auto = document(
        "MP2",
        "cc-pVDZ",
        &json!({"fock": "df", "auxiliary": "AUTO", "auxiliary_correlation": "Auto-Large"}),
    );
    let written = canonical(&auto);
    assert_eq!(written["engine"]["auxiliary"], "auto");
    assert_eq!(written["engine"]["auxiliary_correlation"], "auto-large");
    assert_eq!(run_id(&written), run_id(&auto));
    let mut seen = vec!["d6596e38".to_owned(), run_id(&auto)];
    for (jk, ri) in [("auto", "auto"), ("auto-small", "auto-large")] {
        let id = run_id(&document(
            "MP2",
            "cc-pVDZ",
            &json!({"fock": "df", "auxiliary": jk, "auxiliary_correlation": ri}),
        ));
        assert!(!seen.contains(&id), "{jk}/{ri} repeats an id");
        seen.push(id);
    }
    // One slot generated, the other vendored.
    let mixed = canonical(&document(
        "MP2",
        "cc-pVDZ",
        &json!({"fock": "df", "auxiliary_correlation": "auto"}),
    ));
    assert_eq!(mixed["engine"]["auxiliary"], "def2-universal-JKFIT");
    assert_eq!(mixed["engine"]["auxiliary_correlation"], "auto");
    let capabilities = workflow::capabilities_document().expect("capabilities");
    assert_eq!(
        capabilities["auto_auxiliary"]["values"],
        json!(["auto", "auto-small", "auto-large", "auto-very-large"])
    );
}

/// **What a generated set does not serve is refused by name.**
#[test]
fn refusals_are_by_name() {
    let auto = json!({"fock": "df", "auxiliary": "auto"});
    // No polarization functions: the measured error does not fall.
    for (basis, atom) in [("6-31G", "atom 1 (O)"), ("STO-3G", "atom 1 (O)")] {
        let error = refused(&document("RHF", basis, &auto));
        assert_eq!(error.code(), "UNSUPPORTED", "{error}");
        let text = error.to_string();
        assert!(text.contains("engine.auxiliary = \"auto\""), "{text}");
        assert!(text.contains("no polarization functions"), "{text}");
        assert!(text.contains(atom) && text.contains(basis), "{text}");
        assert!(text.contains("def2-universal-JKFIT"), "{text}");
    }
    // The correlation slot is held to the same rule, under its own name.
    let error = refused(&document(
        "MP2",
        "6-31G",
        &json!({"fock": "df", "auxiliary_correlation": "auto"}),
    ));
    assert!(
        error
            .to_string()
            .contains("engine.auxiliary_correlation = \"auto\""),
        "{error}"
    );
    // g functions: the unpruned set is the generator's refusal, with the
    // pruned spellings in the hint; a pruned set is admitted.
    let error = refused(&document("RHF", "cc-pVQZ", &auto));
    assert_eq!(error.code(), "UNSUPPORTED", "{error}");
    let text = error.to_string();
    assert!(text.contains("engine.auxiliary = \"auto\""), "{text}");
    assert!(
        text.contains("auto-large") && text.contains("auto-very-large"),
        "{text}"
    );
    workflow::plan(
        &spec(&document(
            "RHF",
            "cc-pVQZ",
            &json!({"fock": "df", "auxiliary": "auto-large"}),
        )),
        u64::MAX,
    )
    .expect("a pruned set of a basis with g functions plans");

    let with = |method: &str, engine: Value, task: Value| {
        let mut document = document(method, "cc-pVDZ", &engine);
        if !task.is_null() {
            document["task"] = task;
        }
        document
    };
    let cases: Vec<(Value, &[&str])> = vec![
        (
            with("RHF", auto.clone(), json!({"prop": "gradient"})),
            &["engine.auxiliary = \"auto\"", "task.prop"],
        ),
        (
            with("CCSD", auto.clone(), Value::Null),
            &["engine.auxiliary = \"auto\"", "method.method"],
        ),
        (
            with(
                "RHF",
                json!({"fock": "df", "auxiliary": "auto", "cholesky_threshold": 1e-6}),
                Value::Null,
            ),
            &["engine.auxiliary = \"auto\"", "engine.cholesky_threshold"],
        ),
    ];
    for (document, needles) in cases {
        let error = refused(&document);
        assert_eq!(error.code(), "UNSUPPORTED", "{document}: {error}");
        let text = error.to_string();
        for needle in needles {
            assert!(text.contains(needle), "{needle}: {text}");
        }
    }
    // Without a fitted build the member is refused as it always was.
    let error = refused(&document("RHF", "cc-pVDZ", &json!({"auxiliary": "auto"})));
    assert!(error.to_string().contains("engine.fock"), "{error}");
}
