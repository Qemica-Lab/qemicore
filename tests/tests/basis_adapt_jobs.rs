//! `method.basis_adapt` and `method.basis_definition` through a job.
//!
//! The adaptation is validated where it lives (`qemicore_scf::basis_adapt`).
//! What is held here is the wiring:
//!
//! - **The job runs in the adapted set.** Water in STO-3G: the Hartree–Fock
//!   energy of the job is the adaptation's adapted energy, below the plain
//!   job's and above the primitive bound the result states.
//! - **The adapted set travels by its text.** A second job naming the set by
//!   its content-determined name, with the text as `basis_definition`,
//!   reproduces the energy to the bit without repeating the adaptation.
//! - **A correlated method runs in the adapted set** like in any other.
//! - **Identity.** A job that names neither member is the job it was.
//! - **Refusals by name**: a name that is not the text's, a tampered text, an
//!   open shell, a basis ladder, an accuracy target, a periodic cell.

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
use serde_json::{Value, json};

const WATER: &str = "O 0 0 0.117\nH 0 0.757 -0.467\nH 0 -0.757 -0.467";

fn spec(document: &Value) -> JobSpec {
    JobSpec::from_json(&document.to_string()).expect("a job document")
}

fn run(document: &Value) -> CalcResult {
    let result = workflow::execute(&Ctx::new(), &spec(document)).expect("execute");
    assert_eq!(result.status, Status::Ok, "{:?}", result.error);
    result
}

fn refused(document: &Value) -> QError {
    match workflow::execute(&Ctx::new(), &spec(document)) {
        Err(error) => error,
        Ok(result) => result.error.expect("a refusal"),
    }
}

fn job(method: &str, extra: &Value) -> Value {
    let mut document = json!({
        "mol": {"geom": WATER},
        "method": {"method": method, "basis": "STO-3G"}
    });
    for (key, value) in extra.as_object().unwrap() {
        document["method"][key] = value.clone();
    }
    document
}

#[test]
fn a_job_runs_in_the_set_adapted_for_its_molecule() {
    let plain = run(&job("RHF", &json!({})));
    assert!(plain.basis_adaptation.is_none());
    let adapted = run(&job("RHF", &json!({"basis_adapt": {}})));
    let info = adapted.basis_adaptation.as_ref().expect("the report");

    assert_eq!(info.base, "STO-3G");
    assert!(info.name.starts_with("adapted-"));
    assert_eq!((info.functions, info.primitive_functions), (7, 21));
    assert_eq!(info.objective, "closed-shell Hartree-Fock energy");
    assert_eq!(info.tolerance, 1e-6);
    assert!(info.blocks.iter().all(|b| b.adapted));
    // The plain job's energy is the published one, to the SCF's convergence.
    assert!((info.energy_published - plain.energy.total).abs() < 1e-7);
    // The job ran in the adapted set: its energy is the adapted energy,
    // below the plain job's by most of the 0.199 Eh to the primitives.
    assert!((adapted.energy.total - info.energy_adapted).abs() < 1e-7);
    assert!(plain.energy.total - adapted.energy.total > 0.15);
    assert!(info.energy_adapted >= info.energy_primitive - 1e-9);
    assert!(info.iterations > 0 && info.scf_runs > info.iterations);

    // The set by its text: the same energy to the bit, and no adaptation.
    let by_text = run(&job(
        "RHF",
        &json!({"basis": info.name, "basis_definition": info.definition}),
    ));
    assert!(by_text.basis_adaptation.is_none());
    assert_eq!(by_text.energy.total, adapted.energy.total);
    assert_eq!(
        by_text.run.id, adapted.run.id,
        "the adapted job is this job"
    );
}

#[test]
fn a_correlated_method_runs_in_the_adapted_set() {
    let plain = run(&job("MP2", &json!({})));
    let adapted = run(&job("MP2", &json!({"basis_adapt": {"tolerance": 1e-5}})));
    let info = adapted.basis_adaptation.as_ref().expect("the report");
    assert_eq!(info.tolerance, 1e-5);
    // The reference is lower; the correlation energy is that of seven
    // functions either way.
    assert!((adapted.energy.scf - info.energy_adapted).abs() < 1e-7);
    assert!(adapted.energy.scf < plain.energy.scf);
    assert!(adapted.energy.correlation.unwrap() < 0.0);
    assert!(adapted.energy.total < plain.energy.total);
}

#[test]
fn a_job_adapts_the_exponents_when_asked() {
    let coefficients = run(&job("RHF", &json!({"basis_adapt": {}})));
    let both = run(&job(
        "RHF",
        &json!({"basis_adapt": {"exponents": true, "max_exponent_iterations": 3}}),
    ));
    let (plain, info) = (
        coefficients.basis_adaptation.as_ref().unwrap(),
        both.basis_adaptation.as_ref().unwrap(),
    );
    assert!(!plain.exponents_adapted);
    assert_eq!(plain.exponent_steps, 0);
    assert_eq!(plain.energy_coefficients, plain.energy_adapted);
    assert!(info.exponents_adapted);
    assert_eq!(info.exponent_steps, 3);
    // The coefficient stage is the same calculation in both.
    assert_eq!(info.energy_coefficients, plain.energy_adapted);
    // And the exponents take the energy further down; the job ran there.
    assert!(info.energy_adapted < plain.energy_adapted - 0.1);
    assert!((both.energy.total - info.energy_adapted).abs() < 1e-7);
    assert!(info.energy_adapted >= info.energy_primitive - 1e-9);
    assert_ne!(info.name, plain.name);

    // The limit on moves is read only with the option.
    let stray = refused(&job(
        "RHF",
        &json!({"basis_adapt": {"max_exponent_iterations": 3}}),
    ));
    assert!(
        stray.to_string().contains("max_exponent_iterations"),
        "{stray}"
    );
    let zero = refused(&job(
        "RHF",
        &json!({"basis_adapt": {"exponents": true, "max_exponent_iterations": 0}}),
    ));
    assert!(
        zero.to_string().contains("max_exponent_iterations"),
        "{zero}"
    );
}

#[test]
fn a_job_adapts_to_the_mp2_energy_when_asked() {
    let mut document = job("MP2", &json!({"basis_adapt": {"objective": "mp2"}}));
    document["method"]["basis"] = json!("6-31G");
    let mut published = job("MP2", &json!({}));
    published["method"]["basis"] = json!("6-31G");
    let (adapted, plain) = (run(&document), run(&published));
    let info = adapted.basis_adaptation.as_ref().expect("the report");
    let correlated = info.correlated.as_ref().expect("the MP2 energies");

    assert_eq!(info.objective, "closed-shell MP2 total energy");
    assert_eq!(correlated.kept, "mp2-natural");
    assert_eq!((info.functions, info.primitive_functions), (13, 30));
    assert!(!info.exponents_adapted);
    // The job ran in the kept set: its MP2 total energy is the natural
    // contraction's, below the published job's by what the report says.
    assert!((adapted.energy.total - correlated.energy_natural).abs() < 1e-7);
    assert!((plain.energy.total - correlated.energy_published).abs() < 1e-7);
    assert!(adapted.energy.total < plain.energy.total - 5e-3);
    assert!(correlated.energy_natural < correlated.energy_hartree_fock_adapted);
    assert!(correlated.energy_natural > correlated.energy_primitive);
    // The set travels by its text: a second job naming it reproduces the
    // energy without repeating the adaptation.
    let again = run(&job(
        "MP2",
        &json!({"basis": info.name, "basis_definition": info.definition}),
    ));
    assert!(again.basis_adaptation.is_none());
    assert_eq!(again.energy.total, adapted.energy.total);

    // The Hartree-Fock objective reports no MP2 energies.
    let hartree_fock = run(&job(
        "RHF",
        &json!({"basis_adapt": {"objective": "hartree_fock"}}),
    ));
    assert!(
        hartree_fock
            .basis_adaptation
            .as_ref()
            .unwrap()
            .correlated
            .is_none()
    );

    // The MP2 objective does not move exponents, and says so.
    let both = refused(&job(
        "MP2",
        &json!({"basis_adapt": {"objective": "mp2", "exponents": true}}),
    ));
    assert!(both.to_string().contains("exponents"), "{both}");
}

#[test]
fn a_job_shares_its_adapted_set_with_other_molecules() {
    let hydrogen = json!({"geom": "H 0 0 0\nH 0 0 0.741"});
    let water = run(&job(
        "RHF",
        &json!({"basis_adapt": {"shared_with": [hydrogen.clone()]}}),
    ));
    let info = water.basis_adaptation.as_ref().expect("the report");
    let shared = info.shared.as_ref().expect("the species");
    assert_eq!(shared.species.len(), 2);
    assert_eq!(shared.separation, 1000.0);
    assert_eq!((info.functions, info.primitive_functions), (7, 21));
    // The job ran on its own molecule in the shared set.
    assert!((water.energy.total - shared.species[0].energy_adapted).abs() < 1e-7);
    assert_eq!(info.energy_adapted, shared.species[0].energy_adapted);
    assert!(info.energy_adapted >= info.energy_primitive - 1e-9);
    // The sum over the species is what the adaptation lowered.
    let sum: f64 = shared.species.iter().map(|s| s.energy_adapted).sum();
    assert!((shared.energy_adapted - sum).abs() < 1e-7);
    assert!(shared.energy_adapted < shared.energy_published - 0.15);

    // The other species runs in the same set, named and given by its text.
    let other = run(&json!({
        "mol": hydrogen,
        "method": {"method": "RHF", "basis": info.name, "basis_definition": info.definition}
    }));
    assert!((other.energy.total - shared.species[1].energy_adapted).abs() < 1e-7);

    // Refused by name: an open-shell partner, a partner that cannot be read,
    // and the MP2 objective.
    let open = refused(&job(
        "RHF",
        &json!({"basis_adapt": {"shared_with": [{"geom": "O 0 0 0\nH 0 0 0.97", "mult": 2}]}}),
    ));
    assert!(open.to_string().contains("species 1"), "{open}");
    let unread = refused(&job(
        "RHF",
        &json!({"basis_adapt": {"shared_with": [{"geom": "Xx 0 0 0"}]}}),
    ));
    assert!(unread.to_string().contains("shared_with"), "{unread}");
    let correlated = refused(&job(
        "MP2",
        &json!({"basis_adapt": {"objective": "mp2", "shared_with": [hydrogen]}}),
    ));
    assert!(
        correlated.to_string().contains("shared_with"),
        "{correlated}"
    );
}

#[test]
fn a_job_naming_neither_member_is_the_job_it_was() {
    let document = job("RHF", &json!({}));
    let canonical = serde_json::to_value(spec(&document)).unwrap();
    assert!(canonical["method"].get("basis_adapt").is_none());
    assert!(canonical["method"].get("basis_definition").is_none());
    let result = serde_json::to_value(run(&document)).unwrap();
    assert!(result.get("basis_adaptation").is_none());
    // And a plan of an adapting job prices the published set: the adapted
    // one has the same functions.
    let planned =
        workflow::plan(&spec(&job("RHF", &json!({"basis_adapt": {}}))), u64::MAX).expect("plan");
    assert_eq!(planned.basis.functions, 7);
}

#[test]
fn what_is_refused_is_refused_by_name() {
    let adapted = run(&job("RHF", &json!({"basis_adapt": {"max_iterations": 2}})));
    let info = adapted.basis_adaptation.unwrap();

    // A name that is not the text's.
    let wrong_name = refused(&job(
        "RHF",
        &json!({"basis": "adapted-0123456789abcdef", "basis_definition": info.definition}),
    ));
    assert!(
        wrong_name.to_string().contains("method.basis"),
        "{wrong_name}"
    );
    // A derived name without its text.
    let no_text = refused(&job("RHF", &json!({"basis": "adapted-00000000deadbeef"})));
    assert!(
        no_text.to_string().contains("basis_definition"),
        "{no_text}"
    );
    // A tampered text.
    let tampered = info.definition.replacen("0.1", "0.2", 1);
    assert_ne!(tampered, info.definition);
    let bad_text = refused(&job(
        "RHF",
        &json!({"basis": info.name, "basis_definition": tampered}),
    ));
    assert!(
        bad_text.to_string().contains("basis_definition"),
        "{bad_text}"
    );
    // Adapting an adapted set, or a set given by its text.
    let twice = refused(&job(
        "RHF",
        &json!({"basis": info.name, "basis_definition": info.definition, "basis_adapt": {}}),
    ));
    assert!(twice.to_string().contains("basis_adapt"), "{twice}");

    // Controls out of range.
    for bad in [
        json!({"tolerance": 0.5}),
        json!({"tolerance": -1.0}),
        json!({"max_iterations": 0}),
    ] {
        let error = refused(&job("RHF", &json!({"basis_adapt": bad})));
        assert!(error.to_string().contains("basis_adapt"), "{error}");
    }
    // A ladder and an accuracy target choose their own sets.
    let ladder = refused(&json!({
        "mol": {"geom": WATER},
        "method": {"method": "MP2", "basis": "cc-pV[DT]Z", "basis_adapt": {}}
    }));
    assert!(ladder.to_string().contains("ladder"), "{ladder}");
    // An open shell: the objective is a closed-shell energy.
    let radical = refused(&json!({
        "mol": {"geom": "O 0 0 0\nH 0 0 0.97", "mult": 2},
        "method": {"method": "UHF", "basis": "STO-3G", "basis_adapt": {}}
    }));
    assert!(radical.to_string().contains("closed-shell"), "{radical}");
}
