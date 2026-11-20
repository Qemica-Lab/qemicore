//! The FCIDUMP of a job's active-space Hamiltonian (`task.fcidump`): the link
//! between a classical job and the quantum verbs, which all read that file.
//!
//! What is held here: the file is the Hamiltonian the job actually used, in
//! the sector the job ran in, with a core-energy record that makes its
//! lowest eigenvalue a *total* energy — so an eigensolve over the file's own
//! determinants, done here with `casci` and again through the quantum
//! `prepare` document, returns the job's energy. The eigensolve reads nothing
//! but the text.
//!
//! - **CASSCF, NEVPT2, CASPT2.** The dump is in the optimised CASSCF
//!   orbitals; its lowest eigenvalue is the CASSCF energy, and the two
//!   perturbation theories write the same file, since they run on that state.
//! - **SCI and resource estimates.** The dump is in the reference's
//!   orbitals; its lowest eigenvalue is the CASCI energy of the space, which
//!   an SCI job at `ε₁ = 0` and a native `casci` both give.
//! - **Everything else** has no active-space Hamiltonian and is refused by
//!   name, in the same words from every entry point.

use qemicore::common::QError;
use qemicore::common::ctx::Ctx;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::{CalcResult, Status};
use qemicore::workflow;
use qemicore::workflow::quantum;
use qemicore_corr::active::ActiveHamiltonian;
use qemicore_corr::casci::{self, Sector};
use qemicore_interop::fcidump::{self, Fcidump};
use serde_json::{Value, json};

const WATER: &str = "O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587";
const H2: &str = "H 0 0 0\nH 0 0 0.74";
const LIH: &str = "Li 0 0 0\nH 0 0 1.5957";

fn job(geom: &str, mult: u32, body: &str) -> JobSpec {
    let json = format!(
        r#"{{"mol":{{"geom":{geom},"mult":{mult}}},{body}}}"#,
        geom = serde_json::to_string(geom).expect("geometry"),
    );
    JobSpec::from_json(&json).expect("job document")
}

/// A water job in STO-3G with a four-in-four window and the export asked for.
fn water(method: &str, extra: &str, task: &str) -> JobSpec {
    job(
        WATER,
        1,
        &format!(
            r#""method":{{"method":"{method}","basis":"STO-3G"{extra}}},"task":{{"fcidump":true,"active_space":{{"electrons":4,"orbitals":4}}{task}}}"#
        ),
    )
}

/// Run a job that asks for the export, and return its result with the file.
fn export(spec: &JobSpec) -> (CalcResult, String) {
    let ctx = Ctx::new();
    let (result, exports) = workflow::execute_with_exports(&ctx, spec).expect("the job runs");
    assert!(result.error.is_none(), "{:?}", result.error);
    assert_ne!(result.status, Status::Fail);
    assert_eq!(ctx.memory().used(), 0, "every reservation was returned");
    assert!(exports.cubes.is_empty() && exports.molden.is_none());
    (result, exports.fcidump.expect("the FCIDUMP"))
}

fn refusal(outcome: qemicore::common::Result<CalcResult>) -> QError {
    match outcome {
        Err(error) => error,
        Ok(result) => result.error.expect("the job was refused"),
    }
}

/// Read a dump and solve its sector exactly: an eigensolve over every
/// determinant of `(N_α, N_β)` in the file's own orbitals. The eigenvalue
/// includes the file's core-energy record and nothing else.
fn lowest(text: &str) -> (Fcidump, f64) {
    let ctx = Ctx::new();
    let dump = fcidump::run(&ctx, text).expect("a readable FCIDUMP");
    let hamiltonian = ActiveHamiltonian {
        one_body: dump.one_body.clone(),
        two_body: dump.two_body.clone(),
        core_energy: dump.core_energy,
    };
    let sector = Sector {
        alpha: dump.alpha(),
        beta: dump.beta(),
    };
    let energy = casci::run(&ctx, &hamiltonian, sector)
        .expect("casci")
        .energy;
    (dump, energy)
}

/// The same eigenvalue through the quantum `prepare` document, as
/// `qemicore prepare --state ci --source casci` computes it.
fn prepared(text: &str) -> f64 {
    let request = json!({
        "schema": quantum::REQUEST_SCHEMA,
        "task": {"verb": "prepare",
                 "hamiltonian": {"format": "fcidump", "text": text},
                 "state": {"kind": "ci", "source": {"kind": "casci"}}}
    })
    .to_string();
    let execution = quantum::execute_json(&Ctx::new(), &request).expect("an identity");
    assert_eq!(execution.exit_code, 0, "{}", execution.document);
    let document: Value = serde_json::from_str(&execution.document).expect("JSON");
    assert_eq!(document["status"], "ok");
    let state = &document["data"]["state"];
    assert_eq!(state["source"]["solver"], "casci");
    state["source"]["energy"].as_f64().expect("energy")
}

/// **A CASSCF job's dump is its active Hamiltonian in the optimised
/// orbitals, and its lowest eigenvalue is the job's energy.** NEVPT2 and
/// CASPT2 on the same space write the same file.
#[test]
fn a_casscf_dump_reproduces_the_casscf_energy_and_the_perturbation_theories_share_it() {
    let (result, text) = export(&water("CASSCF", "", ""));
    let block = result.multireference.as_ref().expect("block");
    let detail = block.casscf.as_ref().expect("casscf");
    let (dump, energy) = lowest(&text);
    println!(
        "water CASSCF(4,4): casci(dump) − E = {:+.3e}, prepare(dump) − E = {:+.3e}",
        energy - result.energy.total,
        prepared(&text) - result.energy.total
    );
    assert_eq!((dump.orbitals, dump.electrons, dump.ms2), (4, 4, 0));
    assert_eq!((dump.alpha(), dump.beta()), (2, 2));
    assert!(dump.orbital_symmetry.is_empty());
    assert_eq!(dump.state_symmetry, 1);
    // The core-energy record is the folded core plus the nuclear repulsion,
    // so the eigenvalue is a total energy.
    assert_eq!(
        dump.core_energy.to_bits(),
        (detail.energy_core + detail.energy_nuclear).to_bits()
    );
    assert!((energy - result.energy.total).abs() < 1e-10);
    assert!((prepared(&text) - result.energy.total).abs() < 1e-10);
    // The active eigenvalue alone is the block's.
    assert!((energy - dump.core_energy - detail.energy_active).abs() < 1e-10);
    assert!(
        text.starts_with(" &FCI NORB=  4,NELEC=  4,MS2=  0,"),
        "{text}"
    );

    // The export is in the identity, as a molden export is, and changes no
    // number.
    let mut plain = water("CASSCF", "", "");
    plain.task.fcidump = false;
    let without = workflow::execute(&Ctx::new(), &plain).expect("runs");
    assert_ne!(without.run.id, result.run.id);
    assert_eq!(
        without.energy.total.to_bits(),
        result.energy.total.to_bits()
    );
    assert_eq!(without.multireference, result.multireference);
    // A caller that asks for no files gets the same result and no file; a
    // job that asked for none has none to give.
    let dropped = workflow::execute(&Ctx::new(), &water("CASSCF", "", "")).expect("runs");
    assert_eq!(dropped.run.id, result.run.id);
    let (_, exports) = workflow::execute_with_exports(&Ctx::new(), &plain).expect("runs");
    assert_eq!(exports, workflow::Exports::default());

    // NEVPT2 and CASPT2 run on the same CASSCF state: the same bytes, under
    // a different energy.
    for method in ["NEVPT2", "CASPT2"] {
        let (corrected, same) = export(&water(method, "", ""));
        assert_eq!(same, text, "{method}");
        assert!(corrected.energy.total < result.energy.total, "{method}");
        let table = &corrected.multireference.as_ref().expect("block").baseline;
        assert!((energy - table[0].total).abs() < 1e-10, "{method}");
    }
}

/// **A selected-CI job and a resource estimate write the Hamiltonian of the
/// reference's own orbitals**, and it is one Hamiltonian: both dumps give the
/// CASCI energy of the space, which the SCI job at `ε₁ = 0` reports.
#[test]
fn a_selected_ci_dump_and_a_resource_dump_are_the_same_hamiltonian() {
    let (selected, sci_text) = export(&water("SCI", r#","multireference":{"epsilon1":0}"#, ""));
    let (sci_dump, sci_energy) = lowest(&sci_text);
    assert_eq!(
        (sci_dump.orbitals, sci_dump.electrons, sci_dump.ms2),
        (4, 4, 0)
    );
    assert!((sci_energy - selected.energy.total).abs() < 1e-9);

    let (estimate, resource_text) = export(&water("RHF", "", r#","prop":"resource""#));
    let resource = estimate.resource.as_ref().expect("resource block");
    let space = resource.active_space.as_ref().expect("active space");
    let (dump, energy) = lowest(&resource_text);
    println!(
        "water (4,4): casci(resource dump) − casci(SCI dump) = {:+.3e}; SCI − casci = {:+.3e}",
        energy - sci_energy,
        selected.energy.total - sci_energy
    );
    assert_eq!((dump.orbitals, dump.electrons, dump.ms2), (4, 4, 0));
    assert_eq!((space.orbitals, space.electrons), (4, 4));
    assert_eq!(
        dump.core_energy.to_bits(),
        (space.core_energy + estimate.energy.nuclear).to_bits()
    );
    assert!((energy - sci_energy).abs() < 1e-10);
    assert!((prepared(&resource_text) - sci_energy).abs() < 1e-10);
    // The estimate itself is the one the job makes without the export.
    let mut plain = water("RHF", "", r#","prop":"resource""#);
    plain.task.fcidump = false;
    let without = workflow::execute(&Ctx::new(), &plain).expect("runs");
    assert_eq!(
        without.resource.as_ref().map(|r| r.lambda.to_bits()),
        Some(resource.lambda.to_bits())
    );
    // The CASSCF dump of the same window is another Hamiltonian — optimised
    // orbitals — with a lower eigenvalue.
    let (optimised, casscf_text) = export(&water("CASSCF", "", ""));
    assert_ne!(casscf_text, sci_text);
    assert!(optimised.energy.total < sci_energy - 1e-6);

    // Selected CI with no active space dumps every orbital: full CI.
    let (full, text) = export(&job(
        LIH,
        1,
        r#""method":{"method":"SCI","basis":"STO-3G","multireference":{"epsilon1":0}},"task":{"fcidump":true}"#,
    ));
    let (dump, energy) = lowest(&text);
    assert_eq!((dump.orbitals, dump.electrons, dump.ms2), (6, 4, 0));
    assert_eq!(dump.core_energy.to_bits(), full.energy.nuclear.to_bits());
    assert!((energy - full.energy.total).abs() < 1e-9);
    // And above a frozen core, the core is in the constant.
    let (frozen, text) = export(&job(
        LIH,
        1,
        r#""method":{"method":"SCI","basis":"STO-3G","frozen_core":1,"multireference":{"epsilon1":0}},"task":{"fcidump":true}"#,
    ));
    let (dump, energy) = lowest(&text);
    assert_eq!((dump.orbitals, dump.electrons, dump.ms2), (5, 2, 0));
    assert!(
        dump.core_energy < frozen.energy.nuclear - 1.0,
        "the 1s pair is folded in"
    );
    assert!((energy - frozen.energy.total).abs() < 1e-9);
    assert!(frozen.energy.total > full.energy.total);
}

/// **An open shell's dump carries its sector.** Triplet H₂: `MS2 = 2`, and
/// the lowest state of that sector is the job's energy.
#[test]
fn an_open_shell_dump_carries_the_high_spin_sector() {
    let (result, text) = export(&job(
        H2,
        3,
        r#""method":{"method":"CASSCF","basis":"6-31G"},"task":{"fcidump":true,"active_space":{"electrons":2,"orbitals":2}}"#,
    ));
    let (dump, energy) = lowest(&text);
    assert_eq!((dump.orbitals, dump.electrons, dump.ms2), (2, 2, 2));
    assert_eq!((dump.alpha(), dump.beta()), (2, 0));
    assert!((energy - result.energy.total).abs() < 1e-10);
    assert!((prepared(&text) - result.energy.total).abs() < 1e-10);
}

/// **A job with no active-space Hamiltonian is refused by name**, with one
/// text from `execute`, `execute_with_exports`, `plan` and `canonical_spec`.
#[test]
fn an_export_is_refused_by_name_on_a_job_with_no_active_space_hamiltonian() {
    for (body, names) in [
        (r#""task":{"fcidump":true}"#, "task.prop = \"energy\""),
        (
            r#""method":{"method":"MP2"},"task":{"fcidump":true}"#,
            "MP2",
        ),
        (
            r#""method":{"method":"CCSD"},"task":{"fcidump":true}"#,
            "CCSD",
        ),
        (
            r#""task":{"fcidump":true,"prop":"gradient"}"#,
            "task.prop = \"gradient\"",
        ),
        (
            r#""task":{"fcidump":true,"prop":"resource"}"#,
            "no task.active_space",
        ),
        (
            r#""task":{"fcidump":true,"prop":"dynamics","active_space":{"electrons":2,"orbitals":2}}"#,
            "task.prop = \"dynamics\"",
        ),
        (
            r#""task":{"fcidump":true,"prop":"resource","active_space":{"electrons":2,"orbitals":2}},"engine":{"cholesky_threshold":1e-6}"#,
            "factorized",
        ),
        (
            r#""method":{"method":"X2C-RHF"},"task":{"fcidump":true,"prop":"resource","active_space":{"electrons":2,"orbitals":2}}"#,
            "X2C",
        ),
    ] {
        let spec = job(H2, 1, body);
        let error = refusal(workflow::execute(&Ctx::new(), &spec));
        assert_eq!(error.code(), "UNSUPPORTED", "{body}: {error}");
        let text = error.to_string();
        assert!(text.contains("task.fcidump"), "{body}: {text}");
        assert!(text.contains(names), "{body}: {text}");
        assert_eq!(
            workflow::execute_with_exports(&Ctx::new(), &spec)
                .expect_err("exports")
                .to_string(),
            text
        );
        assert_eq!(
            workflow::plan(&spec, u64::MAX)
                .expect_err("plan")
                .to_string(),
            text
        );
        assert_eq!(
            workflow::settings::canonical_spec(&spec)
                .expect_err("canonical")
                .to_string(),
            text
        );
    }
    // A multireference job that fails after its run id exists has a result
    // saying why, and no file.
    let (failed, exports) = workflow::execute_with_exports(
        &Ctx::new(),
        &job(
            H2,
            1,
            r#""method":{"method":"CASSCF"},"task":{"fcidump":true,"active_space":{"electrons":2,"orbitals":5}}"#,
        ),
    )
    .expect("a failed result with its id");
    assert_eq!(failed.status, Status::Fail);
    assert_eq!(
        failed.error.as_ref().map(QError::code),
        Some("INVALID_INPUT")
    );
    assert!(exports.fcidump.is_none());
}

/// **An export job is not served from the result store**, for the reason a
/// molden job is not: a stored document cannot supply a file. It is neither
/// looked up nor recorded, and it cannot be audited.
#[test]
fn an_export_job_bypasses_the_result_store() {
    use qemicore_workflow::store::{
        SqliteStore, Verification, execute_cached, execute_cached_verified,
    };

    let ctx = Ctx::new();
    let spec = water("CASSCF", "", "");
    let mut store = SqliteStore::in_memory().expect("store");
    let first = execute_cached(&ctx, &spec, Some(&mut store)).expect("first run");
    let second = execute_cached(&ctx, &spec, Some(&mut store)).expect("second run");
    assert!(!first.run.cached && !second.run.cached);
    assert_eq!(first.energy.total.to_bits(), second.energy.total.to_bits());
    let error = execute_cached_verified(&ctx, &spec, &mut store, Verification::default())
        .expect_err("an export job cannot be audited");
    assert_eq!(error.code(), "INVALID_INPUT");
    assert!(error.to_string().contains("cache.verification"), "{error}");
}
