//! `task.md.scf_start = "previous"` through the job layer: each step's SCF
//! started from the occupied orbitals the step before converged to.
//!
//! - **The same surface.** The trajectory visits the energies the plain job
//!   does to within what the SCF convergence allows, and conserves energy as
//!   well; it is not the plain trajectory to the bit, and is not claimed so.
//! - **Fewer iterations.** The SCFs after the first take fewer iterations
//!   than the first, which started from the job's guess; the result reports
//!   them.
//! - **Deterministic.** The same job gives the same trajectory to the bit.
//! - **Identity.** `"guess"` is the job without the member; `"previous"` is
//!   another job, with the member written back.
//! - **Refusals by name**: an unknown spelling, and a determinant the carried
//!   start is not offered on.
//!
//! Water RHF/STO-3G, 20 steps.

#![allow(clippy::float_cmp, reason = "tests compare engine output to the bit")]

use qemicore::common::QError;
use qemicore::common::ctx::Ctx;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::md::MdResult;
use qemicore::common::schema::result::Status;
use qemicore::workflow;
use serde_json::{Value, json};

const WATER: &str = "O 0 0 0.1272\nH 0 0.7581 -0.5086\nH 0 -0.7581 -0.5086";

fn water_md(method: &str, md: &Value) -> Value {
    json!({
        "mol": {"geom": WATER},
        "method": {"method": method, "basis": "STO-3G"},
        "rng_seed": 7,
        "task": {"prop": "md", "md": md}
    })
}

fn spec(document: &Value) -> JobSpec {
    JobSpec::from_json(&document.to_string()).expect("a job document")
}

fn trajectory(document: &Value) -> MdResult {
    let result = workflow::execute(&Ctx::new(), &spec(document)).expect("execute");
    // Twenty steps are too few for a decorrelated sample, which is a warning.
    assert_ne!(result.status, Status::Fail, "{:?}", result.error);
    *result.md.expect("the trajectory")
}

fn canonical_id(document: &Value) -> String {
    workflow::settings::canonical_spec(&spec(document))
        .expect("canonical")
        .content_hash()
        .expect("a hash")
        .short()
}

#[test]
fn a_trajectory_started_from_the_previous_orbitals_is_on_the_same_surface_in_fewer_iterations() {
    let controls = json!({"steps": 20, "stride": 1, "dt_fs": 0.5});
    let mut carried = controls.clone();
    carried["scf_start"] = json!("previous");
    let plain = trajectory(&water_md("RHF", &controls));
    let previous = trajectory(&water_md("RHF", &carried));

    // The same surface: frame by frame, the energies agree to what the SCF
    // convergence allows after twenty steps of slightly different forces.
    assert_eq!(plain.frames.len(), previous.frames.len());
    assert_eq!(plain.frames[0].potential, previous.frames[0].potential);
    for (a, b) in plain.frames.iter().zip(&previous.frames) {
        assert!(
            (a.potential - b.potential).abs() < 1e-6,
            "step {}: {} against {}",
            a.step,
            a.potential,
            b.potential
        );
    }
    // And energy is conserved as well as in the plain run.
    assert!(
        previous.diagnostics.max_deviation < 2.0 * plain.diagnostics.max_deviation + 1e-7,
        "{} against {}",
        previous.diagnostics.max_deviation,
        plain.diagnostics.max_deviation
    );

    // The plain job reports no SCF block; the carried one counts iterations.
    assert!(plain.scf.is_none());
    let scf = previous.scf.as_ref().expect("the SCF block");
    assert_eq!(scf.start, "previous");
    assert_eq!(scf.later_evaluations, 20);
    let mean = scf.later_iterations as f64 / scf.later_evaluations as f64;
    assert!(
        mean < f64::from(scf.first_iterations),
        "{mean} iterations a step after {} from the guess",
        scf.first_iterations
    );

    // The same job, the same trajectory to the bit.
    let again = trajectory(&water_md("RHF", &carried));
    assert_eq!(previous, again);
}

#[test]
fn the_member_enters_the_identity_only_when_it_changes_the_start() {
    let plain = canonical_id(&water_md("RHF", &json!({"steps": 20})));
    assert_eq!(
        plain,
        canonical_id(&water_md(
            "RHF",
            &json!({"steps": 20, "scf_start": "guess"})
        ))
    );
    let previous = water_md("RHF", &json!({"steps": 20, "scf_start": "previous"}));
    assert_ne!(plain, canonical_id(&previous));
    let written = workflow::settings::canonical_spec(&spec(&previous)).expect("spec");
    assert_eq!(
        written.task.md.as_deref().unwrap().scf_start.as_deref(),
        Some("previous")
    );
}

#[test]
fn the_member_is_refused_where_it_cannot_be_read() {
    let field = |document: &Value| {
        let spec = spec(document);
        let ran = match workflow::execute(&Ctx::new(), &spec) {
            Err(error) => error,
            Ok(result) => result.error.expect("the run refused it"),
        };
        let planned = workflow::plan(&spec, u64::MAX).expect_err("the plan refuses it too");
        assert_eq!(ran.to_string(), planned.to_string());
        match ran {
            QError::InvalidInput { field, .. } => field,
            other => panic!("expected an input refusal, got {other:?}"),
        }
    };
    let unknown = water_md("RHF", &json!({"steps": 20, "scf_start": "last"}));
    assert_eq!(field(&unknown), "task.md.scf_start");
    // A restricted open-shell determinant has no carried start.
    let mut triplet = water_md("ROHF", &json!({"steps": 20, "scf_start": "previous"}));
    triplet["mol"]["mult"] = json!(3);
    assert_eq!(field(&triplet), "task.md.scf_start");
}
