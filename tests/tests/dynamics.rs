//! Real-time evolution as a job: `task.prop = "dynamics"` in, a
//! product-formula step bound out, through the library entry point.
//!
//! The chain is molecule → SCF → MO integrals → Jordan–Wigner → commutator
//! sums → step count. The bound itself is validated against exact evolution in
//! `qemicore_resource::dynamics`; what this file checks is that the job
//! reaches it, that the request is part of the job's identity in the way the
//! schema promises, and that the refusals refuse.

use qemicore::common::ctx::Ctx;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::{CalcResult, Status};
use qemicore::workflow;

fn run(json: &str) -> CalcResult {
    let spec: JobSpec = JobSpec::from_json(json).expect("spec");
    workflow::execute(&Ctx::new(), &spec).expect("execute")
}

fn h2(task: &str) -> String {
    format!(
        r#"{{"mol":{{"geom":"H 0 0 0\nH 0 0 0.74\n"}},
            "method":{{"method":"RHF","basis":"STO-3G"}},
            "task":{task}}}"#
    )
}

/// **A dynamics job returns a step bound**, with every number the report needs.
#[test]
fn a_dynamics_job_returns_a_step_bound() {
    let result = run(&h2(r#"{"prop":"dynamics","dynamics":{"time":"1 fs"}}"#));
    assert_eq!(result.status, Status::Ok, "{:?}", result.error);
    let d = result.dynamics.as_ref().expect("a dynamics block");
    assert_eq!(d.qubits, 4, "one qubit per spin orbital");
    assert_eq!(d.terms, 15, "H2/STO-3G maps to fifteen Pauli terms");
    assert!((d.time_fs - 1.0).abs() < 1e-12);
    assert!((d.time_au - 41.341_373).abs() < 1e-3, "{}", d.time_au);
    assert_eq!(d.order, "second", "the compiled default");
    assert!((d.error - 1e-3).abs() < 1e-15, "the compiled default");
    assert_eq!(d.steps, d.steps_second_order);
    assert!(d.steps >= 1);
    assert_eq!(d.exponentials, d.steps * (2 * 15 - 1));
    assert!(
        d.steps_second_order < d.steps_first_order,
        "a femtosecond is long enough"
    );
    assert!(d.commutator_sum_first > 0.0 && d.commutator_sum_second > 0.0);
    assert!(d.model.contains("NOT included"), "{}", d.model);
    // A dynamics job is still an energy job underneath.
    assert!(result.energy.total < -1.1);
    // The report has a section for it.
    let report = qemicore::common::report::markdown::render(&result).expect("report");
    assert!(report.contains("## Dynamics"), "{report}");
}

/// The request is inside the job's identity, in atomic units.
#[test]
fn the_time_is_identity_and_units_are_not() {
    let fs = run(&h2(r#"{"prop":"dynamics","dynamics":{"time":"1 fs"}}"#));
    let au = run(&h2(
        r#"{"prop":"dynamics","dynamics":{"time":"41.34137333518211 au"}}"#,
    ));
    assert_eq!(
        fs.run.id, au.run.id,
        "one femtosecond in two spellings is one calculation"
    );
    let longer = run(&h2(r#"{"prop":"dynamics","dynamics":{"time":"2 fs"}}"#));
    assert_ne!(
        fs.run.id, longer.run.id,
        "a different time is a different job"
    );
    assert!(
        longer.dynamics.unwrap().steps > fs.dynamics.unwrap().steps,
        "more time, more steps"
    );
    let first = run(&h2(
        r#"{"prop":"dynamics","dynamics":{"time":"1 fs","order":"first"}}"#,
    ));
    assert_ne!(fs.run.id, first.run.id, "the order is part of the answer");
    assert_eq!(first.dynamics.unwrap().order, "first");
}

/// An evolution request on a job that does not evolve is refused, not ignored.
#[test]
fn a_request_on_the_wrong_job_is_refused() {
    let spec =
        JobSpec::from_json(&h2(r#"{"prop":"energy","dynamics":{"time":"1 fs"}}"#)).expect("spec");
    let error = workflow::execute(&Ctx::new(), &spec).expect_err("must refuse");
    assert_eq!(error.code(), "INVALID_INPUT");
    assert!(error.to_string().contains("task.dynamics"), "{error}");
}

/// A dynamics job with no time has no answer, and a time with no unit is a
/// factor of forty-one waiting to happen.
#[test]
fn a_missing_or_unitless_time_is_refused() {
    for task in [
        r#"{"prop":"dynamics"}"#,
        r#"{"prop":"dynamics","dynamics":{}}"#,
        r#"{"prop":"dynamics","dynamics":{"time":"10"}}"#,
        r#"{"prop":"dynamics","dynamics":{"time":"10 ps"}}"#,
        r#"{"prop":"dynamics","dynamics":{"time":"1 fs","error":2.5}}"#,
        r#"{"prop":"dynamics","dynamics":{"time":"1 fs","order":"third"}}"#,
    ] {
        let spec = JobSpec::from_json(&h2(task)).expect("spec");
        let error = workflow::execute(&Ctx::new(), &spec).expect_err(task);
        assert_eq!(error.code(), "INVALID_INPUT", "{task}: {error}");
    }
}

/// The mapping is assembled over a restricted reference; an open shell is
/// refused rather than given the closed-shell answer under its own label.
#[test]
fn an_open_shell_reference_is_refused() {
    let spec = JobSpec::from_json(
        r#"{"mol":{"geom":"H 0 0 0\n","mult":2},
            "method":{"method":"UHF","basis":"STO-3G"},
            "task":{"prop":"dynamics","dynamics":{"time":"1 fs"}}}"#,
    )
    .expect("spec");
    // Refused after the run id exists, so it arrives as a failed result rather
    // than an error — the GUI contract's shape — and the code is what
    // says why.
    let result = workflow::execute(&Ctx::new(), &spec).expect("a failed result, not an error");
    assert_eq!(result.status, Status::Fail);
    let error = result.error.expect("the refusal");
    assert_eq!(error.code(), "UNSUPPORTED", "{error}");
    assert!(result.dynamics.is_none());
}
