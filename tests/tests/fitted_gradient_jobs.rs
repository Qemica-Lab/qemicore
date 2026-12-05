//! The analytic gradient of a density-fitted job (`engine.fock = "df"`).
//!
//! The expression is validated where it lives (`qemicore_ints::df_gradient`,
//! `qemicore-scf/tests/fitted_gradient.rs`). What is held here is the job:
//!
//! - **A fitted gradient job reports the derivative of its own energy**:
//!   the analytic gradient against the job's finite-difference gradient
//!   (`task.step`), Hartree–Fock and Kohn–Sham.
//! - **A fitted MD job runs**, on those forces, and conserves energy as the
//!   exact-integral job does.
//!
//! Water in STO-3G over def2-universal-JKFIT.

use qemicore::common::ctx::Ctx;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::{CalcResult, Status};
use qemicore::workflow;
use serde_json::{Value, json};

const WATER: &str = "O 0 0 0.1272\nH 0.03 0.7881 -0.4886\nH 0 -0.7381 -0.5286";

fn run(document: &Value) -> CalcResult {
    let spec = JobSpec::from_json(&document.to_string()).expect("a job document");
    let result = workflow::execute(&Ctx::new(), &spec).expect("execute");
    assert_ne!(result.status, Status::Fail, "{:?}", result.error);
    result
}

fn gradient(method: &Value, fock: &str, step: Option<f64>) -> (String, Vec<f64>) {
    let mut task = json!({"prop": "gradient"});
    if let Some(step) = step {
        task["step"] = json!(step);
    }
    let result = run(&json!({
        "mol": {"geom": WATER},
        "method": method,
        "engine": {"fock": fock, "convergence": 1e-10},
        "task": task
    }));
    let block = result.gradient.expect("the gradient");
    (
        block.method,
        block.components.into_iter().flatten().collect(),
    )
}

fn largest_difference(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .fold(0.0_f64, |acc, (x, y)| acc.max((x - y).abs()))
}

#[test]
fn a_fitted_gradient_job_reports_the_derivative_of_its_own_energy() {
    for (method, tolerance) in [
        (json!({"method": "RHF", "basis": "STO-3G"}), 5e-7),
        // The grid of the exchange-correlation term limits the agreement.
        (
            json!({"method": "RHF", "basis": "STO-3G", "functional": "B3LYP"}),
            5e-6,
        ),
    ] {
        let (how, analytic) = gradient(&method, "df", None);
        assert_eq!(how, "analytic");
        let (how, numerical) = gradient(&method, "df", Some(1e-3));
        assert_eq!(how, "finite-difference");
        let gap = largest_difference(&analytic, &numerical);
        assert!(
            gap < tolerance,
            "{method}: analytic against numerical {gap:e}"
        );
        // And it is not the exact-integral job's gradient: the fit moves the
        // surface by more than the agreement above.
        let (_, exact) = gradient(&method, "dense", None);
        let moved = largest_difference(&analytic, &exact);
        assert!(
            moved > 1e-6,
            "{method}: the fit moved the gradient by {moved:e}"
        );
    }
}

#[test]
fn a_fitted_md_job_runs_on_the_fitted_forces() {
    let md = |fock: &str| {
        let result = run(&json!({
            "mol": {"geom": WATER},
            "method": {"method": "RHF", "basis": "STO-3G"},
            "engine": {"fock": fock},
            "rng_seed": 7,
            "task": {"prop": "md", "md": {"steps": 20, "stride": 20}}
        }));
        *result.md.expect("the trajectory")
    };
    let (fitted, exact) = (md("df"), md("dense"));
    // The fitted surface conserves energy as the exact one does: consistent
    // forces, not the exact forces on a fitted energy.
    assert!(
        fitted.diagnostics.max_deviation < 2.0 * exact.diagnostics.max_deviation + 1e-7,
        "{} against {}",
        fitted.diagnostics.max_deviation,
        exact.diagnostics.max_deviation
    );
    // A different surface, close to the exact one.
    let (a, b) = (fitted.frames[0].potential, exact.frames[0].potential);
    let gap = (a - b).abs();
    assert!(gap > 1e-9 && gap < 1e-3, "{a} against {b}");
}
