//! `method.basis = "auto"` through a job.
//!
//! The policy is tested where it lives (`qemicore_basis::auto::select`). What
//! is held here is the wiring:
//!
//! - **The job is the job naming the chosen set.** Its energy and run id are
//!   those of the explicit job, to the bit.
//! - **A correlated energy gets a ladder**, a one-determinant energy one set
//!   of the def2 family, and the last increment against the next smaller set
//!   is reported for the single set.
//! - **A job that cannot take a ladder** (a gradient) passes the ladders over,
//!   with the reason recorded, and takes a single set.
//! - **`plan` plans the job the run runs.**
//! - **Refusals by name**: an adaptation, a set given by its text, an
//!   accuracy target; and a job refused in every basis set keeps its own
//!   refusal.
//! - **The core is frozen unless the job says otherwise**, for MP2 and coupled
//!   cluster: the job is then the explicit job naming the chosen set and the
//!   conventional core.
//! - **A tolerance is climbed to** (`method.basis_auto.tolerance`): the job
//!   runs in successively larger treatments and is the first whose estimated
//!   basis-set error is within it; a tolerance nothing meets ends at the
//!   largest treatment and says so. Ladders for a correlated energy, with an
//!   estimate made from the rung energies, held against recorded cc-pV5Z
//!   energies (`tests/fixtures/basis-estimator`).
//!
//! Hydrogen and helium only: the chosen sets are of triple- and
//! quadruple-zeta quality.

#![allow(
    clippy::float_cmp,
    reason = "tests compare the chosen job to the explicit job to the bit"
)]

use qemicore::common::QError;
use qemicore::common::ctx::Ctx;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::{CalcResult, Status};
use qemicore::workflow;
use serde_json::{Value, json};

const H2: &str = "H 0 0 0\nH 0 0 0.741";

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

fn job(method: &str, basis: &str) -> Value {
    json!({"mol": {"geom": H2}, "method": {"method": method, "basis": basis}})
}

#[test]
fn a_reference_job_runs_in_one_def2_set_and_reports_the_last_increment() {
    let chosen = run(&job("RHF", "auto"));
    let selection = chosen.basis_selection.as_ref().expect("the choice");
    assert_eq!(selection.requested, "auto");
    assert_eq!(selection.class, "reference");
    // Hydrogen is small: the quadruple-zeta set is within its limit.
    assert_eq!(selection.chosen, "def2-QZVP");
    assert_eq!(selection.candidates.len(), 1);
    assert!(selection.candidates[0].chosen);

    // The job is the explicit job: energy and identity.
    let explicit = run(&job("RHF", "def2-QZVP"));
    assert!(explicit.basis_selection.is_none());
    assert_eq!(chosen.energy.total, explicit.energy.total);
    assert_eq!(chosen.run.id, explicit.run.id);

    // The last increment is against the next smaller set of the family.
    let residual = selection.residual.as_ref().expect("the last increment");
    assert_eq!(residual.lower, "def2-TZVP");
    let lower = run(&job("RHF", "def2-TZVP"));
    assert_eq!(residual.energy_lower, lower.energy.total);
    assert_eq!(residual.increment, chosen.energy.total - lower.energy.total);
    // Variational: the larger set is lower, and by about a millihartree here.
    assert!(residual.increment < 0.0);
    assert!(residual.estimate < 5e-3, "{}", residual.estimate);
    assert_eq!(residual.confidence, "heuristic");
}

#[test]
fn a_correlated_energy_is_extrapolated_from_a_ladder() {
    let chosen = run(&job("MP2", "auto"));
    let selection = chosen.basis_selection.as_ref().expect("the choice");
    assert_eq!(selection.class, "correlated");
    assert_eq!(selection.chosen, "cc-pV[TQ]Z");
    let explicit = run(&job("MP2", "cc-pV[TQ]Z"));
    assert_eq!(chosen.energy.total, explicit.energy.total);
    assert_eq!(chosen.run.id, explicit.run.id);
    // A ladder states its own residual; none is measured beside it.
    assert!(selection.residual.is_none());
    assert!(
        selection
            .residual_note
            .as_ref()
            .expect("a note")
            .contains("ladder")
    );
}

#[test]
fn a_job_that_cannot_take_a_ladder_passes_the_ladders_over() {
    let mut document = job("MP2", "auto");
    document["task"] = json!({"prop": "gradient"});
    let chosen = run(&document);
    let selection = chosen.basis_selection.as_ref().expect("the choice");
    assert_eq!(selection.chosen, "cc-pVTZ");
    let passed: Vec<&str> = selection
        .candidates
        .iter()
        .filter(|c| !c.chosen)
        .map(|c| c.basis.as_str())
        .collect();
    assert_eq!(passed, ["cc-pV[TQ]Z", "cc-pV[DT]Z"]);
    assert!(
        selection.candidates[0].reason.contains("ladder"),
        "{}",
        selection.candidates[0].reason
    );
    // Not an energy job: the increment is not measured, and that is said.
    assert!(selection.residual.is_none());
    assert!(
        selection
            .residual_note
            .as_ref()
            .expect("a note")
            .contains("gradient")
    );
}

#[test]
fn a_plan_is_of_the_job_the_run_runs() {
    let ctx = Ctx::new();
    let planned = workflow::plan_with_ctx(&ctx, &spec(&job("RHF", "auto"))).expect("a plan");
    assert_eq!(planned.spec.method.basis, "def2-QZVP");
    let explicit = workflow::plan_with_ctx(&ctx, &spec(&job("RHF", "def2-QZVP"))).expect("a plan");
    assert_eq!(planned.run_id, explicit.run_id);
}

#[test]
fn members_that_settle_the_basis_set_are_refused_by_name() {
    let mut adapt = job("RHF", "auto");
    adapt["method"]["basis_adapt"] = json!({});
    let mut target = job("RHF", "auto");
    target["task"] = json!({"target": "25 kcal/mol"});
    let mut text = job("RHF", "auto");
    text["method"]["basis_definition"] = json!("not read");
    for (document, word) in [
        (adapt, "basis_adapt"),
        (target, "task.target"),
        (text, "basis_definition"),
    ] {
        match refused(&document) {
            QError::InvalidInput { field, message } => {
                assert_eq!(field, "method.basis");
                assert!(message.contains(word), "{message}");
            }
            other => panic!("expected a refusal naming method.basis, got {other:?}"),
        }
    }
}

#[test]
fn a_job_refused_in_every_basis_set_keeps_its_own_refusal() {
    let auto = refused(&job("no-such-method", "auto"));
    let named = refused(&job("no-such-method", "def2-SVP"));
    assert_eq!(auto, named);
}

fn climbing(method: &str, tolerance: &str) -> Value {
    let mut document = job(method, "auto");
    document["method"]["basis_auto"] = json!({"tolerance": tolerance});
    document
}

#[test]
fn a_reference_energy_climbs_the_def2_sets_to_the_tolerance() {
    // Any increment is within a Hartree: the climb stops at the second set,
    // the first with an estimate.
    let loose = run(&climbing("RHF", "1 Ha"));
    let selection = loose.basis_selection.as_ref().expect("the choice");
    let climb = selection.climb.as_ref().expect("the climb");
    assert_eq!(climb.tolerance, 1.0);
    assert!(climb.met);
    assert_eq!(selection.chosen, "def2-TZVP");
    let steps: Vec<&str> = climb.steps.iter().map(|s| s.basis.as_str()).collect();
    assert_eq!(steps, ["def2-SVP", "def2-TZVP"]);
    assert!(climb.steps[0].estimate.is_none());
    let estimate = climb.estimate.expect("an estimate");
    assert_eq!(
        estimate,
        (climb.steps[1].energy - climb.steps[0].energy).abs()
    );
    // The job is the explicit job in the set the climb stopped at, and the
    // steps are the explicit jobs in theirs.
    let explicit = run(&job("RHF", "def2-TZVP"));
    assert_eq!(loose.energy.total, explicit.energy.total);
    assert_eq!(loose.run.id, explicit.run.id);
    assert_eq!(climb.steps[1].energy, explicit.energy.total);
    assert_eq!(
        climb.steps[0].energy,
        run(&job("RHF", "def2-SVP")).energy.total
    );
    let residual = selection.residual.as_ref().expect("the last increment");
    assert_eq!(residual.lower, "def2-SVP");
    assert_eq!(residual.estimate, estimate);

    // A tolerance nothing meets: the largest set, and the climb says so.
    let tight = run(&climbing("RHF", "1e-9 Ha"));
    let selection = tight.basis_selection.as_ref().expect("the choice");
    let climb = selection.climb.as_ref().expect("the climb");
    assert!(!climb.met);
    assert_eq!(selection.chosen, "def2-QZVP");
    assert_eq!(climb.steps.len(), 3);
    assert!(climb.estimate.expect("an estimate") > 1e-9);
    assert_eq!(
        tight.energy.total,
        run(&job("RHF", "def2-QZVP")).energy.total
    );
}

#[test]
fn a_correlated_energy_climbs_the_ladders_on_an_estimate_from_the_rung_energies() {
    let loose = run(&climbing("MP2", "1 Ha"));
    let selection = loose.basis_selection.as_ref().expect("the choice");
    let climb = selection.climb.as_ref().expect("the climb");
    assert!(climb.met);
    assert_eq!(selection.chosen, "cc-pV[DT]Z");
    // The double-zeta set is run for its energies and is not the job's.
    let steps: Vec<&str> = climb.steps.iter().map(|s| s.basis.as_str()).collect();
    assert_eq!(steps, ["cc-pVDZ", "cc-pV[DT]Z"]);
    assert!(climb.steps[0].estimate.is_none());
    let explicit = run(&job("MP2", "cc-pV[DT]Z"));
    assert_eq!(loose.energy.total, explicit.energy.total);
    assert_eq!(loose.run.id, explicit.run.id);
    // Below quadruple zeta the estimate is the whole last step of both
    // parts, with the triple-zeta rung's energies recovered from the
    // ladder's result: they are the explicit jobs' energies.
    let double = run(&job("MP2", "cc-pVDZ"));
    let triple = run(&job("MP2", "cc-pVTZ"));
    let whole = (triple.energy.scf - double.energy.scf).abs()
        + (triple.energy.correlation.unwrap() - double.energy.correlation.unwrap()).abs();
    let estimate = climb.estimate.expect("an estimate");
    assert!(
        (estimate - whole).abs() < 1e-10,
        "{estimate} against {whole}"
    );

    let tight = run(&climbing("MP2", "1e-9 Ha"));
    let selection = tight.basis_selection.as_ref().expect("the choice");
    let climb = selection.climb.as_ref().expect("the climb");
    assert!(!climb.met);
    assert_eq!(selection.chosen, "cc-pV[Q5]Z");
    let steps: Vec<&str> = climb.steps.iter().map(|s| s.basis.as_str()).collect();
    assert_eq!(steps, ["cc-pVDZ", "cc-pV[DT]Z", "cc-pV[TQ]Z", "cc-pV[Q5]Z"]);
    let explicit = run(&job("MP2", "cc-pV[Q5]Z"));
    assert_eq!(tight.energy.total, explicit.energy.total);
    assert_eq!(tight.run.id, explicit.run.id);
    // From quadruple zeta: the Hartree-Fock increment and the exponent
    // spread of the correlation step, again from the explicit jobs' energies.
    // Hydrogen: no core, no atom past neon.
    let share = |upper| {
        qemicore::basis::auto::select::correlation_step_share(
            upper,
            qemicore::basis::auto::select::Convergence::Regular,
        )
        .expect("a share")
    };
    let correlation = |result: &CalcResult| result.energy.correlation.unwrap();
    let quadruple = run(&job("MP2", "cc-pVQZ"));
    let spread = (quadruple.energy.scf - triple.energy.scf).abs()
        + share(4) * (correlation(&quadruple) - correlation(&triple)).abs();
    let estimate = climb.steps[2].estimate.expect("an estimate");
    assert!(
        (estimate - spread).abs() < 1e-10,
        "{estimate} against {spread}"
    );
    assert!(estimate < climb.steps[1].estimate.unwrap());
    // And the same form one rung up, where the job ends.
    let quintuple = run(&job("MP2", "cc-pV5Z"));
    let spread = (quintuple.energy.scf - quadruple.energy.scf).abs()
        + share(5) * (correlation(&quintuple) - correlation(&quadruple)).abs();
    let last = climb.estimate.expect("an estimate");
    assert!((last - spread).abs() < 1e-10, "{last} against {spread}");
    assert!(last < estimate);
}

/// The vendored cc-pV5Z against PySCF's (`tests/fixtures/basis-estimator`,
/// `H2|5`): the same Hartree-Fock and MP2 energies, on dense integrals.
#[test]
fn the_vendored_quintuple_zeta_set_reproduces_the_recorded_energies() {
    let text = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/fixtures/basis-estimator/rungs.json"
    ))
    .expect("the fixture");
    let rungs: Value = serde_json::from_str(&text).expect("json");
    let recorded = &rungs["H2|5"];
    let mut document = job("MP2", "cc-pV5Z");
    document["engine"] = json!({"fock": "dense"});
    let result = run(&document);
    let hf = result.energy.scf - recorded["hf"].as_f64().unwrap();
    let mp2 = result.energy.correlation.unwrap() - recorded["mp2_ae"].as_f64().unwrap();
    assert!(hf.abs() < 1e-8, "{hf}");
    assert!(mp2.abs() < 1e-8, "{mp2}");
}

/// The claims documented on `select::ladder_estimate`, on the recorded rung
/// energies of `tests/fixtures/basis-estimator`: wherever an estimate is
/// offered it is at or above the error of the ladder. The reference is the
/// largest recorded rung's Hartree-Fock energy with its geometric tail and
/// the two-point correlation limit of the two largest rungs.
#[test]
fn the_ladder_estimate_covers_the_error_on_the_recorded_rungs() {
    use qemicore::basis::auto::select::{Convergence, correlation_step_share, ladder_estimate};
    let text = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/fixtures/basis-estimator/rungs.json"
    ))
    .expect("the fixture");
    let rungs: Value = serde_json::from_str(&text).expect("json");
    let two_point = |x: usize, ex: f64, ey: f64| {
        let (x3, y3) = ((x as f64).powi(3), (x as f64 + 1.0).powi(3));
        (y3 * ey - x3 * ex) / (y3 - x3)
    };
    let (mut regular, mut slow, mut tight) = (0, 0, 0);
    for (molecule, past_neon, core) in [
        ("H2", false, false),
        ("He", false, false),
        ("BH", false, true),
        ("Ne", false, true),
        ("HF", false, true),
        ("H2O", false, true),
        ("NH3", false, true),
        ("N2", false, true),
        ("CO", false, true),
        ("F2", false, true),
        ("HCl", true, true),
        ("Ar", true, true),
    ] {
        for key in ["mp2_ae", "mp2_fc", "ccsdt_fc"] {
            // Energies by cardinal number, as far as they were recorded.
            let at = |x: usize, k: &str| rungs[format!("{molecule}|{x}")][k].as_f64();
            let c: Vec<f64> = (2..=6).map_while(|x| at(x, key)).collect();
            let hf: Vec<f64> = (2..=6).map_while(|x| at(x, "hf")).take(c.len()).collect();
            if c.len() < 4 || (key == "mp2_ae" && !core) {
                // Not recorded, or no core to correlate: the frozen-core row.
                continue;
            }
            let regime = match (key != "mp2_ae", past_neon) {
                (true, false) => Convergence::Regular,
                (true, true) | (false, false) => Convergence::Slow,
                (false, true) => Convergence::Unestimated,
            };
            let top = c.len() - 1;
            let ratio = (hf[top] - hf[top - 1]) / (hf[top - 1] - hf[top - 2]);
            let limit = hf[top]
                + (hf[top] - hf[top - 1]) * ratio / (1.0 - ratio)
                + two_point(top + 1, c[top - 1], c[top]);
            // Every ladder below the reference's own rungs: index i is
            // cardinal i + 2, and the ladder's upper rung is `upper`.
            for upper in 1..top {
                let cardinal = u32::try_from(upper + 2).unwrap();
                let error =
                    (hf[upper] + two_point(upper + 1, c[upper - 1], c[upper]) - limit).abs();
                let estimate = ladder_estimate(
                    cardinal,
                    hf[upper] - hf[upper - 1],
                    c[upper] - c[upper - 1],
                    regime,
                );
                let what = format!("{molecule} {key} upper rung {cardinal} of {}", top + 2);
                match (regime, estimate) {
                    (Convergence::Unestimated, offered) => assert_eq!(offered, None, "{what}"),
                    (Convergence::Slow, None) => assert_eq!(cardinal, 3, "{what}"),
                    (_, None) => panic!("{what}: no estimate"),
                    (_, Some(estimate)) => {
                        assert!(estimate >= error, "{what}: {estimate} < {error}");
                        if regime == Convergence::Regular {
                            regular += 1;
                        } else {
                            slow += 1;
                        }
                    }
                }
                // The tightened share alone covers the correlation error of
                // the regular quintuple-zeta ladder, by three or more.
                if regime == Convergence::Regular && cardinal == 5 {
                    let share = correlation_step_share(5, regime).unwrap()
                        * (c[upper] - c[upper - 1]).abs();
                    let correlation = (two_point(4, c[upper - 1], c[upper])
                        - two_point(top + 1, c[top - 1], c[top]))
                    .abs();
                    assert!(
                        share >= 2.9 * correlation,
                        "{what}: {share} / {correlation}"
                    );
                    tight += 1;
                }
            }
        }
    }
    // Counted so a change of the fixture or of a regime is noticed.
    assert_eq!((regular, slow, tight), (35, 15, 9));
}

#[test]
fn a_plan_with_a_tolerance_is_of_the_largest_treatment_the_climb_may_reach() {
    let planned =
        workflow::plan_with_ctx(&Ctx::new(), &spec(&climbing("RHF", "1 mHa"))).expect("a plan");
    assert_eq!(planned.spec.method.basis, "def2-QZVP");
    assert!(planned.spec.method.basis_auto.is_none());
}

#[test]
fn the_tolerance_is_refused_where_it_cannot_be_read_or_met() {
    let field = |document: &Value| match refused(document) {
        QError::InvalidInput { field, .. } => field,
        other => panic!("expected an input refusal, got {other:?}"),
    };
    // Not an energy job.
    let mut gradient = climbing("RHF", "1 mHa");
    gradient["task"] = json!({"prop": "gradient"});
    assert_eq!(field(&gradient), "method.basis_auto.tolerance");
    // No unit.
    assert_eq!(
        field(&climbing("RHF", "0.001")),
        "method.basis_auto.tolerance"
    );
    // The block on a job that names its basis set.
    let mut named = climbing("RHF", "1 mHa");
    named["method"]["basis"] = json!("def2-SVP");
    assert_eq!(field(&named), "method.basis_auto");
}

/// Neon: one core orbital, a single-reference atom, small in every set.
fn neon(method: &str, basis: &str) -> Value {
    json!({"mol": {"geom": "Ne 0 0 0"}, "method": {"method": method, "basis": basis}})
}

#[test]
fn the_conventional_core_is_frozen_unless_the_job_says_otherwise() {
    let chosen = run(&neon("MP2", "auto"));
    let selection = chosen.basis_selection.as_ref().expect("the choice");
    assert_eq!(selection.frozen_core, Some(1));
    assert_eq!(selection.chosen, "cc-pV[TQ]Z");
    // The job is the explicit job in the chosen set with that core frozen.
    let mut explicit = neon("MP2", "cc-pV[TQ]Z");
    explicit["method"]["frozen_core"] = json!("conventional");
    let explicit = run(&explicit);
    assert_eq!(chosen.energy.total, explicit.energy.total);
    assert_eq!(chosen.run.id, explicit.run.id);

    // Said otherwise: all electrons, and nothing reported as frozen.
    let mut all = neon("MP2", "auto");
    all["method"]["frozen_core"] = json!("none");
    let all = run(&all);
    assert_eq!(all.basis_selection.as_ref().unwrap().frozen_core, None);
    let plain = run(&neon("MP2", "cc-pV[TQ]Z"));
    assert_eq!(all.energy.total, plain.energy.total);
    assert!(all.energy.total < chosen.energy.total);

    // A one-determinant method has no core to freeze, nor has hydrogen.
    let reference = run(&neon("RHF", "auto"));
    assert_eq!(
        reference.basis_selection.as_ref().unwrap().frozen_core,
        None
    );
    let hydrogen = run(&job("MP2", "auto"));
    assert_eq!(hydrogen.basis_selection.as_ref().unwrap().frozen_core, None);

    // The plan is of the same job.
    let planned =
        workflow::plan_with_ctx(&Ctx::new(), &spec(&neon("MP2", "auto"))).expect("a plan");
    assert_eq!(planned.run_id, chosen.run.id);

    // With a tolerance the climb estimates in the regular regime.
    let mut climbing = neon("MP2", "auto");
    climbing["method"]["basis_auto"] = json!({"tolerance": "1 Ha"});
    let climbed = run(&climbing);
    let selection = climbed.basis_selection.as_ref().expect("the choice");
    assert_eq!(selection.frozen_core, Some(1));
    let climb = selection.climb.as_ref().expect("the climb");
    assert!(climb.met);
    assert!(
        climb.estimator.contains("core frozen"),
        "{}",
        climb.estimator
    );
}
