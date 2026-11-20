//! The learned planner against the committed weights.

use qemicore_ai::model;
use qemicore_ai::planner::{self, LearnedPlanner, allocate};
use qemicore_common::ctx::Ctx;
use qemicore_common::provenance::record::{Outcome, ProviderKind};
use qemicore_common::schema::job::JobSpec;
use qemicore_workflow::plan_with_ctx;
use qemicore_workflow::planner::WorkflowPlanner;

fn spec(geom: &str, target: &str) -> JobSpec {
    JobSpec::from_json(&format!(
        r#"{{"mol":{{"geom":"{geom}","charge":0,"mult":1}},"task":{{"target":"{target}"}}}}"#
    ))
    .expect("spec")
}

/// Geometries as JSON string bodies: the newlines are escaped.
const N2: &str = r"N 0.0 0.0 0.0\nN 0.0 0.0 1.0977\n";
const WATER: &str = r"O 0.0 0.0 0.0\nH 0.0 0.757 0.587\nH 0.0 -0.757 0.587\n";

#[test]
fn the_committed_weights_refit_bit_for_bit() {
    let ctx = Ctx::new();
    let learned = LearnedPlanner::committed(&ctx).expect("weights");
    for rung in &learned.model().rungs {
        let refit = planner::fit(&ctx, &rung.level, &rung.examples).expect("fit");
        assert_eq!(
            serde_json::to_string(&refit).unwrap(),
            serde_json::to_string(&rung.regressor).unwrap(),
            "{}",
            rung.level
        );
    }
    assert_eq!(
        model::seal(learned.model(), planner::SCHEMA).expect("seal"),
        planner::COMMITTED
    );
    assert_eq!(learned.identity().kind, ProviderKind::Learned);
    assert_eq!(
        learned.card().deterministic_default,
        "qemicore.workflow.plan"
    );
}

#[test]
fn an_in_distribution_job_is_planned_within_the_contract() {
    let ctx = Ctx::new();
    let learned = LearnedPlanner::committed(&ctx).expect("weights");
    let job = spec(N2, "20 kcal/mol");
    let out = learned.recorded(&ctx, &job).expect("recorded");
    assert_eq!(
        out.record().outcome,
        Outcome::Accepted,
        "{:?}",
        out.record()
    );
    assert_eq!(
        out.record().provider.model_card,
        Some(learned.card().reference().unwrap())
    );
    let allocation = allocate(&ctx, &learned, &job).expect("allocation");
    assert!(allocation.remainder >= 0.0 && allocation.remainder <= allocation.target);
    assert_eq!(
        out.value().plan.level,
        plan_with_ctx(&ctx, &out.value().spec).unwrap().plan.level
    );
    println!("{}", serde_json::to_string_pretty(&allocation).unwrap());
}

#[test]
fn outside_the_envelope_or_pinned_the_default_plan_stands() {
    let ctx = Ctx::new();
    let learned = LearnedPlanner::committed(&ctx).expect("weights");
    // One heavy atom: every calibration reaction has two or more.
    let job = spec(WATER, "20 kcal/mol");
    let out = learned.recorded(&ctx, &job).expect("recorded");
    assert!(
        matches!(&out.record().outcome, Outcome::ProviderError { code, .. } if code == "UNSUPPORTED"),
        "{:?}",
        out.record()
    );
    assert_eq!(out.value(), &plan_with_ctx(&ctx, &job).unwrap());
    // A pinned job is the default plan, unchanged.
    let pinned = JobSpec::from_json(&format!(
        r#"{{"mol":{{"geom":"{N2}","charge":0,"mult":1}},"method":{{"method":"HF","basis":"STO-3G"}}}}"#
    ))
    .unwrap();
    let out = learned.recorded(&ctx, &pinned).expect("recorded");
    assert_eq!(out.record().outcome, Outcome::Accepted);
    assert_eq!(out.value(), &plan_with_ctx(&ctx, &pinned).unwrap());
    assert!(allocate(&ctx, &learned, &pinned).is_err());
}
