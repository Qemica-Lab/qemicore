use qemicore_common::QError;
use qemicore_common::provenance::model_card::{MODEL_CARD_SCHEMA, ModelCard};
use qemicore_common::provenance::record::{Outcome, ProviderKind};

use super::*;
use crate::contract::{LADDER, Rung, SpinClass, effective_error_for};

const PINNED: &str = r#"{"mol":{"geom":"H 0.0 0.0 0.0\nH 0.0 0.0 0.7414\n","charge":0,"mult":1},
                         "method":{"method":"HF","basis":"STO-3G"}}"#;

const TARGETED: &str = r#"{"mol":{"geom":"H 0.0 0.0 0.0\nH 0.0 0.0 0.7414\n","charge":0,"mult":1},
                           "task":{"target":"20 kcal/mol"}}"#;

fn spec(json: &str) -> JobSpec {
    JobSpec::from_json(json).expect("spec")
}

/// A planner that proposes whatever its closure makes.
struct Dummy<F> {
    identity: ProviderIdentity,
    make: F,
}

impl<F> Dummy<F> {
    fn new(make: F) -> Self {
        let card = ModelCard {
            schema: MODEL_CARD_SCHEMA.into(),
            model_id: "test.planner/1".into(),
            weights_hash: "0".repeat(64),
            runtime: "test closure".into(),
            training_data: "none".into(),
            validity_domain: vec!["this test".into()],
            out_of_distribution: "not measured".into(),
            fallback_conditions: vec!["never-worse refusal".into(), "planner error".into()],
            deterministic_default: DETERMINISTIC_ID.into(),
            detail_schema: None,
        };
        Self {
            identity: ProviderIdentity {
                id: "test.planner".into(),
                version: "1".into(),
                kind: ProviderKind::External,
                model_card: Some(card.reference().expect("card")),
            },
            make,
        }
    }
}

impl<F> WorkflowPlanner for Dummy<F>
where
    F: Fn(&Ctx, &PlanningRequest<'_>) -> Result<PlanDocument> + Send + Sync,
{
    fn identity(&self) -> &ProviderIdentity {
        &self.identity
    }

    fn plan(&self, ctx: &Ctx, request: &PlanningRequest<'_>) -> Result<PlanDocument> {
        (self.make)(ctx, request)
    }
}

/// The deterministic plan of the default plan's spec pinned to `rung`.
fn pinned_to(ctx: &Ctx, spec: &JobSpec, rung: Rung) -> Result<PlanDocument> {
    let default = crate::plan::deterministic(ctx, spec)?;
    let mut pinned = default.spec.clone();
    rung.apply_to(&mut pinned);
    crate::plan::deterministic(ctx, &pinned)
}

/// Rungs the contract accepts for the targeted job, and one it does not.
fn rungs(spec: &JobSpec) -> (Vec<Rung>, Rung) {
    let default = crate::plan::deterministic(&Ctx::new(), spec).expect("plan");
    let target = default.plan.contract.as_ref().expect("contract").target;
    let class = SpinClass::of(&default.spec);
    let predict = crate::settings::rung_predictor(&default.spec);
    let (inside, outside): (Vec<Rung>, Vec<Rung>) = LADDER
        .iter()
        .filter(|rung| predict(rung).is_finite())
        .partition(|rung| effective_error_for(rung, class) <= target);
    (inside, *outside.first().expect("a rung past the target"))
}

#[test]
fn the_default_is_plan_with_ctx_bit_for_bit() {
    let ctx = Ctx::new();
    for json in [PINNED, TARGETED] {
        let job = spec(json);
        let old = crate::plan::deterministic(&ctx, &job).expect("plan");
        let new = crate::plan::plan_with_ctx(&ctx, &job).expect("plan");
        assert_eq!(new, old);
        let out = recorded(&ctx, &Deterministic::default(), &job).expect("recorded");
        assert_eq!(out.record().outcome, Outcome::Default);
        assert_eq!(out.value(), &old);
        assert_eq!(
            serde_json::to_string(out.value()).unwrap(),
            serde_json::to_string(&old).unwrap()
        );
    }
}

#[test]
fn another_rung_the_contract_accepts_is_accepted() {
    let ctx = Ctx::new();
    let job = spec(TARGETED);
    let default = crate::plan::deterministic(&ctx, &job).expect("plan");
    let (inside, _) = rungs(&job);
    let other = inside
        .iter()
        .copied()
        .find(|rung| {
            let mut applied = default.spec.clone();
            rung.apply_to(&mut applied);
            applied.method != default.spec.method
        })
        .expect("a second rung within the target");
    let planner = Dummy::new(move |ctx: &Ctx, request: &PlanningRequest<'_>| {
        pinned_to(ctx, request.spec, other)
    });
    let out = recorded(&ctx, &planner, &job).expect("recorded");
    assert_eq!(
        out.record().outcome,
        Outcome::Accepted,
        "{:?}",
        out.record()
    );
    assert_ne!(out.value().run_id, default.run_id);
    assert_eq!(
        out.record()
            .deterministic
            .as_ref()
            .expect("default on record")["run_id"],
        default.run_id
    );
}

#[test]
fn a_worse_or_dishonest_plan_is_refused_and_the_default_used() {
    let ctx = Ctx::new();
    let job = spec(TARGETED);
    let default = crate::plan::deterministic(&ctx, &job).expect("plan");
    let (_, past) = rungs(&job);
    // A level the contract's calibration puts past the target.
    let cheap = Dummy::new(move |ctx: &Ctx, request: &PlanningRequest<'_>| {
        pinned_to(ctx, request.spec, past)
    });
    let out = recorded(&ctx, &cheap, &job).expect("recorded");
    assert!(
        matches!(&out.record().outcome, Outcome::Refused { reason } if reason.contains("past the target")),
        "{:?}",
        out.record()
    );
    assert_eq!(out.value(), &default);
    // A plan that is not what its own spec runs.
    let dishonest = Dummy::new(|ctx: &Ctx, request: &PlanningRequest<'_>| {
        let mut plan = crate::plan::deterministic(ctx, request.spec)?;
        plan.cost = CostEstimate::Predicted {
            seconds: 0.0,
            model: "wishful".into(),
            confidence: "none".into(),
        };
        Ok(plan)
    });
    let out = recorded(&ctx, &dishonest, &job).expect("recorded");
    assert!(
        matches!(&out.record().outcome, Outcome::Refused { reason } if reason.contains("its own spec")),
        "{:?}",
        out.record()
    );
    assert_eq!(out.value(), &default);
    // A different question: another molecule.
    let elsewhere = Dummy::new(|ctx: &Ctx, request: &PlanningRequest<'_>| {
        let mut moved = crate::plan::deterministic(ctx, request.spec)?.spec;
        moved.mol.charge = 2;
        crate::plan::deterministic(ctx, &moved)
    });
    let out = recorded(&ctx, &elsewhere, &job).expect("recorded");
    assert!(
        matches!(&out.record().outcome, Outcome::Refused { reason } if reason.contains("only `method`")),
        "{:?}",
        out.record()
    );
    // A pinned job is not re-planned.
    let pinned = spec(PINNED);
    let (inside, _) = rungs(&job);
    let first = inside[0];
    let overrule = Dummy::new(move |ctx: &Ctx, request: &PlanningRequest<'_>| {
        pinned_to(ctx, request.spec, first)
    });
    let out = recorded(&ctx, &overrule, &pinned).expect("recorded");
    assert!(
        matches!(&out.record().outcome, Outcome::Refused { reason } if reason.contains("pins its level")),
        "{:?}",
        out.record()
    );
    assert_eq!(
        out.value(),
        &crate::plan::deterministic(&ctx, &pinned).expect("plan")
    );
}

#[test]
fn a_failing_planner_falls_back() {
    let ctx = Ctx::new();
    let job = spec(TARGETED);
    let failing = Dummy::new(|_: &Ctx, _: &PlanningRequest<'_>| {
        Err(QError::Internal {
            location: "agent".into(),
            message: "timed out".into(),
        })
    });
    let out = recorded(&ctx, &failing, &job).expect("recorded");
    assert!(
        matches!(&out.record().outcome, Outcome::ProviderError { code, .. } if code == "INTERNAL")
    );
    assert_eq!(
        out.value(),
        &crate::plan::deterministic(&ctx, &job).expect("plan")
    );
    let request = PlanningRequest { spec: &job };
    assert!(request.capabilities().expect("manifest")["schema"].is_string());
}
