use qemicore_common::provenance::model_card::{MODEL_CARD_SCHEMA, ModelCard};
use qemicore_common::provenance::record::{Outcome, ProviderKind};
use qemicore_common::schema::result::Status;
use qemicore_corr::active::selector::{
    self, Request as SelectionRequest, Selection, SelectionInputs,
};
use qemicore_scf::guess::InitialGuess;
use qemicore_scf::guess::provider::{Deterministic, Guess, GuessInputs};

use super::*;
use crate::planner::{Proposal, Proposed};
use serde_json::json;

const WATER: &str = "O 0.0 0.0 0.0\nH 0.0 0.757 0.587\nH 0.0 -0.757 0.587\n";

fn job(task: &str) -> JobSpec {
    let json = format!(
        r#"{{"mol":{{"geom":{geom},"charge":0,"mult":1}},"method":{{"method":"RHF","basis":"STO-3G"}},"task":{task}}}"#,
        geom = serde_json::to_string(WATER).expect("geometry"),
    );
    JobSpec::from_json(&json).expect("job")
}

fn card(id: &str) -> ModelCard {
    ModelCard {
        schema: MODEL_CARD_SCHEMA.into(),
        model_id: format!("{id}/1"),
        weights_hash: "0".repeat(64),
        runtime: "a test".into(),
        training_data: "none".into(),
        validity_domain: vec!["this test".into()],
        out_of_distribution: "not measured".into(),
        fallback_conditions: vec!["never-worse refusal".into()],
        deterministic_default: "the site's".into(),
        detail_schema: None,
    }
}

fn external(id: &str) -> ProviderIdentity {
    ProviderIdentity {
        id: id.into(),
        version: "1".into(),
        kind: ProviderKind::External,
        model_card: Some(card(id).reference().expect("card")),
    }
}

/// The core-Hamiltonian guess, proposed by an outside provider.
struct CoreGuess(ProviderIdentity);

impl InitialGuessProvider for CoreGuess {
    fn identity(&self) -> &ProviderIdentity {
        &self.0
    }

    fn propose(&self, ctx: &Ctx, inputs: &GuessInputs<'_>) -> Result<Guess> {
        Deterministic::new(InitialGuess::Core).propose(ctx, inputs)
    }
}

/// The natural-orbital rule, proposed by an outside selector whatever rule
/// the job asked for.
struct NaturalSelector(ProviderIdentity);

impl ActiveSpaceSelector for NaturalSelector {
    fn identity(&self) -> &ProviderIdentity {
        &self.0
    }

    fn select(
        &self,
        ctx: &Ctx,
        inputs: &SelectionInputs<'_>,
        request: &SelectionRequest,
    ) -> Result<Selection> {
        let natural = SelectionRequest {
            rule: selector::Rule::Natural,
            ..request.clone()
        };
        selector::Deterministic::default().select(ctx, inputs, &natural)
    }
}

fn guess_provider() -> Providers {
    let identity = external("test.core-guess");
    let name = external_name(&identity);
    Providers {
        initial_guess: Some(
            Named::new(
                name,
                Arc::new(CoreGuess(identity)) as Arc<dyn InitialGuessProvider>,
            )
            .expect("name"),
        ),
        ..Providers::none()
    }
}

#[test]
fn a_job_naming_a_provider_no_entry_point_installed_is_refused() {
    let mut spec = job(r#"{"prop":"energy"}"#);
    spec.task.providers = Some(ProvidersSpec {
        initial_guess: Some("learned:v1".into()),
        ..ProvidersSpec::default()
    });
    let error = crate::execute(&Ctx::new(), &spec).expect_err("refused");
    assert_eq!(error.code(), "UNSUPPORTED", "{error}");
    assert!(error.to_string().contains("learned:v1"), "{error}");
}

#[test]
fn the_default_spelled_out_is_the_job_without_it() {
    let plain = job(r#"{"prop":"energy"}"#);
    let mut spelled = plain.clone();
    spelled.task.providers = Some(ProvidersSpec {
        initial_guess: Some("default".into()),
        planner: Some("default".into()),
        ..ProvidersSpec::default()
    });
    let a = crate::settings::canonical_spec(&plain).expect("plain");
    let b = crate::settings::canonical_spec(&spelled).expect("spelled");
    assert_eq!(a, b);
    assert!(b.task.providers.is_none());
}

#[test]
fn an_injected_guess_is_named_in_the_job_and_recorded_in_the_result() {
    let ctx = Ctx::new();
    let spec = job(r#"{"prop":"energy"}"#);
    let plain = crate::execute(&ctx, &spec).expect("plain");
    let providers = guess_provider();
    let guided = crate::execute_with(&ctx, &spec, &providers).expect("guided");
    assert_eq!(guided.status, Status::Ok, "{:?}", guided.error);
    assert_ne!(
        guided.run.id, plain.run.id,
        "who decided is part of the job"
    );
    assert_eq!(guided.decisions.len(), 1, "{:#?}", guided.decisions);
    let decision = &guided.decisions[0];
    assert_eq!(decision.site, DecisionSite::InitialGuess);
    assert_eq!(decision.outcome, Outcome::Accepted);
    assert_eq!(decision.provider.id, "test.core-guess");
    // Another start, the same state.
    assert!((guided.energy.total - plain.energy.total).abs() < 1e-9);
    assert!(plain.decisions.is_empty());
    // And the same job again is the same run.
    let again = crate::execute_with(&ctx, &spec, &providers).expect("again");
    assert_eq!(again.run.id, guided.run.id);
    assert_eq!(again.energy.total.to_bits(), guided.energy.total.to_bits());
}

#[test]
fn a_provider_naming_the_default_guess_runs_the_default_bit_for_bit() {
    let ctx = Ctx::new();
    let spec = job(r#"{"prop":"energy"}"#);
    let plain = crate::execute(&ctx, &spec).expect("plain");
    let default = Deterministic::new(InitialGuess::Sad);
    let name = external_name(default.identity());
    let providers = Providers {
        initial_guess: Some(
            Named::new(name, Arc::new(default) as Arc<dyn InitialGuessProvider>).expect("name"),
        ),
        ..Providers::none()
    };
    let guided = crate::execute_with(&ctx, &spec, &providers).expect("guided");
    assert_eq!(guided.decisions[0].outcome, Outcome::Default);
    assert_eq!(guided.energy.total.to_bits(), plain.energy.total.to_bits());
    assert_eq!(guided.diag.iterations, plain.diag.iterations);
}

#[test]
fn a_site_the_route_does_not_consult_is_refused_by_name() {
    let ctx = Ctx::new();
    let providers = guess_provider();
    for task in [
        r#"{"prop":"frequencies"}"#,
        r#"{"prop":"optimize"}"#,
        r#"{"prop":"gradient"}"#,
    ] {
        let error = crate::execute_with(&ctx, &job(task), &providers).expect_err(task);
        assert_eq!(error.code(), "UNSUPPORTED", "{task}: {error}");
        assert!(error.to_string().contains("initial_guess"), "{error}");
    }
    let mut spec = job(r#"{"prop":"energy"}"#);
    spec.task.providers = Some(ProvidersSpec {
        overlap: Some("learned:v1".into()),
        ..ProvidersSpec::default()
    });
    let error = crate::plan_with_ctx(&ctx, &spec).expect_err("overlap");
    assert!(error.to_string().contains("overlap"), "{error}");
    spec.task.providers = Some(ProvidersSpec {
        initial_guess: Some("sad".into()),
        ..ProvidersSpec::default()
    });
    let error = crate::plan_with_ctx(&ctx, &spec).expect_err("spelling");
    assert_eq!(error.code(), "INVALID_INPUT", "{error}");
}

#[test]
fn a_job_naming_another_provider_than_the_injected_one_is_refused() {
    let mut spec = job(r#"{"prop":"energy"}"#);
    spec.task.providers = Some(ProvidersSpec {
        initial_guess: Some("learned:v1".into()),
        ..ProvidersSpec::default()
    });
    let error = crate::execute_with(&Ctx::new(), &spec, &guess_provider()).expect_err("conflict");
    assert_eq!(error.code(), "INVALID_INPUT", "{error}");
}

#[test]
fn an_injected_selector_decides_the_active_space() {
    let ctx = Ctx::new();
    let spec = job(r#"{"prop":"resource","active_space":{"electrons":4,"orbitals":4}}"#);
    let identity = external("test.natural-selector");
    let providers = Providers {
        active_space: Some(
            Named::new(
                external_name(&identity),
                Arc::new(NaturalSelector(identity)) as Arc<dyn ActiveSpaceSelector>,
            )
            .expect("name"),
        ),
        ..Providers::none()
    };
    let result = crate::execute_with(&ctx, &spec, &providers).expect("run");
    assert_eq!(result.status, Status::Ok, "{:?}", result.error);
    let decisions: Vec<_> = result
        .decisions
        .iter()
        .filter(|d| d.site == DecisionSite::ActiveSpace)
        .collect();
    assert_eq!(decisions.len(), 1, "{:#?}", result.decisions);
    // The natural orbitals hold the reference determinant and have the
    // window's size: accepted.
    assert_eq!(decisions[0].outcome, Outcome::Accepted);
    assert!(decisions[0].deterministic.is_some());
}

#[test]
fn an_accepted_planner_runs_its_level_and_a_refused_one_the_contract() {
    let ctx = Ctx::new();
    let spec = JobSpec::from_json(
        r#"{"mol":{"geom":"H 0.0 0.0 0.0\nH 0.0 0.0 0.7414\n","charge":0,"mult":1},
            "task":{"target":"20 kcal/mol"}}"#,
    )
    .expect("job");
    let default = crate::plan_with_ctx(&ctx, &spec).expect("plan");
    let proposed = |method: &str, basis: &str| {
        let identity = external("test.agent");
        Providers {
            planner: Some(
                Named::new(
                    external_name(&identity),
                    Arc::new(Proposed::new(
                        identity,
                        Proposal {
                            method: method.into(),
                            basis: basis.into(),
                            functional: None,
                        },
                    )) as Arc<dyn WorkflowPlanner>,
                )
                .expect("name"),
            ),
            ..Providers::none()
        }
    };
    // A level the contract would not accept: refused, the contract's runs.
    let refused = crate::execute_with(&ctx, &spec, &proposed("HF", "STO-3G")).expect("refused run");
    assert_eq!(refused.decisions.len(), 1, "{:#?}", refused.decisions);
    assert!(matches!(
        refused.decisions[0].outcome,
        Outcome::Refused { .. }
    ));
    assert_eq!(refused.plan.level, default.plan.level);
    // The contract's own level, proposed: accepted, and the same level runs.
    let (method, basis) = default
        .plan
        .level
        .split_once('/')
        .expect("level is method/basis");
    let accepted =
        crate::execute_with(&ctx, &spec, &proposed(method, basis)).expect("accepted run");
    assert_eq!(accepted.decisions[0].outcome, Outcome::Accepted);
    assert_eq!(accepted.plan.level, default.plan.level);
}

#[test]
fn an_accepted_planner_with_another_level_runs_that_level() {
    use crate::contract::{LADDER, SpinClass, effective_error_for};
    let ctx = Ctx::new();
    let spec = JobSpec::from_json(
        r#"{"mol":{"geom":"H 0.0 0.0 0.0\nH 0.0 0.0 0.7414\n","charge":0,"mult":1},
            "task":{"target":"20 kcal/mol"}}"#,
    )
    .expect("job");
    let default = crate::plan_with_ctx(&ctx, &spec).expect("plan");
    let target = default.plan.contract.as_ref().expect("contract").target;
    let class = SpinClass::of(&default.spec);
    let predict = crate::settings::rung_predictor(&default.spec);
    // The cheapest other rung the contract would accept.
    let mut inside: Vec<_> = LADDER
        .iter()
        .filter(|rung| predict(rung).is_finite() && effective_error_for(rung, class) <= target)
        .filter(|rung| {
            let mut applied = default.spec.clone();
            rung.apply_to(&mut applied);
            applied.method != default.spec.method
        })
        .collect();
    inside.sort_by(|a, b| predict(a).total_cmp(&predict(b)));
    let other = inside.first().expect("a second rung within the target");
    let mut applied = default.spec.clone();
    other.apply_to(&mut applied);
    let identity = external("test.agent");
    let providers = Providers {
        planner: Some(
            Named::new(
                external_name(&identity),
                Arc::new(Proposed::new(
                    identity,
                    Proposal {
                        method: applied.method.method.clone(),
                        basis: applied.method.basis.clone(),
                        functional: (!applied.method.functional.is_empty())
                            .then(|| applied.method.functional.clone()),
                    },
                )) as Arc<dyn WorkflowPlanner>,
            )
            .expect("name"),
        ),
        ..Providers::none()
    };
    let result = crate::execute_with(&ctx, &spec, &providers).expect("run");
    assert_eq!(result.status, Status::Ok, "{:?}", result.error);
    assert_eq!(result.decisions.len(), 1, "{:#?}", result.decisions);
    assert_eq!(result.decisions[0].outcome, Outcome::Accepted);
    assert_ne!(result.plan.level, default.plan.level);
    assert_eq!(
        result.decisions[0].decision["level"],
        serde_json::json!(result.plan.level)
    );
}

#[test]
fn a_refused_provider_comes_with_the_member_to_drop() {
    let mut spec = job(r#"{"prop":"frequencies"}"#);
    spec.task.providers = Some(ProvidersSpec {
        initial_guess: Some("learned:v1".into()),
        ..ProvidersSpec::default()
    });
    let error = crate::plan_with_ctx(&Ctx::new(), &spec).expect_err("refused");
    let ways = crate::remediation::for_error(&error, &spec);
    let patch = serde_json::to_value(&ways[0]).expect("json");
    assert_eq!(
        patch["action"]["patch"][0]["path"], "/task/providers/initial_guess",
        "{patch}"
    );
    let mut fixed = spec.clone();
    fixed.task.providers = None;
    assert!(crate::plan_with_ctx(&Ctx::new(), &fixed).is_ok());
}

/// The default analysis, proposed under an outside estimator's name.
struct DefaultOverlap(ProviderIdentity);

impl OverlapEstimator for DefaultOverlap {
    fn identity(&self) -> &ProviderIdentity {
        &self.0
    }

    fn estimate(
        &self,
        ctx: &Ctx,
        system: &qemicore_stateprep::System,
        trial: &qemicore_stateprep::overlap::Trial<'_>,
        options: &qemicore_stateprep::overlap::Options,
    ) -> Result<qemicore_stateprep::overlap::Report> {
        qemicore_stateprep::overlap::run(ctx, system, trial, options)
    }
}

#[test]
fn a_prepare_request_names_its_overlap_estimator() {
    const H2: &str = include_str!("../../../qemicore-interop/tests/fixtures/h2_sto3g.fcidump");
    let request = |provider: Option<&str>| {
        let mut overlap = json!({"exact": true});
        if let Some(name) = provider {
            overlap["provider"] = json!(name);
        }
        crate::quantum::parse(
            &json!({"schema": crate::quantum::REQUEST_SCHEMA, "task": {
                "verb": "prepare",
                "hamiltonian": {"format": "fcidump", "text": H2},
                "state": {"kind": "hf"},
                "overlap": overlap
            }})
            .to_string(),
        )
        .expect("a request")
    };
    let ctx = Ctx::new();
    let plain = crate::quantum::execute(&ctx, &request(None)).expect("plain");
    assert!(plain.decisions.is_empty());
    // `default` spelled out is the request without it.
    let spelled = crate::quantum::execute(&ctx, &request(Some("default"))).expect("default");
    assert_eq!(spelled.content_hash, plain.content_hash);
    // A name no entry point installed is a failed result, by name.
    let missing = crate::quantum::execute(&ctx, &request(Some("learned:v1"))).expect("failed");
    assert_eq!(missing.error_code, Some("UNSUPPORTED"));
    let identity = external("test.overlap");
    let name = external_name(&identity);
    let providers = Providers {
        overlap: Some(
            Named::new(
                name.clone(),
                Arc::new(DefaultOverlap(identity)) as Arc<dyn OverlapEstimator>,
            )
            .expect("name"),
        ),
        ..Providers::none()
    };
    let decided =
        crate::quantum::execute_with(&ctx, &request(Some(&name)), &providers).expect("decided");
    assert_eq!(decided.error, None);
    assert_ne!(
        decided.content_hash, plain.content_hash,
        "the name is in the identity"
    );
    assert_eq!(decided.decisions.len(), 1);
    assert_eq!(decided.decisions[0].site, DecisionSite::Overlap);
    assert_eq!(decided.decisions[0].outcome, Outcome::Accepted);
}

/// A provider built from a weights file folds the weights' hash into the
/// cache key: two files of one name are two keys, each reused by itself;
/// the run id is the job's; without weights the key is the plain one.
#[test]
fn weights_read_from_a_file_are_in_the_cache_key_and_not_the_run_id() {
    use crate::store::{CacheKey, SqliteStore, execute_cached_providers};
    let ctx = Ctx::new();
    let spec = job(r#"{"prop":"energy"}"#);
    let identity = external("test.core-guess");
    let name = external_name(&identity);
    let named = |hash: Option<&str>| {
        let named = Named::new(
            name.clone(),
            Arc::new(CoreGuess(identity.clone())) as Arc<dyn InitialGuessProvider>,
        )
        .expect("name");
        Providers {
            initial_guess: Some(match hash {
                Some(hash) => named.with_weights_hash(hash),
                None => named,
            }),
            ..Providers::none()
        }
    };
    let mut written = spec.clone();
    name_into(&mut written, &named(None)).expect("named");
    let plain = CacheKey::of(&written).expect("key");
    let key_under =
        |providers: &Providers| scoped(providers, || CacheKey::of(&written).expect("key"));
    assert_eq!(key_under(&named(None)), plain, "no weights, no change");
    let (a, b) = (key_under(&named(Some("aa"))), key_under(&named(Some("bb"))));
    assert_ne!(a, plain);
    assert_ne!(a, b);
    assert_eq!(a.spec_hash.get(..8), plain.spec_hash.get(..8));
    assert_eq!(a, key_under(&named(Some("aa"))), "deterministic");

    let mut store = SqliteStore::in_memory().expect("store");
    let first =
        execute_cached_providers(&ctx, &spec, Some(&mut store), &named(Some("aa"))).expect("first");
    assert!(!first.run.cached);
    let again =
        execute_cached_providers(&ctx, &spec, Some(&mut store), &named(Some("aa"))).expect("again");
    assert!(again.run.cached, "the same weights reuse their entry");
    let other =
        execute_cached_providers(&ctx, &spec, Some(&mut store), &named(Some("bb"))).expect("other");
    assert!(
        !other.run.cached,
        "other weights of one name are another calculation"
    );
    assert_eq!(other.run.id, first.run.id, "the run id is the job's");
    assert_eq!(store.len().expect("len"), 2);
}
