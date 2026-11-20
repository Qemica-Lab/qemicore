#![allow(clippy::float_cmp)] // The toy decisions are exact values, compared exactly.

use super::*;
use crate::provenance::model_card::ModelCard;

/// A toy site: a proposal is never worse when it is no larger than the default.
struct NoLarger;

impl Judge<f64> for NoLarger {
    fn never_worse(&self, proposal: &f64, deterministic: Option<&f64>) -> Result<Verdict> {
        Ok(match deterministic {
            Some(d) if proposal <= d => Verdict::Accept,
            Some(d) => Verdict::Refuse(format!("{proposal} exceeds the default's {d}")),
            None => Verdict::Refuse("nothing to compare against".into()),
        })
    }

    fn summary(&self, value: &f64) -> Value {
        Value::from(*value)
    }
}

fn card() -> ModelCard {
    ModelCard {
        schema: crate::provenance::model_card::MODEL_CARD_SCHEMA.into(),
        model_id: "toy/1".into(),
        weights_hash: "0".repeat(64),
        runtime: "none".into(),
        training_data: "none".into(),
        validity_domain: vec!["tests only".into()],
        out_of_distribution: "not measured".into(),
        fallback_conditions: vec!["any".into()],
        deterministic_default: "toy.default".into(),
        detail_schema: None,
    }
}

fn learned() -> ProviderIdentity {
    ProviderIdentity {
        id: "toy.learned".into(),
        version: "1".into(),
        kind: ProviderKind::Learned,
        model_card: Some(card().reference().unwrap()),
    }
}

fn boundary<'a>(provider: &'a ProviderIdentity, default: &'a ProviderIdentity) -> Boundary<'a> {
    Boundary {
        site: DecisionSite::InitialGuess,
        provider,
        default,
        input_hash: InputHash::new(DecisionSite::InitialGuess).count(1).finish(),
    }
}

#[test]
fn the_default_runs_alone_and_says_so() {
    let default = ProviderIdentity::deterministic("toy.default");
    let ctx = Ctx::new();
    let out = decide(
        &ctx,
        &boundary(&default, &default),
        &NoLarger,
        |_| panic!("the default is not proposed against itself"),
        |_| Ok(2.0),
    )
    .unwrap();
    assert_eq!(*out.value(), 2.0);
    assert_eq!(out.record().outcome, Outcome::Default);
    assert!(out.record().proposal.is_none() && out.record().deterministic.is_none());
}

#[test]
fn an_accepted_proposal_keeps_what_it_overrode() {
    let default = ProviderIdentity::deterministic("toy.default");
    let provider = learned();
    let out = decide(
        &Ctx::new(),
        &boundary(&provider, &default),
        &NoLarger,
        |_| Ok(1.0),
        |_| Ok(2.0),
    )
    .unwrap();
    assert_eq!(*out.value(), 1.0);
    assert_eq!(out.record().outcome, Outcome::Accepted);
    assert_eq!(out.record().deterministic, Some(Value::from(2.0)));
}

#[test]
fn a_worse_proposal_is_refused_and_the_default_used() {
    let default = ProviderIdentity::deterministic("toy.default");
    let provider = learned();
    let out = decide(
        &Ctx::new(),
        &boundary(&provider, &default),
        &NoLarger,
        |_| Ok(3.0),
        |_| Ok(2.0),
    )
    .unwrap();
    assert_eq!(*out.value(), 2.0);
    assert!(
        matches!(&out.record().outcome, Outcome::Refused { reason } if reason.contains("exceeds"))
    );
    assert_eq!(out.record().proposal, Some(Value::from(3.0)));
    // The record round-trips through its serialised form.
    let text = serde_json::to_string(out.record()).unwrap();
    assert!(text.contains("\"outcome\":{\"kind\":\"refused\""));
    let back: DecisionRecord = serde_json::from_str(&text).unwrap();
    assert_eq!(&back, out.record());
}

#[test]
fn a_provider_error_falls_back_but_a_cancellation_does_not() {
    let default = ProviderIdentity::deterministic("toy.default");
    let provider = learned();
    let out = decide(
        &Ctx::new(),
        &boundary(&provider, &default),
        &NoLarger,
        |_| {
            Err(QError::Numeric {
                operation: "toy".into(),
                message: "diverged".into(),
            })
        },
        |_| Ok(2.0),
    )
    .unwrap();
    assert_eq!(*out.value(), 2.0);
    assert!(
        matches!(&out.record().outcome, Outcome::ProviderError { code, .. } if code == "NUMERIC")
    );
    let cancelled = decide(
        &Ctx::new(),
        &boundary(&provider, &default),
        &NoLarger,
        |ctx: &Ctx| {
            Err(QError::Cancelled {
                stage: ctx.scope().into(),
            })
        },
        |_| Ok(2.0),
    );
    assert!(matches!(cancelled, Err(QError::Cancelled { .. })));
}

#[test]
fn a_learned_provider_without_a_card_is_not_consulted() {
    let default = ProviderIdentity::deterministic("toy.default");
    let mut provider = learned();
    provider.model_card = None;
    let out = decide(
        &Ctx::new(),
        &boundary(&provider, &default),
        &NoLarger,
        |_| panic!("an uncarded model must not run"),
        |_| Ok(2.0),
    )
    .unwrap();
    assert!(
        matches!(&out.record().outcome, Outcome::Refused { reason } if reason.contains("model card"))
    );
    let learned_default = learned();
    assert!(
        decide(
            &Ctx::new(),
            &boundary(&provider, &learned_default),
            &NoLarger,
            |_| Ok(1.0),
            |_| Ok(2.0),
        )
        .is_err()
    );
}

#[test]
fn input_hashes_separate_types_sites_and_signed_zero_not() {
    let a = InputHash::new(DecisionSite::Overlap)
        .floats(&[0.0, 1.0])
        .finish();
    let b = InputHash::new(DecisionSite::Overlap)
        .floats(&[-0.0, 1.0])
        .finish();
    assert_eq!(a, b);
    let c = InputHash::new(DecisionSite::ActiveSpace)
        .floats(&[0.0, 1.0])
        .finish();
    assert_ne!(a, c);
    let d = InputHash::new(DecisionSite::Overlap).text("1").finish();
    let e = InputHash::new(DecisionSite::Overlap).count(1).finish();
    assert_ne!(d, e);
}

#[test]
fn a_card_reference_hashes_the_whole_card() {
    let one = card().reference().unwrap();
    let mut other = card();
    other.out_of_distribution = "measured on three probes".into();
    let two = other.reference().unwrap();
    assert_eq!(one.weights_hash, two.weights_hash);
    assert_ne!(one.card_hash, two.card_hash);
}
