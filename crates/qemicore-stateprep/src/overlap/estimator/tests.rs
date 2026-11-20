use qemicore_common::QError;
use qemicore_common::provenance::model_card::{MODEL_CARD_SCHEMA, ModelCard};
use qemicore_common::provenance::record::{Outcome, ProviderKind};
use qemicore_tensor::dense::Matrix;

use super::*;
use crate::expansion::Expansion;
use crate::overlap::{Kind, run};

/// The four-site Hubbard chain at half filling, `t = 1`, `U = 4`: small
/// enough to diagonalise, correlated enough that the overlap is not one.
fn hubbard() -> System {
    chain(4, 4.0)
}

/// The open Hubbard chain of `n` sites at half filling, `t = 1`.
fn chain(n: usize, u: f64) -> System {
    let mut one_body = Matrix::zeros(n, n);
    for p in 0..n - 1 {
        one_body.set(p, p + 1, -1.0);
        one_body.set(p + 1, p, -1.0);
    }
    let mut two_body = vec![0.0; n * n * n * n];
    for p in 0..n {
        two_body[((p * n + p) * n + p) * n + p] = u;
    }
    System {
        one_body,
        two_body,
        core_energy: 0.0,
        alpha: n / 2,
        beta: n / 2,
    }
}

/// A Néel trial: alpha on sites 0 and 2, beta on 1 and 3 (bit `2p` is the
/// alpha and bit `2p + 1` the beta spin of site `p`).
fn trial() -> Expansion {
    Expansion::single(4, 0b1001_1001).expect("trial")
}

struct Dummy<F> {
    identity: ProviderIdentity,
    make: F,
}

impl<F> Dummy<F> {
    fn new(make: F) -> Self {
        let card = ModelCard {
            schema: MODEL_CARD_SCHEMA.into(),
            model_id: "test.overlap/1".into(),
            weights_hash: "0".repeat(64),
            runtime: "test closure".into(),
            training_data: "none".into(),
            validity_domain: vec!["this test".into()],
            out_of_distribution: "not measured".into(),
            fallback_conditions: vec!["never-worse refusal".into()],
            deterministic_default: DETERMINISTIC_ID.into(),
            detail_schema: None,
        };
        Self {
            identity: ProviderIdentity {
                id: "test.overlap".into(),
                version: "1".into(),
                kind: ProviderKind::Learned,
                model_card: Some(card.reference().expect("card")),
            },
            make,
        }
    }
}

impl<F> OverlapEstimator for Dummy<F>
where
    F: Fn(&Ctx, &System, &Trial<'_>, &Options) -> Result<Report> + Send + Sync,
{
    fn identity(&self) -> &ProviderIdentity {
        &self.identity
    }

    fn estimate(
        &self,
        ctx: &Ctx,
        system: &System,
        trial: &Trial<'_>,
        options: &Options,
    ) -> Result<Report> {
        (self.make)(ctx, system, trial, options)
    }
}

/// Bounds the tests can trust: the exact ground level, and the exact first
/// excited level of the sector.
fn bounded(ctx: &Ctx, system: &System, trial: &Trial<'_>) -> Options {
    let exact = run(ctx, system, trial, &Options::default()).expect("exact");
    let spectrum = exact.exact.expect("diagonalised");
    Options {
        exact: false,
        ground_lower_bound: Some(spectrum.ground_energy),
        excited_lower_bound: spectrum.excited_energy,
        ..Options::default()
    }
}

#[test]
fn the_default_is_run_bit_for_bit() {
    let ctx = Ctx::new();
    let system = hubbard();
    let state = trial();
    let trial = Trial::Determinants(&state);
    for options in [
        Options::default(),
        Options {
            exact: false,
            ..Options::default()
        },
        bounded(&ctx, &system, &trial),
    ] {
        let old = run(&ctx, &system, &trial, &options).expect("run");
        let new = Deterministic::default()
            .estimate(&ctx, &system, &trial, &options)
            .expect("estimate");
        assert_eq!(new, old);
        assert_eq!(new.energy.to_bits(), old.energy.to_bits());
        let out =
            recorded(&ctx, &Deterministic::default(), &system, &trial, &options).expect("recorded");
        assert_eq!(out.record().outcome, Outcome::Default);
        assert_eq!(out.value(), &old);
    }
}

#[test]
fn an_estimate_where_there_was_none_is_accepted() {
    let ctx = Ctx::new();
    let system = hubbard();
    let state = trial();
    let trial = Trial::Determinants(&state);
    let options = Options {
        exact: false,
        ..Options::default()
    };
    let guesser = Dummy::new(
        |ctx: &Ctx, system: &System, trial: &Trial<'_>, options: &Options| {
            let mut report = run(ctx, system, trial, options)?;
            report.estimate = Some(0.5);
            report.qpe = Some(repetitions(0.5, Kind::Estimate, options.confidence)?);
            Ok(report)
        },
    );
    let out = recorded(&ctx, &guesser, &system, &trial, &options).expect("recorded");
    assert_eq!(
        out.record().outcome,
        Outcome::Accepted,
        "{:?}",
        out.record()
    );
    assert_eq!(out.value().estimate, Some(0.5));
    assert_eq!(out.value().qpe.expect("qpe").kind, Kind::Estimate);
    let overridden = out
        .record()
        .deterministic
        .as_ref()
        .expect("default on record");
    assert!(overridden["estimate"].is_null());
}

#[test]
fn a_claimed_figure_or_an_estimate_below_a_bound_is_refused() {
    let ctx = Ctx::new();
    let system = hubbard();
    let state = trial();
    let trial = Trial::Determinants(&state);
    // Claiming a better exact overlap than the diagonalisation found.
    let flatterer = Dummy::new(
        |ctx: &Ctx, system: &System, trial: &Trial<'_>, options: &Options| {
            let mut report = run(ctx, system, trial, options)?;
            if let Some(exact) = report.exact.as_mut() {
                exact.overlap = 0.99;
            }
            Ok(report)
        },
    );
    let options = Options::default();
    let out = recorded(&ctx, &flatterer, &system, &trial, &options).expect("recorded");
    assert!(
        matches!(&out.record().outcome, Outcome::Refused { reason } if reason.contains("only supply an estimate"))
    );
    assert_eq!(
        out.value(),
        &run(&ctx, &system, &trial, &options).expect("run")
    );
    // An estimate below what the bounds prove, on the two-site chain at
    // weak coupling, whose uncorrelated ground state has positive bounds.
    let system = chain(2, 1.0);
    let bonding = Expansion::new(
        2,
        vec![(0b0011, 0.5), (0b1001, 0.5), (0b0110, -0.5), (0b1100, 0.5)],
    )
    .expect("bonding");
    let trial = Trial::Determinants(&bonding);
    let options = bounded(&ctx, &system, &trial);
    let reference = run(&ctx, &system, &trial, &options).expect("run");
    let proven = reference
        .eckart_bound
        .expect("eckart")
        .max(reference.variance_bound.unwrap_or(0.0));
    assert!(
        proven > 0.0,
        "the trial must have a positive bound for this test: {reference:?}"
    );
    let pessimist = Dummy::new(
        move |ctx: &Ctx, system: &System, trial: &Trial<'_>, options: &Options| {
            let mut report = run(ctx, system, trial, options)?;
            report.estimate = Some(proven / 2.0);
            Ok(report)
        },
    );
    let out = recorded(&ctx, &pessimist, &system, &trial, &options).expect("recorded");
    assert!(
        matches!(&out.record().outcome, Outcome::Refused { reason } if reason.contains("proven lower bound")),
        "{:?}",
        out.record()
    );
    assert_eq!(out.value(), &reference);
    assert!(out.record().proposal.is_some());
}

#[test]
fn a_failing_estimator_falls_back() {
    let ctx = Ctx::new();
    let system = hubbard();
    let state = trial();
    let trial = Trial::Determinants(&state);
    let failing = Dummy::new(|_: &Ctx, _: &System, _: &Trial<'_>, _: &Options| {
        Err(QError::Numeric {
            operation: "dummy".into(),
            message: "out of distribution".into(),
        })
    });
    let options = Options::default();
    let out = recorded(&ctx, &failing, &system, &trial, &options).expect("recorded");
    assert!(
        matches!(&out.record().outcome, Outcome::ProviderError { code, .. } if code == "NUMERIC")
    );
    assert_eq!(
        out.value(),
        &run(&ctx, &system, &trial, &options).expect("run")
    );
}

#[test]
fn an_estimate_interval_must_hold_the_estimate() {
    let ctx = Ctx::new();
    let system = hubbard();
    let state = trial();
    let trial = Trial::Determinants(&state);
    let options = Options {
        exact: false,
        ..Options::default()
    };
    let with = |interval: [f64; 2]| {
        Dummy::new(
            move |ctx: &Ctx, system: &System, trial: &Trial<'_>, options: &Options| {
                let mut report = run(ctx, system, trial, options)?;
                report.estimate = Some(0.5);
                report.estimate_interval = Some(interval);
                report.qpe = Some(repetitions(0.5, Kind::Estimate, options.confidence)?);
                Ok(report)
            },
        )
    };
    let out = recorded(&ctx, &with([0.3, 0.7]), &system, &trial, &options).expect("recorded");
    assert_eq!(out.record().outcome, Outcome::Accepted);
    assert_eq!(out.value().estimate_interval, Some([0.3, 0.7]));
    assert_eq!(
        out.record().decision["estimate_interval"],
        json!([0.3, 0.7])
    );
    for bad in [[0.6, 0.9], [-0.1, 0.7], [0.3, 1.2]] {
        let out = recorded(&ctx, &with(bad), &system, &trial, &options).expect("recorded");
        assert!(
            matches!(out.record().outcome, Outcome::Refused { .. }),
            "{bad:?}: {:?}",
            out.record().outcome
        );
        assert_eq!(out.value().estimate_interval, None);
    }
}

#[test]
fn an_interval_reaching_below_a_proven_bound_is_refused() {
    let ctx = Ctx::new();
    // The two-site chain at weak coupling, whose uncorrelated ground state
    // has positive bounds (as in the test above).
    let system = chain(2, 1.0);
    let bonding = Expansion::new(
        2,
        vec![(0b0011, 0.5), (0b1001, 0.5), (0b0110, -0.5), (0b1100, 0.5)],
    )
    .expect("bonding");
    let trial = Trial::Determinants(&bonding);
    let options = bounded(&ctx, &system, &trial);
    let default = run(&ctx, &system, &trial, &options).expect("run");
    let bound = match (default.eckart_bound, default.variance_bound) {
        (Some(a), Some(b)) => a.max(b),
        (a, b) => a.or(b).expect("a proven bound"),
    };
    assert!(bound > 0.0 && bound < 1.0, "bound {bound}");
    let estimate = 0.5 * (bound + 1.0);
    let with = move |lower: f64| {
        Dummy::new(
            move |ctx: &Ctx, system: &System, trial: &Trial<'_>, options: &Options| {
                let mut report = run(ctx, system, trial, options)?;
                report.estimate = Some(estimate);
                report.estimate_interval = Some([lower, 1.0]);
                report.qpe = match crate::overlap::best(&report) {
                    Some((value, kind)) if value > 0.0 => {
                        Some(repetitions(value, kind, options.confidence)?)
                    }
                    _ => None,
                };
                Ok(report)
            },
        )
    };
    // At the bound the interval claims nothing the analysis ruled out.
    let out = recorded(&ctx, &with(bound), &system, &trial, &options).expect("recorded");
    assert_eq!(
        out.record().outcome,
        Outcome::Accepted,
        "{:?}",
        out.record()
    );
    // Below it, the interval contradicts the proof though the estimate does not.
    let out = recorded(&ctx, &with(0.5 * bound), &system, &trial, &options).expect("recorded");
    match &out.record().outcome {
        Outcome::Refused { reason } => assert!(reason.contains("proven lower bound"), "{reason}"),
        other => panic!("expected a refusal, got {other:?}"),
    }
    assert_eq!(out.value(), &default);
}
