//! The consultation's branches, on a rung trained on a closed-form
//! correction (a Morse curve against its harmonic expansion), with the
//! contract's real ladder and a cost model written here.
#![allow(clippy::float_cmp)]

use qemicore_common::ctx::Ctx;
use qemicore_uq::learned::calibrate::{self, Domain};
use qemicore_uq::learned::descriptor::Contract;
use qemicore_uq::learned::gp::{self, Hyper};
use qemicore_uq::learned::kernel::Kernel;
use qemicore_uq::learned::train::{self, Record, TrainingSet};
use qemicore_uq::learned::{LearnedRung, exchange};

use super::{Candidate, Ordinary, Outcome, Request, consult, key, ladder_level};
use crate::contract::{Rung, SpinClass, effective_error_for, selection_of};

const CLOSED: Option<SpinClass> = Some(SpinClass::ClosedShell);

fn delta(r: f64) -> f64 {
    let (depth, stiffness, minimum) = (0.22, 1.2, 1.75);
    let e: f64 = (-stiffness * (r - minimum)).exp();
    depth * (1.0 - e) * (1.0 - e) - depth * stiffness * stiffness * (r - minimum) * (r - minimum)
}

fn rung(low: &str, high: &str) -> qemicore_uq::learned::LearnedRung {
    #[allow(clippy::cast_precision_loss)]
    let records = (0..48)
        .map(|i| {
            let r = 1.5 + 0.5 * (0.5 + 0.618_033_988_749_895 * f64::from(i)).fract();
            Record {
                id: format!("r{i}"),
                features: vec![r],
                low: 0.0,
                high: delta(r),
                gradients: None,
                elements: vec![1, 9],
                atoms: 2,
            }
        })
        .collect();
    let set = TrainingSet {
        domain: Domain {
            dataset: "morse-harmonic".into(),
            engine: "test".into(),
            low_level: low.into(),
            high_level: high.into(),
            system_class: "a diatomic, closed form".into(),
        },
        descriptor: Contract {
            name: "bond-length".into(),
            version: 1,
            length: 1,
        },
        records,
    };
    let settings = train::Settings {
        held_out_fraction: 0.5,
        gradients: false,
        ..train::Settings::default()
    };
    train::run(&Ctx::new(), &set, &settings).expect("train")
}

fn candidate() -> Candidate {
    Candidate::new(rung("RHF/cc-pVDZ", "MP2/cc-pVDZ")).expect("ladder levels")
}

/// Seconds by level: the low level costs `low`, MP2/cc-pVDZ two.
fn costs(low: f64) -> impl Fn(&Rung) -> f64 {
    move |rung: &Rung| match key(rung).as_str() {
        "RHF/cc-pVDZ" => low,
        "MP2/cc-pVDZ" => 2.0,
        _ => 100.0,
    }
}

fn high() -> Rung {
    ladder_level("MP2/cc-pVDZ").expect("a ladder level")
}

fn request<'a>(features: Option<&'a [f64]>, elements: &'a [u8], target: f64) -> Request<'a> {
    Request {
        features,
        elements,
        class: CLOSED,
        target,
        budget: None,
    }
}

fn half_width(candidate: &Candidate) -> f64 {
    candidate
        .rung
        .predict(&[1.8])
        .expect("verdict")
        .correction()
        .expect("inside")
        .half_width
}

#[test]
fn levels_are_ladder_keys_and_must_differ() {
    assert_eq!(key(&high()), "MP2/cc-pVDZ");
    assert!(ladder_level("HF/STO-3G").is_none());
    assert!(Candidate::new(rung("HF/STO-3G", "MP2/cc-pVDZ")).is_err());
    assert!(Candidate::new(rung("MP2/cc-pVDZ", "MP2/cc-pVDZ")).is_err());
}

#[test]
#[allow(clippy::too_many_lines, reason = "one assertion block per outcome")]
fn each_outcome_from_its_condition() {
    let candidate = candidate();
    let base = effective_error_for(&high(), CLOSED);
    let target = base + 0.01;
    let predict = costs(1.0);
    let selection = selection_of(CLOSED, high(), target, None, &predict).expect("selection");
    let ordinary = Ordinary::Chosen(&selection);
    let elements = [1, 9];
    let inside = [1.8];
    let outcome =
        |request: &Request<'_>, ordinary: Ordinary<'_>, predict: &dyn Fn(&Rung) -> f64| {
            consult(&candidate, request, ordinary, predict)
                .expect("consult")
                .outcome
        };

    let chosen = consult(
        &candidate,
        &request(Some(&inside), &elements, target),
        ordinary,
        &predict,
    )
    .expect("consult");
    assert_eq!(chosen.outcome, Outcome::Chosen, "{}", chosen.reason);
    let claim = chosen.claim().expect("claim");
    assert_eq!(claim, base + chosen.correction.expect("c").half_width);
    let info = chosen.info(&candidate);
    assert!(info.chosen);
    assert_eq!(info.outcome, "chosen");
    assert_eq!(info.allowance, Some(target - base));

    let far = [6.0];
    let dropped = consult(
        &candidate,
        &request(Some(&far), &elements, target),
        ordinary,
        &predict,
    )
    .expect("consult");
    assert_eq!(dropped.outcome, Outcome::OutOfDistribution);
    let info = dropped.info(&candidate);
    assert!(info.statistic.expect("s") > info.threshold.expect("t"));
    assert!(info.correction.is_none() && !info.chosen);

    assert_eq!(
        outcome(&request(Some(&inside), &[1, 8], target), ordinary, &predict),
        Outcome::UnseenElement
    );
    assert_eq!(
        outcome(&request(None, &elements, target), ordinary, &predict),
        Outcome::OutsideDescriptor
    );
    assert_eq!(
        outcome(
            &request(
                Some(&inside),
                &elements,
                base + 0.5 * half_width(&candidate)
            ),
            ordinary,
            &predict
        ),
        Outcome::IntervalExceedsTarget
    );
    assert_eq!(
        outcome(
            &request(Some(&inside), &elements, 0.5 * base),
            ordinary,
            &predict
        ),
        Outcome::HighLevelMissesTarget
    );
    assert_eq!(
        outcome(
            &request(Some(&inside), &elements, target),
            ordinary,
            &costs(f64::INFINITY)
        ),
        Outcome::LowLevelUnavailable
    );
    assert_eq!(
        outcome(
            &request(Some(&inside), &elements, target),
            ordinary,
            &costs(3.0)
        ),
        Outcome::NotCheaper
    );
    let budgeted = Request {
        budget: Some(0.5),
        ..request(Some(&inside), &elements, target)
    };
    assert_eq!(outcome(&budgeted, ordinary, &predict), Outcome::OverBudget);
    let unreachable = consult(
        &candidate,
        &request(Some(&inside), &elements, target),
        Ordinary::Unreachable,
        &predict,
    )
    .expect("consult");
    assert_eq!(unreachable.outcome, Outcome::Chosen);
    assert!(
        unreachable
            .reason
            .contains("no level of the ordinary ladder")
    );
}

#[test]
fn a_malformed_descriptor_is_an_error_not_a_drop() {
    let candidate = candidate();
    let predict = costs(1.0);
    let wrong = [1.8, 0.0];
    assert!(
        consult(
            &candidate,
            &request(Some(&wrong), &[1, 9], 1.0),
            Ordinary::Unreachable,
            &predict
        )
        .is_err()
    );
}

/// A rung fitted on 1.5 to 2.0 but calibrated, with its exchangeability
/// reference, only on 1.85 to 2.0 (the construction of the library's own
/// test of the descriptor-space test, on this file's correction).
fn narrowly_calibrated() -> Candidate {
    let ctx = Ctx::new();
    let training: Vec<[f64; 1]> = (0..12).map(|i| [1.5 + 0.5 * f64::from(i) / 11.0]).collect();
    let points: Vec<gp::Point<'_>> = training
        .iter()
        .map(|r| gp::Point {
            features: r,
            value: delta(r[0]),
            directions: &[],
            derivatives: &[],
        })
        .collect();
    let fit = gp::run(
        &ctx,
        &points,
        &gp::Settings {
            kernel: Kernel::Matern52,
            hyper: Hyper::Fixed {
                length_scale: 0.3,
                nugget: 1e-10,
            },
        },
    )
    .expect("fit");
    let held: Vec<[f64; 1]> = (0..24)
        .map(|i| [1.85 + 0.15 * (0.5 + 0.618_033_988_749_895 * f64::from(i)).fract()])
        .collect();
    let ids: Vec<String> = (0..held.len()).map(|i| format!("h{i}")).collect();
    let records: Vec<calibrate::Held<'_>> = held
        .iter()
        .zip(&ids)
        .map(|(r, id)| calibrate::Held {
            id,
            features: r,
            reference: delta(r[0]),
        })
        .collect();
    let training_ids: Vec<String> = (0..training.len()).map(|i| format!("t{i}")).collect();
    let training_refs: Vec<&str> = training_ids.iter().map(String::as_str).collect();
    let template = candidate().rung;
    let calibration = calibrate::run(
        &ctx,
        &fit,
        &template.model().domain,
        &training_refs,
        &records,
        &calibrate::Settings::default(),
    )
    .expect("calibration");
    let flat: Vec<f64> = held.iter().map(|r| r[0]).collect();
    let reference = exchange::run(&ctx, &flat, 1, 1.0 - calibration.keep)
        .expect("reference")
        .reference()
        .clone();
    let mut model = template.model().clone();
    model.fit = fit;
    model.training.count = model.fit.points();
    model.calibration = calibration;
    model.forces = None;
    model.exchange = Some(reference);
    Candidate::new(LearnedRung::new(&ctx, model).expect("rung")).expect("ladder levels")
}

/// **A query the calibration never measured is `not_exchangeable`.** At a
/// training geometry far from every held-out one the envelope keeps the
/// query and the nearest-neighbour test, at its smallest p-value `1/25`,
/// rejects it at the level `0.05`; the contract acts on that ruling, not on
/// the verdict, and records both p-values with their levels. At a held-out
/// geometry both tests pass and the rung is chosen.
#[test]
fn a_query_far_from_every_held_out_record_is_not_exchangeable() {
    let candidate = narrowly_calibrated();
    let base = effective_error_for(&high(), CLOSED);
    let target = base + 0.01;
    let predict = costs(1.0);
    let selection = selection_of(CLOSED, high(), target, None, &predict).expect("selection");
    let far = [1.5 + 0.5 * 2.0 / 11.0];
    let consulted = consult(
        &candidate,
        &request(Some(&far), &[1, 9], target),
        Ordinary::Chosen(&selection),
        &predict,
    )
    .expect("consult");
    let decision = consulted.decision.as_ref().expect("decision");
    assert!(
        matches!(decision.verdict, qemicore_uq::learned::Verdict::Eligible(_)),
        "the envelope keeps it"
    );
    assert_eq!(
        consulted.outcome,
        Outcome::NotExchangeable,
        "{}",
        consulted.reason
    );
    assert!(consulted.outcome.is_out_of_distribution());
    let info = consulted.info(&candidate);
    assert_eq!(info.outcome, "not_exchangeable");
    assert!(!info.chosen && info.correction.is_none());
    let tests = info.exchangeability.expect("recorded");
    assert_eq!(tests.descriptor_p_value, Some(1.0 / 25.0));
    assert!((tests.descriptor_level.expect("level") - 0.05).abs() < 1e-15);
    assert!(tests.envelope_p_value > tests.envelope_level);
    assert!(!tests.exchangeable);
    assert!(tests.nearest_distance.expect("distance") > 0.2);

    let measured = [1.85 + 0.15 * 0.5];
    let chosen = consult(
        &candidate,
        &request(Some(&measured), &[1, 9], target),
        Ordinary::Chosen(&selection),
        &predict,
    )
    .expect("consult");
    assert_eq!(chosen.outcome, Outcome::Chosen, "{}", chosen.reason);
    let tests = chosen.info(&candidate).exchangeability.expect("recorded");
    assert!(tests.exchangeable);
}
