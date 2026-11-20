//! The rung as an artefact: its file, its identity, its split, its card and
//! its refusals.
#![allow(clippy::cast_precision_loss, clippy::float_cmp)] // Exact equalities are the point: bits kept, values copied.

mod learned_support;

use learned_support::{Diatomic, SplitMix64, bond_length_contract, bond_record, bond_set, draw};
use qemicore_common::ctx::Ctx;
use qemicore_common::hash::content_hash;
use qemicore_common::schema::error_term::{CalibrationStatus, ConfidenceBasis, TermKind};
use qemicore_uq::learned::calibrate::{self, Score};
use qemicore_uq::learned::descriptor::Contract;
use qemicore_uq::learned::gp::{self, Hyper};
use qemicore_uq::learned::kernel::Kernel;
use qemicore_uq::learned::model_card::{self, Finding, MODEL_SIGMAS, Probe};
use qemicore_uq::learned::rung::{self, Query};
use qemicore_uq::learned::train::{self, Gradients, TrainingSet};
use qemicore_uq::learned::{LearnedRung, MAX_OBSERVATIONS, Verdict};

const RANGE: (f64, f64) = (1.4, 3.0);

fn lengths(seed: u64, count: usize) -> Vec<f64> {
    draw(&mut SplitMix64(seed), count, RANGE.0, RANGE.1)
}

fn settings() -> train::Settings {
    train::Settings {
        held_out_fraction: 0.5,
        seed: 17,
        ..train::Settings::default()
    }
}

fn rung() -> LearnedRung {
    train::run(&Ctx::new(), &bond_set(&lengths(3, 64), true), &settings()).expect("rung")
}

/// A reloaded rung is the rung: equal, of the same hash, and predicting the
/// same bits, inside and outside the envelope.
#[test]
fn a_reloaded_rung_predicts_bit_for_bit() {
    let ctx = Ctx::new();
    let original = rung();
    let json = original.to_json().expect("json");
    let reloaded = LearnedRung::from_json(&ctx, &json, &bond_length_contract()).expect("reload");
    assert_eq!(reloaded, original);
    assert_eq!(reloaded.hash(), original.hash());
    assert_eq!(reloaded.to_json().expect("json"), json);
    assert_eq!(original.hash().len(), 64);

    let mut rng = SplitMix64(99);
    let (mut eligible, mut dropped) = (0, 0);
    for _ in 0..500 {
        let r = rng.between(0.5, 4.5);
        let (a, b) = (
            original.predict(&[r]).expect("verdict"),
            reloaded.predict(&[r]).expect("verdict"),
        );
        match (a, b) {
            (Verdict::Eligible(x), Verdict::Eligible(y)) => {
                eligible += 1;
                for (p, q) in [
                    (x.correction, y.correction),
                    (x.half_width, y.half_width),
                    (x.lower, y.lower),
                    (x.upper, y.upper),
                    (x.statistic, y.statistic),
                    (x.model_mean, y.model_mean),
                    (x.model_deviation, y.model_deviation),
                ] {
                    assert_eq!(p.to_bits(), q.to_bits());
                }
            }
            (Verdict::Dropped(x), Verdict::Dropped(y)) => {
                dropped += 1;
                assert_eq!(x, y);
            }
            _ => panic!("the reloaded rung disagreed at r = {r}"),
        }
        let (p, q) = (
            original.model().fit.predict(&[r]).expect("predict"),
            reloaded.model().fit.predict(&[r]).expect("predict"),
        );
        assert_eq!(p.mean.to_bits(), q.mean.to_bits());
        assert_eq!(p.variance_fraction.to_bits(), q.variance_fraction.to_bits());
    }
    assert!(
        eligible > 100 && dropped > 100,
        "{eligible} eligible, {dropped} dropped"
    );
}

/// Replace the first occurrence of `"key":<number>` with another number.
fn with_number(json: &str, key: &str, value: &str) -> String {
    let needle = format!("\"{key}\":");
    let start = json.find(&needle).expect("key") + needle.len();
    let end = start
        + json[start..]
            .find([',', '}'])
            .expect("the number ends somewhere");
    format!("{}{value}{}", &json[..start], &json[end..])
}

/// Every way of altering a rung file, each refusal by name.
#[test]
fn an_altered_or_mismatched_file_is_refused() {
    let ctx = Ctx::new();
    let original = rung();
    let json = original.to_json().expect("json");
    let contract = bond_length_contract();
    let refused = |text: &str, expected: &Contract, needle: &str| {
        let error = LearnedRung::from_json(&ctx, text, expected).expect_err(needle);
        assert_eq!(error.code(), "INVALID_INPUT", "{error}");
        assert!(error.to_string().contains(needle), "{needle}: {error}");
    };

    // One digit of one number: the content no longer has the recorded hash.
    let mean = original.model().fit.mean;
    let altered = with_number(&json, "mean", &format!("{:?}", mean + 1e-9));
    assert_ne!(altered, json);
    refused(&altered, &contract, "altered or damaged");
    refused(
        &with_number(&json, "length_scale", "1.2345"),
        &contract,
        "altered or damaged",
    );
    // The recorded hash itself.
    let other_hash = json.replacen(original.hash(), &"0".repeat(64), 1);
    refused(&other_hash, &contract, "altered or damaged");

    // Another schema. The schema is outside the hashed content, so this is
    // what a file written by a later format looks like.
    refused(
        &json.replacen("learned-rung/1", "learned-rung/2", 1),
        &contract,
        "learned-rung/2",
    );
    // Another implementation, consistently hashed: a file another version of
    // the model class wrote. Edited without re-hashing it is merely damaged.
    let mut value: serde_json::Value = serde_json::from_str(&json).expect("json");
    value["model"]["implementation"] = serde_json::json!("native-delta-gp/0");
    value["hash"] = serde_json::json!(
        content_hash(&value["model"], rung::SCHEMA)
            .expect("hash")
            .to_hex()
    );
    refused(&value.to_string(), &contract, "native-delta-gp/0");
    refused(
        &json.replacen("native-delta-gp/1", "native-delta-gp/0", 1),
        &contract,
        "altered or damaged",
    );

    // Another descriptor: version, name, length.
    for expected in [
        Contract {
            version: 2,
            ..contract.clone()
        },
        Contract {
            name: "bond-angle".into(),
            ..contract.clone()
        },
        Contract {
            length: 2,
            ..contract.clone()
        },
    ] {
        refused(&json, &expected, "another descriptor");
    }

    // A file altered *and re-hashed* is still refused when its stored
    // interval is not what its stored samples give.
    let mut value: serde_json::Value = serde_json::from_str(&json).expect("json");
    let quantile = value["model"]["calibration"]["quantile"]
        .as_f64()
        .expect("f64");
    value["model"]["calibration"]["quantile"] = serde_json::json!(0.1 * quantile);
    value["hash"] = serde_json::json!(
        content_hash(&value["model"], rung::SCHEMA)
            .expect("hash")
            .to_hex()
    );
    refused(&value.to_string(), &contract, "not what the");
    // Likewise a weight array of the wrong length.
    let mut value: serde_json::Value = serde_json::from_str(&json).expect("json");
    value["model"]["fit"]["weights"]
        .as_array_mut()
        .expect("array")
        .pop();
    value["hash"] = serde_json::json!(
        content_hash(&value["model"], rung::SCHEMA)
            .expect("hash")
            .to_hex()
    );
    refused(&value.to_string(), &contract, "inconsistent");

    // Not a rung at all, and an unknown field.
    refused("{}", &contract, "not a rung file");
    refused(
        &json.replacen("\"schema\":", "\"comment\":\"x\",\"schema\":", 1),
        &contract,
        "not a rung file",
    );

    // Re-hashing an unaltered model gives the recorded hash: the hash is of
    // the content and of nothing else.
    let value: serde_json::Value = serde_json::from_str(&json).expect("json");
    assert_eq!(
        content_hash(&value["model"], rung::SCHEMA)
            .expect("hash")
            .to_hex(),
        original.hash()
    );

    let tight = Ctx::new().with_memory_limit(1 << 20);
    let error = LearnedRung::from_json(&tight, &json, &contract).expect_err("memory");
    assert_eq!(error.code(), "MEM_EXCEEDED");
    assert_eq!(tight.memory().used(), 0);
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    let error = LearnedRung::from_json(&cancelled, &json, &contract).expect_err("cancelled");
    assert_eq!(error.code(), "CANCELLED");
}

/// The split is a function of the seed and the records' contents: not of
/// their order, and not of their names.
#[test]
fn the_split_depends_on_contents_and_seed_alone() {
    let ctx = Ctx::new();
    let set = bond_set(&lengths(3, 64), true);
    let original = train::run(&ctx, &set, &settings()).expect("rung");
    assert_eq!(original.model().training.count, 32);
    assert_eq!(original.model().calibration.held_out.len(), 32);
    assert_eq!(original.model().split.rule, "record-hash-order/1");
    assert_eq!(original.model().split.seed, 17);

    // The same records, reversed and then shuffled: the same rung.
    let mut reversed = set.clone();
    reversed.records.reverse();
    assert_eq!(
        train::run(&ctx, &reversed, &settings()).expect("rung"),
        original
    );
    let mut shuffled = set.clone();
    let mut rng = SplitMix64(5);
    for i in (1..shuffled.records.len()).rev() {
        #[allow(clippy::cast_possible_truncation)]
        let j = (rng.next_u64() % (i as u64 + 1)) as usize;
        shuffled.records.swap(i, j);
    }
    let again = train::run(&ctx, &shuffled, &settings()).expect("rung");
    assert_eq!(again.hash(), original.hash());

    // Training and held-out records are disjoint and together are the set.
    let (training, held) = train::split(&ctx, &set.records, 0.5, 17).expect("split");
    let mut all: Vec<usize> = training.iter().chain(&held).copied().collect();
    all.sort_unstable();
    assert_eq!(all, (0..64).collect::<Vec<_>>());
    let held_names: Vec<&str> = original
        .model()
        .calibration
        .held_out
        .iter()
        .map(|sample| sample.id.as_str())
        .collect();
    let expected: Vec<&str> = held.iter().map(|&i| set.records[i].id.as_str()).collect();
    assert_eq!(held_names, expected);

    // Another seed is another split, and so another rung.
    let (other, _) = train::split(&ctx, &set.records, 0.5, 18).expect("split");
    assert_ne!(other, training);
    let reseeded = train::run(
        &ctx,
        &set,
        &train::Settings {
            seed: 18,
            ..settings()
        },
    )
    .expect("rung");
    assert_ne!(reseeded.hash(), original.hash());

    // Renaming a record moves nothing: the key is its content.
    let mut renamed = set.clone();
    renamed.records[5].id = "another-name".into();
    assert_eq!(
        train::split(&ctx, &renamed.records, 0.5, 17)
            .expect("split")
            .0,
        training
    );
}

fn probes(points: &[[f64; 1]]) -> Vec<Probe<'_>> {
    points
        .iter()
        .map(|r| Probe {
            features: r,
            reference: Diatomic::delta(r[0]),
        })
        .collect()
}

/// Every number on the card, recomputed here from the rung.
#[test]
#[allow(clippy::too_many_lines)] // One card, every number on it beside its recomputation.
fn the_card_reports_what_recomputation_from_the_rung_gives() {
    let ctx = Ctx::new();
    let rung = rung();
    let model = rung.model();
    let mut rng = SplitMix64(123);
    let inside: Vec<[f64; 1]> = draw(&mut rng, 150, RANGE.0, RANGE.1)
        .into_iter()
        .map(|r| [r])
        .collect();
    let outside: Vec<[f64; 1]> = draw(&mut rng, 60, 3.5, 5.0)
        .into_iter()
        .map(|r| [r])
        .collect();
    let (inside_probes, outside_probes) = (probes(&inside), probes(&outside));
    let card =
        model_card::build(&ctx, &rung, Some(&inside_probes), Some(&outside_probes)).expect("card");

    // Identity and provenance.
    assert_eq!(card.schema, "qemicore.model-card/1");
    assert_eq!(card.model.hash, rung.hash());
    assert_eq!(card.model.implementation, "native-delta-gp/1");
    assert_eq!(card.model.weight_count, 64 + 64 * 65 / 2);
    assert!(
        card.model
            .runtime
            .contains("No candle, burn or safetensors")
    );
    assert_eq!(
        (card.low_level.as_str(), card.high_level.as_str()),
        ("harmonic", "morse")
    );
    assert_eq!(card.fallback.deterministic_default, "morse");
    assert_eq!(card.descriptor, bond_length_contract());
    assert_eq!(card.training.records_hash, model.training.records_hash);
    assert_eq!(card.calibration.records_hash, model.training.held_out_hash);
    assert_ne!(card.training.records_hash, card.calibration.records_hash);

    // What it was fitted to: recomputed from the records themselves.
    let set = bond_set(&lengths(3, 64), true);
    let (training, held) = train::split(&ctx, &set.records, 0.5, 17).expect("split");
    let fitted: Vec<f64> = training
        .iter()
        .map(|&i| set.records[i].features[0])
        .collect();
    let smallest = fitted.iter().copied().fold(f64::INFINITY, f64::min);
    let largest = fitted.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    assert_eq!(card.training.count, 32);
    assert_eq!(card.training.derivative_observations, 32);
    assert_eq!(card.training.unused_derivative_rows, 0);
    assert_eq!(card.training.elements, vec![1, 9]);
    assert_eq!(card.training.atoms, (2, 2));
    assert_eq!(card.training.feature_min, vec![smallest]);
    assert_eq!(card.training.feature_max, vec![largest]);
    let deltas: Vec<f64> = fitted
        .iter()
        .map(|&r| Diatomic::high(r) - Diatomic::low(r))
        .collect();
    assert_eq!(
        card.training.target.0,
        deltas.iter().copied().fold(f64::INFINITY, f64::min)
    );
    assert_eq!(
        card.training.target.1,
        deltas.iter().copied().fold(f64::NEG_INFINITY, f64::max)
    );
    let loo: Vec<f64> = model.fit.loo_residuals.iter().map(|r| r.abs()).collect();
    assert_eq!(
        card.training.loo_mean_abs_error,
        loo.iter().sum::<f64>() / 32.0
    );
    assert_eq!(
        card.training.loo_max_abs_error,
        loo.iter().copied().fold(0.0, f64::max)
    );

    // The kernel.
    assert_eq!(card.kernel.name, "matern_5_2");
    assert_eq!(card.kernel.length_scale, model.fit.length_scale);
    assert_eq!(card.kernel.nugget, model.fit.nugget);
    assert_eq!(card.kernel.signal_variance, model.fit.signal_variance);
    assert!(card.kernel.search.is_some());

    // The calibration: residuals recomputed from the held-out records, the
    // quantile recomputed as an order statistic.
    let bias = card.calibration.bias;
    let mut scores = Vec::new();
    let (mut covered, mut within, mut kept) = (0, 0, 0);
    let (mut sum, mut worst) = (0.0, 0.0_f64);
    for &index in &held {
        let r = set.records[index].features[0];
        let prediction = model.fit.predict(&[r]).expect("predict");
        let residual = prediction.mean - Diatomic::delta(r);
        scores.push((residual - bias).abs());
        sum += residual.abs();
        worst = worst.max(residual.abs());
        within += usize::from(residual.abs() <= MODEL_SIGMAS * prediction.deviation);
        kept += usize::from(prediction.variance_fraction <= card.envelope.threshold);
    }
    scores.sort_by(f64::total_cmp);
    // ceil(0.9 * 33) = 30, the 30th smallest of 32.
    let quantile = scores[29];
    assert!((card.calibration.quantile - quantile).abs() <= 1e-15 * quantile.max(1.0));
    for score in &scores {
        covered += usize::from(*score <= card.calibration.quantile);
    }
    assert_eq!(card.calibration.count, 32);
    assert_eq!(card.calibration.covered, covered);
    assert_eq!(covered, 30);
    assert_eq!(card.calibration.empirical_coverage, 30.0 / 32.0);
    assert_eq!(card.calibration.nominal_coverage, 0.90);
    assert!((card.calibration.mean_abs_error - sum / 32.0).abs() < 1e-15);
    assert!((card.calibration.max_abs_error - worst).abs() < 1e-15);
    assert_eq!(card.calibration.model_sigma_coverage, within as f64 / 32.0);
    assert_eq!(
        card.calibration.half_width,
        (card.calibration.quantile, card.calibration.quantile)
    );
    assert_eq!(card.calibration.score, Score::Absolute);
    // The training-only bias is the median leave-one-out error.
    let mut signed = model.fit.loo_residuals.clone();
    signed.sort_by(f64::total_cmp);
    assert_eq!(bias, 0.5 * (signed[15] + signed[16]));

    // The envelope: ceil(0.95 * 33) = 32, the largest of 32.
    let mut statistics: Vec<f64> = model
        .calibration
        .held_out
        .iter()
        .map(|sample| sample.statistic)
        .collect();
    statistics.sort_by(f64::total_cmp);
    assert_eq!(card.envelope.threshold, statistics[31]);
    assert_eq!(card.envelope.held_out_kept, kept);
    assert_eq!(card.envelope.keep, 0.95);
    assert!((card.envelope.joint_level - 0.85).abs() < 1e-15);

    // The probes.
    let measured = card.in_distribution.as_ref().expect("measured");
    let (mut kept, mut kept_and_covered) = (0, 0);
    for r in &inside {
        if let Verdict::Eligible(correction) = rung.predict(r).expect("verdict") {
            kept += 1;
            kept_and_covered += usize::from(
                (correction.correction - Diatomic::delta(r[0])).abs() <= correction.half_width,
            );
        }
    }
    assert_eq!(
        (measured.count, measured.kept, measured.kept_and_covered),
        (150, kept, kept_and_covered)
    );
    let far = card.out_of_distribution.as_ref().expect("measured");
    let dropped = outside
        .iter()
        .filter(|r| rung.predict(*r).expect("verdict").is_out_of_distribution())
        .count();
    assert_eq!(
        (far.count, far.dropped, far.kept),
        (60, dropped, 60 - dropped)
    );
    assert_eq!(far.dropped, 60);
    assert_eq!(far.dropped_beyond_interval, 60);
    println!(
        "card: coverage {}/{} on the held-out set, {}/{} probes kept, {} covered, {}/{} \
         extrapolations dropped; findings {:?}",
        card.calibration.covered,
        card.calibration.count,
        measured.kept,
        measured.count,
        measured.kept_and_covered,
        far.dropped,
        far.count,
        card.known_failure_modes
    );

    // The card is data: it survives its own serialisation.
    let text = card.to_json().expect("json");
    let read: model_card::ModelCard = serde_json::from_str(&text).expect("card");
    assert_eq!(read, card);

    // The general card every adaptive component carries is this one reduced.
    let general = card.general();
    assert_eq!(general.model_id, card.model.implementation);
    assert_eq!(general.weights_hash, rung.hash());
    assert_eq!(general.fallback_conditions, card.fallback.conditions);
    assert_eq!(
        general.deterministic_default,
        card.fallback.deterministic_default
    );
    assert_eq!(general.detail_schema.as_deref(), Some(card.schema.as_str()));
    assert!(
        general
            .out_of_distribution
            .starts_with(&format!("{} ", far.count))
    );
    let reference = general.reference().expect("reference");
    assert_eq!(reference.weights_hash, rung.hash());
}

/// The findings are tested conditions: each is reported when it holds.
#[test]
fn the_card_reports_the_failure_modes_it_finds() {
    let ctx = Ctx::new();
    // A singular fixed kernel: jitter was needed, and the card says so.
    let close: Vec<f64> = (0..40).map(|i| 2.0 + 1e-3 * f64::from(i)).collect();
    let jittered = train::run(
        &ctx,
        &bond_set(&close, false),
        &train::Settings {
            gp: gp::Settings {
                kernel: Kernel::SquaredExponential,
                hyper: Hyper::Fixed {
                    length_scale: 10.0,
                    nugget: 0.0,
                },
            },
            held_out_fraction: 0.5,
            ..train::Settings::default()
        },
    )
    .expect("rung");
    let card = model_card::build(&ctx, &jittered, None, None).expect("card");
    assert!(
        card.known_failure_modes
            .iter()
            .any(|finding| matches!(finding, Finding::JitterEscalated { jitter } if *jitter > 0.0))
    );
    assert!(card.in_distribution.is_none() && card.out_of_distribution.is_none());

    // A probe the caller calls out-of-distribution and the envelope keeps is
    // a finding, with whether its interval held.
    let rung = rung();
    let inside = [2.2];
    let wrong = [Probe {
        features: &inside,
        reference: Diatomic::delta(2.2) + 1.0,
    }];
    let card = model_card::build(&ctx, &rung, None, Some(&wrong)).expect("card");
    assert!(
        card.known_failure_modes
            .contains(&Finding::OutOfDistributionProbesKept {
                kept: 1,
                count: 1,
                outside_interval: 1
            })
    );
    // In-distribution probes whose references are wrong: coverage below the
    // joint level is a finding.
    let shifted: Vec<[f64; 1]> = lengths(8, 40).into_iter().map(|r| [r]).collect();
    let probes: Vec<Probe<'_>> = shifted
        .iter()
        .map(|r| Probe {
            features: r,
            reference: Diatomic::delta(r[0]) + 1.0,
        })
        .collect();
    let card = model_card::build(&ctx, &rung, Some(&probes), None).expect("card");
    assert!(card.known_failure_modes.iter().any(|finding| matches!(
        finding,
        Finding::ProbeCoverageBelowJointLevel { observed, .. } if *observed == 0.0
    )));

    for probes in [
        &[][..],
        &[Probe {
            features: &inside,
            reference: f64::NAN,
        }][..],
    ] {
        let error = model_card::build(&ctx, &rung, Some(probes), None).expect_err("probes");
        assert_eq!(error.code(), "INVALID_INPUT");
    }
}

/// A decision records what decided, on what, and what runs instead; an
/// eligible correction becomes a calibrated, unverified error term.
#[test]
fn a_decision_is_a_record_and_a_correction_an_error_term() {
    let rung = rung();
    let features = [2.1];
    let query = Query {
        features: &features,
        elements: Some(&[9, 1]),
        target: Some(1.0),
    };
    let decision = rung.decide(&query).expect("decision");
    assert_eq!(decision.model_hash, rung.hash());
    assert_eq!(decision.implementation, "native-delta-gp/1");
    assert_eq!(decision.descriptor, bond_length_contract());
    assert_eq!(decision.fallback, "morse");
    assert_eq!(decision.target, Some(1.0));
    assert_eq!(decision.input_hash.len(), 64);
    assert_eq!(rung.decide(&query).expect("decision"), decision);
    let other = rung
        .decide(&Query {
            features: &[2.100_000_1],
            ..query
        })
        .expect("decision");
    assert_ne!(other.input_hash, decision.input_hash);
    let text = serde_json::to_string(&decision).expect("json");
    let read: rung::Decision = serde_json::from_str(&text).expect("decision");
    assert_eq!(read, decision);
    assert!(text.contains("\"eligible\""), "{text}");

    let correction = *decision.verdict.correction().expect("eligible");
    assert_eq!(correction.basis, ConfidenceBasis::Calibrated);
    let term = rung.error_term(&correction);
    assert_eq!(term.kind, TermKind::Method);
    assert_eq!(term.basis, ConfidenceBasis::Calibrated);
    assert_eq!(
        (term.minus, term.plus),
        (correction.half_width, correction.half_width)
    );
    assert_eq!(term.coverage, Some(0.90));
    let info = term.calibration.expect("provenance");
    assert_eq!(info.status, CalibrationStatus::Unverified);
    assert_eq!(info.sample_count, 32);
    assert_eq!(info.reference, "morse");
    assert_eq!(
        info.estimator.expect("record").implementation,
        "native-split-conformal/1"
    );

    // A dropped decision serialises without any number that could be read
    // as an energy or an interval.
    let dropped = rung
        .decide(&Query {
            features: &[9.0],
            ..query
        })
        .expect("decision");
    let text = serde_json::to_string(&dropped.verdict).expect("json");
    assert!(text.contains("out_of_distribution"));
    for field in ["correction", "half_width", "lower", "upper"] {
        assert!(!text.contains(field), "{text}");
    }
}

/// The normalised score scales the half-width with the model's deviation at
/// the query, and replays like the absolute one.
#[test]
fn the_normalised_score_gives_a_local_half_width() {
    let ctx = Ctx::new();
    let rung = train::run(
        &ctx,
        &bond_set(&lengths(3, 64), false),
        &train::Settings {
            calibrate: calibrate::Settings {
                score: Score::Normalised,
                ..calibrate::Settings::default()
            },
            ..settings()
        },
    )
    .expect("rung");
    let calibration = &rung.model().calibration;
    let mut widths = Vec::new();
    for sample in &calibration.held_out {
        widths.push(calibration.half_width(sample.deviation));
        assert_eq!(
            widths[widths.len() - 1],
            calibration.quantile * sample.deviation
        );
    }
    let (narrowest, widest) = widths.iter().fold((f64::INFINITY, 0.0_f64), |held, &w| {
        (held.0.min(w), held.1.max(w))
    });
    assert!(widest > 2.0 * narrowest, "{narrowest} to {widest}");
    let reloaded = LearnedRung::from_json(
        &ctx,
        &rung.to_json().expect("json"),
        &bond_length_contract(),
    )
    .expect("reload");
    assert_eq!(reloaded, rung);
    let card = model_card::build(&ctx, &rung, None, None).expect("card");
    assert_eq!(card.calibration.half_width, (narrowest, widest));
    assert!(card.calibration.covered >= 29);
}

#[test]
#[allow(clippy::too_many_lines)] // One valid set, every way of spoiling it, each refusal by name.
fn malformed_training_sets_are_refused() {
    let ctx = Ctx::new();
    let good = bond_set(&lengths(3, 64), true);
    let refused = |set: &TrainingSet, settings: &train::Settings, needle: &str| {
        let error = train::run(&ctx, set, settings).expect_err(needle);
        assert_eq!(error.code(), "INVALID_INPUT", "{error}");
        assert!(error.to_string().contains(needle), "{needle}: {error}");
    };
    let altered = |change: &dyn Fn(&mut TrainingSet)| {
        let mut set = good.clone();
        change(&mut set);
        set
    };

    // Too few held-out records for the level: the conformal module's rule,
    // ceil(level * (n + 1)) <= n on the binary value of the level. Eighteen
    // held-out records support 90% (rank 18) and not a keep probability of
    // 95% (rank 19 of 18).
    let few = bond_set(&lengths(3, 36), false);
    refused(
        &few,
        &settings(),
        "18 held-out configurations at keep = 0.95",
    );
    // Nine support neither.
    let fewer = bond_set(&lengths(3, 18), false);
    refused(
        &fewer,
        &settings(),
        "9 held-out configurations at coverage = 0.9",
    );
    // And with the levels lowered to what nine can support, they train.
    let lowered = train::Settings {
        calibrate: calibrate::Settings {
            coverage: 0.8,
            keep: 0.8,
            score: Score::Absolute,
        },
        ..settings()
    };
    assert!(train::run(&ctx, &fewer, &lowered).is_ok());

    refused(
        &altered(&|set| set.records[3].features.push(1.0)),
        &settings(),
        "descriptor of length 2",
    );
    refused(
        &altered(&|set| set.records[3].high = f64::NAN),
        &settings(),
        "non-finite",
    );
    refused(
        &altered(&|set| set.records[3].features[0] = f64::INFINITY),
        &settings(),
        "non-finite",
    );
    refused(
        &altered(&|set| set.records[3].id = set.records[4].id.clone()),
        &settings(),
        "used by two records",
    );
    refused(
        &altered(&|set| {
            set.records[3] = set.records[4].clone();
            set.records[3].id = "copy".into();
        }),
        &settings(),
        "same content",
    );
    refused(
        &altered(&|set| set.records[3].elements.clear()),
        &settings(),
        "atomic numbers",
    );
    refused(
        &altered(&|set| set.records[3].elements = vec![0]),
        &settings(),
        "atomic numbers",
    );
    refused(
        &altered(&|set| set.records[3].atoms = 0),
        &settings(),
        "atom count",
    );
    refused(
        &altered(&|set| {
            set.records[3].gradients = Some(Gradients {
                low: vec![0.0, 0.0],
                high: vec![0.0],
                jacobian: vec![1.0],
            });
        }),
        &settings(),
        "gradient components",
    );
    refused(
        &altered(&|set| {
            set.records[3]
                .gradients
                .as_mut()
                .expect("gradients")
                .jacobian[0] = f64::NAN;
        }),
        &settings(),
        "non-finite gradient",
    );
    refused(
        &altered(&|set| set.domain.high_level.clear()),
        &settings(),
        "high_level",
    );
    refused(
        &altered(&|set| set.descriptor.name.clear()),
        &settings(),
        "descriptor.name",
    );
    refused(
        &altered(&|set| set.records.truncate(1)),
        &settings(),
        "fewer than two",
    );
    for fraction in [0.0, 1.0, -0.2, f64::NAN] {
        refused(
            &good,
            &train::Settings {
                held_out_fraction: fraction,
                ..settings()
            },
            "held_out_fraction",
        );
    }
    for (coverage, keep) in [(0.0, 0.95), (1.0, 0.95), (0.9, 1.0), (f64::NAN, 0.95)] {
        let error = train::run(
            &ctx,
            &good,
            &train::Settings {
                calibrate: calibrate::Settings {
                    coverage,
                    keep,
                    score: Score::Absolute,
                },
                ..settings()
            },
        )
        .expect_err("level");
        assert_eq!(error.code(), "INVALID_INPUT", "{coverage} {keep}: {error}");
    }
}

/// The ceiling counts `n(1 + m)`: gradients are refused where the same
/// configurations on energies alone are accepted. Cancellation and the
/// memory budget are the context's.
#[test]
fn the_ceiling_counts_gradient_observations() {
    let count = 2 * (MAX_OBSERVATIONS / 2 + 30);
    let set = TrainingSet {
        records: (0..count)
            .map(|index| bond_record(index, 1.4 + 1.6 * index as f64 / count as f64, true))
            .collect(),
        ..bond_set(&[], true)
    };
    let fixed = train::Settings {
        gp: gp::Settings {
            kernel: Kernel::Matern52,
            hyper: Hyper::Fixed {
                length_scale: 1.0,
                nugget: 1e-6,
            },
        },
        ..settings()
    };
    // 1054 training configurations with one gradient component each are
    // 2108 observations.
    let error = train::run(&Ctx::new(), &set, &fixed).expect_err("ceiling");
    assert_eq!(error.code(), "UNSUPPORTED");
    assert!(
        error
            .to_string()
            .contains("2108 observations against a ceiling of 2048"),
        "{error}"
    );

    // The memory budget refuses what it cannot hold, before the fit.
    let energies = train::Settings {
        gradients: false,
        ..fixed
    };
    let tight = Ctx::new().with_memory_limit(4 << 20);
    let error = train::run(&tight, &set, &energies).expect_err("memory");
    assert_eq!(error.code(), "MEM_EXCEEDED");
    assert_eq!(tight.memory().used(), 0);

    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    let error = train::run(&cancelled, &bond_set(&lengths(3, 64), true), &settings())
        .expect_err("cancelled");
    assert_eq!(error.code(), "CANCELLED");
}
