//! The exchangeability tests: their p-values against the theorem that makes
//! them p-values, the envelope read as one of them, and the never-worse rule
//! dropping a query the calibration never measured.
#![allow(clippy::cast_precision_loss, clippy::float_cmp)] // Exact equalities are the point: bits kept, values copied.

mod learned_support;

use learned_support::{Diatomic, SplitMix64, bond_length_contract, bond_set, domain, draw};
use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_uq::learned::calibrate::{self, Held};
use qemicore_uq::learned::exchange::{self, MAX_REFERENCE};
use qemicore_uq::learned::gp::{self, Hyper, Point};
use qemicore_uq::learned::kernel::Kernel;
use qemicore_uq::learned::rung::Query;
use qemicore_uq::learned::train;
use qemicore_uq::learned::{DropReason, LearnedRung, Ruling, Verdict};

/// Under exchangeability a conformal p-value is super-uniform,
/// `Pr{p ≤ t} ≤ t` (Shafer and Vovk 2008): with 19 held-out points the test
/// at level 0.05 rejects an exchangeable query with probability at most
/// 1/20, the chance that the query alone holds the largest score. Measured
/// over 4000 independent bags drawn uniformly in a cube, at every level
/// `k/20`, against four binomial standard errors; and the rejection rate is
/// at least 0.9 when the query is drawn from the cube shifted by 1.5 side
/// lengths.
#[test]
fn the_nearest_neighbour_p_value_is_uniform_under_exchangeability() {
    let mut rng = SplitMix64(2024);
    let (trials, n, d) = (4000_usize, 19, 3);
    let (mut rejected, mut shifted_rejected) = (0, 0);
    let mut histogram = [0_usize; 20];
    for _ in 0..trials {
        let points: Vec<f64> = (0..n * d).map(|_| rng.uniform()).collect();
        let prepared = exchange::run(&Ctx::new(), &points, d, 0.05).expect("reference");
        let query: Vec<f64> = (0..d).map(|_| rng.uniform()).collect();
        let (p, _) = prepared.test(&query).expect("test");
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let rank = (p * 20.0).round() as usize;
        histogram[rank - 1] += 1;
        rejected += usize::from(p <= 0.05);
        let far: Vec<f64> = (0..d).map(|_| 1.5 + rng.uniform()).collect();
        let (p, distance) = prepared.test(&far).expect("test");
        assert!(distance > 0.0);
        shifted_rejected += usize::from(p <= 0.05);
    }
    let rate = rejected as f64 / trials as f64;
    let error = (0.05 * 0.95 / trials as f64).sqrt();
    println!(
        "rejection rate {rate:.4} (at most 0.05 in theory), under shift {:.3}; p-value counts \
         {histogram:?}",
        shifted_rejected as f64 / trials as f64
    );
    assert!(rate < 0.05 + 4.0 * error, "rate {rate}");
    // Super-uniform at every level k/20, which is the theorem. Not uniform:
    // two mutual nearest neighbours share a score, and tied scores are
    // counted against the query.
    let mut below = 0;
    for (k, count) in histogram.iter().enumerate() {
        below += count;
        let level = (k + 1) as f64 / 20.0;
        let spread = (level * (1.0 - level) / trials as f64).sqrt();
        assert!(
            (below as f64) / (trials as f64) <= level + 4.0 * spread,
            "{histogram:?}"
        );
    }
    assert!(shifted_rejected as f64 >= 0.9 * trials as f64);
}

/// A query on a held-out descriptor scores zero and has p-value one; a bag
/// of equally spaced points and a midpoint query is a hand count.
#[test]
fn the_p_value_is_the_hand_count() {
    // Held-out points 0, 1, 2, …, 9 on a line: each nearest neighbour at 1.
    let points: Vec<f64> = (0..10).map(f64::from).collect();
    let prepared = exchange::run(&Ctx::new(), &points, 1, 0.1).expect("reference");
    let (p, distance) = prepared.test(&[4.0]).expect("on a point");
    assert_eq!((p, distance), (1.0, 0.0));
    // At 4.5 the query scores 0.5 and lowers the scores of 4 and 5 to 0.5:
    // members scoring at least 0.5 are all eleven.
    let (p, distance) = prepared.test(&[4.5]).expect("midpoint");
    assert_eq!((p, distance), (1.0, 0.5));
    // At 12 the query scores 3, more than any member: only itself.
    let (p, distance) = prepared.test(&[12.0]).expect("outside");
    assert_eq!((p, distance), (1.0 / 11.0, 3.0));
    // At 10.5 it scores 1.5 and no member reaches that.
    let (p, _) = prepared.test(&[10.5]).expect("just outside");
    assert_eq!(p, 1.0 / 11.0);
    // At 10.0 it scores 1.0, as do the ten members (9's score stays 1).
    let (p, _) = prepared.test(&[10.0]).expect("next step");
    assert_eq!(p, 1.0);
}

/// The Morse correction with a ripple of 3 mHa near 1.7 Bohr that has died
/// away to below `1e-8` Ha by 2.2.
fn rippled(r: f64) -> f64 {
    let envelope = (-((r - 1.7) / 0.12).powi(2)).exp();
    Diatomic::delta(r) + 0.003 * (40.0 * r).sin() * envelope
}

fn rung(seed: u64) -> LearnedRung {
    let lengths = draw(&mut SplitMix64(seed), 80, 1.4, 3.0);
    train::run(
        &Ctx::new(),
        &bond_set(&lengths, false),
        &train::Settings {
            held_out_fraction: 0.5,
            ..train::Settings::default()
        },
    )
    .expect("rung")
}

/// The envelope is the conformal rank test of its statistic: a query passes
/// the envelope exactly when its p-value, counted here from the stored
/// held-out statistics without the crate's code, exceeds `m/(n+1)`, and that
/// level is at most `1 − keep`. Every prediction reports both tests.
#[test]
fn the_envelope_is_the_rank_test_of_its_statistic() {
    let rung = rung(5);
    let model = rung.model();
    let statistics: Vec<f64> = model
        .calibration
        .held_out
        .iter()
        .map(|s| s.statistic)
        .collect();
    let n = statistics.len();
    let m = statistics
        .iter()
        .filter(|&&s| s >= model.calibration.threshold)
        .count();
    let level = m as f64 / (n + 1) as f64;
    assert!(level <= 1.0 - model.calibration.keep + 1e-15, "{level}");
    let mut rng = SplitMix64(9);
    let (mut inside, mut outside) = (0, 0);
    for _ in 0..400 {
        let r = rng.between(0.8, 4.0);
        let decision = rung
            .decide(&Query {
                features: &[r],
                elements: None,
                target: None,
            })
            .expect("decision");
        let report = decision.exchangeability;
        let statistic = model.fit.predict(&[r]).expect("predict").variance_fraction;
        let p =
            (1 + statistics.iter().filter(|&&s| s >= statistic).count()) as f64 / (n + 1) as f64;
        assert_eq!(report.envelope_p_value, p);
        assert_eq!(report.envelope_level, level);
        let dropped = matches!(
            decision.verdict,
            Verdict::Dropped(DropReason::OutOfDistribution { .. })
        );
        assert_eq!(dropped, !report.envelope_passes(), "r = {r}");
        assert_eq!(dropped, p <= level);
        assert!(report.descriptor_p_value.is_some());
        if let Verdict::Eligible(correction) = decision.verdict {
            assert_eq!(correction.exchangeability, report);
            inside += 1;
        } else {
            outside += 1;
        }
    }
    assert!(inside > 0 && outside > 0);
}

/// The rung of [`a_query_the_calibration_never_measured_is_dropped`]: fitted
/// on twelve equispaced lengths from 1.4 to 3.0, calibrated and given its
/// exchangeability reference on 39 lengths drawn from 2.2 to 3.0 only.
fn narrowly_calibrated() -> LearnedRung {
    let ctx = Ctx::new();
    let training: Vec<[f64; 1]> = (0..12).map(|i| [1.4 + 1.6 * f64::from(i) / 11.0]).collect();
    let points: Vec<Point<'_>> = training
        .iter()
        .map(|r| Point {
            features: r,
            value: rippled(r[0]),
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
                length_scale: 0.6,
                nugget: 1e-10,
            },
        },
    )
    .expect("fit");
    let held_lengths: Vec<[f64; 1]> = draw(&mut SplitMix64(4), 39, 2.2, 3.0)
        .into_iter()
        .map(|r| [r])
        .collect();
    let ids: Vec<String> = (0..held_lengths.len()).map(|i| format!("h{i}")).collect();
    let held: Vec<Held<'_>> = held_lengths
        .iter()
        .zip(&ids)
        .map(|(r, id)| Held {
            id,
            features: r,
            reference: rippled(r[0]),
        })
        .collect();
    let training_ids: Vec<String> = (0..training.len()).map(|i| format!("t{i}")).collect();
    let training_refs: Vec<&str> = training_ids.iter().map(String::as_str).collect();
    let calibration = calibrate::run(
        &ctx,
        &fit,
        &domain(),
        &training_refs,
        &held,
        &calibrate::Settings::default(),
    )
    .expect("calibration");
    let flat: Vec<f64> = held_lengths.iter().map(|r| r[0]).collect();
    let reference = exchange::run(&ctx, &flat, 1, 1.0 - calibration.keep)
        .expect("reference")
        .reference()
        .clone();
    // The domain, descriptor, split record and training summary from an
    // ordinary rung, with the count corrected; the summary is otherwise not
    // this fit's, which nothing below reads.
    let template = rung(6);
    let mut model = template.model().clone();
    model.fit = fit;
    model.training.count = model.fit.points();
    model.calibration = calibration;
    model.forces = None;
    model.exchange = Some(reference);
    LearnedRung::new(&ctx, model).expect("rung")
}

/// A rung trained across 1.4 to 3.0 Bohr but calibrated only on 2.2 to 3.0,
/// on a correction with a short-range ripple the training spacing cannot
/// resolve: at 1.45 to 2.0 the envelope sees training data and keeps the
/// query, the interval measured where the correction is smooth under-covers
/// there, and the descriptor-space test is what drops it. Inside 2.2 to 3.0
/// both tests keep queries at their stated rate.
#[test]
fn a_query_the_calibration_never_measured_is_dropped() {
    let rung = narrowly_calibrated();
    let mut rng = SplitMix64(12);
    let (mut kept_by_envelope, mut covered, mut dropped) = (0_usize, 0_usize, 0_usize);
    let count = 200_usize;
    for _ in 0..count {
        let r = rng.between(1.45, 2.0);
        let decision = rung
            .decide(&Query {
                features: &[r],
                elements: None,
                target: None,
            })
            .expect("decision");
        if let Verdict::Eligible(correction) = decision.verdict {
            kept_by_envelope += 1;
            covered +=
                usize::from((correction.correction - rippled(r)).abs() <= correction.half_width);
        }
        if let Ruling::NotExchangeable { p_value, level, .. } = decision.ruling() {
            assert!(p_value <= level);
            dropped += 1;
        } else {
            assert!(
                matches!(decision.ruling(), Ruling::Dropped(_)),
                "r = {r}: {:?}",
                decision.ruling()
            );
        }
    }
    println!(
        "1.45 to 2.0 bohr: envelope kept {kept_by_envelope} of {count}, of which the interval \
         calibrated on 2.2 to 3.0 covered {covered}; the descriptor test dropped {dropped}"
    );
    assert!(kept_by_envelope >= count / 2, "{kept_by_envelope}");
    assert!(
        (covered as f64) < 0.9 * kept_by_envelope as f64,
        "the interval was expected to under-cover where it was never measured"
    );

    let mut used = 0_usize;
    for _ in 0..count {
        let r = rng.between(2.2, 3.0);
        let decision = rung
            .decide(&Query {
                features: &[r],
                elements: None,
                target: None,
            })
            .expect("decision");
        used += usize::from(decision.ruling().correction().is_some());
    }
    println!("2.2 to 3.0 bohr: {used} of {count} used");
    // Both tests at level 0.05: at least 1 − 2·0.05 kept, less three
    // standard errors.
    assert!(used as f64 >= (0.9 - 3.0 * (0.09_f64 / 200.0).sqrt()) * count as f64);
}

/// A stored reference must be the held-out descriptors of its calibration;
/// a rung written before the reference existed loads and reports the
/// envelope test alone.
#[test]
fn a_reference_is_bound_to_its_calibration() {
    let ctx = Ctx::new();
    let rung = rung(7);
    let mut moved = rung.model().clone();
    moved.exchange.as_mut().expect("reference").features[3] += 1e-3;
    let error = LearnedRung::new(&ctx, moved).expect_err("moved");
    assert!(
        matches!(&error, QError::InvalidInput { field, .. } if field == "learned.exchange.features"),
        "{error:?}"
    );
    let mut short = rung.model().clone();
    short.exchange.as_mut().expect("reference").features.pop();
    assert!(LearnedRung::new(&ctx, short).is_err());

    let mut without = rung.model().clone();
    without.exchange = None;
    let without = LearnedRung::new(&ctx, without).expect("a rung without a reference");
    let json = without.to_json().expect("json");
    assert!(
        !json.contains("\"exchange\""),
        "an absent reference is not written"
    );
    let reloaded = LearnedRung::from_json(&ctx, &json, &bond_length_contract()).expect("reload");
    let report = reloaded.exchangeability(&[2.0]).expect("report");
    assert!(report.descriptor_p_value.is_none() && report.descriptor_level.is_none());
    assert_eq!(report.exchangeable, report.envelope_passes());
}

/// Malformed references and queries are refused, a level no p-value can
/// reach is refused, and so are the size ceiling and cancellation.
#[test]
fn malformed_references_are_refused() {
    let ctx = Ctx::new();
    let field = |error: QError| match error {
        QError::InvalidInput { field, .. } => field,
        other => format!("{other:?}"),
    };
    let points: Vec<f64> = (0..20).map(f64::from).collect();
    assert_eq!(
        field(exchange::run(&ctx, &points[..9], 1, 0.05).expect_err("unreachable level")),
        "learned.exchange.level"
    );
    assert_eq!(exchange::minimum_records(0.05), 19);
    exchange::run(&ctx, &points[..19], 1, 0.05).expect("19 reach 0.05");
    assert_eq!(
        field(exchange::run(&ctx, &points, 3, 0.5).expect_err("ragged")),
        "learned.exchange.features"
    );
    assert_eq!(
        field(exchange::run(&ctx, &points, 1, 1.0).expect_err("level one")),
        "learned.exchange.level"
    );
    assert_eq!(
        field(exchange::run(&ctx, &points[..1], 1, 0.5).expect_err("one point")),
        "learned.exchange.features"
    );
    let mut nan = points.clone();
    nan[2] = f64::NAN;
    assert_eq!(
        field(exchange::run(&ctx, &nan, 1, 0.5).expect_err("nan")),
        "learned.exchange.features"
    );
    let many = vec![0.0; MAX_REFERENCE + 1];
    assert!(matches!(
        exchange::run(&ctx, &many, 1, 0.5).expect_err("ceiling"),
        QError::Unsupported { .. }
    ));
    let prepared = exchange::run(&ctx, &points, 2, 0.5).expect("reference");
    assert_eq!(
        field(prepared.test(&[1.0]).expect_err("short query")),
        "learned.features"
    );
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert!(matches!(
        exchange::run(&cancelled, &points, 1, 0.5),
        Err(QError::Cancelled { .. })
    ));
}
