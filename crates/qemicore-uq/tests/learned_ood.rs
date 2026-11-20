//! The envelope and the never-worse rule, measured.
#![allow(clippy::cast_precision_loss, clippy::float_cmp)] // Exact equalities are the point: bits kept, values copied.

mod learned_support;

use learned_support::{Diatomic, SplitMix64, bond_set, domain, draw};
use qemicore_common::ctx::Ctx;
use qemicore_uq::learned::descriptor::{self, Contract};
use qemicore_uq::learned::model_card::{self, Finding, Probe};
use qemicore_uq::learned::rung::Query;
use qemicore_uq::learned::train::{self, Record, TrainingSet};
use qemicore_uq::learned::{DropReason, LearnedRung, Verdict};

const RANGE: (f64, f64) = (1.4, 3.0);

fn bond_rung(seed: u64) -> LearnedRung {
    let lengths = draw(&mut SplitMix64(seed), 80, RANGE.0, RANGE.1);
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

/// Bond lengths at least 0.4 Bohr outside the training range, on both sides.
fn outside(rng: &mut SplitMix64, count: usize) -> Vec<f64> {
    (0..count)
        .map(|index| {
            if index % 2 == 0 {
                rng.between(RANGE.1 + 0.4, RANGE.1 + 2.5)
            } else {
                rng.between(0.6, RANGE.0 - 0.4)
            }
        })
        .collect()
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

/// Extrapolated bond lengths are dropped, in-distribution ones are kept at
/// the stated rate, and dropping was right: on every dropped point the error
/// the model would have made exceeds the widest interval it issues inside.
///
/// Twenty rungs, each with 40 held-out records, 50 fresh in-distribution
/// points and 50 extrapolated ones. Stated rates: at least 99% of the
/// extrapolated points dropped; in-distribution points kept at no less than
/// the keep probability 0.95 less three standard errors.
#[test]
fn extrapolations_are_dropped_and_dropping_them_was_right() {
    let ctx = Ctx::new();
    let (mut inside_count, mut inside_kept) = (0, 0);
    let (mut outside_count, mut outside_dropped, mut outside_beyond) = (0, 0, 0);
    let (mut error_sum, mut width_sum) = (0.0, 0.0);
    for seed in 0..20_u64 {
        let rung = bond_rung(500 + seed);
        let mut rng = SplitMix64(9000 + seed);
        let inside: Vec<[f64; 1]> = draw(&mut rng, 50, RANGE.0, RANGE.1)
            .into_iter()
            .map(|r| [r])
            .collect();
        let far: Vec<[f64; 1]> = outside(&mut rng, 50).into_iter().map(|r| [r]).collect();
        let card = model_card::build(&ctx, &rung, Some(&probes(&inside)), Some(&probes(&far)))
            .expect("card");
        let measured_inside = card.in_distribution.expect("measured");
        let measured_outside = card.out_of_distribution.expect("measured");
        inside_count += measured_inside.count;
        inside_kept += measured_inside.kept;
        outside_count += measured_outside.count;
        outside_dropped += measured_outside.dropped;
        outside_beyond += measured_outside.dropped_beyond_interval;
        error_sum += measured_outside.dropped_mean_abs_error * measured_outside.dropped as f64;
        width_sum += card.calibration.half_width.1;
        // A kept extrapolation would be a finding on the card.
        assert_eq!(
            measured_outside.kept > 0,
            card.known_failure_modes
                .iter()
                .any(|finding| matches!(finding, Finding::OutOfDistributionProbesKept { .. }))
        );
    }
    let kept = inside_kept as f64 / inside_count as f64;
    let dropped = outside_dropped as f64 / outside_count as f64;
    println!(
        "{inside_count} in-distribution points: {kept:.4} kept (keep 0.95, exact 39/41 = \
         0.9512); {outside_count} extrapolated points: {dropped:.4} dropped, {outside_beyond} \
         of them with an error beyond the widest in-distribution half-width; mean error on \
         dropped points {:.3e} Ha against a mean half-width of {:.3e} Ha",
        error_sum / outside_dropped as f64,
        width_sum / 20.0
    );
    // Beta(39, 2) between rungs plus binomial within, as in the coverage
    // tests: three standard errors of the pooled rate.
    let slack = 3.0 * ((39.0 * 2.0 / (41.0 * 41.0 * 42.0) + 0.95 * 0.05 / 50.0) / 20.0_f64).sqrt();
    assert!(kept >= 0.95 - slack, "kept {kept} below 0.95 - {slack}");
    assert!(
        dropped >= 0.99,
        "only {dropped} of the extrapolations were dropped"
    );
    assert_eq!(
        outside_beyond, outside_dropped,
        "a dropped point's error was inside the interval: dropping it was not shown right"
    );
}

/// A diatomic of the model chemistry as the reference descriptor sees it.
fn described(charges: [f64; 2], r: f64) -> Vec<f64> {
    descriptor::run(
        &Ctx::new(),
        &charges,
        &[[0.0, 0.0, 0.0], [0.0, 0.0, r]],
        &descriptor::Settings {
            max_atoms: 2,
            jacobian: false,
        },
    )
    .expect("descriptor")
    .features
}

/// An element the training set never contained is flagged twice over: by the
/// descriptor, whose Coulomb spectrum for charges (1, 17) is nowhere near
/// the training set's for (1, 9), and by name when the caller states the
/// elements.
#[test]
fn an_unseen_element_is_dropped_through_the_descriptor_and_by_name() {
    let lengths = draw(&mut SplitMix64(77), 60, RANGE.0, RANGE.1);
    let set = TrainingSet {
        domain: domain(),
        descriptor: Contract {
            name: descriptor::NAME.into(),
            version: descriptor::VERSION,
            length: 2,
        },
        records: lengths
            .iter()
            .enumerate()
            .map(|(index, &r)| Record {
                id: format!("hf-{index}"),
                features: described([1.0, 9.0], r),
                low: Diatomic::low(r),
                high: Diatomic::high(r),
                gradients: None,
                elements: vec![9, 1],
                atoms: 2,
            })
            .collect(),
    };
    let rung = train::run(
        &Ctx::new(),
        &set,
        &train::Settings {
            held_out_fraction: 0.5,
            ..train::Settings::default()
        },
    )
    .expect("rung");
    assert_eq!(rung.model().training.elements, vec![1, 9]);

    let probes = draw(&mut SplitMix64(78), 200, RANGE.0, RANGE.1);
    let mut kept_fluoride = 0;
    for &r in &probes {
        // Hydrogen chloride at a bond length the training set covers.
        let chloride = described([1.0, 17.0], r);
        let verdict = rung.predict(&chloride).expect("verdict");
        assert!(
            matches!(
                verdict,
                Verdict::Dropped(DropReason::OutOfDistribution { .. })
            ),
            "HCl at {r} was not dropped by the descriptor: {verdict:?}"
        );
        assert!(verdict.correction().is_none() && verdict.is_out_of_distribution());
        let named = rung
            .decide(&Query {
                features: &chloride,
                elements: Some(&[1, 17]),
                target: Some(1.0),
            })
            .expect("decision");
        assert_eq!(
            named.verdict,
            Verdict::Dropped(DropReason::UnseenElement { atomic_number: 17 })
        );
        assert_eq!(named.fallback, "morse");

        let fluoride = rung
            .decide(&Query {
                features: &described([1.0, 9.0], r),
                elements: Some(&[1, 9]),
                target: None,
            })
            .expect("decision");
        kept_fluoride += usize::from(fluoride.verdict.correction().is_some());
    }
    println!(
        "200 HCl geometries: all dropped; {kept_fluoride} of 200 HF geometries kept (keep 0.95)"
    );
    assert!(kept_fluoride >= 180);
}

/// The rule the contract applies. For a tight target the rung is ineligible,
/// for a loose one eligible, and out of distribution it is never eligible
/// whatever the target.
#[test]
fn the_rung_is_eligible_only_inside_the_envelope_and_within_the_target() {
    let rung = bond_rung(1);
    let calibration = &rung.model().calibration;
    let half_width = calibration.quantile;
    assert!(half_width > 0.0);

    // A training bond length is inside the envelope by construction.
    let inside = [rung.model().fit.features[0]];
    let Verdict::Eligible(open) = rung.predict(&inside).expect("verdict") else {
        panic!("a training configuration was dropped");
    };
    assert_eq!(open.half_width, half_width);
    assert_eq!(open.coverage, 0.90);

    let tight = rung.eligible(&inside, 0.5 * half_width).expect("verdict");
    assert_eq!(
        tight,
        Verdict::Dropped(DropReason::IntervalExceedsTarget {
            half_width,
            target: 0.5 * half_width
        })
    );
    assert!(!tight.is_out_of_distribution());
    // The boundary is inclusive: a half-width equal to the target meets it.
    assert_eq!(
        rung.eligible(&inside, half_width).expect("verdict"),
        Verdict::Eligible(open)
    );
    assert_eq!(
        rung.eligible(&inside, 2.0 * half_width).expect("verdict"),
        Verdict::Eligible(open)
    );

    // Out of distribution: no target is loose enough, and no interval comes
    // back to be misread.
    for r in [0.7, 3.6, 5.0, 40.0] {
        for target in [1e-9, 1.0, 1e9, f64::MAX] {
            let verdict = rung.eligible(&[r], target).expect("verdict");
            let Verdict::Dropped(DropReason::OutOfDistribution {
                statistic,
                threshold,
            }) = verdict
            else {
                panic!("r = {r} with target {target} was not dropped as out of distribution");
            };
            assert!(statistic > threshold);
            assert_eq!(threshold, calibration.threshold);
        }
    }

    // Eligibility implies both conditions, over a sweep through and beyond
    // the range.
    let mut eligible = 0;
    for step in 0..400 {
        let r = 0.8 + 3.2 * f64::from(step) / 399.0;
        for target in [0.3 * half_width, half_width, 3.0 * half_width] {
            if let Verdict::Eligible(correction) = rung.eligible(&[r], target).expect("verdict") {
                eligible += 1;
                assert!(correction.statistic <= calibration.threshold);
                assert!(correction.half_width <= target);
                assert!(
                    (RANGE.0 - 0.2..=RANGE.1 + 0.2).contains(&r),
                    "eligible at r = {r}"
                );
            }
        }
    }
    assert!(eligible > 0);

    for target in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let error = rung.eligible(&inside, target).expect_err("target");
        assert_eq!(error.code(), "INVALID_INPUT");
    }
    for features in [&[][..], &[1.0, 2.0][..], &[f64::NAN][..]] {
        assert_eq!(rung.predict(features).unwrap_err().code(), "INVALID_INPUT");
    }
}
