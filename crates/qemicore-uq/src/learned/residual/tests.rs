//! The residual model on synthetic data: the group folds, the correction on
//! held-out groups, the domain flag, the stamp refusal and the stored-form
//! replay. No chemistry and no training on real data.

use super::*;
use qemicore_common::QError;

/// SplitMix64: a deterministic stream for the synthetic records.
struct Stream(u64);

impl Stream {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (z >> 11) as f64 / (1_u64 << 53) as f64
    }

    /// Roughly standard normal: the sum of twelve uniforms less six.
    fn normal(&mut self) -> f64 {
        (0..12).map(|_| self.next()).sum::<f64>() - 6.0
    }
}

const NAMES: [&str; 4] = ["a", "b", "c", "constant"];

fn stamp() -> Stamp {
    Stamp {
        quantity: "synthetic free energy, Hartree".into(),
        model: "synthetic base model".into(),
        level: "none".into(),
        engine: "test".into(),
        feature_schema: "synthetic/1".into(),
        feature_names: NAMES.iter().map(|name| (*name).to_string()).collect(),
    }
}

/// A base model whose error is a smooth function of three features plus
/// noise: `reference = base + 0.004·sin(a) + 0.002·b² − 0.001·c + ε`, with
/// records clustered in feature space by group.
fn set(groups: usize, per_group: usize, seed: u64) -> TrainingSet {
    let mut stream = Stream(seed);
    let mut records = Vec::new();
    for g in 0..groups {
        let centre = [
            3.0 * stream.next() - 1.5,
            2.0 * stream.next() - 1.0,
            2.0 * stream.next() - 1.0,
        ];
        for m in 0..per_group {
            let x = [
                centre[0] + 0.3 * stream.normal(),
                centre[1] + 0.3 * stream.normal(),
                centre[2] + 0.3 * stream.normal(),
            ];
            let base = -0.01 * stream.next();
            let truth = 0.004 * x[0].sin() + 0.002 * x[1] * x[1] - 0.001 * x[2];
            records.push(Record {
                id: format!("g{g}-m{m}"),
                group: format!("group-{g:02}"),
                features: vec![x[0], x[1], x[2], 78.4],
                elements: vec![1, 6, 8],
                base,
                reference: base + truth + 2e-4 * stream.normal(),
            });
        }
    }
    TrainingSet {
        stamp: stamp(),
        provenance: Provenance {
            dataset: "synthetic".into(),
            reference: "synthetic truth".into(),
            system_class: "synthetic clusters".into(),
            date: "2026-11-09".into(),
        },
        records,
    }
}

fn train(set: &TrainingSet) -> Model {
    let partitions = folds(&set.records, FOLDS, 7).unwrap();
    run(&Ctx::new(), set, &partitions[0], &Settings::default()).unwrap()
}

#[test]
fn folds_keep_groups_whole_and_are_a_function_of_labels() {
    let set = set(20, 4, 1);
    let partitions = folds(&set.records, 5, 3).unwrap();
    assert_eq!(partitions.len(), 5);
    let all: BTreeSet<&str> = set.records.iter().map(|r| r.group.as_str()).collect();
    for partition in &partitions {
        let mut seen = BTreeSet::new();
        for group in partition
            .training
            .iter()
            .chain(&partition.calibration)
            .chain(&partition.test)
        {
            assert!(seen.insert(group.as_str()), "{group} in two roles");
        }
        assert_eq!(seen, all);
        // Twenty groups of four into five folds: four groups a fold.
        assert_eq!(partition.test.len(), 4);
        assert_eq!(partition.calibration.len(), 4);
    }
    // Every group is tested exactly once.
    let tested: Vec<&String> = partitions.iter().flat_map(|p| &p.test).collect();
    assert_eq!(tested.len(), 20);
    // Reordering the records changes nothing.
    let mut reversed = set.records.clone();
    reversed.reverse();
    assert_eq!(folds(&reversed, 5, 3).unwrap(), partitions);
    assert_ne!(folds(&set.records, 5, 4).unwrap(), partitions);
    assert!(folds(&set.records, 2, 3).is_err());
}

#[test]
fn the_correction_helps_on_held_out_groups_and_states_its_coverage() {
    let set = set(30, 5, 11);
    let model = train(&set);
    let metrics = model.stored().test_metrics.clone().unwrap();
    println!("{metrics:#?}");
    assert_eq!(metrics.count, 30);
    assert!(
        metrics.corrected_mae < 0.6 * metrics.base_mae,
        "corrected {} vs base {}",
        metrics.corrected_mae,
        metrics.base_mae
    );
    // Thirty test records at nominal 0.90: a loose sanity bound only.
    assert!(metrics.coverage >= 0.7, "coverage {}", metrics.coverage);
    // The constant feature kept a unit scale.
    assert_eq!(model.stored().scale[3].to_bits(), 1.0_f64.to_bits());
    // The kernel kept is the better of the two trials.
    let trials = &model.stored().trials;
    assert_eq!(trials.len(), 2);
    let best = trials
        .iter()
        .map(|t| t.log_marginal_likelihood)
        .fold(f64::NEG_INFINITY, f64::max);
    assert_eq!(
        best.to_bits(),
        model.stored().log_marginal_likelihood.to_bits()
    );
}

#[test]
fn out_of_domain_queries_withhold_the_correction_and_say_why() {
    let set = set(30, 5, 11);
    let model = train(&set);
    let inside = &model.stored().training[0];
    let query = Query {
        features: &inside.features,
        elements: &inside.elements,
        base: inside.base,
    };
    let answer = model.apply(&stamp(), &query).unwrap();
    assert!(answer.applied && answer.domain.in_domain());
    let term = model.error_term(&answer);
    let info = term.calibration.as_ref().unwrap();
    assert_eq!(info.status, CalibrationStatus::Unverified);
    assert_eq!(term.basis, ConfidenceBasis::Calibrated);
    assert!((term.minus - (answer.value - answer.lower)).abs() < 1e-15);

    // An unseen element.
    let answer = model
        .apply(
            &stamp(),
            &Query {
                elements: &[1, 6, 35],
                ..query
            },
        )
        .unwrap();
    assert!(!answer.applied);
    assert_eq!(answer.domain.unseen_elements, vec![35]);
    assert_eq!(answer.value.to_bits(), inside.base.to_bits());
    let term = model.error_term(&answer);
    assert_eq!(
        term.calibration.as_ref().unwrap().status,
        CalibrationStatus::OutOfDomain
    );
    let base = &model.stored().base_interval;
    assert!((answer.upper - answer.lower - 2.0 * base.half_width).abs() < 1e-15);

    // A feature far outside the range, and a constant feature changed.
    let mut far = inside.features.clone();
    far[0] = 40.0;
    far[3] = 30.0;
    let answer = model
        .apply(
            &stamp(),
            &Query {
                features: &far,
                ..query
            },
        )
        .unwrap();
    assert!(!answer.applied);
    assert_eq!(answer.domain.out_of_range, vec!["a", "constant"]);
    assert!(answer.domain.variance_fraction > answer.domain.threshold);
}

#[test]
fn another_stamp_is_refused() {
    let set = set(25, 5, 5);
    let model = train(&set);
    let record = &model.stored().training[0];
    let query = Query {
        features: &record.features,
        elements: &record.elements,
        base: record.base,
    };
    let mut other = stamp();
    other.level = "RHF/STO-3G".into();
    let error = model.apply(&other, &query).unwrap_err();
    assert!(matches!(error, QError::Unsupported { .. }), "{error:?}");
    assert!(format!("{error:?}").contains("level"));
}

#[test]
fn the_stored_form_replays_bit_for_bit_and_refuses_tampering() {
    let set = set(25, 5, 9);
    let model = train(&set);
    let text = model.to_json().unwrap();
    let ctx = Ctx::new();
    let loaded = Model::from_json(&ctx, &text, &stamp()).unwrap();
    assert_eq!(loaded.hash(), model.hash());
    let record = &model.stored().calibration[0];
    let query = Query {
        features: &record.features,
        elements: &record.elements,
        base: record.base,
    };
    assert_eq!(
        loaded.apply(&stamp(), &query).unwrap(),
        model.apply(&stamp(), &query).unwrap()
    );

    let mut other = stamp();
    other.model = "another model".into();
    assert!(matches!(
        Model::from_json(&ctx, &text, &other).unwrap_err(),
        QError::Unsupported { .. }
    ));

    let mut tampered = model.stored().clone();
    tampered.interval.quantile *= 0.5;
    let text = serde_json::to_string(&tampered).unwrap();
    assert!(matches!(
        Model::from_json(&ctx, &text, &stamp()).unwrap_err(),
        QError::InvalidInput { .. }
    ));

    let mut tampered = model.stored().clone();
    tampered.calibration[0].reference += 1e-3;
    let text = serde_json::to_string(&tampered).unwrap();
    assert!(Model::from_json(&ctx, &text, &stamp()).is_err());
}

#[test]
fn malformed_partitions_and_records_are_refused() {
    let set = set(25, 5, 2);
    let ctx = Ctx::new();
    let mut partition = folds(&set.records, 5, 0).unwrap().remove(0);
    let duplicate = partition.training[0].clone();
    partition.calibration.push(duplicate);
    assert!(run(&ctx, &set, &partition, &Settings::default()).is_err());

    let partition = Partition {
        training: vec!["group-00".into()],
        calibration: vec!["no-such-group".into()],
        test: vec![],
    };
    assert!(run(&ctx, &set, &partition, &Settings::default()).is_err());

    let mut broken = set.clone();
    broken.records[3].reference = f64::NAN;
    let partition = folds(&broken.records, 5, 0).unwrap().remove(0);
    assert!(run(&ctx, &broken, &partition, &Settings::default()).is_err());
}
