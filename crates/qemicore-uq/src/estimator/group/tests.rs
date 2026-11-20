use super::*;
use crate::estimator::{estimate, split};
use qemicore_common::QError;
use qemicore_common::schema::error_term::{CalibrationStatus, TermKind};
use qemicore_common::units::Energy;

fn rows<'a>(data: &[(&'a str, &'a str, f64)]) -> Vec<Observation<'a>> {
    data.iter()
        .map(|&(id, group, residual)| Observation {
            id,
            group,
            residual,
        })
        .collect()
}

fn source<'a>(training: &'a [Observation<'a>], calibration: &'a [Observation<'a>]) -> Source<'a> {
    Source {
        training,
        calibration,
        dataset: "synthetic",
        engine: "native-test",
        method: "HF",
        basis: "test",
        reference: "exact synthetic reference",
        quantity: "energy",
        system_class: "declared fixture",
        units: ResidualUnits::Hartree,
    }
}

/// The same observations for the existing observation-level estimator, which
/// ignores group labels: the independent reference for singleton groups.
fn ungrouped<'a>(grouped: &[Observation<'a>]) -> Vec<split::Observation<'a>> {
    grouped
        .iter()
        .map(|row| split::Observation {
            id: row.id,
            residual: row.residual,
        })
        .collect()
}

fn ungrouped_source<'a>(
    training: &'a [split::Observation<'a>],
    calibration: &'a [split::Observation<'a>],
) -> split::Source<'a> {
    split::Source {
        training,
        calibration,
        dataset: "synthetic",
        engine: "native-test",
        method: "HF",
        basis: "test",
        reference: "exact synthetic reference",
        quantity: "energy",
        system_class: "declared fixture",
        units: ResidualUnits::Hartree,
    }
}

fn message(error: QError) -> String {
    match error {
        QError::InvalidInput { field, message } => {
            assert_eq!(field, "error_estimator");
            message
        }
        other => panic!("expected an invalid-input refusal, got {other:?}"),
    }
}

#[test]
fn one_largest_score_per_group_sets_the_rank_over_groups() {
    let training = rows(&[
        ("t0", "T", 1.0),
        ("t1", "T", 5.0),
        ("t2", "U", 3.0),
        ("t3", "U", 9.0),
    ]);
    // Training median 4. Member scores, then the largest per group:
    //   A {2, 4} -> 4   B {1} -> 1   C {2, 7, 0} -> 7   D {0.5} -> 0.5   E {1, 1.5} -> 1.5
    // Sorted group scores [0.5, 1, 1.5, 4, 7] over G = 5 groups.
    let calibration = rows(&[
        ("c0", "A", 2.0),
        ("c1", "A", 8.0),
        ("c2", "B", 3.0),
        ("c3", "C", 6.0),
        ("c4", "C", -3.0),
        ("c5", "C", 4.0),
        ("c6", "D", 4.5),
        ("c7", "E", 5.0),
        ("c8", "E", 2.5),
    ]);
    let ctx = Ctx::new();
    let model = GroupSplitEstimator::new(&ctx, source(&training, &calibration)).unwrap();
    assert_eq!(model.calibration_groups(), 5);
    // Rank ceil(0.5 * 6) = 3 -> 1.5; rank ceil(0.75 * 6) = 5 -> 7.
    let half = estimate(&ctx, &model, &model.request(0.5)).unwrap();
    assert_eq!(half.prediction().median.to_bits(), 4.0_f64.to_bits());
    assert_eq!(half.prediction().half_width.to_bits(), 1.5_f64.to_bits());
    assert_eq!(half.prediction().sample_count, 5);
    let term = half.energy_term(TermKind::Method, None).unwrap();
    assert_eq!((term.minus, term.plus), (5.5, 0.0));
    let info = term.calibration.unwrap();
    assert_eq!(info.status, CalibrationStatus::BenchmarkOnly);
    assert_eq!(info.sample_count, 5);
    assert_eq!(info.estimator.unwrap().implementation, IMPLEMENTATION);
    let high = estimate(&ctx, &model, &model.request(0.75)).unwrap();
    assert_eq!(high.prediction().half_width.to_bits(), 7.0_f64.to_bits());
    assert_ne!(high.record().request_hash, half.record().request_hash);
    assert_eq!(high.record().model_hash, half.record().model_hash);
    let rationale = &high.prediction().rationale;
    assert!(rationale.contains("4 training"));
    assert!(rationale.contains("9 held-out observations in 5 declared groups"));
    assert!(rationale.contains("exchangeable"));
    assert!(rationale.contains("across groups is not addressed"));
    // Five groups cannot carry 0.9 although nine observations could.
    assert!(
        message(estimate(&ctx, &model, &model.request(0.9)).unwrap_err())
            .contains("groups cannot support")
    );
    // The nine observations taken one by one give sorted scores
    // [0, 0.5, 1, 1, 1.5, 2, 2, 4, 7]: rank ceil(0.75 * 10) = 8 -> 4, below 7.
    let (plain_training, plain_calibration) = (ungrouped(&training), ungrouped(&calibration));
    let plain =
        split::SplitEstimator::new(&ctx, ungrouped_source(&plain_training, &plain_calibration))
            .unwrap();
    let observed = estimate(&ctx, &plain, &plain.request(0.75)).unwrap();
    assert_eq!(
        observed.prediction().half_width.to_bits(),
        4.0_f64.to_bits()
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn group_width_is_not_ordered_against_the_observation_level_width() {
    // One six-member group of large scores beside five singletons. Groups
    // weigh equally, so the group quantile sits among the singletons:
    //   group scores [1, 2, 3, 4, 5, 10], rank ceil(0.5 * 7) = 4 -> 4
    //   observations [1, 2, 3, 4, 5, 10 x6], rank ceil(0.5 * 12) = 6 -> 10
    let training = rows(&[("t0", "T", 0.0)]);
    let calibration = rows(&[
        ("b0", "big", 10.0),
        ("b1", "big", -10.0),
        ("b2", "big", 10.0),
        ("b3", "big", 10.0),
        ("b4", "big", -10.0),
        ("b5", "big", 10.0),
        ("s1", "one", 1.0),
        ("s2", "two", -2.0),
        ("s3", "three", 3.0),
        ("s4", "four", -4.0),
        ("s5", "five", 5.0),
    ]);
    let ctx = Ctx::new();
    let model = GroupSplitEstimator::new(&ctx, source(&training, &calibration)).unwrap();
    let grouped = estimate(&ctx, &model, &model.request(0.5)).unwrap();
    assert_eq!(grouped.prediction().half_width.to_bits(), 4.0_f64.to_bits());
    assert_eq!(grouped.prediction().sample_count, 6);
    let (plain_training, plain_calibration) = (ungrouped(&training), ungrouped(&calibration));
    let plain =
        split::SplitEstimator::new(&ctx, ungrouped_source(&plain_training, &plain_calibration))
            .unwrap();
    let observed = estimate(&ctx, &plain, &plain.request(0.5)).unwrap();
    assert_eq!(
        observed.prediction().half_width.to_bits(),
        10.0_f64.to_bits()
    );
    assert_eq!(observed.prediction().sample_count, 11);
}

/// Member index to group index for the given group sizes.
fn owners(sizes: &[usize]) -> Vec<usize> {
    sizes
        .iter()
        .enumerate()
        .flat_map(|(group, &size)| std::iter::repeat_n(group, size))
        .collect()
}

#[test]
fn exhaustive_leave_one_group_out_covers_whole_groups_at_least_the_finite_rank() {
    // Every population over three values (all tie patterns) for each grouping,
    // including unequal sizes. Conditional on the fixed training fit, holding
    // out each group in turn makes calibration and test groups exchangeable
    // without replacement. A held-out group counts only when every one of its
    // members is covered, checked member by member from the raw values rather
    // than through the estimator's own group score. No RNG.
    let ctx = Ctx::new();
    let ids = ["p0", "p1", "p2", "p3", "p4", "p5", "p6"];
    let labels = ["g0", "g1", "g2", "g3", "g4"];
    let coverages = [(1_u32, 2_u32), (3, 4)];
    let mut populations = 0_usize;
    for sizes in [
        &[1_usize, 1, 1, 1, 1][..],
        &[2, 1, 3, 1],
        &[1, 2, 1, 2, 1],
        &[3, 1, 1, 2],
    ] {
        let owner = owners(sizes);
        let (total, groups) = (owner.len(), sizes.len());
        for bias in [-3.0, 10.0] {
            let training = rows(&[("training", "training", bias)]);
            for population in 0..3_usize.pow(u32::try_from(total).unwrap()) {
                let mut code = population;
                let values: Vec<f64> = (0..total)
                    .map(|_| {
                        let value = [-5.0, 1.0, 8.0][code % 3];
                        code /= 3;
                        value
                    })
                    .collect();
                let mut covered = [0_usize; 2];
                for held in 0..groups {
                    let calibration: Vec<_> = (0..total)
                        .filter(|&i| owner[i] != held)
                        .map(|i| Observation {
                            id: ids[i],
                            group: labels[owner[i]],
                            residual: values[i],
                        })
                        .collect();
                    let model =
                        GroupSplitEstimator::new(&ctx, source(&training, &calibration)).unwrap();
                    assert_eq!(model.calibration_groups(), groups - 1);
                    for (slot, &(numerator, denominator)) in coverages.iter().enumerate() {
                        let coverage = f64::from(numerator) / f64::from(denominator);
                        let result = estimate(&ctx, &model, &model.request(coverage)).unwrap();
                        let whole = (0..total)
                            .filter(|&i| owner[i] == held)
                            .all(|i| (values[i] - bias).abs() <= result.prediction().half_width);
                        covered[slot] += usize::from(whole);
                    }
                }
                for (slot, &(numerator, denominator)) in coverages.iter().enumerate() {
                    // ceil(c * G): the count the rank ceil(c * ((G - 1) + 1)) guarantees.
                    let minimum = (numerator as usize * groups).div_ceil(denominator as usize);
                    assert!(
                        covered[slot] >= minimum,
                        "sizes {sizes:?}, population {population}, bias {bias}, coverage {numerator}/{denominator}: {} < {minimum}",
                        covered[slot]
                    );
                }
                populations += 1;
            }
        }
    }
    assert_eq!(populations, 2 * (243 + 3 * 2187));
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn observation_level_quantile_can_miss_whole_groups_where_the_group_score_does_not() {
    // Three pairs {0, 10} and two singletons {0}, bias 0, coverage 1/2, so at
    // least ceil(5 / 2) = 3 held-out groups must be wholly covered. Scoring
    // observations one by one, holding out a pair leaves [0, 0, 0, 0, 10, 10]
    // with rank 4 -> 0 and misses the pair's 10: only the two singletons are
    // covered. One score per group gives [0, 0, 10, 10] or [0, 10, 10, 10] with
    // rank 3 -> 10 and covers all five.
    let ctx = Ctx::new();
    let ids = ["p0", "p1", "p2", "p3", "p4", "p5", "p6", "p7"];
    let labels = ["g0", "g1", "g2", "g3", "g4"];
    let owner = owners(&[2, 2, 2, 1, 1]);
    let values = [0.0, 10.0, 0.0, 10.0, 0.0, 10.0, 0.0, 0.0];
    let training = rows(&[("training", "training", 0.0)]);
    let plain_training = ungrouped(&training);
    let (mut by_group, mut by_observation) = (0, 0);
    for held in 0..5 {
        let calibration: Vec<_> = (0..8)
            .filter(|&i| owner[i] != held)
            .map(|i| Observation {
                id: ids[i],
                group: labels[owner[i]],
                residual: values[i],
            })
            .collect();
        let whole = |half_width: f64| {
            (0..8)
                .filter(|&i| owner[i] == held)
                .all(|i| values[i].abs() <= half_width)
        };
        let model = GroupSplitEstimator::new(&ctx, source(&training, &calibration)).unwrap();
        let grouped = estimate(&ctx, &model, &model.request(0.5)).unwrap();
        by_group += usize::from(whole(grouped.prediction().half_width));
        let plain_calibration = ungrouped(&calibration);
        let plain =
            split::SplitEstimator::new(&ctx, ungrouped_source(&plain_training, &plain_calibration))
                .unwrap();
        let observed = estimate(&ctx, &plain, &plain.request(0.5)).unwrap();
        by_observation += usize::from(whole(observed.prediction().half_width));
    }
    assert_eq!(by_group, 5);
    assert_eq!(by_observation, 2);
}

#[test]
fn singleton_groups_reproduce_the_observation_level_estimator_bit_for_bit() {
    // Deterministic tie-rich residuals; every observation is its own group.
    let ids: Vec<String> = (0..48).map(|i| format!("o{i:02}")).collect();
    let value = |i: u32| f64::from((i * 37 + 11) % 17) * 0.25 - 1.5;
    let all: Vec<Observation<'_>> = (0..48_u32)
        .map(|i| Observation {
            id: &ids[i as usize],
            group: &ids[i as usize],
            residual: value(i),
        })
        .collect();
    let plain_all = ungrouped(&all);
    let ctx = Ctx::new();
    let above_half = f64::from_bits(0.5_f64.to_bits() + 1);
    let below_half = f64::from_bits(0.5_f64.to_bits() - 1);
    let (mut supported, mut refused) = (0, 0);
    for n in 1..=40 {
        let grouped = GroupSplitEstimator::new(&ctx, source(&all[..8], &all[8..8 + n])).unwrap();
        let plain = split::SplitEstimator::new(
            &ctx,
            ungrouped_source(&plain_all[..8], &plain_all[8..8 + n]),
        )
        .unwrap();
        assert_eq!(grouped.calibration_groups(), n);
        assert_ne!(grouped.identity(), plain.identity());
        for coverage in [0.1, below_half, 0.5, above_half, 0.75, 0.9, 0.95, 0.999] {
            let request = grouped.request(coverage);
            assert_eq!(request, plain.request(coverage));
            match (
                estimate(&ctx, &grouped, &request),
                estimate(&ctx, &plain, &request),
            ) {
                (Ok(group), Ok(observation)) => {
                    let (group, observation) = (group.prediction(), observation.prediction());
                    assert_eq!(group.median.to_bits(), observation.median.to_bits());
                    assert_eq!(group.half_width.to_bits(), observation.half_width.to_bits());
                    assert_eq!(group.sample_count, observation.sample_count);
                    supported += 1;
                }
                (Err(group), Err(observation)) => {
                    assert_eq!(group.code(), observation.code());
                    refused += 1;
                }
                (group, observation) => panic!(
                    "n {n}, coverage {coverage}: group {group:?} against observation {observation:?}"
                ),
            }
        }
    }
    assert_eq!(supported + refused, 40 * 8);
    assert!(supported > 200 && refused > 50, "{supported} {refused}");
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn exact_binary_rank_over_groups_never_nudges_requested_coverage_down() {
    for denominator in [2_u32, 4, 8, 16, 256, 65536] {
        for numerator in [1, denominator / 2, denominator - 1] {
            let coverage = f64::from(numerator) / f64::from(denominator);
            for groups in [1_usize, 4, 9, 19, 63, 1023, MAX_OBSERVATIONS] {
                let expected = (u128::from(numerator) * (groups as u128 + 1))
                    .div_ceil(u128::from(denominator));
                match group_rank(coverage, groups) {
                    Ok(rank) => assert_eq!(rank as u128, expected),
                    Err(_) => assert!(expected > groups as u128),
                }
            }
        }
    }
    assert!(group_rank(0.9, 9).is_err());
    assert_eq!(group_rank(0.9, 10).unwrap(), 10);
    assert_eq!(group_rank(0.95, 19).unwrap(), 19);
    assert_eq!(group_rank(f64::from_bits(1), 1).unwrap(), 1);
    for coverage in [0.0, -0.0, -1.0, 1.0, f64::NAN, f64::INFINITY] {
        assert!(group_rank(coverage, 100).is_err());
    }
    assert!(group_rank(0.5, 0).is_err());
    assert!(group_rank(0.5, usize::MAX).is_err());
}

#[test]
fn too_few_groups_are_refused_however_many_observations_they_hold() {
    // Thirty held-out observations support 0.9 one by one (rank 28 of 30).
    // In nine groups they do not (rank 10 of 9); in ten they do, and the tenth
    // smallest of ten group scores is the largest score of all.
    let ids: Vec<String> = (0..30).map(|i| format!("c{i:02}")).collect();
    let labels: Vec<String> = (0..10).map(|i| format!("group-{i}")).collect();
    let training = rows(&[("t0", "T", 0.0)]);
    let ctx = Ctx::new();
    for groups in [9_usize, 10] {
        let calibration: Vec<_> = (0..30_u32)
            .map(|i| Observation {
                id: &ids[i as usize],
                group: &labels[i as usize % groups],
                residual: f64::from(i) - 12.0,
            })
            .collect();
        let model = GroupSplitEstimator::new(&ctx, source(&training, &calibration)).unwrap();
        assert_eq!(model.calibration_groups(), groups);
        let request = model.request(0.9);
        let result = estimate(&ctx, &model, &request);
        if groups == 9 {
            assert!(model.workspace_bytes(&request).is_err());
            assert!(message(result.unwrap_err()).contains("groups cannot support"));
        } else {
            let result = result.unwrap();
            assert_eq!(result.prediction().half_width.to_bits(), 17.0_f64.to_bits());
            assert_eq!(result.prediction().sample_count, 10);
        }
        let plain_training = ungrouped(&training);
        let plain_calibration = ungrouped(&calibration);
        let plain =
            split::SplitEstimator::new(&ctx, ungrouped_source(&plain_training, &plain_calibration))
                .unwrap();
        assert!(estimate(&ctx, &plain, &plain.request(0.9)).is_ok());
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn crossing_groups_duplicate_ids_nonfinite_data_and_invalid_metadata_are_not_dropped() {
    let training = rows(&[("t0", "T", 0.0), ("t1", "U", 2.0)]);
    let calibration = rows(&[("c0", "A", 0.0), ("c1", "A", 1.0), ("c2", "B", 2.0)]);
    let ctx = Ctx::new();
    assert!(GroupSplitEstimator::new(&ctx, source(&training, &calibration)).is_ok());
    // A declared group may not straddle the bias fit and the score sample.
    for crossing in ["T", "U"] {
        let mut changed = calibration.clone();
        changed[2].group = crossing;
        assert!(
            message(GroupSplitEstimator::new(&ctx, source(&training, &changed)).unwrap_err())
                .contains("both training and calibration")
        );
    }
    let mut changed = training.clone();
    changed[0].group = "A";
    assert!(
        message(GroupSplitEstimator::new(&ctx, source(&changed, &calibration)).unwrap_err())
            .contains("both training and calibration")
    );
    for bad in ["t0", "c0", "", "   "] {
        let mut changed = calibration.clone();
        changed[1].id = bad;
        assert!(GroupSplitEstimator::new(&ctx, source(&training, &changed)).is_err());
    }
    let long = "x".repeat(1025);
    for bad in ["", "   ", long.as_str()] {
        let mut changed = calibration.clone();
        changed[1].group = bad;
        assert!(GroupSplitEstimator::new(&ctx, source(&training, &changed)).is_err());
        let mut changed = training.clone();
        changed[1].group = bad;
        assert!(GroupSplitEstimator::new(&ctx, source(&changed, &calibration)).is_err());
    }
    // "A " beside "A" would be a third calibration group. Labels are compared
    // byte for byte, so the slip is refused instead of raising the rank's sample.
    for padded in ["A ", " A", "A\n", "\tB", "C\u{a0}"] {
        let mut changed = calibration.clone();
        changed[1].group = padded;
        assert!(
            message(GroupSplitEstimator::new(&ctx, source(&training, &changed)).unwrap_err())
                .contains("leading or trailing whitespace"),
            "{padded:?}"
        );
        let mut changed = training.clone();
        changed[1].group = padded;
        assert!(
            message(GroupSplitEstimator::new(&ctx, source(&changed, &calibration)).unwrap_err())
                .contains("leading or trailing whitespace"),
            "{padded:?}"
        );
    }
    // Case and inner spacing are part of a label: a declared third group.
    for distinct in ["a", "A A"] {
        let mut changed = calibration.clone();
        changed[1].group = distinct;
        let model = GroupSplitEstimator::new(&ctx, source(&training, &changed)).unwrap();
        assert_eq!(model.calibration_groups(), 3);
    }
    let mut duplicate_training = training.clone();
    duplicate_training[1].id = "t0";
    assert!(GroupSplitEstimator::new(&ctx, source(&duplicate_training, &calibration)).is_err());
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut changed = calibration.clone();
        changed[0].residual = value;
        assert!(GroupSplitEstimator::new(&ctx, source(&training, &changed)).is_err());
        let mut changed = training.clone();
        changed[0].residual = value;
        assert!(GroupSplitEstimator::new(&ctx, source(&changed, &calibration)).is_err());
    }
    assert!(GroupSplitEstimator::new(&ctx, source(&[], &calibration)).is_err());
    assert!(GroupSplitEstimator::new(&ctx, source(&training, &[])).is_err());
    // These rows also repeat one identity and overrun the metadata bound, so
    // the refusal is read: it must be the observation bound's own.
    let oversized = vec![calibration[0]; MAX_OBSERVATIONS];
    assert!(
        message(GroupSplitEstimator::new(&ctx, source(&training, &oversized)).unwrap_err())
            .contains("at most 1048576 total observations")
    );
    let mut bad = source(&training, &calibration);
    bad.reference = &long;
    assert!(GroupSplitEstimator::new(&ctx, bad).is_err());
    bad.reference = " ";
    assert!(GroupSplitEstimator::new(&ctx, bad).is_err());
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn model_hash_binds_group_membership_values_ids_and_all_source_metadata() {
    let training = rows(&[("t0", "T", 0.0), ("t1", "U", 2.0)]);
    let calibration = rows(&[
        ("c0", "A", 0.0),
        ("c1", "A", 1.0),
        ("c2", "B", 2.0),
        ("c3", "B", 5.0),
    ]);
    let ctx = Ctx::new();
    let src = source(&training, &calibration);
    let original = GroupSplitEstimator::new(&ctx, src).unwrap().identity;
    assert_eq!(original.implementation, IMPLEMENTATION);
    for mutation in 0..8 {
        let mut changed = src;
        match mutation {
            0 => changed.dataset = "different",
            1 => changed.engine = "different",
            2 => changed.method = "different",
            3 => changed.basis = "different",
            4 => changed.reference = "different",
            5 => changed.quantity = "different",
            6 => changed.system_class = "different",
            _ => changed.units = ResidualUnits::Dimensionless,
        }
        assert_ne!(
            GroupSplitEstimator::new(&ctx, changed).unwrap().identity,
            original
        );
    }
    for mutation in 0..8 {
        let mut train = training.clone();
        let mut cal = calibration.clone();
        match mutation {
            0 => cal[0].residual = 0.25,
            1 => train[0].residual = 0.25,
            2 => cal[0].id = "renamed",
            // Membership alone: move one observation to the other group, split
            // a group, merge the two groups, and regroup the training sample.
            3 => cal[1].group = "B",
            4 => cal[1].group = "C",
            5 => cal.iter_mut().for_each(|row| row.group = "A"),
            6 => train[1].group = "T",
            _ => cal.swap(0, 3),
        }
        assert_ne!(
            GroupSplitEstimator::new(&ctx, source(&train, &cal))
                .unwrap()
                .identity,
            original,
            "mutation {mutation}"
        );
    }
}

#[test]
fn fitted_numbers_ignore_observation_order_and_group_names_but_not_membership() {
    let training = rows(&[("t0", "T", 1.0), ("t1", "U", 2.0), ("t2", "V", 6.0)]);
    let calibration = rows(&[
        ("c0", "A", 0.0),
        ("c1", "A", 9.0),
        ("c2", "B", 3.0),
        ("c3", "C", 4.0),
        ("c4", "C", -1.0),
        ("c5", "D", 2.5),
    ]);
    let ctx = Ctx::new();
    let fit = |training: &[Observation<'_>], calibration: &[Observation<'_>]| {
        let model = GroupSplitEstimator::new(&ctx, source(training, calibration)).unwrap();
        let result = estimate(&ctx, &model, &model.request(0.5)).unwrap();
        (
            result.prediction().median.to_bits(),
            result.prediction().half_width.to_bits(),
            result.record().model_hash.clone(),
        )
    };
    // Median 2; group scores A 7, B 1, C 3, D 0.5 -> sorted [0.5, 1, 3, 7];
    // rank ceil(0.5 * 5) = 3 -> 3.
    let original = fit(&training, &calibration);
    assert_eq!(original.0, 2.0_f64.to_bits());
    assert_eq!(original.1, 3.0_f64.to_bits());
    let mut reordered = calibration.clone();
    reordered.reverse();
    reordered.swap(1, 4);
    let mut shuffled_training = training.clone();
    shuffled_training.rotate_left(1);
    let permuted = fit(&shuffled_training, &reordered);
    assert_eq!((permuted.0, permuted.1), (original.0, original.1));
    assert_ne!(permuted.2, original.2);
    let mut renamed = calibration.clone();
    for row in &mut renamed {
        row.group = match row.group {
            "A" => "zeta",
            "B" => "alpha",
            "C" => "mu",
            _ => "beta",
        };
    }
    let relabelled = fit(&training, &renamed);
    assert_eq!((relabelled.0, relabelled.1), (original.0, original.1));
    assert_ne!(relabelled.2, original.2);
    // Membership does matter: merging A, B and C leaves two groups with scores
    // [0.5, 7], and rank ceil(0.5 * 3) = 2 -> 7.
    let mut merged = calibration.clone();
    for row in &mut merged {
        if row.group != "D" {
            row.group = "A";
        }
    }
    let coarse = fit(&training, &merged);
    assert_eq!(coarse.0, original.0);
    assert_eq!(coarse.1, 7.0_f64.to_bits());
}

#[test]
fn recorded_domain_checks_and_dimensionless_scaling_stay_benchmark_only() {
    let training = rows(&[("t0", "T", 0.25)]);
    let calibration = rows(&[("c0", "A", 0.0), ("c1", "B", 0.5), ("c2", "C", 1.0)]);
    let ctx = Ctx::new();
    let mut src = source(&training, &calibration);
    src.units = ResidualUnits::Dimensionless;
    let model = GroupSplitEstimator::new(&ctx, src).unwrap();
    let request = model.request(0.5);
    for mutation in 0..6 {
        let mut bad = request.clone();
        match mutation {
            0 => bad.method = "KS".into(),
            1 => bad.basis = "different".into(),
            2 => bad.quantity = "dipole".into(),
            3 => bad.system_class = "different".into(),
            4 => bad.units = ResidualUnits::Hartree,
            _ => bad.coverage = 0.99,
        }
        assert!(estimate(&ctx, &model, &bad).is_err());
        assert!(model.workspace_bytes(&bad).is_err());
    }
    let result = estimate(&ctx, &model, &request).unwrap();
    assert!(result.energy_term(TermKind::Method, None).is_err());
    let term = result
        .energy_term(TermKind::Method, Some(Energy::hartree(2.0)))
        .unwrap();
    assert_eq!((term.minus, term.plus), (1.0, 0.0));
    let info = term.calibration.unwrap();
    assert_eq!(info.status, CalibrationStatus::BenchmarkOnly);
    assert_eq!(info.estimator.unwrap().implementation, IMPLEMENTATION);
    let mut lower_case = request;
    lower_case.method.make_ascii_lowercase();
    assert_eq!(estimate(&ctx, &model, &lower_case).unwrap(), result);
}

#[test]
fn exact_admission_occupied_budgets_cancellation_and_refunds() {
    let training = rows(&[("t0", "T", 0.0)]);
    let calibration = rows(&[("c0", "A", 0.0), ("c1", "A", 1.0), ("c2", "B", 2.0)]);
    let src = source(&training, &calibration);
    let bytes = validation_bytes(&Ctx::new(), src).unwrap();
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert_eq!(
        GroupSplitEstimator::new(&short, src).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);
    let exact = Ctx::new().with_memory_limit(bytes);
    let model = GroupSplitEstimator::new(&exact, src).unwrap();
    assert_eq!(exact.memory().used(), 0);
    let request = model.request(0.5);
    let prediction_bytes = model.workspace_bytes(&request).unwrap();
    let direct = Ctx::new().with_memory_limit(prediction_bytes);
    assert!(model.predict(&direct, &request).is_ok());
    assert_eq!(direct.memory().used(), 0);
    let starved = Ctx::new().with_memory_limit(prediction_bytes - 1);
    assert_eq!(
        model.predict(&starved, &request).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(starved.memory().used(), 0);
    let total = prediction_bytes + (1 << 20);
    let dispatch = Ctx::new().with_memory_limit(total);
    assert!(estimate(&dispatch, &model, &request).is_ok());
    let occupied = Reservation::new(&dispatch, 1 << 20).unwrap();
    assert!(estimate(&dispatch, &model, &request).is_err());
    drop(occupied);
    assert_eq!(dispatch.memory().used(), 0);
    assert!(estimate(&dispatch, &model, &request).is_ok());
    let short = Ctx::new().with_memory_limit(total - 1);
    assert!(estimate(&short, &model, &request).is_err());
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert_eq!(
        GroupSplitEstimator::new(&cancelled, src)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(
        estimate(&cancelled, &model, &request).unwrap_err().code(),
        "CANCELLED"
    );
    assert_eq!(
        model.predict(&cancelled, &request).unwrap_err().code(),
        "CANCELLED"
    );
    assert_eq!(cancelled.memory().used(), 0);
}

#[test]
fn concurrent_callers_at_one_two_and_eight_workers_get_identical_bits() {
    let ids: Vec<String> = (0..64).map(|i| format!("c{i:02}")).collect();
    let labels: Vec<String> = (0..16).map(|i| format!("group-{i:02}")).collect();
    let training = rows(&[("t0", "T", 0.5), ("t1", "T", -1.5), ("t2", "U", 0.75)]);
    let calibration: Vec<_> = (0..64_u32)
        .map(|i| Observation {
            id: &ids[i as usize],
            group: &labels[(i as usize * 7) % 16],
            residual: f64::from((i * 29 + 5) % 23) * 0.125 - 1.0,
        })
        .collect();
    let model = GroupSplitEstimator::new(&Ctx::new(), source(&training, &calibration)).unwrap();
    let request = model.request(0.75);
    let serial = estimate(&Ctx::new(), &model, &request).unwrap();
    assert_eq!(serial.prediction().sample_count, 16);
    for workers in [1, 2, 8] {
        let results: Vec<_> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..workers)
                .map(|_| scope.spawn(|| estimate(&Ctx::new(), &model, &request).unwrap()))
                .collect();
            handles
                .into_iter()
                .map(|handle| handle.join().unwrap())
                .collect()
        });
        assert_eq!(results.len(), workers);
        for result in results {
            assert_eq!(result, serial);
            assert_eq!(
                result.prediction().half_width.to_bits(),
                serial.prediction().half_width.to_bits()
            );
            assert_eq!(
                result.prediction().median.to_bits(),
                serial.prediction().median.to_bits()
            );
        }
    }
}

#[test]
fn extreme_finite_medians_scores_and_endpoints_have_explicit_refusals() {
    let ctx = Ctx::new();
    for value in [f64::MAX, -f64::MAX, f64::from_bits(1)] {
        let training = rows(&[("t0", "T", value), ("t1", "T", value)]);
        let calibration = rows(&[("c0", "A", value), ("c1", "A", value), ("c2", "B", value)]);
        let model = GroupSplitEstimator::new(&ctx, source(&training, &calibration)).unwrap();
        let result = estimate(&ctx, &model, &model.request(0.5)).unwrap();
        assert_eq!(result.prediction().median.to_bits(), value.to_bits());
        assert_eq!(result.prediction().half_width.to_bits(), 0.0_f64.to_bits());
    }
    let training = rows(&[("t0", "T", f64::MAX)]);
    let calibration = rows(&[("c0", "A", -f64::MAX)]);
    assert!(GroupSplitEstimator::new(&ctx, source(&training, &calibration)).is_err());
    let training = rows(&[("t0", "T", 0.75 * f64::MAX)]);
    let calibration = rows(&[("c0", "A", 0.0), ("c1", "B", 0.0), ("c2", "C", 0.0)]);
    let model = GroupSplitEstimator::new(&ctx, source(&training, &calibration)).unwrap();
    assert!(estimate(&ctx, &model, &model.request(0.5)).is_err());
    assert_eq!(ctx.memory().used(), 0);
}

const W4_11_ATOMIZATION: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../data/benchmarks/w4-11-calibration.json"
));
const W4_11_HYDROGENATION: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../data/benchmarks/w4-11-hydrogenation-calibration.json"
));

/// Element counts of a vendored W4-11 species, as a canonical formula label.
fn formula(species: &serde_json::Value) -> String {
    use std::fmt::Write;
    let mut counts = std::collections::BTreeMap::new();
    for line in species["xyz"].as_str().unwrap().lines().skip(2) {
        if let Some(element) = line.split_whitespace().next() {
            *counts
                .entry(element.to_ascii_uppercase())
                .or_insert(0_usize) += 1;
        }
    }
    counts
        .into_iter()
        .fold(String::new(), |mut label, (element, count)| {
            write!(label, "{element}{count}").unwrap();
            label
        })
}

/// The W4-11 set itself. It is fetched, not redistributed with the repository
/// (`tools/calibrate/fetch-w4-11.py`), so a test that needs it returns early,
/// with a note, where it is absent.
fn w4_11_set() -> Option<String> {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../data/benchmarks/w4-11.json"
    );
    let text = std::fs::read_to_string(path).ok();
    if text.is_none() {
        eprintln!("skipped: {path} is absent; python3 tools/calibrate/fetch-w4-11.py fetches it");
    }
    text
}

/// A vendored W4-11 calibration with the substrate formula of each observation,
/// read from names such as "W4-11 #40 acetaldehyde c o h" and
/// "W4-11 hydrogenation: acetaldehyde + 3 h2 -> 2 ch4 + 1 h2o".
fn w4_11(text: &str) -> (crate::Calibration, Vec<String>) {
    let benchmark: serde_json::Value = serde_json::from_str(&w4_11_set().expect("W4-11")).unwrap();
    let formulas: std::collections::BTreeMap<&str, String> = benchmark["species"]
        .as_array()
        .unwrap()
        .iter()
        .map(|species| (species["name"].as_str().unwrap(), formula(species)))
        .collect();
    assert_eq!(formulas["h2"], "H2");
    assert_eq!(formulas["acetaldehyde"], "C2H4O1");
    let calibration = crate::Calibration::from_json(text).unwrap();
    let labels = calibration
        .reactions
        .iter()
        .map(|name| {
            let substrate = match name.split_once(": ") {
                Some((_, reaction)) => reaction.split(" + ").next().unwrap(),
                None => name.split_whitespace().nth(2).unwrap(),
            };
            formulas[substrate].clone()
        })
        .collect();
    (calibration, labels)
}

#[test]
fn w4_11_formula_groups_are_mostly_singletons_and_share_species_across_groups() {
    if w4_11_set().is_none() {
        return;
    }
    for (text, observations, groups, singletons) in [
        (W4_11_ATOMIZATION, 140, 121, 105),
        (W4_11_HYDROGENATION, 126, 107, 91),
    ] {
        let (calibration, labels) = w4_11(text);
        assert_eq!(labels.len(), observations);
        let mut sizes = std::collections::BTreeMap::new();
        for label in &labels {
            *sizes.entry(label.as_str()).or_insert(0_usize) += 1;
        }
        assert_eq!(sizes.len(), groups);
        assert_eq!(
            sizes.values().filter(|&&size| size == 1).count(),
            singletons
        );
        assert_eq!(sizes.values().copied().max(), Some(4));
        assert_eq!(calibration.models.len(), 1);
    }
    // What substrate-formula groups cannot express: the same H2 and hydride
    // total energies enter hydrogenation energies in different groups. Terms
    // read "<coefficient> <species>"; b2h6 takes "0 h2".
    let (calibration, _) = w4_11(W4_11_HYDROGENATION);
    let sharing = |species: &str| {
        calibration
            .reactions
            .iter()
            .filter(|name| {
                let terms: Vec<&str> = name.split(' ').collect();
                terms.windows(2).any(|pair| {
                    pair[1] == species && pair[0] != "0" && pair[0].parse::<f64>().is_ok()
                })
            })
            .count()
    };
    assert_eq!(sharing("h2"), 125);
    assert_eq!(sharing("ch4"), 61);
    assert_eq!(sharing("h2o"), 51);
    assert_eq!(sharing("nh3"), 32);
}

/// Group-level and observation-level half-widths at the binary 0.9 for one
/// vendored file, with whole formula groups sent to training (every fourth
/// label in order) or calibration. The group fit is checked against
/// independent arithmetic before it is returned.
fn w4_11_widths(text: &str) -> (f64, f64) {
    let ctx = Ctx::new();
    let (calibration, labels) = w4_11(text);
    let distinct: std::collections::BTreeSet<&str> = labels.iter().map(String::as_str).collect();
    let order: std::collections::BTreeMap<&str, usize> = distinct
        .into_iter()
        .enumerate()
        .map(|(index, label)| (label, index))
        .collect();
    let legacy = calibration.models.values().next().unwrap();
    let (mut training, mut heldout) = (Vec::new(), Vec::new());
    for ((id, label), &residual) in calibration
        .reactions
        .iter()
        .zip(&labels)
        .zip(&legacy.residuals)
    {
        let row = Observation {
            id,
            group: label,
            residual,
        };
        if order[label.as_str()].is_multiple_of(4) {
            training.push(row);
        } else {
            heldout.push(row);
        }
    }
    let src = Source {
        training: &training,
        calibration: &heldout,
        dataset: "existing W4-11 residuals; explicit test split",
        engine: &calibration.engine,
        method: &legacy.method,
        basis: &legacy.basis,
        reference: &legacy.reference,
        quantity: &legacy.quantity,
        system_class: "declared W4-11 test subset; exchangeability unverified",
        units: ResidualUnits::Hartree,
    };
    let model = GroupSplitEstimator::new(&ctx, src).unwrap();
    let fitted = estimate(&ctx, &model, &model.request(0.9)).unwrap();
    // Independent arithmetic: sort, midpoint median, largest score per label,
    // and the rank for the binary 0.9, which lies just above 9/10:
    // floor(9 (G + 1) / 10) + 1 whether or not the division is exact.
    let mut sorted: Vec<_> = training.iter().map(|row| row.residual).collect();
    sorted.sort_by(f64::total_cmp);
    let middle = sorted.len() / 2;
    let median = if sorted.len() % 2 == 1 {
        sorted[middle]
    } else {
        sorted[middle - 1].midpoint(sorted[middle])
    };
    let mut largest = std::collections::BTreeMap::new();
    for row in &heldout {
        let score = (row.residual - median).abs();
        let entry = largest.entry(row.group).or_insert(0.0_f64);
        *entry = entry.max(score);
    }
    let mut scores: Vec<f64> = largest.values().copied().collect();
    scores.sort_by(f64::total_cmp);
    let rank = (9 * (scores.len() + 1)) / 10 + 1;
    assert_eq!(fitted.prediction().median.to_bits(), median.to_bits());
    assert_eq!(
        fitted.prediction().half_width.to_bits(),
        scores[rank - 1].to_bits()
    );
    assert_eq!(fitted.prediction().sample_count, scores.len());
    // The observation-level fit of the same split.
    let (plain_training, plain_heldout) = (ungrouped(&training), ungrouped(&heldout));
    let plain = split::SplitEstimator::new(
        &ctx,
        split::Source {
            training: &plain_training,
            calibration: &plain_heldout,
            dataset: src.dataset,
            engine: src.engine,
            method: src.method,
            basis: src.basis,
            reference: src.reference,
            quantity: src.quantity,
            system_class: src.system_class,
            units: src.units,
        },
    )
    .unwrap();
    let observed = estimate(&ctx, &plain, &plain.request(0.9)).unwrap();
    assert!(fitted.prediction().sample_count < observed.prediction().sample_count);
    assert_eq!(
        fitted.prediction().median.to_bits(),
        observed.prediction().median.to_bits()
    );
    assert_eq!(ctx.memory().used(), 0);
    (
        fitted.prediction().half_width,
        observed.prediction().half_width,
    )
}

#[test]
fn w4_11_formula_groups_track_the_observation_level_fit() {
    if w4_11_set().is_none() {
        return;
    }
    // Mostly singleton groups: the hydrogenation width is the observation-level
    // one exactly and the atomization width is within 2% of it. Nothing was
    // tightened or better founded.
    let (grouped, single) = w4_11_widths(W4_11_HYDROGENATION);
    assert_eq!(grouped.to_bits(), single.to_bits());
    let (grouped, single) = w4_11_widths(W4_11_ATOMIZATION);
    assert_ne!(grouped.to_bits(), single.to_bits());
    assert!(
        (grouped - single).abs() <= 0.02 * single,
        "{grouped} {single}"
    );
}
