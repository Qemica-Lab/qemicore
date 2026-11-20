use super::*;
use crate::estimator::estimate;
use qemicore_common::schema::error_term::{CalibrationStatus, TermKind};
use qemicore_common::units::Energy;

fn rows<'a>(ids: &'a [&'a str], values: &[f64]) -> Vec<Observation<'a>> {
    assert_eq!(ids.len(), values.len());
    ids.iter()
        .zip(values)
        .map(|(&id, &residual)| Observation { id, residual })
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

#[test]
fn training_only_bias_heldout_only_scores_and_signed_energy_terms() {
    let training = rows(&["t0", "t1", "t2", "t3"], &[1.0, 5.0, 3.0, 9.0]);
    let calibration = rows(&["c0", "c1", "c2", "c3", "c4"], &[2.0, 3.0, 6.0, 8.0, -3.0]);
    let ctx = Ctx::new();
    let model = SplitEstimator::new(&ctx, source(&training, &calibration)).unwrap();
    let result = estimate(&ctx, &model, &model.request(0.5)).unwrap();
    // Training median 4; held-out scores [2,1,2,4,7], rank ceil(6/2)=3.
    assert_eq!(result.prediction().median.to_bits(), 4.0_f64.to_bits());
    assert_eq!(result.prediction().half_width.to_bits(), 2.0_f64.to_bits());
    assert_eq!(result.prediction().sample_count, 5);
    let term = result.energy_term(TermKind::Method, None).unwrap();
    assert_eq!((term.minus, term.plus), (6.0, 0.0));
    assert_eq!(
        term.calibration.unwrap().status,
        CalibrationStatus::BenchmarkOnly
    );
    let high = estimate(&ctx, &model, &model.request(0.75)).unwrap();
    assert_eq!(high.prediction().half_width.to_bits(), 7.0_f64.to_bits());
    assert_ne!(high.record().request_hash, result.record().request_hash);
    assert_eq!(high.record().model_hash, result.record().model_hash);
    assert!(high.prediction().rationale.contains("exchangeability"));
    assert!(high.prediction().rationale.contains("4 training"));
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn exact_binary_rank_never_nudges_requested_coverage_down() {
    for denominator in [2_u32, 4, 8, 16, 256, 65536] {
        for numerator in [1, denominator / 2, denominator - 1] {
            let coverage = f64::from(numerator) / f64::from(denominator);
            for n in [1_usize, 4, 9, 19, 63, 1023, MAX_OBSERVATIONS] {
                let expected =
                    (u128::from(numerator) * (n as u128 + 1)).div_ceil(u128::from(denominator));
                match quantile_rank(coverage, n) {
                    Ok(rank) => assert_eq!(rank as u128, expected),
                    Err(_) => assert!(expected > n as u128),
                }
            }
        }
    }
    let half_up = f64::from_bits(0.5_f64.to_bits() + 1);
    let half_down = f64::from_bits(0.5_f64.to_bits() - 1);
    assert_eq!(quantile_rank(half_down, 3).unwrap(), 2);
    assert_eq!(quantile_rank(0.5, 3).unwrap(), 2);
    assert_eq!(quantile_rank(half_up, 3).unwrap(), 3);
    assert!(quantile_rank(0.9, 9).is_err());
    assert_eq!(quantile_rank(0.9, 10).unwrap(), 10);
    assert_eq!(quantile_rank(0.95, 19).unwrap(), 19);
    assert_eq!(quantile_rank(f64::from_bits(1), 1).unwrap(), 1);
    for coverage in [0.0, -0.0, -1.0, 1.0, f64::NAN, f64::INFINITY] {
        assert!(quantile_rank(coverage, 100).is_err());
    }
    assert!(quantile_rank(0.5, 0).is_err());
    assert!(quantile_rank(0.5, usize::MAX).is_err());
}

#[test]
fn exhaustive_exchangeable_holdouts_cover_at_least_the_finite_rank() {
    // Every length-five population over three values, including all tie
    // patterns. Conditional on each fixed training fit, uniformly selecting
    // each test index makes calibration/test exchangeable without replacement.
    // All 243 populations and all five test choices are checked, no RNG.
    let ctx = Ctx::new();
    let ids = ["p0", "p1", "p2", "p3", "p4"];
    for bias in [-3.0, 0.0, 10.0] {
        let training = rows(&["training"], &[bias]);
        for population in 0..243 {
            let mut code = population;
            let values: Vec<f64> = (0..5)
                .map(|_| {
                    let value = [-5.0, 1.0, 8.0][code % 3];
                    code /= 3;
                    value
                })
                .collect();
            for (coverage, minimum) in [(0.5, 3), (0.75, 4)] {
                let mut covered = 0;
                for held in 0..5 {
                    let calibration: Vec<_> = (0..5)
                        .filter(|&i| i != held)
                        .map(|i| Observation {
                            id: ids[i],
                            residual: values[i],
                        })
                        .collect();
                    let model = SplitEstimator::new(&ctx, source(&training, &calibration)).unwrap();
                    let result = estimate(&ctx, &model, &model.request(coverage)).unwrap();
                    if (values[held] - bias).abs() <= result.prediction().half_width {
                        covered += 1;
                    }
                }
                assert!(
                    covered >= minimum,
                    "population {population}, bias {bias}, coverage {coverage}"
                );
            }
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn duplicate_ids_nonfinite_data_and_invalid_metadata_are_not_dropped() {
    let training = rows(&["t0", "t1"], &[0.0, 2.0]);
    let calibration = rows(&["c0", "c1", "c2"], &[0.0, 1.0, 2.0]);
    let ctx = Ctx::new();
    for bad in ["t0", "c0", "", "   "] {
        let mut changed = calibration.clone();
        changed[1].id = bad;
        assert!(SplitEstimator::new(&ctx, source(&training, &changed)).is_err());
    }
    let mut duplicate_training = training.clone();
    duplicate_training[1].id = "t0";
    assert!(SplitEstimator::new(&ctx, source(&duplicate_training, &calibration)).is_err());
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut changed = calibration.clone();
        changed[0].residual = value;
        assert!(SplitEstimator::new(&ctx, source(&training, &changed)).is_err());
        let mut changed = training.clone();
        changed[0].residual = value;
        assert!(SplitEstimator::new(&ctx, source(&changed, &calibration)).is_err());
    }
    assert!(SplitEstimator::new(&ctx, source(&[], &calibration)).is_err());
    assert!(SplitEstimator::new(&ctx, source(&training, &[])).is_err());
    // These rows also repeat one identity and overrun the metadata bound, so
    // the refusal is read: it must be the observation bound's own.
    let oversized = vec![calibration[0]; MAX_OBSERVATIONS];
    let refusal = SplitEstimator::new(&ctx, source(&training, &oversized))
        .unwrap_err()
        .to_string();
    assert!(
        refusal.contains("at most 1048576 total observations"),
        "{refusal}"
    );
    let long = "x".repeat(1025);
    let mut bad = source(&training, &calibration);
    bad.reference = &long;
    assert!(SplitEstimator::new(&ctx, bad).is_err());
    bad.reference = " ";
    assert!(SplitEstimator::new(&ctx, bad).is_err());
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn model_hash_binds_split_membership_values_ids_and_all_source_metadata() {
    let training = rows(&["t0", "t1"], &[0.0, 2.0]);
    let calibration = rows(&["c0", "c1", "c2"], &[0.0, 1.0, 2.0]);
    let ctx = Ctx::new();
    let src = source(&training, &calibration);
    let original = SplitEstimator::new(&ctx, src).unwrap().identity;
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
            SplitEstimator::new(&ctx, changed).unwrap().identity,
            original
        );
    }
    for mutation in 0..4 {
        let mut train = training.clone();
        let mut cal = calibration.clone();
        match mutation {
            0 => cal[0].residual = 0.25,
            1 => train[0].residual = 0.25,
            2 => cal[0].id = "renamed",
            _ => std::mem::swap(&mut train[0], &mut cal[0]),
        }
        assert_ne!(
            SplitEstimator::new(&ctx, source(&train, &cal))
                .unwrap()
                .identity,
            original
        );
    }
}

#[test]
fn recorded_domain_checks_and_dimensionless_scaling_stay_benchmark_only() {
    let training = rows(&["t0"], &[0.25]);
    let calibration = rows(&["c0", "c1", "c2"], &[0.0, 0.5, 1.0]);
    let ctx = Ctx::new();
    let mut src = source(&training, &calibration);
    src.units = ResidualUnits::Dimensionless;
    let model = SplitEstimator::new(&ctx, src).unwrap();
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
    let training = rows(&["t0"], &[0.0]);
    let calibration = rows(&["c0", "c1", "c2"], &[0.0, 1.0, 2.0]);
    let src = source(&training, &calibration);
    let bytes = validation_bytes(&Ctx::new(), src).unwrap();
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert_eq!(
        SplitEstimator::new(&short, src).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);
    let exact = Ctx::new().with_memory_limit(bytes);
    let model = SplitEstimator::new(&exact, src).unwrap();
    assert_eq!(exact.memory().used(), 0);
    let request = model.request(0.5);
    let prediction_bytes = model.workspace_bytes(&request).unwrap();
    let direct = Ctx::new().with_memory_limit(prediction_bytes);
    assert!(model.predict(&direct, &request).is_ok());
    assert_eq!(direct.memory().used(), 0);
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
        SplitEstimator::new(&cancelled, src).unwrap_err().code(),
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
fn extreme_finite_medians_scores_and_endpoints_have_explicit_refusals() {
    let ctx = Ctx::new();
    for value in [f64::MAX, -f64::MAX, f64::from_bits(1)] {
        let training = rows(&["t0", "t1"], &[value, value]);
        let calibration = rows(&["c0", "c1", "c2"], &[value; 3]);
        let model = SplitEstimator::new(&ctx, source(&training, &calibration)).unwrap();
        let result = estimate(&ctx, &model, &model.request(0.5)).unwrap();
        assert_eq!(result.prediction().median.to_bits(), value.to_bits());
        assert_eq!(result.prediction().half_width.to_bits(), 0.0_f64.to_bits());
    }
    let training = rows(&["t0"], &[f64::MAX]);
    let calibration = rows(&["c0"], &[-f64::MAX]);
    assert!(SplitEstimator::new(&ctx, source(&training, &calibration)).is_err());
    let training = rows(&["t0"], &[0.75 * f64::MAX]);
    let calibration = rows(&["c0", "c1", "c2"], &[0.0; 3]);
    let model = SplitEstimator::new(&ctx, source(&training, &calibration)).unwrap();
    assert!(estimate(&ctx, &model, &model.request(0.5)).is_err());
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn embedded_native_residuals_can_be_explicitly_split_without_changing_legacy_models() {
    let calibration = crate::Calibration::from_json(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../data/benchmarks/w4-11-calibration.json"
    )))
    .unwrap();
    let ctx = Ctx::new();
    assert!(!calibration.models.is_empty());
    for legacy in calibration.models.values() {
        let before = legacy.interval();
        let all: Vec<_> = calibration
            .reactions
            .iter()
            .zip(&legacy.residuals)
            .map(|(id, &residual)| Observation { id, residual })
            .collect();
        let (training, heldout) = all.split_at(all.len() / 2);
        let src = Source {
            training,
            calibration: heldout,
            dataset: "existing W4-11 residuals; explicit test split",
            engine: &calibration.engine,
            method: &legacy.method,
            basis: &legacy.basis,
            reference: &legacy.reference,
            quantity: &legacy.quantity,
            system_class: "declared W4-11 test subset; exchangeability unverified",
            units: ResidualUnits::Hartree,
        };
        let model = SplitEstimator::new(&ctx, src).unwrap();
        let fitted = estimate(&ctx, &model, &model.request(0.5)).unwrap();
        let mut sorted: Vec<_> = training.iter().map(|row| row.residual).collect();
        sorted.sort_by(f64::total_cmp);
        let middle = sorted.len() / 2;
        let median = if sorted.len() % 2 == 1 {
            sorted[middle]
        } else {
            sorted[middle - 1].midpoint(sorted[middle])
        };
        let mut scores: Vec<_> = heldout
            .iter()
            .map(|row| (row.residual - median).abs())
            .collect();
        scores.sort_by(f64::total_cmp);
        let rank = (heldout.len() + 1).div_ceil(2);
        assert_eq!(fitted.prediction().median.to_bits(), median.to_bits());
        assert_eq!(
            fitted.prediction().half_width.to_bits(),
            scores[rank - 1].to_bits()
        );
        assert_eq!(legacy.at_coverage(legacy.coverage).unwrap(), before);
        assert_eq!(
            fitted
                .energy_term(TermKind::Method, None)
                .unwrap()
                .calibration
                .unwrap()
                .status,
            CalibrationStatus::BenchmarkOnly
        );
    }
}
