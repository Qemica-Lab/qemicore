use super::*;
use crate::store::{CacheKey, ResultStore, SqliteStore, execute_cached};
use qemicore_common::schema::{
    error_term::{CalibrationStatus, ConfidenceBasis},
    job::JobSpec,
};

#[test]
fn embedded_models_validate_and_reproduce_every_recorded_interval() {
    for dataset in [
        Dataset::Ladder,
        Dataset::Dft,
        Dataset::Hydrogenation,
        Dataset::Atomization,
        Dataset::Fci,
    ] {
        for model in dataset.source().calibration.models.values() {
            let scale = matches!(dataset, Dataset::Fci).then(|| Energy::hartree(1.0));
            let ctx = Ctx::new().with_memory_limit(super::super::ESTIMATOR_BYTES);
            let term = term(&ctx, dataset, &model.method, &model.basis, scale)
                .unwrap()
                .unwrap();
            let old = model.error_term();
            assert_eq!(term.minus.to_bits(), old.minus.to_bits());
            assert_eq!(term.plus.to_bits(), old.plus.to_bits());
            // The pooled same-sample W4-11 bands are still what the vendored
            // files record, and are no longer a term this build writes: the
            // reference rung's figure is a held-out class model, so a stored
            // one of these is stale however exactly it reproduces.
            let written = !matches!(dataset, Dataset::Hydrogenation | Dataset::Atomization);
            assert_eq!(current(&Ctx::new(), &term, Some(1.0)), written);
            assert!(term.calibration.unwrap().estimator.is_some());
            assert_eq!(ctx.memory().used(), 0);
        }
    }
}

#[test]
fn native_jobs_keep_energy_and_only_transfer_benchmark_widths_as_heuristics() {
    let spec = job();
    let result = crate::execute(&Ctx::new(), &spec).unwrap();
    let term = result
        .unc
        .terms
        .iter()
        .find(|term| term.kind == TermKind::Method)
        .unwrap();
    let info = term.calibration.as_ref().unwrap();
    assert_eq!(term.basis, ConfidenceBasis::Heuristic);
    assert!(term.coverage.is_none());
    assert_eq!(info.status, CalibrationStatus::Unverified);
    assert_eq!(
        info.estimator.as_ref().unwrap().residual_units,
        "dimensionless"
    );
    assert_eq!(
        info.estimator.as_ref().unwrap().scale_hartree,
        result.energy.correlation.map(f64::abs)
    );
    assert!(current(&Ctx::new(), term, result.energy.correlation));
    assert!(
        qemicore_common::report::markdown::render(&result)
            .unwrap()
            .contains("Estimator `native-empirical-interval/1`")
    );
    let mut auto = spec;
    auto.method = qemicore_common::schema::job::MethodSpec::default();
    auto.task.target = Some("25 kcal/mol".into());
    let plan = crate::plan(&auto, u64::MAX).unwrap();
    let contract = plan.plan.contract.unwrap();
    for term in [&contract.level, contract.reference.as_ref().unwrap()] {
        assert!(term.coverage.is_none());
        assert!(term.calibration.as_ref().unwrap().estimator.is_some());
    }
}

#[test]
fn cache_recomputes_missing_and_corrupt_estimator_records() {
    let spec = job();
    let ctx = Ctx::new();
    let mut store = SqliteStore::in_memory().unwrap();
    let first = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
    let key = CacheKey::of(&spec).unwrap();
    assert!(
        execute_cached(&ctx, &spec, Some(&mut store))
            .unwrap()
            .run
            .cached
    );
    for mutation in 0..6 {
        let mut stale = first.clone();
        let term = stale
            .unc
            .terms
            .iter_mut()
            .find(|t| t.kind == TermKind::Method)
            .unwrap();
        let info = term.calibration.as_mut().unwrap();
        match mutation {
            0 => info.estimator = None,
            1 => info.estimator.as_mut().unwrap().model_hash.clear(),
            2 => info.estimator.as_mut().unwrap().request_hash.clear(),
            3 => info.estimator.as_mut().unwrap().residual_units = "hartree".into(),
            4 => info.estimator.as_mut().unwrap().scale_hartree = Some(0.0),
            _ => term.minus += 1.0,
        }
        store.record(&key, &stale, None).unwrap();
        let refreshed = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
        assert!(!refreshed.run.cached, "mutation {mutation}");
        assert_eq!(refreshed.energy, first.energy);
        assert_eq!(refreshed.unc, first.unc);
    }
}

#[test]
fn context_aware_method_transfer_refuses_bad_scales_memory_and_cancellation() {
    for correlation in [f64::NAN, f64::INFINITY] {
        assert!(super::super::mp2_method_term_with_ctx(&Ctx::new(), correlation).is_err());
    }
    assert!(
        super::super::mp2_method_term_with_ctx(&Ctx::new().with_memory_limit(0), -0.02).is_err()
    );
    let ctx = Ctx::new();
    ctx.cancel_token().cancel();
    assert!(super::super::mp2_method_term_with_ctx(&ctx, -0.02).is_err());
}

fn job() -> JobSpec {
    JobSpec::from_json(&serde_json::json!({"mol":{"geom":"H 0 0 0\nH 0 0 0.74"},"method":{"method":"MP2","basis":"6-31G"},"engine":{"stability":{"mode":"off"}}}).to_string()).unwrap()
}
