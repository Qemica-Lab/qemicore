//! Spectral diagnostics use the retained reference, not allocated encoded operators.
use super::*;
use qemicore_common::schema::spectral::SpectralStop;

struct CancelSpectral(Ctx);

impl qemicore_common::ctx::ProgressSink for CancelSpectral {
    fn emit(&self, event: &qemicore_common::ctx::Progress) {
        if event.stage.ends_with("/resource/spectral") && event.iteration.is_some() {
            self.0.cancel_token().cancel();
        }
    }
}

fn request(model: &Value, active: bool, roots: usize) -> JobSpec {
    let mut spec = allocation_jobs::request(model, active, "uniform");
    spec.task.encoding.as_mut().unwrap().parallel_factory =
        Some(serde_json::from_value(json!({"factories":2})).unwrap());
    spec.task.spectral = Some(
        serde_json::from_value(
            json!({"roots":roots,"max_subspace":64,"residual_tolerance_ha":1e-11}),
        )
        .unwrap(),
    );
    spec
}

fn reference_unchanged(spec: &JobSpec, actual: &CalcResult) {
    let mut plain = spec.clone();
    plain.task.spectral = None;
    let baseline = run(&Ctx::new(), &plain);
    assert_eq!(actual.energy, baseline.energy);
    assert_eq!(actual.correlation, baseline.correlation);
    assert_eq!(actual.diag, baseline.diag);
    assert_eq!(
        serde_json::to_value(&actual.unc).unwrap(),
        serde_json::to_value(&baseline.unc).unwrap()
    );
    let mut resource = actual.resource.clone().unwrap();
    assert!(resource.spectral.take().is_some());
    assert_eq!(
        serde_json::to_value(resource).unwrap(),
        serde_json::to_value(&baseline.resource).unwrap()
    );
    let mut provider = actual.factorization.clone().unwrap();
    let mut reference = baseline.factorization.clone().unwrap();
    let a = provider
        .interaction
        .as_mut()
        .unwrap()
        .resource
        .take()
        .unwrap();
    let b = reference
        .interaction
        .as_mut()
        .unwrap()
        .resource
        .take()
        .unwrap();
    clear_property_request_binding(&mut provider);
    clear_property_request_binding(&mut reference);
    assert_eq!(actual.props, baseline.props);
    assert_eq!(provider, reference);
    assert_eq!(a.coefficients_hash, b.coefficients_hash);
    assert_eq!(a.factors_hash, b.factors_hash);
    assert_eq!(a.active, b.active);
    assert_ne!(CacheKey::of(spec).unwrap(), CacheKey::of(&plain).unwrap());
    assert!(
        actual
            .resource
            .as_ref()
            .unwrap()
            .budget
            .as_ref()
            .unwrap()
            .total()
            .0
            .is_nan()
    );
}

#[test]
fn retained_single_and_block_diagnostics_match_native_and_independent_dense_spectra() {
    for model in [spectral(0.02), thc(28)] {
        for active in [false, true] {
            for roots in [1, 3] {
                let spec = request(&model, active, roots);
                let canonical = canonical_spec(&spec).unwrap();
                assert!(canonical.engine.cholesky_threshold.is_none());
                assert_eq!(canonical_spec(&canonical).unwrap(), canonical);
                assert_eq!(
                    canonical_spec(&JobSpec::from_toml(&canonical.to_toml().unwrap()).unwrap())
                        .unwrap(),
                    canonical
                );
                let actual = run(&Ctx::new(), &spec);
                reference_unchanged(&spec, &actual);
                oracle::verify(&spec, &actual);
                let info = actual.resource.as_ref().unwrap().spectral.as_ref().unwrap();
                assert_eq!((info.alpha_electrons, info.beta_electrons), (1, 1));
                assert_eq!(info.stop, SpectralStop::ResidualConverged);
                if active {
                    assert!(info.core_energy_ha.abs() > 1.0);
                }
                let report = qemicore_common::report::markdown::render(&actual).unwrap();
                assert!(report.contains("zero additional requested spectral threshold"));
                let mut one = spec.clone();
                one.task.spectral.as_mut().unwrap().roots = None;
                let mut explicit = one.clone();
                explicit.task.spectral.as_mut().unwrap().roots = Some(1);
                assert_eq!(
                    canonical_spec(&one).unwrap(),
                    canonical_spec(&explicit).unwrap()
                );
            }
        }
    }
}

#[test]
fn all_selectors_keep_actual_sector_counts_and_classical_frozen_fno_independent() {
    for model in [spectral(0.02), thc(28)] {
        for selection in ["window", "natural", "entropy", "avas"] {
            let mut spec = request(&model, true, 2);
            spec.task.active_space = Some(
                serde_json::from_value(match selection {
                    "entropy" => json!({"selection":"entropy","threshold":0.1}),
                    "avas" => json!({"selection":"avas","atomic_orbitals":["O p"],"threshold":0.2}),
                    name => json!({"selection":name,"electrons":2,"orbitals":2}),
                })
                .unwrap(),
            );
            spec.method.frozen_core = Some(qemicore_common::schema::job::FrozenCoreSpec::Count(1));
            spec.method.fno_threshold = Some(1e-3);
            let actual = run(&Ctx::new(), &spec);
            reference_unchanged(&spec, &actual);
            oracle::verify(&spec, &actual);
            let resource = actual.resource.as_ref().unwrap();
            let info = resource.spectral.as_ref().unwrap();
            assert_eq!(
                2 * info.alpha_electrons,
                resource.active_space.as_ref().unwrap().electrons
            );
            assert_eq!(
                info.orbitals,
                resource.active_space.as_ref().unwrap().orbitals
            );
        }
    }
}

#[test]
fn iteration_limits_and_zero_interactions_remain_explicit_diagnostics() {
    for model in [spectral(0.02), thc(3)] {
        let mut spec = request(&model, false, 1);
        let controls = spec.task.spectral.as_mut().unwrap();
        controls.max_iterations = Some(1);
        controls.residual_tolerance_ha = Some(1e-30);
        let result = run(&Ctx::new(), &spec);
        assert_eq!(
            result
                .resource
                .as_ref()
                .unwrap()
                .spectral
                .as_ref()
                .unwrap()
                .stop,
            SpectralStop::IterationLimit
        );
        assert!(
            result
                .warnings
                .iter()
                .any(|w| w.code == "SPECTRAL_RESIDUAL_NOT_REACHED")
        );
        reference_unchanged(&spec, &result);
        oracle::verify(&spec, &result);
    }
    for mut model in [spectral(0.0), thc(1)] {
        model["cholesky_threshold"] = json!(100.0);
        let mut spec = job(&model, "HF", false);
        spec.task.prop = "resource".into();
        spec.task.spectral =
            Some(serde_json::from_value(json!({"roots":3,"max_subspace":4})).unwrap());
        let result = run(&Ctx::new(), &spec);
        reference_unchanged(&spec, &result);
        oracle::verify(&spec, &result);
        assert_eq!(
            result
                .resource
                .as_ref()
                .unwrap()
                .spectral
                .as_ref()
                .unwrap()
                .factor_rank,
            0
        );
    }
}

#[test]
fn spectral_cache_audit_threads_and_current_request_admission() {
    for model in [spectral(0.02), thc(28)] {
        let spec = request(&model, true, 3);
        let ctx = Ctx::new();
        let expected = run(&ctx, &spec);
        let mut store = SqliteStore::in_memory().unwrap();
        let key = CacheKey::of(&spec).unwrap();
        store.record(&key, &expected, None).unwrap();
        assert!(
            execute_cached(&ctx, &spec, Some(&mut store))
                .unwrap()
                .run
                .cached
        );
        let audit =
            execute_cached_verified(&ctx, &spec, &mut store, Verification::default()).unwrap();
        assert_eq!(
            audit.cache_audit.unwrap().outcome,
            qemicore_common::schema::cache::AuditOutcome::Matched
        );
        for (pointer, value) in [
            ("/resource/spectral", Value::Null),
            ("/resource/spectral/factor_threshold", json!(0.02)),
            ("/resource/spectral/alpha_electrons", json!(5)),
            ("/resource/spectral/core_energy_ha", json!(0.0)),
            ("/resource/spectral/model", json!("old source convention")),
            (
                "/resource/spectral/roots/states/0/total_energy_ha",
                json!(0.0),
            ),
        ] {
            let mut wire = serde_json::to_value(&expected).unwrap();
            *wire.pointer_mut(pointer).unwrap() = value;
            store
                .record(&key, &serde_json::from_value(wire).unwrap(), None)
                .unwrap();
            let repaired = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
            assert!(!repaired.run.cached);
            assert_eq!(
                serde_json::to_value(repaired.resource).unwrap(),
                serde_json::to_value(&expected.resource).unwrap()
            );
        }
        for threads in [1, 2, 8] {
            let actual = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| run(&ctx, &spec));
            assert_eq!(
                serde_json::to_value(actual.resource).unwrap(),
                serde_json::to_value(&expected.resource).unwrap()
            );
            assert_eq!(actual.factorization, expected.factorization);
        }
        let bytes = plan(&spec, u64::MAX).unwrap().memory.required_bytes;
        run(&Ctx::new().with_memory_limit(bytes), &spec);
        let mut probe = ProbeStore {
            lookups: std::cell::Cell::new(0),
        };
        assert_eq!(
            execute_cached(
                &Ctx::new().with_memory_limit(bytes - 1),
                &spec,
                Some(&mut probe)
            )
            .unwrap_err()
            .code(),
            "MEM_EXCEEDED"
        );
        ctx.cancel_token().cancel();
        assert!(execute_cached(&ctx, &spec, Some(&mut probe)).is_err());
        assert_eq!(probe.lookups.get(), 0);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn invalid_spectral_requests_and_live_cancellation_do_not_leave_partial_resources() {
    for controls in [
        json!({"roots":0}),
        json!({"roots":65}),
        json!({"roots":5}),
        json!({"roots":3,"max_subspace":3}),
        json!({"max_iterations":0}),
        json!({"residual_tolerance_ha":0.0}),
    ] {
        let mut spec = request(&spectral(0.02), false, 1);
        spec.task.spectral = Some(serde_json::from_value(controls).unwrap());
        let mut probe = ProbeStore {
            lookups: std::cell::Cell::new(0),
        };
        assert!(execute_cached(&Ctx::new(), &spec, Some(&mut probe)).is_err());
        assert_eq!(probe.lookups.get(), 0);
    }
    for method in ["UHF", "ROHF"] {
        let mut spec = request(&spectral(0.02), false, 1);
        spec.method.method = method.into();
        assert!(canonical_spec(&spec).is_err());
    }
    let mut energy = request(&spectral(0.02), false, 1);
    energy.task.prop = "energy".into();
    assert!(canonical_spec(&energy).is_err());
    let ctx = Ctx::new();
    let live = ctx
        .clone()
        .with_progress(std::sync::Arc::new(CancelSpectral(ctx.clone())));
    let cancelled = execute(&live, &request(&spectral(0.02), true, 3)).unwrap();
    assert_eq!(cancelled.status, Status::Fail);
    assert_eq!(cancelled.error.unwrap().code(), "CANCELLED");
    assert!(cancelled.resource.is_none());
    assert_eq!(ctx.memory().used(), 0);
}
