//! Explicit factory scenarios use final retained encoding counts, never a refit.
use super::*;
use qemicore_common::schema::parallel_factory::Controls;
use qemicore_resource::{Device, SurfaceCode, factory};

fn request(model: &Value, active: bool, allocated: bool, factories: u32) -> JobSpec {
    let mut spec =
        allocation_jobs::request(model, active, if allocated { "uniform" } else { "none" });
    spec.task.encoding.as_mut().unwrap().parallel_factory =
        Some(serde_json::from_value(json!({"factories":factories})).unwrap());
    spec
}

fn native(controls: Controls, qubits: u64, toffolis: u64) -> Value {
    serde_json::to_value(
        factory::estimate_parallel(
            &Ctx::new(),
            SurfaceCode {
                threshold: controls.threshold,
                prefactor: controls.prefactor,
            },
            Device {
                error_rate: controls.error_rate,
                cycle_seconds: controls.cycle_seconds,
            },
            qubits,
            toffolis,
            factory::Settings {
                injection_error: controls.injection_error,
                target_failure: controls.target_failure,
                max_levels: controls.max_levels,
                max_distance: controls.max_distance,
                toffoli_steps: controls.toffoli_steps,
            },
            controls.factories,
        )
        .unwrap(),
    )
    .unwrap()
}

fn verify(actual: &CalcResult, baseline: &CalcResult, count: u32) {
    assert_eq!(actual.energy, baseline.energy);
    assert_eq!(actual.correlation, baseline.correlation);
    assert_eq!(actual.diag, baseline.diag);
    assert_eq!(
        serde_json::to_value(&actual.unc).unwrap(),
        serde_json::to_value(&baseline.unc).unwrap()
    );
    let mut resource = actual.resource.clone().unwrap();
    for row in &mut resource.encodings {
        let scenario = row
            .parallel_factory
            .take()
            .expect("every emitted encoding needs its scenario");
        assert_eq!(scenario.controls.factories, count);
        assert_eq!(
            serde_json::to_value(&scenario.estimate).unwrap(),
            native(scenario.controls, row.logical_qubits, row.toffolis)
        );
    }
    // Includes logical/serial costs, all allocation histories, offsets and budgets.
    assert_eq!(
        serde_json::to_value(&resource).unwrap(),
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
    assert_ne!(a.request_hash, b.request_hash);
    assert_ne!(a.report_hash, b.report_hash);
}

#[test]
fn full_active_and_allocated_factory_scenarios_match_native_counts() {
    for model in [spectral(0.02), thc(28)] {
        for active in [false, true] {
            for allocated in [false, true] {
                let mut spec = request(&model, active, allocated, 1);
                let mut reference = spec.clone();
                reference.task.encoding.as_mut().unwrap().parallel_factory = None;
                let baseline = run(&Ctx::new(), &reference);
                let mut identities = std::collections::BTreeSet::new();
                identities.insert(
                    canonical_spec(&reference)
                        .unwrap()
                        .content_hash()
                        .unwrap()
                        .to_string(),
                );
                for count in 1..=4 {
                    spec.task
                        .encoding
                        .as_mut()
                        .unwrap()
                        .parallel_factory
                        .as_mut()
                        .unwrap()
                        .factories = count;
                    let canonical = canonical_spec(&spec).unwrap();
                    assert_eq!(canonical_spec(&canonical).unwrap(), canonical);
                    assert_eq!(
                        canonical_spec(&JobSpec::from_toml(&canonical.to_toml().unwrap()).unwrap())
                            .unwrap(),
                        canonical
                    );
                    assert!(identities.insert(canonical.content_hash().unwrap().to_string()));
                    verify(&run(&Ctx::new(), &spec), &baseline, count);
                }
            }
        }
    }
}

#[test]
fn unavailable_factory_scenarios_preserve_resources_and_invalid_requests_never_lookup() {
    for model in [spectral(0.02), thc(28)] {
        let mut spec = request(&model, true, true, 2);
        spec.task
            .encoding
            .as_mut()
            .unwrap()
            .parallel_factory
            .as_mut()
            .unwrap()
            .error_rate = Some(0.02);
        let mut reference = spec.clone();
        reference.task.encoding.as_mut().unwrap().parallel_factory = None;
        let actual = run(&Ctx::new(), &spec);
        verify(&actual, &run(&Ctx::new(), &reference), 2);
        for row in &actual.resource.as_ref().unwrap().encodings {
            assert!(matches!(
                row.parallel_factory.as_ref().unwrap().estimate,
                qemicore_common::schema::parallel_factory::Estimate::Unavailable { .. }
            ));
        }
        for controls in [
            json!({"factories":0}),
            json!({"factories":5}),
            json!({"factories":2,"cycle_seconds":0.0}),
            json!({"factories":2,"max_distance":4}),
        ] {
            spec.task.encoding.as_mut().unwrap().parallel_factory =
                Some(serde_json::from_value(controls).unwrap());
            refused(&spec);
        }
        let mut energy = job(&model, "MP2", false);
        energy.task.encoding = request(&model, false, false, 2).task.encoding;
        refused(&energy);
    }
}

fn refused(spec: &JobSpec) {
    let mut probe = ProbeStore {
        lookups: std::cell::Cell::new(0),
    };
    assert!(canonical_spec(spec).is_err());
    assert!(execute_cached(&Ctx::new(), spec, Some(&mut probe)).is_err());
    assert_eq!(probe.lookups.get(), 0);
}

#[test]
fn open_shell_frames_and_missing_thc_circuits_keep_their_scope() {
    for model in [spectral(0.02), thc(6)] {
        for method in ["MP2", "UHF", "ROHF"] {
            let mut baseline = job(&model, method, true);
            baseline.task.prop = "resource".into();
            let mut spec = baseline.clone();
            spec.task.encoding = Some(
                serde_json::from_value(json!({
                    "parallel_factory":{"factories":2}
                }))
                .unwrap(),
            );
            verify(&run(&Ctx::new(), &spec), &run(&Ctx::new(), &baseline), 2);
        }
    }
    let mut model = thc(1);
    model["cholesky_threshold"] = json!(100.0);
    let mut baseline = job(&model, "HF", false);
    baseline.task.prop = "resource".into();
    let mut spec = baseline.clone();
    spec.task.encoding = Some(
        serde_json::from_value(json!({
            "parallel_factory":{"factories":4}
        }))
        .unwrap(),
    );
    let actual = run(&Ctx::new(), &spec);
    verify(&actual, &run(&Ctx::new(), &baseline), 4);
    let resource = actual.resource.as_ref().unwrap();
    assert!(
        resource
            .encodings
            .iter()
            .all(|row| row.encoding != "tensor-hypercontraction")
    );
    assert!(resource.model.contains("THC circuit not costed"));
}

#[test]
fn retained_factory_cache_audit_admission_and_thread_identity() {
    for model in [spectral(0.02), thc(28)] {
        let spec = request(&model, true, true, 3);
        let ctx = Ctx::new();
        let expected = run(&ctx, &spec);
        let key = CacheKey::of(&spec).unwrap();
        let mut store = SqliteStore::in_memory().unwrap();
        store.record(&key, &expected, None).unwrap();
        assert!(
            execute_cached(&ctx, &spec, Some(&mut store))
                .unwrap()
                .run
                .cached
        );
        let audited =
            execute_cached_verified(&ctx, &spec, &mut store, Verification::default()).unwrap();
        assert_eq!(
            audited.cache_audit.unwrap().outcome,
            qemicore_common::schema::cache::AuditOutcome::Matched
        );
        for index in 0..expected.resource.as_ref().unwrap().encodings.len() {
            for missing in [false, true] {
                let mut altered = expected.clone();
                let scenario =
                    &mut altered.resource.as_mut().unwrap().encodings[index].parallel_factory;
                if missing {
                    *scenario = None;
                } else {
                    scenario.as_mut().unwrap().controls.factories = 4;
                }
                store.record(&key, &altered, None).unwrap();
                let repaired = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
                assert!(!repaired.run.cached);
                assert_eq!(
                    serde_json::to_value(repaired.resource).unwrap(),
                    serde_json::to_value(&expected.resource).unwrap()
                );
            }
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
