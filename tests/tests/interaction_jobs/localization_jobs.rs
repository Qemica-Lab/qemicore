//! Actual occupied frames, source invariance and bounded native localization.
use super::*;
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

fn request(model: &Value, method: &str, scheme: &str) -> JobSpec {
    let mut spec = job(model, method, false);
    spec.mol.geom = "O 0 0 0\nH 0 -0.757 0.587\nH 0 0.757 0.587".into();
    spec.task.localize = Some(scheme.into());
    spec
}

fn occupied_hash(result: &CalcResult) -> &str {
    result
        .factorization
        .as_ref()
        .unwrap()
        .interaction
        .as_ref()
        .unwrap()
        .properties
        .as_ref()
        .unwrap()
        .occupied_orbitals_hash
        .as_deref()
        .unwrap()
}

#[test]
fn actual_occupied_orbitals_match_native_localization_for_each_retained_provider() {
    for scheme in ["boys", "pipek-mezey"] {
        for model in [spectral(0.02), thc(28)] {
            for method in ["RHF", "MP2"] {
                let spec = request(&model, method, scheme);
                let actual = run(&Ctx::new(), &spec);
                oracle::verify(&spec, &actual);
                let local = actual.props.as_ref().unwrap().localized.as_ref().unwrap();
                assert_eq!(local.orbitals.len(), 5);
                assert!(local.functional_after > local.functional_before);
                let mut plain = spec.clone();
                plain.task.localize = None;
                let reference = run(&Ctx::new(), &plain);
                assert_eq!(actual.energy, reference.energy);
                assert_eq!(actual.unc, reference.unc);
                let wire = serde_json::to_value(reference).unwrap();
                assert!(
                    wire["factorization"]["interaction"]["properties"]
                        .get("occupied_orbitals_hash")
                        .is_none()
                );
                assert!(
                    qemicore_common::report::markdown::render(&actual)
                        .unwrap()
                        .contains("Localization starting occupied frame")
                );
            }
        }
    }
}

#[test]
fn transported_rank_selection_frozen_core_fno_and_active_costs_keep_full_localization() {
    for scheme in ["boys", "pipek-mezey"] {
        let mut model = thc(3);
        model["replacement_target_ha"] = json!(100.);
        let mut transported = job(&model, "MP2", false);
        transported.task.localize = Some(scheme.into());
        oracle::verify(&transported, &run(&Ctx::new(), &transported));
        let mut spec = allocation_jobs::request(&spectral(0.02), true, "none");
        spec.task.localize = Some(scheme.into());
        let base = run(&Ctx::new(), &spec);
        oracle::verify(&spec, &base);
        let mut plain = spec.clone();
        plain.task.localize = None;
        assert_eq!(run(&Ctx::new(), &plain).resource, base.resource);
        spec.method.frozen_core = Some(qemicore_common::schema::job::FrozenCoreSpec::Count(1));
        spec.method.fno_threshold = Some(1e-3);
        let fno = run(&Ctx::new(), &spec);
        assert_eq!(fno.props, base.props);
        assert_eq!(occupied_hash(&fno), occupied_hash(&base));
        spec.task.active_space = None;
        let full = run(&Ctx::new(), &spec);
        assert_eq!(full.props, base.props);
        assert_eq!(occupied_hash(&full), occupied_hash(&base));
    }
}

#[test]
fn localization_aliases_containers_threads_migration_and_audit_keep_native_bits() {
    for (scheme, alias) in [("boys", " Foster-Boys "), ("pipek-mezey", " PM ")] {
        let spec = request(&spectral(0.02), "HF", scheme);
        let canonical = canonical_spec(&spec).unwrap();
        let mut other = spec.clone();
        other.task.localize = Some(alias.into());
        assert_eq!(canonical_spec(&other).unwrap(), canonical);
        assert_eq!(canonical_spec(&canonical).unwrap(), canonical);
        assert_eq!(
            canonical_spec(&JobSpec::from_toml(&spec.to_toml().unwrap()).unwrap()).unwrap(),
            canonical
        );
        assert_eq!(
            canonical_spec(&JobSpec::from_json(&spec.to_json().unwrap()).unwrap()).unwrap(),
            canonical
        );
        let ctx = Ctx::new();
        let base = run(&ctx, &spec);
        let key = CacheKey::of(&spec).unwrap();
        let mut store = SqliteStore::in_memory().unwrap();
        store.record(&key, &base, None).unwrap();
        assert!(
            execute_cached(&ctx, &spec, Some(&mut store))
                .unwrap()
                .run
                .cached
        );
        for pointer in [
            "/props/localized",
            "/factorization/interaction/properties/occupied_orbitals_hash",
        ] {
            let mut wire = serde_json::to_value(&base).unwrap();
            *wire.pointer_mut(pointer).unwrap() = Value::Null;
            store
                .record(&key, &serde_json::from_value(wire).unwrap(), None)
                .unwrap();
            let fresh = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
            assert!(!fresh.run.cached);
            assert_eq!(fresh.props, base.props);
        }
        let audit =
            execute_cached_verified(&ctx, &spec, &mut store, Verification::default()).unwrap();
        assert_eq!(
            audit.cache_audit.unwrap().outcome,
            qemicore_common::schema::cache::AuditOutcome::Matched
        );
        for threads in [1, 2, 8] {
            let actual = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| run(&Ctx::new(), &spec));
            assert_eq!(actual.props, base.props);
            assert_eq!(actual.factorization, base.factorization);
        }
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn localization_exact_short_held_admission_and_invalid_controls_precede_cache() {
    for scheme in ["boys", "pipek-mezey"] {
        let spec = request(&spectral(0.02), "HF", scheme);
        let bytes = plan(&spec, u64::MAX).unwrap().memory.required_bytes;
        assert!(
            run(&Ctx::new().with_memory_limit(bytes), &spec)
                .props
                .unwrap()
                .localized
                .is_some()
        );
        let mut plain = spec.clone();
        plain.task.localize = None;
        assert!(bytes > plan(&plain, u64::MAX).unwrap().memory.required_bytes);
        let mut store = ProbeStore {
            lookups: std::cell::Cell::new(0),
        };
        let ctx = Ctx::new().with_memory_limit(bytes - 1);
        assert_eq!(
            execute_cached(&ctx, &spec, Some(&mut store))
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        let ctx = Ctx::new().with_memory_limit(bytes);
        let held = ctx.reserve_memory(1).unwrap();
        assert_eq!(
            execute_cached(&ctx, &spec, Some(&mut store))
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        drop(held);
        for invalid in ["unknown".to_string(), "x".repeat(33)] {
            let mut bad = spec.clone();
            bad.task.localize = Some(invalid);
            assert_eq!(
                execute_cached(&ctx, &bad, Some(&mut store))
                    .unwrap_err()
                    .code(),
                "INVALID_INPUT"
            );
        }
        for method in ["UHF", "ROHF"] {
            let mut bad = spec.clone();
            bad.method.method = method.into();
            assert_eq!(
                execute_cached(&ctx, &bad, Some(&mut store))
                    .unwrap_err()
                    .code(),
                "INVALID_INPUT"
            );
        }
        let mut bad = job(&spectral(0.02), "MP2", true);
        bad.task.localize = Some(scheme.into());
        assert_eq!(
            execute_cached(&ctx, &bad, Some(&mut store))
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
        assert_eq!(store.lookups.get(), 0);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn localization_composes_with_native_populations_and_shared_resp_conformers() {
    for ensemble in [false, true] {
        let mut spec = job(&spectral(0.02), "HF", false);
        spec.task.localize = Some("boys".into());
        if ensemble {
            spec.task.charges = Some("resp-two-stage".into());
            spec.task.resp = Some(serde_json::from_value(json!({"stage_two_free":[0,1]})).unwrap());
            spec.task.resp_ensemble = Some(
                serde_json::from_value(
                    json!({"conformers":[{"geom":"H 0 0 0\nH 0 0 0.85"}],"weights":[1.,1.]}),
                )
                .unwrap(),
            );
        } else {
            spec.task.charges = Some("becke".into());
            spec.task.charge_grid =
                Some(serde_json::from_value(json!({"preset":"coarse"})).unwrap());
        }
        let ctx =
            Ctx::new().with_memory_limit(plan(&spec, u64::MAX).unwrap().memory.required_bytes);
        let actual = run(&ctx, &spec);
        assert!(actual.props.as_ref().unwrap().localized.is_some());
        assert!(
            actual
                .factorization
                .as_ref()
                .unwrap()
                .interaction
                .as_ref()
                .unwrap()
                .properties
                .as_ref()
                .unwrap()
                .failures
                .is_empty()
        );
        let mut plain = spec.clone();
        plain.task.localize = None;
        let reference = run(&Ctx::new(), &plain);
        assert_eq!(actual.energy, reference.energy);
        assert_eq!(
            actual.props.as_ref().unwrap().becke,
            reference.props.as_ref().unwrap().becke
        );
        assert_eq!(
            actual.props.as_ref().unwrap().resp,
            reference.props.as_ref().unwrap().resp
        );
        let key = CacheKey::of(&spec).unwrap();
        let mut store = SqliteStore::in_memory().unwrap();
        store.record(&key, &actual, None).unwrap();
        assert!(
            execute_cached(&ctx, &spec, Some(&mut store))
                .unwrap()
                .run
                .cached
        );
        assert_eq!(
            execute_cached_verified(&ctx, &spec, &mut store, Verification::default())
                .unwrap()
                .cache_audit
                .unwrap()
                .outcome,
            qemicore_common::schema::cache::AuditOutcome::Matched
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}

struct Events {
    references: AtomicUsize,
    cancel: Option<Ctx>,
}
impl qemicore_common::ctx::ProgressSink for Events {
    fn emit(&self, event: &qemicore_common::ctx::Progress) {
        if event.iteration == Some(1)
            && matches!(
                event.detail,
                qemicore_common::ctx::Detail::ScfIteration { .. }
            )
        {
            self.references.fetch_add(1, Ordering::Relaxed);
        }
        if event.stage.ends_with("/localization/occupied-reference")
            && matches!(event.detail, qemicore_common::ctx::Detail::Enter)
            && let Some(ctx) = &self.cancel
        {
            ctx.cancel_token().cancel();
        }
    }
}

#[test]
fn localization_reuses_one_scf_and_live_cancellation_leaves_no_partial_result() {
    for scheme in ["boys", "pipek-mezey"] {
        let spec = request(&spectral(0.02), "HF", scheme);
        let events = Arc::new(Events {
            references: AtomicUsize::new(0),
            cancel: None,
        });
        run(&Ctx::new().with_progress(events.clone()), &spec);
        assert_eq!(events.references.load(Ordering::Relaxed), 1);
        let ctx =
            Ctx::new().with_memory_limit(plan(&spec, u64::MAX).unwrap().memory.required_bytes);
        let events = Arc::new(Events {
            references: AtomicUsize::new(0),
            cancel: Some(ctx.clone()),
        });
        let result = execute(&ctx.clone().with_progress(events), &spec).unwrap();
        assert_eq!(result.status, Status::Fail);
        assert_eq!(result.error.unwrap().code(), "CANCELLED");
        assert!(result.props.is_none());
        assert_eq!(ctx.memory().used(), 0);
    }
}
