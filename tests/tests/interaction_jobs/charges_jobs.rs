//! Retained-density ESP/RESP adapters, admission and complete cache bindings.
use super::*;
use qemicore_common::schema::job::RespSpec;
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

#[test]
fn retained_esp_uses_complete_parent_funding_and_propagates_return_cancellation() {
    for method in ["RHF", "UHF", "ROHF", "MP2"] {
        let open = matches!(method, "UHF" | "ROHF");
        for model in [spectral(0.02), thc(if open { 6 } else { 3 })] {
            for scheme in ["chelpg", "mk", "resp"] {
                let spec = request(&model, method, open, scheme);
                let bytes = plan(&spec, u64::MAX).unwrap().memory.required_bytes;
                for cancel in [false, true] {
                    let ctx = Ctx::new().with_memory_limit(bytes);
                    let watch = population_ownership::Watch::for_esp(&ctx, Some(bytes), cancel);
                    let result = execute(&ctx.clone().with_progress(watch.clone()), &spec).unwrap();
                    assert_eq!(watch.esp_count(), 1);
                    if cancel {
                        assert_eq!(result.status, Status::Fail);
                        assert_eq!(result.error.unwrap().code(), "CANCELLED");
                    } else {
                        assert_ne!(result.status, Status::Fail, "{:?}", result.error);
                        assert!(result.props.unwrap().esp.is_some());
                    }
                    assert_eq!(ctx.memory().used(), 0);
                }
            }
        }
    }
}

fn request(model: &Value, method: &str, open: bool, scheme: &str) -> JobSpec {
    let mut spec = job(model, method, open);
    if !open {
        spec.mol.geom = "He 0 0 0\nH 0 0 0.77".into();
        spec.mol.charge = 1;
    }
    spec.task.charges = Some(scheme.into());
    if scheme == "resp-two-stage" {
        spec.task.resp = Some(RespSpec {
            stage_one_equivalences: vec![],
            stage_two_free: (0..if open { 3 } else { 2 }).collect(),
            stage_two_equivalences: vec![],
        });
    }
    spec
}

#[test]
fn native_fits_replay_the_actual_restricted_open_and_rohf_retained_densities() {
    for open in [false, true] {
        for model in [spectral(0.02), thc(if open { 6 } else { 3 })] {
            for method in if open {
                vec!["UHF", "ROHF", "MP2"]
            } else {
                vec!["RHF", "MP2"]
            } {
                for scheme in ["chelpg", "mk", "resp", "resp-two-stage"] {
                    let mut spec = request(&model, method, open, scheme);
                    for convention in if method == "ROHF" {
                        vec!["roothaan", "davidson"]
                    } else {
                        vec![""]
                    } {
                        spec.engine.rohf_convention =
                            (!convention.is_empty()).then(|| convention.into());
                        let actual = run(&Ctx::new(), &spec);
                        oracle::verify(&spec, &actual);
                    }
                }
            }
        }
    }
}

#[test]
fn aliases_and_manual_constraints_are_canonical_and_round_trip_in_both_containers() {
    for name in [" MK ", "MERZ-KOLLMAN", "RESP", " CHELPG ", "resp-two-stage"] {
        let mut raw = request(&spectral(0.02), "HF", false, name);
        if name == "resp-two-stage" {
            raw.task.resp.as_mut().unwrap().stage_two_free.reverse();
        }
        let spec = canonical_spec(&raw).unwrap();
        assert_eq!(canonical_spec(&spec).unwrap(), spec);
        assert_eq!(CacheKey::of(&raw).unwrap(), CacheKey::of(&spec).unwrap());
        for copy in vec![
            JobSpec::from_json(&spec.to_json().unwrap()).unwrap(),
            JobSpec::from_toml(&spec.to_toml().unwrap()).unwrap(),
        ]
        .into_boxed_slice()
        {
            assert_eq!(canonical_spec(&copy).unwrap(), spec);
        }
        let actual = run(&Ctx::new(), &spec);
        assert_eq!(
            CalcResult::from_json(&actual.to_json().unwrap())
                .unwrap()
                .props,
            actual.props
        );
    }
}

#[test]
fn rank_selected_transported_interactions_keep_the_actual_charge_fit_density() {
    for scheme in ["chelpg", "resp-two-stage"] {
        let mut model = thc(3);
        model["replacement_target_ha"] = json!(100.0);
        let spec = request(&model, "MP2", false, scheme);
        let actual = run(&Ctx::new(), &spec);
        oracle::verify(&spec, &actual);
        assert!(
            actual
                .factorization
                .as_ref()
                .unwrap()
                .interaction
                .as_ref()
                .unwrap()
                .selection
                .is_some()
        );
    }
}

#[test]
fn charge_fits_keep_the_full_reference_under_mp2_fno_and_active_selection() {
    for scheme in ["chelpg", "resp-two-stage"] {
        let mut spec = allocation_jobs::request(&spectral(0.02), true, "none");
        spec.task.charges = Some(scheme.into());
        if scheme == "resp-two-stage" {
            spec.task.resp = Some(RespSpec {
                stage_one_equivalences: vec![],
                stage_two_free: vec![0, 1],
                stage_two_equivalences: vec![],
            });
        }
        let base = run(&Ctx::new(), &spec);
        oracle::verify(&spec, &base);
        spec.method.frozen_core = Some(qemicore_common::schema::job::FrozenCoreSpec::Count(1));
        spec.method.fno_threshold = Some(1e-3);
        let fno = run(&Ctx::new(), &spec);
        assert_eq!(fno.props, base.props);
        spec.task.active_space = None;
        assert_eq!(run(&Ctx::new(), &spec).props, base.props);
        spec.method.method = "HF".into();
        spec.method.frozen_core = None;
        spec.method.fno_threshold = None;
        assert_eq!(run(&Ctx::new(), &spec).props, base.props);
    }
}

#[test]
fn requested_fits_have_exact_short_live_and_cancelled_admission_before_cache() {
    for scheme in ["chelpg", "resp-two-stage"] {
        let spec = request(&spectral(0.02), "HF", false, scheme);
        let bytes = plan(&spec, u64::MAX).unwrap().memory.required_bytes;
        let mut baseline = spec.clone();
        baseline.task.charges = None;
        baseline.task.resp = None;
        assert!(bytes > plan(&baseline, u64::MAX).unwrap().memory.required_bytes);
        run(&Ctx::new().with_memory_limit(bytes), &spec);
        let mut store = ProbeStore {
            lookups: std::cell::Cell::new(0),
        };
        let short = Ctx::new().with_memory_limit(bytes - 1);
        assert_eq!(
            execute_cached(&short, &spec, Some(&mut store))
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        let ctx = Ctx::new().with_memory_limit(bytes);
        let live = ctx.reserve_memory(1).unwrap();
        assert_eq!(
            execute_cached(&ctx, &spec, Some(&mut store))
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        drop(live);
        ctx.cancel_token().cancel();
        assert_eq!(
            execute_cached(&ctx, &spec, Some(&mut store))
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
        assert_eq!(store.lookups.get(), 0);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn malformed_and_unsupported_charge_controls_are_refused_before_lookup() {
    let good =
        serde_json::to_value(request(&spectral(0.02), "HF", false, "resp-two-stage")).unwrap();
    for (field, value) in [
        ("charges", json!("x".repeat(33))),
        ("charges", json!("hirshfeld-i")),
        ("resp", json!({"stage_two_free":vec![0;257]})),
        (
            "resp",
            json!({"stage_two_free":[0],"stage_one_equivalences":vec![vec![0,1];129]}),
        ),
        ("resp", json!({"stage_two_free":[999]})),
        (
            "resp_ensemble",
            json!({"conformers":[],"weights":[1.0,2.0]}),
        ),
        ("resp_topology", json!({"bonds":vec![[0,1,1];32641]})),
        ("resp_import", json!({"isotopes":vec![0;257]})),
    ] {
        let mut value_spec = good.clone();
        value_spec["task"][field] = value;
        let spec: JobSpec = serde_json::from_value(value_spec).unwrap();
        let mut store = ProbeStore {
            lookups: std::cell::Cell::new(0),
        };
        assert!(
            execute_cached(&Ctx::new(), &spec, Some(&mut store)).is_err(),
            "{field}"
        );
        assert_eq!(store.lookups.get(), 0);
    }
    let mut extreme = request(&spectral(0.02), "HF", false, "chelpg");
    extreme.mol.geom = "He 0 0 0\nH 1000 1000 1000".into();
    let mut store = ProbeStore {
        lookups: std::cell::Cell::new(0),
    };
    assert!(execute_cached(&Ctx::new(), &extreme, Some(&mut store)).is_err());
    assert_eq!(store.lookups.get(), 0);
}

#[test]
fn fit_payload_cache_migration_audit_and_threads_preserve_the_native_result() {
    for scheme in ["chelpg", "resp-two-stage"] {
        let spec = request(&spectral(0.02), "MP2", false, scheme);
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
        let field = if scheme == "chelpg" { "esp" } else { "resp" };
        for pointer in [
            format!("/props/{field}"),
            "/factorization/interaction/properties".into(),
        ] {
            let mut wire = serde_json::to_value(&base).unwrap();
            *wire.pointer_mut(&pointer).unwrap() = Value::Null;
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
                .install(|| run(&ctx, &spec));
            assert_eq!(actual.props, base.props);
            assert_eq!(actual.factorization, base.factorization);
        }
    }
}

#[derive(Default)]
struct ScfEvents(AtomicUsize);
impl qemicore_common::ctx::ProgressSink for ScfEvents {
    fn emit(&self, event: &qemicore_common::ctx::Progress) {
        if event.stage.ends_with("/properties/reference")
            && matches!(event.detail, qemicore_common::ctx::Detail::Enter)
        {
            self.0.fetch_add(1, Ordering::Relaxed);
        }
    }
}

#[test]
fn charge_fits_preserve_energy_and_do_not_repeat_reference_attachment() {
    let mut spec = request(&spectral(0.02), "HF", false, "chelpg");
    let fitted_events = Arc::new(ScfEvents::default());
    let fitted = run(&Ctx::new().with_progress(fitted_events.clone()), &spec);
    spec.task.charges = None;
    let plain_events = Arc::new(ScfEvents::default());
    let plain = run(&Ctx::new().with_progress(plain_events.clone()), &spec);
    assert_eq!(fitted.energy, plain.energy);
    assert_eq!(fitted.diag.iterations, plain.diag.iterations);
    assert_eq!(fitted_events.0.load(Ordering::Relaxed), 1);
    assert_eq!(
        fitted_events.0.load(Ordering::Relaxed),
        plain_events.0.load(Ordering::Relaxed)
    );
    // The retained evaluator has exactly one reference-properties attachment.
    assert!(fitted.props.unwrap().esp.is_some());
    assert!(plain.props.unwrap().esp.is_none());
}
