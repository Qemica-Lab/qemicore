//! Retained multi-conformer fits, bounded admission and mandatory cache replay.
use super::*;
use oracle::ensemble_oracle::{block, verify};
use qemicore_common::schema::{
    cache::AuditOutcome,
    job::{RespConformerSpec, RespEnsembleSpec, RespSpec},
};
use std::cell::Cell;
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

fn request(model: &Value, method: &str, open: bool) -> JobSpec {
    let mut s = job(model, method, open);
    if !open {
        s.mol.geom = "He 0 0 0\nH 0 0 0.77".into();
        s.mol.charge = 1;
    }
    s.task.charges = Some("resp-two-stage".into());
    s.task.resp = Some(RespSpec {
        stage_one_equivalences: vec![],
        stage_two_free: (0..if open { 3 } else { 2 }).collect(),
        stage_two_equivalences: vec![],
    });
    s.task.resp_ensemble = Some(RespEnsembleSpec {
        variables: None,
        conformers: vec![RespConformerSpec {
            geom: if open {
                "H 0 0 0\nH 0 0 0.9\nH 0 0 1.9"
            } else {
                "He 0 0 0\nH 0 0 0.9"
            }
            .into(),
            format: None,
        }],
        weights: vec![1., 3.],
    });
    s
}

fn mapped_request(model: &Value, method: &str, open: bool) -> JobSpec {
    use qemicore_common::schema::job::{RespSite, RespVariablesSpec};
    let mut s = request(model, method, open);
    s.task.resp = None;
    s.task.resp_ensemble.as_mut().unwrap().variables = Some(RespVariablesSpec {
        stage_one_equivalences: vec![],
        stage_two_free: (0..2)
            .flat_map(|conformer| {
                (0..if open { 3 } else { 2 }).map(move |atom| RespSite { conformer, atom })
            })
            .collect(),
        stage_two_equivalences: vec![],
    });
    s
}

#[test]
fn mapped_ensembles_use_actual_retained_and_automatic_family_reference_densities() {
    for model in [spectral(0.02), thc(3)] {
        for (method, convention) in [
            ("HF", None),
            ("UHF", None),
            ("ROHF", Some("roothaan")),
            ("ROHF", Some("davidson")),
        ] {
            let provider = if method != "HF" && model["kind"] == "thc" {
                thc(6)
            } else {
                model.clone()
            };
            let mut s = mapped_request(&provider, method, method != "HF");
            s.engine.rohf_convention = convention.map(str::to_owned);
            verify(&s, &run(&Ctx::new(), &s));
        }
    }
    let model = json!({"kind":"automatic","family":{"cholesky_threshold":1e-12,"replacement_target_ha":100.,"objective":"logical_toffolis","candidates":[{"kind":"spectral","spectral_threshold":0.02}]}});
    let mut s = mapped_request(&model, "HF", false);
    s.task.prop = "resource".into();
    verify(&s, &run(&Ctx::new(), &s));
}

#[test]
fn mapped_retained_cache_replays_each_actual_reference_and_rejects_tampering() {
    let s = mapped_request(&spectral(0.02), "HF", false);
    let events = Arc::new(Scfs::default());
    let ctx = Ctx::new().with_progress(events.clone());
    let mut store = SqliteStore::in_memory().unwrap();
    let first = execute_cached(&ctx, &s, Some(&mut store)).unwrap();
    assert!(!first.run.cached);
    assert_eq!(events.0.swap(0, Ordering::Relaxed), 2);
    assert!(
        execute_cached(&ctx, &s, Some(&mut store))
            .unwrap()
            .run
            .cached
    );
    assert_eq!(events.0.swap(0, Ordering::Relaxed), 2);
    for pointer in [
        "/props/resp/ensemble/retained/references/1/density_hash",
        "/props/resp/ensemble/retained/references/1/source/retained_hash",
    ] {
        let mut wire = serde_json::to_value(&first).unwrap();
        *wire.pointer_mut(pointer).unwrap() = json!("0".repeat(64));
        let corrupt: CalcResult = serde_json::from_value(wire).unwrap();
        store
            .record(&CacheKey::of(&s).unwrap(), &corrupt, None)
            .unwrap();
        let replay = execute_cached(&ctx, &s, Some(&mut store)).unwrap();
        assert!(!replay.run.cached);
        assert_eq!(replay.props, first.props);
        assert_eq!(events.0.swap(0, Ordering::Relaxed), 2);
    }
    let mut corrupt = first.clone();
    let Some(qemicore_common::schema::result::RespResult::ComputedMapped { data }) =
        &mut corrupt.props.as_mut().unwrap().resp
    else {
        panic!();
    };
    data.stage_two.charges[1][0] += 0.1;
    store
        .record(&CacheKey::of(&s).unwrap(), &corrupt, None)
        .unwrap();
    let audited = execute_cached_verified(&ctx, &s, &mut store, Verification::default()).unwrap();
    assert_eq!(audited.cache_audit.unwrap().outcome, AuditOutcome::Mismatch);
    assert_eq!(events.0.swap(0, Ordering::Relaxed), 2);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn joint_fits_match_independent_actual_provider_densities_for_all_references() {
    for open in [false, true] {
        for model in [spectral(0.02), thc(if open { 6 } else { 3 })] {
            for method in if open {
                vec!["UHF", "MP2", "ROHF"]
            } else {
                vec!["HF", "MP2"]
            } {
                let mut s = request(&model, method, open);
                for convention in if method == "ROHF" {
                    vec!["roothaan", "davidson"]
                } else {
                    vec![""]
                } {
                    s.engine.rohf_convention = (!convention.is_empty()).then(|| convention.into());
                    let result = run(&Ctx::new(), &s);
                    verify(&s, &result);
                    let r = block(&result)
                        .ensemble
                        .as_ref()
                        .unwrap()
                        .retained
                        .as_ref()
                        .unwrap();
                    assert_ne!(
                        r.references[0].source.basis_hash,
                        r.references[1].source.basis_hash
                    );
                    assert_ne!(r.references[0].density_hash, r.references[1].density_hash);
                    let text = qemicore_common::report::markdown::render(&result).unwrap();
                    assert!(
                        text.contains("Retained-reference ensemble")
                            && text.contains("full density")
                    );
                }
            }
        }
    }
}

#[test]
fn independent_rank_search_and_canonical_family_recipes_are_preserved() {
    let mut model = thc(3);
    model["replacement_target_ha"] = json!(100.);
    let s = request(&model, "HF", false);
    let result = run(&Ctx::new(), &s);
    verify(&s, &result);
    for r in &block(&result)
        .ensemble
        .as_ref()
        .unwrap()
        .retained
        .as_ref()
        .unwrap()
        .references
    {
        assert!(r.source.selection.is_some());
    }
    for candidate in [
        json!({"kind":"spectral","spectral_threshold":0.02}),
        json!({"kind":"thc","rank":2}),
        json!({"kind":"thc","rank":3}),
    ] {
        let mut model = json!({"kind":"automatic","family":{"cholesky_threshold":1e-12,"replacement_target_ha":100.,"objective":"logical_toffolis","candidates":[candidate],"thc":{"max_iterations":0}}});
        if candidate["kind"] == "spectral" {
            model["family"].as_object_mut().unwrap().remove("thc");
        }
        let mut s = request(&model, "HF", false);
        s.task.prop = "resource".into();
        let result = run(&Ctx::new(), &s);
        verify(&s, &result);
        for r in &block(&result)
            .ensemble
            .as_ref()
            .unwrap()
            .retained
            .as_ref()
            .unwrap()
            .references
        {
            assert_eq!(r.source.convention, "native-canonical-family-interaction/1");
        }
    }
}

#[test]
fn ensemble_identity_weight_scaling_roundtrip_and_threads_are_stable() {
    let s = request(&spectral(0.02), "MP2", false);
    let canonical = canonical_spec(&s).unwrap();
    assert_eq!(canonical_spec(&canonical).unwrap(), canonical);
    assert_eq!(
        canonical_spec(&JobSpec::from_toml(&canonical.to_toml().unwrap()).unwrap()).unwrap(),
        canonical
    );
    let mut scaled = s.clone();
    scaled.task.resp_ensemble.as_mut().unwrap().weights = vec![2., 6.];
    assert_eq!(CacheKey::of(&s).unwrap(), CacheKey::of(&scaled).unwrap());
    let base = run(&Ctx::new(), &s);
    for threads in [1, 2, 8] {
        let result = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| run(&Ctx::new(), &s));
        assert_eq!(result.props, base.props);
    }
    let restored = CalcResult::from_json(&base.to_json().unwrap()).unwrap();
    assert_eq!(restored.props, base.props);
    scaled.task.resp_ensemble.as_mut().unwrap().weights = vec![3., 2.];
    assert_ne!(CacheKey::of(&s).unwrap(), CacheKey::of(&scaled).unwrap());
}

#[derive(Default)]
struct Store {
    lookups: Cell<usize>,
    writes: usize,
    context: Option<Ctx>,
    fail_record: bool,
}
impl ResultStore for Store {
    fn lookup(&self, _: &CacheKey) -> qemicore_common::Result<Option<CalcResult>> {
        panic!("unbounded lookup");
    }
    fn lookup_bounded(
        &self,
        _: &CacheKey,
        limit: u64,
    ) -> qemicore_common::Result<Option<CalcResult>> {
        assert_eq!(limit, 16 << 20);
        self.lookups.set(self.lookups.get() + 1);
        Ok(None)
    }
    fn record(
        &mut self,
        _: &CacheKey,
        _: &CalcResult,
        _: Option<&std::path::Path>,
    ) -> qemicore_common::Result<()> {
        self.writes += 1;
        if let Some(ctx) = &self.context {
            assert!(ctx.memory().used() > (1041 << 20));
        }
        if self.fail_record {
            return Err(qemicore_common::QError::Numeric {
                operation: "ensemble store fixture".into(),
                message: "intentional record failure".into(),
            });
        }
        Ok(())
    }
    fn backend(&self) -> &'static str {
        "ensemble-probe"
    }
}

#[test]
fn exact_short_held_cancelled_and_malformed_inputs_are_admitted_before_lookup() {
    let s = request(&spectral(0.02), "HF", false);
    let bytes = plan(&s, u64::MAX).unwrap().memory.required_bytes;
    run(&Ctx::new().with_memory_limit(bytes), &s);
    let mut store = Store::default();
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert_eq!(
        execute_cached(&short, &s, Some(&mut store))
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    let ctx = Ctx::new().with_memory_limit(bytes);
    let held = ctx.reserve_memory(1).unwrap();
    assert_eq!(
        execute_cached(&ctx, &s, Some(&mut store))
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    drop(held);
    ctx.cancel_token().cancel();
    assert_eq!(
        execute_cached(&ctx, &s, Some(&mut store))
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    for i in 0..8 {
        let mut bad = s.clone();
        let e = bad.task.resp_ensemble.as_mut().unwrap();
        match i {
            0 => e.weights.clear(),
            1 => e.weights[0] = 0.,
            2 => e.weights[0] = f64::NAN,
            3 => e.conformers[0].format = Some("x".repeat(33)),
            4 => e.conformers[0].geom = "x".repeat((1 << 20) + 1),
            5 => e.conformers[0].geom = "H 0 0 0\nHe 0 0 0.9".into(),
            6 => e.conformers = vec![e.conformers[0].clone(); 64],
            _ => e.weights = vec![f64::MIN_POSITIVE, f64::MAX],
        }
        assert!(
            execute_cached(&Ctx::new(), &bad, Some(&mut store)).is_err(),
            "case {i}"
        );
    }
    assert_eq!(store.lookups.get(), 0);
    let ctx = Ctx::new().with_memory_limit(bytes);
    let fresh = execute_cached(&ctx, &s, Some(&mut store)).unwrap();
    assert_ne!(fresh.status, Status::Fail, "{:?}", fresh.error);
    assert_eq!(store.lookups.get(), 1);
    assert_eq!(store.writes, 1);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn mandatory_replay_rejects_provenance_and_fit_corruption_and_preserves_audits() {
    let s = request(&spectral(0.02), "HF", false);
    let ctx = Ctx::new().with_memory_limit(plan(&s, u64::MAX).unwrap().memory.required_bytes);
    let base = Box::new(run(&ctx, &s));
    let key = CacheKey::of(&s).unwrap();
    let mut store = SqliteStore::in_memory().unwrap();
    store.record(&key, &base, None).unwrap();
    assert!(
        execute_cached(&ctx, &s, Some(&mut store))
            .unwrap()
            .run
            .cached
    );
    for pointer in [
        "/props/resp/ensemble/retained/references/1/density_hash",
        "/props/resp/ensemble/retained/references/1/source/retained_hash",
    ] {
        let mut wire = serde_json::to_value(&*base).unwrap();
        *wire.pointer_mut(pointer).unwrap() = json!("0".repeat(64));
        let corrupt: CalcResult = serde_json::from_value(wire).unwrap();
        store.record(&key, &corrupt, None).unwrap();
        let replay = execute_cached(&ctx, &s, Some(&mut store)).unwrap();
        assert!(!replay.run.cached);
        assert_eq!(replay.props, base.props);
    }
    let mut wire = serde_json::to_value(&*base).unwrap();
    *wire.pointer_mut("/props/resp/stage_two/rms").unwrap() = json!(0.125);
    let corrupt: CalcResult = serde_json::from_value(wire).unwrap();
    store.record(&key, &corrupt, None).unwrap();
    let audited = execute_cached_verified(&ctx, &s, &mut store, Verification::default()).unwrap();
    assert_eq!(audited.cache_audit.unwrap().outcome, AuditOutcome::Mismatch);
    assert_eq!(store.lookup(&key).unwrap().unwrap().props, corrupt.props);
    store.record(&key, &base, None).unwrap();
    assert_eq!(
        execute_cached_verified(&ctx, &s, &mut store, Verification::default())
            .unwrap()
            .cache_audit
            .unwrap()
            .outcome,
        AuditOutcome::Matched
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn primary_only_and_repeated_geometry_fit_and_legacy_wire_remain_explicit() {
    let mut s = request(&spectral(0.02), "HF", false);
    let e = s.task.resp_ensemble.as_mut().unwrap();
    e.conformers.clear();
    e.weights = vec![1.];
    let base = run(&Ctx::new(), &s);
    verify(&s, &base);
    let mut wire = serde_json::to_value(&base).unwrap();
    wire.pointer_mut("/props/resp/ensemble")
        .unwrap()
        .as_object_mut()
        .unwrap()
        .remove("retained");
    let old: CalcResult = serde_json::from_value(wire).unwrap();
    assert!(block(&old).ensemble.as_ref().unwrap().retained.is_none());
    let e = s.task.resp_ensemble.as_mut().unwrap();
    e.conformers.push(RespConformerSpec {
        geom: s.mol.geom.clone(),
        format: None,
    });
    e.weights = vec![1., 1.];
    let repeated = run(&Ctx::new(), &s);
    verify(&s, &repeated);
    let p = block(&repeated)
        .ensemble
        .as_ref()
        .unwrap()
        .retained
        .as_ref()
        .unwrap();
    assert_eq!(p.references[0], p.references[1]);
}

#[derive(Default)]
struct Scfs(AtomicUsize);
impl qemicore_common::ctx::ProgressSink for Scfs {
    fn emit(&self, e: &qemicore_common::ctx::Progress) {
        if e.iteration == Some(1)
            && matches!(e.detail, qemicore_common::ctx::Detail::ScfIteration { .. })
        {
            self.0.fetch_add(1, Ordering::Relaxed);
        }
    }
}

#[test]
fn cache_miss_hit_and_audit_run_each_reference_exactly_once() {
    let s = request(&spectral(0.02), "MP2", false);
    let events = Arc::new(Scfs::default());
    let ctx = Ctx::new().with_progress(events.clone());
    let mut store = SqliteStore::in_memory().unwrap();
    let first = execute_cached(&ctx, &s, Some(&mut store)).unwrap();
    assert!(!first.run.cached);
    assert_eq!(events.0.swap(0, Ordering::Relaxed), 2);
    let hit = execute_cached(&ctx, &s, Some(&mut store)).unwrap();
    assert!(hit.run.cached);
    assert_eq!(events.0.swap(0, Ordering::Relaxed), 2);
    let audited = execute_cached_verified(&ctx, &s, &mut store, Verification::default()).unwrap();
    assert_eq!(audited.cache_audit.unwrap().outcome, AuditOutcome::Matched);
    assert_eq!(events.0.swap(0, Ordering::Relaxed), 2);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn imported_topology_and_full_reference_survive_correlation_and_active_controls() {
    for mol2 in [false, true] {
        let mut s = charges_topology::request(mol2);
        s.task.resp_ensemble = Some(RespEnsembleSpec {
            variables: None,
            conformers: vec![RespConformerSpec {
                geom: s.mol.geom.clone(),
                format: s.mol.format.clone(),
            }],
            weights: vec![1., 2.],
        });
        let base = run(&Ctx::new(), &s);
        verify(&s, &base);
        let canonical = canonical_spec(&s).unwrap();
        assert_eq!(run(&Ctx::new(), &canonical).props, base.props);
        assert!(block(&base).topology.is_some());
    }
    let mut s = allocation_jobs::request(&spectral(0.02), true, "none");
    s.task.charges = Some("resp-two-stage".into());
    s.task.resp = Some(RespSpec {
        stage_one_equivalences: vec![],
        stage_two_free: vec![0, 1, 2],
        stage_two_equivalences: vec![],
    });
    s.task.resp_ensemble = Some(RespEnsembleSpec {
        variables: None,
        conformers: vec![RespConformerSpec {
            geom: "O 0 0 0\nH 0 -0.8 0.6\nH 0 0.8 0.6".into(),
            format: None,
        }],
        weights: vec![1., 2.],
    });
    let base = run(&Ctx::new(), &s);
    s.method.frozen_core = Some(qemicore_common::schema::job::FrozenCoreSpec::Count(1));
    s.method.fno_threshold = Some(1e-3);
    assert_eq!(run(&Ctx::new(), &s).props, base.props);
    s.task.active_space = None;
    assert_eq!(run(&Ctx::new(), &s).props, base.props);
    s.method.method = "HF".into();
    s.method.frozen_core = None;
    s.method.fno_threshold = None;
    assert_eq!(run(&Ctx::new(), &s).props, base.props);
}

#[test]
fn failed_additional_reference_does_not_publish_a_partial_fit_or_lose_primary_energy() {
    let mut s = request(&spectral(0.02), "HF", false);
    s.task.resp_ensemble.as_mut().unwrap().conformers[0].geom = "He 0 0 0\nH 0 0 0".into();
    let ctx = Ctx::new();
    let result = run(&ctx, &s);
    assert!(result.props.as_ref().unwrap().resp.is_none());
    let errors = &result
        .factorization
        .as_ref()
        .unwrap()
        .interaction
        .as_ref()
        .unwrap()
        .properties
        .as_ref()
        .unwrap()
        .failures;
    assert_eq!(errors.len(), 1);
    assert_eq!(errors[0].property, "resp");
    s.task.resp_ensemble = None;
    assert_eq!(run(&ctx, &s).energy, result.energy);
}

struct CancelAdditional(Ctx);
#[test]
fn cache_finalization_keeps_result_owners_live_and_releases_them_on_store_error() {
    let s = request(&spectral(0.02), "HF", false);
    let ctx = Ctx::new().with_memory_limit(plan(&s, u64::MAX).unwrap().memory.required_bytes);
    let mut store = Store {
        context: Some(ctx.clone()),
        fail_record: true,
        ..Store::default()
    };
    assert_eq!(
        execute_cached(&ctx, &s, Some(&mut store))
            .unwrap_err()
            .code(),
        "NUMERIC"
    );
    assert_eq!(store.writes, 1);
    assert_eq!(ctx.memory().used(), 0);
    store.fail_record = false;
    assert!(execute_cached(&ctx, &s, Some(&mut store)).is_ok());
    assert_eq!(store.writes, 2);
    assert_eq!(ctx.memory().used(), 0);
}

impl qemicore_common::ctx::ProgressSink for CancelAdditional {
    fn emit(&self, e: &qemicore_common::ctx::Progress) {
        if e.stage.ends_with("/resp/conformer/1/reference")
            && matches!(e.detail, qemicore_common::ctx::Detail::Enter)
        {
            self.0.cancel_token().cancel();
        }
    }
}

#[test]
fn cancellation_during_additional_reference_is_fatal_and_releases_live_owners() {
    let s = request(&spectral(0.02), "HF", false);
    let root = Ctx::new().with_memory_limit(plan(&s, u64::MAX).unwrap().memory.required_bytes);
    let ctx = root
        .clone()
        .with_progress(Arc::new(CancelAdditional(root.clone())));
    let result = execute(&ctx, &s).unwrap();
    assert_eq!(result.status, Status::Fail);
    assert_eq!(result.error.unwrap().code(), "CANCELLED");
    assert!(result.props.is_none());
    assert_eq!(root.memory().used(), 0);
}
