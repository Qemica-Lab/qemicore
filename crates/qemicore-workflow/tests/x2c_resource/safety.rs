use super::*;
use qemicore_workflow::store::{self, CacheKey, ResultStore, SqliteStore, Verification};

#[test]
fn lookup_is_bounded_and_happens_only_after_complete_native_replay() {
    struct Store {
        count: Arc<Count>,
        value: Option<CalcResult>,
        lookups: AtomicUsize,
    }
    impl ResultStore for Store {
        fn lookup(&self, _: &CacheKey) -> qemicore_common::Result<Option<CalcResult>> {
            panic!("unbounded lookup must never be called")
        }
        fn lookup_bounded(
            &self,
            _: &CacheKey,
            bytes: u64,
        ) -> qemicore_common::Result<Option<CalcResult>> {
            assert_eq!(bytes, 4 << 20);
            assert_eq!(
                self.count.0.load(Ordering::SeqCst),
                self.lookups.fetch_add(1, Ordering::SeqCst) + 1
            );
            Ok(self.value.clone())
        }
        fn record(
            &mut self,
            _: &CacheKey,
            r: &CalcResult,
            _: Option<&std::path::Path>,
        ) -> qemicore_common::Result<()> {
            assert_eq!(r.status, Status::Warn);
            assert!(r.resource.is_some() && r.x2c.as_ref().unwrap().resource.is_some());
            self.value = Some(r.clone());
            Ok(())
        }
        fn backend(&self) -> &'static str {
            "bounded-test"
        }
    }
    let count = Arc::new(Count::default());
    let ctx = Ctx::new().with_progress(count.clone());
    let mut db = Store {
        count,
        value: None,
        lookups: AtomicUsize::new(0),
    };
    let mut s = job("X2C-RKS", true, true);
    for (cached, label) in [(false, "first"), (true, "current caller")] {
        s.task.intent = Some(label.into());
        s.task.experiment = Some(format!("experiment: {label}"));
        let r = store::execute_cached(&ctx, &s, Some(&mut db)).unwrap();
        assert_eq!(r.status, Status::Warn, "{:?}", r.error);
        assert_eq!(r.run.cached, cached);
        assert_eq!(r.run.intent, s.task.intent);
        assert_eq!(r.run.experiment, s.task.experiment);
    }
    assert_eq!(db.lookups.load(Ordering::SeqCst), 2);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn strict_controls_and_bounded_domain_refuse_silent_fallback() {
    let s = job("X2C-RHF", false, false);
    for (section, key, value) in [
        ("task", "charges", json!("bader")),
        ("task", "active_space", json!({"orbitals":2,"electrons":3})),
        ("task", "target", json!("1 kcal/mol")),
        ("task", "encoding", json!({"df_rotation_precision":true})),
        ("task", "encoding", json!({"joint_allocation":true})),
        ("task", "encoding", json!({"coefficient_bits":0})),
        ("task", "encoding", json!({"rotation_bits":65})),
        ("engine", "fock", json!("df")),
        ("engine", "ir_response", json!("analytic")),
        ("engine", "hessian_response", json!("analytic")),
        ("engine", "thermo", json!({"temperature":298.15})),
    ] {
        let mut v = serde_json::to_value(&s).unwrap();
        v[section][key] = value;
        if let Ok(bad) = JobSpec::from_json(&v.to_string()) {
            assert!(canonical_spec(&bad).is_err(), "{section}.{key}");
            assert!(plan_with_ctx(&Ctx::new(), &bad).is_err());
        }
    }
    for value in [0., f64::NAN, f64::INFINITY, 2.] {
        let mut bad = s.clone();
        bad.task.precision = Some(value);
        assert!(canonical_spec(&bad).is_err());
        bad.task.precision = None;
        bad.engine.cholesky_threshold = Some(value);
        assert!(canonical_spec(&bad).is_err());
    }
    let mut plain = s.clone();
    plain.task.prop = "energy".into();
    plain.task.precision = Some(0.001);
    assert!(canonical_spec(&plain).is_err());
    let mut atom = s.clone();
    atom.mol.geom = "He 0 0 0".into();
    atom.mol.charge = 0;
    assert!(plan_with_ctx(&Ctx::new(), &atom).is_err());
    atom.mol.geom = "H 0 0 0\nH 0 0 1\nH 0 0 2\nH 0 0 3\nH 0 0 4\nH 0 0 5".into();
    assert!(plan_with_ctx(&Ctx::new(), &atom).is_err());
}

#[test]
fn exact_short_parent_occupied_and_warm_admission_is_source_priced() {
    for family in FAMILIES {
        let s = job(family, true, true);
        let p = plan_with_ctx(&Ctx::new(), &s).unwrap();
        let rp = p.x2c.as_ref().unwrap().resource.as_ref().unwrap();
        assert!(rp.workspace_bytes > 64 << 20);
        let parent = Ctx::new().with_memory_limit(p.memory.required_bytes);
        let ctx = parent.reserve_memory(p.memory.required_bytes).unwrap();
        let mut db = SqliteStore::in_memory().unwrap();
        for cached in [false, true] {
            let count = Arc::new(Count::default());
            let observed = ctx.clone().with_progress(count.clone());
            let r = store::execute_cached(&observed, &s, Some(&mut db)).unwrap();
            assert_eq!(r.status, Status::Warn, "{:?}", r.error);
            assert_eq!(r.run.cached, cached);
            assert_eq!(
                count.0.load(Ordering::SeqCst),
                1,
                "cache reuse requires native replay"
            );
            assert_eq!(ctx.memory().used(), 0);
        }
        let held = ctx.reserve_memory(1).unwrap();
        let r = store::execute_cached(&ctx, &s, Some(&mut db)).unwrap();
        assert_eq!(r.error.unwrap().code(), "MEM_EXCEEDED");
        assert!(r.resource.is_none() && r.x2c.is_none());
        assert_eq!(ctx.memory().used(), 1);
        drop(held);
        drop(ctx);
        assert_eq!(parent.memory().used(), 0);
        let short = Ctx::new().with_memory_limit(p.memory.required_bytes - 1);
        let r = execute(&short, &s).unwrap();
        assert_eq!(r.error.unwrap().code(), "MEM_EXCEEDED");
        assert!(r.resource.is_none() && r.x2c.is_none());
        assert_eq!(short.memory().used(), 0);
    }
}

#[test]
fn plausible_cache_tampering_is_replayed_and_audited_evidence_preserved() {
    for family in FAMILIES {
        let ctx = Ctx::new();
        let s = job(family, true, true);
        let key = CacheKey::of(&s).unwrap();
        let mut db = SqliteStore::in_memory().unwrap();
        let clean = store::execute_cached(&ctx, &s, Some(&mut db)).unwrap();
        assert_eq!(clean.status, Status::Warn, "{:?}", clean.error);
        for (path, value) in [
            ("/resource/lambda", json!(7.)),
            ("/resource/encodings/0/toffolis", json!(12345)),
            (
                "/resource/encodings/1/df_coefficient_precision/root_bound",
                json!(0.123),
            ),
            ("/x2c/resource/operator_hash", json!("f".repeat(64))),
            ("/x2c/resource/reconstruction_residual", json!(1e-9)),
            ("/x2c/resource/nuclear_repulsion_hartree", json!(0.42)),
            ("/x2c/plan/resource/workspace_bytes", json!(1)),
            ("/x2c/resource/report_hash", json!("a".repeat(64))),
        ] {
            let mut v = serde_json::to_value(&clean).unwrap();
            *v.pointer_mut(path).unwrap() = value;
            let bad: CalcResult = serde_json::from_value(v).unwrap();
            db.record(&key, &bad, None).unwrap();
            let checked =
                store::execute_cached_verified(&ctx, &s, &mut db, Verification::default()).unwrap();
            assert_eq!(
                checked.cache_audit.unwrap().outcome,
                qemicore_common::schema::cache::AuditOutcome::Mismatch
            );
            let preserved = db.lookup(&key).unwrap().unwrap();
            assert_eq!(preserved.resource, bad.resource);
            assert_eq!(preserved.x2c, bad.x2c);
            let fresh = store::execute_cached(&ctx, &s, Some(&mut db)).unwrap();
            assert!(!fresh.run.cached);
            assert_eq!(fresh.resource, clean.resource);
            assert_eq!(fresh.x2c, clean.x2c);
            assert_eq!(ctx.memory().used(), 0);
        }
    }
}

#[test]
fn early_late_publication_cancellation_and_nonconvergence_publish_nothing() {
    use std::sync::atomic::AtomicBool;
    struct Watch {
        root: Ctx,
        name: &'static str,
        leave: bool,
        fired: AtomicBool,
    }
    impl ProgressSink for Watch {
        fn emit(&self, p: &Progress) {
            let edge = self.name.ends_with("publish")
                || if self.leave {
                    matches!(p.detail, Detail::Leave { .. })
                } else {
                    matches!(p.detail, Detail::Enter)
                };
            if p.stage.ends_with(self.name) && edge {
                self.fired.store(true, Ordering::SeqCst);
                self.root.cancel_token().cancel();
            }
        }
    }
    for family in FAMILIES {
        let s = job(family, true, false);
        for (name, leave) in [
            ("x2c/resource", false),
            ("x2c/resource", true),
            ("ao2mo/x2c", true),
            ("x2c/resource-publish", false),
        ] {
            let root = Ctx::new();
            let watch = Arc::new(Watch {
                root: root.clone(),
                name,
                leave,
                fired: AtomicBool::new(false),
            });
            let ctx = root.with_progress(watch.clone());
            let mut db = SqliteStore::in_memory().unwrap();
            let r = store::execute_cached(&ctx, &s, Some(&mut db)).unwrap();
            assert!(watch.fired.load(Ordering::SeqCst));
            assert_eq!(r.error.unwrap().code(), "CANCELLED");
            assert!(r.x2c.is_none() && r.resource.is_none());
            assert_eq!(db.len().unwrap(), 0);
            assert_eq!(ctx.memory().used(), 0);
        }
        let mut bad = s;
        bad.engine.max_iterations = Some(1);
        let r = execute(&Ctx::new(), &bad).unwrap();
        assert_eq!(r.status, Status::Fail);
        assert!(r.x2c.is_none() && r.resource.is_none());
    }
    let ctx = Ctx::new();
    ctx.cancel_token().cancel();
    let result = execute(&ctx, &job("X2C-RHF", false, false));
    match result {
        Ok(r) => assert_eq!(r.error.unwrap().code(), "CANCELLED"),
        Err(e) => assert_eq!(e.code(), "CANCELLED"),
    }
    assert_eq!(ctx.memory().used(), 0);
}
