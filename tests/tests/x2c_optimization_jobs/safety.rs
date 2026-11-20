use super::{CalcResult, Ctx, JobSpec, Status, execute, job, plan_with_ctx};
use qemicore_workflow::store::{self, CacheKey, ResultStore, SqliteStore, Verification};
use serde_json::json;

#[test]
fn exact_short_parent_occupied_and_warm_admission_release_all_storage() {
    for family in ["X2C-RHF", "X2C-RKS"] {
        let s = job(family, true, false);
        let bytes = plan_with_ctx(&Ctx::new(), &s)
            .unwrap()
            .memory
            .required_bytes;
        let root = Ctx::new().with_memory_limit(bytes);
        let ctx = root.reserve_memory(bytes).unwrap();
        let mut db = SqliteStore::in_memory().unwrap();
        for cached in [false, true] {
            let r = store::execute_cached(&ctx, &s, Some(&mut db)).unwrap();
            assert_eq!(r.status, Status::Warn, "{:?}", r.error);
            assert_eq!(r.run.cached, cached);
            assert_eq!(ctx.memory().used(), 0);
        }
        let held = ctx.reserve_memory(1).unwrap();
        let failed = store::execute_cached(&ctx, &s, Some(&mut db)).unwrap();
        assert_eq!(failed.error.unwrap().code(), "MEM_EXCEEDED");
        assert!(failed.x2c.is_none() && failed.opt.is_none() && failed.gradient.is_none());
        drop(held);
        drop(ctx);
        assert_eq!(root.memory().used(), 0);
        let short = Ctx::new().with_memory_limit(bytes - 1);
        assert_eq!(
            execute(&short, &s).unwrap().error.unwrap().code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(short.memory().used(), 0);
    }
}

#[test]
fn every_trajectory_final_state_and_source_binding_requires_full_cache_replay() {
    for family in ["X2C-RHF", "X2C-RKS"] {
        let s = job(family, false, false);
        let ctx = Ctx::new();
        let mut db = SqliteStore::in_memory().unwrap();
        let key = CacheKey::of(&s).unwrap();
        let clean = store::execute_cached(&ctx, &s, Some(&mut db)).unwrap();
        assert_eq!(clean.status, Status::Warn, "{:?}", clean.error);
        for (path, value) in [
            ("/x2c/optimization/evaluations/0/energy", json!(-99.)),
            (
                "/x2c/optimization/evaluations/1/diagnostics_hash",
                json!("wrong"),
            ),
            ("/x2c/optimization/cycles/0/accepted", json!(0)),
            (
                "/x2c/optimization/final_evaluation/geometry/0/2",
                json!(99.),
            ),
            ("/x2c/optimization/starting_plan/basis_hash", json!("wrong")),
            ("/x2c/optimization/controls/max_cycles", json!(256)),
            ("/x2c/optimization/minimum_verified", json!(true)),
            ("/x2c/hamiltonian_hash", json!("wrong")),
            ("/gradient/components/0/2", json!(99.)),
            ("/energy/total", json!(99.)),
        ] {
            let mut v = serde_json::to_value(&clean).unwrap();
            *v.pointer_mut(path)
                .unwrap_or_else(|| panic!("missing {path}")) = value;
            let bad: CalcResult = serde_json::from_value(v).unwrap();
            db.record(&key, &bad, None).unwrap();
            let audited =
                store::execute_cached_verified(&ctx, &s, &mut db, Verification::default()).unwrap();
            assert_eq!(
                audited.cache_audit.unwrap().outcome,
                qemicore_common::schema::cache::AuditOutcome::Mismatch
            );
            assert_eq!(db.lookup(&key).unwrap().unwrap().x2c, bad.x2c);
            let fresh = store::execute_cached(&ctx, &s, Some(&mut db)).unwrap();
            assert!(!fresh.run.cached);
            assert_eq!(fresh.x2c, clean.x2c);
            assert_eq!(fresh.opt, clean.opt);
            assert_eq!(fresh.energy, clean.energy);
            assert_eq!(ctx.memory().used(), 0);
        }
    }
}

#[test]
fn staged_cancellation_never_publishes_a_partial_trajectory_or_cache_entry() {
    use qemicore_common::ctx::{Detail, Progress, ProgressSink};
    use std::sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    };
    struct Watch {
        root: Ctx,
        name: &'static str,
        leave: bool,
        fired: AtomicBool,
    }
    impl ProgressSink for Watch {
        fn emit(&self, p: &Progress) {
            let edge = self.name != "x2c/optimization"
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
    for (name, leave) in [
        ("x2c/optimization", false),
        ("x2c/optimization", true),
        ("x2c/optimization-trial", false),
        ("x2c/optimization-final", false),
        ("x2c/optimization-publish", false),
    ] {
        let root = Ctx::new();
        let watch = Arc::new(Watch {
            root: root.clone(),
            name,
            leave,
            fired: AtomicBool::new(false),
        });
        let ctx = root.with_progress(watch.clone());
        let s = job("X2C-RHF", false, false);
        let mut db = SqliteStore::in_memory().unwrap();
        let r = store::execute_cached(&ctx, &s, Some(&mut db)).unwrap();
        assert!(watch.fired.load(Ordering::SeqCst), "{name}/{leave}");
        assert_eq!(r.error.unwrap().code(), "CANCELLED");
        assert!(r.x2c.is_none() && r.opt.is_none() && r.gradient.is_none());
        assert_eq!(db.len().unwrap(), 0);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn failed_native_reference_does_not_fall_back_or_publish_search_evidence() {
    let mut s: JobSpec = job("X2C-RHF", false, false);
    s.mol.geom = "O 0 0 0\nH 0.7586 0 0.5043\nH -0.7586 0 0.5043".into();
    s.engine.max_iterations = Some(1);
    let ctx = Ctx::new();
    let r = execute(&ctx, &s).unwrap();
    assert_eq!(r.status, Status::Fail);
    assert!(r.error.is_some());
    assert!(r.x2c.is_none() && r.opt.is_none() && r.gradient.is_none());
    assert_eq!(ctx.memory().used(), 0);
}
