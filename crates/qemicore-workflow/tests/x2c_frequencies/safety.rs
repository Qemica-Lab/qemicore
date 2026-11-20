use super::{CalcResult, Ctx, FAMILIES, Status, job, plan_with_ctx, success};
use qemicore_workflow::store::{self, CacheKey, ResultStore, SqliteStore, Verification};
use serde_json::json;

#[test]
fn exact_short_parent_occupied_and_warm_admission_release_all_storage() {
    for family in FAMILIES {
        let s = job(family, true, true);
        let bytes = plan_with_ctx(&Ctx::new(), &s)
            .unwrap()
            .memory
            .required_bytes;
        let root = Ctx::new().with_memory_limit(bytes);
        let ctx = root.reserve_memory(bytes).unwrap();
        let mut db = SqliteStore::in_memory().unwrap();
        for cached in [false, true] {
            let r = store::execute_cached(&ctx, &s, Some(&mut db)).unwrap();
            assert_eq!(r.status, Status::Warn, "{family}: {:?}", r.error);
            assert_eq!(r.run.cached, cached);
            assert_eq!(ctx.memory().used(), 0);
        }
        let held = ctx.reserve_memory(1).unwrap();
        let failed = store::execute_cached(&ctx, &s, Some(&mut db)).unwrap();
        assert_eq!(failed.error.unwrap().code(), "MEM_EXCEEDED");
        assert!(failed.x2c.is_none());
        drop(held);
        drop(ctx);
        assert_eq!(root.memory().used(), 0);
        let short = Ctx::new().with_memory_limit(bytes - 1);
        assert_eq!(
            super::execute(&short, &s).unwrap().error.unwrap().code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(short.memory().used(), 0);
    }
}

#[test]
fn harmonic_payload_requires_full_replay_even_for_plausible_tampering() {
    for family in ["X2C-RHF", "X2C-RKS"] {
        let s = job(family, true, false);
        let ctx = Ctx::new();
        let key = CacheKey::of(&s).unwrap();
        let mut db = SqliteStore::in_memory().unwrap();
        let clean = store::execute_cached(&ctx, &s, Some(&mut db)).unwrap();
        assert_eq!(clean.status, Status::Warn, "{:?}", clean.error);
        for (path, value) in [
            (
                "/x2c/frequencies/harmonic/hessian_hartree_per_bohr2/0/0",
                json!(0.5),
            ),
            ("/x2c/frequencies/harmonic/wavenumbers/0", json!(999.)),
            (
                "/x2c/frequencies/harmonic/normal_modes/masses_u/0",
                json!(9.),
            ),
            (
                "/x2c/frequencies/harmonic/gradient_hartree_per_bohr/0/0",
                json!(0.3),
            ),
            ("/x2c/frequencies/harmonic/scf_evaluations", json!(2)),
            ("/x2c/frequencies/metric_residual", json!(0.5)),
            ("/x2c/plan/frequencies/native_required_bytes", json!(1)),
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
            assert_eq!(db.lookup(&key).unwrap().unwrap().x2c, bad.x2c);
            let fresh = store::execute_cached(&ctx, &s, Some(&mut db)).unwrap();
            assert!(!fresh.run.cached);
            assert_eq!(fresh.x2c, clean.x2c);
            assert_eq!(ctx.memory().used(), 0);
        }
    }
}

#[test]
fn early_late_and_publication_cancellation_never_publish_partial_frequencies() {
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
    for family in ["X2C-RHF", "X2C-RKS"] {
        for (name, leave) in [
            ("x2c/frequencies", false),
            ("x2c/frequencies", true),
            ("x2c/frequencies-publish", false),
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
            let r = store::execute_cached(&ctx, &job(family, true, false), Some(&mut db)).unwrap();
            assert!(watch.fired.load(Ordering::SeqCst));
            assert_eq!(r.error.unwrap().code(), "CANCELLED");
            assert!(r.x2c.is_none() && r.freq_analytic.is_none() && r.gradient.is_none());
            assert_eq!(db.len().unwrap(), 0);
            assert_eq!(ctx.memory().used(), 0);
        }
    }
}

#[test]
fn public_harmonic_results_are_worker_bitwise_and_failed_scf_has_no_fallback() {
    for family in FAMILIES {
        let s = job(family, true, false);
        let mut previous = None;
        for workers in [1, 2, 8] {
            let got = rayon::ThreadPoolBuilder::new()
                .num_threads(workers)
                .build()
                .unwrap()
                .install(|| success(&Ctx::new(), &s));
            let fields = (got.energy, serde_json::to_string(&got.x2c).unwrap());
            if let Some(p) = &previous {
                assert_eq!(p, &fields);
            } else {
                previous = Some(fields);
            }
        }
        let mut bad = s;
        bad.engine.max_iterations = Some(1);
        let ctx = Ctx::new();
        let r = super::execute(&ctx, &bad).unwrap();
        assert_eq!(r.status, Status::Fail);
        assert!(r.error.is_some() && r.x2c.is_none());
        assert_eq!(ctx.memory().used(), 0);
    }
}
