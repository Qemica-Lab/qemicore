//! Complete admission, staged cancellation and authenticated cache evidence.
use super::{Ctx, checked, execute, plan_with_ctx, request};
use qemicore_workflow::store::{self, CacheKey, ResultStore, SqliteStore, Verification};
use serde_json::json;

#[test]
fn complete_preparation_admission_includes_parent_ownership_and_warm_replay() {
    for family in ["ECP-RHF", "ECP-RKS"] {
        for angles in [false, true] {
            let spec = request(family, "natural", angles);
            let bytes = plan_with_ctx(&Ctx::new(), &spec)
                .unwrap()
                .memory
                .required_bytes;
            let parent = Ctx::new().with_memory_limit(bytes);
            let ctx = parent.reserve_memory(bytes).unwrap();
            let mut db = SqliteStore::in_memory().unwrap();
            for cached in [false, true] {
                let result = store::execute_cached(&ctx, &spec, Some(&mut db)).unwrap();
                checked(&result, angles);
                assert_eq!(result.run.cached, cached);
                assert_eq!(ctx.memory().used(), 0);
            }
            let held = ctx.reserve_memory(1).unwrap();
            let failed = store::execute_cached(&ctx, &spec, Some(&mut db)).unwrap();
            assert_eq!(failed.error.unwrap().code(), "MEM_EXCEEDED");
            assert!(failed.resource.is_none() && failed.ecp.is_none());
            drop(held);
            drop(ctx);
            assert_eq!(parent.memory().used(), 0);
            let short = Ctx::new().with_memory_limit(bytes - 1);
            assert_eq!(
                execute(&short, &spec).unwrap().error.unwrap().code(),
                "MEM_EXCEEDED"
            );
            assert_eq!(short.memory().used(), 0);
        }
    }
}

#[test]
fn preparation_cost_and_enclosure_stage_edges_cancel_without_partial_publication() {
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
            let edge = if self.leave {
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
    for family in ["ECP-RHF", "ECP-RKS"] {
        for name in [
            "ecp/resource/uniform-cost",
            "ecp/resource/uniform-enclosure",
        ] {
            for leave in [false, true] {
                let root = Ctx::new();
                let watch = Arc::new(Watch {
                    root: root.clone(),
                    name,
                    leave,
                    fired: AtomicBool::new(false),
                });
                let ctx = root.with_progress(watch.clone());
                let failed = execute(&ctx, &request(family, "natural", true)).unwrap();
                assert!(watch.fired.load(Ordering::SeqCst));
                assert_eq!(failed.error.unwrap().code(), "CANCELLED");
                assert!(failed.ecp.is_none() && failed.resource.is_none());
                assert_eq!(ctx.memory().used(), 0);
            }
        }
    }
}

#[test]
fn preparation_source_controls_costs_and_bounds_are_replayed_and_audited() {
    for family in ["ECP-RHF", "ECP-RKS"] {
        let ctx = Ctx::new();
        let spec = request(family, "window", true);
        let key = CacheKey::of(&spec).unwrap();
        let mut db = SqliteStore::in_memory().unwrap();
        let clean = store::execute_cached(&ctx, &spec, Some(&mut db)).unwrap();
        checked(&clean, true);
        for (path, value) in [
            (
                "/resource/encodings/0/uniform_preparation/enclosure",
                json!(null),
            ),
            (
                "/resource/encodings/1/uniform_preparation/enclosure/base_method",
                json!("unbound"),
            ),
            (
                "/resource/encodings/1/uniform_preparation/enclosure/combined_minus_ha",
                json!(99.),
            ),
            (
                "/resource/encodings/0/uniform_preparation/enclosure/denominator",
                json!("1"),
            ),
            (
                "/resource/encodings/0/uniform_preparation/enclosure/root/numerator",
                json!("1"),
            ),
            (
                "/resource/encodings/1/uniform_preparation/enclosure/branches/0/count",
                json!("1"),
            ),
            (
                "/resource/encodings/1/uniform_preparation/enclosure/branches/0/preparation/failure",
                json!([0., 1.]),
            ),
            (
                "/resource/encodings/0/uniform_preparation/root_bits",
                json!(3),
            ),
            (
                "/resource/encodings/1/uniform_preparation/bound",
                json!(99.),
            ),
            ("/resource/encodings/0/toffolis", json!(1)),
            ("/ecp/plan/resource/uniform_preparation/root_bits", json!(3)),
            (
                "/ecp/resource/active_factor_residual/combined_plus_ha",
                json!(99.),
            ),
        ] {
            let mut document = serde_json::to_value(&clean).unwrap();
            *document.pointer_mut(path).unwrap() = value;
            let bad = serde_json::from_value(document).unwrap();
            db.record(&key, &bad, None).unwrap();
            let audit =
                store::execute_cached_verified(&ctx, &spec, &mut db, Verification::default())
                    .unwrap();
            assert_eq!(
                audit.cache_audit.unwrap().outcome,
                qemicore_common::schema::cache::AuditOutcome::Mismatch
            );
            assert_eq!(db.lookup(&key).unwrap().unwrap().resource, bad.resource);
            let fresh = store::execute_cached(&ctx, &spec, Some(&mut db)).unwrap();
            checked(&fresh, true);
            assert!(!fresh.run.cached);
            assert_eq!(fresh.resource, clean.resource);
            assert_eq!(fresh.ecp, clean.ecp);
            assert_eq!(ctx.memory().used(), 0);
        }
    }
}
