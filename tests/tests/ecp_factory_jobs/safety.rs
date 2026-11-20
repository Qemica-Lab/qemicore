//! Complete admission, native-before-lookup replay and atomic cancellation.
use super::{Ctx, JobSpec, canonical_spec, execute, job, plan_with_ctx, replay, request};
use qemicore_workflow::store::{self, CacheKey, ResultStore, SqliteStore, Verification};
use serde_json::json;

#[test]
fn paired_factory_exact_short_parent_and_warm_memory() {
    for enclosed in [false, true] {
        let s = request(job("ECP-RHF", enclosed), 7, "qubits");
        let bytes = plan_with_ctx(&Ctx::new(), &s)
            .unwrap()
            .memory
            .required_bytes;
        let root = Ctx::new().with_memory_limit(bytes);
        let ctx = root.reserve_memory(bytes).unwrap();
        let mut db = SqliteStore::in_memory().unwrap();
        for cached in [false, true] {
            let r = store::execute_cached(&ctx, &s, Some(&mut db)).unwrap();
            assert_eq!(r.status, super::Status::Warn, "{:?}", r.error);
            assert_eq!(r.run.cached, cached);
            replay::check(&s, &r);
            assert_eq!(ctx.memory().used(), 0);
        }
        let held = ctx.reserve_memory(1).unwrap();
        let failed = store::execute_cached(&ctx, &s, Some(&mut db)).unwrap();
        assert_eq!(failed.error.unwrap().code(), "MEM_EXCEEDED");
        assert!(failed.resource.is_none() && failed.ecp.is_none());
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
fn paired_factory_all_histories_profiles_and_workload_bindings_require_replay() {
    for family in ["ECP-RHF", "ECP-RKS"] {
        let s = request(job(family, true), 7, "qubits");
        let ctx = Ctx::new();
        let mut db = SqliteStore::in_memory().unwrap();
        let key = CacheKey::of(&s).unwrap();
        let clean = store::execute_cached(&ctx, &s, Some(&mut db)).unwrap();
        replay::check(&s, &clean);
        for (path, value) in [
            (
                "/resource/encodings/0/factory_optimization/selected",
                json!(null),
            ),
            (
                "/resource/encodings/0/factory_optimization/frontier",
                json!([]),
            ),
            (
                "/resource/encodings/1/factory_optimization/controls/toffolis",
                json!(1),
            ),
            (
                "/resource/encodings/0/factory_optimization/candidates/0/distance",
                json!(255),
            ),
            (
                "/resource/encodings/0/heterogeneous_optimization/selected",
                json!(null),
            ),
            (
                "/resource/encodings/1/heterogeneous_optimization/frontier",
                json!([]),
            ),
            (
                "/resource/encodings/0/heterogeneous_optimization/controls/logical_qubits",
                json!(1),
            ),
            (
                "/resource/encodings/2/heterogeneous_optimization/candidates/0/data_distance",
                json!(255),
            ),
            (
                "/resource/encodings/0/parallel_factory/controls/factories",
                json!(4),
            ),
            (
                "/ecp/plan/resource/factory_optimization/model/error_rate",
                json!(0.01),
            ),
            (
                "/ecp/plan/resource/heterogeneous_optimization/data_distances",
                json!([3, 9]),
            ),
        ] {
            let mut doc = serde_json::to_value(&clean).unwrap();
            *doc.pointer_mut(path)
                .unwrap_or_else(|| panic!("missing {path}")) = value;
            let bad = serde_json::from_value(doc).unwrap();
            db.record(&key, &bad, None).unwrap();
            let audited =
                store::execute_cached_verified(&ctx, &s, &mut db, Verification::default()).unwrap();
            assert_eq!(
                audited.cache_audit.unwrap().outcome,
                qemicore_common::schema::cache::AuditOutcome::Mismatch
            );
            let retained = db.lookup(&key).unwrap().unwrap();
            assert_eq!(retained.resource, bad.resource);
            assert_eq!(retained.ecp, bad.ecp);
            let fresh = store::execute_cached(&ctx, &s, Some(&mut db)).unwrap();
            assert!(!fresh.run.cached);
            assert_eq!(fresh.resource, clean.resource);
            assert_eq!(fresh.ecp, clean.ecp);
            assert_eq!(ctx.memory().used(), 0);
        }
    }
}

#[test]
fn paired_factory_each_publication_stage_cancels_without_cache_or_partial_science() {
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
            let edge = self.name != "ecp/resource/factories"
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
        ("ecp/resource/factories", false),
        ("ecp/resource/factories", true),
        ("factory-record-copy", false),
        ("factory-record-publish", false),
        ("heterogeneous-record-copy", false),
        ("heterogeneous-record-publish", false),
        ("ecp/resource/factories-publish", false),
    ] {
        let root = Ctx::new();
        let watch = Arc::new(Watch {
            root: root.clone(),
            name,
            leave,
            fired: AtomicBool::new(false),
        });
        let ctx = root.with_progress(watch.clone());
        let s = request(job("ECP-RHF", true), 7, "qubits");
        let mut db = SqliteStore::in_memory().unwrap();
        let r = store::execute_cached(&ctx, &s, Some(&mut db)).unwrap();
        assert!(watch.fired.load(Ordering::SeqCst), "{name}/{leave}");
        assert_eq!(r.error.unwrap().code(), "CANCELLED");
        assert!(r.ecp.is_none() && r.resource.is_none());
        assert!(db.lookup(&CacheKey::of(&s).unwrap()).unwrap().is_none());
        assert_eq!(ctx.memory().used(), 0);
    }
}

fn large() -> JobSpec {
    let mut s = request(job("ECP-RHF", false), 2, "qubits");
    let a = s
        .task
        .encoding
        .as_mut()
        .unwrap()
        .factory_optimization
        .as_mut()
        .unwrap();
    a.factories = [1, 4];
    a.levels = [1, 8];
    a.distances = [3, 255];
    s
}
#[test]
fn paired_factory_complete_maximum_common_family_above_four_mib_is_reused() {
    let s = large();
    let bytes = plan_with_ctx(&Ctx::new(), &s)
        .unwrap()
        .memory
        .required_bytes;
    let ctx = Ctx::new().with_memory_limit(bytes);
    let mut db = SqliteStore::in_memory().unwrap();
    let r = store::execute_cached(&ctx, &s, Some(&mut db)).unwrap();
    assert_eq!(r.status, super::Status::Warn, "{:?}", r.error);
    for row in &r.resource.as_ref().unwrap().encodings {
        assert_eq!(
            row.factory_optimization.as_ref().unwrap().candidates.len(),
            4064
        );
    }
    let size = serde_json::to_vec(&r).unwrap().len();
    assert!(size > 4 << 20, "only {size} bytes");
    let warm = store::execute_cached(&ctx, &s, Some(&mut db)).unwrap();
    assert!(warm.run.cached);
    assert_eq!(warm.resource, r.resource);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn paired_factory_combined_payload_and_complete_heterogeneous_count_are_admitted_early() {
    let s = request(large(), 4, "qubits");
    // Each physical history fits alone; summing both with the paired base does not.
    assert!(canonical_spec(&large()).is_ok());
    assert!(canonical_spec(&request(job("ECP-RHF", false), 4, "qubits")).is_ok());
    let error = canonical_spec(&s).unwrap_err();
    assert!(error.to_string().contains("64 MiB"), "{error}");
    assert!(plan_with_ctx(&Ctx::new(), &s).is_err());
    let mut s = request(job("ECP-RHF", true), 4, "qubits");
    s.task
        .encoding
        .as_mut()
        .unwrap()
        .heterogeneous_optimization
        .as_mut()
        .unwrap()
        .max_candidates = 1;
    assert!(canonical_spec(&s).is_err());
}
