//! Complete allocation admission, cancellation and scientific cache replay.
use super::{Ctx, checked, execute, info, plan_with_ctx, request};
use qemicore_workflow::store::{self, CacheKey, ResultStore, SqliteStore, Verification};
use serde_json::json;

#[test]
fn paired_thc_allocation_exact_short_parent_and_warm_memory_release() {
    for ranks in [false, true] {
        let s = request("ECP-RHF", "window", 4, ranks, 1000.);
        let bytes = plan_with_ctx(&Ctx::new(), &s)
            .unwrap()
            .memory
            .required_bytes;
        let parent = Ctx::new().with_memory_limit(bytes);
        let ctx = parent.reserve_memory(bytes).unwrap();
        let mut db = SqliteStore::in_memory().unwrap();
        for cached in [false, true] {
            let r = store::execute_cached(&ctx, &s, Some(&mut db)).unwrap();
            checked(&r);
            assert_eq!(r.run.cached, cached);
            assert_eq!(ctx.memory().used(), 0);
        }
        let held = ctx.reserve_memory(1).unwrap();
        let failed = store::execute_cached(&ctx, &s, Some(&mut db)).unwrap();
        assert_eq!(failed.error.unwrap().code(), "MEM_EXCEEDED");
        assert!(failed.resource.is_none() && failed.ecp.is_none());
        drop(held);
        drop(ctx);
        assert_eq!(parent.memory().used(), 0);
        let short = Ctx::new().with_memory_limit(bytes - 1);
        assert_eq!(
            execute(&short, &s).unwrap().error.unwrap().code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(short.memory().used(), 0);
    }
}

#[test]
fn paired_thc_allocation_every_history_and_live_binding_requires_replay() {
    for family in ["ECP-RHF", "ECP-RKS"] {
        let ctx = Ctx::new();
        let s = request(family, "window", 4, true, 1000.);
        let key = CacheKey::of(&s).unwrap();
        let mut db = SqliteStore::in_memory().unwrap();
        let clean = store::execute_cached(&ctx, &s, Some(&mut db)).unwrap();
        checked(&clean);
        let index = clean
            .resource
            .as_ref()
            .unwrap()
            .encodings
            .iter()
            .position(|r| r.encoding == "tensor-hypercontraction")
            .unwrap();
        let p = format!("/resource/encodings/{index}");
        for (path, value) in [
            (format!("{p}/thc_allocation/history/selected"), json!(null)),
            (
                format!("{p}/thc_allocation/history/prior_correction_ha"),
                json!([0., 0.]),
            ),
            (
                format!("{p}/thc_allocation/history/ranks/0/fit/accepted_steps"),
                json!(999),
            ),
            (
                format!("{p}/thc_allocation/history/ranks/0/candidates/0/non_qpe_bound"),
                json!(99.),
            ),
            (
                format!("{p}/thc_allocation/history/ranks/0/candidates/0/register/numerator"),
                json!("1"),
            ),
            (
                format!("{p}/thc_allocation/history/ranks/0/candidates/0/qpe_precision"),
                json!(1.),
            ),
            (
                format!("{p}/thc_operator_bound/combined_minus_ha"),
                json!(99.),
            ),
            (
                format!("{p}/thc_preparation/enclosure/combined_plus_ha"),
                json!(99.),
            ),
            (format!("{p}/toffolis"), json!(1)),
            (
                "/ecp/plan/resource/thc_allocation/coefficient_bits".into(),
                json!([64, 64]),
            ),
            (
                "/ecp/resource/active_factor_residual/combined_plus_ha".into(),
                json!(99.),
            ),
        ] {
            let mut doc = serde_json::to_value(&clean).unwrap();
            *doc.pointer_mut(&path)
                .unwrap_or_else(|| panic!("missing {path}")) = value;
            let bad = serde_json::from_value(doc).unwrap();
            db.record(&key, &bad, None).unwrap();
            let audit =
                store::execute_cached_verified(&ctx, &s, &mut db, Verification::default()).unwrap();
            assert_eq!(
                audit.cache_audit.unwrap().outcome,
                qemicore_common::schema::cache::AuditOutcome::Mismatch
            );
            assert_eq!(db.lookup(&key).unwrap().unwrap().resource, bad.resource);
            let fresh = store::execute_cached(&ctx, &s, Some(&mut db)).unwrap();
            assert!(!fresh.run.cached);
            assert_eq!(fresh.resource, clean.resource);
            assert_eq!(fresh.ecp, clean.ecp);
            assert_eq!(ctx.memory().used(), 0);
        }
    }
}

#[test]
fn paired_thc_allocation_entry_candidate_binding_exit_cancel_atomically() {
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
            let edge = self.name != "ecp/resource/thc-allocation"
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
        ("ecp/resource/thc-allocation", false),
        ("ecp/resource/thc-allocation", true),
        ("thc_enclosed_allocation_binding", false),
        ("thc_enclosed_allocation_binding_publish", false),
        ("thc_preparation_enclosure_binding", false),
        ("thc_enclosed_family_fit", false),
        ("thc_enclosed_allocation_candidate", false),
    ] {
        let root = Ctx::new();
        let watch = Arc::new(Watch {
            root: root.clone(),
            name,
            leave,
            fired: AtomicBool::new(false),
        });
        let ctx = root.with_progress(watch.clone());
        let r = execute(&ctx, &request("ECP-RHF", "window", 4, true, 1000.)).unwrap();
        assert!(watch.fired.load(Ordering::SeqCst), "{name}");
        assert_eq!(r.error.unwrap().code(), "CANCELLED");
        assert!(r.ecp.is_none() && r.resource.is_none());
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn paired_thc_allocation_maximum_frame_and_large_history_are_not_clipped() {
    let mut s = request("ECP-RHF", "window", 36, false, 1000.);
    s.task.active_space.as_mut().unwrap().orbitals = 8;
    let e = s.task.encoding.as_mut().unwrap();
    e.thc.as_mut().unwrap().max_iterations = Some(0);
    let a = e.thc_allocation.as_mut().unwrap();
    a.coefficient_bits = [8, 8];
    a.rotation_bits = [8, 8];
    a.preparation_bits = [8, 8];
    let bytes = plan_with_ctx(&Ctx::new(), &s)
        .unwrap()
        .memory
        .required_bytes;
    let ctx = Ctx::new().with_memory_limit(bytes);
    let r = execute(&ctx, &s).unwrap();
    checked(&r);
    assert_eq!(info(&r).orbitals, 8);
    assert_eq!(info(&r).ranks[0].rank, 36);
    assert_eq!(ctx.memory().used(), 0);
    let mut s = request("ECP-RHF", "window", 2, true, 1e-12);
    s.task.active_space.as_mut().unwrap().orbitals = 2;
    let a = s
        .task
        .encoding
        .as_mut()
        .unwrap()
        .thc_allocation
        .as_mut()
        .unwrap();
    a.coefficient_bits = [1, 64];
    a.rotation_bits = [3, 14];
    a.preparation_bits = [3, 8];
    let bytes = plan_with_ctx(&Ctx::new(), &s)
        .unwrap()
        .memory
        .required_bytes;
    let ctx = Ctx::new().with_memory_limit(bytes);
    let mut db = SqliteStore::in_memory().unwrap();
    let r = store::execute_cached(&ctx, &s, Some(&mut db)).unwrap();
    checked(&r);
    assert_eq!(
        info(&r)
            .ranks
            .iter()
            .map(|r| r.candidates.len())
            .sum::<usize>(),
        9216
    );
    let bytes = serde_json::to_vec(&r).unwrap().len();
    assert!(bytes > 4 << 20, "history is {bytes} bytes");
    let warm = store::execute_cached(&ctx, &s, Some(&mut db)).unwrap();
    assert!(warm.run.cached);
    assert_eq!(r.resource, warm.resource);
    assert_eq!(ctx.memory().used(), 0);
}
