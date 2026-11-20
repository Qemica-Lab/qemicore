//! Complete history admission and full paired source/cache replay.
use super::{Ctx, checked, execute, info, plan_with_ctx, request};
use qemicore_workflow::store::{self, CacheKey, ResultStore, SqliteStore, Verification};
use serde_json::json;

#[test]
fn exact_short_parent_and_cached_search_admission_release_all_storage() {
    for family in ["ECP-RHF", "ECP-RKS"] {
        for uniform in [false, true] {
            let spec = request(family, "natural", uniform, 1000.);
            let bytes = plan_with_ctx(&Ctx::new(), &spec)
                .unwrap()
                .memory
                .required_bytes;
            let parent = Ctx::new().with_memory_limit(bytes);
            let ctx = parent.reserve_memory(bytes).unwrap();
            let mut db = SqliteStore::in_memory().unwrap();
            for cached in [false, true] {
                let r = store::execute_cached(&ctx, &spec, Some(&mut db)).unwrap();
                checked(&r);
                assert_eq!(r.run.cached, cached);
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
fn source_search_candidate_selection_and_binding_cancel_before_publication() {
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
            let edge = if self.name == "ecp/resource/df-allocation" {
                if self.leave {
                    matches!(p.detail, Detail::Leave { .. })
                } else {
                    matches!(p.detail, Detail::Enter)
                }
            } else {
                true
            };
            if p.stage.ends_with(self.name) && edge {
                self.fired.store(true, Ordering::SeqCst);
                self.root.cancel_token().cancel();
            }
        }
    }
    for family in ["ECP-RHF", "ECP-RKS"] {
        for (name, leave) in [
            ("ecp/resource/df-allocation", false),
            ("ecp/resource/df-allocation", true),
            ("df_enclosed_allocation_candidate", false),
            ("df_enclosed_job_selected", false),
            ("df_enclosed_job_binding", false),
            ("df_enclosed_job_binding_publish", false),
        ] {
            let root = Ctx::new();
            let watch = Arc::new(Watch {
                root: root.clone(),
                name,
                leave,
                fired: AtomicBool::new(false),
            });
            let ctx = root.with_progress(watch.clone());
            let r = execute(&ctx, &request(family, "window", true, 1000.)).unwrap();
            assert!(watch.fired.load(Ordering::SeqCst), "{name}");
            assert_eq!(r.error.unwrap().code(), "CANCELLED");
            assert!(r.ecp.is_none() && r.resource.is_none());
            assert_eq!(ctx.memory().used(), 0);
        }
    }
}

#[test]
fn source_prior_candidate_and_live_selected_mutations_require_native_replay() {
    for family in ["ECP-RHF", "ECP-RKS"] {
        let ctx = Ctx::new();
        let spec = request(family, "window", true, 1000.);
        let key = CacheKey::of(&spec).unwrap();
        let mut db = SqliteStore::in_memory().unwrap();
        let clean = store::execute_cached(&ctx, &spec, Some(&mut db)).unwrap();
        checked(&clean);
        for (path, value) in [
            ("/resource/df_enclosed_allocation/selected", json!(null)),
            (
                "/resource/df_enclosed_allocation/prior_correction_ha",
                json!([0., 0.]),
            ),
            (
                "/resource/df_enclosed_allocation/candidates/0/operator/operator_norm_upper_ha",
                json!(99.),
            ),
            (
                "/resource/df_enclosed_allocation/candidates/0/qpe_precision_ha",
                json!(99.),
            ),
            (
                "/resource/df_enclosed_allocation/candidates/0/outcome",
                json!("allowance_exhausted"),
            ),
            (
                "/resource/df_enclosed_allocation/candidates/0/preparation/root/numerator",
                json!("1"),
            ),
            (
                "/resource/df_enclosed_allocation/candidates/0/counts/toffolis",
                json!(1),
            ),
            ("/resource/encodings/1/df_operator_bound/factors", json!(1)),
            (
                "/resource/encodings/1/uniform_preparation/enclosure/combined_minus_ha",
                json!(99.),
            ),
            ("/resource/encodings/1/toffolis", json!(1)),
            ("/ecp/plan/resource/df_allocation/max_bits", json!(64)),
            (
                "/ecp/resource/active_factor_residual/combined_plus_ha",
                json!(99.),
            ),
        ] {
            let mut doc = serde_json::to_value(&clean).unwrap();
            *doc.pointer_mut(path).unwrap() = value;
            let bad = serde_json::from_value(doc).unwrap();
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
            checked(&fresh);
            assert!(!fresh.run.cached);
            assert_eq!(fresh.resource, clean.resource);
            assert_eq!(fresh.ecp, clean.ecp);
            assert_eq!(ctx.memory().used(), 0);
        }
    }
}

#[test]
fn complete_large_df_history_exceeds_old_cache_limit_and_reuses_without_clipping() {
    let mut spec = request("ECP-RHF", "window", true, 1e-12);
    spec.task.active_space.as_mut().unwrap().orbitals = 2;
    let s = spec
        .task
        .encoding
        .as_mut()
        .unwrap()
        .df_allocation
        .as_mut()
        .unwrap();
    s.thresholds_ha = vec![qemicore_common::units::Energy::hartree(0.)];
    s.min_bits = Some(1);
    s.max_bits = Some(64);
    s.min_rotation_bits = Some(8);
    s.max_rotation_bits = Some(8);
    s.uniform_preparation = Some(qemicore_common::schema::uniform_preparation::Window {
        min_root_bits: 3,
        max_root_bits: 20,
        min_conditional_bits: 3,
        max_conditional_bits: 8,
    });
    let bytes = plan_with_ctx(&Ctx::new(), &spec)
        .unwrap()
        .memory
        .required_bytes;
    let ctx = Ctx::new().with_memory_limit(bytes);
    let mut db = SqliteStore::in_memory().unwrap();
    let first = store::execute_cached(&ctx, &spec, Some(&mut db)).unwrap();
    checked(&first);
    assert_eq!(info(&first).candidates.len(), 64 * 18 * 6);
    assert!(serde_json::to_vec(&first).unwrap().len() > 4 << 20);
    let warm = store::execute_cached(&ctx, &spec, Some(&mut db)).unwrap();
    assert!(warm.run.cached);
    assert_eq!(first.resource, warm.resource);
    assert_eq!(first.ecp, warm.ecp);
    assert_eq!(ctx.memory().used(), 0);
}
