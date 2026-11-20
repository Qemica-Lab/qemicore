//! Admission, cancellation and mandatory scientific replay for paired THC.
use super::{Ctx, canonical_spec, checked, execute, plan_with_ctx, request};
use qemicore_workflow::store::{self, CacheKey, ResultStore, SqliteStore, Verification};
use serde_json::json;

#[test]
fn paired_thc_invalid_controls_fail_without_relaxing_the_domain() {
    for controls in [
        json!({"thc_rotation_precision":true}),
        json!({"thc_preparation_bits":8}),
        json!({"thc":{"rank":1}}),
        json!({"thc":{"rank":37}}),
        json!({"thc":{"rank":4},"thc_preparation_bits":2}),
        json!({"thc":{"rank":4},"thc_preparation_bits":65}),
        json!({"thc":{"rank":4},"thc_preparation_bits":8,"thc_rotation_precision":false}),
        json!({"thc":{"rank":4},"thc_allocation":{"algorithm_target_ha":1.,
            "coefficient_bits":[8,8],"rotation_bits":[8,8],"preparation_bits":[8,8],"rank_window":[2,37]}}),
    ] {
        let mut s = request("ECP-RHF", "window", 4, 0);
        s.task.encoding = Some(serde_json::from_value(controls).unwrap());
        assert!(canonical_spec(&s).is_err());
    }
    let mut s = request("ECP-RHF", "window", 4, 0);
    s.task.active_space.as_mut().unwrap().orbitals = 2;
    assert!(plan_with_ctx(&Ctx::new(), &s).is_err());
    s.task.active_space = None;
    assert!(canonical_spec(&s).is_err());
}

#[test]
fn paired_thc_exact_short_parent_and_warm_admission_release_storage() {
    for mode in 0..3 {
        let s = request("ECP-RHF", "window", 4, mode);
        let bytes = plan_with_ctx(&Ctx::new(), &s)
            .unwrap()
            .memory
            .required_bytes;
        let parent = Ctx::new().with_memory_limit(bytes);
        let ctx = parent.reserve_memory(bytes).unwrap();
        let mut db = SqliteStore::in_memory().unwrap();
        for cached in [false, true] {
            let r = store::execute_cached(&ctx, &s, Some(&mut db)).unwrap();
            checked(&r, mode);
            assert_eq!(r.run.cached, cached);
            assert_eq!(ctx.memory().used(), 0);
        }
        let held = ctx.reserve_memory(1).unwrap();
        let failed = store::execute_cached(&ctx, &s, Some(&mut db)).unwrap();
        assert_eq!(failed.error.unwrap().code(), "MEM_EXCEEDED");
        assert!(failed.ecp.is_none() && failed.resource.is_none());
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
fn paired_thc_source_fit_controls_and_cost_mutations_require_native_replay() {
    for family in ["ECP-RHF", "ECP-RKS"] {
        let ctx = Ctx::new();
        let s = request(family, "window", 4, 2);
        let key = CacheKey::of(&s).unwrap();
        let mut db = SqliteStore::in_memory().unwrap();
        let clean = store::execute_cached(&ctx, &s, Some(&mut db)).unwrap();
        checked(&clean, 2);
        let index = clean
            .resource
            .as_ref()
            .unwrap()
            .encodings
            .iter()
            .position(|e| e.encoding == "tensor-hypercontraction")
            .unwrap();
        let prefix = format!("/resource/encodings/{index}");
        for (path, value) in [
            (
                format!("{prefix}/thc_operator_bound/combined_minus_ha"),
                json!(99.),
            ),
            (format!("{prefix}/thc_operator_bound/factors"), json!(99)),
            (format!("{prefix}/thc_fit/accepted_steps"), json!(999)),
            (
                format!("{prefix}/thc_coefficient_precision/witness_hash"),
                json!("forged"),
            ),
            (
                format!("{prefix}/thc_rotation_precision/witness_hash"),
                json!("forged"),
            ),
            (
                format!("{prefix}/thc_preparation/enclosure/combined_plus_ha"),
                json!(99.),
            ),
            (
                format!("{prefix}/thc_preparation/register/numerator"),
                json!("1"),
            ),
            (format!("{prefix}/toffolis"), json!(1)),
            ("/ecp/plan/resource/thc/max_iterations".into(), json!(999)),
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
fn paired_thc_stages_cancel_before_publication() {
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
            let edge = self.name != "ecp/resource/thc"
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
        ("ecp/resource/thc", false),
        ("ecp/resource/thc", true),
        ("thc_enclosure_binding", false),
        ("thc_enclosure_binding_publish", false),
        ("thc_preparation_enclosure_binding", false),
        ("thc_preparation_enclosure_binding_publish", false),
    ] {
        let root = Ctx::new();
        let watch = Arc::new(Watch {
            root: root.clone(),
            name,
            leave,
            fired: AtomicBool::new(false),
        });
        let ctx = root.with_progress(watch.clone());
        let r = execute(&ctx, &request("ECP-RHF", "window", 4, 2)).unwrap();
        assert!(watch.fired.load(Ordering::SeqCst), "{name}");
        assert_eq!(r.error.unwrap().code(), "CANCELLED");
        assert!(r.ecp.is_none() && r.resource.is_none());
        assert_eq!(ctx.memory().used(), 0);
    }
}
