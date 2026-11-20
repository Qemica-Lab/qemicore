//! Admission, atomic publication and mandatory full joint-history cache replay.
use super::{Ctx, check, execute, plan_with_ctx, request};
use qemicore_workflow::store::{self, CacheKey, ResultStore, SqliteStore, Verification};
use serde_json::json;

#[test]
fn paired_joint_exact_short_parent_and_warm_memory_release() {
    let s = request("ECP-RHF", "window", 2, 7, true, 1000.);
    let bytes = plan_with_ctx(&Ctx::new(), &s)
        .unwrap()
        .memory
        .required_bytes;
    let parent = Ctx::new().with_memory_limit(bytes);
    let ctx = parent.reserve_memory(bytes).unwrap();
    let mut db = SqliteStore::in_memory().unwrap();
    for cached in [false, true] {
        let r = store::execute_cached(&ctx, &s, Some(&mut db)).unwrap();
        check(&r, 7);
        assert_eq!(r.run.cached, cached);
        assert_eq!(ctx.memory().used(), 0);
    }
    let held = ctx.reserve_memory(1).unwrap();
    let r = store::execute_cached(&ctx, &s, Some(&mut db)).unwrap();
    assert_eq!(r.error.unwrap().code(), "MEM_EXCEEDED");
    assert!(r.resource.is_none() && r.ecp.is_none());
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

#[test]
fn paired_joint_decision_losing_histories_and_source_require_full_replay() {
    for family in ["ECP-RHF", "ECP-RKS"] {
        let ctx = Ctx::new();
        let s = request(family, "window", 2, 7, true, 1000.);
        let key = CacheKey::of(&s).unwrap();
        let mut db = SqliteStore::in_memory().unwrap();
        let clean = store::execute_cached(&ctx, &s, Some(&mut db)).unwrap();
        check(&clean, 7);
        let mut mutations = vec![
            ("/resource/joint_allocation/selected".into(), json!(null)),
            ("/resource/joint_allocation/target".into(), json!(1.)),
            (
                "/resource/joint_allocation/families/0/candidate".into(),
                json!(null),
            ),
            (
                "/resource/joint_allocation/families/1/unavailable".into(),
                json!(true),
            ),
            (
                "/resource/encodings/0/sf_enclosed_allocation/prior_correction_ha".into(),
                json!([0., 0.]),
            ),
            (
                "/resource/df_enclosed_allocation/candidates/0/non_qpe_bound_ha".into(),
                json!(99.),
            ),
            (
                "/ecp/resource/active_factor_residual/combined_plus_ha".into(),
                json!(99.),
            ),
            ("/ecp/plan/resource/joint_allocation".into(), json!(false)),
        ];
        let index = clean
            .resource
            .as_ref()
            .unwrap()
            .encodings
            .iter()
            .position(|r| r.encoding == "tensor-hypercontraction")
            .unwrap();
        mutations.push((format!("/resource/encodings/{index}/thc_allocation/history/ranks/0/candidates/0/non_qpe_bound"), json!(99.)));
        for (path, value) in mutations {
            let mut doc = serde_json::to_value(&clean).unwrap();
            // False `unavailable` is deliberately omitted from wire documents.
            let (parent, field) = path.rsplit_once('/').unwrap();
            doc.pointer_mut(parent)
                .unwrap_or_else(|| panic!("missing {parent}"))
                .as_object_mut()
                .unwrap()
                .insert(field.into(), value);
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
fn paired_joint_every_finalization_stage_cancels_without_partial_result() {
    use qemicore_common::ctx::{Progress, ProgressSink};
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    struct Watch {
        root: Ctx,
        name: &'static str,
        hits: AtomicUsize,
    }
    impl ProgressSink for Watch {
        fn emit(&self, p: &Progress) {
            if p.stage.ends_with(self.name) {
                self.hits.fetch_add(1, Ordering::SeqCst);
                self.root.cancel_token().cancel();
            }
        }
    }
    for name in [
        "joint-enclosed-validate",
        "joint-enclosed-bind",
        "joint-enclosed-families",
        "joint-allocation-workflow-publish",
    ] {
        let root = Ctx::new();
        let watch = Arc::new(Watch {
            root: root.clone(),
            name,
            hits: AtomicUsize::new(0),
        });
        let ctx = root.with_progress(watch.clone());
        let mut db = SqliteStore::in_memory().unwrap();
        let s = request("ECP-RHF", "window", 2, 7, true, 1000.);
        let r = store::execute_cached(&ctx, &s, Some(&mut db)).unwrap();
        assert_eq!(watch.hits.load(Ordering::SeqCst), 1, "{name}");
        assert_eq!(r.error.unwrap().code(), "CANCELLED");
        assert!(r.ecp.is_none() && r.resource.is_none());
        assert!(db.lookup(&CacheKey::of(&s).unwrap()).unwrap().is_none());
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn paired_joint_sums_family_payloads_before_scf() {
    let mut s = request("ECP-RHF", "window", 2, 7, true, 1000.);
    let e = s.task.encoding.as_mut().unwrap();
    let sf = e.sf_allocation.as_mut().unwrap();
    sf.max_rank = Some(8);
    sf.min_bits = Some(1);
    sf.max_bits = Some(64);
    let df = e.df_allocation.as_mut().unwrap();
    df.min_bits = Some(7);
    df.max_bits = Some(8);
    df.min_rotation_bits = Some(7);
    df.max_rotation_bits = Some(38);
    let thc = e.thc_allocation.as_mut().unwrap();
    thc.coefficient_bits = [1, 64];
    thc.rotation_bits = [3, 14];
    thc.preparation_bits = [3, 8];
    // Each family is admissible alone; their declared simultaneous sum is not.
    for bit in [1, 2, 4] {
        let mut alone = s.clone();
        let e = alone.task.encoding.as_mut().unwrap();
        if bit != 1 {
            e.sf_allocation = None;
        }
        if bit != 2 {
            e.df_allocation = None;
        }
        if bit != 4 {
            e.thc = None;
            e.thc_allocation = None;
        }
        assert!(super::canonical_spec(&alone).is_ok(), "family {bit}");
    }
    let err = super::canonical_spec(&s).unwrap_err();
    assert!(err.to_string().contains("64 MiB"), "{err}");
    assert!(plan_with_ctx(&Ctx::new(), &s).is_err());
}

#[test]
fn paired_joint_large_complete_history_is_reused_without_clipping() {
    let mut s = request("ECP-RHF", "window", 2, 4, true, 1e-12);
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
    check(&r, 4);
    let super::Report::Enclosed { history } =
        super::super::thc::row(&r).thc_allocation.as_ref().unwrap()
    else {
        panic!("enclosed required")
    };
    assert_eq!(
        history
            .ranks
            .iter()
            .map(|r| r.candidates.len())
            .sum::<usize>(),
        9216
    );
    assert!(serde_json::to_vec(&r).unwrap().len() > 4 << 20);
    let warm = store::execute_cached(&ctx, &s, Some(&mut db)).unwrap();
    assert!(warm.run.cached);
    assert_eq!(r.resource, warm.resource);
    assert_eq!(r.ecp, warm.ecp);
    assert_eq!(ctx.memory().used(), 0);
}
