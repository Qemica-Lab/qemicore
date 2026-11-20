use super::*;
use qemicore_common::{
    ctx::{Detail, Progress, ProgressSink},
    schema::cache::AuditOutcome,
};
use qemicore_workflow::store::{self, CacheKey, ResultStore, SqliteStore, Verification};
use std::sync::{
    Arc,
    atomic::{AtomicBool, AtomicUsize, Ordering},
};

#[test]
fn empty_atomic_spectra_require_no_ir_response_for_any_family() {
    for family in ["ECP-RHF", "ECP-UHF", "ECP-ROHF", "ECP-RKS", "ECP-UKS"] {
        let mut spec = job(family);
        spec.mol.geom = "Na 0 0 0".into();
        let closed = matches!(family, "ECP-RHF" | "ECP-RKS");
        spec.mol.charge = if closed { -1 } else { 0 };
        spec.mol.mult = if closed { 1 } else { 2 };
        let ctx = Ctx::new();
        let r = execute(&ctx, &spec).unwrap();
        passed(&r);
        let f = r.ecp.unwrap().frequencies.unwrap();
        assert_eq!(f.harmonic.infrared.unwrap().response_evaluations, 0);
        assert!(f.infrared.unwrap().modes.is_empty());
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn exact_short_live_parent_and_hot_cache_admission_with_positive_modes() {
    for family in ["ECP-RHF", "ECP-RKS"] {
        let spec = job(family);
        let bytes = plan_with_ctx(&Ctx::new(), &spec)
            .unwrap()
            .memory
            .required_bytes;
        let parent = Ctx::new().with_memory_limit(bytes);
        let ctx = parent.reserve_memory(bytes).unwrap();
        let mut db = SqliteStore::in_memory().unwrap();
        for cached in [false, true] {
            let r = store::execute_cached(&ctx, &spec, Some(&mut db)).unwrap();
            passed(&r);
            assert_eq!(r.run.cached, cached);
            assert_eq!(ctx.memory().used(), 0);
        }
        let held = ctx.reserve_memory(1).unwrap();
        let r = execute(&ctx, &spec).unwrap();
        assert_eq!(r.error.unwrap().code(), "MEM_EXCEEDED");
        assert!(r.ecp.is_none());
        drop(held);
        drop(ctx);
        assert_eq!(parent.memory().used(), 0);
        let ctx = Ctx::new().with_memory_limit(bytes - 1);
        let r = execute(&ctx, &spec).unwrap();
        assert_eq!(r.error.unwrap().code(), "MEM_EXCEEDED");
        assert!(r.ecp.is_none());
        assert_eq!(ctx.memory().used(), 0);
    }
}

struct Observe {
    ctx: Ctx,
    target: &'static str,
    leave: bool,
    fired: AtomicBool,
    scf: AtomicUsize,
}
impl ProgressSink for Observe {
    fn emit(&self, p: &Progress) {
        if matches!(p.detail, Detail::ScfIteration { .. }) {
            self.scf.fetch_add(1, Ordering::SeqCst);
        }
        let edge = if self.leave {
            matches!(p.detail, Detail::Leave { .. })
        } else {
            matches!(p.detail, Detail::Enter)
        };
        if !self.target.is_empty() && p.stage.ends_with(self.target) && edge {
            self.fired.store(true, Ordering::SeqCst);
            self.ctx.cancel_token().cancel();
        }
    }
}

#[test]
fn one_scf_and_ir_entry_exit_cancellation_publish_no_partial_results() {
    for family in ["ECP-RHF", "ECP-RKS"] {
        let spec = job(family);
        for (target, leave) in [
            ("", false),
            ("ecp-analytic-infrared", false),
            ("ecp-dipole-response/evaluate", false),
            ("ecp-dipole-response/evaluate", true),
            ("ecp-analytic-infrared", true),
        ] {
            let base = Ctx::new();
            let observe = Arc::new(Observe {
                ctx: base.clone(),
                target,
                leave,
                fired: AtomicBool::new(false),
                scf: AtomicUsize::new(0),
            });
            let ctx = base.with_progress(observe.clone());
            let r = execute(&ctx, &spec).unwrap();
            if target.is_empty() {
                passed(&r);
                assert_eq!(
                    observe.scf.load(Ordering::SeqCst),
                    r.diag.iterations as usize
                );
            } else {
                assert!(
                    observe.fired.load(Ordering::SeqCst),
                    "{family}/{target}/{leave}"
                );
                assert_eq!(r.error.unwrap().code(), "CANCELLED");
                assert!(r.ecp.is_none());
            }
            assert_eq!(ctx.memory().used(), 0);
        }
    }
}

#[test]
fn full_ir_cache_evidence_is_recomputed_and_audit_preserves_corruption() {
    for family in ["ECP-RHF", "ECP-RKS"] {
        let spec = job(family);
        let ctx = Ctx::new();
        let key = CacheKey::of(&spec).unwrap();
        let mut db = SqliteStore::in_memory().unwrap();
        let clean = store::execute_cached(&ctx, &spec, Some(&mut db)).unwrap();
        passed(&clean);
        let doc = serde_json::to_value(&clean).unwrap();
        for (path, value) in [
            (
                "/ecp/frequencies/harmonic/infrared/response_evaluations",
                json!(123),
            ),
            (
                "/ecp/frequencies/harmonic/infrared/intensities_km_mol/0",
                json!(123.),
            ),
            (
                "/ecp/frequencies/harmonic/infrared/modes/0/dipole_derivative_au/0",
                json!(1.),
            ),
            ("/ecp/frequencies/infrared/convention", json!("wrong/1")),
            (
                "/ecp/frequencies/infrared/modes/0/electron_count_derivative",
                json!(0.1),
            ),
            (
                "/ecp/frequencies/infrared/modes/0/moving_origin_derivative_au/0",
                json!(1.),
            ),
            (
                "/ecp/frequencies/infrared/modes/0/refinement/0/derivative/terms/0/change",
                json!(1.),
            ),
            ("/ecp/frequencies/infrared", serde_json::Value::Null),
        ] {
            let mut corrupt = doc.clone();
            *corrupt.pointer_mut(path).unwrap() = value;
            db.record(&key, &serde_json::from_value(corrupt).unwrap(), None)
                .unwrap();
            let fresh = store::execute_cached(&ctx, &spec, Some(&mut db)).unwrap();
            passed(&fresh);
            assert!(!fresh.run.cached, "{family}/{path}");
            assert_eq!(fresh.ecp, clean.ecp);
        }
        let mut corrupt = clean.clone();
        corrupt
            .ecp
            .as_mut()
            .unwrap()
            .frequencies
            .as_mut()
            .unwrap()
            .infrared
            .as_mut()
            .unwrap()
            .modes[0]
            .as_mut()
            .unwrap()
            .electron_count += 1.;
        db.record(&key, &corrupt, None).unwrap();
        let audit =
            store::execute_cached_verified(&ctx, &spec, &mut db, Verification::default()).unwrap();
        assert_eq!(audit.status, Status::Fail);
        assert_eq!(audit.cache_audit.unwrap().outcome, AuditOutcome::Mismatch);
        assert_eq!(db.lookup(&key).unwrap().unwrap().ecp, corrupt.ecp);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn custom_same_label_and_empty_beta_ks_states_are_not_rebuilt_by_name() {
    let mut spec = job("ECP-RKS");
    spec.method.functional.clear();
    let mut results = Vec::new();
    for coefficient in [0.7, 0.8] {
        spec.method.xc = Some(
            serde_json::from_value(
                json!({"label":"same","exact":0.25,"terms":[[coefficient,"PBE-X"],[1.,"PBE-C"]]}),
            )
            .unwrap(),
        );
        let r = execute(&Ctx::new(), &spec).unwrap();
        passed(&r);
        results.push(r);
    }
    let a = &results[0]
        .ecp
        .as_ref()
        .unwrap()
        .frequencies
        .as_ref()
        .unwrap()
        .harmonic;
    let b = &results[1]
        .ecp
        .as_ref()
        .unwrap()
        .frequencies
        .as_ref()
        .unwrap()
        .harmonic;
    assert_eq!(a.kohn_sham.as_ref().unwrap().functional, "same");
    assert_ne!(results[0].run.id, results[1].run.id);
    assert_ne!(
        a.infrared.as_ref().unwrap().dipole_derivatives_au,
        b.infrared.as_ref().unwrap().dipole_derivatives_au
    );
    let mut spec = job("ECP-UKS");
    spec.mol.charge = 1;
    spec.mol.mult = 2;
    let r = execute(&Ctx::new(), &spec).unwrap();
    passed(&r);
    assert_eq!(r.ecp.unwrap().plan.beta_electrons, 0);
}
