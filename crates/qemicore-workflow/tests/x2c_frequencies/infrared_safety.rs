use super::infrared::request;
use super::{Ctx, FAMILIES, JobSpec, Status, canonical_spec, execute, plan_with_ctx};
use qemicore_workflow::store::{self, CacheKey, ResultStore, SqliteStore, Verification};
use serde_json::json;

#[test]
fn ir_controls_are_explicit_canonical_and_fully_admitted_before_scf() {
    for family in FAMILIES {
        let s = request(family, true, true);
        let canonical = canonical_spec(&s).unwrap();
        assert_eq!(canonical_spec(&canonical).unwrap(), canonical);
        let mut alias = s.clone();
        alias.task.prop = "FREQUENCIES".into();
        alias.engine.ir_response = Some("ANALYTIC".into());
        assert_eq!(canonical_spec(&alias).unwrap(), canonical);
        let p = plan_with_ctx(&Ctx::new(), &s).unwrap();
        let ip = p
            .x2c
            .as_ref()
            .unwrap()
            .frequencies
            .as_ref()
            .unwrap()
            .infrared
            .as_ref()
            .unwrap();
        assert_eq!(ip.additional_bytes, 53 << 20);
        assert_eq!(ip.max_response_evaluations, 6);
        let mut plain = s.clone();
        plain.engine.ir_response = None;
        let old = plan_with_ctx(&Ctx::new(), &plain).unwrap();
        assert_eq!(
            p.memory.required_bytes,
            old.memory.required_bytes + ip.additional_bytes
        );
        let root = Ctx::new().with_memory_limit(p.memory.required_bytes);
        let ctx = root.reserve_memory(p.memory.required_bytes).unwrap();
        let mut db = SqliteStore::in_memory().unwrap();
        for cached in [false, true] {
            let r = store::execute_cached(&ctx, &s, Some(&mut db)).unwrap();
            assert_eq!(r.status, Status::Warn, "{:?}", r.error);
            assert_eq!(r.run.cached, cached);
            assert_eq!(ctx.memory().used(), 0);
        }
        let held = ctx.reserve_memory(1).unwrap();
        let r = store::execute_cached(&ctx, &s, Some(&mut db)).unwrap();
        assert_eq!(r.error.unwrap().code(), "MEM_EXCEEDED");
        assert!(r.x2c.is_none());
        drop(held);
        drop(ctx);
        assert_eq!(root.memory().used(), 0);
        let short = Ctx::new().with_memory_limit(p.memory.required_bytes - 1);
        assert_eq!(
            execute(&short, &s).unwrap().error.unwrap().code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(short.memory().used(), 0);
    }
    let s = request("X2C-RHF", false, false);
    for (field, value) in [
        ("ir_step", json!(0.001)),
        ("ir_response", json!("finite-difference")),
        ("hessian_step", json!(0.001)),
        ("raman_step", json!(0.001)),
        // A temperature now requests thermochemistry; rotor controls stay refused.
        ("thermo", json!({"rotors":[]})),
    ] {
        let mut v = serde_json::to_value(&s).unwrap();
        v["engine"][field] = value;
        if let Ok(bad) = JobSpec::from_json(&v.to_string()) {
            assert!(canonical_spec(&bad).is_err(), "{field}");
        }
    }
    for task in ["energy", "dipole", "optimize"] {
        let mut bad = s.clone();
        bad.task.prop = task.into();
        assert!(canonical_spec(&bad).is_err());
    }
}

#[test]
fn complete_ir_cache_replay_rejects_plausible_bands_raw_evidence_and_plan_tampering() {
    for family in ["X2C-RHF", "X2C-UKS"] {
        let s = request(family, true, false);
        let ctx = Ctx::new();
        let key = CacheKey::of(&s).unwrap();
        let mut db = SqliteStore::in_memory().unwrap();
        let clean = store::execute_cached(&ctx, &s, Some(&mut db)).unwrap();
        assert_eq!(clean.status, Status::Warn, "{:?}", clean.error);
        for (path, value) in [
            (
                "/x2c/frequencies/harmonic/infrared/intensities_km_mol/0",
                json!(999.),
            ),
            (
                "/x2c/frequencies/harmonic/infrared/dipole_derivatives_au/0/0",
                json!(0.4),
            ),
            (
                "/x2c/frequencies/harmonic/infrared/modes/0/energy_derivative",
                json!(1.),
            ),
            (
                "/x2c/frequencies/infrared/modes/0/electron_count_derivative",
                json!(1e-9),
            ),
            (
                "/x2c/frequencies/infrared/modes/0/moving_origin_derivative_au/0",
                json!(0.5),
            ),
            (
                "/x2c/frequencies/infrared/modes/0/metric_residual",
                json!(1e-9),
            ),
            ("/x2c/plan/frequencies/infrared/additional_bytes", json!(1)),
            (
                "/x2c/frequencies/infrared/convention",
                json!("ordinary-dipole"),
            ),
        ] {
            let mut v = serde_json::to_value(&clean).unwrap();
            *v.pointer_mut(path).unwrap() = value;
            let bad = serde_json::from_value(v).unwrap();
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
fn ir_early_late_publication_cancellation_and_failed_scf_publish_nothing() {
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
        let s = request(family, true, false);
        for (name, leave) in [
            ("x2c-analytic-infrared", false),
            ("x2c-analytic-infrared", true),
            ("x2c-dipole-response/evaluate", true),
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
            let r = store::execute_cached(&ctx, &s, Some(&mut db)).unwrap();
            assert!(watch.fired.load(Ordering::SeqCst));
            assert_eq!(r.error.unwrap().code(), "CANCELLED");
            assert!(r.x2c.is_none() && r.freq_analytic.is_none());
            assert_eq!(db.len().unwrap(), 0);
            assert_eq!(ctx.memory().used(), 0);
        }
        let mut bad = s;
        bad.engine.max_iterations = Some(1);
        let r = execute(&Ctx::new(), &bad).unwrap();
        assert_eq!(r.status, Status::Fail);
        assert!(r.x2c.is_none());
    }
}
