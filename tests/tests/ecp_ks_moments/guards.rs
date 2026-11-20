use super::*;
use qemicore_common::ctx::{Detail, Progress, ProgressSink};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

#[test]
fn full_native_property_admission_is_rechecked_on_fresh_and_hot_cache_jobs() {
    for prop in ["dipole", "quadrupole"] {
        let job = request(prop);
        let ctx = Ctx::new();
        let bytes = plan_with_ctx(&ctx, &job).unwrap().memory.required_bytes;
        let mut energy = job.clone();
        energy.task.prop = "energy".into();
        let energy_bytes = plan_with_ctx(&ctx, &energy).unwrap().memory.required_bytes;
        let mol = io::parse(&job.mol.geom, io::Format::Xyz, 0, 1).unwrap();
        let pair = ecp_library::build(&ctx, &job.method.basis, &mol).unwrap();
        let n = pair.basis().n_functions() as u64;
        assert_eq!(
            bytes,
            energy_bytes + ecp::workspace_bytes(&ctx, &pair).unwrap() + 8 * n * n + 512
        );
        drop(pair);
        let exact = Ctx::new().with_memory_limit(bytes);
        let mut db = SqliteStore::in_memory().unwrap();
        passed(
            &store::execute_cached(&exact, &job, Some(&mut db)).unwrap(),
            prop,
        );
        assert!(
            store::execute_cached(&exact, &job, Some(&mut db))
                .unwrap()
                .run
                .cached
        );
        assert_eq!(exact.memory().used(), 0);
        let held = exact.reserve_memory(1).unwrap();
        assert_eq!(
            store::execute_cached(&exact, &job, Some(&mut db))
                .unwrap()
                .error
                .unwrap()
                .code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(exact.memory().used(), 1);
        drop(held);
        let short = Ctx::new().with_memory_limit(bytes - 1);
        assert_eq!(
            execute(&short, &job).unwrap().error.unwrap().code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(short.memory().used(), 0);
        let parent = Ctx::new().with_memory_limit(bytes);
        let observer = parent.clone();
        let work = parent.reserve_memory(bytes).unwrap();
        drop(parent);
        passed(&execute(&work, &job).unwrap(), prop);
        assert_eq!(work.memory().used(), 0);
        assert_eq!(observer.memory().used(), bytes);
        drop(work);
        assert_eq!(observer.memory().used(), 0);
    }
}

#[test]
fn every_changed_missing_or_unrequested_moment_is_replayed_and_audit_preserves_evidence() {
    let ctx = Ctx::new();
    let mut db = SqliteStore::in_memory().unwrap();
    for prop in ["dipole", "quadrupole"] {
        let job = request(prop);
        let key = CacheKey::of(&job).unwrap();
        let clean = store::execute_cached(&ctx, &job, Some(&mut db)).unwrap();
        passed(&clean, prop);
        let base = serde_json::to_value(&clean).unwrap();
        let root = format!("/ecp/{prop}");
        let component = if prop == "dipole" {
            "au/0"
        } else {
            "traceless_au/0/1"
        };
        let converted = if prop == "dipole" {
            "debye/0"
        } else {
            "debye_angstrom/0/1"
        };
        for (pointer, value) in [
            (format!("{root}/convention"), json!("wrong")),
            (format!("{root}/origin_bohr/0"), json!(9.)),
            (format!("{root}/electron_count"), json!(11.)),
            (format!("{root}/{component}"), json!(10.)),
            (format!("{root}/{converted}"), json!(20.)),
            (root.clone(), Value::Null),
            ("/ecp/ks/xc_energy".into(), json!(0.)),
            ("/ecp/plan/ks/functional_hash".into(), json!("wrong")),
        ] {
            let mut altered = base.clone();
            *altered.pointer_mut(&pointer).unwrap() = value;
            db.record(&key, &serde_json::from_value(altered).unwrap(), None)
                .unwrap();
            let fresh = store::execute_cached(&ctx, &job, Some(&mut db)).unwrap();
            passed(&fresh, prop);
            assert!(!fresh.run.cached, "{pointer}");
            assert_eq!(fresh.ecp, clean.ecp);
        }
        let mut altered = base;
        *altered.pointer_mut(&format!("{root}/{component}")).unwrap() = json!(100.);
        if prop == "dipole" {
            altered["ecp"]["dipole"]["magnitude_debye"] = json!(100.);
        }
        let altered: CalcResult = serde_json::from_value(altered).unwrap();
        db.record(&key, &altered, None).unwrap();
        let audit =
            store::execute_cached_verified(&ctx, &job, &mut db, Verification::default()).unwrap();
        assert_eq!(audit.status, Status::Fail);
        assert_eq!(db.lookup(&key).unwrap().unwrap().ecp, altered.ecp);
        let mut energy = job.clone();
        energy.task.prop = "energy".into();
        let energy_key = CacheKey::of(&energy).unwrap();
        let mut plain = execute(&ctx, &energy).unwrap();
        plain.ecp.as_mut().unwrap().dipole = clean.ecp.as_ref().unwrap().dipole.clone();
        plain.ecp.as_mut().unwrap().quadrupole = clean.ecp.as_ref().unwrap().quadrupole.clone();
        db.record(&energy_key, &plain, None).unwrap();
        let fresh = store::execute_cached(&ctx, &energy, Some(&mut db)).unwrap();
        assert!(!fresh.run.cached);
        let e = fresh.ecp.unwrap();
        assert!(e.dipole.is_none() && e.quadrupole.is_none());
    }
    assert_eq!(ctx.memory().used(), 0);
}

struct Watch {
    root: Ctx,
    bytes: u64,
    stop: Option<bool>,
    moments: AtomicUsize,
    iterations: AtomicUsize,
}
impl ProgressSink for Watch {
    fn emit(&self, p: &Progress) {
        if matches!(p.detail, Detail::ScfIteration { .. }) {
            self.iterations.fetch_add(1, Ordering::SeqCst);
        }
        if !p.stage.contains("ecp-moments/") {
            return;
        }
        let leave = match p.detail {
            Detail::Enter => false,
            Detail::Leave { .. } => true,
            _ => return,
        };
        assert_eq!(self.root.memory().used(), self.bytes);
        self.moments.fetch_add(1, Ordering::SeqCst);
        if self.stop == Some(leave) {
            self.root.cancel_token().cancel();
        }
    }
}

#[test]
fn hot_cache_recomputes_ks_and_moments_and_entry_exit_cancellation_preserves_evidence() {
    for prop in ["dipole", "quadrupole"] {
        let job = request(prop);
        let key = CacheKey::of(&job).unwrap();
        let bytes = plan_with_ctx(&Ctx::new(), &job)
            .unwrap()
            .memory
            .required_bytes;
        let mut db = SqliteStore::in_memory().unwrap();
        let clean = store::execute_cached(&Ctx::new(), &job, Some(&mut db)).unwrap();
        passed(&clean, prop);
        // Cache compatibility includes the exact memory ceiling, not just the
        // scientific request. Changing the ceiling must first refresh the row.
        let seeded =
            store::execute_cached(&Ctx::new().with_memory_limit(bytes), &job, Some(&mut db))
                .unwrap();
        passed(&seeded, prop);
        assert!(!seeded.run.cached);
        assert_eq!(seeded.ecp, clean.ecp);
        let clean = seeded;
        for stop in [None, Some(false), Some(true)] {
            let root = Ctx::new().with_memory_limit(bytes);
            let sink = Arc::new(Watch {
                root: root.clone(),
                bytes,
                stop,
                moments: AtomicUsize::new(0),
                iterations: AtomicUsize::new(0),
            });
            let ctx = root.with_progress(sink.clone());
            let got = store::execute_cached(&ctx, &job, Some(&mut db)).unwrap();
            assert!(
                sink.iterations.load(Ordering::SeqCst) > 0
                    && sink.moments.load(Ordering::SeqCst) > 0
            );
            if stop.is_some() {
                assert_eq!(got.status, Status::Fail);
                assert_eq!(got.error.unwrap().code(), "CANCELLED");
                let e = got.ecp.unwrap();
                assert!(e.dipole.is_none() && e.quadrupole.is_none());
            } else {
                passed(&got, prop);
                assert!(got.run.cached);
            }
            assert_eq!(ctx.memory().used(), 0);
            assert_eq!(db.lookup(&key).unwrap().unwrap().ecp, clean.ecp);
        }
    }
}

#[test]
fn unsupported_controls_fe_grids_and_nonconvergence_never_publish_a_moment() {
    for prop in ["dipole", "quadrupole"] {
        let job = request(prop);
        for other in ["energy", "gradient"] {
            let mut bad = job.clone();
            let mut prior = job.clone();
            prior.task.prop = other.into();
            bad.method.ecp = canonical_spec(&prior).unwrap().method.ecp;
            assert!(canonical_spec(&bad).is_err());
        }
        let mut bad = job.clone();
        bad.task.step = Some(1e-4);
        assert!(canonical_spec(&bad).is_err());
        bad = job.clone();
        bad.engine.guess = Some("sad".into());
        assert!(canonical_spec(&bad).is_err());
        bad = job.clone();
        bad.mol.geom = "Fe 0 0 0".into();
        bad.mol.mult = 5;
        bad.method.method = "ECP-UKS".into();
        assert_eq!(
            plan_with_ctx(&Ctx::new(), &bad).unwrap_err().code(),
            "UNSUPPORTED"
        );
        assert_eq!(
            execute(&Ctx::new(), &bad).unwrap().error.unwrap().code(),
            "UNSUPPORTED"
        );
        let mut fail = job;
        fail.engine.max_iterations = Some(1);
        let mut db = SqliteStore::in_memory().unwrap();
        let result = store::execute_cached(&Ctx::new(), &fail, Some(&mut db)).unwrap();
        assert_eq!(result.status, Status::Fail);
        assert!(result.ecp.is_none());
        assert!(db.lookup(&CacheKey::of(&fail).unwrap()).unwrap().is_none());
    }
}
