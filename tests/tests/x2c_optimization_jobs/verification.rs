use super::{CalcResult, Ctx, JobSpec, Status, canonical_spec, execute, job, plan_with_ctx, run};
use qemicore_workflow::store::{self, CacheKey, ResultStore, SqliteStore, Verification};
use serde_json::json;

const FAMILIES: [&str; 5] = ["X2C-RHF", "X2C-UHF", "X2C-ROHF", "X2C-RKS", "X2C-UKS"];
fn verified(family: &str, finite: bool, direct: bool) -> JobSpec {
    let mut s = job(family, finite, direct);
    s.engine.opt.as_mut().unwrap().verify = Some(true);
    s
}

fn counted_run(spec: &JobSpec) -> CalcResult {
    use qemicore_common::ctx::{Detail, Progress, ProgressSink};
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    struct Count(AtomicUsize);
    impl ProgressSink for Count {
        fn emit(&self, p: &Progress) {
            if ["scf/x2c/rhf", "scf/x2c/uhf", "scf/x2c/rohf", "scf/x2c/ks"]
                .iter()
                .any(|name| p.stage.ends_with(name))
                && matches!(p.detail, Detail::Enter)
            {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }
    }
    let count = Arc::new(Count(AtomicUsize::new(0)));
    let bytes = plan_with_ctx(&Ctx::new(), spec)
        .unwrap()
        .memory
        .required_bytes;
    let ctx = Ctx::new()
        .with_memory_limit(bytes)
        .with_progress(count.clone());
    let r = execute(&ctx, spec).unwrap();
    assert_eq!(r.status, Status::Warn, "{:?}", r.error);
    let o = r.x2c.as_ref().unwrap().optimization.as_ref().unwrap();
    assert_eq!(
        count.0.load(Ordering::SeqCst),
        o.evaluations.len() + 2,
        "one SCF per trial, one final replay and one harmonic reference"
    );
    assert_eq!(ctx.memory().used(), 0);
    r
}

#[test]
fn harmonic_verification_preserves_every_family_nucleus_build_and_trajectory() {
    for family in FAMILIES {
        for finite in [false, true] {
            for direct in [false, true] {
                let mut s = verified(family, finite, direct);
                if family == "X2C-ROHF" && direct {
                    s.engine.rohf_convention = Some("davidson".into());
                }
                let r = counted_run(&s);
                let x = r.x2c.as_ref().unwrap();
                let o = x.optimization.as_ref().unwrap();
                let v = o.verification.as_ref().unwrap();
                assert!(o.minimum_verified, "{family}/{finite}/{direct}: {v:?}");
                assert_eq!(v.geometry, o.final_evaluation.geometry);
                assert_eq!(v.frequencies.harmonic.reference, family);
                assert_eq!(v.frequencies.harmonic.scf_evaluations, 1);
                assert_eq!(v.frequencies.harmonic.imaginary, 0);
                assert_eq!(v.plan.coordinates, 6);
                super::oracle::harmonic(&s, &r);
                assert!(x.frequencies.is_none() && x.plan.frequencies.is_none());
                assert!(o.starting_plan.frequencies.is_some());
                assert!(
                    v.plan.native_required_bytes
                        <= o.starting_plan
                            .frequencies
                            .as_ref()
                            .unwrap()
                            .native_required_bytes,
                    "moving-geometry admission must bound final actual-grid work"
                );
                assert!(r.opt.as_ref().unwrap().verification.is_none());
                assert_eq!(
                    CalcResult::from_json(&r.to_json().unwrap()).unwrap().x2c,
                    r.x2c
                );
                assert!(
                    qemicore_common::report::markdown::render(&r)
                        .unwrap()
                        .contains("X2C full-space harmonic verification")
                );
                s.engine.opt.as_mut().unwrap().verify = Some(false);
                let old = run(&s);
                let original = old.x2c.as_ref().unwrap().optimization.as_ref().unwrap();
                assert_eq!(original.evaluations, o.evaluations);
                assert_eq!(original.cycles, o.cycles);
                assert_eq!(original.final_evaluation, o.final_evaluation);
                assert_eq!(old.energy, r.energy);
                assert_eq!(old.opt, r.opt);
                assert_eq!(
                    old.x2c.as_ref().unwrap().hamiltonian_hash,
                    x.hamiltonian_hash
                );
            }
        }
    }
}

#[test]
fn atomic_limit_and_negative_curvature_do_not_confuse_the_minimum_check() {
    for family in FAMILIES {
        let mut s = verified(family, false, true);
        s.mol.geom = "He 0 0 0".into();
        let r = counted_run(&s);
        let o = r.x2c.as_ref().unwrap().optimization.as_ref().unwrap();
        assert!(o.minimum_verified);
        assert!(
            o.verification
                .as_ref()
                .unwrap()
                .frequencies
                .harmonic
                .wavenumbers
                .is_empty()
        );
    }
    let mut value = serde_json::to_value(verified("X2C-RHF", false, false)).unwrap();
    value["engine"]["opt"]["constraints"] = json!([{"kind":"bond","atoms":[1,2],"value":2.0}]);
    // Deliberately loose force controls isolate the curvature criterion; these
    // controls are reported, never interpreted as physical stationarity.
    value["engine"]["opt"]["max_force"] = json!(1.0);
    value["engine"]["opt"]["rms_force"] = json!(1.0);
    let r = run(&serde_json::from_value(value).unwrap());
    let o = r.x2c.as_ref().unwrap().optimization.as_ref().unwrap();
    let v = o.verification.as_ref().unwrap();
    assert!(v.stationary && v.reference_consistent);
    assert!(v.frequencies.harmonic.imaginary > 0);
    assert!(!v.positive_vibrational_curvature && !o.minimum_verified);
}

#[test]
fn constrained_stationarity_is_not_a_full_space_minimum_and_exhaustion_skips_hessian() {
    for family in FAMILIES {
        let mut value = serde_json::to_value(verified(family, true, true)).unwrap();
        value["engine"]["opt"]["constraints"] = json!([{"kind":"bond","atoms":[1,2],"value":1.2}]);
        let s: JobSpec = serde_json::from_value(value).unwrap();
        let r = run(&s);
        let o = r.x2c.as_ref().unwrap().optimization.as_ref().unwrap();
        assert!(!o.minimum_verified);
        assert!(!o.verification.as_ref().unwrap().stationary);
        assert!(r.warnings.iter().any(|w| w.code == "X2C_OPT_CHARACTER"));
        let mut s = verified(family, false, false);
        s.engine.opt.as_mut().unwrap().max_cycles = Some(1);
        let mut db = SqliteStore::in_memory().unwrap();
        let ctx = Ctx::new();
        let r = store::execute_cached(&ctx, &s, Some(&mut db)).unwrap();
        assert_eq!(r.status, Status::Fail);
        assert_eq!(r.error.as_ref().unwrap().code(), "OPT_NO_CONV");
        let o = r.x2c.as_ref().unwrap().optimization.as_ref().unwrap();
        assert!(!o.minimum_verified && o.verification.is_none());
        assert_eq!(db.len().unwrap(), 0);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn verification_defaults_aliases_masses_and_refusals_are_explicit() {
    let s = job("X2C-RHF", false, false);
    let original = canonical_spec(&s).unwrap();
    let mut disabled = s.clone();
    disabled.engine.opt.as_mut().unwrap().verify = Some(false);
    assert_eq!(canonical_spec(&disabled).unwrap(), original);
    let mut s = verified("X2C-RHF", false, false);
    let c = canonical_spec(&s).unwrap();
    assert_eq!(c, canonical_spec(&c).unwrap());
    assert_ne!(c.content_hash().unwrap(), original.content_hash().unwrap());
    assert_eq!(c.engine.hessian_response.as_deref(), Some("analytic"));
    s.task.prop = "OPTIMIZE".into();
    s.method.method = "x2c-rhf".into();
    s.engine.hessian_response = Some("ANALYTIC".into());
    assert_eq!(canonical_spec(&s).unwrap(), c);
    let r = run(&s);
    let v = r
        .x2c
        .as_ref()
        .unwrap()
        .optimization
        .as_ref()
        .unwrap()
        .verification
        .as_ref()
        .unwrap();
    s.engine.thermo = Some(qemicore_common::schema::job::ThermoSpec {
        masses_u: Some(v.plan.masses_u.iter().map(|m| m * 4.).collect()),
        ..Default::default()
    });
    let isotope = run(&s);
    let i = isotope
        .x2c
        .as_ref()
        .unwrap()
        .optimization
        .as_ref()
        .unwrap()
        .verification
        .as_ref()
        .unwrap();
    assert_eq!(
        v.frequencies.harmonic.hessian_hartree_per_bohr2,
        i.frequencies.harmonic.hessian_hartree_per_bohr2
    );
    assert!(
        (v.frequencies.harmonic.wavenumbers[0] / 2. - i.frequencies.harmonic.wavenumbers[0]).abs()
            < 1e-8
    );
    assert_eq!(r.energy, isotope.energy);
    s.engine.hessian_response = Some("finite_difference".into());
    assert!(canonical_spec(&s).is_err());
    s.engine.hessian_response = None;
    s.engine.thermo.as_mut().unwrap().masses_u = Some(vec![1.]);
    assert!(plan_with_ctx(&Ctx::new(), &s).is_err());
    disabled.engine.hessian_response = Some("analytic".into());
    assert!(canonical_spec(&disabled).is_err());
}

#[test]
fn verified_exact_short_parent_occupied_and_warm_admission_release_all_storage() {
    for family in FAMILIES {
        let s = verified(family, true, true);
        if family.ends_with("KS") {
            let mut moving = s.clone();
            moving.engine.grid.as_mut().unwrap().prune = Some(true);
            let near = plan_with_ctx(&Ctx::new(), &moving).unwrap();
            moving.mol.geom = "H 0 0 0\nH 0 0 4.0".into();
            let far = plan_with_ctx(&Ctx::new(), &moving).unwrap();
            assert_eq!(
                near.x2c.unwrap().frequencies,
                far.x2c.unwrap().frequencies,
                "initial screening must not set moving-grid admission"
            );
            assert_eq!(near.memory.required_bytes, far.memory.required_bytes);
        }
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
        let r = store::execute_cached(&ctx, &s, Some(&mut db)).unwrap();
        assert_eq!(r.error.unwrap().code(), "MEM_EXCEEDED");
        assert!(r.x2c.is_none());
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
fn verified_curvature_flags_reference_and_final_geometry_are_authenticated() {
    for family in ["X2C-RHF", "X2C-RKS"] {
        let s = verified(family, true, false);
        let ctx = Ctx::new();
        let key = CacheKey::of(&s).unwrap();
        let mut db = SqliteStore::in_memory().unwrap();
        let clean = store::execute_cached(&ctx, &s, Some(&mut db)).unwrap();
        assert_eq!(clean.status, Status::Warn, "{:?}", clean.error);
        for (suffix, value) in [
            (
                "frequencies/harmonic/hessian_hartree_per_bohr2/0/0",
                json!(0.5),
            ),
            ("frequencies/harmonic/wavenumbers/0", json!(999.)),
            ("stationary", json!(false)),
            ("positive_vibrational_curvature", json!(false)),
            ("reference_consistent", json!(false)),
            ("geometry/0/2", json!(99.)),
            ("energy_difference", json!(1.)),
            ("plan/native_required_bytes", json!(1)),
        ] {
            let mut v = serde_json::to_value(&clean).unwrap();
            *v.pointer_mut(&format!("/x2c/optimization/verification/{suffix}"))
                .unwrap() = value;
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
fn early_late_verification_and_publication_cancellation_are_atomic() {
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
            ("x2c/optimization-verify", false),
            ("x2c/optimization-verify", true),
            ("x2c/frequencies", true),
            ("x2c/optimization-publish", false),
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
            let r = store::execute_cached(&ctx, &verified(family, false, false), Some(&mut db))
                .unwrap();
            assert!(
                watch.fired.load(Ordering::SeqCst),
                "{family}/{name}/{leave}"
            );
            assert_eq!(r.error.unwrap().code(), "CANCELLED");
            assert!(r.x2c.is_none() && r.opt.is_none() && r.gradient.is_none());
            assert_eq!(db.len().unwrap(), 0);
            assert_eq!(ctx.memory().used(), 0);
        }
    }
}
