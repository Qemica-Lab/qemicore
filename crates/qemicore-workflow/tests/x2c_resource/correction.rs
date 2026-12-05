//! Actual selected-frame correction, separate from classical and encoded energy.
use super::*;
use qemicore_common::schema::{
    error_term::{ConfidenceBasis, TermKind},
    job::ActiveSpaceSpec,
};
use qemicore_workflow::store::{self, CacheKey, ResultStore, SqliteStore, Verification};

fn request(family: &str, selection: &str, finite: bool, direct: bool) -> JobSpec {
    let mut s = active::request(family, selection, finite, direct);
    s.task.active_space.as_mut().unwrap().diagnostic = Some("nevpt2".into());
    s
}

fn check(r: &CalcResult) {
    let resource = r.resource.as_ref().unwrap();
    let a = resource.active_space.as_ref().unwrap();
    let c = a.correction.as_ref().unwrap();
    c.validate().unwrap();
    let binding = r
        .x2c
        .as_ref()
        .unwrap()
        .resource
        .as_ref()
        .unwrap()
        .active
        .as_ref()
        .unwrap();
    assert_eq!(c.core, binding.core);
    assert_eq!(c.active, binding.selected);
    assert_eq!([c.alpha_electrons, c.beta_electrons], binding.occupation);
    assert!(binding.model.contains("not a KS energy correction"));
    assert!(!resource.precision_is_dominant);
    for budget in std::iter::once(resource.budget.as_ref().unwrap()).chain(
        resource
            .encodings
            .iter()
            .map(|e| e.budget.as_ref().unwrap()),
    ) {
        let terms: Vec<_> = budget
            .terms
            .iter()
            .filter(|t| t.kind == TermKind::ActiveSpace)
            .collect();
        assert_eq!(terms.len(), 1);
        assert_eq!(terms[0].basis, ConfidenceBasis::Heuristic);
        assert_eq!(
            terms[0].magnitude().to_bits(),
            c.correction_energy_ha.abs().to_bits()
        );
    }
    assert!(
        qemicore_common::report::markdown::render(r)
            .unwrap()
            .contains("SC-NEVPT2")
    );
}

fn unchanged(r: &CalcResult, b: &CalcResult) {
    assert_eq!(r.energy, b.energy);
    assert_eq!(r.unc, b.unc);
    assert_eq!(r.diag, b.diag);
    let x = r.x2c.as_ref().unwrap();
    let y = b.x2c.as_ref().unwrap();
    assert_eq!(x.hamiltonian_hash, y.hamiltonian_hash);
    let x = x.resource.as_ref().unwrap();
    let y = y.resource.as_ref().unwrap();
    assert_eq!(x.operator_hash, y.operator_hash);
    assert_eq!(x.frame_hash, y.frame_hash);
    assert_eq!(x.factors_hash, y.factors_hash);
    assert_eq!(x.raw_factors_hash, y.raw_factors_hash);
    assert_eq!(
        x.active.as_ref().unwrap().selected_frame_hash,
        y.active.as_ref().unwrap().selected_frame_hash
    );
    let rr = r.resource.as_ref().unwrap();
    let bb = b.resource.as_ref().unwrap();
    assert_eq!(rr.lambda.to_bits(), bb.lambda.to_bits());
    assert_eq!(
        rr.active_space
            .as_ref()
            .unwrap()
            .correlation_outside
            .unwrap()
            .to_bits(),
        bb.active_space
            .as_ref()
            .unwrap()
            .correlation_outside
            .unwrap()
            .to_bits()
    );
    for (a, b) in rr.encodings.iter().zip(&bb.encodings) {
        assert_eq!(a.toffolis, b.toffolis);
        assert_eq!(a.logical_qubits, b.logical_qubits);
        assert_eq!(a.lambda.to_bits(), b.lambda.to_bits());
        assert_eq!(a.energy_offset, b.energy_offset);
    }
}

#[test]
fn all_selectors_models_and_builds_match_native_corrections_without_replacing_outputs() {
    for family in ["X2C-RHF", "X2C-RKS"] {
        for finite in [false, true] {
            for direct in [false, true] {
                for selection in ["window", "natural", "entropy", "avas"] {
                    let s = request(family, selection, finite, direct);
                    let r = success(&Ctx::new(), &s);
                    check(&r);
                    active::check_native(&s, &r);
                    let mut baseline = s.clone();
                    baseline.task.active_space.as_mut().unwrap().diagnostic = None;
                    let b = success(&Ctx::new(), &baseline);
                    unchanged(&r, &b);
                    assert_ne!(r.run.id, b.run.id);
                }
            }
        }
    }
}

#[test]
fn full_active_limit_is_zero_and_custom_ks_repeats_across_workers() {
    for family in ["X2C-RHF", "X2C-RKS"] {
        let mut s = request(family, "window", true, true);
        if family == "X2C-RKS" {
            let mut v = serde_json::to_value(&s).unwrap();
            v["method"]["functional"] = json!("");
            v["method"]["xc"] =
                json!({"label":"PBE0","exact":0.23,"terms":[[0.37,"slater"],[0.4,"pbe-c"]]});
            v["engine"]["grid"]["prune"] = json!(true);
            s = serde_json::from_value(v).unwrap();
        }
        for full in [false, true] {
            if full {
                let a = s.task.active_space.as_mut().unwrap();
                a.electrons = 4;
                a.orbitals = 6;
            }
            let mut expected = None;
            for workers in [1, 2, 8] {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(workers)
                    .build()
                    .unwrap();
                let r = pool.install(|| success(&Ctx::new(), &s));
                check(&r);
                let c = r
                    .resource
                    .as_ref()
                    .unwrap()
                    .active_space
                    .as_ref()
                    .unwrap()
                    .correction
                    .as_ref()
                    .unwrap();
                if full {
                    assert_eq!(c.correction_energy_ha.to_bits(), 0f64.to_bits());
                    assert_eq!(c.perturber_count, 0);
                    assert!(c.minimum_gap_ha.is_none());
                } else {
                    assert!(c.correction_energy_ha < 0.);
                    assert!(c.perturber_count > 0);
                }
                let bits =
                    serde_json::to_vec(&json!([r.energy, r.x2c, r.resource, r.unc])).unwrap();
                if let Some(e) = &expected {
                    assert_eq!(&bits, e);
                } else {
                    expected = Some(bits);
                }
            }
        }
    }
}

#[test]
fn default_identity_aliases_and_native_partition_limits_are_explicit() {
    let s = request("X2C-RHF", "window", false, false);
    let canonical = canonical_spec(&s).unwrap();
    let mut alias = s.clone();
    alias.task.active_space.as_mut().unwrap().diagnostic = Some("NEVPT2".into());
    assert_eq!(canonical_spec(&alias).unwrap(), canonical);
    assert_eq!(canonical_spec(&canonical).unwrap(), canonical);
    let mut mp2 = s.clone();
    mp2.task.active_space.as_mut().unwrap().diagnostic = None;
    let a = canonical_spec(&mp2).unwrap();
    mp2.task.active_space.as_mut().unwrap().diagnostic = Some("MP2".into());
    assert_eq!(canonical_spec(&mp2).unwrap(), a);
    let mut unsupported = s.clone();
    unsupported.method.method = "RKS".into();
    assert!(canonical_spec(&unsupported).is_err());
    for method in ["X2C-UHF", "X2C-ROHF", "X2C-UKS"] {
        let mut bad = s.clone();
        bad.method.method = method.into();
        assert!(canonical_spec(&bad).is_err());
    }
    let mut excessive = s;
    excessive.mol.geom = "Ne 0 0 0".into();
    excessive.method.basis = "6-31G".into();
    excessive.task.active_space = Some(ActiveSpaceSpec {
        electrons: 10,
        orbitals: 9,
        selection: Some("window".into()),
        diagnostic: Some("nevpt2".into()),
        construction: None,
        atomic_orbitals: None,
        threshold: None,
        picked_orbitals: None,
    });
    let count = Arc::new(Count::default());
    let ctx = Ctx::new().with_progress(count.clone());
    assert!(plan_with_ctx(&ctx, &excessive).is_err());
    let r = execute(&ctx, &excessive).unwrap();
    assert_eq!(r.status, Status::Fail);
    assert!(r.x2c.is_none() && r.resource.is_none());
    assert_eq!(count.0.load(Ordering::SeqCst), 0);
}

#[test]
fn correction_peak_admission_and_bounded_replay_reject_plausible_tampering() {
    for family in ["X2C-RHF", "X2C-RKS"] {
        for selection in ["window", "natural", "entropy", "avas"] {
            let s = request(family, selection, true, true);
            let p = plan_with_ctx(&Ctx::new(), &s).unwrap();
            let parent = Ctx::new().with_memory_limit(p.memory.required_bytes);
            let ctx = parent.reserve_memory(p.memory.required_bytes).unwrap();
            let mut db = SqliteStore::in_memory().unwrap();
            let clean = store::execute_cached(&ctx, &s, Some(&mut db)).unwrap();
            check(&clean);
            assert!(
                store::execute_cached(&ctx, &s, Some(&mut db))
                    .unwrap()
                    .run
                    .cached
            );
            let key = CacheKey::of(&s).unwrap();
            for (field, value) in [
                ("correction_energy_ha", json!(-0.4)),
                ("reference_energy_ha", json!(-9.)),
                ("total_energy_ha", json!(-9.4)),
                ("minimum_gap_ha", json!(0.01)),
                ("perturber_count", json!(100)),
            ] {
                let mut v = serde_json::to_value(&clean).unwrap();
                v["resource"]["active_space"]["correction"][field] = value;
                let bad: CalcResult = serde_json::from_value(v).unwrap();
                db.record(&key, &bad, None).unwrap();
                let r = store::execute_cached_verified(&ctx, &s, &mut db, Verification::default())
                    .unwrap();
                assert_eq!(
                    r.cache_audit.unwrap().outcome,
                    qemicore_common::schema::cache::AuditOutcome::Mismatch
                );
                assert_eq!(db.lookup(&key).unwrap().unwrap().resource, bad.resource);
                let fresh = store::execute_cached(&ctx, &s, Some(&mut db)).unwrap();
                assert!(!fresh.run.cached);
                assert_eq!(fresh.resource, clean.resource);
            }
            let held = ctx.reserve_memory(1).unwrap();
            let r = execute(&ctx, &s).unwrap();
            assert_eq!(r.error.unwrap().code(), "MEM_EXCEEDED");
            drop(held);
            assert_eq!(ctx.memory().used(), 0);
            drop(ctx);
            assert_eq!(parent.memory().used(), 0);
            let short = Ctx::new().with_memory_limit(p.memory.required_bytes - 1);
            let r = execute(&short, &s).unwrap();
            assert_eq!(r.error.unwrap().code(), "MEM_EXCEEDED");
            assert!(r.resource.is_none());
            assert_eq!(short.memory().used(), 0);
        }
    }
}

#[test]
fn correction_stage_cancellation_discards_all_staged_output() {
    struct Watch {
        root: Ctx,
        leave: bool,
        fired: std::sync::atomic::AtomicBool,
    }
    impl ProgressSink for Watch {
        fn emit(&self, p: &Progress) {
            if p.stage.ends_with("x2c/resource/nevpt2")
                && if self.leave {
                    matches!(p.detail, Detail::Leave { .. })
                } else {
                    matches!(p.detail, Detail::Enter)
                }
            {
                self.fired.store(true, Ordering::SeqCst);
                self.root.cancel_token().cancel();
            }
        }
    }
    for family in ["X2C-RHF", "X2C-RKS"] {
        for leave in [false, true] {
            let root = Ctx::new();
            let watch = Arc::new(Watch {
                root: root.clone(),
                leave,
                fired: std::sync::atomic::AtomicBool::new(false),
            });
            let ctx = root.with_progress(watch.clone());
            let mut db = SqliteStore::in_memory().unwrap();
            let r =
                store::execute_cached(&ctx, &request(family, "natural", true, true), Some(&mut db))
                    .unwrap();
            assert!(watch.fired.load(Ordering::SeqCst));
            assert_eq!(r.error.unwrap().code(), "CANCELLED");
            assert!(r.x2c.is_none() && r.resource.is_none());
            assert_eq!(db.len().unwrap(), 0);
            assert_eq!(ctx.memory().used(), 0);
        }
    }
}
