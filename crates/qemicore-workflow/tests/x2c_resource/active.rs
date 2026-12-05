use super::*;
use qemicore_common::{hash::content_hash, schema::job::ActiveSpaceSpec};
use qemicore_tensor::dense::Matrix;
use qemicore_workflow::store::{self, CacheKey, ResultStore, SqliteStore, Verification};
#[path = "oracle.rs"]
mod oracle;

pub(super) fn request(family: &str, selection: &str, finite: bool, direct: bool) -> JobSpec {
    let mut s = job(family, finite, direct);
    s.mol.geom = "Li 0 0 0\nH 0.1 -0.05 1.6".into();
    s.mol.charge = 0;
    s.task.active_space = Some(
        serde_json::from_value(match selection {
            "avas" => json!({"selection":"avas","atomic_orbitals":["H s"],"threshold":0.1}),
            "entropy" => json!({"selection":"entropy","threshold":0.1}),
            _ => json!({"selection":selection,"electrons":2,"orbitals":3}),
        })
        .unwrap(),
    );
    s
}

pub(super) fn check_native(s: &JobSpec, r: &CalcResult) {
    oracle::check(s, r);
}

fn check(r: &CalcResult) {
    let x = r.x2c.as_ref().unwrap().resource.as_ref().unwrap();
    let binding = x.active.as_ref().unwrap();
    let resource = r.resource.as_ref().unwrap();
    let a = resource.active_space.as_ref().unwrap();
    assert_eq!(resource.orbitals, a.orbitals);
    assert_eq!(binding.core.len(), a.core_orbitals);
    assert_eq!(binding.selected.len(), a.orbitals);
    assert_eq!(binding.occupation, [a.electrons / 2; 2]);
    assert_eq!(binding.core_energy.to_bits(), a.core_energy.to_bits());
    assert!(binding.model.contains("not discarded correlation"));
    assert!(!resource.precision_is_dominant);
    assert_eq!(
        x.report_hash,
        content_hash(resource, "x2c-resource-report/1")
            .unwrap()
            .to_string()
    );
    for e in &resource.encodings {
        let offset = e.energy_offset.as_ref().unwrap();
        assert_eq!(offset.core_energy.to_bits(), a.core_energy.to_bits());
        assert_eq!(
            offset.nuclear_repulsion.to_bits(),
            x.nuclear_repulsion_hartree.to_bits()
        );
        assert!(
            e.budget
                .as_ref()
                .unwrap()
                .omitted
                .iter()
                .any(|v| v.contains("not discarded correlation"))
        );
    }
    assert!(
        qemicore_common::report::markdown::render(r)
            .unwrap()
            .contains("X2C active-space resource Hamiltonian")
    );
}

#[test]
fn all_selectors_preserve_actual_references_models_and_classical_outputs() {
    for family in ["X2C-RHF", "X2C-RKS"] {
        for finite in [false, true] {
            for direct in [false, true] {
                // The full-space job does not depend on the selector.
                let mut full = request(family, "window", finite, direct);
                full.task.active_space = None;
                let old = success(&Ctx::new(), &full);
                for selection in ["window", "natural", "entropy", "avas"] {
                    let s = request(family, selection, finite, direct);
                    let r = success(&Ctx::new(), &s);
                    check(&r);
                    oracle::check(&s, &r);
                    assert_eq!(r.energy, old.energy);
                    assert_eq!(r.diag, old.diag);
                    assert_eq!(r.unc, old.unc);
                    let x = r.x2c.as_ref().unwrap();
                    let f = old.x2c.as_ref().unwrap();
                    assert_eq!(x.hamiltonian_hash, f.hamiltonian_hash);
                    let binding = x.resource.as_ref().unwrap().active.as_ref().unwrap();
                    assert_eq!(
                        binding.source_operator_hash,
                        f.resource.as_ref().unwrap().operator_hash
                    );
                    let a = r.resource.as_ref().unwrap().active_space.as_ref().unwrap();
                    assert_eq!(a.selection, selection);
                    assert_eq!(
                        a.occupations.is_some(),
                        ["natural", "entropy"].contains(&selection)
                    );
                    assert_eq!(a.projections.is_some(), selection == "avas");
                    assert_eq!(a.entropies.is_some(), selection == "entropy");
                }
            }
        }
    }
}

#[test]
fn independent_window_core_contractions_bind_actual_operator_and_costs() {
    for family in ["X2C-RHF", "X2C-RKS"] {
        for finite in [false, true] {
            let s = request(family, "window", finite, true);
            let r = success(&Ctx::new(), &s);
            let h = native_h(&Ctx::new(), &s);
            let n = h.one_body().rows();
            let eri = |p, q, t, u| h.two_body()[((p * n + q) * n + t) * n + u];
            let mut one = Matrix::square(3);
            let mut two = Vec::new();
            for p in 0..3 {
                for q in 0..3 {
                    one.set(
                        p,
                        q,
                        h.one_body().get(p + 1, q + 1)
                            + (2. * eri(p + 1, q + 1, 0, 0) - eri(p + 1, 0, 0, q + 1)),
                    );
                    for t in 0..3 {
                        for u in 0..3 {
                            two.push(eri(p + 1, q + 1, t + 1, u + 1));
                        }
                    }
                }
            }
            let core = 2. * h.one_body().get(0, 0) + eri(0, 0, 0, 0);
            let x = r.x2c.as_ref().unwrap().resource.as_ref().unwrap();
            let binding = x.active.as_ref().unwrap();
            assert_eq!(binding.core, [0]);
            assert_eq!(binding.selected, [1, 2, 3]);
            assert!((binding.core_energy - core).abs() < 2e-12);
            let hash = content_hash(
                &(
                    one.as_slice(),
                    &two,
                    h.nuclear_repulsion(),
                    core,
                    [1usize; 2],
                ),
                "native-sf-x2c-1e-restricted-active-resource/1",
            )
            .unwrap();
            assert_eq!(hash.to_string(), x.operator_hash);
            let lambda = qemicore_resource::hamiltonian::lambda(&one, &two).unwrap();
            assert!((lambda.total() - r.resource.as_ref().unwrap().lambda).abs() < 2e-12);
            let reference = core + h.nuclear_repulsion() + 2. * one.get(0, 0) + two[0];
            if family == "X2C-RHF" {
                assert!((reference - r.energy.total).abs() < 2e-9);
            }
        }
    }
}

#[test]
fn full_window_is_operator_identity_and_workers_repeat_custom_pruned_ks() {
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
        s.task.active_space = Some(ActiveSpaceSpec {
            electrons: 4,
            orbitals: 6,
            selection: Some("window".into()),
            construction: None,
            diagnostic: None,
            atomic_orbitals: None,
            threshold: None,
            picked_orbitals: None,
        });
        let mut plain = s.clone();
        plain.task.active_space = None;
        let old = success(&Ctx::new(), &plain);
        let mut baseline = None;
        for workers in [1, 2, 8] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(workers)
                .build()
                .unwrap();
            let r = pool.install(|| success(&Ctx::new(), &s));
            check(&r);
            let got = r.resource.as_ref().unwrap();
            let full = old.resource.as_ref().unwrap();
            assert_eq!(got.lambda.to_bits(), full.lambda.to_bits());
            assert_eq!(
                got.active_space.as_ref().unwrap().core_energy.to_bits(),
                0f64.to_bits()
            );
            assert_eq!(
                got.active_space
                    .as_ref()
                    .unwrap()
                    .correlation_outside
                    .unwrap()
                    .to_bits(),
                0f64.to_bits()
            );
            for (a, b) in got.encodings.iter().zip(&full.encodings) {
                assert_eq!(a.toffolis, b.toffolis);
                assert_eq!(a.energy_offset, b.energy_offset);
                assert_eq!(a.lambda.to_bits(), b.lambda.to_bits());
            }
            let bits = serde_json::to_vec(&json!([r.energy, r.x2c, r.resource, r.unc])).unwrap();
            if let Some(expected) = &baseline {
                assert_eq!(&bits, expected);
            } else {
                baseline = Some(bits);
            }
        }
    }
}

#[test]
fn active_controls_canonicalize_and_refuse_unsupported_science() {
    let s = request("X2C-RHF", "window", false, false);
    let canonical = canonical_spec(&s).unwrap();
    let mut alias = s.clone();
    alias.method.method = "x2c-rhf".into();
    alias.task.prop = "RESOURCE".into();
    alias.task.active_space.as_mut().unwrap().selection = Some("WINDOW".into());
    alias.task.active_space.as_mut().unwrap().diagnostic = Some("MP2".into());
    assert_eq!(canonical_spec(&alias).unwrap(), canonical);
    assert_eq!(canonical_spec(&canonical).unwrap(), canonical);
    for family in ["X2C-UHF", "X2C-ROHF", "X2C-UKS"] {
        let mut bad = s.clone();
        bad.method.method = family.into();
        assert!(canonical_spec(&bad).is_err());
    }
    for diagnostic in ["enclosed", "unknown"] {
        let mut bad = s.clone();
        bad.task.active_space.as_mut().unwrap().diagnostic = Some(diagnostic.into());
        assert!(canonical_spec(&bad).is_err());
    }
    let mut bad = s.clone();
    bad.task.prop = "energy".into();
    assert!(canonical_spec(&bad).is_err());
    for (electrons, orbitals) in [(3, 3), (2, 1), (6, 3), (2, 32)] {
        let mut bad = s.clone();
        let a = bad.task.active_space.as_mut().unwrap();
        a.electrons = electrons;
        a.orbitals = orbitals;
        assert!(plan_with_ctx(&Ctx::new(), &bad).is_err());
    }
}

#[test]
fn selected_cache_evidence_is_fully_replayed_and_admission_includes_projection() {
    for family in ["X2C-RHF", "X2C-RKS"] {
        let s = request(family, "natural", true, true);
        let planned = plan_with_ctx(&Ctx::new(), &s).unwrap();
        let ctx = Ctx::new().with_memory_limit(planned.memory.required_bytes);
        let mut db = SqliteStore::in_memory().unwrap();
        let key = CacheKey::of(&s).unwrap();
        let clean = store::execute_cached(&ctx, &s, Some(&mut db)).unwrap();
        check(&clean);
        assert!(
            store::execute_cached(&ctx, &s, Some(&mut db))
                .unwrap()
                .run
                .cached
        );
        for (path, value) in [
            (
                "/x2c/resource/active/source_operator_hash",
                json!("a".repeat(64)),
            ),
            (
                "/x2c/resource/active/selected_frame_hash",
                json!("b".repeat(64)),
            ),
            ("/x2c/resource/active/core_energy", json!(0.)),
            ("/x2c/resource/active/selected/0", json!(0)),
            ("/resource/active_space/correlation_outside", json!(0.12)),
            ("/resource/encodings/0/energy_offset/core_energy", json!(0.)),
        ] {
            let mut v = serde_json::to_value(&clean).unwrap();
            *v.pointer_mut(path).unwrap() = value;
            let bad: CalcResult = serde_json::from_value(v).unwrap();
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
            assert_eq!(ctx.memory().used(), 0);
        }
        let short = Ctx::new().with_memory_limit(planned.memory.required_bytes - 1);
        let r = execute(&short, &s).unwrap();
        assert_eq!(r.error.unwrap().code(), "MEM_EXCEEDED");
        assert!(r.x2c.is_none() && r.resource.is_none());
        assert_eq!(short.memory().used(), 0);
    }
}

#[test]
fn cancellation_during_selection_never_publishes_partial_projection() {
    struct Watch {
        root: Ctx,
        leave: bool,
        fired: std::sync::atomic::AtomicBool,
    }
    impl ProgressSink for Watch {
        fn emit(&self, p: &Progress) {
            if p.stage.ends_with("x2c/resource/active")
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
        for selection in ["window", "natural", "entropy", "avas"] {
            for leave in [false, true] {
                let root = Ctx::new();
                let watch = Arc::new(Watch {
                    root: root.clone(),
                    leave,
                    fired: std::sync::atomic::AtomicBool::new(false),
                });
                let ctx = root.with_progress(watch.clone());
                let mut db = SqliteStore::in_memory().unwrap();
                let s = request(family, selection, true, true);
                let r = store::execute_cached(&ctx, &s, Some(&mut db)).unwrap();
                assert!(watch.fired.load(Ordering::SeqCst));
                assert_eq!(r.error.unwrap().code(), "CANCELLED");
                assert!(r.x2c.is_none() && r.resource.is_none());
                assert_eq!(db.len().unwrap(), 0);
                assert_eq!(ctx.memory().used(), 0);
            }
        }
    }
}
