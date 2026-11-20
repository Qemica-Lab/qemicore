//! Automatic candidate source evidence, fixed controls and complete family replay.
use super::*;
use qemicore_common::schema::{
    interaction::InteractionSpec,
    interaction_family::{Candidate, Spec, report::Selection},
};

pub(super) fn request(prepared: bool) -> JobSpec {
    let mut spec = job(&json!({"kind":"automatic","family":{
        "cholesky_threshold":1e-8,"replacement_target_ha":100.,"objective":"logical_toffolis",
        "candidates":[{"kind":"spectral","spectral_threshold":0.02},{"kind":"thc","rank":2},{"kind":"thc","rank":3}],
        "thc":{"max_iterations":0,"objective":"factors"}
    }}));
    let mut encoding = json!({"coefficient_bits":8,"rotation_bits":8,"df_rotation_precision":true,"thc_rotation_precision":true});
    if prepared {
        encoding["uniform_preparation"] = json!({"root_bits":8,"conditional_bits":8});
        encoding["thc_preparation_bits"] = json!(8);
    }
    spec.task.encoding = Some(serde_json::from_value(encoding).unwrap());
    spec
}
pub(super) fn family(spec: &mut JobSpec) -> &mut Spec {
    let Some(InteractionSpec::Automatic { family }) = &mut spec.engine.interaction else {
        panic!("automatic")
    };
    family
}
pub(super) fn history(r: &CalcResult) -> &Selection {
    r.factorization
        .as_ref()
        .unwrap()
        .interaction
        .as_ref()
        .unwrap()
        .family
        .as_ref()
        .unwrap()
}
fn one_candidate(spec: &JobSpec, candidate: Candidate) -> JobSpec {
    let mut one = spec.clone();
    family(&mut one).candidates = vec![candidate];
    if matches!(candidate, Candidate::Spectral { .. }) {
        family(&mut one).thc = None;
        let e = one.task.encoding.as_mut().unwrap();
        e.thc_rotation_precision = None;
        e.thc_preparation_bits = None;
    }
    one
}

#[test]
fn automatic_sources_fixed_operators_and_controls_match_molecular_replay() {
    for prepared in [false, true] {
        let mut spec = request(prepared);
        for objective in ["factors", "integrals"] {
            family(&mut spec).thc.as_mut().unwrap().objective = Some(if objective == "factors" {
                qemicore_common::schema::interaction_family::FitObjective::Factors
            } else {
                qemicore_common::schema::interaction_family::FitObjective::Integrals
            });
            let candidates = family(&mut spec).candidates.clone();
            for candidate in candidates {
                // A lone spectral candidate drops the THC objective: one pass covers it.
                if objective == "integrals" && matches!(candidate, Candidate::Spectral { .. }) {
                    continue;
                }
                let one = one_candidate(&spec, candidate);
                let canonical = canonical_spec(&one).unwrap();
                assert_eq!(canonical_spec(&canonical).unwrap(), canonical);
                let r = run(&Ctx::new(), &one);
                verify(&r);
                oracle::verify(&one, &r);
                let mut legacy = one;
                let a = legacy.task.active_space.as_mut().unwrap();
                a.diagnostic = None;
                a.construction = None;
                let original = run(&Ctx::new(), &legacy);
                assert_eq!(r.energy, original.energy);
                assert_eq!(r.correlation, original.correlation);
                assert_eq!(r.unc, original.unc);
                assert_eq!(history(&r).frame, history(&original).frame);
            }
        }
    }
}

#[test]
fn automatic_family_preserves_each_candidates_costs_and_actual_winner() {
    for method in ["RHF", "MP2"] {
        let mut spec = request(true);
        spec.method.method = method.into();
        let r = run(&Ctx::new(), &spec);
        verify(&r);
        let h = history(&r);
        let mut minimum = None;
        for (index, c) in h.candidates.iter().enumerate() {
            let one = run(&Ctx::new(), &one_candidate(&spec, c.candidate));
            assert_eq!(c.rows, history(&one).candidates[0].rows);
            assert_eq!(
                c.replacement_bound_ha,
                history(&one).candidates[0].replacement_bound_ha
            );
            for (row, cost) in c.rows.iter().enumerate() {
                let key = (cost.toffolis, cost.logical_qubits, cost.steps, index, row);
                minimum =
                    Some(minimum.map_or(key, |old: (u64, u64, u64, usize, usize)| old.min(key)));
            }
            if index == h.selected_candidate {
                assert_eq!(r.energy, one.energy);
                assert_eq!(r.resource, one.resource);
            }
        }
        let winner = minimum.unwrap();
        assert_eq!(
            (h.selected_candidate, h.selected_encoding),
            (winner.3, Some(winner.4))
        );
    }
}

#[test]
fn automatic_enclosed_selectors_cover_both_objectives_and_unrecompressed_factors() {
    for objective in ["factors", "integrals"] {
        for selector in ["window", "natural", "entropy", "avas"] {
            let mut spec = request(true);
            spec.mol.geom = "O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587".into();
            family(&mut spec).candidates = vec![
                Candidate::Spectral {
                    spectral_threshold: 0.02,
                },
                Candidate::Thc { rank: 7 },
                Candidate::Thc { rank: 28 },
            ];
            family(&mut spec).thc.as_mut().unwrap().objective = Some(if objective == "factors" {
                qemicore_common::schema::interaction_family::FitObjective::Factors
            } else {
                qemicore_common::schema::interaction_family::FitObjective::Integrals
            });
            let mut a = match selector {
                "avas" => json!({"selection":"avas","atomic_orbitals":["O p"]}),
                "entropy" => json!({"selection":"entropy"}),
                _ => json!({"selection":selector,"electrons":2,"orbitals":2}),
            };
            a["diagnostic"] = json!("enclosed");
            a["construction"] = json!("enclosed-hermitian");
            spec.task.active_space = Some(serde_json::from_value(a).unwrap());
            let bytes = plan(&spec, u64::MAX).unwrap().memory.required_bytes;
            let ctx = Ctx::new().with_memory_limit(bytes);
            let mut store = SqliteStore::in_memory().unwrap();
            let r = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
            verify(&r);
            assert_eq!(history(&r).candidates.len(), 3);
            if selector == "window" {
                assert!(
                    r.resource
                        .as_ref()
                        .unwrap()
                        .active_space
                        .as_ref()
                        .unwrap()
                        .bound
                        .as_ref()
                        .unwrap()
                        .retained_input
                        .as_ref()
                        .unwrap()
                        .actual_factors
                        > 4
                );
            }
            assert!(
                execute_cached(&ctx, &spec, Some(&mut store))
                    .unwrap()
                    .run
                    .cached
            );
            assert_eq!(ctx.memory().used(), 0);
        }
    }
}

#[test]
fn automatic_enclosed_cache_replays_losing_candidates_and_selected_source_controls() {
    let spec = request(true);
    let ctx = Ctx::new();
    let mut store = SqliteStore::in_memory().unwrap();
    let key = CacheKey::of(&spec).unwrap();
    let original = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
    verify(&original);
    assert!(
        execute_cached(&ctx, &spec, Some(&mut store))
            .unwrap()
            .run
            .cached
    );
    for index in 0..20 {
        let mut stale = original.clone();
        if index < 12 {
            let h = stale
                .factorization
                .as_mut()
                .unwrap()
                .interaction
                .as_mut()
                .unwrap()
                .family
                .as_mut()
                .unwrap();
            let c = &mut h.candidates[index / 4];
            match index % 4 {
                0 => c.payload_hash = "0".repeat(64),
                1 => c.retained_hash = "0".repeat(64),
                2 => c.rows[0].toffolis += 1,
                _ => c.replacement_bound_ha = qemicore_common::units::Energy::hartree(0.),
            }
        } else if index < 18 {
            let resource = stale.resource.as_mut().unwrap();
            match index {
                12 => resource.active_space.as_mut().unwrap().bound = None,
                13 => {
                    resource
                        .active_space
                        .as_mut()
                        .unwrap()
                        .bound
                        .as_mut()
                        .unwrap()
                        .retained_input
                        .as_mut()
                        .unwrap()
                        .full_frame_hash = "0".repeat(64);
                }
                14 => {
                    resource.encodings[0]
                        .sf_operator_bound
                        .as_mut()
                        .unwrap()
                        .operator_norm_upper_ha = 0.;
                }
                15 => {
                    resource.encodings[1]
                        .df_operator_bound
                        .as_mut()
                        .unwrap()
                        .rotation_bits = 7;
                }
                16 => {
                    resource.encodings[0]
                        .uniform_preparation
                        .as_mut()
                        .unwrap()
                        .enclosure
                        .as_mut()
                        .unwrap()
                        .root
                        .angle_bits = 7;
                }
                _ => resource.budget.as_mut().unwrap().terms.clear(),
            }
        } else {
            stale.run.numerical_convention =
                (index == 19).then(|| "older-occupied-frame-convention".into());
        }
        store.record(&key, &stale, None).unwrap();
        let r = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
        assert!(!r.run.cached, "mutation {index}");
        assert_eq!(r.resource, original.resource);
        assert_eq!(history(&r), history(&original));
        assert_eq!(ctx.memory().used(), 0);
    }
}

struct NthCancel(Ctx, &'static str, usize, std::sync::atomic::AtomicUsize);

#[derive(Default)]
struct References(std::sync::atomic::AtomicUsize);
impl ProgressSink for References {
    fn emit(&self, p: &Progress) {
        if p.stage.ends_with("/properties/reference")
            && matches!(p.detail, qemicore_common::ctx::Detail::Enter)
        {
            self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        }
    }
}

#[test]
fn automatic_enclosed_audits_replay_each_candidate_once_and_preserve_entries() {
    use qemicore_common::schema::cache::AuditOutcome;
    use qemicore_workflow::store::{Verification, execute_cached_verified};
    let spec = request(true);
    let bytes = plan(&spec, u64::MAX).unwrap().memory.required_bytes;
    let seen = Arc::new(References::default());
    let ctx = Ctx::new()
        .with_memory_limit(bytes)
        .with_progress(seen.clone());
    let mut store = SqliteStore::in_memory().unwrap();
    let key = CacheKey::of(&spec).unwrap();
    let original = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
    assert_eq!(seen.0.swap(0, std::sync::atomic::Ordering::SeqCst), 3);
    assert!(
        execute_cached(&ctx, &spec, Some(&mut store))
            .unwrap()
            .run
            .cached
    );
    assert_eq!(seen.0.swap(0, std::sync::atomic::Ordering::SeqCst), 3);
    for changed in [false, true] {
        let mut stored = original.clone();
        if changed {
            stored
                .factorization
                .as_mut()
                .unwrap()
                .interaction
                .as_mut()
                .unwrap()
                .family
                .as_mut()
                .unwrap()
                .candidates[1]
                .payload_hash = "0".repeat(64);
        }
        store.record(&key, &stored, None).unwrap();
        let before = store.lookup(&key).unwrap().unwrap().to_json().unwrap();
        let r = execute_cached_verified(&ctx, &spec, &mut store, Verification::default()).unwrap();
        assert_eq!(seen.0.swap(0, std::sync::atomic::Ordering::SeqCst), 3);
        assert_eq!(
            r.cache_audit.unwrap().outcome,
            if changed {
                AuditOutcome::Mismatch
            } else {
                AuditOutcome::Matched
            }
        );
        assert_eq!(r.status == Status::Fail, changed);
        assert_eq!(
            store.lookup(&key).unwrap().unwrap().to_json().unwrap(),
            before
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}

impl ProgressSink for NthCancel {
    fn emit(&self, p: &Progress) {
        if p.stage.ends_with(self.1)
            && self.3.fetch_add(1, std::sync::atomic::Ordering::SeqCst) + 1 == self.2
        {
            self.0.cancel_token().cancel();
        }
    }
}

#[test]
fn automatic_enclosed_exact_short_occupied_and_later_candidate_cancellation() {
    let spec = request(true);
    let bytes = plan(&spec, u64::MAX).unwrap().memory.required_bytes;
    let ctx = Ctx::new().with_memory_limit(bytes);
    let mut store = SqliteStore::in_memory().unwrap();
    verify(&execute_cached(&ctx, &spec, Some(&mut store)).unwrap());
    assert!(
        execute_cached(&ctx, &spec, Some(&mut store))
            .unwrap()
            .run
            .cached
    );
    let held = ctx.reserve_memory(1).unwrap();
    assert_eq!(
        execute_cached(&ctx, &spec, Some(&mut NoLookup))
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    drop(held);
    assert_eq!(
        execute_cached(
            &Ctx::new().with_memory_limit(bytes - 1),
            &spec,
            Some(&mut NoLookup)
        )
        .unwrap_err()
        .code(),
        "MEM_EXCEEDED"
    );
    for stage in [
        "retained_enclosure_construct",
        "retained_enclosure_compare",
        "retained_enclosure_publish",
        "retained_encoding_bind",
        "sf_enclosure_validate",
        "df_enclosure_validate",
        "uniform_enclosure_publish",
        "retained_thc_enclosure_binding",
        "thc_preparation_enclosure_binding_publish",
    ] {
        let ctx = Ctx::new();
        let live = ctx.clone().with_progress(Arc::new(NthCancel(
            ctx.clone(),
            stage,
            if stage == "uniform_enclosure_publish" {
                3
            } else {
                2
            },
            std::sync::atomic::AtomicUsize::new(0),
        )));
        match execute_cached(&live, &spec, Some(&mut NoLookup)) {
            Err(e) => assert_eq!(e.code(), "CANCELLED", "{stage}"),
            Ok(r) => {
                assert_eq!(r.status, Status::Fail, "{stage}");
                assert_eq!(r.error.unwrap().code(), "CANCELLED");
                assert!(r.resource.is_none() && r.factorization.is_none());
            }
        }
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn automatic_enclosed_complete_history_and_unmet_provider_allowance_are_preserved() {
    let mut spec = request(false);
    family(&mut spec).candidates = (0..128)
        .map(|i| Candidate::Spectral {
            spectral_threshold: f64::from(i) * 0.0001,
        })
        .collect();
    family(&mut spec).thc = None;
    spec.task.encoding.as_mut().unwrap().thc_rotation_precision = None;
    let bytes = plan(&spec, u64::MAX).unwrap().memory.required_bytes;
    let ctx = Ctx::new().with_memory_limit(bytes);
    let mut store = SqliteStore::in_memory().unwrap();
    let r = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
    verify(&r);
    assert_eq!(history(&r).candidates.len(), 128);
    assert!(
        execute_cached(&ctx, &spec, Some(&mut store))
            .unwrap()
            .run
            .cached
    );
    let mut spec = request(true);
    family(&mut spec).replacement_target_ha = qemicore_common::units::Energy::hartree(1e-30);
    let e = spec.task.encoding.as_mut().unwrap();
    e.coefficient_bits = Some(64);
    e.rotation_bits = Some(64);
    let expected = run(&Ctx::new(), &spec);
    verify(&expected);
    assert!(!history(&expected).provider_met);
    assert_eq!(
        history(&expected).outcome,
        qemicore_common::schema::interaction_family::report::Outcome::UnmetAllowance
    );
    for workers in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap();
        let r = pool.install(|| run(&Ctx::new(), &spec));
        assert_eq!(r.resource, expected.resource);
        assert_eq!(history(&r), history(&expected));
    }
}

#[test]
fn automatic_enclosed_allocation_admission_preserves_legacy_and_strict_refusals() {
    for controls in [
        json!({"sf_allocation":{"algorithm_target_ha":100.,"min_bits":8,"max_bits":8}}),
        json!({"df_allocation":{"algorithm_target_ha":100.,"thresholds_ha":[0.],"min_bits":8,"max_bits":8,"min_rotation_bits":8,"max_rotation_bits":8}}),
        json!({"thc_allocation":{"algorithm_target_ha":100.,"coefficient_bits":[8,8],"rotation_bits":[8,8],"preparation_bits":[8,8]}}),
    ] {
        let mut spec = request(false);
        spec.task.encoding = Some(serde_json::from_value(controls).unwrap());
        assert!(canonical_spec(&spec).is_ok());
        let enclosed = run(&Ctx::new(), &spec);
        assert!(history(&enclosed).allocation.is_some());
        let a = spec.task.active_space.as_mut().unwrap();
        a.diagnostic = None;
        a.construction = None;
        assert_eq!(history(&run(&Ctx::new(), &spec)).candidates.len(), 3);
    }
    let mut spec = request(true);
    family(&mut spec).candidates = vec![Candidate::Spectral {
        spectral_threshold: 0.02,
    }];
    family(&mut spec).thc = None;
    assert!(canonical_spec(&spec).is_err());
    let mut spec = request(false);
    family(&mut spec)
        .candidates
        .push(Candidate::Thc { rank: 65 });
    assert!(plan(&spec, u64::MAX).is_err());
    spec = request(false);
    spec.engine.linear_dependency_threshold = Some(10.);
    let r = execute_cached(&Ctx::new(), &spec, Some(&mut NoLookup)).unwrap();
    assert_eq!(r.status, Status::Fail);
    assert!(r.resource.is_none() && r.factorization.is_none());
}
