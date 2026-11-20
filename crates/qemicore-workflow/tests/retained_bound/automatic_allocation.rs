//! Automatic eligibility, complete candidate searches and pre-selection joint binding.
use super::automatic::{family, history};
use super::*;
use qemicore_common::schema::{
    interaction_family::{
        Candidate,
        report::{AllocationEligibility as E, Encoding, Outcome},
    },
    joint_allocation::Representation,
};

fn request(mask: u8, prepared: bool, joint: bool, target: f64) -> JobSpec {
    let mut spec = automatic::request(false);
    spec.task.encoding = allocation::request(&spectral(), mask, prepared, joint, target)
        .task
        .encoding;
    spec
}
fn flag(encoding: Encoding) -> u8 {
    match encoding {
        Encoding::SingleFactorization => 1,
        Encoding::DoubleFactorization => 2,
        Encoding::TensorHypercontraction => 4,
    }
}
fn check(r: &CalcResult, mask: u8) {
    verify(r);
    let h = history(r);
    let p = h.allocation.unwrap();
    assert_eq!(p.requested, [mask & 1 != 0, mask & 2 != 0, mask & 4 != 0]);
    let mut best = None;
    for (candidate, c) in h.candidates.iter().enumerate() {
        for (index, row) in c.rows.iter().enumerate() {
            if mask & flag(row.encoding) == 0 {
                assert_eq!(row.allocation, Some(E::Reference));
            } else {
                assert!(matches!(row.allocation, Some(E::Feasible | E::Exhausted)));
            }
            if row.allocation == Some(E::Feasible) && c.provider_met {
                let key = (
                    row.toffolis,
                    row.logical_qubits,
                    row.steps,
                    candidate,
                    index,
                );
                best = Some(best.map_or(key, |old: (u64, u64, u64, usize, usize)| old.min(key)));
            }
        }
        if c.best_row.is_none() {
            assert!(c.rows.iter().all(|r| r.allocation != Some(E::Feasible)));
        }
    }
    if let Some(b) = best {
        assert_eq!(h.outcome, Outcome::Met);
        assert_eq!(
            (h.selected_candidate, h.selected_encoding),
            (b.3, Some(b.4))
        );
    }
}

#[test]
fn automatic_allocations_bind_actual_molecular_candidates_and_exclude_references() {
    for (mask, prepared, joint) in [
        (1, false, false),
        (2, false, false),
        (3, false, false),
        (4, false, false),
        (6, false, false),
        (7, true, true),
    ] {
        let spec = request(mask, prepared, joint, 10000.);
        let canonical = canonical_spec(&spec).unwrap();
        assert_eq!(canonical_spec(&canonical).unwrap(), canonical);
        let r = run(&Ctx::new(), &spec);
        check(&r, mask);
        oracle::verify(&spec, &r);
        let mut selected = spec.clone();
        family(&mut selected).candidates =
            vec![history(&r).candidates[history(&r).selected_candidate].candidate];
        if matches!(
            family(&mut selected).candidates[0],
            Candidate::Spectral { .. }
        ) {
            family(&mut selected).thc = None;
            let e = selected.task.encoding.as_mut().unwrap();
            e.thc_allocation = None;
        }
        let one = run(&Ctx::new(), &selected);
        assert_eq!(one.energy, r.energy);
        assert_eq!(
            one.resource.as_ref().unwrap().encodings,
            r.resource.as_ref().unwrap().encodings
        );
        allocation::checks::check(
            &one,
            if matches!(
                history(&one).candidates[0].candidate,
                Candidate::Spectral { .. }
            ) {
                mask & 3
            } else {
                mask
            },
        );
    }
}

#[test]
fn automatic_joint_all_subsets_bind_before_selection_and_missing_thc_is_unavailable() {
    for mask in 1..=7 {
        let spec = request(mask, true, true, 10000.);
        let r = run(&Ctx::new(), &spec);
        check(&r, mask);
        for c in &history(&r).candidates {
            let mut one = spec.clone();
            family(&mut one).candidates = vec![c.candidate];
            let spectral = matches!(c.candidate, Candidate::Spectral { .. });
            if spectral {
                family(&mut one).thc = None;
                one.task.encoding.as_mut().unwrap().thc_allocation = None;
                if mask == 4 {
                    one.task.encoding.as_mut().unwrap().joint_allocation = None;
                }
            }
            let single = run(&Ctx::new(), &one);
            let rows = &history(&single).candidates[0].rows;
            assert_eq!(c.rows.len(), rows.len());
            for (actual, expected) in c.rows.iter().zip(rows) {
                assert_eq!(
                    (actual.toffolis, actual.steps, actual.rank),
                    (expected.toffolis, expected.steps, expected.rank)
                );
                if mask != 4 || !spectral {
                    assert_eq!(actual.allocation, expected.allocation);
                }
            }
        }
        let joint = r
            .resource
            .as_ref()
            .unwrap()
            .joint_allocation
            .as_ref()
            .unwrap();
        assert_eq!(joint.families.len(), mask.count_ones() as usize);
        let spectral = matches!(
            history(&r).candidates[history(&r).selected_candidate].candidate,
            Candidate::Spectral { .. }
        );
        for f in &joint.families {
            assert_eq!(
                f.unavailable,
                spectral && f.representation == Representation::Thc
            );
            if f.unavailable {
                assert!(f.counts.is_none() && f.candidate.is_none() && f.rank_index.is_none());
            }
        }
    }
}

#[test]
fn automatic_exhaustion_never_promotes_reference_rows_to_allocation_success() {
    for mask in 1..=7 {
        let spec = request(mask, true, true, 1e-30);
        let r = run(&Ctx::new(), &spec);
        check(&r, mask);
        let h = history(&r);
        assert_eq!(h.outcome, Outcome::NoCostableEncoding);
        assert!(h.selected_encoding.is_none());
        for c in &h.candidates {
            assert!(c.best_row.is_none());
            assert!(c.rows.iter().all(|r| r.allocation != Some(E::Feasible)));
        }
        assert!(
            r.resource
                .as_ref()
                .unwrap()
                .joint_allocation
                .as_ref()
                .unwrap()
                .selected
                .is_none()
        );
        assert!(
            r.warnings
                .iter()
                .any(|w| w.code == "INTERACTION_FAMILY_UNMET")
        );
    }
}

#[test]
fn automatic_allocation_exact_short_occupied_and_joint_cancellation() {
    let spec = request(7, true, true, 10000.);
    let bytes = plan(&spec, u64::MAX).unwrap().memory.required_bytes;
    let ctx = Ctx::new().with_memory_limit(bytes);
    let mut store = SqliteStore::in_memory().unwrap();
    check(&execute_cached(&ctx, &spec, Some(&mut store)).unwrap(), 7);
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
    let cancelled = Ctx::new();
    let live = cancelled.clone().with_progress(Arc::new(CancelJoint(
        cancelled.clone(),
        std::sync::atomic::AtomicUsize::new(0),
    )));
    let result = execute_cached(&live, &spec, Some(&mut NoLookup));
    match result {
        Err(e) => assert_eq!(e.code(), "CANCELLED"),
        Ok(r) => {
            assert_eq!(r.status, Status::Fail);
            assert!(r.resource.is_none());
        }
    }
    assert_eq!(cancelled.memory().used(), 0);
}
struct CancelJoint(Ctx, std::sync::atomic::AtomicUsize);
impl ProgressSink for CancelJoint {
    fn emit(&self, p: &Progress) {
        if p.stage.ends_with("joint-allocation-workflow-publish")
            && self.1.fetch_add(1, std::sync::atomic::Ordering::SeqCst) == 1
        {
            self.0.cancel_token().cancel();
        }
    }
}

#[test]
fn automatic_empty_df_reference_preserves_exhausted_search_not_unavailable_provider() {
    let mut spec = request(2, true, true, 10000.);
    family(&mut spec).cholesky_threshold = 1000.;
    family(&mut spec).candidates = vec![
        Candidate::Spectral {
            spectral_threshold: 0.,
        },
        Candidate::Spectral {
            spectral_threshold: 0.02,
        },
    ];
    family(&mut spec).thc = None;
    let r = run(&Ctx::new(), &spec);
    check(&r, 2);
    assert_eq!(history(&r).outcome, Outcome::NoCostableEncoding);
    let resource = r.resource.as_ref().unwrap();
    let search = resource.df_enclosed_allocation.as_ref().unwrap();
    assert!(search.selected.is_none());
    assert!(
        search
            .candidates
            .iter()
            .all(|c| c.outcome == "no_retained_factors")
    );
    let joint = resource.joint_allocation.as_ref().unwrap();
    assert!(joint.selected.is_none());
    assert_eq!(joint.families.len(), 1);
    assert!(!joint.families[0].unavailable);
}

#[test]
fn automatic_allocation_policy_and_losing_eligibility_cache_mutations_require_replay() {
    let spec = request(7, true, true, 10000.);
    let ctx = Ctx::new();
    let mut store = SqliteStore::in_memory().unwrap();
    let original = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
    let key = CacheKey::of(&spec).unwrap();
    for i in 0..11 {
        let mut stale = original.clone();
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
        match i {
            0 => h.allocation = None,
            1 => h.allocation.as_mut().unwrap().joint = false,
            2 => h.allocation.as_mut().unwrap().requested[2] = false,
            3..=5 => h.candidates[i - 3].rows[0].allocation = Some(E::Reference),
            6 => h.selected_encoding = None,
            7 => {
                stale
                    .resource
                    .as_mut()
                    .unwrap()
                    .joint_allocation
                    .as_mut()
                    .unwrap()
                    .families[0]
                    .unavailable = true;
            }
            8 => stale.resource.as_mut().unwrap().joint_allocation = None,
            9 => stale.run.numerical_convention = None,
            _ => stale.run.numerical_convention = Some("older-occupied-frame-convention".into()),
        }
        store.record(&key, &stale, None).unwrap();
        let fresh = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
        assert!(!fresh.run.cached, "mutation {i}");
        assert_eq!(fresh.resource, original.resource);
        assert_eq!(history(&fresh), history(&original));
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn automatic_allocation_selectors_objectives_and_unrecompressed_sources_fit_the_plan() {
    for objective in [
        qemicore_common::schema::interaction_family::FitObjective::Factors,
        qemicore_common::schema::interaction_family::FitObjective::Integrals,
    ] {
        for selector in ["window", "natural", "entropy", "avas"] {
            let mut spec = request(7, true, true, 100_000.);
            spec.mol.geom = "O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587".into();
            family(&mut spec).candidates = vec![
                Candidate::Spectral {
                    spectral_threshold: 0.02,
                },
                Candidate::Thc { rank: 7 },
                Candidate::Thc { rank: 28 },
            ];
            family(&mut spec).thc.as_mut().unwrap().objective = Some(objective);
            spec.task
                .encoding
                .as_mut()
                .unwrap()
                .sf_allocation
                .as_mut()
                .unwrap()
                .max_rank = Some(2);
            let mut active = match selector {
                "avas" => json!({"selection":"avas","atomic_orbitals":["O p"]}),
                "entropy" => json!({"selection":"entropy"}),
                _ => json!({"selection":selector,"electrons":2,"orbitals":2}),
            };
            active["diagnostic"] = json!("enclosed");
            active["construction"] = json!("enclosed-hermitian");
            spec.task.active_space = Some(serde_json::from_value(active).unwrap());
            let bytes = plan(&spec, u64::MAX).unwrap().memory.required_bytes;
            let ctx = Ctx::new().with_memory_limit(bytes);
            let mut store = SqliteStore::in_memory().unwrap();
            let r = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
            check(&r, 7);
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
fn automatic_allocation_legacy_classical_identity_and_wide_controls() {
    for method in ["RHF", "MP2"] {
        let mut spec = request(7, true, true, 10000.);
        spec.method.method = method.into();
        let mut single = spec.clone();
        family(&mut single).candidates = vec![Candidate::Thc { rank: 3 }];
        let r = run(&Ctx::new(), &single);
        let mut legacy = single.clone();
        let a = legacy.task.active_space.as_mut().unwrap();
        a.diagnostic = None;
        a.construction = None;
        let old = run(&Ctx::new(), &legacy);
        assert!(history(&old).allocation.is_none());
        assert!(
            history(&old)
                .candidates
                .iter()
                .flat_map(|c| &c.rows)
                .all(|r| r.allocation.is_none())
        );
        assert_eq!(r.energy, old.energy);
        assert_eq!(r.correlation, old.correlation);
        assert_eq!(r.unc, old.unc);
    }
    let mut spec = request(7, true, true, 10000.);
    let e = spec.task.encoding.as_mut().unwrap();
    let sf = e.sf_allocation.as_mut().unwrap();
    sf.min_bits = Some(64);
    sf.max_bits = Some(64);
    let df = e.df_allocation.as_mut().unwrap();
    df.min_bits = Some(64);
    df.max_bits = Some(64);
    df.min_rotation_bits = Some(64);
    df.max_rotation_bits = Some(64);
    let thc = e.thc_allocation.as_mut().unwrap();
    thc.coefficient_bits = [64, 64];
    thc.rotation_bits = [64, 64];
    let expected = run(&Ctx::new(), &spec);
    check(&expected, 7);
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
fn automatic_allocation_large_histories_and_unsupported_controls() {
    let mut spec = request(2, true, false, 10000.);
    let df = spec
        .task
        .encoding
        .as_mut()
        .unwrap()
        .df_allocation
        .as_mut()
        .unwrap();
    df.thresholds_ha = (0..128)
        .map(|i| qemicore_common::units::Energy::hartree(f64::from(i) * 0.001))
        .collect();
    let bytes = plan(&spec, u64::MAX).unwrap().memory.required_bytes;
    let ctx = Ctx::new().with_memory_limit(bytes);
    let mut store = SqliteStore::in_memory().unwrap();
    let r = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
    check(&r, 2);
    assert_eq!(
        r.resource
            .as_ref()
            .unwrap()
            .df_enclosed_allocation
            .as_ref()
            .unwrap()
            .candidates
            .len(),
        128 * 2 * 2 * 2 * 2
    );
    assert!(
        execute_cached(&ctx, &spec, Some(&mut store))
            .unwrap()
            .run
            .cached
    );
    for controls in [
        json!({"thc_allocation":{"algorithm_target_ha":1.,"coefficient_bits":[8,8],"rotation_bits":[8,8],"preparation_bits":[8,8],"rank_window":[2,3]}}),
        json!({"sf_allocation":{"algorithm_target_ha":1.},"thc_allocation":{"algorithm_target_ha":1.,"coefficient_bits":[8,8],"rotation_bits":[8,8],"preparation_bits":[8,8]}}),
        json!({"df_allocation":{"algorithm_target_ha":1.,"thresholds_ha":[0.]}}),
    ] {
        let mut refused = request(7, true, true, 10000.);
        refused.task.encoding = Some(serde_json::from_value(controls).unwrap());
        assert!(canonical_spec(&refused).is_err());
        assert!(execute_cached(&Ctx::new(), &refused, Some(&mut NoLookup)).is_err());
    }
}

#[derive(Default)]
struct JointCount(std::sync::atomic::AtomicUsize);
impl ProgressSink for JointCount {
    fn emit(&self, p: &Progress) {
        if p.stage.ends_with("joint-allocation-workflow-publish") {
            self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        }
    }
}

#[test]
fn automatic_allocation_audits_finalize_each_candidate_once_and_preserve_stored_entries() {
    use qemicore_common::schema::cache::AuditOutcome;
    use qemicore_workflow::store::{Verification, execute_cached_verified};
    let spec = request(7, true, true, 10000.);
    let seen = Arc::new(JointCount::default());
    let bytes = plan(&spec, u64::MAX).unwrap().memory.required_bytes;
    let ctx = Ctx::new()
        .with_memory_limit(bytes)
        .with_progress(seen.clone());
    let mut store = SqliteStore::in_memory().unwrap();
    let key = CacheKey::of(&spec).unwrap();
    let expected = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
    assert_eq!(seen.0.swap(0, std::sync::atomic::Ordering::SeqCst), 3);
    assert!(
        execute_cached(&ctx, &spec, Some(&mut store))
            .unwrap()
            .run
            .cached
    );
    assert_eq!(seen.0.swap(0, std::sync::atomic::Ordering::SeqCst), 3);
    for changed in [false, true] {
        let mut stored = expected.clone();
        if changed {
            let h = stored
                .factorization
                .as_mut()
                .unwrap()
                .interaction
                .as_mut()
                .unwrap()
                .family
                .as_mut()
                .unwrap();
            let losing = (h.selected_candidate + 1) % h.candidates.len();
            h.candidates[losing].rows[0].allocation = Some(E::Exhausted);
        }
        store.record(&key, &stored, None).unwrap();
        let fresh =
            execute_cached_verified(&ctx, &spec, &mut store, Verification::default()).unwrap();
        assert_eq!(seen.0.swap(0, std::sync::atomic::Ordering::SeqCst), 3);
        assert_eq!(
            fresh.cache_audit.as_ref().unwrap().outcome,
            if changed {
                AuditOutcome::Mismatch
            } else {
                AuditOutcome::Matched
            }
        );
        assert_eq!(fresh.resource, expected.resource);
        assert_eq!(history(&fresh), history(&expected));
        assert_eq!(
            history(&store.lookup(&key).unwrap().unwrap()),
            history(&stored)
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}
