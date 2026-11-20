//! Retained original-source allocation, actual winners and complete replay.
use super::*;
use qemicore_common::schema::{result::EncodingInfo, thc_allocation::Report};

#[path = "allocation_checks.rs"]
pub(super) mod checks;

#[test]
fn retained_allocation_matches_independent_molecular_candidate_replay() {
    for provider in [spectral(), thc(2, false), {
        let mut p = thc(3, false);
        p["objective"] = json!("integrals");
        p
    }] {
        let mask = if provider["kind"] == "thc" { 7 } else { 3 };
        for prepared in [false, true] {
            let mut spec = request(&provider, mask & 3, prepared, false, 10000.);
            if prepared {
                spec = request(&provider, mask, true, true, 10000.);
            }
            let r = run(&Ctx::new(), &spec);
            checks::check(&r, if prepared { mask } else { mask & 3 });
            oracle::verify(&spec, &r);
        }
    }
}

pub(super) fn request(
    provider: &Value,
    mask: u8,
    prepared: bool,
    joint: bool,
    target: f64,
) -> JobSpec {
    let mut spec = job(provider);
    let p = json!({"min_root_bits":7,"max_root_bits":8,"min_conditional_bits":7,"max_conditional_bits":8});
    let mut e = json!({"coefficient_bits":8,"rotation_bits":8});
    if joint {
        e["joint_allocation"] = json!(true);
    }
    if mask & 1 != 0 {
        e["sf_allocation"] = json!({"algorithm_target_ha":target,"min_bits":7,"max_bits":8});
        if prepared {
            e["sf_allocation"]["uniform_preparation"] = p.clone();
        }
    }
    if mask & 2 != 0 {
        e["df_allocation"] = json!({"algorithm_target_ha":target,"thresholds_ha":[0.,0.1,1000.],
            "min_bits":7,"max_bits":8,"min_rotation_bits":7,"max_rotation_bits":8});
        if prepared {
            e["df_allocation"]["uniform_preparation"] = p;
        }
    }
    if mask & 4 != 0 {
        e["thc_allocation"] = json!({"algorithm_target_ha":target,"coefficient_bits":[7,8],"rotation_bits":[7,8],"preparation_bits":[7,8]});
    }
    spec.task.encoding = Some(serde_json::from_value(e).unwrap());
    spec
}

fn row<'a>(r: &'a CalcResult, name: &str) -> &'a EncodingInfo {
    r.resource
        .as_ref()
        .unwrap()
        .encodings
        .iter()
        .find(|r| r.encoding == name)
        .unwrap()
}

#[test]
fn retained_allocation_refuses_unbound_controls_and_excessive_histories() {
    let base = request(&thc(3, false), 7, true, true, 10000.);
    for extra in [
        json!({"df_allocation":{"algorithm_target_ha":1.,"thresholds_ha":[0.]}}),
        json!({"df_rotation_precision":false,"df_allocation":{"algorithm_target_ha":1.,"thresholds_ha":[0.],"min_rotation_bits":8,"max_rotation_bits":8}}),
        json!({"thc_allocation":{"algorithm_target_ha":1.,"coefficient_bits":[8,8],"rotation_bits":[8,8],"preparation_bits":[8,8],"rank_window":[2,3]}}),
        json!({"sf_allocation":{"algorithm_target_ha":1.},"thc_allocation":{"algorithm_target_ha":1.,"coefficient_bits":[8,8],"rotation_bits":[8,8],"preparation_bits":[8,8]}}),
    ] {
        let mut spec = base.clone();
        spec.task.encoding = Some(serde_json::from_value(extra).unwrap());
        assert!(canonical_spec(&spec).is_err());
        assert!(execute_cached(&Ctx::new(), &spec, Some(&mut NoLookup)).is_err());
    }
    let mut oversized = base;
    let s = oversized
        .task
        .encoding
        .as_mut()
        .unwrap()
        .df_allocation
        .as_mut()
        .unwrap();
    s.min_bits = Some(1);
    s.max_bits = Some(64);
    s.min_rotation_bits = Some(3);
    s.max_rotation_bits = Some(64);
    assert!(plan(&oversized, u64::MAX).is_err());
    assert!(execute_cached(&Ctx::new(), &oversized, Some(&mut NoLookup)).is_err());
}

#[test]
fn retained_allocators_preserve_classical_sources_and_unallocated_rows() {
    for provider in [spectral(), thc(2, false), thc(3, true)] {
        for method in ["RHF", "MP2"] {
            let mut baseline = request(&provider, 0, false, false, 10000.);
            baseline.method.method = method.into();
            let original = run(&Ctx::new(), &baseline);
            for mask in 1..=if provider["kind"] == "thc" { 4 } else { 2 } {
                if mask == 3 {
                    continue;
                }
                for prepared in [false, true] {
                    let mut spec = request(&provider, mask, prepared, false, 10000.);
                    spec.method.method = method.into();
                    let canonical = canonical_spec(&spec).unwrap();
                    assert_eq!(canonical_spec(&canonical).unwrap(), canonical);
                    assert_eq!(
                        CacheKey::of(&canonical).unwrap(),
                        CacheKey::of(&spec).unwrap()
                    );
                    let r = run(&Ctx::new(), &spec);
                    checks::check(&r, mask);
                    assert_eq!(r.energy, original.energy);
                    assert_eq!(r.unc, original.unc);
                    assert_eq!(r.correlation, original.correlation);
                    assert_eq!(
                        r.resource.as_ref().unwrap().active_space,
                        original.resource.as_ref().unwrap().active_space
                    );
                    assert_eq!(
                        r.resource.as_ref().unwrap().budget,
                        original.resource.as_ref().unwrap().budget
                    );
                    for (bit, name) in [
                        (1, "single-factorization"),
                        (2, "double-factorization"),
                        (4, "tensor-hypercontraction"),
                    ] {
                        if mask & bit == 0 && (bit != 4 || provider["kind"] == "thc") {
                            assert_eq!(row(&r, name), row(&original, name));
                        }
                    }
                    let a = spec.task.active_space.as_mut().unwrap();
                    a.diagnostic = None;
                    a.construction = None;
                    assert_eq!(run(&Ctx::new(), &spec).energy, r.energy);
                }
            }
        }
    }
}

#[test]
fn retained_joint_all_subsets_preserve_independent_histories_and_winners() {
    for provider in [spectral(), thc(2, false), thc(3, true)] {
        let families = if provider["kind"] == "thc" { 7 } else { 3 };
        // A single-family reference depends on the provider and its bit alone.
        let alone: Vec<_> = [1, 2, 4]
            .into_iter()
            .filter(|&bit| families & bit != 0)
            .map(|bit| run(&Ctx::new(), &request(&provider, bit, true, false, 10000.)))
            .collect();
        for mask in 1..=families {
            let spec = request(&provider, mask, true, true, 10000.);
            let r = run(&Ctx::new(), &spec);
            checks::check(&r, mask);
            let rows = [
                (1, "single-factorization"),
                (2, "double-factorization"),
                (4, "tensor-hypercontraction"),
            ];
            for (independent, (bit, name)) in alone.iter().zip(rows) {
                if mask & bit != 0 {
                    assert_eq!(row(&r, name), row(independent, name));
                    if bit == 2 {
                        assert_eq!(
                            r.resource.as_ref().unwrap().df_enclosed_allocation,
                            independent
                                .resource
                                .as_ref()
                                .unwrap()
                                .df_enclosed_allocation
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn retained_allocation_selectors_objectives_and_unrecompressed_admission() {
    for mut provider in [spectral(), thc(28, false), thc(28, true)] {
        let mask = if provider["kind"] == "thc" { 7 } else { 3 };
        if mask == 7 {
            provider["objective"] = json!("integrals");
        }
        for selector in ["window", "natural", "entropy", "avas"] {
            let mut spec = request(&provider, mask, true, true, 100_000.);
            spec.mol.geom = "O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587".into();
            let mut a = match selector {
                "avas" => json!({"selection":"avas","atomic_orbitals":["O p"]}),
                "entropy" => json!({"selection":"entropy"}),
                _ => json!({"selection":selector,"electrons":2,"orbitals":2}),
            };
            a["diagnostic"] = json!("enclosed");
            a["construction"] = json!("enclosed-hermitian");
            spec.task.active_space = Some(serde_json::from_value(a).unwrap());
            narrow(&mut spec);
            let bytes = plan(&spec, u64::MAX).unwrap().memory.required_bytes;
            let ctx = Ctx::new().with_memory_limit(bytes);
            let mut store = SqliteStore::in_memory().unwrap();
            let r = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
            checks::check(&r, mask);
            if selector == "window" {
                assert!(
                    row(&r, "single-factorization")
                        .sf_enclosed_allocation
                        .as_ref()
                        .unwrap()
                        .reference_factors
                        > 4
                );
            }
            let cached = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
            assert!(cached.run.cached);
            assert_eq!(r.resource, cached.resource);
            assert_eq!(ctx.memory().used(), 0);
        }
    }
}

fn narrow(spec: &mut JobSpec) {
    let e = spec.task.encoding.as_mut().unwrap();
    if let Some(s) = &mut e.sf_allocation {
        s.min_bits = Some(8);
        s.max_bits = Some(8);
        if let Some(p) = &mut s.uniform_preparation {
            p.min_root_bits = 8;
            p.min_conditional_bits = 8;
        }
    }
    if let Some(s) = &mut e.df_allocation {
        s.min_bits = Some(8);
        s.max_bits = Some(8);
        s.min_rotation_bits = Some(8);
        s.max_rotation_bits = Some(8);
        if let Some(p) = &mut s.uniform_preparation {
            p.min_root_bits = 8;
            p.min_conditional_bits = 8;
        }
    }
    if let Some(s) = &mut e.thc_allocation {
        s.coefficient_bits = [8, 8];
        s.rotation_bits = [8, 8];
        s.preparation_bits = [8, 8];
    }
}

#[test]
fn retained_allocation_exhaustion_and_wide_controls_do_not_invent_success() {
    for provider in [spectral(), thc(3, true)] {
        let mask = if provider["kind"] == "thc" { 7 } else { 3 };
        let mut spec = request(&provider, mask, true, true, 1e-30);
        let r = run(&Ctx::new(), &spec);
        checks::check(&r, mask);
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
                .any(|w| w.code == "JOINT_ALLOCATION_TARGET_NOT_REACHED")
        );
        spec = request(&provider, mask, true, true, 10000.);
        let e = spec.task.encoding.as_mut().unwrap();
        if let Some(s) = &mut e.sf_allocation {
            s.min_bits = Some(64);
            s.max_bits = Some(64);
        }
        if let Some(s) = &mut e.df_allocation {
            s.min_bits = Some(64);
            s.max_bits = Some(64);
            s.min_rotation_bits = Some(64);
            s.max_rotation_bits = Some(64);
        }
        if let Some(s) = &mut e.thc_allocation {
            s.coefficient_bits = [64, 64];
            s.rotation_bits = [64, 64];
        }
        let expected = run(&Ctx::new(), &spec);
        checks::check(&expected, mask);
        for n in [1, 2, 8] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(n)
                .build()
                .unwrap();
            assert_eq!(
                pool.install(|| run(&Ctx::new(), &spec)).resource,
                expected.resource
            );
        }
    }
}

#[test]
fn retained_allocation_exact_short_occupied_and_live_cancellation_before_lookup() {
    let spec = request(&thc(3, true), 7, true, true, 10000.);
    let bytes = plan(&spec, u64::MAX).unwrap().memory.required_bytes;
    let ctx = Ctx::new().with_memory_limit(bytes);
    let mut store = SqliteStore::in_memory().unwrap();
    checks::check(&execute_cached(&ctx, &spec, Some(&mut store)).unwrap(), 7);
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
        "sf_enclosed_allocation_validate",
        "sf_enclosed_allocation_rank",
        "sf_enclosed_allocation_preparation",
        "sf_enclosed_allocation_selected",
        "sf_enclosed_allocation_publish",
        "df_enclosed_job_validate",
        "df_enclosed_job_selected",
        "df_enclosed_job_publish",
        "df_enclosed_job_binding",
        "thc_enclosed_allocation_validate",
        "thc_enclosed_allocation_operator",
        "thc_enclosed_allocation_binding",
        "thc_enclosed_allocation_binding_publish",
        "joint-enclosed-validate",
        "joint-enclosed-bind",
        "joint-enclosed-families",
        "joint-allocation-workflow-publish",
    ] {
        let ctx = Ctx::new();
        let live = ctx
            .clone()
            .with_progress(Arc::new(Cancel(ctx.clone(), stage)));
        match execute_cached(&live, &spec, Some(&mut NoLookup)) {
            Err(e) => assert_eq!(e.code(), "CANCELLED", "{stage}"),
            Ok(r) => {
                assert_eq!(r.status, Status::Fail, "{stage}");
                assert_eq!(r.error.unwrap().code(), "CANCELLED");
                assert!(r.resource.is_none());
            }
        }
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn retained_allocation_replays_mutated_histories_controls_and_joint_decisions() {
    for provider in [spectral(), thc(3, true)] {
        let mask = if provider["kind"] == "thc" { 7 } else { 3 };
        let spec = request(&provider, mask, true, true, 10000.);
        let ctx = Ctx::new();
        let mut store = SqliteStore::in_memory().unwrap();
        let key = CacheKey::of(&spec).unwrap();
        let original = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
        checks::check(&original, mask);
        assert!(
            execute_cached(&ctx, &spec, Some(&mut store))
                .unwrap()
                .run
                .cached
        );
        for (path, value) in mutations(mask) {
            let mut value_json = serde_json::to_value(&original).unwrap();
            *value_json.pointer_mut(path).unwrap() = value;
            let stale = serde_json::from_value(value_json).unwrap();
            store.record(&key, &stale, None).unwrap();
            let r = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
            assert!(!r.run.cached, "{path}");
            assert_eq!(r.resource, original.resource);
            assert_eq!(ctx.memory().used(), 0);
        }
    }
}

fn mutations(mask: u8) -> Vec<(&'static str, Value)> {
    let mut values = vec![
        ("/resource/encodings/0/sf_enclosed_allocation", Value::Null),
        (
            "/resource/encodings/0/sf_enclosed_allocation/selected",
            Value::Null,
        ),
        (
            "/resource/encodings/0/sf_enclosed_allocation/prior_bound_ha",
            json!(0.),
        ),
        (
            "/resource/encodings/0/sf_enclosed_allocation/candidates/0/operator_norm_upper_ha",
            json!(0.),
        ),
        (
            "/resource/encodings/0/sf_enclosed_allocation/candidates/0/uniform_preparation/root/angle_bits",
            json!(1),
        ),
        (
            "/resource/encodings/0/sf_enclosed_allocation/reference_factors",
            json!(1000),
        ),
        ("/resource/df_enclosed_allocation", Value::Null),
        ("/resource/df_enclosed_allocation/selected", Value::Null),
        ("/resource/df_enclosed_allocation/prior_bound_ha", json!(0.)),
        (
            "/resource/df_enclosed_allocation/candidates/0/operator/operator_norm_upper_ha",
            json!(0.),
        ),
        (
            "/resource/df_enclosed_allocation/candidates/0/coefficient_bits",
            json!(64),
        ),
        (
            "/resource/df_enclosed_allocation/reference_factors",
            json!(1000),
        ),
        ("/resource/joint_allocation/selected", Value::Null),
        ("/resource/joint_allocation/families", json!([])),
        ("/resource/joint_allocation/target", json!(1.)),
        ("/resource/encodings/0/budget/terms", json!([])),
    ];
    if mask & 4 != 0 {
        values.extend([
        ("/resource/encodings/2/thc_allocation",Value::Null),
        ("/resource/encodings/2/thc_allocation/history/method",json!(qemicore_common::schema::thc_allocation::enclosed::METHOD)),
        ("/resource/encodings/2/thc_allocation/history/selected",Value::Null),
        ("/resource/encodings/2/thc_allocation/history/prior_bound_ha",json!(0.)),
        ("/resource/encodings/2/thc_allocation/history/reference_factors",json!(1000)),
        ("/resource/encodings/2/thc_allocation/history/ranks/0/restored_total_ha",json!(0.)),
        ("/resource/encodings/2/thc_allocation/history/ranks/0/candidates/0/operator_norm_upper_ha",json!(0.)),
        ("/resource/encodings/2/thc_allocation/history/ranks/0/candidates/0/register/angle_bits",json!(1)),
    ]);
    }
    values
}
