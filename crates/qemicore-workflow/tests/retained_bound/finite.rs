//! Retained finite operators and fixed preparations, with original-source replay.
use super::*;
use qemicore_common::schema::{
    active_bound::{DF_METHOD, SF_METHOD, THC_RETAINED_METHOD},
    result::EncodingInfo,
};
use qemicore_resource::budget::active_subspace::determinants::transformed::factorized as native;

fn request(provider: &Value, prepared: bool) -> JobSpec {
    let mut spec = job(provider);
    let thc = provider["kind"] == "thc";
    let mut controls = json!({"coefficient_bits":8,"rotation_bits":8,"df_rotation_precision":true});
    if thc {
        controls["thc_rotation_precision"] = json!(true);
    }
    if prepared {
        controls["uniform_preparation"] = json!({"root_bits":8,"conditional_bits":8});
        if thc {
            controls["thc_preparation_bits"] = json!(8);
        }
    }
    spec.task.encoding = Some(serde_json::from_value(controls).unwrap());
    spec
}

fn compose(delta: f64, base: [f64; 2], actual: [f64; 2]) {
    assert_eq!(
        native::residual::compose_correction(delta, base[0], base[1])
            .unwrap()
            .map(f64::to_bits),
        actual.map(f64::to_bits)
    );
}

fn verify_finite(r: &CalcResult, prepared: bool) {
    verify(r);
    let res = r.resource.as_ref().unwrap();
    let active = res.active_space.as_ref().unwrap().bound.as_ref().unwrap();
    let source = &active.retained_input.as_ref().unwrap().source_residual;
    let prior = [source.combined_minus_ha, source.combined_plus_ha];
    for row in &res.encodings {
        assert!(row.thc_fit.is_none() && row.thc_allocation.is_none());
        let (method, norm, combined) = match row.encoding.as_str() {
            "single-factorization" => {
                let b = row.sf_operator_bound.as_ref().unwrap();
                assert_eq!(b.method, SF_METHOD);
                assert_eq!(
                    b.factors,
                    active.retained_input.as_ref().unwrap().actual_factors
                );
                (
                    b.method.as_str(),
                    b.operator_norm_upper_ha,
                    [b.combined_minus_ha, b.combined_plus_ha],
                )
            }
            "double-factorization" => {
                let b = row.df_operator_bound.as_ref().unwrap();
                assert_eq!(b.method, DF_METHOD);
                assert_eq!(b.threshold_ha.to_bits(), 0_f64.to_bits());
                (
                    b.method.as_str(),
                    b.operator_norm_upper_ha,
                    [b.combined_minus_ha, b.combined_plus_ha],
                )
            }
            "tensor-hypercontraction" => {
                let b = row.thc_operator_bound.as_ref().unwrap();
                assert_eq!(b.method, THC_RETAINED_METHOD);
                assert_eq!(b.native_method, native::thc::METHOD);
                (
                    b.method.as_str(),
                    b.operator_norm_upper_ha,
                    [b.combined_minus_ha, b.combined_plus_ha],
                )
            }
            _ => panic!("unexpected encoding"),
        };
        compose(norm, prior, combined);
        verify_preparation(row, method, norm, combined, prepared);
        let budget = row.budget.as_ref().unwrap();
        for term in &res.budget.as_ref().unwrap().terms {
            assert_eq!(budget.terms.iter().filter(|t| *t == term).count(), 1);
        }
        let extra = 1 + usize::from(prepared && row.encoding != "tensor-hypercontraction");
        assert_eq!(
            budget.terms.len(),
            res.budget.as_ref().unwrap().terms.len() + extra
        );
    }
    let md = qemicore_common::report::markdown::render(r).unwrap();
    assert!(md.contains("finite") && md.contains("outward"));
}

fn verify_preparation(row: &EncodingInfo, method: &str, norm: f64, base: [f64; 2], prepared: bool) {
    let (budget_method, budget_norm) = if prepared && row.encoding == "tensor-hypercontraction" {
        let p = row.thc_preparation.as_ref().unwrap();
        let e = p.enclosure.as_ref().unwrap();
        assert_eq!(e.base_method, method);
        assert_eq!(
            e.register.numerator.as_deref(),
            Some(p.register.numerator.as_str())
        );
        compose(
            e.preparation_upper_ha,
            base,
            [e.combined_minus_ha, e.combined_plus_ha],
        );
        (e.method.as_str(), e.operator_norm_upper_ha)
    } else {
        if prepared {
            let p = row.uniform_preparation.as_ref().unwrap();
            let e = p.enclosure.as_ref().unwrap();
            assert_eq!(e.base_method, method);
            compose(
                e.operator_norm_upper_ha,
                base,
                [e.combined_minus_ha, e.combined_plus_ha],
            );
            let terms: Vec<_> = row
                .budget
                .as_ref()
                .unwrap()
                .terms
                .iter()
                .filter(|t| {
                    t.source
                        .as_deref()
                        .is_some_and(|s| s.starts_with(&e.method))
                })
                .collect();
            assert_eq!(terms.len(), 1);
            assert_eq!(
                terms[0].magnitude().to_bits(),
                e.operator_norm_upper_ha.to_bits()
            );
        }
        (method, norm)
    };
    let terms: Vec<_> = row
        .budget
        .as_ref()
        .unwrap()
        .terms
        .iter()
        .filter(|t| {
            t.source
                .as_deref()
                .is_some_and(|s| s.starts_with(budget_method))
        })
        .collect();
    assert_eq!(terms.len(), 1);
    assert_eq!(terms[0].basis, ConfidenceBasis::Bound);
    assert_eq!(terms[0].magnitude().to_bits(), budget_norm.to_bits());
}

#[test]
fn finite_encodings_and_preparations_preserve_source_provider_and_classical_bits() {
    for provider in [spectral(), thc(2, false), thc(3, true)] {
        for method in ["RHF", "MP2"] {
            let mut bare = job(&provider);
            bare.method.method = method.into();
            let baseline = run(&Ctx::new(), &bare);
            for prepared in [false, true] {
                let mut spec = request(&provider, prepared);
                spec.method.method = method.into();
                let canonical = canonical_spec(&spec).unwrap();
                assert_eq!(canonical_spec(&canonical).unwrap(), canonical);
                assert_eq!(
                    CacheKey::of(&spec).unwrap(),
                    CacheKey::of(&canonical).unwrap()
                );
                let r = run(&Ctx::new(), &spec);
                verify_finite(&r, prepared);
                assert_eq!(r.energy, baseline.energy);
                assert_eq!(r.unc, baseline.unc);
                assert_eq!(r.correlation, baseline.correlation);
                assert_eq!(
                    r.resource.as_ref().unwrap().active_space,
                    baseline.resource.as_ref().unwrap().active_space
                );
                let a = spec.task.active_space.as_mut().unwrap();
                a.diagnostic = None;
                a.construction = None;
                let legacy = run(&Ctx::new(), &spec);
                assert_eq!(legacy.energy, r.energy);
                assert!(legacy.resource.unwrap().encodings.iter().all(|e| {
                    e.sf_operator_bound.is_none()
                        && e.df_operator_bound.is_none()
                        && e.thc_operator_bound.is_none()
                }));
            }
        }
    }
}

#[test]
fn retained_finite_operators_support_all_selectors_and_both_thc_objectives() {
    for mut provider in [spectral(), thc(28, false), thc(28, true)] {
        if provider["kind"] == "thc" {
            provider["objective"] = json!("integrals");
        }
        for selector in ["window", "natural", "entropy", "avas"] {
            let mut spec = request(&provider, true);
            spec.mol.geom = "O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587".into();
            let mut a = match selector {
                "avas" => json!({"selection":"avas","atomic_orbitals":["O p"]}),
                "entropy" => json!({"selection":"entropy"}),
                _ => json!({"selection":selector,"electrons":4,"orbitals":4}),
            };
            a["diagnostic"] = json!("enclosed");
            a["construction"] = json!("enclosed-hermitian");
            spec.task.active_space = Some(serde_json::from_value(a).unwrap());
            verify_finite(&run(&Ctx::new(), &spec), true);
        }
    }
}

#[test]
fn finite_operators_and_controls_match_independent_molecular_native_replay() {
    for provider in [spectral(), thc(2, false), {
        let mut p = thc(3, false);
        p["objective"] = json!("integrals");
        p
    }] {
        for prepared in [false, true] {
            let spec = request(&provider, prepared);
            let r = run(&Ctx::new(), &spec);
            verify_finite(&r, prepared);
            oracle::verify(&spec, &r);
        }
    }
}

#[test]
fn preparations_preserve_base_evidence_and_cost_only_rows_do_not_gain_angle_bounds() {
    for provider in [spectral(), thc(3, true)] {
        let a = run(&Ctx::new(), &request(&provider, false));
        let b = run(&Ctx::new(), &request(&provider, true));
        for (a, b) in a
            .resource
            .unwrap()
            .encodings
            .iter()
            .zip(&b.resource.unwrap().encodings)
        {
            assert_eq!(a.sf_operator_bound, b.sf_operator_bound);
            assert_eq!(a.df_operator_bound, b.df_operator_bound);
            assert_eq!(a.thc_operator_bound, b.thc_operator_bound);
            assert_eq!(a.lambda.to_bits(), b.lambda.to_bits());
            assert_eq!(a.energy_offset, b.energy_offset);
        }
        let mut spec = request(&provider, true);
        let e = spec.task.encoding.as_mut().unwrap();
        e.df_rotation_precision = None;
        e.thc_rotation_precision = None;
        e.thc_preparation_bits = None;
        let r = run(&Ctx::new(), &spec);
        let rows = &r.resource.as_ref().unwrap().encodings;
        assert!(rows[0].sf_operator_bound.is_some());
        assert!(
            rows[0]
                .uniform_preparation
                .as_ref()
                .unwrap()
                .enclosure
                .is_some()
        );
        for row in &rows[1..] {
            assert!(row.df_operator_bound.is_none() && row.thc_operator_bound.is_none());
            assert!(
                row.uniform_preparation
                    .as_ref()
                    .is_none_or(|p| p.enclosure.is_none())
            );
        }
    }
}

#[test]
fn retained_finite_cache_refreshes_missing_and_consistently_altered_claims() {
    for provider in [spectral(), thc(3, true)] {
        let spec = request(&provider, true);
        let ctx = Ctx::new();
        let mut store = SqliteStore::in_memory().unwrap();
        let key = CacheKey::of(&spec).unwrap();
        let original = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
        verify_finite(&original, true);
        assert!(
            execute_cached(&ctx, &spec, Some(&mut store))
                .unwrap()
                .run
                .cached
        );
        let limit = if provider["kind"] == "thc" { 20 } else { 12 };
        for mutation in 0..limit {
            let mut stale = original.clone();
            mutate(&mut stale.resource.as_mut().unwrap().encodings, mutation);
            store.record(&key, &stale, None).unwrap();
            let fresh = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
            assert!(!fresh.run.cached, "mutation {mutation}");
            assert_eq!(fresh.resource, original.resource);
            assert_eq!(ctx.memory().used(), 0);
        }
    }
}

fn mutate(rows: &mut [EncodingInfo], k: usize) {
    match k {
        0 => rows[0].sf_operator_bound = None,
        1 => {
            rows[0]
                .sf_operator_bound
                .as_mut()
                .unwrap()
                .operator_norm_upper_ha += 1.;
        }
        2 => {
            rows[0]
                .sf_operator_bound
                .as_mut()
                .unwrap()
                .combined_minus_ha = 0.;
        }
        3 => rows[0].sf_operator_bound.as_mut().unwrap().coefficient_bits += 1,
        4 => rows[0].uniform_preparation.as_mut().unwrap().enclosure = None,
        5 => {
            rows[0]
                .uniform_preparation
                .as_mut()
                .unwrap()
                .enclosure
                .as_mut()
                .unwrap()
                .denominator = "1".into();
        }
        6 => rows[1].df_operator_bound = None,
        7 => rows[1].df_operator_bound.as_mut().unwrap().threshold_ha = 1e-8,
        8 => {
            rows[1]
                .df_operator_bound
                .as_mut()
                .unwrap()
                .operator_norm_upper_ha = 0.;
        }
        9 => rows[1].df_operator_bound.as_mut().unwrap().combined_plus_ha = 0.,
        10 => rows[1]
            .uniform_preparation
            .as_mut()
            .unwrap()
            .enclosure
            .as_mut()
            .unwrap()
            .base_method
            .clear(),
        11 => rows[1].budget.as_mut().unwrap().terms.clear(),
        12 => rows[2].thc_operator_bound = None,
        13 => {
            rows[2].thc_operator_bound.as_mut().unwrap().method =
                qemicore_common::schema::active_bound::THC_METHOD.into();
        }
        14 => {
            rows[2]
                .thc_operator_bound
                .as_mut()
                .unwrap()
                .operator_norm_upper_ha = 0.;
        }
        15 => {
            rows[2]
                .thc_operator_bound
                .as_mut()
                .unwrap()
                .combined_minus_ha = 0.;
        }
        16 => rows[2].thc_preparation.as_mut().unwrap().enclosure = None,
        17 => rows[2]
            .thc_preparation
            .as_mut()
            .unwrap()
            .enclosure
            .as_mut()
            .unwrap()
            .base_method
            .clear(),
        18 => {
            rows[2]
                .thc_preparation
                .as_mut()
                .unwrap()
                .enclosure
                .as_mut()
                .unwrap()
                .register
                .numerator = Some("0".into());
        }
        _ => rows[2].energy_offset.as_mut().unwrap().total += 0.1,
    }
}

#[test]
fn retained_finite_admission_and_live_cancellation_precede_cache_lookup() {
    let spec = request(&thc(3, true), true);
    let bytes = plan(&spec, u64::MAX).unwrap().memory.required_bytes;
    let ctx = Ctx::new().with_memory_limit(bytes);
    let mut store = SqliteStore::in_memory().unwrap();
    verify_finite(
        &execute_cached(&ctx, &spec, Some(&mut store)).unwrap(),
        true,
    );
    assert!(
        execute_cached(&ctx, &spec, Some(&mut store))
            .unwrap()
            .run
            .cached
    );
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert_eq!(
        execute_cached(&short, &spec, Some(&mut NoLookup))
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    let owner = ctx.reserve_memory(1).unwrap();
    assert_eq!(
        execute_cached(&ctx, &spec, Some(&mut NoLookup))
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    drop(owner);
    for stage in [
        "retained_encoding_bind",
        "retained_encoding_publish",
        "sf_enclosure_validate",
        "df_enclosure_validate",
        "uniform_enclosure_validate",
        "uniform_enclosure_publish",
        "retained_thc_enclosure_binding",
        "retained_thc_enclosure_publish",
        "thc_preparation_enclosure_binding",
        "thc_preparation_enclosure_binding_publish",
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
fn retained_finite_limits_uncovered_controls_and_worker_identity() {
    let base = request(&thc(3, false), true);
    for extra in [
        json!({"joint_allocation":true}),
        json!({"df_allocation":{"algorithm_target_ha":1.,"thresholds_ha":[0.]}}),
        json!({"thc_allocation":{"algorithm_target_ha":1.,"coefficient_bits":[8,8],"rotation_bits":[8,8],"preparation_bits":[8,8],"rank_window":[2,3]}}),
    ] {
        let mut spec = base.clone();
        spec.task.encoding = Some(serde_json::from_value(extra).unwrap());
        assert!(canonical_spec(&spec).is_err());
        assert!(execute_cached(&Ctx::new(), &spec, Some(&mut NoLookup)).is_err());
    }
    let excessive = request(&thc(65, false), false);
    assert!(plan(&excessive, u64::MAX).is_err());
    assert!(execute_cached(&Ctx::new(), &excessive, Some(&mut NoLookup)).is_err());
    for provider in [spectral(), thc(3, true)] {
        let mut spec = request(&provider, true);
        spec.task.encoding.as_mut().unwrap().coefficient_bits = Some(64);
        spec.task.encoding.as_mut().unwrap().rotation_bits = Some(64);
        let expected = run(&Ctx::new(), &spec).resource;
        for workers in [1, 2, 8] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(workers)
                .build()
                .unwrap();
            assert_eq!(pool.install(|| run(&Ctx::new(), &spec)).resource, expected);
        }
    }
}

#[test]
fn unrecompressed_retained_factors_and_preparation_witnesses_fit_exact_admission() {
    for provider in [spectral(), thc(28, false)] {
        let mut spec = request(&provider, true);
        spec.mol.geom = "O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587".into();
        let a = spec.task.active_space.as_mut().unwrap();
        a.electrons = 2;
        a.orbitals = 2;
        let bytes = plan(&spec, u64::MAX).unwrap().memory.required_bytes;
        let ctx = Ctx::new().with_memory_limit(bytes);
        let mut store = SqliteStore::in_memory().unwrap();
        let fresh = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
        verify_finite(&fresh, true);
        let active = fresh
            .resource
            .as_ref()
            .unwrap()
            .active_space
            .as_ref()
            .unwrap();
        assert!(
            active
                .bound
                .as_ref()
                .unwrap()
                .retained_input
                .as_ref()
                .unwrap()
                .actual_factors
                > 4
        );
        let cached = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
        assert!(cached.run.cached);
        assert_eq!(cached.resource, fresh.resource);
        assert_eq!(ctx.memory().used(), 0);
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
    }
}
