//! Same retained reference, independent encoding searches and bounded replay.
use super::*;

pub(super) fn request(model: &Value, active: bool, family: &str) -> JobSpec {
    let model = if !active && model["kind"] == "thc" {
        thc(3)
    } else {
        model.clone()
    };
    let mut spec = job(&model, "MP2", false);
    spec.task.prop = "resource".into();
    if active {
        spec.mol.geom = "O 0 0 0\nH 0 -0.757 0.587\nH 0 0.757 0.587".into();
        spec.task.active_space = Some(
            serde_json::from_value(json!({"selection":"window","electrons":2,"orbitals":2}))
                .unwrap(),
        );
    }
    let mut controls = json!({});
    if matches!(family, "sf" | "both" | "uniform") {
        controls["sf_allocation"] = json!({"algorithm_target_ha":100.0,
            "min_bits":10,"max_bits":11});
    }
    if matches!(family, "df" | "both" | "rotations" | "uniform") {
        controls["df_allocation"] = json!({"algorithm_target_ha":100.0,
            "thresholds_ha":[0.0,0.01,100.0],"min_bits":10,"max_bits":11});
    }
    if matches!(family, "rotations" | "uniform") {
        controls["df_allocation"]["min_rotation_bits"] = json!(10);
        controls["df_allocation"]["max_rotation_bits"] = json!(11);
    }
    if family == "uniform" {
        let window = json!({"min_root_bits":10,"max_root_bits":11,
            "min_conditional_bits":10,"max_conditional_bits":11});
        controls["sf_allocation"]["uniform_preparation"] = window.clone();
        controls["df_allocation"]["uniform_preparation"] = window;
    }
    if family == "fixed" {
        controls["df_rotation_precision"] = json!(true);
        controls["uniform_preparation"] = json!({"root_bits":10,"conditional_bits":11});
    }
    spec.task.encoding = Some(serde_json::from_value(controls).unwrap());
    spec
}

#[test]
fn retained_full_and_active_allocations_match_native_searches_and_reference_identity() {
    for model in [spectral(0.02), thc(28)] {
        for active in [false, true] {
            let reference_spec = request(&model, active, "none");
            let reference = run(&Ctx::new(), &reference_spec);
            for family in ["sf", "df", "both", "rotations", "uniform", "fixed"] {
                let spec = request(&model, active, family);
                let canonical = canonical_spec(&spec).unwrap();
                assert_eq!(canonical_spec(&canonical).unwrap(), canonical);
                assert_eq!(
                    canonical_spec(&JobSpec::from_toml(&canonical.to_toml().unwrap()).unwrap())
                        .unwrap(),
                    canonical
                );
                let actual = run(&Ctx::new(), &spec);
                assert_reference(&actual, &reference);
                oracle::verify(&spec, &actual);
                if family == "sf" {
                    assert_eq!(
                        row(&actual, "double-factorization"),
                        row(&reference, "double-factorization")
                    );
                }
                if family == "df" || family == "rotations" {
                    assert_eq!(
                        row(&actual, "single-factorization"),
                        row(&reference, "single-factorization")
                    );
                }
                assert_eq!(
                    row(&actual, "tensor-hypercontraction"),
                    row(&reference, "tensor-hypercontraction")
                );
                assert_ne!(
                    CacheKey::of(&spec).unwrap(),
                    CacheKey::of(&reference_spec).unwrap()
                );
                let report = actual.resource.as_ref().unwrap();
                assert!(!report.precision_is_dominant);
                assert!(report.budget.as_ref().unwrap().total().0.is_nan());
            }
        }
    }
}

fn row(result: &CalcResult, name: &str) -> Option<Value> {
    result
        .resource
        .as_ref()
        .unwrap()
        .encodings
        .iter()
        .find(|r| r.encoding == name)
        .map(|r| serde_json::to_value(r).unwrap())
}

fn assert_reference(actual: &CalcResult, reference: &CalcResult) {
    assert_eq!(actual.energy, reference.energy);
    assert_eq!(actual.correlation, reference.correlation);
    assert_eq!(actual.diag, reference.diag);
    let (a, b) = (
        actual.resource.as_ref().unwrap(),
        reference.resource.as_ref().unwrap(),
    );
    assert_eq!(a.lambda.to_bits(), b.lambda.to_bits());
    assert_eq!(a.precision.to_bits(), b.precision.to_bits());
    assert_eq!(a.queries.to_bits(), b.queries.to_bits());
    assert_eq!(a.active_space, b.active_space);
    let mut a = actual.factorization.clone().unwrap();
    let mut b = reference.factorization.clone().unwrap();
    let ar = a.interaction.as_mut().unwrap().resource.take().unwrap();
    let br = b.interaction.as_mut().unwrap().resource.take().unwrap();
    clear_property_request_binding(&mut a);
    clear_property_request_binding(&mut b);
    assert_eq!(actual.props, reference.props);
    assert_eq!(a, b);
    assert_eq!(ar.coefficients_hash, br.coefficients_hash);
    assert_eq!(ar.factors_hash, br.factors_hash);
    assert_eq!(ar.active, br.active);
}

#[test]
fn infeasible_searches_keep_reference_rows_and_all_selectors_keep_their_provider() {
    for model in [spectral(0.02), thc(28)] {
        for selection in ["window", "natural", "entropy", "avas"] {
            let mut spec = request(&model, true, "both");
            spec.task.active_space = Some(
                serde_json::from_value(match selection {
                    "entropy" => json!({"selection":"entropy","threshold":0.1}),
                    "avas" => json!({"selection":"avas","atomic_orbitals":["O p"],"threshold":0.2}),
                    name => json!({"selection":name,"electrons":2,"orbitals":2}),
                })
                .unwrap(),
            );
            let controls = spec.task.encoding.as_mut().unwrap();
            controls.sf_allocation.as_mut().unwrap().algorithm_target_ha =
                qemicore_common::units::Energy::hartree(1e-30);
            controls.df_allocation.as_mut().unwrap().algorithm_target_ha =
                qemicore_common::units::Energy::hartree(1e-30);
            let actual = run(&Ctx::new(), &spec);
            oracle::verify(&spec, &actual);
            let resource = actual.resource.as_ref().unwrap();
            assert!(
                resource.encodings[0]
                    .allocation
                    .as_ref()
                    .unwrap()
                    .selected
                    .is_none()
            );
            assert!(resource.df_allocation.as_ref().unwrap().selected.is_none());
            assert!(actual.warnings.len() >= 2);
        }
        for method in ["UHF", "ROHF"] {
            let mut spec = request(&model, false, "both");
            spec.mol.geom = "H 0 0 0\nH 0 0 0.85\nH 0 0 1.8".into();
            spec.mol.mult = 2;
            spec.method.method = method.into();
            oracle::verify(&spec, &run(&Ctx::new(), &spec));
        }
    }
}

#[test]
fn allocation_cache_audit_thread_identity_and_admission_are_preserved() {
    for model in [spectral(0.02), thc(28)] {
        let spec = request(&model, true, "uniform");
        let ctx = Ctx::new();
        let expected = run(&ctx, &spec);
        let key = CacheKey::of(&spec).unwrap();
        let mut store = SqliteStore::in_memory().unwrap();
        store.record(&key, &expected, None).unwrap();
        assert!(
            execute_cached(&ctx, &spec, Some(&mut store))
                .unwrap()
                .run
                .cached
        );
        let audit =
            execute_cached_verified(&ctx, &spec, &mut store, Verification::default()).unwrap();
        assert_eq!(
            audit.cache_audit.unwrap().outcome,
            qemicore_common::schema::cache::AuditOutcome::Matched,
            "{:?}",
            audit.error
        );
        for pointer in [
            "/resource/df_allocation",
            "/resource/encodings/0/allocation",
        ] {
            let mut wire = serde_json::to_value(&expected).unwrap();
            *wire.pointer_mut(pointer).unwrap() = Value::Null;
            store
                .record(&key, &serde_json::from_value(wire).unwrap(), None)
                .unwrap();
            let repaired = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
            assert!(!repaired.run.cached);
            assert_eq!(
                serde_json::to_value(repaired.resource).unwrap(),
                serde_json::to_value(&expected.resource).unwrap()
            );
        }
        for threads in [1, 2, 8] {
            let actual = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| run(&ctx, &spec));
            assert_eq!(
                serde_json::to_value(actual.resource).unwrap(),
                serde_json::to_value(&expected.resource).unwrap()
            );
            assert_eq!(actual.factorization, expected.factorization);
        }
        let bytes = plan(&spec, u64::MAX).unwrap().memory.required_bytes;
        run(&Ctx::new().with_memory_limit(bytes), &spec);
        let mut probe = ProbeStore {
            lookups: std::cell::Cell::new(0),
        };
        assert_eq!(
            execute_cached(
                &Ctx::new().with_memory_limit(bytes - 1),
                &spec,
                Some(&mut probe)
            )
            .unwrap_err()
            .code(),
            "MEM_EXCEEDED"
        );
        ctx.cancel_token().cancel();
        assert!(execute_cached(&ctx, &spec, Some(&mut probe)).is_err());
        assert_eq!(probe.lookups.get(), 0);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn malformed_allocation_controls_are_refused_before_cache() {
    for controls in [
        json!({"df_allocation":{"algorithm_target_ha":1.0,"thresholds_ha":vec![0.0;129]}}),
        json!({"sf_allocation":{"algorithm_target_ha":1.0,"min_bits":65}}),
        json!({"df_allocation":{"algorithm_target_ha":1.0,"thresholds_ha":[0.0],"min_rotation_bits":2}}),
        json!({"sf_allocation":{"algorithm_target_ha":1.0},"uniform_preparation":{"root_bits":10,"conditional_bits":10}}),
    ] {
        let mut spec = request(&spectral(0.02), false, "none");
        spec.task.encoding = Some(serde_json::from_value(controls).unwrap());
        let mut probe = ProbeStore {
            lookups: std::cell::Cell::new(0),
        };
        assert!(execute_cached(&Ctx::new(), &spec, Some(&mut probe)).is_err());
        assert_eq!(probe.lookups.get(), 0);
    }
}
