//! Retained coefficient profiles do not change the Hamiltonian or its cost rows.
use super::*;

struct CancelSparsity(Ctx);

impl qemicore_common::ctx::ProgressSink for CancelSparsity {
    fn emit(&self, event: &qemicore_common::ctx::Progress) {
        if event.stage.ends_with("/resource/sparsity") {
            self.0.cancel_token().cancel();
        }
    }
}

fn request(model: &Value, active: bool) -> JobSpec {
    let mut spec = allocation_jobs::request(model, active, "uniform");
    spec.task.encoding.as_mut().unwrap().parallel_factory =
        Some(serde_json::from_value(json!({"factories":2})).unwrap());
    spec.task.spectral = Some(
        serde_json::from_value(json!({"roots":3,"max_subspace":4,"residual_tolerance_ha":1e-11}))
            .unwrap(),
    );
    spec.task.sparsity =
        Some(serde_json::from_value(json!({"thresholds_ha":[100.0,0.0,1e-8,0.1]})).unwrap());
    spec
}

fn reference_unchanged(spec: &JobSpec, actual: &CalcResult) {
    let mut plain = spec.clone();
    plain.task.sparsity = None;
    let baseline = run(&Ctx::new(), &plain);
    assert_eq!(actual.energy, baseline.energy);
    assert_eq!(actual.correlation, baseline.correlation);
    assert_eq!(actual.diag, baseline.diag);
    assert_eq!(
        serde_json::to_value(&actual.unc).unwrap(),
        serde_json::to_value(&baseline.unc).unwrap()
    );
    let mut resource = actual.resource.clone().unwrap();
    assert!(resource.sparsity.take().is_some());
    assert_eq!(
        serde_json::to_value(resource).unwrap(),
        serde_json::to_value(&baseline.resource).unwrap()
    );
    let mut a = actual.factorization.clone().unwrap();
    let mut b = baseline.factorization.clone().unwrap();
    let ar = a.interaction.as_mut().unwrap().resource.take().unwrap();
    let br = b.interaction.as_mut().unwrap().resource.take().unwrap();
    clear_property_request_binding(&mut a);
    clear_property_request_binding(&mut b);
    assert_eq!(actual.props, baseline.props);
    assert_eq!(a, b);
    assert_eq!(ar.coefficients_hash, br.coefficients_hash);
    assert_eq!(ar.factors_hash, br.factors_hash);
    assert_eq!(ar.active, br.active);
    assert_ne!(CacheKey::of(spec).unwrap(), CacheKey::of(&plain).unwrap());
}

#[test]
fn profiles_match_native_and_dense_counts_without_changing_other_diagnostics() {
    for model in [spectral(0.02), thc(28)] {
        for active in [false, true] {
            let spec = request(&model, active);
            let canonical = canonical_spec(&spec).unwrap();
            assert_eq!(canonical_spec(&canonical).unwrap(), canonical);
            assert_eq!(
                canonical_spec(&JobSpec::from_toml(&canonical.to_toml().unwrap()).unwrap())
                    .unwrap(),
                canonical
            );
            let result = run(&Ctx::new(), &spec);
            reference_unchanged(&spec, &result);
            oracle::verify(&spec, &result);
            let info = result.resource.as_ref().unwrap().sparsity.as_ref().unwrap();
            assert_eq!(
                info.settings.thresholds_ha.as_deref(),
                Some([0.0, 1e-8, 0.1, 100.0].as_slice())
            );
            assert_eq!(info.one_body.entries, 4);
            assert_eq!(info.two_body.entries, 16);
            assert!(
                qemicore_common::report::markdown::render(&result)
                    .unwrap()
                    .contains("No coefficient is pruned")
            );
        }
    }
}

#[test]
fn profiles_follow_all_selectors_with_classical_frozen_core_and_fno() {
    for model in [spectral(0.02), thc(28)] {
        for selection in ["window", "natural", "entropy", "avas"] {
            let mut spec = request(&model, true);
            spec.task.spectral = None;
            spec.task.active_space = Some(
                serde_json::from_value(match selection {
                    "entropy" => json!({"selection":"entropy","threshold":0.1}),
                    "avas" => json!({"selection":"avas","atomic_orbitals":["O p"],"threshold":0.2}),
                    name => json!({"selection":name,"electrons":2,"orbitals":2}),
                })
                .unwrap(),
            );
            spec.method.frozen_core = Some(qemicore_common::schema::job::FrozenCoreSpec::Count(1));
            spec.method.fno_threshold = Some(1e-3);
            let actual = run(&Ctx::new(), &spec);
            reference_unchanged(&spec, &actual);
            oracle::verify(&spec, &actual);
            let resource = actual.resource.as_ref().unwrap();
            assert_eq!(
                resource.sparsity.as_ref().unwrap().orbitals,
                resource.active_space.as_ref().unwrap().orbitals
            );
        }
    }
}

#[test]
fn zero_interactions_threshold_equality_and_canonical_controls() {
    for mut model in [spectral(0.0), thc(1)] {
        model["cholesky_threshold"] = json!(100.0);
        let mut spec = job(&model, "HF", false);
        spec.task.prop = "resource".into();
        spec.task.sparsity = Some(serde_json::from_value(json!({})).unwrap());
        let first = run(&Ctx::new(), &spec);
        let first_info = first.resource.as_ref().unwrap().sparsity.as_ref().unwrap();
        assert_eq!(first_info.two_body.nonzero, 0);
        assert!(
            first_info
                .two_body
                .cuts
                .iter()
                .all(|c| c.kept == 0 && c.discarded == 0)
        );
        let maximum = first_info.one_body.maximum_ha;
        spec.task.sparsity.as_mut().unwrap().thresholds_ha = Some(vec![maximum, -0.0]);
        let second = run(&Ctx::new(), &spec);
        let info = second.resource.as_ref().unwrap().sparsity.as_ref().unwrap();
        assert_eq!(
            info.settings.thresholds_ha.as_ref().unwrap()[0].to_bits(),
            0.0f64.to_bits()
        );
        assert!(info.one_body.cuts[1].kept > 0);
        assert_eq!(
            (info.one_body.cuts[1].discarded_l1_ha + info.one_body.cuts[1].kept_l1_ha).to_bits(),
            info.one_body.l1_ha.to_bits()
        );
        oracle::verify(&spec, &second);
        reference_unchanged(&spec, &second);
        let mut explicit = spec.clone();
        explicit.task.sparsity = Some(first_info.settings.clone());
        let mut defaults = spec.clone();
        defaults.task.sparsity = Some(serde_json::from_value(json!({})).unwrap());
        assert_eq!(
            canonical_spec(&defaults).unwrap(),
            canonical_spec(&explicit).unwrap()
        );
    }
}

#[test]
fn profile_cache_audit_threads_and_memory_are_checked() {
    for model in [spectral(0.02), thc(28)] {
        let spec = request(&model, true);
        let ctx = Ctx::new();
        let expected = run(&ctx, &spec);
        let mut store = SqliteStore::in_memory().unwrap();
        let key = CacheKey::of(&spec).unwrap();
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
            qemicore_common::schema::cache::AuditOutcome::Matched
        );
        for (pointer, value) in [
            ("/resource/sparsity", Value::Null),
            ("/resource/sparsity/one_body/nonzero", json!(99)),
            ("/resource/sparsity/two_body/l1_ha", json!(0.0)),
            ("/resource/sparsity/two_body/cuts/0/kept", json!(0)),
            ("/resource/sparsity/settings/thresholds_ha/0", json!(0.001)),
            ("/resource/sparsity/source", json!("original-source")),
        ] {
            let mut wire = serde_json::to_value(&expected).unwrap();
            *wire.pointer_mut(pointer).unwrap() = value;
            store
                .record(&key, &serde_json::from_value(wire).unwrap(), None)
                .unwrap();
            let actual = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
            assert!(!actual.run.cached);
            assert_eq!(
                serde_json::to_value(actual.resource).unwrap(),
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
fn profile_limits_fail_before_lookup_and_cancellation_leaves_no_partial_result() {
    let mut spec = request(&spectral(0.02), true);
    spec.task.sparsity.as_mut().unwrap().max_entries = Some(20);
    run(&Ctx::new(), &spec);
    let mut exact = spec.clone();
    exact.task.sparsity.as_mut().unwrap().thresholds_ha = Some((0..64).map(f64::from).collect());
    run(&Ctx::new(), &exact);
    let mut probe = ProbeStore {
        lookups: std::cell::Cell::new(0),
    };
    for controls in [
        json!({"max_entries":19}),
        json!({"max_entries":0}),
        json!({"thresholds_ha":[]}),
        json!({"thresholds_ha":[0.0,-0.0]}),
        json!({"thresholds_ha":[-1.0]}),
        json!({"thresholds_ha":(0..65).map(f64::from).collect::<Vec<_>>()}),
    ] {
        let mut bad = spec.clone();
        bad.task.sparsity = Some(serde_json::from_value(controls).unwrap());
        assert!(execute_cached(&Ctx::new(), &bad, Some(&mut probe)).is_err());
    }
    let mut dynamic = spec.clone();
    dynamic.task.active_space =
        Some(serde_json::from_value(json!({"selection":"entropy","threshold":0.1})).unwrap());
    assert!(plan(&dynamic, u64::MAX).is_err());
    for invalid in [f64::NAN, f64::INFINITY] {
        let mut bad = spec.clone();
        bad.task.sparsity.as_mut().unwrap().thresholds_ha = Some(vec![invalid]);
        assert!(canonical_spec(&bad).is_err());
    }
    let mut energy = spec.clone();
    energy.task.prop = "energy".into();
    assert!(canonical_spec(&energy).is_err());
    let mut open = job(&spectral(0.02), "UHF", true);
    open.task.prop = "resource".into();
    open.task.sparsity = spec.task.sparsity.clone();
    assert!(canonical_spec(&open).is_err());
    assert_eq!(probe.lookups.get(), 0);
    let ctx = Ctx::new();
    let live = ctx
        .clone()
        .with_progress(std::sync::Arc::new(CancelSparsity(ctx.clone())));
    let result = execute(&live, &spec).unwrap();
    assert_eq!(result.status, Status::Fail);
    assert_eq!(result.error.unwrap().code(), "CANCELLED");
    assert!(result.resource.is_none());
    assert_eq!(ctx.memory().used(), 0);
}
