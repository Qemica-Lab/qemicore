//! Opt-in retained-rank decisions must bind every consumer and cache record.
use super::*;

fn model(rank: usize, target: f64, objective: &str) -> Value {
    let mut value = thc(rank);
    value["replacement_target_ha"] = json!(target);
    value["objective"] = json!(objective);
    value
}

fn selection(result: &CalcResult) -> &qemicore_common::schema::interaction::InteractionSelection {
    result
        .factorization
        .as_ref()
        .unwrap()
        .interaction
        .as_ref()
        .unwrap()
        .selection
        .as_ref()
        .unwrap()
}

#[test]
fn searched_controls_preserve_omitted_null_identity_and_reject_invalid_intervals() {
    let old = job(&thc(2), "MP2", false);
    let mut null = thc(2);
    null["replacement_target_ha"] = Value::Null;
    assert_eq!(
        canonical_spec(&old).unwrap(),
        canonical_spec(&job(&null, "MP2", false)).unwrap()
    );
    assert!(
        serde_json::to_value(canonical_spec(&old).unwrap()).unwrap()["engine"]["interaction"]
            .get("replacement_target_ha")
            .is_none()
    );
    let searched = job(&model(3, 1e-6, "integrals"), "MP2", false);
    let canonical = canonical_spec(&searched).unwrap();
    assert_eq!(canonical_spec(&canonical).unwrap(), canonical);
    assert_eq!(
        canonical_spec(&JobSpec::from_toml(&canonical.to_toml().unwrap()).unwrap()).unwrap(),
        canonical
    );
    assert_ne!(
        CacheKey::of(&old).unwrap(),
        CacheKey::of(&searched).unwrap()
    );
    for (rank, target) in [(1, 1.), (4, 1.), (3, 0.), (3, -1.)] {
        assert!(plan(&job(&model(rank, target, "factors"), "HF", false), u64::MAX).is_err());
    }
    for target in [f64::NAN, f64::INFINITY] {
        let mut invalid = searched.clone();
        if let Some(qemicore_common::schema::interaction::InteractionSpec::Thc {
            replacement_target_ha,
            ..
        }) = &mut invalid.engine.interaction
        {
            *replacement_target_ha = Some(qemicore_common::units::Energy::hartree(target));
        }
        assert!(plan(&invalid, u64::MAX).is_err());
    }
}

#[test]
fn first_passing_later_passing_and_unmet_ranks_replay_for_both_objectives() {
    for objective in ["factors", "integrals"] {
        for (ceiling, target, chosen, met) in
            [(3, 100., 2, true), (3, 1e-8, 3, true), (2, 1e-12, 2, false)]
        {
            let spec = job(&model(ceiling, target, objective), "MP2", false);
            let result = run(&Ctx::new(), &spec);
            oracle::verify(&spec, &result);
            let decision = selection(&result);
            assert_eq!(decision.rank_search.selected_rank, chosen);
            assert_eq!(decision.rank_search.met, met);
            assert_eq!(
                result
                    .warnings
                    .iter()
                    .filter(|w| w.code == "THC_RANK_TARGET_NOT_REACHED")
                    .count(),
                usize::from(!met)
            );
            assert!(result.unc.total().0.is_nan());
        }
    }
}

#[test]
fn searched_interaction_reaches_open_shell_references_and_zero_sources() {
    for method in ["UHF", "MP2", "ROHF"] {
        let mut spec = job(&model(6, 1e-8, "factors"), method, true);
        oracle::verify(&spec, &run(&Ctx::new(), &spec));
        if method == "ROHF" {
            spec.engine.rohf_convention = Some("davidson".into());
            oracle::verify(&spec, &run(&Ctx::new(), &spec));
        }
    }
    let mut zero = model(3, 1e-10, "factors");
    zero["cholesky_threshold"] = json!(100.);
    let spec = job(&zero, "HF", false);
    let result = run(&Ctx::new(), &spec);
    oracle::verify(&spec, &result);
    assert_eq!(result.factorization.as_ref().unwrap().rank, 0);
    assert_eq!(selection(&result).rank_search.selected_rank, 2);
    assert_eq!(
        selection(&result).replacement_bound_ha.to_bits(),
        0_f64.to_bits()
    );
}

#[test]
fn nonlinear_and_default_search_controls_retain_the_actual_optimized_fit() {
    for objective in ["factors", "integrals"] {
        for limit in [Some(8), None] {
            let mut request = model(3, 100., objective);
            if let Some(limit) = limit {
                request["max_iterations"] = json!(limit);
            } else {
                request.as_object_mut().unwrap().remove("max_iterations");
            }
            let mut spec = job(&request, "MP2", false);
            spec.task.prop = "resource".into();
            let canonical = canonical_spec(&spec).unwrap();
            let resolved_limit = limit.unwrap_or(500);
            let mut explicit = serde_json::to_value(&spec).unwrap();
            explicit["engine"]["interaction"]["max_iterations"] = json!(resolved_limit);
            assert_eq!(
                canonical_spec(&serde_json::from_value(explicit).unwrap()).unwrap(),
                canonical
            );
            let result = run(&Ctx::new(), &spec);
            oracle::verify(&spec, &result);
            let source = result
                .factorization
                .as_ref()
                .unwrap()
                .interaction
                .as_ref()
                .unwrap();
            let fit = source.thc.as_ref().unwrap();
            assert!(
                fit.loss_history.len() > 1,
                "no nonlinear step for {objective}"
            );
            assert!(fit.loss_history.len() <= resolved_limit + 1);
            // Native f64 Armijo acceptance can round its decrease to zero near
            // stationarity. Require its nonincrease contract and real net progress.
            assert!(fit.loss_history.windows(2).all(|w| w[1] <= w[0]));
            assert!(fit.loss_history.last().unwrap() < fit.loss_history.first().unwrap());
            let decision = selection(&result);
            assert!(decision.rank_search.met);
            assert_eq!(decision.rank_search.selected_rank, 2);
            assert_eq!(
                decision.rank_search.candidates[0].accepted_steps,
                fit.loss_history.len() - 1
            );
            let ctx = Ctx::new();
            let mut store = SqliteStore::in_memory().unwrap();
            store
                .record(&CacheKey::of(&spec).unwrap(), &result, None)
                .unwrap();
            let reused = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
            assert!(reused.run.cached);
            assert_eq!(reused.factorization, result.factorization);
            assert_eq!(reused.energy, result.energy);
            assert_eq!(ctx.memory().used(), 0);
        }
    }
}

#[test]
fn selected_rank_costs_and_active_resources_use_the_same_reference() {
    for active in [false, true] {
        let request = model(
            if active { 28 } else { 3 },
            if active { 1e-8 } else { 100. },
            "factors",
        );
        let mut spec = allocation_jobs::request(&request, active, "uniform");
        // The legacy fixture fixes the full-space rank; restore the searched request.
        spec.engine.interaction = Some(serde_json::from_value(request).unwrap());
        spec.task.sparsity =
            Some(serde_json::from_value(json!({"thresholds_ha":[0.,0.1]})).unwrap());
        spec.task.encoding.as_mut().unwrap().parallel_factory =
            Some(serde_json::from_value(json!({"factories":2})).unwrap());
        spec.task.spectral = Some(
            serde_json::from_value(
                json!({"roots":3,"max_subspace":4,"residual_tolerance_ha":1e-11}),
            )
            .unwrap(),
        );
        if active {
            spec.method.frozen_core = Some(qemicore_common::schema::job::FrozenCoreSpec::Count(1));
            spec.method.fno_threshold = Some(1e-3);
        }
        let result = run(&Ctx::new(), &spec);
        oracle::verify(&spec, &result);
        let selected = selection(&result).rank_search.selected_rank;
        assert!(selected <= selection(&result).rank_search.max_rank);
        if !active {
            assert!(selected < selection(&result).rank_search.max_rank);
        }
        let row = result
            .resource
            .as_ref()
            .unwrap()
            .encodings
            .iter()
            .find(|r| r.encoding == "tensor-hypercontraction")
            .unwrap();
        assert_eq!(row.rank, selected);
        let mut energy = spec.clone();
        energy.task = job(&model(3, 100., "factors"), "MP2", false).task;
        let reference = run(&Ctx::new(), &energy);
        assert_eq!(reference.energy, result.energy);
        assert_eq!(reference.correlation, result.correlation);
        assert_eq!(selection(&reference), selection(&result));
    }
}

#[test]
fn selection_provenance_and_unmet_warning_are_required_for_cache_reuse() {
    let spec = job(&model(2, 1e-12, "factors"), "MP2", false);
    let expected = run(&Ctx::new(), &spec);
    let key = CacheKey::of(&spec).unwrap();
    let mut store = SqliteStore::in_memory().unwrap();
    store.record(&key, &expected, None).unwrap();
    assert!(
        execute_cached(&Ctx::new(), &spec, Some(&mut store))
            .unwrap()
            .run
            .cached
    );
    for (pointer, replacement) in [
        ("/factorization/interaction/selection", Value::Null),
        (
            "/factorization/interaction/selection/orthogonalizer_hash",
            json!("0".repeat(64)),
        ),
        (
            "/factorization/interaction/selection/rank_search/candidates/0/replacement_bound_ha",
            json!(0.),
        ),
        (
            "/factorization/interaction/selection/rank_search/met",
            json!(true),
        ),
        ("/warnings", json!([])),
    ] {
        let mut wire = serde_json::to_value(&expected).unwrap();
        *wire.pointer_mut(pointer).unwrap() = replacement;
        store
            .record(&key, &serde_json::from_value(wire).unwrap(), None)
            .unwrap();
        let repaired = execute_cached(&Ctx::new(), &spec, Some(&mut store)).unwrap();
        assert!(!repaired.run.cached, "accepted corrupt {pointer}");
        assert_eq!(selection(&repaired), selection(&expected));
        assert_eq!(repaired.warnings, expected.warnings);
    }
    let audited =
        execute_cached_verified(&Ctx::new(), &spec, &mut store, Verification::default()).unwrap();
    assert_ne!(audited.status, Status::Fail);
    assert_eq!(
        audited.cache_audit.as_ref().unwrap().outcome,
        qemicore_common::schema::cache::AuditOutcome::Matched
    );
}

#[test]
fn searched_admission_rank_loss_and_thread_identity_are_explicit() {
    let spec = job(&model(3, 1e-8, "integrals"), "MP2", false);
    let bytes = plan(&spec, u64::MAX).unwrap().memory.required_bytes;
    let ctx = Ctx::new().with_memory_limit(bytes);
    let expected = run(&ctx, &spec);
    for threads in [1, 2, 8] {
        let result = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| run(&Ctx::new(), &spec));
        assert_eq!(result.energy, expected.energy);
        assert_eq!(result.factorization, expected.factorization);
    }
    let mut store = ProbeStore {
        lookups: std::cell::Cell::new(0),
    };
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert_eq!(
        execute_cached(&short, &spec, Some(&mut store))
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    let held = qemicore_tensor::workspace::Reservation::new(&ctx, 1 << 20).unwrap();
    assert_eq!(
        execute_cached(&ctx, &spec, Some(&mut store))
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    drop(held);
    ctx.cancel_token().cancel();
    assert!(execute_cached(&ctx, &spec, Some(&mut store)).is_err());
    assert_eq!(store.lookups.get(), 0);
    let mut projected = spec;
    projected.engine.linear_dependency_threshold = Some(0.8);
    let result = execute(&Ctx::new(), &projected).unwrap();
    assert_eq!(result.status, Status::Fail);
    assert!(result.factorization.is_none());
}
