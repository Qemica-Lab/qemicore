//! Complete declared DF preparation families, selected rows and cache evidence.
use qemicore_common::{
    ctx::Ctx,
    schema::{
        job::JobSpec,
        result::{CalcResult, EncodingInfo, Status},
    },
};
use qemicore_resource::encoding::{self, uniform_cost, uniform_encoding::AngleBits};
use qemicore_workflow::{
    execute,
    settings::canonical_spec,
    store::{CacheKey, ResultStore, SqliteStore, execute_cached},
};
use serde_json::{Value, json};

fn request(fock: &str, active: bool, target: f64) -> JobSpec {
    let mut value = json!({"mol":{"geom":if active {"O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587"} else {"H 0 0 0\nH 0 0 0.74"}},
        "method":{"method":"RHF","basis":"STO-3G"},"engine":{"fock":fock,"cholesky_threshold":0.01,"stability":{"mode":"off"}},
        "task":{"prop":"resource","precision":0.001,"encoding":{"df_allocation":{"algorithm_target_ha":target,
            "thresholds_ha":[0.0,0.01,1_000_000.0],"min_bits":8,"max_bits":9,"min_rotation_bits":8,"max_rotation_bits":9,
            "uniform_preparation":{"min_root_bits":6,"max_root_bits":7,"min_conditional_bits":6,"max_conditional_bits":7}}}}});
    if active {
        value["task"]["active_space"] = json!({"selection":"window","electrons":2,"orbitals":2});
    }
    JobSpec::from_json(&value.to_string()).unwrap()
}

fn run(spec: &JobSpec) -> CalcResult {
    let ctx = Ctx::new();
    let result = execute(&ctx, spec).unwrap();
    assert_ne!(result.status, Status::Fail, "{:?}", result.error);
    assert_eq!(ctx.memory().used(), 0);
    result
}

fn check(result: &CalcResult) {
    let r = result.resource.as_ref().unwrap();
    let a = r.df_allocation.as_ref().unwrap();
    assert_eq!(a.method, encoding::df_allocation::uniform::METHOD);
    assert_eq!(a.candidates.len(), 48);
    for c in &a.candidates[32..] {
        assert_eq!(c.outcome, "no_retained_factors");
        assert!(c.uniform_preparation.unwrap().bound.is_none());
        assert!(c.rotation_bound.is_none() && c.counts.is_none());
    }
    let selected = a.selected.unwrap_or_else(|| {
        panic!(
            "feasible native family: run={}, target={}, fixed={}, minimum non-QPE={:?}",
            result.run.id,
            a.target,
            a.fixed_bound,
            a.candidates
                .iter()
                .filter_map(|c| c.non_qpe_bound)
                .min_by(f64::total_cmp)
        )
    });
    let c = &a.candidates[selected];
    let p = c.uniform_preparation.unwrap();
    let row = r
        .encodings
        .iter()
        .find(|e| e.encoding == "double-factorization")
        .unwrap();
    let u = row.uniform_preparation.as_ref().unwrap();
    let rotation = row.df_rotation_precision.as_ref().unwrap();
    assert_eq!(
        (u.root_bits, u.conditional_bits),
        (p.root_bits, p.conditional_bits)
    );
    assert_eq!(u.bound.to_bits(), p.bound.unwrap().to_bits());
    assert_eq!(
        rotation.rotation_bound.to_bits(),
        c.rotation_bound.unwrap().to_bits()
    );
    assert_eq!(
        rotation.coefficient_bound.to_bits(),
        c.coefficient_bound.unwrap().to_bits()
    );
    let used = ((((a.fixed_bound + c.second_factorization_bound) + c.one_body_bound)
        + c.coefficient_bound.unwrap())
        + c.rotation_bound.unwrap())
        + p.bound.unwrap();
    assert_eq!(used.to_bits(), c.non_qpe_bound.unwrap().to_bits());
    let precision = c.qpe_precision.unwrap();
    assert!(precision > 0.0 && used + precision <= a.target);
    let cost = uniform_cost::double(
        encoding::DoubleFactorization {
            rank: c.rank,
            eigenvectors: c.eigenvectors,
            rotation_bits: c.rotation_bits.unwrap(),
        },
        &encoding::Inputs {
            spin_orbitals: 2 * r.orbitals,
            lambda: row.lambda,
            precision,
            coefficient_bits: c.coefficient_bits,
        },
        AngleBits {
            root: p.root_bits,
            conditional: p.conditional_bits,
        },
    )
    .unwrap();
    assert_eq!(
        (
            row.toffolis_per_step,
            row.steps,
            row.toffolis,
            row.logical_qubits,
            row.preparation_rotation_bits
        ),
        (
            cost.toffolis_per_step,
            cost.steps,
            cost.toffolis,
            cost.logical_qubits,
            Some(cost.rotation_bits)
        )
    );
    check_budget_and_report(result, row);
}

fn check_budget_and_report(result: &CalcResult, row: &EncodingInfo) {
    let r = result.resource.as_ref().unwrap();
    assert_eq!(
        row.budget.as_ref().unwrap().terms.len(),
        r.budget.as_ref().unwrap().terms.len() + 5
    );
    for prefix in [
        "DF orbital rotation precision:",
        "SF/DF uniform preparation:",
    ] {
        assert_eq!(
            row.budget
                .as_ref()
                .unwrap()
                .terms
                .iter()
                .filter(|t| t.source.as_deref().is_some_and(|s| s.starts_with(prefix)))
                .count(),
            1
        );
    }
    assert!(row.energy_offset.is_some());
    let factory = qemicore_resource::factory::estimate(
        &Ctx::new(),
        qemicore_resource::SurfaceCode::default(),
        qemicore_resource::Device::default(),
        row.logical_qubits,
        row.toffolis,
        qemicore_resource::factory::Settings::default(),
    )
    .unwrap();
    assert_eq!(row.factory.as_ref(), Some(&factory));
    let report = qemicore_common::report::markdown::render(result).unwrap();
    assert!(report.contains("Preparation-width search"));
    assert!(report.contains("uniform preparation bound"));
}

#[test]
fn full_active_dense_direct_fitted_jobs_preserve_chemistry_and_cost_selected_preparation() {
    for fock in ["dense", "direct", "df"] {
        for active in [false, true] {
            let mut spec = request(fock, active, 1.0);
            if active {
                // The coarse direct active-water projection alone exceeds the
                // target. Improve that representation, not the target or gates.
                spec.engine.cholesky_threshold = Some(1e-8);
            }
            let result = run(&spec);
            check(&result);
            let mut reference = spec.clone();
            reference.task.encoding.as_mut().unwrap().df_allocation = None;
            let baseline = run(&reference);
            assert_eq!(result.energy, baseline.energy);
            assert_eq!(result.unc, baseline.unc);
            let (a, b) = (
                result.resource.as_ref().unwrap(),
                baseline.resource.as_ref().unwrap(),
            );
            assert_eq!(a.encodings[0], b.encodings[0]);
            assert_eq!(a.budget, b.budget);
            assert_eq!(a.precision.to_bits(), b.precision.to_bits());
            let plan = qemicore_workflow::plan(&spec, u64::MAX).unwrap();
            assert_eq!(plan.run_id, result.run.id);
            assert!(plan.memory.required_bytes >= 48 * 1024);
        }
    }
    // H2 and CAS(2,2) may have entirely valid power-of-two registers. Exercise
    // the ordinary job's nonzero preparation term with all seven water MOs.
    let mut water = request("direct", true, 100.0);
    water.task.active_space = None;
    let mut store = SqliteStore::in_memory().unwrap();
    let result = execute_cached(&Ctx::new(), &water, Some(&mut store)).unwrap();
    check(&result);
    let row = result
        .resource
        .as_ref()
        .unwrap()
        .encodings
        .iter()
        .find(|e| e.encoding == "double-factorization")
        .unwrap();
    let preparation = row.uniform_preparation.as_ref().unwrap();
    assert!(preparation.bound > 0.0);
    assert!(
        preparation
            .branches
            .iter()
            .any(|b| b.preparation.failure_probability > 0.0)
    );
    assert!(
        execute_cached(&Ctx::new(), &water, Some(&mut store))
            .unwrap()
            .run
            .cached
    );
}

#[test]
fn strict_windows_canonical_defaults_and_contradictions() {
    let spec = request("direct", false, 1.0);
    let canonical = canonical_spec(&spec).unwrap();
    assert_eq!(canonical_spec(&canonical).unwrap(), canonical);
    assert_eq!(
        canonical
            .task
            .encoding
            .as_ref()
            .unwrap()
            .df_rotation_precision,
        Some(true)
    );
    let mut omitted = spec.clone();
    let a = omitted
        .task
        .encoding
        .as_mut()
        .unwrap()
        .df_allocation
        .as_mut()
        .unwrap();
    a.min_rotation_bits = None;
    a.max_rotation_bits = None;
    let resolved = canonical_spec(&omitted).unwrap();
    let a = resolved
        .task
        .encoding
        .as_ref()
        .unwrap()
        .df_allocation
        .as_ref()
        .unwrap();
    assert_eq!(
        (a.min_rotation_bits, a.max_rotation_bits),
        (Some(3), Some(64))
    );
    let capabilities = qemicore_workflow::capabilities::capabilities_document().unwrap();
    let encoding = &capabilities["resource_encoding"];
    assert_eq!(
        encoding["df_allocation"]["uniform_preparation"]["enables_orbital_accounting"],
        true
    );
    assert!(
        encoding["df_rotation_precision"]["allocation"]
            .as_str()
            .unwrap()
            .contains("uniform_preparation")
    );
    let mut no = spec.clone();
    no.task.encoding.as_mut().unwrap().df_rotation_precision = Some(false);
    assert!(canonical_spec(&no).is_err());
    no = spec.clone();
    no.task.encoding.as_mut().unwrap().uniform_preparation =
        Some(qemicore_common::schema::uniform_preparation::Spec {
            root_bits: 8,
            conditional_bits: 8,
        });
    assert!(canonical_spec(&no).is_err());
    for (name, v) in [
        ("min_root_bits", 2),
        ("max_root_bits", 65),
        ("min_conditional_bits", 8),
        ("max_conditional_bits", 2),
    ] {
        let mut value = serde_json::to_value(&spec).unwrap();
        value["task"]["encoding"]["df_allocation"]["uniform_preparation"][name] = json!(v);
        assert!(canonical_spec(&JobSpec::from_json(&value.to_string()).unwrap()).is_err());
    }
    for value in [
        json!({}),
        json!({"min_root_bits":6,"max_root_bits":7,"min_conditional_bits":6,"max_conditional_bits":7,"typo":true}),
    ] {
        let mut v = serde_json::to_value(&spec).unwrap();
        v["task"]["encoding"]["df_allocation"]["uniform_preparation"] = value;
        assert!(JobSpec::from_json(&v.to_string()).is_err());
    }
    let mut legacy = spec;
    legacy
        .task
        .encoding
        .as_mut()
        .unwrap()
        .df_allocation
        .as_mut()
        .unwrap()
        .uniform_preparation = None;
    let value = serde_json::to_value(canonical_spec(&legacy).unwrap()).unwrap();
    assert!(
        value["task"]["encoding"]["df_allocation"]
            .get("uniform_preparation")
            .is_none()
    );
}

#[test]
fn preparation_verification_does_not_claim_complete_accuracy() {
    let capabilities = qemicore_workflow::capabilities::capabilities_document().unwrap();
    let allocation = &capabilities["resource_encoding"]["df_allocation"];
    assert_eq!(
        allocation["uniform_preparation"]["verification_in_progress"],
        false
    );
    assert_eq!(allocation["complete_accuracy_certified"], false);
}

#[test]
fn unmet_reference_and_empty_search_history_are_not_fabricated_preparations() {
    for (empty, active, target) in [
        (false, false, 1e-20),
        (true, false, 1e-20),
        (false, true, 1.0),
    ] {
        let mut spec = request("direct", active, target);
        if empty {
            spec.task
                .encoding
                .as_mut()
                .unwrap()
                .df_allocation
                .as_mut()
                .unwrap()
                .thresholds_ha = vec![qemicore_common::units::Energy::hartree(1e6)];
        }
        let mut store = SqliteStore::in_memory().unwrap();
        let r = execute_cached(&Ctx::new(), &spec, Some(&mut store)).unwrap();
        assert_ne!(r.status, Status::Fail, "{:?}", r.error);
        let resource = r.resource.as_ref().unwrap();
        let info = resource.df_allocation.as_ref().unwrap();
        assert!(info.selected.is_none());
        assert!(info.fixed_bound > info.target);
        for c in &info.candidates {
            assert!(c.qpe_precision.is_none() && c.counts.is_none());
            if c.rank == 0 {
                assert_eq!(c.outcome, "no_retained_factors");
                assert!(c.non_qpe_bound.is_none());
                assert!(c.uniform_preparation.unwrap().bound.is_none());
            } else {
                assert_eq!(c.outcome, "allowance_exhausted");
                assert!(c.non_qpe_bound.unwrap() >= info.fixed_bound);
            }
        }
        assert!(
            resource
                .encodings
                .iter()
                .all(|r| r.uniform_preparation.is_none())
        );
        assert!(r.warnings.iter().any(|w| w.code == "DF_ALLOCATION_UNMET"));
        assert!(
            execute_cached(&Ctx::new(), &spec, Some(&mut store))
                .unwrap()
                .run
                .cached
        );
        let mut reference = spec;
        reference.task.encoding.as_mut().unwrap().df_allocation = None;
        reference
            .task
            .encoding
            .as_mut()
            .unwrap()
            .df_rotation_precision = Some(true);
        let mut expected = run(&reference).resource.unwrap().encodings;
        // An unmet search preserves the reference's numerical representation,
        // but its rotation diagnostic must still describe the attempted search.
        let rotation = expected
            .iter_mut()
            .find(|row| row.encoding == "double-factorization")
            .unwrap()
            .df_rotation_precision
            .as_mut()
            .unwrap();
        let reference_claim =
            "existing DF allocation excludes rotation error from its searched allowance";
        assert!(rotation.convention.contains(reference_claim));
        rotation.convention = rotation.convention.replace(
            reference_claim,
            "rotation-aware DF allocation includes rotation error for every searched candidate; an unmet search retains the reference without claiming the allowance is met",
        );
        assert_eq!(resource.encodings, expected);
    }
}

#[test]
fn selected_and_unselected_history_and_preparation_metadata_are_cache_guarded() {
    let spec = request("direct", false, 1.0);
    let fresh = run(&spec);
    check(&fresh);
    let a = fresh
        .resource
        .as_ref()
        .unwrap()
        .df_allocation
        .as_ref()
        .unwrap();
    let selected = a.selected.unwrap();
    let df = fresh
        .resource
        .as_ref()
        .unwrap()
        .encodings
        .iter()
        .position(|r| r.encoding == "double-factorization")
        .unwrap();
    let key = CacheKey::of(&spec).unwrap();
    let mut store = SqliteStore::in_memory().unwrap();
    for variant in 0..18 {
        let mut v = serde_json::to_value(&fresh).unwrap();
        match variant {
            0 => v["resource"]["df_allocation"]["method"] = json!("old"),
            1 => v["resource"]["df_allocation"]["uniform_preparation"] = Value::Null,
            2 => v["resource"]["df_allocation"]["uniform_preparation"]["max_root_bits"] = json!(8),
            3 => {
                v["resource"]["df_allocation"]["candidates"][0]["uniform_preparation"] =
                    Value::Null;
            }
            4 => {
                v["resource"]["df_allocation"]["candidates"][0]["uniform_preparation"]["root_bits"] =
                    json!(64);
            }
            5 => {
                v["resource"]["df_allocation"]["candidates"][selected]["uniform_preparation"]["bound"] =
                    json!(0.5);
            }
            6 => {
                v["resource"]["df_allocation"]["candidates"][selected]["qpe_precision"] =
                    json!(0.25);
            }
            7 => v["resource"]["df_allocation"]["selected"] = Value::Null,
            8 => v["resource"]["encodings"][df]["uniform_preparation"] = Value::Null,
            9 => {
                v["resource"]["encodings"][df]["uniform_preparation"]["conditional_bits"] =
                    json!(64);
            }
            10 => v["resource"]["encodings"][df]["toffolis"] = json!(1),
            11 => v["resource"]["encodings"][df]["factory"] = Value::Null,
            12 => {
                v["resource"]["encodings"][df]["budget"]["terms"]
                    .as_array_mut()
                    .unwrap()
                    .pop();
            }
            13 => v["resource"]["df_allocation"]["candidates"]
                .as_array_mut()
                .unwrap()
                .reverse(),
            14 => {
                v["resource"]["df_allocation"]["candidates"][32]["uniform_preparation"]["bound"] =
                    json!(0.0);
            }
            15 => {
                v["resource"]["df_allocation"]["candidates"][selected]["rotation_bound"] =
                    json!(0.25);
            }
            16 => v["resource"]["encodings"][df]["df_rotation_precision"] = Value::Null,
            _ => v["resource"]["encodings"] = json!([]),
        }
        store
            .record(&key, &CalcResult::from_json(&v.to_string()).unwrap(), None)
            .unwrap();
        let refreshed = execute_cached(&Ctx::new(), &spec, Some(&mut store)).unwrap();
        assert!(!refreshed.run.cached, "variant {variant}");
        assert_eq!(refreshed.resource, fresh.resource);
        assert!(
            execute_cached(&Ctx::new(), &spec, Some(&mut store))
                .unwrap()
                .run
                .cached,
            "fresh {variant}"
        );
    }
}

#[test]
fn additive_results_and_threads_coexist_with_sf_thc_and_parallel_factories() {
    let mut v = serde_json::to_value(request("direct", false, 1.0)).unwrap();
    v["task"]["encoding"]["sf_allocation"] = json!({"algorithm_target_ha":1.0,"min_bits":8,"max_bits":9,"uniform_preparation":{"min_root_bits":6,"max_root_bits":7,"min_conditional_bits":6,"max_conditional_bits":7}});
    v["task"]["encoding"]["thc"] = json!({"rank":2,"max_iterations":5});
    v["task"]["encoding"]["parallel_factory"] = json!({"factories":3});
    let spec = JobSpec::from_json(&v.to_string()).unwrap();
    let threaded = |n| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build()
            .unwrap()
            .install(|| run(&spec))
    };
    let first = threaded(1);
    check(&first);
    for n in [2, 8] {
        assert_eq!(threaded(n).resource, first.resource);
    }
    v["task"]["encoding"]
        .as_object_mut()
        .unwrap()
        .remove("df_allocation");
    let baseline = run(&JobSpec::from_json(&v.to_string()).unwrap());
    let others = |r: &CalcResult| {
        r.resource
            .as_ref()
            .unwrap()
            .encodings
            .iter()
            .filter(|e| e.encoding != "double-factorization")
            .cloned()
            .collect::<Vec<_>>()
    };
    assert_eq!(others(&first), others(&baseline));
    let mut store = SqliteStore::in_memory().unwrap();
    let key = CacheKey::of(&spec).unwrap();
    store.record(&key, &first, None).unwrap();
    assert!(
        execute_cached(&Ctx::new(), &spec, Some(&mut store))
            .unwrap()
            .run
            .cached
    );
    let mut v = serde_json::to_value(&first).unwrap();
    let a = &mut v["resource"]["df_allocation"];
    a["uniform_preparation"]["future"] = json!(true);
    for c in a["candidates"].as_array_mut().unwrap() {
        c["uniform_preparation"]["future"] = json!(true);
    }
    assert_eq!(
        CalcResult::from_json(&v.to_string()).unwrap().resource,
        first.resource
    );
}

#[test]
fn full_audit_replays_coherent_unselected_history_without_overwriting_evidence() {
    use qemicore_common::schema::cache::AuditOutcome;
    use qemicore_workflow::store::{Verification, execute_cached_verified};
    let spec = request("direct", false, 1e-20);
    let fresh = run(&spec);
    let mut altered = fresh.clone();
    let a = altered
        .resource
        .as_mut()
        .unwrap()
        .df_allocation
        .as_mut()
        .unwrap();
    assert!(a.selected.is_none());
    let c = &mut a.candidates[0];
    let p = c.uniform_preparation.as_mut().unwrap();
    p.bound = Some(p.bound.unwrap() + 0.001);
    c.non_qpe_bound = Some(
        ((((a.fixed_bound + c.second_factorization_bound) + c.one_body_bound)
            + c.coefficient_bound.unwrap())
            + c.rotation_bound.unwrap())
            + p.bound.unwrap(),
    );
    let key = CacheKey::of(&spec).unwrap();
    let mut store = SqliteStore::in_memory().unwrap();
    store.record(&key, &altered, None).unwrap();
    assert!(
        execute_cached(&Ctx::new(), &spec, Some(&mut store))
            .unwrap()
            .run
            .cached,
        "arithmetic checks cannot reconstruct unselected chemistry"
    );
    let before = store.lookup(&key).unwrap().unwrap().to_json().unwrap();
    let r =
        execute_cached_verified(&Ctx::new(), &spec, &mut store, Verification::default()).unwrap();
    assert_eq!(r.cache_audit.unwrap().outcome, AuditOutcome::Mismatch);
    assert_eq!(r.resource, fresh.resource);
    assert_eq!(
        store.lookup(&key).unwrap().unwrap().to_json().unwrap(),
        before
    );
}

#[test]
fn live_candidate_cancellation_releases_memory_without_partial_resource() {
    use qemicore_common::{
        QError,
        ctx::{Progress, ProgressSink},
    };
    use std::sync::Arc;
    struct Stop(Ctx);
    impl ProgressSink for Stop {
        fn emit(&self, p: &Progress) {
            if p.stage.ends_with("df-uniform-allocation-candidate") && p.fraction.is_some() {
                self.0.cancel_token().cancel();
            }
        }
    }
    let base = Ctx::new();
    let ctx = base.clone().with_progress(Arc::new(Stop(base)));
    match execute(&ctx, &request("direct", false, 1.0)) {
        Err(QError::Cancelled { .. }) => {}
        Ok(r) => {
            assert_eq!(r.status, Status::Fail);
            assert!(r.resource.is_none());
        }
        other => panic!("unexpected cancellation outcome: {other:?}"),
    }
    assert_eq!(ctx.memory().used(), 0);
}
