//! Ordinary SF preparation-aware allocation, cache history and standalone arithmetic.
use qemicore_common::{
    ctx::Ctx,
    schema::{
        job::JobSpec,
        result::{CalcResult, Status},
    },
};
use qemicore_resource::encoding::{self, uniform_cost, uniform_encoding::AngleBits};
use qemicore_workflow::{
    execute, settings,
    store::{CacheKey, ResultStore, SqliteStore, execute_cached},
};
use serde_json::{Value, json};

fn request(fock: &str, active: bool, target: f64) -> JobSpec {
    let mut v = json!({"mol":{"geom":if active {"O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587"} else {"H 0 0 0\nH 0 0 0.74"}},
        "method":{"method":"RHF","basis":"STO-3G"},"engine":{"fock":fock,"cholesky_threshold":0.01,"stability":{"mode":"off"}},
        "task":{"prop":"resource","precision":0.001,"encoding":{"sf_allocation":{"algorithm_target_ha":target,"min_bits":8,"max_bits":10,
            "uniform_preparation":{"min_root_bits":6,"max_root_bits":8,"min_conditional_bits":6,"max_conditional_bits":8}}}}});
    if active {
        v["task"]["active_space"] = json!({"selection":"window","electrons":2,"orbitals":2});
    }
    JobSpec::from_json(&v.to_string()).unwrap()
}

fn run(spec: &JobSpec) -> CalcResult {
    let ctx = Ctx::new();
    let r = execute(&ctx, spec).unwrap();
    assert_ne!(r.status, Status::Fail, "{:?}", r.error);
    assert_eq!(ctx.memory().used(), 0);
    r
}

fn check_selected(r: &CalcResult) {
    let resource = r.resource.as_ref().unwrap();
    let sf = &resource.encodings[0];
    let info = sf.allocation.as_ref().unwrap();
    assert_eq!(info.method, encoding::allocation::uniform::METHOD);
    assert_eq!(
        info.candidates.len(),
        (info.max_rank - info.min_rank + 1) * 27
    );
    let selected = info.selected.unwrap_or_else(|| {
        panic!(
            "feasible declared family: run={}, target={}, fixed={}, minimum non-QPE={:?}",
            r.run.id,
            info.target,
            info.fixed_bound,
            info.candidates
                .iter()
                .map(|c| c.non_qpe_bound)
                .min_by(f64::total_cmp)
        )
    });
    let c = &info.candidates[selected];
    let p = c.uniform_preparation.unwrap();
    let actual = sf.uniform_preparation.as_ref().unwrap();
    assert_eq!(
        (p.root_bits, p.conditional_bits),
        (actual.root_bits, actual.conditional_bits)
    );
    assert_eq!(p.bound.to_bits(), actual.bound.to_bits());
    assert_eq!(sf.coefficient_bits, Some(c.coefficient_bits));
    assert_eq!(sf.rank, c.rank);
    let used = (((info.fixed_bound + c.discarded_bound) + c.one_body_bound) + c.coefficient_bound)
        + p.bound;
    assert_eq!(used.to_bits(), c.non_qpe_bound.to_bits());
    assert!(used + c.qpe_precision.unwrap() <= info.target);
    let cost = uniform_cost::single(
        encoding::SingleFactorization { rank: c.rank },
        &encoding::Inputs {
            spin_orbitals: 2 * resource.orbitals,
            lambda: c.lambda,
            precision: c.qpe_precision.unwrap(),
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
            sf.toffolis,
            sf.toffolis_per_step,
            sf.steps,
            sf.logical_qubits
        ),
        (
            cost.toffolis,
            cost.toffolis_per_step,
            cost.steps,
            cost.logical_qubits
        )
    );
    let b = sf.budget.as_ref().unwrap();
    assert_eq!(
        b.terms.len(),
        resource.budget.as_ref().unwrap().terms.len() + 4
    );
    assert_eq!(
        b.terms
            .iter()
            .filter(|t| t
                .source
                .as_deref()
                .is_some_and(|s| s.starts_with("SF/DF uniform preparation:")))
            .count(),
        1
    );
    let factory = qemicore_resource::factory::estimate(
        &Ctx::new(),
        qemicore_resource::SurfaceCode::default(),
        qemicore_resource::Device::default(),
        sf.logical_qubits,
        sf.toffolis,
        qemicore_resource::factory::Settings::default(),
    )
    .unwrap();
    assert_eq!(sf.factory.as_ref(), Some(&factory));
    assert!(sf.energy_offset.is_some());
    let report = qemicore_common::report::markdown::render(r).unwrap();
    assert!(report.contains("Selected preparation bits"));
    assert!(report.contains("included before allocating QPE"));
}

#[test]
fn canonical_strict_windows_preserve_absent_defaults_and_change_identity() {
    let spec = request("direct", false, 1.0);
    let resolved = settings::resolve(&spec).unwrap();
    assert_eq!(
        resolved.spec,
        settings::resolve(&resolved.spec).unwrap().spec
    );
    let mut old = spec.clone();
    old.task
        .encoding
        .as_mut()
        .unwrap()
        .sf_allocation
        .as_mut()
        .unwrap()
        .uniform_preparation = None;
    assert_ne!(CacheKey::of(&spec).unwrap(), CacheKey::of(&old).unwrap());
    assert!(
        !serde_json::to_string(&settings::resolve(&old).unwrap().spec)
            .unwrap()
            .contains("uniform_preparation")
    );
    for (name, value) in [
        ("min_root_bits", 2),
        ("max_root_bits", 65),
        ("min_conditional_bits", 0),
        ("max_conditional_bits", 5),
    ] {
        let mut v = serde_json::to_value(&spec).unwrap();
        v["task"]["encoding"]["sf_allocation"]["uniform_preparation"][name] = json!(value);
        assert!(settings::resolve(&JobSpec::from_json(&v.to_string()).unwrap()).is_err());
    }
    for window in [
        json!({}),
        json!({"min_root_bits":6,"max_root_bits":8,"min_conditional_bits":6,"max_conditional_bits":8,"typo":true}),
    ] {
        let mut v = serde_json::to_value(&spec).unwrap();
        v["task"]["encoding"]["sf_allocation"]["uniform_preparation"] = window;
        assert!(JobSpec::from_json(&v.to_string()).is_err());
    }
}

#[test]
fn selected_full_active_and_all_backends_cost_actual_preparation_without_changing_chemistry() {
    for fock in ["dense", "direct", "df"] {
        for active in [false, true] {
            let mut spec = request(fock, active, 1.0);
            if active {
                // A 0.01-Ha Cholesky cutoff gives the direct active-water
                // projection a 38-Ha inherited bound. Tighten the representation
                // for selected-family coverage, not the 1-Ha allocation target.
                spec.engine.cholesky_threshold = Some(1e-8);
            }
            let result = run(&spec);
            check_selected(&result);
            let mut reference = spec.clone();
            reference.task.encoding.as_mut().unwrap().sf_allocation = None;
            let original = run(&reference);
            assert_eq!(result.energy, original.energy);
            assert_eq!(result.unc, original.unc);
            let (a, b) = (
                result.resource.as_ref().unwrap(),
                original.resource.as_ref().unwrap(),
            );
            assert_eq!(a.budget, b.budget);
            assert_eq!(a.precision.to_bits(), b.precision.to_bits());
            assert_eq!(&a.encodings[1..], &b.encodings[1..]);
            let plan = qemicore_workflow::plan(&spec, u64::MAX).unwrap();
            assert_eq!(plan.run_id, result.run.id);
            assert!(
                plan.memory.required_bytes
                    >= (a.encodings[0].allocation.as_ref().unwrap().candidates.len() * 1024) as u64
            );
        }
    }
}

#[test]
fn unmet_search_retains_reference_and_remains_a_current_cache_hit() {
    for (active, target) in [(false, 1e-20), (true, 1.0)] {
        // Retain the coarse active-water case: inherited approximation error
        // alone must prevent an apparently feasible quantum allocation.
        let spec = request("direct", active, target);
        let mut store = SqliteStore::in_memory().unwrap();
        let r = execute_cached(&Ctx::new(), &spec, Some(&mut store)).unwrap();
        let row = &r.resource.as_ref().unwrap().encodings[0];
        let info = row.allocation.as_ref().unwrap();
        assert!(info.selected.is_none());
        assert!(info.fixed_bound > info.target);
        assert!(info.candidates.iter().all(|c| {
            c.outcome == "allowance_exhausted"
                && c.non_qpe_bound >= info.fixed_bound
                && c.qpe_precision.is_none()
                && c.counts.is_none()
        }));
        assert!(row.uniform_preparation.is_none());
        assert!(r.warnings.iter().any(|w| w.code == "SF_ALLOCATION_UNMET"));
        assert!(
            execute_cached(&Ctx::new(), &spec, Some(&mut store))
                .unwrap()
                .run
                .cached
        );
        let mut reference = spec.clone();
        reference.task.encoding.as_mut().unwrap().sf_allocation = None;
        let original = run(&reference);
        let baseline = &original.resource.as_ref().unwrap().encodings[0];
        assert_eq!(row.budget, baseline.budget);
        assert_eq!(row.toffolis, baseline.toffolis);
        assert_eq!(row.energy_offset, baseline.energy_offset);
    }
}

#[test]
fn every_history_field_and_selected_preparation_are_guarded_on_cache_reuse() {
    let spec = request("direct", false, 1.0);
    let fresh = run(&spec);
    check_selected(&fresh);
    let selected = fresh.resource.as_ref().unwrap().encodings[0]
        .allocation
        .as_ref()
        .unwrap()
        .selected
        .unwrap();
    let key = CacheKey::of(&spec).unwrap();
    let mut store = SqliteStore::in_memory().unwrap();
    for variant in 0..15 {
        let mut value = serde_json::to_value(&fresh).unwrap();
        let row = &mut value["resource"]["encodings"][0];
        match variant {
            0 => row["allocation"]["method"] = json!("old"),
            1 => row["allocation"]["uniform_preparation"] = Value::Null,
            2 => row["allocation"]["uniform_preparation"]["max_root_bits"] = json!(7),
            3 => row["allocation"]["candidates"][0]["uniform_preparation"] = Value::Null,
            4 => row["allocation"]["candidates"][0]["uniform_preparation"]["root_bits"] = json!(64),
            5 => row["allocation"]["candidates"][0]["uniform_preparation"]["bound"] = json!(0.5),
            6 => row["allocation"]["candidates"][selected]["qpe_precision"] = json!(0.25),
            7 => row["allocation"]["selected"] = Value::Null,
            8 => row["uniform_preparation"] = Value::Null,
            9 => row["uniform_preparation"]["root_bits"] = json!(64),
            10 => row["toffolis"] = json!(1),
            11 => row["factory"] = Value::Null,
            12 => {
                row["budget"]["terms"].as_array_mut().unwrap().pop();
            }
            13 => {
                row["allocation"]["candidates"]
                    .as_array_mut()
                    .unwrap()
                    .reverse();
            }
            _ => value["resource"]["encodings"] = json!([]),
        }
        let altered = CalcResult::from_json(&value.to_string()).unwrap();
        store.record(&key, &altered, None).unwrap();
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
fn inconsistent_shared_candidate_fields_refresh_even_when_allowance_arithmetic_matches() {
    // Exhausted outcomes have no counts to expose a fabricated lambda or bound.
    let spec = request("direct", false, 1e-20);
    let fresh = run(&spec);
    let key = CacheKey::of(&spec).unwrap();
    let mut store = SqliteStore::in_memory().unwrap();
    for variant in 0..7 {
        let mut altered = fresh.clone();
        let info = altered.resource.as_mut().unwrap().encodings[0]
            .allocation
            .as_mut()
            .unwrap();
        assert!(info.selected.is_none());
        // A single preparation sibling, or the entire first coefficient-width
        // group: representation invariants must also hold across coefficient
        // widths, while coefficient error itself may change between groups.
        let (indices, field) = if variant < 4 {
            (1..2, variant)
        } else {
            (0..9, variant - 4)
        };
        for index in indices {
            let c = &mut info.candidates[index];
            match field {
                0 => c.lambda += 0.125,
                1 => c.discarded_bound += 0.125,
                2 => c.one_body_bound += 0.125,
                _ => c.coefficient_bound += 0.125,
            }
            c.non_qpe_bound = (((info.fixed_bound + c.discarded_bound) + c.one_body_bound)
                + c.coefficient_bound)
                + c.uniform_preparation.unwrap().bound;
            assert_eq!(c.outcome, "allowance_exhausted");
            assert!(c.non_qpe_bound > info.target);
            assert!(c.counts.is_none() && c.qpe_precision.is_none());
        }
        store.record(&key, &altered, None).unwrap();
        let refreshed = execute_cached(&Ctx::new(), &spec, Some(&mut store)).unwrap();
        assert!(!refreshed.run.cached, "inconsistent shared field {variant}");
        assert_eq!(refreshed.resource, fresh.resource);
        assert!(
            execute_cached(&Ctx::new(), &spec, Some(&mut store))
                .unwrap()
                .run
                .cached
        );
    }
}

#[test]
fn additive_result_fields_and_thread_histories_are_stable_with_other_searches() {
    let mut value = serde_json::to_value(request("direct", false, 1.0)).unwrap();
    value["task"]["encoding"]["df_allocation"] =
        json!({"algorithm_target_ha":1.0,"thresholds_ha":[0.0,0.01],"min_bits":8,"max_bits":10});
    value["task"]["encoding"]["thc"] = json!({"rank":2,"max_iterations":5});
    value["task"]["encoding"]["parallel_factory"] = json!({"factories":3});
    let spec = JobSpec::from_json(&value.to_string()).unwrap();
    let run_threads = |threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| run(&spec))
    };
    let first = run_threads(1);
    check_selected(&first);
    for threads in [2, 8] {
        assert_eq!(run_threads(threads).resource, first.resource);
    }
    value["task"]["encoding"]
        .as_object_mut()
        .unwrap()
        .remove("sf_allocation");
    let other = run(&JobSpec::from_json(&value.to_string()).unwrap());
    assert_eq!(
        &first.resource.as_ref().unwrap().encodings[1..],
        &other.resource.as_ref().unwrap().encodings[1..]
    );
    assert_eq!(
        first.resource.as_ref().unwrap().df_allocation,
        other.resource.as_ref().unwrap().df_allocation
    );
    let mut value = serde_json::to_value(&first).unwrap();
    let info = &mut value["resource"]["encodings"][0]["allocation"];
    info["uniform_preparation"]["future"] = json!(true);
    for c in info["candidates"].as_array_mut().unwrap() {
        c["uniform_preparation"]["future"] = json!(true);
    }
    assert_eq!(
        CalcResult::from_json(&value.to_string()).unwrap().resource,
        first.resource
    );
}

#[test]
fn full_audit_detects_coherent_unselected_history_tampering_and_preserves_evidence() {
    use qemicore_common::schema::cache::AuditOutcome;
    use qemicore_workflow::store::{Verification, execute_cached_verified};
    let spec = request("direct", false, 1e-20);
    let fresh = run(&spec);
    let key = CacheKey::of(&spec).unwrap();
    let mut altered = fresh.clone();
    let info = altered.resource.as_mut().unwrap().encodings[0]
        .allocation
        .as_mut()
        .unwrap();
    assert!(info.selected.is_none());
    let c = &mut info.candidates[0];
    let p = c.uniform_preparation.as_mut().unwrap();
    p.bound += 0.001;
    c.non_qpe_bound = (((info.fixed_bound + c.discarded_bound) + c.one_body_bound)
        + c.coefficient_bound)
        + p.bound;
    assert_eq!(c.outcome, "allowance_exhausted");
    let mut store = SqliteStore::in_memory().unwrap();
    store.record(&key, &altered, None).unwrap();
    assert!(
        execute_cached(&Ctx::new(), &spec, Some(&mut store))
            .unwrap()
            .run
            .cached,
        "arithmetic freshness cannot reconstruct an unselected candidate's chemistry"
    );
    let stored = store.lookup(&key).unwrap().unwrap().to_json().unwrap();
    let audited =
        execute_cached_verified(&Ctx::new(), &spec, &mut store, Verification::default()).unwrap();
    assert_eq!(
        audited.cache_audit.as_ref().unwrap().outcome,
        AuditOutcome::Mismatch
    );
    assert_eq!(audited.resource, fresh.resource);
    assert_eq!(
        store.lookup(&key).unwrap().unwrap().to_json().unwrap(),
        stored
    );
}

#[test]
fn live_candidate_cancellation_returns_no_partial_resource_and_releases_memory() {
    use qemicore_common::{
        QError,
        ctx::{Progress, ProgressSink},
    };
    use std::sync::Arc;
    struct Stop(Ctx);
    impl ProgressSink for Stop {
        fn emit(&self, p: &Progress) {
            if p.stage.ends_with("sf-uniform-allocation-candidate") && p.fraction.is_some() {
                self.0.cancel_token().cancel();
            }
        }
    }
    let base = Ctx::new();
    let ctx = base.clone().with_progress(Arc::new(Stop(base)));
    match execute(&ctx, &request("direct", false, 1.0)) {
        Err(QError::Cancelled { .. }) => {}
        Ok(result) => {
            assert_eq!(result.status, Status::Fail);
            assert!(result.resource.is_none());
        }
        other => panic!("unexpected cancellation outcome: {other:?}"),
    }
    assert!(ctx.cancel_token().is_cancelled());
    assert_eq!(ctx.memory().used(), 0);
}
