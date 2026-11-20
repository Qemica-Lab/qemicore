//! Joint angle/coefficient/threshold job allocation: exact accounting, not chemistry certification.
use qemicore_common::{
    ctx::Ctx,
    schema::{
        job::JobSpec,
        result::{CalcResult, Status},
    },
};
use qemicore_resource::encoding::{self, BlockEncoding};
use qemicore_workflow::{
    execute,
    settings::canonical_spec,
    store::{CacheKey, ResultStore, SqliteStore, execute_cached},
};
use serde_json::{Value, json};

fn request(fock: &str, active: bool, target: f64) -> JobSpec {
    let mut v = json!({"mol":{"geom":if active {"O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587"} else {"H 0 0 0\nH 0 0 0.74"}},
        "method":{"method":"RHF","basis":"STO-3G"},"engine":{"fock":fock,"cholesky_threshold":0.01,"stability":{"mode":"off"}},
        "task":{"prop":"resource","precision":0.001,"encoding":{"rotation_bits":12,"coefficient_bits":10,
            "df_allocation":{"algorithm_target_ha":target,"thresholds_ha":[0.0,0.01,1_000_000.0],"min_bits":2,"max_bits":6,"min_rotation_bits":3,"max_rotation_bits":5}}}});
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

fn selected(r: &CalcResult) {
    let resource = r.resource.as_ref().unwrap();
    let value = serde_json::to_value(resource).unwrap();
    let info = &value["df_allocation"];
    assert_eq!(info["method"], encoding::df_allocation::rotations::METHOD);
    assert_eq!(info["min_rotation_bits"], 3);
    assert_eq!(info["max_rotation_bits"], 5);
    let history = info["candidates"].as_array().unwrap();
    assert_eq!(history.len(), 45);
    let c = &history[usize::try_from(info["selected"].as_u64().unwrap()).unwrap()];
    let df = resource
        .encodings
        .iter()
        .find(|e| e.encoding == "double-factorization")
        .unwrap();
    let rotation = df.df_rotation_precision.as_ref().unwrap();
    assert_eq!(c["rotation_bits"], rotation.rotation_bits);
    assert_eq!(c["coefficient_bits"], rotation.coefficient_bits);
    assert_eq!(df.rotation_bits, Some(rotation.rotation_bits));
    assert_eq!(
        c["rotation_bound"].as_f64().unwrap().to_bits(),
        rotation.rotation_bound.to_bits()
    );
    assert_eq!(
        c["coefficient_bound"].as_f64().unwrap().to_bits(),
        rotation.coefficient_bound.to_bits()
    );
    let used = (((info["fixed_bound"].as_f64().unwrap()
        + c["second_factorization_bound"].as_f64().unwrap())
        + c["one_body_bound"].as_f64().unwrap())
        + rotation.coefficient_bound)
        + rotation.rotation_bound;
    assert_eq!(
        c["non_qpe_bound"].as_f64().unwrap().to_bits(),
        used.to_bits()
    );
    let precision = c["qpe_precision"].as_f64().unwrap();
    assert!(precision > 0.0 && used + precision <= info["target"].as_f64().unwrap());
    let cost = encoding::DoubleFactorization {
        rank: df.rank,
        eigenvectors: df.eigenvectors.unwrap(),
        rotation_bits: rotation.rotation_bits,
    }
    .cost(&encoding::Inputs {
        spin_orbitals: 2 * resource.orbitals,
        lambda: df.lambda,
        precision,
        coefficient_bits: rotation.coefficient_bits,
    })
    .unwrap();
    assert_eq!(
        (df.toffolis, df.steps, df.logical_qubits),
        (cost.toffolis, cost.steps, cost.logical_qubits)
    );
    let budget = df.budget.as_ref().unwrap();
    assert_eq!(
        budget.terms.len(),
        resource.budget.as_ref().unwrap().terms.len() + 4
    );
    assert_eq!(
        budget
            .terms
            .iter()
            .filter(|t| t
                .source
                .as_deref()
                .is_some_and(|s| s.starts_with("DF orbital rotation precision:")))
            .count(),
        1
    );
    let report = qemicore_common::report::markdown::render(r).unwrap();
    assert!(report.contains("rotation-width search"));
    assert!(report.contains("rotation bound"));
    assert!(!rotation.convention.contains("excludes rotation error"));
}

#[test]
fn full_active_dense_direct_fitted_jobs_cost_the_actual_joint_candidate() {
    for fock in ["dense", "direct", "df"] {
        for active in [false, true] {
            let spec = request(fock, active, 100.0);
            let result = run(&spec);
            selected(&result);
            let mut v = serde_json::to_value(&spec).unwrap();
            v["task"]["encoding"]
                .as_object_mut()
                .unwrap()
                .remove("df_allocation");
            let baseline = run(&JobSpec::from_json(&v.to_string()).unwrap());
            assert_eq!(result.energy, baseline.energy);
            assert_eq!(result.unc, baseline.unc);
            let a = result.resource.as_ref().unwrap();
            let b = baseline.resource.as_ref().unwrap();
            assert_eq!(a.budget, b.budget);
            assert_eq!(a.encodings[0], b.encodings[0]);
            assert_eq!(a.precision.to_bits(), b.precision.to_bits());
            assert_eq!(
                CalcResult::from_json(&result.to_json().unwrap())
                    .unwrap()
                    .resource,
                result.resource
            );
            let plan = qemicore_workflow::plan(&spec, u64::MAX).unwrap();
            assert_eq!(plan.run_id, result.run.id);
            assert!(plan.memory.required_bytes >= 45 * (320 + 512));
        }
    }
}

#[test]
fn canonical_angle_windows_enable_accounting_and_reject_contradictions() {
    let spec = request("direct", false, 100.0);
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
    let base = serde_json::to_value(&spec).unwrap();
    for (field, value) in [
        ("min_rotation_bits", json!(2)),
        ("max_rotation_bits", json!(65)),
        ("min_rotation_bits", json!(6)),
    ] {
        let mut v = base.clone();
        v["task"]["encoding"]["df_allocation"][field] = value;
        assert!(canonical_spec(&JobSpec::from_json(&v.to_string()).unwrap()).is_err());
    }
    let mut v = base.clone();
    v["task"]["encoding"]["df_rotation_precision"] = json!(false);
    assert!(canonical_spec(&JobSpec::from_json(&v.to_string()).unwrap()).is_err());
    for (missing, expected) in [("min_rotation_bits", 3), ("max_rotation_bits", 64)] {
        let mut v = base.clone();
        v["task"]["encoding"]["df_allocation"]
            .as_object_mut()
            .unwrap()
            .remove(missing);
        let resolved = canonical_spec(&JobSpec::from_json(&v.to_string()).unwrap()).unwrap();
        assert_eq!(
            serde_json::to_value(resolved).unwrap()["task"]["encoding"]["df_allocation"][missing],
            expected
        );
    }
    let mut legacy = base;
    for field in ["min_rotation_bits", "max_rotation_bits"] {
        legacy["task"]["encoding"]["df_allocation"]
            .as_object_mut()
            .unwrap()
            .remove(field);
    }
    let legacy = JobSpec::from_json(&legacy.to_string()).unwrap();
    assert_ne!(CacheKey::of(&spec).unwrap(), CacheKey::of(&legacy).unwrap());
    assert!(
        canonical_spec(&legacy)
            .unwrap()
            .task
            .encoding
            .unwrap()
            .df_rotation_precision
            .is_none()
    );
}

#[test]
fn exhausted_joint_search_keeps_reference_width_and_honest_unmet_history() {
    let spec = request("direct", false, 1e-300);
    let failed = run(&spec);
    let mut v = serde_json::to_value(&spec).unwrap();
    v["task"]["encoding"]
        .as_object_mut()
        .unwrap()
        .remove("df_allocation");
    v["task"]["encoding"]["df_rotation_precision"] = json!(true);
    let baseline = run(&JobSpec::from_json(&v.to_string()).unwrap());
    let a = failed.resource.as_ref().unwrap();
    let expected = &baseline.resource.as_ref().unwrap().encodings;
    let mut rows = a.encodings.clone();
    let diagnostic = rows[1].df_rotation_precision.as_mut().unwrap();
    assert!(
        diagnostic
            .convention
            .contains("an unmet search retains the reference")
    );
    // Only the declared search scope differs; every numeric field, budget,
    // logical cost, offset and other encoding must match the reference.
    diagnostic.convention = expected[1]
        .df_rotation_precision
        .as_ref()
        .unwrap()
        .convention
        .clone();
    assert_eq!(&rows, expected);
    assert!(a.df_allocation.as_ref().unwrap().selected.is_none());
    assert_eq!(
        a.encodings[1]
            .df_rotation_precision
            .as_ref()
            .unwrap()
            .rotation_bits,
        12
    );
    assert!(
        failed
            .warnings
            .iter()
            .any(|w| w.code == "DF_ALLOCATION_UNMET")
    );
    let mut store = SqliteStore::in_memory().unwrap();
    execute_cached(&Ctx::new(), &spec, Some(&mut store)).unwrap();
    assert!(
        execute_cached(&Ctx::new(), &spec, Some(&mut store))
            .unwrap()
            .run
            .cached
    );
}

fn tamper(v: &mut Value, variant: usize) {
    let info = &mut v["resource"]["df_allocation"];
    let index = usize::try_from(info["selected"].as_u64().unwrap()).unwrap();
    match variant {
        0 => info["min_rotation_bits"] = json!(4),
        1 => info["max_rotation_bits"] = json!(6),
        2 => {
            info.as_object_mut().unwrap().remove("min_rotation_bits");
        }
        3 => info["method"] = json!(encoding::df_allocation::METHOD),
        4 => info["candidates"][index]["rotation_bits"] = json!(64),
        5 => info["candidates"][index]["rotation_bound"] = json!(99.0),
        6 => {
            info["candidates"][index]
                .as_object_mut()
                .unwrap()
                .remove("rotation_bound");
        }
        7 => info["candidates"][index]["non_qpe_bound"] = json!(0.0),
        8 => info["candidates"][index]["qpe_precision"] = json!(99.0),
        9 => info["candidates"].as_array_mut().unwrap().swap(0, 1),
        10 => {
            info["candidates"].as_array_mut().unwrap().pop();
        }
        11 => info["candidates"][index]["counts"]["toffolis"] = json!(1),
        12 => info["convention"] = json!("stale"),
        13 => v["resource"]["encodings"][1]["rotation_bits"] = json!(12),
        14 => v["resource"]["encodings"][1]["df_rotation_precision"]["rotation_bits"] = json!(12),
        _ => v["resource"]["encodings"][1]["df_rotation_precision"]["rotation_bound"] = json!(99.0),
    }
}

#[test]
fn joint_angle_histories_and_selected_rows_are_revalidated_before_cache_reuse() {
    let spec = request("direct", false, 100.0);
    let fresh = run(&spec);
    selected(&fresh);
    let key = CacheKey::of(&spec).unwrap();
    let mut store = SqliteStore::in_memory().unwrap();
    for variant in 0..16 {
        let mut v = serde_json::to_value(&fresh).unwrap();
        tamper(&mut v, variant);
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
                .cached
        );
    }
}

#[test]
fn coefficient_bounds_must_agree_across_angle_variants_even_when_each_row_is_consistent() {
    let spec = request("direct", false, 100.0);
    let fresh = run(&spec);
    selected(&fresh);
    let key = CacheKey::of(&spec).unwrap();
    let mut store = SqliteStore::in_memory().unwrap();
    // Exercise both the comparison anchor and later rows in an angle group.
    for angle in 0..3 {
        let mut stale = fresh.clone();
        let info = stale
            .resource
            .as_mut()
            .unwrap()
            .df_allocation
            .as_mut()
            .unwrap();
        let index = info
            .candidates
            .iter()
            .enumerate()
            .find(|(i, c)| i % 3 == angle && Some(*i) != info.selected && c.rank > 0)
            .map(|(i, _)| i)
            .unwrap();
        let c = &mut info.candidates[index];
        let coefficient = c.coefficient_bound.unwrap() + 1_024.0;
        let used = (((info.fixed_bound + c.second_factorization_bound) + c.one_body_bound)
            + coefficient)
            + c.rotation_bound.unwrap();
        assert!(used > info.target);
        c.coefficient_bound = Some(coefficient);
        c.non_qpe_bound = Some(used);
        c.qpe_precision = None;
        c.counts = None;
        c.outcome = "allowance_exhausted".into();
        // Local arithmetic remains valid and removing an unselected candidate
        // cannot change the minimum. Only the cross-angle invariant exposes it.
        store.record(&key, &stale, None).unwrap();
        let refreshed = execute_cached(&Ctx::new(), &spec, Some(&mut store)).unwrap();
        assert!(!refreshed.run.cached, "angle variant {angle}");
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
fn threads_and_simultaneous_sf_thc_leave_other_encodings_unchanged() {
    let mut v = serde_json::to_value(request("direct", false, 100.0)).unwrap();
    v["task"]["encoding"]["sf_allocation"] = json!({"algorithm_target_ha":100.0,"max_bits":6});
    v["task"]["encoding"]["thc"] = json!({"rank":3,"max_iterations":0});
    let spec = JobSpec::from_json(&v.to_string()).unwrap();
    let compute = |threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| run(&spec))
    };
    let first = compute(1);
    selected(&first);
    assert_eq!(first.resource, compute(2).resource);
    assert_eq!(first.resource, compute(8).resource);
    v["task"]["encoding"]
        .as_object_mut()
        .unwrap()
        .remove("df_allocation");
    let baseline = run(&JobSpec::from_json(&v.to_string()).unwrap());
    for row in &baseline.resource.as_ref().unwrap().encodings {
        if row.encoding != "double-factorization" {
            assert_eq!(
                Some(row),
                first
                    .resource
                    .as_ref()
                    .unwrap()
                    .encodings
                    .iter()
                    .find(|e| e.encoding == row.encoding)
            );
        }
    }
}

#[test]
fn live_candidate_cancellation_and_memory_refusals_return_no_selected_result() {
    use qemicore_common::{
        QError,
        ctx::{Progress, ProgressSink},
    };
    use std::sync::Arc;
    struct Cancel(Ctx);
    impl ProgressSink for Cancel {
        fn emit(&self, p: &Progress) {
            if p.stage.ends_with("/df-rotation-allocation-candidate") {
                self.0.cancel_token().cancel();
            }
        }
    }
    let spec = request("direct", false, 100.0);
    let base = Ctx::new();
    let ctx = base.clone().with_progress(Arc::new(Cancel(base)));
    let outcome = execute(&ctx, &spec);
    assert!(ctx.cancel_token().is_cancelled());
    match outcome {
        Err(QError::Cancelled { .. }) => {}
        Ok(r) => {
            assert_eq!(r.error.as_ref().unwrap().code(), "CANCELLED");
            assert!(r.resource.is_none());
        }
        other => panic!("expected cancellation, got {other:?}"),
    }
    assert_eq!(ctx.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(1);
    match execute(&short, &spec) {
        Err(QError::MemoryExceeded { .. }) => {}
        Ok(r) => {
            assert_eq!(r.error.as_ref().unwrap().code(), "MEM_EXCEEDED");
            assert!(r.resource.is_none());
        }
        other => panic!("expected memory refusal, got {other:?}"),
    }
    assert_eq!(short.memory().used(), 0);
}

#[test]
fn independent_audit_detects_consistent_diagnostic_tampering_without_overwriting_cache() {
    use qemicore_common::schema::cache::AuditOutcome;
    use qemicore_workflow::store::{Verification, execute_cached_verified};
    let spec = request("direct", false, 100.0);
    let fresh = run(&spec);
    let mut stale = fresh.clone();
    stale.resource.as_mut().unwrap().encodings[1]
        .df_rotation_precision
        .as_mut()
        .unwrap()
        .branches[0]
        .reconstruction_residual += 0.001;
    let key = CacheKey::of(&spec).unwrap();
    let mut store = SqliteStore::in_memory().unwrap();
    store.record(&key, &stale, None).unwrap();
    assert!(
        execute_cached(&Ctx::new(), &spec, Some(&mut store))
            .unwrap()
            .run
            .cached
    );
    let saved = store.lookup(&key).unwrap().unwrap().to_json().unwrap();
    let audited =
        execute_cached_verified(&Ctx::new(), &spec, &mut store, Verification::default()).unwrap();
    assert_eq!(
        audited.cache_audit.as_ref().unwrap().outcome,
        AuditOutcome::Mismatch
    );
    assert_eq!(audited.resource, fresh.resource);
    assert_eq!(
        saved,
        store.lookup(&key).unwrap().unwrap().to_json().unwrap()
    );
}
