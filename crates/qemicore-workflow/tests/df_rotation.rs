//! Native opt-in DF angle budgets. Predeclared fine-width bound < 2e-12 Ha.
use qemicore_common::{
    QError,
    ctx::Ctx,
    schema::{
        job::JobSpec,
        result::{CalcResult, Status},
    },
};
use qemicore_resource::encoding::{df_precision, df_rotation};
use qemicore_workflow::{
    execute,
    settings::canonical_spec,
    store::{CacheKey, ResultStore, SqliteStore, execute_cached},
};
use serde_json::{Value, json};

fn request(fock: &str, active: bool, bits: u32) -> JobSpec {
    let mut v = json!({"mol":{"geom":if active {"O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587"} else {"H 0 0 0\nH 0 0 0.74"}},"method":{"method":"RHF","basis":"STO-3G"},"engine":{"fock":fock,"cholesky_threshold":0.01,"stability":{"mode":"off"}},"task":{"prop":"resource","precision":0.001,"encoding":{"df_rotation_precision":true,"rotation_bits":bits,"coefficient_bits":10}}});
    if active {
        v["task"]["active_space"] = json!({"selection":"window","electrons":2,"orbitals":2});
    }
    JobSpec::from_json(&v.to_string()).unwrap()
}

fn run(spec: &JobSpec) -> CalcResult {
    let ctx = Ctx::new();
    let result = execute(&ctx, spec).unwrap();
    assert_ne!(result.status, Status::Fail, "{:?}", result.error);
    assert_eq!(ctx.memory().used(), 0);
    result
}

fn check(result: &CalcResult, bits: u32) {
    use qemicore_common::schema::error_term::{ConfidenceBasis, TermKind};
    let resource = result.resource.as_ref().unwrap();
    let row = &resource.encodings[1];
    let p = row.df_rotation_precision.as_ref().unwrap();
    let c = row.df_coefficient_precision.as_ref().unwrap();
    assert_eq!(p.method, df_rotation::METHOD);
    assert_eq!(p.rotation_bits, bits);
    assert_eq!(row.coefficient_bits, Some(p.coefficient_bits));
    assert_eq!(p.coefficient_bound.to_bits(), c.bound.to_bits());
    assert_eq!(
        p.combined_bound.to_bits(),
        (c.bound + p.rotation_bound).to_bits()
    );
    assert_eq!(p.branches.len(), c.branches.len());
    for (b, &count) in p.branches.iter().zip(&c.conditional_eigenvalues) {
        assert_eq!(b.angles, count * (resource.orbitals - 1));
    }
    let budget = row.budget.as_ref().unwrap();
    let terms: Vec<_> = budget
        .terms
        .iter()
        .filter(|t| {
            t.source
                .as_deref()
                .is_some_and(|s| s.starts_with("DF orbital rotation precision:"))
        })
        .collect();
    assert_eq!(terms.len(), 1);
    assert_eq!(terms[0].magnitude().to_bits(), p.rotation_bound.to_bits());
    assert_eq!(terms[0].kind, TermKind::Numeric);
    assert_eq!(terms[0].basis, ConfidenceBasis::Bound);
    assert!(budget.omitted.iter().any(|s| s == df_rotation::OMISSION));
    assert!(!budget.omitted.iter().any(|s| s == df_precision::OMISSION));
    assert!(row.model.contains(df_rotation::OMISSION));
    assert!(resource.encodings[0].df_rotation_precision.is_none());
    let report = qemicore_common::report::markdown::render(result).unwrap();
    assert!(report.contains("double-factorization orbital rotation precision"));
    assert!(report.contains("coefficient term is not counted twice"));
    assert!(report.contains("existing DF allocation excludes rotation error"));
}

#[test]
fn full_active_dense_direct_fitted_jobs_add_one_term_and_preserve_chemistry() {
    for fock in ["dense", "direct", "df"] {
        for active in [false, true] {
            let spec = request(fock, active, 3);
            let coarse = run(&spec);
            let fine = run(&request(fock, active, 64));
            let mut reference = spec.clone();
            reference
                .task
                .encoding
                .as_mut()
                .unwrap()
                .df_rotation_precision = None;
            let base = run(&reference);
            check(&coarse, 3);
            check(&fine, 64);
            assert_eq!(coarse.energy, base.energy);
            assert_eq!(coarse.energy, fine.energy);
            assert_eq!(coarse.unc, base.unc);
            let a = coarse.resource.as_ref().unwrap();
            let b = base.resource.as_ref().unwrap();
            assert_eq!(a.budget, b.budget);
            assert_eq!(a.encodings[0], b.encodings[0]);
            assert_eq!(a.encodings[1].energy_offset, b.encodings[1].energy_offset);
            assert_eq!(a.encodings[1].toffolis, b.encodings[1].toffolis);
            assert_eq!(
                a.encodings[1].df_coefficient_precision,
                b.encodings[1].df_coefficient_precision
            );
            assert!(
                fine.resource.as_ref().unwrap().encodings[1]
                    .df_rotation_precision
                    .as_ref()
                    .unwrap()
                    .rotation_bound
                    < 2e-12
            );
            assert!(b.encodings[1].df_rotation_precision.is_none());
            let plan = qemicore_workflow::plan(&spec, u64::MAX).unwrap();
            assert_eq!(plan.run_id, coarse.run.id);
            assert!(
                plan.memory.required_bytes
                    >= df_rotation::workspace_bytes(
                        a.orbitals,
                        a.encodings[1]
                            .df_coefficient_precision
                            .as_ref()
                            .unwrap()
                            .branches
                            .len()
                            - 1
                    )
                    .unwrap()
            );
            assert_eq!(
                CalcResult::from_json(&coarse.to_json().unwrap())
                    .unwrap()
                    .resource,
                coarse.resource
            );
        }
    }
}

#[test]
fn defaults_canonical_identity_domains_and_thread_determinism() {
    let spec = request("direct", true, 8);
    let mut omitted = spec.clone();
    omitted
        .task
        .encoding
        .as_mut()
        .unwrap()
        .df_rotation_precision = None;
    let mut disabled = omitted.clone();
    disabled
        .task
        .encoding
        .as_mut()
        .unwrap()
        .df_rotation_precision = Some(false);
    assert_eq!(
        canonical_spec(&omitted).unwrap(),
        canonical_spec(&disabled).unwrap()
    );
    assert_ne!(
        canonical_spec(&spec).unwrap(),
        canonical_spec(&disabled).unwrap()
    );
    let once = canonical_spec(&spec).unwrap();
    assert_eq!(canonical_spec(&once).unwrap(), once);
    for field in ["prop", "cholesky"] {
        let mut bad = serde_json::to_value(&spec).unwrap();
        if field == "prop" {
            bad["task"]["prop"] = json!("energy");
        } else {
            bad["engine"]
                .as_object_mut()
                .unwrap()
                .remove("cholesky_threshold");
        }
        let bad = JobSpec::from_json(&bad.to_string()).unwrap();
        assert!(canonical_spec(&bad).is_err());
    }
    let mut bad = serde_json::to_value(&spec).unwrap();
    bad["task"]["encoding"]["df_rotation_precision"] = json!("true");
    assert!(JobSpec::from_json(&bad.to_string()).is_err());
    let compute = |threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| run(&spec))
    };
    let a = compute(1);
    assert_eq!(a.resource, compute(2).resource);
    assert_eq!(a.resource, compute(8).resource);
    let caps = qemicore_workflow::capabilities_document().unwrap();
    assert_eq!(
        caps["resource_encoding"]["df_rotation_precision"]["method"],
        df_rotation::METHOD
    );
    assert_eq!(
        caps["resource_encoding"]["df_rotation_precision"]["automatic_rotation_width"],
        true
    );
}

fn with_allocation(mut spec: JobSpec, target: f64) -> JobSpec {
    let mut v = serde_json::to_value(&spec).unwrap();
    v["task"]["encoding"]["df_allocation"] =
        json!({"algorithm_target_ha":target,"thresholds_ha":[0.0,0.01,1_000_000.0],"max_bits":6});
    spec = JobSpec::from_json(&v.to_string()).unwrap();
    spec
}

#[test]
fn selected_and_unmet_allocations_keep_their_costs_and_reuse_current_caches() {
    for target in [100.0, 1e-300] {
        let spec = with_allocation(request("direct", false, 3), target);
        let a = run(&spec);
        check(&a, 3);
        let mut baseline = spec.clone();
        baseline
            .task
            .encoding
            .as_mut()
            .unwrap()
            .df_rotation_precision = None;
        let b = run(&baseline);
        let ar = a.resource.as_ref().unwrap();
        let br = b.resource.as_ref().unwrap();
        assert_eq!(ar.df_allocation, br.df_allocation);
        assert_eq!(ar.encodings[1].toffolis, br.encodings[1].toffolis);
        assert_eq!(ar.encodings[1].energy_offset, br.encodings[1].energy_offset);
        assert_eq!(
            ar.df_allocation.as_ref().unwrap().selected.is_some(),
            target > 1.0
        );
        let mut store = SqliteStore::in_memory().unwrap();
        let first = execute_cached(&Ctx::new(), &spec, Some(&mut store)).unwrap();
        let second = execute_cached(&Ctx::new(), &spec, Some(&mut store)).unwrap();
        assert!(!first.run.cached);
        assert!(second.run.cached);
        assert_eq!(second.resource, a.resource);
    }
}

#[test]
fn rotation_accounting_preserves_simultaneous_sf_allocation_and_thc() {
    let mut value =
        serde_json::to_value(with_allocation(request("direct", false, 8), 100.0)).unwrap();
    value["task"]["encoding"]["sf_allocation"] = json!({"algorithm_target_ha":100.0,"max_bits":6});
    value["task"]["encoding"]["thc"] = json!({"rank":3,"max_iterations":0});
    let spec = JobSpec::from_json(&value.to_string()).unwrap();
    let result = run(&spec);
    check(&result, 8);
    value["task"]["encoding"]["df_rotation_precision"] = json!(false);
    let baseline = run(&JobSpec::from_json(&value.to_string()).unwrap());
    assert_eq!(result.energy, baseline.energy);
    assert_eq!(result.unc, baseline.unc);
    let actual = result.resource.as_ref().unwrap();
    let expected = baseline.resource.as_ref().unwrap();
    assert_eq!(actual.df_allocation, expected.df_allocation);
    assert_eq!(actual.budget, expected.budget);
    assert_eq!(actual.encodings.len(), 3);
    for row in actual
        .encodings
        .iter()
        .filter(|row| row.encoding != "double-factorization")
    {
        assert!(row.df_rotation_precision.is_none());
        assert_eq!(
            Some(row),
            expected
                .encodings
                .iter()
                .find(|e| e.encoding == row.encoding)
        );
    }
    let mut store = SqliteStore::in_memory().unwrap();
    execute_cached(&Ctx::new(), &spec, Some(&mut store)).unwrap();
    let hit = execute_cached(&Ctx::new(), &spec, Some(&mut store)).unwrap();
    assert!(hit.run.cached);
    assert_eq!(hit.resource, result.resource);
}

fn tamper(value: &mut Value, variant: usize) {
    let row = &mut value["resource"]["encodings"][1];
    match variant {
        0 => {
            row.as_object_mut().unwrap().remove("df_rotation_precision");
        }
        1 => row["df_rotation_precision"]["method"] = json!("stale"),
        2 => row["df_rotation_precision"]["rotation_bits"] = json!(64),
        3 => row["df_rotation_precision"]["coefficient_bits"] = json!(64),
        4 => row["df_rotation_precision"]["rotation_bound"] = json!(99.0),
        5 => row["df_rotation_precision"]["combined_bound"] = json!(99.0),
        6 => row["df_rotation_precision"]["coefficient_bound"] = json!(99.0),
        7 => row["df_rotation_precision"]["branches"][0]["angles"] = json!(999),
        8 => row["df_rotation_precision"]["branches"][0]["conditional_bound"] = json!(99.0),
        9 => row["df_rotation_precision"]["branches"][0]["encoded_norm"] = json!(99.0),
        10 => row["df_rotation_precision"]["branches"][0]["encoded_weight"] = json!(99.0),
        11 => row["df_rotation_precision"]["branches"][0]["reconstruction_residual"] = json!(-1.0),
        12 => {
            row["df_rotation_precision"]["branches"]
                .as_array_mut()
                .unwrap()
                .pop();
        }
        13 => row["df_rotation_precision"]["convention"] = json!("stale"),
        14 => row["model"] = json!("stale"),
        15 => row["budget"]["omitted"] = json!([]),
        16 => row["budget"]["terms"].as_array_mut().unwrap().retain(|t| {
            !t["source"]
                .as_str()
                .is_some_and(|s| s.starts_with("DF orbital rotation precision:"))
        }),
        _ => {
            let info = row["df_rotation_precision"].clone();
            value["resource"]["encodings"][0]["df_rotation_precision"] = info;
        }
    }
}

#[test]
fn stale_rotation_metadata_is_refreshed_for_reference_and_selected_rows() {
    for spec in vec![
        request("direct", false, 3),
        with_allocation(request("direct", false, 3), 100.0),
    ]
    .into_boxed_slice()
    {
        let fresh = run(&spec);
        let key = CacheKey::of(&spec).unwrap();
        let mut store = SqliteStore::in_memory().unwrap();
        for variant in 0..18 {
            let mut value = serde_json::to_value(&fresh).unwrap();
            tamper(&mut value, variant);
            let stale = CalcResult::from_json(&value.to_string()).unwrap();
            store.record(&key, &stale, None).unwrap();
            let result = execute_cached(&Ctx::new(), &spec, Some(&mut store)).unwrap();
            assert!(!result.run.cached, "variant {variant}");
            assert_eq!(result.resource, fresh.resource);
            assert!(
                execute_cached(&Ctx::new(), &spec, Some(&mut store))
                    .unwrap()
                    .run
                    .cached
            );
        }
    }
}

#[test]
fn full_audit_catches_locally_consistent_diagnostic_tampering_without_overwrite() {
    use qemicore_common::schema::cache::AuditOutcome;
    use qemicore_workflow::store::{Verification, execute_cached_verified};
    let spec = request("direct", false, 3);
    let key = CacheKey::of(&spec).unwrap();
    let fresh = run(&spec);
    let mut stale = fresh.clone();
    stale.resource.as_mut().unwrap().encodings[1]
        .df_rotation_precision
        .as_mut()
        .unwrap()
        .branches[0]
        .reconstruction_residual += 0.001;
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

#[test]
fn live_rotation_cancellation_releases_work_and_admission_is_planned() {
    use qemicore_common::ctx::{Progress, ProgressSink};
    use std::sync::Arc;
    struct Cancel(Ctx);
    impl ProgressSink for Cancel {
        fn emit(&self, event: &Progress) {
            if event.stage.ends_with("/df-rotation-stream") {
                self.0.cancel_token().cancel();
            }
        }
    }
    let spec = request("direct", false, 8);
    let base = Ctx::new();
    let ctx = base.clone().with_progress(Arc::new(Cancel(base)));
    let result = execute(&ctx, &spec);
    assert!(ctx.cancel_token().is_cancelled());
    match result {
        Err(QError::Cancelled { .. }) => {}
        Ok(r) => {
            assert_eq!(r.error.as_ref().unwrap().code(), "CANCELLED");
            assert!(r.resource.is_none());
        }
        other => panic!("expected cancellation, got {other:?}"),
    }
    assert_eq!(ctx.memory().used(), 0);
    let plan = qemicore_workflow::plan(&spec, u64::MAX).unwrap();
    let fresh = run(&spec);
    let resource = fresh.resource.as_ref().unwrap();
    let factors = resource.encodings[1]
        .df_coefficient_precision
        .as_ref()
        .unwrap()
        .branches
        .len()
        - 1;
    let native = df_rotation::workspace_bytes(resource.orbitals, factors).unwrap();
    assert!(plan.memory.required_bytes >= native);
    // The plan is a conservative aggregate, not the actual admission boundary.
    let short = Ctx::new().with_memory_limit(native - 1);
    match execute(&short, &spec) {
        Err(QError::MemoryExceeded { .. }) => {}
        Ok(r) => {
            assert_eq!(r.error.as_ref().unwrap().code(), "MEM_EXCEEDED");
            assert!(r.resource.is_none());
        }
        other => panic!("expected admission refusal, got {other:?}"),
    }
    assert_eq!(short.memory().used(), 0);
}
