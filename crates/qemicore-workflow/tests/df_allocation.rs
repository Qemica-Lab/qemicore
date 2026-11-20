//! Native DF job allocation: actual candidate costing, bounded scope and replay.
use qemicore_common::{
    ctx::Ctx,
    schema::{
        error_term::TermKind,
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

fn request(fock: &str, active: bool, target: Option<f64>) -> JobSpec {
    let mut v = json!({"mol":{"geom":if active {"O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587"} else {"H 0 0 0\nH 0 0 0.74"}},
        "method":{"method":"RHF","basis":"STO-3G"},"engine":{"fock":fock,"cholesky_threshold":0.01,"stability":{"mode":"off"}},
        "task":{"prop":"resource","precision":0.001,"encoding":{}}});
    if active {
        v["task"]["active_space"] = json!({"selection":"window","electrons":2,"orbitals":2});
    }
    if let Some(target) = target {
        v["task"]["encoding"]["df_allocation"] = json!({"algorithm_target_ha":target,"thresholds_ha":[0.0,0.01,1_000_000.0],"max_bits":6});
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

fn selected(result: &CalcResult) {
    let r = result.resource.as_ref().unwrap();
    let a = r.df_allocation.as_ref().unwrap();
    let c = &a.candidates[a.selected.unwrap()];
    let df = r
        .encodings
        .iter()
        .find(|e| e.encoding == "double-factorization")
        .unwrap();
    assert_eq!(c.outcome, "feasible");
    assert_eq!(df.rank, c.rank);
    assert_eq!(df.eigenvectors, Some(c.eigenvectors));
    assert_eq!(Some(df.lambda), c.lambda);
    assert_eq!(df.coefficient_bits, Some(c.coefficient_bits));
    assert_eq!(
        Some(df.df_coefficient_precision.as_ref().unwrap().bound),
        c.coefficient_bound
    );
    assert!(c.non_qpe_bound.unwrap() + c.qpe_precision.unwrap() <= a.target);
    let cost = encoding::DoubleFactorization {
        rank: c.rank,
        eigenvectors: c.eigenvectors,
        rotation_bits: a.rotation_bits,
    }
    .cost(&encoding::Inputs {
        spin_orbitals: 2 * r.orbitals,
        lambda: c.lambda.unwrap(),
        precision: c.qpe_precision.unwrap(),
        coefficient_bits: c.coefficient_bits,
    })
    .unwrap();
    assert_eq!(
        (df.toffolis, df.steps, df.logical_qubits),
        (cost.toffolis, cost.steps, cost.logical_qubits)
    );
    let best = a
        .candidates
        .iter()
        .enumerate()
        .filter_map(|(i, c)| {
            c.counts.map(|k| {
                (
                    (
                        k.toffolis,
                        k.logical_qubits,
                        k.steps,
                        c.rank,
                        c.eigenvectors,
                        c.threshold_index,
                        c.coefficient_bits,
                    ),
                    i,
                )
            })
        })
        .min()
        .unwrap()
        .1;
    assert_eq!(a.selected, Some(best));
    let b = df.budget.as_ref().unwrap();
    assert_eq!(b.terms.len(), r.budget.as_ref().unwrap().terms.len() + 3);
    let terms: Vec<_> = b
        .terms
        .iter()
        .filter(|t| t.kind == TermKind::QpePrecision)
        .collect();
    assert_eq!(terms.len(), 1);
    assert_eq!(Some(terms[0].magnitude()), c.qpe_precision);
    let factory = qemicore_resource::factory::estimate(
        &Ctx::new(),
        qemicore_resource::SurfaceCode::default(),
        qemicore_resource::Device::default(),
        df.logical_qubits,
        df.toffolis,
        qemicore_resource::factory::Settings::default(),
    )
    .unwrap();
    assert_eq!(df.factory, Some(factory));
    selected_report(result, c);
}

fn selected_report(
    result: &CalcResult,
    c: &qemicore_common::schema::df_allocation::DfAllocationCandidate,
) {
    let report = qemicore_common::report::markdown::render(result).unwrap();
    assert!(report.contains("DF joint algorithmic allocation"));
    let allocation = report
        .split("### DF joint algorithmic allocation")
        .nth(1)
        .unwrap()
        .split("\n### ")
        .next()
        .unwrap();
    assert!(!allocation.contains("Some("));
    for value in [c.qpe_precision, c.coefficient_bound, c.non_qpe_bound] {
        assert!(allocation.contains(&format!("`{:.6e}` Ha", value.unwrap())));
    }
    let section = report
        .split("### double-factorization coefficient precision")
        .nth(1)
        .unwrap()
        .split("\n### ")
        .next()
        .unwrap();
    assert_eq!(
        section.contains("This coefficient bound exceeds"),
        c.coefficient_bound.unwrap() > c.qpe_precision.unwrap()
    );
}

#[test]
fn full_active_dense_direct_fitted_jobs_cost_selected_candidates_only() {
    for fock in ["dense", "direct", "df"] {
        for active in [false, true] {
            let baseline = run(&request(fock, active, None));
            let spec = request(fock, active, Some(100.0));
            let result = run(&spec);
            selected(&result);
            assert_eq!(baseline.energy, result.energy);
            assert_eq!(baseline.unc, result.unc);
            let (a, b) = (
                baseline.resource.unwrap(),
                result.resource.as_ref().unwrap(),
            );
            assert_eq!(a.encodings[0], b.encodings[0]);
            assert_eq!(a.budget, b.budget);
            assert_eq!(a.precision.to_bits(), b.precision.to_bits());
            assert_eq!(a.lambda.to_bits(), b.lambda.to_bits());
            let plan = qemicore_workflow::plan(&spec, u64::MAX).unwrap();
            assert_eq!(plan.run_id, result.run.id);
            let controls = b.df_allocation.as_ref().unwrap();
            assert!(plan.memory.required_bytes >= controls.candidates.len() as u64 * 768);
            assert_eq!(
                CalcResult::from_json(&result.to_json().unwrap())
                    .unwrap()
                    .resource,
                result.resource
            );
        }
    }
}

#[test]
fn unsuccessful_search_retains_reference_and_can_coexist_with_sf_and_thc() {
    let baseline = run(&request("dense", false, None));
    let failed = run(&request("dense", false, Some(1e-300)));
    assert_eq!(
        baseline.resource.as_ref().unwrap().encodings,
        failed.resource.as_ref().unwrap().encodings
    );
    assert!(
        failed
            .resource
            .as_ref()
            .unwrap()
            .df_allocation
            .as_ref()
            .unwrap()
            .selected
            .is_none()
    );
    assert!(
        failed
            .warnings
            .iter()
            .any(|w| w.code == "DF_ALLOCATION_UNMET")
    );
    let mut spec = request("dense", false, None);
    let mut v = serde_json::to_value(&spec).unwrap();
    v["task"]["encoding"]["sf_allocation"] = json!({"algorithm_target_ha":100.0,"max_bits":6});
    v["task"]["encoding"]["thc"] = json!({"rank":3,"max_iterations":0});
    spec = JobSpec::from_json(&v.to_string()).unwrap();
    let other = run(&spec);
    spec.task.encoding.as_mut().unwrap().df_allocation = request("dense", false, Some(100.0))
        .task
        .encoding
        .unwrap()
        .df_allocation;
    let joint = run(&spec);
    selected(&joint);
    for row in &other.resource.as_ref().unwrap().encodings {
        if row.encoding != "double-factorization" {
            assert_eq!(
                Some(row),
                joint
                    .resource
                    .as_ref()
                    .unwrap()
                    .encodings
                    .iter()
                    .find(|e| e.encoding == row.encoding)
            );
        }
    }
    assert_eq!(other.energy, joint.energy);
    assert_eq!(other.unc, joint.unc);
}

#[test]
fn canonical_controls_defaults_domains_and_opt_in_identity_are_explicit() {
    let sparse = request("dense", false, Some(100.0));
    let canonical = canonical_spec(&sparse).unwrap();
    assert_eq!(canonical, canonical_spec(&canonical).unwrap());
    assert_eq!(
        CacheKey::of(&sparse).unwrap(),
        CacheKey::of(&canonical).unwrap()
    );
    let controls = canonical
        .task
        .encoding
        .as_ref()
        .unwrap()
        .df_allocation
        .as_ref()
        .unwrap();
    assert_eq!(controls.min_bits, Some(1));
    for (field, value) in [
        ("algorithm_target_ha", json!(0.0)),
        ("thresholds_ha", json!([])),
        ("thresholds_ha", json!([-1.0])),
        ("thresholds_ha", json!([0.1, 0.0])),
        ("thresholds_ha", json!([0.1, 0.1])),
        ("min_bits", json!(0)),
        ("min_bits", json!(7)),
        ("max_bits", json!(65)),
    ] {
        let mut v = serde_json::to_value(&sparse).unwrap();
        v["task"]["encoding"]["df_allocation"][field] = value;
        assert!(canonical_spec(&JobSpec::from_json(&v.to_string()).unwrap()).is_err());
    }
    let mut changed = sparse.clone();
    changed
        .task
        .encoding
        .as_mut()
        .unwrap()
        .df_allocation
        .as_mut()
        .unwrap()
        .thresholds_ha[1] = qemicore_common::units::Energy::hartree(0.02);
    assert_ne!(
        CacheKey::of(&sparse).unwrap(),
        CacheKey::of(&changed).unwrap()
    );
    let legacy = canonical_spec(&request("dense", false, None)).unwrap();
    assert!(
        serde_json::to_value(legacy).unwrap()["task"]["encoding"]
            .get("df_allocation")
            .is_none()
    );
    let mut unsupported = sparse.clone();
    unsupported.engine.cholesky_threshold = None;
    assert!(canonical_spec(&unsupported).is_err());
    let mut unknown = serde_json::to_value(&sparse).unwrap();
    unknown["task"]["encoding"]["df_allocation"]["typo"] = json!(1);
    assert!(JobSpec::from_json(&unknown.to_string()).is_err());
}

fn tamper(v: &mut Value, variant: usize) {
    let selected = v["resource"]["df_allocation"]["selected"]
        .as_u64()
        .map(|i| usize::try_from(i).unwrap());
    match variant {
        0 => {
            v["resource"]
                .as_object_mut()
                .unwrap()
                .remove("df_allocation");
        }
        1 => v["resource"]["df_allocation"]["method"] = json!("old"),
        2 => v["resource"]["df_allocation"]["target"] = json!(101.0),
        3 => v["resource"]["df_allocation"]["thresholds"][0] = json!(0.1),
        4 => v["resource"]["df_allocation"]["reference_rank"] = json!(999),
        5 => v["resource"]["df_allocation"]["selected"] = Value::Null,
        6 => {
            v["resource"]["df_allocation"]["candidates"][selected.unwrap()]["counts"]["toffolis"] =
                json!(1);
        }
        7 => {
            v["resource"]["df_allocation"]["candidates"][selected.unwrap()]["coefficient_bound"] =
                json!(999.0);
        }
        8 => {
            v["resource"]["df_allocation"]["candidates"][selected.unwrap()]["qpe_precision"] =
                json!(0.1);
        }
        9 => v["resource"]["df_allocation"]["candidates"][0]["threshold_index"] = json!(1),
        10 => v["resource"]["encodings"][1]["rotation_bits"] = json!(64),
        11 => v["resource"]["encodings"][1]["energy_offset"]["total"] = json!(999.0),
        12 => {
            v["resource"]["df_allocation"]["candidates"]
                .as_array_mut()
                .unwrap()
                .pop();
        }
        13 => v["resource"]["df_allocation"]["rotation_bits"] = json!(64),
        14 => v["resource"]["df_allocation"]["convention"] = json!("old"),
        15 => v["resource"]["encodings"][1]["budget"]["combination"] = json!("quadrature"),
        16 => {
            let omissions = v["resource"]["encodings"][1]["budget"]["omitted"]
                .as_array_mut()
                .unwrap();
            // Keep the DF coefficient warning intact so that this specifically
            // exercises the inherited/roundoff omission guard, not df::current.
            omissions.retain(|s| {
                !s.as_str()
                    .unwrap()
                    .starts_with("floating-point arithmetic:")
            });
        }
        17 => v["resource"]["encodings"][1]["budget"]["omitted"][0] = json!("not applicable"),
        _ => unreachable!(),
    }
}

#[test]
fn cache_refreshes_incomplete_or_tampered_allocation_histories() {
    for (target, variants) in [(100.0, 0..18), (1e-300, 15..18)] {
        cache_refresh_variants(target, variants);
    }
}

fn cache_refresh_variants(target: f64, variants: std::ops::Range<usize>) {
    let spec = request("direct", false, Some(target));
    let fresh = run(&spec);
    let key = CacheKey::of(&spec).unwrap();
    for variant in variants {
        let mut v = serde_json::to_value(&fresh).unwrap();
        tamper(&mut v, variant);
        let old: CalcResult = serde_json::from_value(v).unwrap();
        let mut store = SqliteStore::in_memory().unwrap();
        store.record(&key, &old, None).unwrap();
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

#[test]
fn full_replay_catches_self_consistent_offset_tampering_and_keeps_the_entry() {
    use qemicore_common::schema::cache::AuditOutcome;
    use qemicore_workflow::store::{Verification, execute_cached_verified};
    let spec = request("direct", false, Some(100.0));
    let key = CacheKey::of(&spec).unwrap();
    let fresh = run(&spec);
    let mut old = fresh.clone();
    let offset = old.resource.as_mut().unwrap().encodings[1]
        .energy_offset
        .as_mut()
        .unwrap();
    offset.one_body_trace += 0.01;
    offset.total = offset.one_body_trace
        + offset.factor_centering
        + offset.amplification
        + offset.nuclear_repulsion
        + offset.core_energy;
    let mut store = SqliteStore::in_memory().unwrap();
    store.record(&key, &old, None).unwrap();
    assert!(
        execute_cached(&Ctx::new(), &spec, Some(&mut store))
            .unwrap()
            .run
            .cached
    );
    let before = store.lookup(&key).unwrap().unwrap().to_json().unwrap();
    let checked =
        execute_cached_verified(&Ctx::new(), &spec, &mut store, Verification::default()).unwrap();
    assert_eq!(checked.status, Status::Fail);
    assert_eq!(
        checked.cache_audit.as_ref().unwrap().outcome,
        AuditOutcome::Mismatch
    );
    assert_eq!(checked.resource, fresh.resource);
    assert_eq!(
        store.lookup(&key).unwrap().unwrap().to_json().unwrap(),
        before
    );
}

#[test]
fn allocation_is_thread_deterministic_and_live_cancellation_releases_storage() {
    use qemicore_common::{
        QError,
        ctx::{Progress, ProgressSink},
    };
    use std::sync::Arc;
    struct Cancel(Ctx);
    impl ProgressSink for Cancel {
        fn emit(&self, event: &Progress) {
            if event.stage.ends_with("/df-joint-allocation") {
                self.0.cancel_token().cancel();
            }
        }
    }
    let spec = request("direct", false, Some(100.0));
    let compute = |threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| run(&spec))
    };
    let first = compute(1);
    assert_eq!(first.resource, compute(2).resource);
    assert_eq!(first.resource, compute(8).resource);
    let base = Ctx::new();
    let ctx = base.clone().with_progress(Arc::new(Cancel(base)));
    match execute(&ctx, &spec) {
        Err(QError::Cancelled { .. }) => {}
        Ok(r) => {
            assert_eq!(r.status, Status::Fail);
            assert_eq!(r.error.unwrap().code(), "CANCELLED");
            assert!(r.resource.is_none());
        }
        other => panic!("expected live allocation cancellation: {other:?}"),
    }
    assert!(ctx.cancel_token().is_cancelled());
    assert_eq!(ctx.memory().used(), 0);
}
