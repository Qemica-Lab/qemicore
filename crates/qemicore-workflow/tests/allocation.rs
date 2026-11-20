//! Standalone molecular integration of joint SF rank/width/QPE allocation.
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
    store::{CacheKey, ResultStore, SqliteStore, execute_cached},
};
use serde_json::{Value, json};

fn request(fock: &str, active: bool, target: Option<f64>) -> JobSpec {
    let mut value = json!({"mol":{"geom":if active {"O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587"} else {"H 0 0 0\nH 0 0 0.74"}},
        "method":{"method":"RHF","basis":"STO-3G"},"engine":{"fock":fock,"cholesky_threshold":0.01,"stability":{"mode":"off"}},
        "task":{"prop":"resource","precision":0.001,"encoding":{}}});
    if active {
        value["task"]["active_space"] = json!({"selection":"window","electrons":2,"orbitals":2});
    }
    if let Some(target) = target {
        value["task"]["encoding"]["sf_allocation"] =
            json!({"algorithm_target_ha":target,"max_bits":6});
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

fn selected(result: &CalcResult) {
    let resource = result.resource.as_ref().unwrap();
    let sf = &resource.encodings[0];
    let allocation = sf.allocation.as_ref().unwrap();
    let candidate = &allocation.candidates[allocation.selected.expect("feasible family")];
    assert_eq!(candidate.outcome, "feasible");
    assert_eq!(sf.rank, candidate.rank);
    assert_eq!(sf.coefficient_bits, Some(candidate.coefficient_bits));
    assert_eq!(sf.lambda.to_bits(), candidate.lambda.to_bits());
    assert_eq!(
        sf.coefficient_precision.as_ref().unwrap().bound.to_bits(),
        candidate.coefficient_bound.to_bits()
    );
    let precision = candidate.qpe_precision.unwrap();
    assert!(candidate.non_qpe_bound + precision <= allocation.target);
    let cost = encoding::SingleFactorization { rank: sf.rank }
        .cost(&encoding::Inputs {
            spin_orbitals: 2 * resource.orbitals,
            lambda: sf.lambda,
            precision,
            coefficient_bits: candidate.coefficient_bits,
        })
        .unwrap();
    assert_eq!(sf.toffolis, cost.toffolis);
    assert_eq!(sf.steps, cost.steps);
    assert_eq!(sf.logical_qubits, cost.logical_qubits);
    let budget = sf.budget.as_ref().unwrap();
    assert_eq!(
        budget.terms.len(),
        resource.budget.as_ref().unwrap().terms.len() + 3
    );
    assert_eq!(
        budget
            .terms
            .iter()
            .filter(|t| t.kind == TermKind::QpePrecision)
            .count(),
        1
    );
    assert_eq!(
        budget
            .terms
            .iter()
            .find(|t| t.kind == TermKind::QpePrecision)
            .unwrap()
            .magnitude()
            .to_bits(),
        precision.to_bits()
    );
    assert!(budget.terms.iter().any(|t| {
        t.source
            .as_deref()
            .is_some_and(|s| s.starts_with("SF joint allocation discarded-prefix bound:"))
    }));
    assert!(budget.terms.iter().any(|t| {
        t.source
            .as_deref()
            .is_some_and(|s| s.starts_with("SF joint allocation normal-ordering bound:"))
    }));
    for term in resource
        .budget
        .as_ref()
        .unwrap()
        .terms
        .iter()
        .filter(|t| t.kind != TermKind::QpePrecision)
    {
        assert!(budget.terms.contains(term));
    }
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
    let report = qemicore_common::report::markdown::render(result).unwrap();
    assert!(report.contains("SF joint algorithmic allocation"));
    assert!(
        report.contains(
            "The SF cost, factory and restoration records describe this selected candidate"
        )
    );
    assert!(report.contains("not a complete chemical- or circuit-accuracy certificate"));
    check_precision_warnings(result, &report, precision);
}

fn check_precision_warnings(result: &CalcResult, report: &str, sf_precision: f64) {
    let resource = result.resource.as_ref().unwrap();
    let sf = resource.encodings[0]
        .coefficient_precision
        .as_ref()
        .unwrap();
    let df = resource.encodings[1]
        .df_coefficient_precision
        .as_ref()
        .unwrap();
    // SF allocation changes only its own QPE target. DF must keep comparing
    // against the original request even when both sections share warning text.
    for (encoding, bound, precision) in [
        ("single-factorization", sf.bound, sf_precision),
        ("double-factorization", df.bound, resource.precision),
    ] {
        let heading = format!("\n### {encoding} coefficient precision\n");
        let section = report
            .split_once(&heading)
            .expect("encoding coefficient section")
            .1
            .split("\n### ")
            .next()
            .unwrap();
        assert_eq!(
            section.contains("additional phase-estimation steps cannot reduce it"),
            bound > precision,
            "{encoding} warning must use its own QPE precision"
        );
    }
}

#[test]
fn full_active_dense_direct_and_fitted_jobs_cost_the_selected_sf_only() {
    for fock in ["dense", "direct", "df"] {
        for active in [false, true] {
            let baseline = run(&request(fock, active, None));
            let spec = request(fock, active, Some(100.0));
            let allocated = run(&spec);
            selected(&allocated);
            assert_eq!(baseline.energy, allocated.energy);
            assert_eq!(baseline.unc, allocated.unc);
            let a = baseline.resource.as_ref().unwrap();
            let b = allocated.resource.as_ref().unwrap();
            assert_eq!(a.budget, b.budget);
            assert_eq!(a.lambda.to_bits(), b.lambda.to_bits());
            assert_eq!(a.precision.to_bits(), b.precision.to_bits());
            assert_eq!(&a.encodings[1..], &b.encodings[1..]);
            assert!(a.encodings[0].allocation.is_none());
            assert_ne!(a.encodings[0].steps, b.encodings[0].steps);
            let ao = a.encodings[0].energy_offset.as_ref().unwrap();
            let bo = b.encodings[0].energy_offset.as_ref().unwrap();
            assert_eq!(
                ao.nuclear_repulsion.to_bits(),
                bo.nuclear_repulsion.to_bits()
            );
            assert_eq!(ao.core_energy.to_bits(), bo.core_energy.to_bits());
            let plan = qemicore_workflow::plan::plan(&spec, u64::MAX).unwrap();
            assert_eq!(plan.run_id, allocated.run.id);
            assert!(
                serde_json::to_string(&plan.cost)
                    .unwrap()
                    .contains("joint SF")
            );
        }
    }
}

#[test]
fn a_thc_scenario_and_reference_defaults_are_unchanged() {
    let mut base = serde_json::to_value(request("direct", false, None)).unwrap();
    base["task"]["encoding"]["thc"] = json!({"rank":2,"max_iterations":0});
    let baseline = run(&JobSpec::from_json(&base.to_string()).unwrap());
    base["task"]["encoding"]["sf_allocation"] = json!({"algorithm_target_ha":100.0,"max_bits":6});
    let allocated = run(&JobSpec::from_json(&base.to_string()).unwrap());
    selected(&allocated);
    assert_eq!(baseline.energy, allocated.energy);
    assert_eq!(baseline.unc, allocated.unc);
    assert_eq!(baseline.resource.as_ref().unwrap().encodings.len(), 3);
    assert_eq!(
        &baseline.resource.as_ref().unwrap().encodings[1..],
        &allocated.resource.as_ref().unwrap().encodings[1..]
    );
}

#[test]
fn unmet_allowance_keeps_the_reference_without_claiming_selection() {
    let baseline = run(&request("direct", false, None));
    let mut value = serde_json::to_value(request("direct", false, Some(1e-15))).unwrap();
    value["task"]["encoding"]["sf_allocation"]["max_bits"] = json!(1);
    let spec = JobSpec::from_json(&value.to_string()).unwrap();
    let result = run(&spec);
    let mut sf = result.resource.as_ref().unwrap().encodings[0].clone();
    let info = sf.allocation.take().unwrap();
    assert!(info.selected.is_none());
    assert!(info.candidates.iter().all(|c| c.outcome != "feasible"));
    let original = &baseline.resource.as_ref().unwrap().encodings[0];
    sf.model = original.model.clone();
    assert_eq!(&sf, original);
    assert_eq!(result.energy, baseline.energy);
    assert!(
        result
            .warnings
            .iter()
            .any(|w| w.code == "SF_ALLOCATION_UNMET")
    );
    let report = qemicore_common::report::markdown::render(&result).unwrap();
    assert!(report.contains("No feasible representable candidate was selected"));
    let key = CacheKey::of(&spec).unwrap();
    let mut store = SqliteStore::in_memory().unwrap();
    for variant in 0..3 {
        let mut archived = result.clone();
        let resource = archived.resource.as_mut().unwrap();
        match variant {
            0 => resource.encodings[0].steps += 1,
            1 => {
                resource.encodings[0]
                    .budget
                    .as_mut()
                    .unwrap()
                    .terms
                    .remove(0);
            }
            _ => resource
                .budget
                .as_mut()
                .unwrap()
                .terms
                .retain(|t| t.kind != TermKind::QpePrecision),
        }
        store.record(&key, &archived, None).unwrap();
        let refreshed = execute_cached(&Ctx::new(), &spec, Some(&mut store)).unwrap();
        assert!(!refreshed.run.cached, "unmet variant {variant}");
        assert_eq!(refreshed.resource, result.resource);
        assert!(
            execute_cached(&Ctx::new(), &spec, Some(&mut store))
                .unwrap()
                .run
                .cached
        );
    }
}

#[test]
fn controls_are_canonical_identity_bearing_and_strictly_validated() {
    let sparse = request("dense", false, Some(100.0));
    let mut explicit = serde_json::to_value(&sparse).unwrap();
    explicit["task"]["encoding"]["sf_allocation"]["min_rank"] = json!(1);
    explicit["task"]["encoding"]["sf_allocation"]["min_bits"] = json!(1);
    let explicit = JobSpec::from_json(&explicit.to_string()).unwrap();
    let key = CacheKey::of(&sparse).unwrap();
    assert_eq!(key, CacheKey::of(&explicit).unwrap());
    assert_ne!(key, CacheKey::of(&request("dense", false, None)).unwrap());
    for (field, value) in [
        ("algorithm_target_ha", json!(0)),
        ("min_rank", json!(0)),
        ("max_rank", json!(0)),
        ("min_bits", json!(0)),
        ("max_bits", json!(65)),
        ("min_bits", json!(7)),
    ] {
        let mut invalid = serde_json::to_value(&sparse).unwrap();
        invalid["task"]["encoding"]["sf_allocation"][field] = value;
        let invalid = JobSpec::from_json(&invalid.to_string()).unwrap();
        assert!(qemicore_workflow::plan::plan(&invalid, u64::MAX).is_err());
    }
    let mut invalid = serde_json::to_value(&sparse).unwrap();
    invalid["task"]["encoding"]["sf_allocation"]["typo"] = json!(1);
    assert!(JobSpec::from_json(&invalid.to_string()).is_err());
    let mut energy = sparse.clone();
    energy.task.prop = "energy".into();
    energy.task.precision = None;
    assert!(qemicore_workflow::plan::plan(&energy, u64::MAX).is_err());
    let mut unfactorized = sparse.clone();
    unfactorized.engine.cholesky_threshold = None;
    assert!(qemicore_workflow::plan::plan(&unfactorized, u64::MAX).is_err());
    let mut ceiling = serde_json::to_value(&sparse).unwrap();
    ceiling["task"]["encoding"]["sf_allocation"]["max_rank"] = json!(999);
    let result = run(&JobSpec::from_json(&ceiling.to_string()).unwrap());
    let info = result
        .resource
        .unwrap()
        .encodings
        .remove(0)
        .allocation
        .unwrap();
    assert_eq!(info.max_rank, info.reference_rank);
}

#[test]
fn native_allocation_records_are_bitwise_repeatable_across_threads() {
    let spec = request("dense", true, Some(100.0));
    let compute = |threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| serde_json::to_value(run(&spec).resource).unwrap())
    };
    let one = compute(1);
    assert_eq!(one, compute(2));
    assert_eq!(one, compute(8));
}

#[test]
fn missing_or_tampered_allocation_records_refresh_then_warm_hits_work() {
    let spec = request("direct", false, Some(100.0));
    let fresh = run(&spec);
    let key = CacheKey::of(&spec).unwrap();
    let mut store = SqliteStore::in_memory().unwrap();
    for variant in 0..20 {
        let mut value = serde_json::to_value(&fresh).unwrap();
        let e = &mut value["resource"]["encodings"][0];
        let chosen = usize::try_from(e["allocation"]["selected"].as_u64().unwrap()).unwrap();
        match variant {
            0 => {
                e.as_object_mut().unwrap().remove("allocation");
            }
            1 => e["allocation"]["method"] = json!("stale"),
            2 => e["allocation"]["target"] = json!(1.0),
            3 => e["allocation"]["reference_rank"] = json!(0),
            4 => e["allocation"]["min_bits"] = json!(2),
            5 => {
                e["allocation"]["candidates"].as_array_mut().unwrap().pop();
            }
            6 => e["allocation"]["selected"] = json!(999),
            7 => e["allocation"]["selected"] = Value::Null,
            8 => e["allocation"]["candidates"][0]["coefficient_bound"] = json!(99.0),
            9 => e["allocation"]["candidates"][0]["outcome"] = json!("stale"),
            10 => e["allocation"]["candidates"][0]["qpe_precision"] = json!(-1.0),
            11 => e["allocation"]["candidates"][chosen]["counts"]["steps"] = json!(999),
            12 => e["steps"] = json!(999),
            13 => {
                e["budget"]["terms"].as_array_mut().unwrap().retain(|t| {
                    !t["source"].as_str().is_some_and(|s| {
                        s.starts_with("SF joint allocation discarded-prefix bound:")
                    })
                });
            }
            14 => e["budget"]["terms"][0]["plus"] = json!(999.0),
            15 => {
                let n = fresh
                    .resource
                    .as_ref()
                    .unwrap()
                    .budget
                    .as_ref()
                    .unwrap()
                    .terms
                    .len();
                e["budget"]["terms"][n + 1]["source"] = json!("stale");
            }
            16 => e["coefficient_bits"] = json!(64),
            17 => e["coefficient_precision"]["bound"] = json!(999.0),
            18 => {
                let a = e["allocation"].clone();
                value["resource"]["encodings"][1]["allocation"] = a;
            }
            _ => e["allocation"]["convention"] = json!(""),
        }
        let archived = CalcResult::from_json(&value.to_string()).unwrap();
        store.record(&key, &archived, None).unwrap();
        let updated = execute_cached(&Ctx::new(), &spec, Some(&mut store)).unwrap();
        assert!(!updated.run.cached, "variant {variant}");
        assert_eq!(updated.resource, fresh.resource);
        assert!(
            execute_cached(&Ctx::new(), &spec, Some(&mut store))
                .unwrap()
                .run
                .cached,
            "warm hit {variant}"
        );
    }
}
