//! Standalone resource jobs with matched preparation costs and error terms.
use qemicore_common::{
    ctx::Ctx,
    schema::{
        job::JobSpec,
        result::{CalcResult, Status},
        uniform_preparation::Spec,
    },
};
use qemicore_resource::encoding::{self, uniform_cost, uniform_encoding::AngleBits};
use qemicore_workflow::{
    execute, settings,
    store::{CacheKey, ResultStore, SqliteStore, execute_cached},
};
use serde_json::{Value, json};

fn request(fock: &str, active: bool, rotations: bool) -> JobSpec {
    let mut value = json!({
        "mol":{"geom":if active {"O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587"} else {"H 0 0 0\nH 0 0 0.74"}},
        "method":{"method":"RHF","basis":"STO-3G"},
        "engine":{"fock":fock,"cholesky_threshold":0.01,"stability":{"mode":"off"}},
        "task":{"prop":"resource","precision":0.001,"encoding":{"coefficient_bits":4,"rotation_bits":8,"df_rotation_precision":rotations,
            "uniform_preparation":{"root_bits":8,"conditional_bits":9}}}
    });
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

#[test]
fn fixed_controls_are_canonical_strict_and_do_not_change_legacy_defaults() {
    let spec = request("dense", false, false);
    let resolved = settings::resolve(&spec).unwrap();
    assert_eq!(
        settings::resolve(&resolved.spec).unwrap().spec,
        resolved.spec
    );
    let mut old = spec.clone();
    old.task.encoding.as_mut().unwrap().uniform_preparation = None;
    assert_ne!(CacheKey::of(&old).unwrap(), CacheKey::of(&spec).unwrap());
    assert!(
        !serde_json::to_string(&settings::resolve(&old).unwrap().spec)
            .unwrap()
            .contains("uniform_preparation")
    );
    for (root_bits, conditional_bits) in [(0, 8), (2, 8), (65, 8), (8, 0), (8, 2), (8, 65)] {
        let mut bad = spec.clone();
        bad.task.encoding.as_mut().unwrap().uniform_preparation = Some(Spec {
            root_bits,
            conditional_bits,
        });
        assert!(settings::resolve(&bad).is_err());
    }
    for value in [
        json!({}),
        json!({"root_bits":8}),
        json!({"root_bits":8,"conditional_bits":9,"typo":true}),
        json!({"root_bits":-1,"conditional_bits":9}),
    ] {
        let mut v = serde_json::to_value(&spec).unwrap();
        v["task"]["encoding"]["uniform_preparation"] = value;
        assert!(JobSpec::from_json(&v.to_string()).is_err());
    }
    for (field, search) in [
        ("sf_allocation", json!({"algorithm_target_ha":1.0})),
        (
            "df_allocation",
            json!({"algorithm_target_ha":1.0,"thresholds_ha":[0.01]}),
        ),
    ] {
        let mut v = serde_json::to_value(&spec).unwrap();
        v["task"]["encoding"][field] = search;
        let bad = JobSpec::from_json(&v.to_string()).unwrap();
        assert!(
            settings::resolve(&bad)
                .err()
                .expect("incompatible allocation must be refused")
                .to_string()
                .contains("uniform_preparation")
        );
    }
}

fn check_encoding(
    e: &qemicore_common::schema::result::EncodingInfo,
    legacy: &qemicore_common::schema::result::EncodingInfo,
    orbitals: usize,
    precision: f64,
) {
    let p = e.uniform_preparation.as_ref().unwrap();
    assert_eq!(p.branches.len(), e.rank + 1);
    assert_eq!(p.root.valid_states, (e.rank + 1) as u64);
    assert_eq!(p.root_bits, 8);
    assert_eq!(p.conditional_bits, 9);
    assert_eq!(e.energy_offset, legacy.energy_offset);
    assert_eq!(e.coefficient_precision, legacy.coefficient_precision);
    assert_eq!(e.df_coefficient_precision, legacy.df_coefficient_precision);
    assert_eq!(e.df_rotation_precision, legacy.df_rotation_precision);
    assert_eq!(e.lambda.to_bits(), legacy.lambda.to_bits());
    let inputs = encoding::Inputs {
        spin_orbitals: 2 * orbitals,
        lambda: e.lambda,
        precision,
        coefficient_bits: 4,
    };
    let angles = AngleBits {
        root: 8,
        conditional: 9,
    };
    let cost = if e.encoding == "single-factorization" {
        uniform_cost::single(
            encoding::SingleFactorization { rank: e.rank },
            &inputs,
            angles,
        )
        .unwrap()
    } else {
        uniform_cost::double(
            encoding::DoubleFactorization {
                rank: e.rank,
                eigenvectors: e.eigenvectors.unwrap(),
                rotation_bits: 8,
            },
            &inputs,
            angles,
        )
        .unwrap()
    };
    assert_eq!(
        (e.steps, e.toffolis_per_step, e.toffolis, e.logical_qubits),
        (
            cost.steps,
            cost.toffolis_per_step,
            cost.toffolis,
            cost.logical_qubits
        )
    );
    assert_eq!(
        e.factory.as_ref().unwrap(),
        &qemicore_resource::factory::estimate(
            &Ctx::new(),
            qemicore_resource::SurfaceCode::default(),
            qemicore_resource::Device::default(),
            cost.logical_qubits,
            cost.toffolis,
            qemicore_resource::factory::Settings::default()
        )
        .unwrap()
    );
    let b = e.budget.as_ref().unwrap();
    let terms: Vec<_> = b
        .terms
        .iter()
        .filter(|t| {
            t.source
                .as_deref()
                .is_some_and(|s| s.starts_with("SF/DF uniform preparation:"))
        })
        .collect();
    assert_eq!(terms.len(), 1);
    assert_eq!(terms[0].magnitude().to_bits(), p.bound.to_bits());
    assert_eq!(
        b.terms.len(),
        legacy.budget.as_ref().unwrap().terms.len() + 1
    );
    assert!(
        b.total().0.is_nan(),
        "omissions must prevent a complete bound"
    );
    assert!(
        !b.omitted
            .iter()
            .any(|s| s == encoding::sf_precision::OMISSION
                || s == encoding::df_precision::OMISSION
                || s == encoding::df_rotation::OMISSION)
    );
}

#[test]
fn dense_direct_fitted_full_active_and_rotation_jobs_rebuild_matching_costs() {
    for fock in ["dense", "direct", "df"] {
        for active in [false, true] {
            for rotations in [false, true] {
                let spec = request(fock, active, rotations);
                let result = run(&spec);
                let mut old = spec.clone();
                old.task.encoding.as_mut().unwrap().uniform_preparation = None;
                let reference = run(&old);
                assert_eq!(result.energy, reference.energy);
                assert_eq!(result.unc, reference.unc);
                let r = result.resource.as_ref().unwrap();
                let original = reference.resource.as_ref().unwrap();
                assert_eq!(r.budget, original.budget);
                assert_eq!(r.precision.to_bits(), original.precision.to_bits());
                let plan = qemicore_workflow::plan(&spec, u64::MAX).unwrap();
                assert_eq!(plan.run_id, result.run.id);
                let ao = if active { 7_u64 } else { 2 };
                let minimum = (ao * (ao + 1) / 2 + 1) * 8192 + 4096;
                assert!(plan.memory.required_bytes >= minimum);
                for (e, legacy) in r.encodings.iter().zip(&original.encodings) {
                    check_encoding(e, legacy, r.orbitals, r.precision);
                }
                let report = qemicore_common::report::markdown::render(&result).unwrap();
                assert!(report.contains("uniform preparation"));
                assert!(report.contains("QPE allowance is not a total accuracy target"));
                assert_eq!(
                    CalcResult::from_json(&result.to_json().unwrap())
                        .unwrap()
                        .resource,
                    result.resource
                );
            }
        }
    }
}

#[test]
fn cache_rejects_missing_tampered_preparations_costs_and_budget_terms() {
    let spec = request("direct", false, true);
    let fresh = run(&spec);
    let root = std::env::temp_dir().join(format!("qemicore-uniform-cache-{}", std::process::id()));
    std::fs::create_dir(&root).unwrap();
    let path = root.join("cache.qdb");
    let mut store = SqliteStore::open(&path).unwrap();
    let key = CacheKey::of(&spec).unwrap();
    for row in 0..2 {
        for variant in 0..19 {
            let mut value = serde_json::to_value(&fresh).unwrap();
            let e = &mut value["resource"]["encodings"][row];
            match variant {
                0 => {
                    e.as_object_mut().unwrap().remove("uniform_preparation");
                }
                1 => e["uniform_preparation"]["method"] = json!("old"),
                2 => e["uniform_preparation"]["root_bits"] = json!(10),
                3 => e["uniform_preparation"]["root"]["failure_probability"] = json!(0.25),
                4 => e["uniform_preparation"]["branches"][0]["probability"] = json!(0.125),
                5 => e["uniform_preparation"]["branches"][0]["label"] = json!(99),
                6 => e["uniform_preparation"]["bound"] = json!(1.0),
                7 => {
                    e["uniform_preparation"]["branches"][0]["preparation"]["valid_states"] =
                        json!(99);
                }
                8 => e["toffolis"] = json!(1),
                9 => e["toffolis_per_step"] = json!(1),
                10 => e["logical_qubits"] = json!(1),
                11 => e["seconds"] = json!(0.0),
                12 => e["factory"] = Value::Null,
                13 => e["model"] = json!("old"),
                14 => e["budget"]["omitted"] = json!([]),
                15 => e["budget"]["terms"].as_array_mut().unwrap().retain(|t| {
                    !t["source"]
                        .as_str()
                        .is_some_and(|s| s.starts_with("SF/DF uniform preparation:"))
                }),
                16 => e["uniform_preparation"]["branches"][0]["weighted_bound"] = json!(-0.0),
                17 => e["preparation_rotation_bits"] = json!(64),
                _ => {
                    value["resource"]["encodings"] = json!([]);
                }
            }
            let old = CalcResult::from_json(&value.to_string()).unwrap();
            store.record(&key, &old, None).unwrap();
            let r = execute_cached(&Ctx::new(), &spec, Some(&mut store)).unwrap();
            assert!(!r.run.cached, "row {row} variant {variant}");
            assert_eq!(r.resource, fresh.resource);
            assert!(
                execute_cached(&Ctx::new(), &spec, Some(&mut store))
                    .unwrap()
                    .run
                    .cached,
                "fresh row {row} variant {variant}"
            );
        }
    }
    drop(store);
    std::fs::remove_file(path).unwrap();
    std::fs::remove_dir(root).unwrap();
}

#[test]
fn result_extensions_are_readable_and_thread_fingerprints_match() {
    let spec = request("dense", true, true);
    let run_threads = |threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| run(&spec))
    };
    let first = run_threads(1);
    for threads in [2, 8] {
        assert_eq!(run_threads(threads).resource, first.resource);
    }
    let mut v = serde_json::to_value(&first).unwrap();
    for e in v["resource"]["encodings"].as_array_mut().unwrap() {
        e["uniform_preparation"]["future"] = json!(true);
        e["uniform_preparation"]["root"]["future"] = json!(true);
        e["uniform_preparation"]["branches"][0]["future"] = json!(true);
    }
    assert_eq!(
        CalcResult::from_json(&v.to_string()).unwrap().resource,
        first.resource
    );
    let capabilities = qemicore_workflow::capabilities::capabilities_document().unwrap();
    assert!(
        capabilities
            .to_string()
            .contains("native-explicit-uniform-cost/1")
    );
}

#[test]
fn parallel_factories_use_recosted_counts_and_thc_remains_unchanged() {
    let mut value = serde_json::to_value(request("direct", false, true)).unwrap();
    value["task"]["encoding"]["parallel_factory"] = json!({"factories":3});
    value["task"]["encoding"]["thc"] = json!({"rank":2,"max_iterations":5});
    let with = run(&JobSpec::from_json(&value.to_string()).unwrap());
    value["task"]["encoding"]
        .as_object_mut()
        .unwrap()
        .remove("uniform_preparation");
    let without = run(&JobSpec::from_json(&value.to_string()).unwrap());
    let a = with.resource.as_ref().unwrap();
    let b = without.resource.as_ref().unwrap();
    assert_eq!(a.encodings.last(), b.encodings.last());
    assert!(a.encodings.last().unwrap().uniform_preparation.is_none());
    for row in &a.encodings[..2] {
        let info = row.parallel_factory.as_ref().unwrap();
        let c = info.controls;
        let expected = qemicore_resource::factory::estimate_parallel(
            &Ctx::new(),
            qemicore_resource::SurfaceCode {
                threshold: c.threshold,
                prefactor: c.prefactor,
            },
            qemicore_resource::Device {
                error_rate: c.error_rate,
                cycle_seconds: c.cycle_seconds,
            },
            row.logical_qubits,
            row.toffolis,
            qemicore_resource::factory::Settings {
                injection_error: c.injection_error,
                target_failure: c.target_failure,
                max_levels: c.max_levels,
                max_distance: c.max_distance,
                toffoli_steps: c.toffoli_steps,
            },
            c.factories,
        )
        .unwrap();
        assert_eq!(
            serde_json::to_value(&info.estimate).unwrap(),
            serde_json::to_value(expected).unwrap()
        );
    }
}

#[test]
fn full_audit_recomputes_upstream_coefficients_and_preserves_mismatch_evidence() {
    use qemicore_common::schema::{
        cache::AuditOutcome,
        error_term::{ConfidenceBasis, ErrorTerm, TermKind},
    };
    use qemicore_workflow::store::{Verification, execute_cached_verified};
    let spec = request("direct", false, true);
    let key = CacheKey::of(&spec).unwrap();
    let fresh = run(&spec);
    let mut altered = fresh.clone();
    let row = &mut altered.resource.as_mut().unwrap().encodings[0];
    let p = row.coefficient_precision.as_mut().unwrap();
    for (i, b) in p.branches.iter_mut().enumerate() {
        // Preserve actual root weights/preparations and all local identities.
        // Freshness cannot certify these invented upstream coefficient errors.
        b.l1_error += 0.001;
        b.conditional_bound = b.encoded_weight
            * if i == 0 {
                b.l1_error
            } else {
                2.0 * b.l1_error * (b.ideal_norm + b.encoded_norm)
            };
    }
    p.conditional_bound = qemicore_tensor::reduce::sum(
        &p.branches
            .iter()
            .map(|b| b.conditional_bound)
            .collect::<Vec<_>>(),
    );
    p.bound = p.root_bound + p.conditional_bound;
    let term = row
        .budget
        .as_mut()
        .unwrap()
        .terms
        .iter_mut()
        .find(|t| {
            t.source
                .as_deref()
                .is_some_and(|s| s.starts_with("SF coefficient precision:"))
        })
        .unwrap();
    let source = term.source.clone();
    *term = ErrorTerm::symmetric(TermKind::Numeric, p.bound, ConfidenceBasis::Bound);
    term.source = source;
    let mut store = SqliteStore::in_memory().unwrap();
    store.record(&key, &altered, None).unwrap();
    assert!(
        execute_cached(&Ctx::new(), &spec, Some(&mut store))
            .unwrap()
            .run
            .cached
    );
    let stored = store.lookup(&key).unwrap().unwrap().to_json().unwrap();
    let audited =
        execute_cached_verified(&Ctx::new(), &spec, &mut store, Verification::default()).unwrap();
    assert_eq!(audited.status, Status::Fail);
    assert_eq!(
        audited.cache_audit.as_ref().unwrap().outcome,
        AuditOutcome::Mismatch
    );
    assert_eq!(
        audited.cache_audit.as_ref().unwrap().differing_fields,
        ["/resource"]
    );
    assert_eq!(audited.resource, fresh.resource);
    assert_eq!(
        store.lookup(&key).unwrap().unwrap().to_json().unwrap(),
        stored
    );
}

#[test]
fn live_preparation_stage_cancellation_returns_no_partial_resource_record() {
    use qemicore_common::{
        QError,
        ctx::{Progress, ProgressSink},
    };
    use std::sync::Arc;
    struct Cancel(Ctx);
    impl ProgressSink for Cancel {
        fn emit(&self, event: &Progress) {
            if event.stage.ends_with("/uniform-preparation") && event.fraction.is_some() {
                self.0.cancel_token().cancel();
            }
        }
    }
    let base = Ctx::new();
    let ctx = base.clone().with_progress(Arc::new(Cancel(base)));
    let result = execute(&ctx, &request("direct", false, true));
    assert!(ctx.cancel_token().is_cancelled());
    match result {
        Err(QError::Cancelled { .. }) => {}
        Ok(r) => {
            assert_eq!(r.status, Status::Fail);
            assert_eq!(r.error.as_ref().unwrap().code(), "CANCELLED");
            assert!(r.resource.is_none());
        }
        other => panic!("expected cancellation, got {other:?}"),
    }
    assert_eq!(ctx.memory().used(), 0);
}
