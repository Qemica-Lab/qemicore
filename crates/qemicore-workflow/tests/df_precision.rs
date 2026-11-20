//! Native DF job budgets: actual retained spectra, unchanged costs, cache guards.
//! Fine-width gate declared before execution: coefficient bound < 1e-10 Ha.
use qemicore_common::{
    ctx::Ctx,
    schema::{
        error_term::{ConfidenceBasis, TermKind},
        job::JobSpec,
        result::{CalcResult, Status},
    },
};
use qemicore_resource::encoding::{self, BlockEncoding, df_precision};
use qemicore_workflow::{
    execute,
    store::{CacheKey, ResultStore, SqliteStore, execute_cached},
};
use serde_json::{Value, json};

fn request(fock: &str, active: bool, bits: u32) -> JobSpec {
    let mut v = json!({"mol":{"geom":if active {"O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587"} else {"H 0 0 0\nH 0 0 0.74"}},"method":{"method":"RHF","basis":"STO-3G"},"engine":{"fock":fock,"cholesky_threshold":0.01,"stability":{"mode":"off"}},"task":{"prop":"resource","precision":0.001,"encoding":{"coefficient_bits":bits}}});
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

fn check(result: &CalcResult, bits: u32) {
    let r = result.resource.as_ref().unwrap();
    let e = &r.encodings[1];
    let p = e.df_coefficient_precision.as_ref().unwrap();
    assert!(e.coefficient_precision.is_none());
    assert!(r.encodings[0].df_coefficient_precision.is_none());
    assert_eq!(p.method, df_precision::METHOD);
    assert_eq!(p.coefficient_bits, bits);
    assert_eq!(p.root_labels.len(), e.rank + 1);
    assert_eq!(
        p.root_labels,
        p.conditional_eigenvalues
            .iter()
            .enumerate()
            .filter(|(i, n)| *i == 0 || **n > 0)
            .map(|(i, _)| i)
            .collect::<Vec<_>>()
    );
    assert_eq!(p.conditional_eigenvalues[0], r.orbitals);
    assert_eq!(p.conditional_eigenvalues.len(), p.branches.len());
    assert_eq!(
        p.conditional_eigenvalues[1..]
            .iter()
            .filter(|&&n| n > 0)
            .count(),
        e.rank
    );
    assert_eq!(
        p.conditional_eigenvalues[1..].iter().sum::<usize>(),
        e.eigenvectors.unwrap()
    );
    assert!(p.conditional_eigenvalues.iter().all(|&n| n <= r.orbitals));
    assert_eq!(
        p.bound.to_bits(),
        (p.root_bound + p.conditional_bound).to_bits()
    );
    let budget = e.budget.as_ref().unwrap();
    let terms: Vec<_> = budget
        .terms
        .iter()
        .filter(|t| {
            t.source
                .as_deref()
                .is_some_and(|s| s.starts_with("DF coefficient precision:"))
        })
        .collect();
    assert_eq!(terms.len(), 1);
    assert_eq!(terms[0].kind, TermKind::Numeric);
    assert_eq!(terms[0].basis, ConfidenceBasis::Bound);
    assert_eq!(terms[0].magnitude().to_bits(), p.bound.to_bits());
    assert!(budget.omitted.iter().any(|s| s == df_precision::OMISSION));
    assert!(
        !budget
            .omitted
            .iter()
            .any(|s| s == encoding::FINITE_PRECISION_OMISSION)
    );
    assert!(e.model.contains(df_precision::OMISSION));
    assert!(budget.total().0.is_nan());
    let cost = encoding::DoubleFactorization {
        rank: e.rank,
        eigenvectors: e.eigenvectors.unwrap(),
        rotation_bits: e.rotation_bits.unwrap(),
    }
    .cost(&encoding::Inputs {
        spin_orbitals: 2 * r.orbitals,
        lambda: e.lambda,
        precision: r.precision,
        coefficient_bits: bits,
    })
    .unwrap();
    assert_eq!(e.toffolis, cost.toffolis);
    assert_eq!(e.toffolis_per_step, cost.toffolis_per_step);
    assert_eq!(e.steps, cost.steps);
    assert_eq!(e.logical_qubits, cost.logical_qubits);
    let text = qemicore_common::report::markdown::render(result).unwrap();
    assert!(text.contains("double-factorization coefficient precision"));
    assert!(text.contains("fixed ideal rotations"));
    assert!(text.contains("not a full circuit-accuracy certificate"));
}

#[test]
fn dense_direct_fitted_full_and_active_jobs_account_once_without_changing_chemistry() {
    for fock in ["dense", "direct", "df"] {
        for active in [false, true] {
            let a = run(&request(fock, active, 1));
            let b = run(&request(fock, active, 64));
            check(&a, 1);
            check(&b, 64);
            assert_eq!(a.energy, b.energy);
            assert_eq!(a.unc, b.unc);
            let ar = a.resource.as_ref().unwrap();
            let br = b.resource.as_ref().unwrap();
            assert_eq!(ar.budget, br.budget);
            assert_eq!(ar.lambda.to_bits(), br.lambda.to_bits());
            assert_eq!(ar.precision.to_bits(), br.precision.to_bits());
            let x = &ar.encodings[1];
            let y = &br.encodings[1];
            assert_eq!(x.lambda.to_bits(), y.lambda.to_bits());
            assert_eq!(x.energy_offset, y.energy_offset);
            assert_eq!(x.rank, y.rank);
            assert_eq!(x.eigenvectors, y.eigenvectors);
            assert!(
                x.df_coefficient_precision.as_ref().unwrap().bound
                    > y.df_coefficient_precision.as_ref().unwrap().bound
            );
            assert!(y.df_coefficient_precision.as_ref().unwrap().bound < 1e-10);
            let plan = qemicore_workflow::plan(&request(fock, active, 64), u64::MAX).unwrap();
            assert_eq!(plan.run_id, b.run.id);
            assert!(
                plan.memory.required_bytes
                    >= df_precision::workspace_bytes(
                        br.orbitals,
                        y.df_coefficient_precision.as_ref().unwrap().branches.len() - 1
                    )
                    .unwrap()
            );
            assert_eq!(
                CalcResult::from_json(&b.to_json().unwrap())
                    .unwrap()
                    .resource,
                b.resource
            );
        }
    }
}

fn tamper(old: &mut Value, variant: usize) {
    let e = &mut old["resource"]["encodings"][1];
    match variant {
        0 => {
            e.as_object_mut()
                .unwrap()
                .remove("df_coefficient_precision");
        }
        1 => e["df_coefficient_precision"]["method"] = json!("stale"),
        2 => e["df_coefficient_precision"]["coefficient_bits"] = json!(64),
        3 => e["df_coefficient_precision"]["conditional_eigenvalues"][0] = json!(99),
        4 => {
            e["df_coefficient_precision"]["branches"]
                .as_array_mut()
                .unwrap()
                .pop();
        }
        5 => e["df_coefficient_precision"]["bound"] = json!(99.0),
        6 => e["df_coefficient_precision"]["branches"][0]["l1_error"] = json!(99.0),
        7 => e["df_coefficient_precision"]["branches"][0]["ideal_norm"] = json!(99.0),
        8 => e["df_coefficient_precision"]["branches"][0]["encoded_weight"] = json!(99.0),
        9 => e["budget"]["terms"].as_array_mut().unwrap().retain(|t| {
            !t["source"]
                .as_str()
                .is_some_and(|s| s.starts_with("DF coefficient precision:"))
        }),
        10 => e["budget"]["omitted"] = json!([]),
        11 => e["df_coefficient_precision"]["convention"] = json!(""),
        12 => e["df_coefficient_precision"]["conditional_eigenvalues"][1] = json!(0),
        13 => e["eigenvectors"] = json!(999),
        14 => e["rank"] = json!(999),
        16 => {
            e["coefficient_bits"] = json!(64);
            e["df_coefficient_precision"]["coefficient_bits"] = json!(64);
        }
        17 => e["rotation_bits"] = json!(64),
        18 => e["df_coefficient_precision"]["root_labels"][0] = json!(1),
        19 => {
            e["df_coefficient_precision"]["root_labels"]
                .as_array_mut()
                .unwrap()
                .pop();
        }
        20 => e["df_coefficient_precision"]["root_labels"][1] = json!(0),
        21 => {
            e["df_coefficient_precision"]
                .as_object_mut()
                .unwrap()
                .remove("root_labels");
        }
        _ => {
            let info = e["df_coefficient_precision"].clone();
            old["resource"]["encodings"][0]["df_coefficient_precision"] = info;
        }
    }
}

#[test]
fn legacy_missing_or_tampered_metadata_is_readable_but_never_a_current_hit() {
    let root = std::env::temp_dir().join(format!(
        "qemicore-df-precision-cache-{}",
        std::process::id()
    ));
    std::fs::create_dir(&root).unwrap();
    let path = root.join("cache.qdb");
    let spec = request("direct", false, 1);
    let fresh = run(&spec);
    let key = CacheKey::of(&spec).unwrap();
    let mut store = SqliteStore::open(&path).unwrap();
    for variant in 0..22 {
        let mut old = serde_json::to_value(&fresh).unwrap();
        tamper(&mut old, variant);
        let old = CalcResult::from_json(&old.to_string()).unwrap();
        if variant == 0 {
            assert!(
                old.resource.as_ref().unwrap().encodings[1]
                    .df_coefficient_precision
                    .is_none()
            );
        }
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
    drop(store);
    std::fs::remove_file(path).unwrap();
    std::fs::remove_dir(root).unwrap();
}

#[test]
fn defaults_capabilities_and_thread_bits_are_preserved() {
    let spec = request("dense", true, 10);
    let mut v = serde_json::to_value(&spec).unwrap();
    v["task"]["encoding"] = Value::Null;
    let omitted = JobSpec::from_json(&v.to_string()).unwrap();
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
    let b = run(&omitted);
    assert_eq!(a.run.id, b.run.id);
    assert_eq!(a.resource, b.resource);
    assert!(a.unc.terms.iter().all(|t| {
        !t.source
            .as_deref()
            .is_some_and(|s| s.starts_with("DF coefficient precision:"))
    }));
    let c = qemicore_workflow::capabilities_document().unwrap();
    let df = &c["resource_encoding"]["coefficient_precision"]["double_factorization"];
    assert_eq!(df["method"], df_precision::METHOD);
    assert_eq!(df["fixed_ideal_rotations"], true);
    assert_eq!(df["complete_circuit_accuracy_certified"], false);
    assert_eq!(df["automatic_width_allocation"], true);
    assert_eq!(df["allocation_path"], "task.encoding.df_allocation");
}

#[test]
fn full_audit_detects_internally_consistent_coefficient_tampering_without_overwriting() {
    use qemicore_common::schema::{cache::AuditOutcome, error_term::ErrorTerm};
    use qemicore_workflow::store::{Verification, execute_cached_verified};
    let spec = request("direct", false, 1);
    let key = CacheKey::of(&spec).unwrap();
    let fresh = run(&spec);
    let mut altered = fresh.clone();
    let e = &mut altered.resource.as_mut().unwrap().encodings[1];
    let p = e.df_coefficient_precision.as_mut().unwrap();
    for (i, b) in p.branches.iter_mut().enumerate() {
        // Leave empty branches alone; preserve every local arithmetic identity.
        if p.conditional_eigenvalues[i] == 0 {
            continue;
        }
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
    let term = e
        .budget
        .as_mut()
        .unwrap()
        .terms
        .iter_mut()
        .find(|t| {
            t.source
                .as_deref()
                .is_some_and(|s| s.starts_with("DF coefficient precision:"))
        })
        .unwrap();
    let source = term.source.clone();
    *term = ErrorTerm::symmetric(TermKind::Numeric, p.bound, ConfidenceBasis::Bound);
    term.source = source;
    let mut store = SqliteStore::in_memory().unwrap();
    store.record(&key, &altered, None).unwrap();
    // Ordinary freshness is not an independent coefficient recomputation.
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
        stored,
        store.lookup(&key).unwrap().unwrap().to_json().unwrap()
    );
}

#[test]
fn live_df_stage_cancellation_and_planned_admission_do_not_return_partial_budgets() {
    use qemicore_common::{
        QError,
        ctx::{Progress, ProgressSink},
    };
    use std::sync::Arc;
    struct Cancel(Ctx);
    impl ProgressSink for Cancel {
        fn emit(&self, event: &Progress) {
            if event.stage.ends_with("/df-coefficient-precision") {
                self.0.cancel_token().cancel();
            }
        }
    }
    let spec = request("direct", false, 10);
    let base = Ctx::new();
    let ctx = base.clone().with_progress(Arc::new(Cancel(base)));
    let result = execute(&ctx, &spec);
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
    let plan = qemicore_workflow::plan(&spec, u64::MAX).unwrap();
    let fresh = run(&spec);
    let resource = fresh.resource.as_ref().unwrap();
    let labels = resource.encodings[1]
        .df_coefficient_precision
        .as_ref()
        .unwrap()
        .branches
        .len();
    let native_bytes = df_precision::workspace_bytes(resource.orbitals, labels - 1).unwrap();
    assert!(plan.memory.required_bytes >= native_bytes);
    // The plan is a conservative aggregate, not the exact peak. Refuse below
    // the native DF owner's actual shape admission, not below that aggregate.
    let short = Ctx::new().with_memory_limit(native_bytes - 1);
    let rejected = execute(&short, &spec);
    match rejected {
        Err(QError::MemoryExceeded { .. }) => {}
        Ok(r) => assert_eq!(r.error.as_ref().unwrap().code(), "MEM_EXCEEDED"),
        other => panic!("expected admission refusal, got {other:?}"),
    }
    assert_eq!(short.memory().used(), 0);
}
