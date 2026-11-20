//! Molecular SF coefficient budgets, unchanged classical results and cache refresh.
use qemicore_common::{
    ctx::Ctx,
    schema::{
        job::JobSpec,
        result::{CalcResult, Status},
    },
};
use qemicore_resource::encoding::sf_precision;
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
    let e = &r.encodings[0];
    let p = e.coefficient_precision.as_ref().unwrap();
    assert_eq!(p.method, sf_precision::METHOD);
    assert_eq!(p.coefficient_bits, bits);
    assert_eq!(p.orbital_pairs, r.orbitals * (r.orbitals + 1) / 2);
    assert_eq!(p.branches.len(), e.rank + 1);
    assert_eq!(
        p.bound.to_bits(),
        (p.root_bound + p.conditional_bound).to_bits()
    );
    let terms: Vec<_> = e
        .budget
        .as_ref()
        .unwrap()
        .terms
        .iter()
        .filter(|t| {
            t.source
                .as_deref()
                .is_some_and(|s| s.starts_with("SF coefficient precision:"))
        })
        .collect();
    assert_eq!(terms.len(), 1);
    assert_eq!(terms[0].magnitude().to_bits(), p.bound.to_bits());
    assert!(
        e.budget
            .as_ref()
            .unwrap()
            .omitted
            .iter()
            .any(|s| s == sf_precision::OMISSION)
    );
    assert!(e.model.contains(sf_precision::OMISSION));
    assert!(r.encodings[1].coefficient_precision.is_none());
    assert!(
        r.encodings[1]
            .model
            .contains(qemicore_resource::encoding::df_precision::OMISSION)
    );
    let report = qemicore_common::report::markdown::render(result).unwrap();
    assert!(report.contains("single-factorization coefficient precision"));
    assert!(report.contains("not a full circuit-accuracy certificate"));
}

#[test]
fn full_active_dense_direct_and_fitted_jobs_include_the_bound_once() {
    for fock in ["dense", "direct", "df"] {
        for active in [false, true] {
            let coarse = run(&request(fock, active, 1));
            let fine = run(&request(fock, active, 64));
            check(&coarse, 1);
            check(&fine, 64);
            assert_eq!(coarse.energy, fine.energy);
            assert_eq!(coarse.unc, fine.unc);
            let a = coarse.resource.as_ref().unwrap();
            let b = fine.resource.as_ref().unwrap();
            assert_eq!(a.budget, b.budget);
            assert_eq!(a.precision.to_bits(), b.precision.to_bits());
            assert_eq!(a.lambda.to_bits(), b.lambda.to_bits());
            assert_eq!(a.encodings[0].energy_offset, b.encodings[0].energy_offset);
            // DF now accounts for its own coefficient quantization too; remove
            // only that new term when comparing its otherwise unchanged budget.
            let without_df_precision = |e: &qemicore_common::schema::result::EncodingInfo| {
                let mut budget = e.budget.clone().unwrap();
                budget.terms.retain(|t| {
                    !t.source
                        .as_deref()
                        .is_some_and(|s| s.starts_with("DF coefficient precision:"))
                });
                budget
            };
            assert_eq!(
                without_df_precision(&a.encodings[1]),
                without_df_precision(&b.encodings[1])
            );
            assert!(
                a.encodings[0].coefficient_precision.as_ref().unwrap().bound
                    > b.encodings[0].coefficient_precision.as_ref().unwrap().bound
            );
            assert!(b.encodings[0].coefficient_precision.as_ref().unwrap().bound < 1e-10);
            let plan = qemicore_workflow::plan::plan(&request(fock, active, 64), u64::MAX).unwrap();
            assert_eq!(plan.run_id, fine.run.id);
            assert!(
                plan.memory.required_bytes
                    >= sf_precision::workspace_bytes(b.orbitals, b.encodings[0].rank).unwrap()
            );
        }
    }
}

#[test]
fn additive_metadata_is_readable_but_missing_or_tampered_cache_data_is_refreshed() {
    let root = std::env::temp_dir().join(format!(
        "qemicore-sf-precision-cache-{}",
        std::process::id()
    ));
    std::fs::create_dir(&root).unwrap();
    let path = root.join("cache.qdb");
    let request = request("direct", false, 1);
    let fresh = run(&request);
    let key = CacheKey::of(&request).unwrap();
    let mut store = SqliteStore::open(&path).unwrap();
    for variant in 0..13 {
        let mut old = serde_json::to_value(&fresh).unwrap();
        let e = &mut old["resource"]["encodings"][0];
        match variant {
            0 => {
                e.as_object_mut().unwrap().remove("coefficient_precision");
            }
            1 => e["coefficient_precision"]["method"] = json!("stale"),
            2 => e["coefficient_precision"]["coefficient_bits"] = json!(64),
            3 => e["coefficient_precision"]["orbital_pairs"] = json!(99),
            4 => {
                e["coefficient_precision"]["branches"]
                    .as_array_mut()
                    .unwrap()
                    .pop();
            }
            5 => e["coefficient_precision"]["bound"] = json!(99.0),
            6 => e["coefficient_precision"]["branches"][0]["l1_error"] = json!(99.0),
            7 => e["coefficient_precision"]["branches"][0]["ideal_norm"] = json!(99.0),
            8 => e["coefficient_precision"]["branches"][0]["encoded_weight"] = json!(99.0),
            9 => {
                e["budget"]["terms"].as_array_mut().unwrap().retain(|t| {
                    !t["source"]
                        .as_str()
                        .is_some_and(|s| s.starts_with("SF coefficient precision:"))
                });
            }
            10 => e["budget"]["omitted"] = json!([]),
            11 => e["coefficient_precision"]["convention"] = json!(""),
            _ => {
                let info = e["coefficient_precision"].clone();
                old["resource"]["encodings"][1]["coefficient_precision"] = info;
            }
        }
        let old = CalcResult::from_json(&old.to_string()).unwrap();
        if variant == 0 {
            assert!(
                old.resource.as_ref().unwrap().encodings[0]
                    .coefficient_precision
                    .is_none()
            );
        }
        store.record(&key, &old, None).unwrap();
        let result = execute_cached(&Ctx::new(), &request, Some(&mut store)).unwrap();
        assert!(!result.run.cached, "variant {variant}");
        assert_eq!(result.resource, fresh.resource);
        assert!(
            execute_cached(&Ctx::new(), &request, Some(&mut store))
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
fn molecular_bounds_are_bitwise_repeatable_across_thread_counts() {
    let request = request("dense", true, 10);
    let compute = |threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| serde_json::to_value(run(&request).resource).unwrap())
    };
    assert_eq!(compute(1), compute(2));
    assert_eq!(compute(1), compute(8));
}

#[test]
fn explicit_defaults_keep_identity_and_coefficient_precision_does_not_enter_classical_uncertainty()
{
    let explicit = request("direct", false, 10);
    let mut v = serde_json::to_value(&explicit).unwrap();
    v["task"]["encoding"] = Value::Null;
    let omitted = JobSpec::from_json(&v.to_string()).unwrap();
    let a = run(&explicit);
    let b = run(&omitted);
    assert_eq!(a.run.id, b.run.id);
    assert_eq!(a.resource, b.resource);
    assert!(a.unc.terms.iter().all(|t| {
        !t.source
            .as_deref()
            .is_some_and(|s| s.starts_with("SF coefficient precision:"))
    }));
}
