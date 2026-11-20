//! Native rank decisions across canonical jobs, plans, reports and caches.
use qemicore_common::{
    ctx::Ctx,
    schema::{
        job::JobSpec,
        result::{CalcResult, Status},
    },
};
use qemicore_workflow::{
    execute,
    settings::canonical_spec,
    store::{CacheKey, ResultStore, SqliteStore, execute_cached},
};
use serde_json::{Value, json};

fn request(fock: &str, active: bool, target: f64) -> Value {
    let mut v = json!({"mol":{"geom":if active {"O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587"} else {"H 0 0 0\nH 0 0 0.74"}},"method":{"method":"RHF","basis":"STO-3G"},"engine":{"fock":fock,"cholesky_threshold":0.01,"stability":{"mode":"off"}},"task":{"prop":"resource","precision":0.001,"encoding":{"thc":{"rank":3,"objective":"integrals","replacement_target_ha":target}}}});
    if active {
        v["task"]["active_space"] = json!({"selection":"window","electrons":2,"orbitals":2});
    }
    v
}
fn spec(v: &Value) -> JobSpec {
    JobSpec::from_json(&v.to_string()).unwrap()
}
fn run(v: &Value) -> CalcResult {
    let ctx = Ctx::new();
    let result = execute(&ctx, &spec(v)).unwrap();
    assert_ne!(result.status, Status::Fail, "{:?}", result.error);
    assert_eq!(ctx.memory().used(), 0);
    result
}

#[test]
fn allowance_identity_refusals_and_conservative_planning_are_explicit() {
    let mut v = request("direct", false, 1e-8);
    let searched = canonical_spec(&spec(&v)).unwrap();
    assert_eq!(searched, canonical_spec(&searched).unwrap());
    v["task"]["encoding"]["thc"]
        .as_object_mut()
        .unwrap()
        .remove("replacement_target_ha");
    let fixed = canonical_spec(&spec(&v)).unwrap();
    assert_ne!(
        CacheKey::of(&fixed).unwrap(),
        CacheKey::of(&searched).unwrap()
    );
    assert!(
        !serde_json::to_value(&fixed).unwrap()["task"]["encoding"]["thc"]
            .as_object()
            .unwrap()
            .contains_key("replacement_target_ha")
    );
    let a = qemicore_workflow::plan::plan(&searched, u64::MAX).unwrap();
    let b = qemicore_workflow::plan::plan(&fixed, u64::MAX).unwrap();
    assert!(a.memory.required_bytes > b.memory.required_bytes);
    assert!(
        serde_json::to_value(a.cost)
            .unwrap()
            .to_string()
            .contains("rank search")
    );
    for value in [json!(0), json!(-1), json!("1e-8"), json!({})] {
        v["task"]["encoding"]["thc"]["replacement_target_ha"] = value;
        assert!(
            JobSpec::from_json(&v.to_string())
                .and_then(|s| canonical_spec(&s))
                .is_err()
        );
    }
}

#[test]
fn full_active_backends_cost_the_selected_rank_and_preserve_other_results() {
    for fock in ["dense", "direct", "df"] {
        for active in [false, true] {
            for target in [1e6, 1e-8] {
                let mut v = request(fock, active, target);
                let result = run(&v);
                let resource = result.resource.as_ref().unwrap();
                let e = &resource.encodings[2];
                let fit = e.thc_fit.as_ref().unwrap();
                let search = fit.rank_search.as_ref().unwrap();
                assert!(search.met);
                assert_eq!(e.rank, search.selected_rank);
                assert_eq!(search.min_rank, 2);
                assert_eq!(search.max_rank, 3);
                assert_eq!(search.selected_rank, if target > 1.0 { 2 } else { 3 });
                assert!(fit.replacement_error.magnitude() <= target);
                v["task"]["encoding"]["thc"]["rank"] = json!(e.rank);
                v["task"]["encoding"]["thc"]
                    .as_object_mut()
                    .unwrap()
                    .remove("replacement_target_ha");
                let fixed = run(&v);
                let old = fixed.resource.as_ref().unwrap();
                assert_eq!(result.energy, fixed.energy);
                assert_eq!(result.unc, fixed.unc);
                assert_eq!(resource.budget, old.budget);
                assert_eq!(&resource.encodings[..2], &old.encodings[..2]);
                assert_eq!(e.lambda.to_bits(), old.encodings[2].lambda.to_bits());
                assert_eq!(e.toffolis, old.encodings[2].toffolis);
                assert_eq!(e.budget, old.encodings[2].budget);
                assert_eq!(e.energy_offset, old.encodings[2].energy_offset);
                assert!(
                    qemicore_common::report::markdown::render(&result)
                        .unwrap()
                        .contains("THC rank search")
                );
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
fn exhausted_rank_budget_and_local_fit_stopping_are_separate() {
    for (target, met) in [(1e-12, false), (1e6, true)] {
        let mut v = request("direct", false, target);
        v["task"]["encoding"]["thc"]["rank"] = json!(2);
        v["task"]["encoding"]["thc"]["max_iterations"] = json!(0);
        let result = run(&v);
        let fit = result.resource.as_ref().unwrap().encodings[2]
            .thc_fit
            .as_ref()
            .unwrap();
        let search = fit.rank_search.as_ref().unwrap();
        assert_eq!(search.met, met);
        assert_eq!(search.candidates.len(), 1);
        assert_eq!(fit.stop, "iteration_limit");
        assert_eq!(
            result
                .warnings
                .iter()
                .any(|w| w.code == "THC_RANK_TARGET_NOT_REACHED"),
            !met
        );
        assert!(
            result
                .warnings
                .iter()
                .any(|w| w.code == "THC_RESIDUAL_NOT_REACHED")
        );
        assert!(!met || fit.replacement_error.magnitude() <= target);
    }
}

#[test]
fn cache_rejects_missing_inconsistent_and_tampered_rank_decisions() {
    let root = std::env::temp_dir().join(format!("qemicore-thc-rank-cache-{}", std::process::id()));
    std::fs::create_dir(&root).unwrap();
    let path = root.join("cache.qdb");
    let v = request("direct", false, 1e-8);
    let request = spec(&v);
    let key = CacheKey::of(&request).unwrap();
    let fresh = run(&v);
    let mut store = SqliteStore::open(&path).unwrap();
    for variant in 0..8 {
        let mut old = serde_json::to_value(&fresh).unwrap();
        let e = &mut old["resource"]["encodings"][2];
        match variant {
            0 => e["thc_fit"]
                .as_object_mut()
                .unwrap()
                .remove("rank_search")
                .map(|_| ())
                .unwrap(),
            1 => e["rank"] = json!(2),
            2 => e["thc_fit"]["rank_search"]["met"] = json!(false),
            3 => e["thc_fit"]["rank_search"]["method"] = json!("stale"),
            4 => e["thc_fit"]["rank_search"]["candidates"][0]["rank"] = json!(3),
            5 => e["thc_fit"]["rank_search"]["candidates"][0]["replacement_bound_ha"] = json!(0),
            6 => e["thc_fit"]["rank_search"]["replacement_target_ha"] = json!(1e-6),
            _ => e["thc_fit"]["rank_search"]["selected_rank"] = json!(2),
        }
        store
            .record(
                &key,
                &CalcResult::from_json(&old.to_string()).unwrap(),
                None,
            )
            .unwrap();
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
fn candidate_decisions_are_bitwise_thread_repeatable_for_both_objectives() {
    for objective in ["factors", "integrals"] {
        let mut v = request("dense", false, 1e-8);
        v["task"]["encoding"]["thc"]["objective"] = json!(objective);
        v["task"]["encoding"]["thc"]["max_iterations"] = json!(3);
        let compute = |threads| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| serde_json::to_value(run(&v).resource).unwrap())
        };
        assert_eq!(compute(1), compute(2));
        assert_eq!(compute(1), compute(8));
    }
}

#[test]
fn projected_active_dimension_is_resolved_before_search_not_assumed_by_plan() {
    let mut v = request("direct", true, 1e6);
    v["task"]["active_space"] = json!({"selection":"avas","atomic_orbitals":["O p"]});
    v["task"]["encoding"]["thc"]["rank"] = json!(6);
    qemicore_workflow::plan::plan(&spec(&v), u64::MAX).unwrap();
    let result = run(&v);
    let resource = result.resource.unwrap();
    assert!(resource.orbitals < 7);
    let search = resource.encodings[2]
        .thc_fit
        .as_ref()
        .unwrap()
        .rank_search
        .as_ref()
        .unwrap();
    assert_eq!(search.min_rank, resource.orbitals);
    assert!(search.met);
}
