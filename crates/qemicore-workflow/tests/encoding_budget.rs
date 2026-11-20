//! Representation-specific budgets through ordinary molecular resource jobs.
use qemicore_common::{
    ctx::Ctx,
    schema::{
        error_term::TermKind,
        job::JobSpec,
        result::{CalcResult, Status},
    },
};
use qemicore_workflow::{
    execute,
    store::{CacheKey, ResultStore, SqliteStore, execute_cached},
};
use serde_json::json;

fn job(fock: &str, active: bool) -> JobSpec {
    let mut v = json!({"mol":{"geom":if active {"O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587"} else {"H 0 0 0\nH 0 0 0.74"}},"method":{"method":"RHF","basis":"STO-3G"},"engine":{"fock":fock,"cholesky_threshold":0.01,"stability":{"mode":"off"}},"task":{"prop":"resource","precision":0.001}});
    if active {
        v["task"]["active_space"] = json!({"selection":"window","electrons":2,"orbitals":2});
    }
    JobSpec::from_json(&v.to_string()).unwrap()
}

#[test]
fn dense_direct_fitted_and_active_jobs_compose_encoding_specific_terms() {
    for fock in ["dense", "direct", "df"] {
        for active in [false, true] {
            let ctx = Ctx::new();
            let result = execute(&ctx, &job(fock, active)).unwrap();
            assert_ne!(
                result.status,
                Status::Fail,
                "{fock}/{active}: {:?}",
                result.error
            );
            let resource = result.resource.as_ref().unwrap();
            assert_eq!(resource.encodings.len(), 2);
            let base = resource.budget.as_ref().unwrap();
            for (index, encoding) in resource.encodings.iter().enumerate() {
                let offset = encoding.energy_offset.as_ref().unwrap();
                assert_eq!(
                    offset.amplification.to_bits(),
                    encoding.lambda_two_body.to_bits()
                );
                assert_eq!(
                    offset.core_energy.to_bits(),
                    resource
                        .active_space
                        .as_ref()
                        .map_or(0.0, |a| a.core_energy)
                        .to_bits()
                );
                assert!(offset.nuclear_repulsion > 0.0);
                assert_eq!(
                    offset.nuclear_repulsion.to_bits(),
                    result.energy.nuclear.to_bits()
                );
                assert!(offset.convention.starts_with("amplified-sf-df/1:"));
                assert_eq!(
                    offset.total.to_bits(),
                    (offset.one_body_trace
                        + offset.factor_centering
                        + offset.amplification
                        + offset.nuclear_repulsion
                        + offset.core_energy)
                        .to_bits()
                );
                let b = encoding.budget.as_ref().unwrap();
                assert_eq!(&b.terms[..base.terms.len()], &base.terms);
                assert_eq!(b.terms.len(), base.terms.len() + 2 + index);
                assert!(
                    b.terms[base.terms.len() + index]
                        .source
                        .as_deref()
                        .unwrap()
                        .contains("normal-ordering")
                );
                assert!(b.total().0.is_nan());
                assert!(b.basis().is_none());
                let omission = if index == 0 {
                    assert_eq!(b.terms.last().unwrap().kind, TermKind::Numeric);
                    assert!(encoding.coefficient_precision.is_some());
                    qemicore_resource::encoding::sf_precision::OMISSION
                } else {
                    assert_eq!(b.terms.last().unwrap().kind, TermKind::Numeric);
                    assert!(encoding.df_coefficient_precision.is_some());
                    qemicore_resource::encoding::df_precision::OMISSION
                };
                assert!(b.omitted.iter().any(|s| s == omission));
                assert!(b.omitted.iter().any(|s| s.contains("floating-point")));
                assert_eq!(
                    b.terms.iter().any(|t| t.kind == TermKind::ActiveSpace),
                    active
                );
            }
            let text = qemicore_common::report::markdown::render(&result).unwrap();
            assert!(text.contains("single-factorization energy budget"));
            assert!(text.contains("double-factorization energy budget"));
            assert!(text.contains("double-factorization energy restoration"));
            assert!(text.contains("not to the classical total energy"));
            assert!(text.contains("Overall encoding-energy uncertainty: **not estimated**"));
            let back = CalcResult::from_json(&result.to_json().unwrap()).unwrap();
            assert_eq!(back.resource, result.resource);
            assert_eq!(ctx.memory().used(), 0);
        }
    }
}

#[test]
fn encoding_budget_does_not_change_classical_energy_or_job_identity() {
    let s = job("dense", false);
    let planned = qemicore_workflow::plan(&s, 1 << 28).unwrap();
    let result = execute(&Ctx::new(), &s).unwrap();
    assert_eq!(result.run.id, planned.run_id);
    assert_eq!(result.run.id, CacheKey::of(&s).unwrap().spec_hash[..8]);
    let mut energy = s.clone();
    energy.task.prop = "energy".into();
    energy.task.precision = None;
    let other = execute(&Ctx::new(), &energy).unwrap();
    assert_eq!(result.energy.total.to_bits(), other.energy.total.to_bits());
    assert_eq!(result.unc, other.unc);
    let c = qemicore_workflow::capabilities_document().unwrap();
    assert_eq!(
        c["resource_encoding"]["energy_budget"]["overall_accuracy_certified"],
        false
    );
    assert_eq!(
        c["resource_encoding"]["energy_offset"]["finite_precision_certified"],
        false
    );
}

#[test]
fn old_offsets_are_readable_but_refreshed_without_changing_scientific_results() {
    let root = std::env::temp_dir().join(format!("qemicore-energy-offset-{}", std::process::id()));
    std::fs::create_dir(&root).unwrap();
    let path = root.join("store.qdb");
    let spec = job("direct", true);
    let result = execute(&Ctx::new(), &spec).unwrap();
    let mut old = serde_json::to_value(&result).unwrap();
    for e in old["resource"]["encodings"].as_array_mut().unwrap() {
        e.as_object_mut().unwrap().remove("energy_offset");
    }
    let old = CalcResult::from_json(&old.to_string()).unwrap();
    assert!(
        old.resource
            .as_ref()
            .unwrap()
            .encodings
            .iter()
            .all(|e| e.energy_offset.is_none())
    );
    assert!(
        !qemicore_common::report::markdown::render(&old)
            .unwrap()
            .contains("### double-factorization energy restoration")
    );
    let mut store = SqliteStore::open(&path).unwrap();
    store
        .record(&CacheKey::of(&spec).unwrap(), &old, None)
        .unwrap();
    let fresh = execute_cached(&Ctx::new(), &spec, Some(&mut store)).unwrap();
    assert!(!fresh.run.cached);
    assert_eq!(fresh.run.id, result.run.id);
    assert_eq!(fresh.resource, result.resource);
    assert_eq!(fresh.energy, result.energy);
    assert_eq!(fresh.unc, result.unc);
    let hit = execute_cached(&Ctx::new(), &spec, Some(&mut store)).unwrap();
    assert!(hit.run.cached);
    assert_eq!(hit.resource, result.resource);
    drop(store);
    std::fs::remove_file(path).unwrap();
    std::fs::remove_dir(root).unwrap();
}

#[test]
fn old_encoding_results_are_readable_but_recomputed_before_a_current_cache_hit() {
    let root =
        std::env::temp_dir().join(format!("qemicore-encoding-budget-{}", std::process::id()));
    std::fs::create_dir(&root).unwrap();
    let path = root.join("store.qdb");
    let s = job("dense", false);
    let key = CacheKey::of(&s).unwrap();
    let result = execute(&Ctx::new(), &s).unwrap();
    let mut legacy = serde_json::to_value(&result).unwrap();
    for e in legacy["resource"]["encodings"].as_array_mut().unwrap() {
        e.as_object_mut().unwrap().remove("budget");
    }
    let legacy = CalcResult::from_json(&legacy.to_string()).unwrap();
    assert!(
        legacy.resource.as_ref().unwrap().encodings[0]
            .budget
            .is_none()
    );
    let mut store = SqliteStore::open(&path).unwrap();
    store.record(&key, &legacy, None).unwrap();
    let refreshed = execute_cached(&Ctx::new(), &s, Some(&mut store)).unwrap();
    assert!(!refreshed.run.cached);
    assert!(
        refreshed.resource.as_ref().unwrap().encodings[0]
            .budget
            .is_some()
    );
    let hit = execute_cached(&Ctx::new(), &s, Some(&mut store)).unwrap();
    assert!(hit.run.cached);
    assert_eq!(hit.resource, refreshed.resource);
    drop(store);
    std::fs::remove_file(path).unwrap();
    std::fs::remove_dir(root).unwrap();
}
