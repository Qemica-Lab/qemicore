//! Native full-integral THC objective through resource jobs and cached results.
use qemicore_common::{
    ctx::Ctx,
    schema::{
        job::{JobSpec, ThcObjective},
        result::{CalcResult, Status},
    },
};
use qemicore_workflow::{
    execute,
    settings::canonical_spec,
    store::{CacheKey, ResultStore, SqliteStore, execute_cached},
};
use serde_json::{Value, json};

fn request(fock: &str, active: bool) -> JobSpec {
    let mut v = json!({"mol":{"geom":if active {"O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587"} else {"H 0 0 0\nH 0 0 0.74"}},"method":{"method":"RHF","basis":"STO-3G"},"engine":{"fock":fock,"cholesky_threshold":0.01,"stability":{"mode":"off"}},"task":{"prop":"resource","precision":0.001,"encoding":{"thc":{"rank":3,"objective":"integrals"}}}});
    if active {
        v["task"]["active_space"] = json!({"selection":"window","electrons":2,"orbitals":2});
    }
    JobSpec::from_json(&v.to_string()).unwrap()
}

fn check(result: &CalcResult) -> &qemicore_common::schema::result::EncodingInfo {
    assert_ne!(result.status, Status::Fail, "{:?}", result.error);
    let e = &result.resource.as_ref().unwrap().encodings[2];
    let f = e.thc_fit.as_ref().unwrap();
    assert_eq!(f.method, "native-full-integral-variable-projection/1");
    assert_eq!(f.settings.objective, Some(ThcObjective::Integrals));
    assert!(f.factor_relative_residual.unwrap().is_finite());
    assert_eq!(f.accepted_steps + 1, f.loss_history.len());
    assert!((f.loss_history.last().unwrap() - 0.5 * f.relative_residual.powi(2)).abs() < 1e-12);
    assert!(
        e.budget
            .as_ref()
            .unwrap()
            .terms
            .contains(&f.replacement_error)
    );
    assert_eq!(
        e.budget
            .as_ref()
            .unwrap()
            .terms
            .last()
            .unwrap()
            .magnitude()
            .to_bits(),
        e.thc_coefficient_precision
            .as_ref()
            .unwrap()
            .bound
            .to_bits()
    );
    e
}

#[test]
fn explicit_objective_defaults_preserve_identity_and_integrals_get_a_distinct_plan() {
    let mut s = request("direct", false);
    let integral = canonical_spec(&s).unwrap();
    s.task
        .encoding
        .as_mut()
        .unwrap()
        .thc
        .as_mut()
        .unwrap()
        .objective = None;
    let old = canonical_spec(&s).unwrap();
    s.task
        .encoding
        .as_mut()
        .unwrap()
        .thc
        .as_mut()
        .unwrap()
        .objective = Some(ThcObjective::Factors);
    assert_eq!(old, canonical_spec(&s).unwrap());
    assert!(
        old.task
            .encoding
            .as_ref()
            .unwrap()
            .thc
            .as_ref()
            .unwrap()
            .objective
            .is_none()
    );
    assert_ne!(
        CacheKey::of(&old).unwrap(),
        CacheKey::of(&integral).unwrap()
    );
    assert_eq!(integral, canonical_spec(&integral).unwrap());
    let old_plan = qemicore_workflow::plan::plan(&old, u64::MAX).unwrap();
    let plan = qemicore_workflow::plan::plan(&integral, u64::MAX).unwrap();
    assert!(plan.memory.required_bytes > old_plan.memory.required_bytes);
    assert!(
        serde_json::to_value(plan.cost)
            .unwrap()
            .to_string()
            .contains("full-integral THC")
    );
    assert!(
        !qemicore_workflow::plan::plan(&integral, plan.memory.required_bytes - 1)
            .unwrap()
            .memory
            .fits
    );
    let mut v = serde_json::to_value(s).unwrap();
    v["task"]["encoding"]["thc"]["objective"] = json!("typo");
    assert!(JobSpec::from_json(&v.to_string()).is_err());
}

#[test]
fn full_active_dense_direct_fitted_jobs_preserve_classical_and_other_encodings() {
    for fock in ["dense", "direct", "df"] {
        for active in [false, true] {
            let ctx = Ctx::new();
            let mut s = request(fock, active);
            let result = execute(&ctx, &s).unwrap();
            let e = check(&result);
            assert!(e.thc_fit.as_ref().unwrap().relative_residual < 1e-8);
            s.task
                .encoding
                .as_mut()
                .unwrap()
                .thc
                .as_mut()
                .unwrap()
                .objective = None;
            let old = execute(&ctx, &s).unwrap();
            assert_ne!(old.status, Status::Fail, "{:?}", old.error);
            assert_eq!(result.energy, old.energy);
            assert_eq!(result.unc, old.unc);
            assert_eq!(
                &result.resource.as_ref().unwrap().encodings[..2],
                &old.resource.as_ref().unwrap().encodings[..2]
            );
            assert_eq!(
                result.resource.as_ref().unwrap().budget,
                old.resource.as_ref().unwrap().budget
            );
            let rendered = qemicore_common::report::markdown::render(&result).unwrap();
            assert!(rendered.contains("Relative integral residual"));
            assert!(rendered.contains("separate relative factor residual"));
            let decoded = CalcResult::from_json(&result.to_json().unwrap()).unwrap();
            assert_eq!(decoded.resource, result.resource);
            assert_eq!(ctx.memory().used(), 0);
        }
    }
}

#[test]
fn compact_stopped_fit_reports_both_residuals_without_claiming_success() {
    let mut s = request("direct", true);
    s.task.active_space = None;
    let controls = s.task.encoding.as_mut().unwrap().thc.as_mut().unwrap();
    controls.rank = 7;
    controls.max_iterations = Some(0);
    let result = execute(&Ctx::new(), &s).unwrap();
    let e = check(&result);
    let f = e.thc_fit.as_ref().unwrap();
    assert_eq!(f.stop, "iteration_limit");
    assert!((f.factor_relative_residual.unwrap() - f.relative_residual).abs() > 1e-4);
    assert!(
        result.warnings.iter().any(
            |w| w.code == "THC_RESIDUAL_NOT_REACHED" && w.message.contains("integral residual")
        )
    );
    s.task
        .encoding
        .as_mut()
        .unwrap()
        .thc
        .as_mut()
        .unwrap()
        .objective = None;
    let old = execute(&Ctx::new(), &s).unwrap();
    assert_ne!(old.status, Status::Fail);
    let old_fit = old.resource.as_ref().unwrap().encodings[2]
        .thc_fit
        .as_ref()
        .unwrap();
    assert_eq!(
        old_fit.relative_residual.to_bits(),
        f.factor_relative_residual.unwrap().to_bits()
    );
}

#[test]
fn cache_refuses_wrong_objective_settings_and_missing_factor_diagnostics() {
    let root = std::env::temp_dir().join(format!(
        "qemicore-thc-integral-cache-{}",
        std::process::id()
    ));
    std::fs::create_dir(&root).unwrap();
    let path = root.join("cache.qdb");
    let s = request("direct", false);
    let key = CacheKey::of(&s).unwrap();
    let fresh = execute(&Ctx::new(), &s).unwrap();
    check(&fresh);
    let mut store = SqliteStore::open(&path).unwrap();
    for variant in 0..4 {
        let mut old = serde_json::to_value(&fresh).unwrap();
        let f = &mut old["resource"]["encodings"][2]["thc_fit"];
        match variant {
            0 => f["method"] = json!("native-factor-space-variable-projection/1"),
            1 => f["settings"]["objective"] = json!("factors"),
            2 => {
                f.as_object_mut()
                    .unwrap()
                    .remove("factor_relative_residual");
            }
            _ => f["settings"]["residual_target"] = json!(1e-4),
        }
        store
            .record(
                &key,
                &CalcResult::from_json(&old.to_string()).unwrap(),
                None,
            )
            .unwrap();
        let result = execute_cached(&Ctx::new(), &s, Some(&mut store)).unwrap();
        assert!(!result.run.cached);
        assert_eq!(result.resource, fresh.resource);
        assert!(
            execute_cached(&Ctx::new(), &s, Some(&mut store))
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
fn optimization_and_reports_are_bitwise_thread_repeatable() {
    let mut s = request("dense", true);
    s.task.active_space = None;
    let controls = s.task.encoding.as_mut().unwrap().thc.as_mut().unwrap();
    controls.rank = 7;
    controls.max_iterations = Some(3);
    let run = |threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let result = execute(&Ctx::new(), &s).unwrap();
                let e = check(&result);
                assert!(e.thc_fit.as_ref().unwrap().accepted_steps > 0);
                serde_json::to_value(result.resource).unwrap()
            })
    };
    let first: Value = run(1);
    assert_eq!(first, run(2));
    assert_eq!(first, run(8));
}
