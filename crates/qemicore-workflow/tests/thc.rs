//! Opt-in THC resource jobs, identity, diagnostics and cache compatibility.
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

fn request(fock: &str, active: bool) -> Value {
    let mut value = json!({"mol":{"geom":if active {"O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587"} else {"H 0 0 0\nH 0 0 0.74"}},"method":{"method":"RHF","basis":"STO-3G"},"engine":{"fock":fock,"cholesky_threshold":0.01,"stability":{"mode":"off"}},"task":{"prop":"resource","precision":0.001,"encoding":{"thc":{"rank":3}}}});
    if active {
        value["task"]["active_space"] = json!({"selection":"window","electrons":2,"orbitals":2});
    }
    value
}

fn spec(value: &Value) -> JobSpec {
    JobSpec::from_json(&value.to_string()).unwrap()
}

#[test]
fn canonical_controls_are_explicit_identity_bearing_and_opt_in() {
    let request = request("dense", false);
    let sparse = spec(&request);
    let canonical = canonical_spec(&sparse).unwrap();
    assert_eq!(canonical, canonical_spec(&canonical).unwrap());
    assert_eq!(
        CacheKey::of(&sparse).unwrap(),
        CacheKey::of(&canonical).unwrap()
    );
    let controls = canonical.task.encoding.as_ref().unwrap().thc.unwrap();
    assert_eq!(controls.max_iterations, Some(500));
    assert_eq!(controls.residual_target, Some(1e-8));
    assert_eq!(controls.gradient_tolerance, Some(1e-8));
    assert_eq!(controls.metric_cutoff, Some(1e-10));
    for (field, value) in [
        ("rank", json!(2)),
        ("max_iterations", json!(0)),
        ("residual_target", json!(1e-6)),
        ("gradient_tolerance", json!(1e-6)),
        ("metric_cutoff", json!(1e-8)),
    ] {
        let mut changed = request.clone();
        changed["task"]["encoding"]["thc"][field] = value;
        assert_ne!(
            CacheKey::of(&sparse).unwrap(),
            CacheKey::of(&spec(&changed)).unwrap(),
            "{field}"
        );
    }
    let mut legacy = request;
    legacy["task"].as_object_mut().unwrap().remove("encoding");
    let old = canonical_spec(&spec(&legacy)).unwrap();
    assert!(old.task.encoding.as_ref().unwrap().thc.is_none());
    assert!(
        !serde_json::to_value(&old).unwrap()["task"]["encoding"]
            .as_object()
            .unwrap()
            .contains_key("thc")
    );
}

#[test]
fn full_and_active_native_backends_preserve_old_results_and_add_thc() {
    for fock in ["dense", "direct", "df"] {
        for active in [false, true] {
            let mut value = request(fock, active);
            let ctx = Ctx::new();
            let result = execute(&ctx, &spec(&value)).unwrap();
            assert_ne!(
                result.status,
                Status::Fail,
                "{fock}/{active}: {:?}",
                result.error
            );
            value["task"].as_object_mut().unwrap().remove("encoding");
            let old = execute(&ctx, &spec(&value)).unwrap();
            assert_eq!(result.energy, old.energy);
            assert_eq!(result.unc, old.unc);
            let resource = result.resource.as_ref().unwrap();
            let old_resource = old.resource.as_ref().unwrap();
            assert_eq!(resource.budget, old_resource.budget);
            assert_eq!(resource.encodings.len(), 3);
            assert_eq!(&resource.encodings[..2], old_resource.encodings.as_slice());
            let thc = &resource.encodings[2];
            assert_eq!(thc.encoding, "tensor-hypercontraction");
            let fit = thc.thc_fit.as_ref().unwrap();
            assert_eq!(fit.stop, "residual_target");
            assert_eq!(fit.settings.rank, 3);
            assert_eq!(fit.accepted_steps + 1, fit.loss_history.len());
            assert!(fit.relative_residual <= fit.settings.residual_target.unwrap());
            assert_eq!(
                thc.lambda.to_bits(),
                (thc.lambda_one_body + thc.lambda_two_body).to_bits()
            );
            assert_eq!(thc.toffolis, thc.steps * thc.toffolis_per_step);
            let offset = thc.energy_offset.as_ref().unwrap();
            assert_eq!(offset.amplification.to_bits(), 0.0_f64.to_bits());
            assert_eq!(
                offset.nuclear_repulsion.to_bits(),
                result.energy.nuclear.to_bits()
            );
            assert_eq!(
                offset.core_energy.to_bits(),
                resource
                    .active_space
                    .as_ref()
                    .map_or(0.0, |a| a.core_energy)
                    .to_bits()
            );
            assert_eq!(
                offset.total.to_bits(),
                (offset.one_body_trace
                    + offset.factor_centering
                    + offset.nuclear_repulsion
                    + offset.core_energy)
                    .to_bits()
            );
            assert!(offset.convention.starts_with("nonorthogonal-thc/1:"));
            let base = resource.budget.as_ref().unwrap();
            let budget = thc.budget.as_ref().unwrap();
            assert_eq!(&budget.terms[..base.terms.len()], base.terms.as_slice());
            assert_eq!(budget.terms.len(), base.terms.len() + 2);
            assert_eq!(
                budget.terms.get(base.terms.len()),
                Some(&fit.replacement_error)
            );
            assert_eq!(
                budget.terms.last().unwrap().magnitude().to_bits(),
                thc.thc_coefficient_precision
                    .as_ref()
                    .unwrap()
                    .bound
                    .to_bits()
            );
            assert!(budget.total().0.is_nan());
            assert!(
                budget
                    .omitted
                    .iter()
                    .any(|s| s == qemicore_resource::encoding::thc::precision::OMISSION)
            );
            assert!(thc.factory.is_some());
            let rendered = qemicore_common::report::markdown::render(&result).unwrap();
            assert!(rendered.contains("Native THC fit"));
            assert!(rendered.contains("tensor-hypercontraction energy restoration"));
            let decoded = CalcResult::from_json(&serde_json::to_string(&result).unwrap()).unwrap();
            assert_eq!(decoded.resource, result.resource);
            assert_eq!(ctx.memory().used(), 0);
        }
    }
}

#[test]
fn stopped_fit_is_costed_with_an_explicit_warning() {
    let mut value = request("direct", true);
    value["task"]
        .as_object_mut()
        .unwrap()
        .remove("active_space");
    value["task"]["encoding"]["thc"] = json!({"rank":7,"max_iterations":0});
    let result = execute(&Ctx::new(), &spec(&value)).unwrap();
    assert_ne!(result.status, Status::Fail, "{:?}", result.error);
    let thc = &result.resource.as_ref().unwrap().encodings[2];
    let fit = thc.thc_fit.as_ref().unwrap();
    assert_eq!(fit.stop, "iteration_limit");
    assert_eq!(fit.accepted_steps, 0);
    assert!(fit.relative_residual > fit.settings.residual_target.unwrap());
    assert!(
        result
            .warnings
            .iter()
            .any(|w| w.code == "THC_RESIDUAL_NOT_REACHED")
    );
    assert!(thc.toffolis > 0);
}

#[test]
fn malformed_or_inapplicable_controls_are_refused() {
    for (field, value) in [
        ("rank", json!(0)),
        ("max_iterations", json!(10001)),
        ("residual_target", json!(1)),
        ("residual_target", json!(-0.1)),
        ("gradient_tolerance", json!(0)),
        ("metric_cutoff", json!(1e-15)),
        ("metric_cutoff", json!(0.1)),
    ] {
        let mut request = request("dense", false);
        request["task"]["encoding"]["thc"][field] = value;
        assert!(canonical_spec(&spec(&request)).is_err(), "{field}");
    }
    for rank in [1, 4] {
        let mut value = request("dense", false);
        value["task"]["encoding"]["thc"]["rank"] = json!(rank);
        let result = execute(&Ctx::new(), &spec(&value)).unwrap();
        assert_eq!(result.status, Status::Fail);
        assert_eq!(result.error.unwrap().code(), "INVALID_INPUT");
    }
    let mut value = request("dense", false);
    value["task"]["prop"] = json!("energy");
    assert!(canonical_spec(&spec(&value)).is_err());
    let mut value = request("dense", false);
    value["engine"]
        .as_object_mut()
        .unwrap()
        .remove("cholesky_threshold");
    assert!(canonical_spec(&spec(&value)).is_err());
    value["task"]["encoding"]["thc"]["typo"] = json!(true);
    assert!(JobSpec::from_json(&value.to_string()).is_err());
}

#[test]
fn requested_thc_refreshes_missing_and_stale_cache_records() {
    let root = std::env::temp_dir().join(format!("qemicore-thc-cache-{}", std::process::id()));
    std::fs::create_dir(&root).unwrap();
    let path = root.join("store.qdb");
    let request = spec(&request("direct", false));
    let fresh = execute(&Ctx::new(), &request).unwrap();
    assert_ne!(fresh.status, Status::Fail);
    let key = CacheKey::of(&request).unwrap();
    let mut store = SqliteStore::open(&path).unwrap();
    for corruption in 0..3 {
        let mut old = serde_json::to_value(&fresh).unwrap();
        match corruption {
            0 => {
                old["resource"]["encodings"].as_array_mut().unwrap().pop();
            }
            1 => {
                old["resource"]["encodings"][2]
                    .as_object_mut()
                    .unwrap()
                    .remove("thc_fit");
            }
            _ => {
                old["resource"]["encodings"][2]["thc_fit"]["method"] = json!("obsolete");
            }
        }
        let old = CalcResult::from_json(&old.to_string()).unwrap();
        store.record(&key, &old, None).unwrap();
        let refreshed = execute_cached(&Ctx::new(), &request, Some(&mut store)).unwrap();
        assert!(!refreshed.run.cached);
        assert_eq!(refreshed.resource, fresh.resource);
        let hit = execute_cached(&Ctx::new(), &request, Some(&mut store)).unwrap();
        assert!(hit.run.cached);
        assert_eq!(hit.resource, fresh.resource);
    }
    drop(store);
    std::fs::remove_file(path).unwrap();
    std::fs::remove_dir(root).unwrap();
}
