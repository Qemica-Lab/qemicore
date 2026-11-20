//! Opt-in barrier scenarios over final encoding counts, with recomputed cache guards.
use qemicore_common::{
    ctx::Ctx,
    schema::{
        job::JobSpec,
        parallel_factory::Estimate,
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
    let mut v = json!({"mol":{"geom":if active {"O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587"} else {"H 0 0 0\nH 0 0 0.74"}},
        "method":{"method":"RHF","basis":"STO-3G"},"engine":{"fock":fock,"cholesky_threshold":0.01,"stability":{"mode":"off"}},
        "task":{"prop":"resource","precision":0.001,"encoding":{"parallel_factory":{"factories":3}}}});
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

fn check_native(result: &CalcResult) {
    for row in &result.resource.as_ref().unwrap().encodings {
        let info = row.parallel_factory.as_ref().unwrap();
        let c = info.controls;
        let native = qemicore_resource::factory::estimate_parallel(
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
            serde_json::to_vec(&info.estimate).unwrap(),
            serde_json::to_vec(&native).unwrap()
        );
        if let Estimate::Estimated { resources, .. } = &info.estimate {
            assert_eq!(resources.t_states, 4 * row.toffolis);
        }
    }
}

#[test]
fn canonical_defaults_opt_in_identity_and_domain_refusals() {
    let v = request("direct", false);
    let canonical = canonical_spec(&spec(&v)).unwrap();
    assert_eq!(canonical_spec(&canonical).unwrap(), canonical);
    let key = CacheKey::of(&canonical).unwrap();
    for (name, value) in [
        ("factories", json!(2)),
        ("injection_error", json!(0.002)),
        ("target_failure", json!(0.02)),
        ("max_levels", json!(4)),
        ("max_distance", json!(253)),
        ("toffoli_steps", json!(2)),
        ("error_rate", json!(0.002)),
        ("cycle_seconds", json!(0.000_002)),
        ("threshold", json!(0.02)),
        ("prefactor", json!(0.2)),
    ] {
        let mut changed = v.clone();
        changed["task"]["encoding"]["parallel_factory"][name] = value;
        assert_ne!(CacheKey::of(&spec(&changed)).unwrap(), key, "{name}");
    }
    let mut none = v.clone();
    none["task"]["encoding"] = json!({});
    let absent = canonical_spec(&spec(&none)).unwrap();
    none["task"]["encoding"]["parallel_factory"] = Value::Null;
    assert_eq!(canonical_spec(&spec(&none)).unwrap(), absent);
    assert_ne!(CacheKey::of(&absent).unwrap(), key);
    for (name, value) in [
        ("factories", json!(0)),
        ("factories", json!(5)),
        ("injection_error", json!(0.6)),
        ("target_failure", json!(0.0)),
        ("max_levels", json!(9)),
        ("max_distance", json!(4)),
        ("toffoli_steps", json!(0)),
        ("error_rate", json!(-0.1)),
        ("cycle_seconds", json!(0.0)),
        ("threshold", json!(0.0)),
        ("prefactor", json!(1.1)),
        ("unknown", json!(1)),
    ] {
        let mut bad = v.clone();
        bad["task"]["encoding"]["parallel_factory"][name] = value;
        assert!(
            JobSpec::from_json(&bad.to_string())
                .and_then(|s| canonical_spec(&s))
                .is_err(),
            "{name}"
        );
    }
    for prop in ["energy", "gradient"] {
        let mut bad = v.clone();
        bad["task"]["prop"] = json!(prop);
        assert!(canonical_spec(&spec(&bad)).is_err());
    }
    let mut bad = v;
    bad["engine"]
        .as_object_mut()
        .unwrap()
        .remove("cholesky_threshold");
    assert!(canonical_spec(&spec(&bad)).is_err());
}

#[test]
fn full_active_dense_direct_fitted_jobs_preserve_legacy_results() {
    for fock in ["dense", "direct", "df"] {
        for active in [false, true] {
            let mut v = request(fock, active);
            let result = run(&v);
            check_native(&result);
            assert_eq!(
                result.run.id,
                qemicore_workflow::plan(&spec(&v), 1 << 28).unwrap().run_id
            );
            v["task"]["encoding"]
                .as_object_mut()
                .unwrap()
                .remove("parallel_factory");
            let baseline = run(&v);
            assert_eq!(result.energy, baseline.energy);
            assert_eq!(result.unc, baseline.unc);
            let mut stripped = result.resource.clone().unwrap();
            for row in &mut stripped.encodings {
                row.parallel_factory = None;
            }
            assert_eq!(Some(stripped), baseline.resource);
            let report = qemicore_common::report::markdown::render(&result).unwrap();
            assert!(report.contains("parallel magic-state factory scenario"));
            assert!(report.contains("not runtime deadlines or confidence intervals"));
            let back = CalcResult::from_json(&result.to_json().unwrap()).unwrap();
            assert_eq!(back.resource, result.resource);
        }
    }
}

#[test]
fn selected_sf_df_and_thc_rows_receive_their_own_parallel_costs() {
    let mut v = request("direct", false);
    v["task"]["encoding"]["sf_allocation"] = json!({"algorithm_target_ha":100.0,"max_bits":6});
    v["task"]["encoding"]["df_allocation"] = json!({"algorithm_target_ha":100.0,
        "thresholds_ha":[0.0,0.01,1_000_000.0],"min_bits":2,"max_bits":6,
        "min_rotation_bits":3,"max_rotation_bits":5});
    v["task"]["encoding"]["thc"] =
        json!({"rank":3,"objective":"integrals","replacement_target_ha":1e-8});
    let result = run(&v);
    let r = result.resource.as_ref().unwrap();
    assert_eq!(r.encodings.len(), 3);
    assert!(
        r.encodings[0]
            .allocation
            .as_ref()
            .unwrap()
            .selected
            .is_some()
    );
    assert!(r.df_allocation.as_ref().unwrap().selected.is_some());
    assert!(
        r.encodings[2]
            .thc_fit
            .as_ref()
            .unwrap()
            .rank_search
            .as_ref()
            .unwrap()
            .met
    );
    check_native(&result);
    check_selected_cache(&spec(&v), &result);
    v["task"]["encoding"]
        .as_object_mut()
        .unwrap()
        .remove("parallel_factory");
    let baseline = run(&v);
    let mut stripped = result.resource.unwrap();
    for row in &mut stripped.encodings {
        row.parallel_factory = None;
    }
    assert_eq!(Some(stripped), baseline.resource);
}

fn check_selected_cache(request: &JobSpec, result: &CalcResult) {
    let root = std::env::temp_dir().join(format!(
        "qemicore-parallel-selected-cache-{}",
        std::process::id()
    ));
    std::fs::create_dir(&root).unwrap();
    let path = root.join("cache.qdb");
    let mut store = SqliteStore::open(&path).unwrap();
    store
        .record(&CacheKey::of(request).unwrap(), result, None)
        .unwrap();
    let hit = execute_cached(&Ctx::new(), request, Some(&mut store)).unwrap();
    assert!(hit.run.cached);
    assert_eq!(
        serde_json::to_vec(&hit.resource).unwrap(),
        serde_json::to_vec(&result.resource).unwrap()
    );
    drop(store);
    std::fs::remove_file(path).unwrap();
    std::fs::remove_dir(root).unwrap();
}

#[test]
fn cache_recomputes_controls_bounds_profiles_and_model_including_missing_metadata() {
    let root = std::env::temp_dir().join(format!(
        "qemicore-parallel-factory-cache-{}",
        std::process::id()
    ));
    std::fs::create_dir(&root).unwrap();
    let path = root.join("cache.qdb");
    let mut store = SqliteStore::open(&path).unwrap();
    let v = request("dense", false);
    let request = spec(&v);
    let first = execute_cached(&Ctx::new(), &request, Some(&mut store)).unwrap();
    let hit = execute_cached(&Ctx::new(), &request, Some(&mut store)).unwrap();
    assert!(hit.run.cached);
    assert_eq!(first.resource, hit.resource);
    let metadata = "/resource/encodings/0/parallel_factory";
    for (field, value) in [
        ("", Value::Null),
        ("/controls/factories", json!(4)),
        ("/controls/cycle_seconds", json!(0.1)),
        ("/estimate/model", json!("obsolete model")),
        ("/estimate/resources/t_states", json!(0)),
        ("/estimate/resources/distance", json!(3)),
        ("/estimate/resources/total_qubits", json!(1)),
        ("/estimate/resources/expected_seconds/lower", json!(-0.0)),
        ("/estimate/resources/expected_seconds/upper", json!(1.0)),
        ("/estimate/resources/expected_code_cycles/upper", json!(0.0)),
        (
            "/estimate/resources/level_profiles/0/variance_steps_per_output",
            json!(0.0),
        ),
        (
            "/estimate/resources/level_profiles/0/protocol/acceptance",
            json!(0.5),
        ),
        ("/estimate/resources/level_profiles", json!([])),
        (
            "/estimate/resources/total_failure_upper_estimate",
            json!(0.0),
        ),
    ] {
        let mut tampered = serde_json::to_value(&first).unwrap();
        *tampered.pointer_mut(&format!("{metadata}{field}")).unwrap() = value;
        assert_refresh(&mut store, &request, &first, &tampered, field);
    }
    for (field, value) in [
        ("/resource", Value::Null),
        ("/resource/encodings", json!([])),
    ] {
        let mut tampered = serde_json::to_value(&first).unwrap();
        *tampered.pointer_mut(field).unwrap() = value;
        assert_refresh(&mut store, &request, &first, &tampered, field);
    }
    drop(store);
    std::fs::remove_file(path).unwrap();
    std::fs::remove_dir(root).unwrap();
}

fn assert_refresh(
    store: &mut SqliteStore,
    request: &JobSpec,
    expected: &CalcResult,
    tampered: &Value,
    field: &str,
) {
    let stale = CalcResult::from_json(&tampered.to_string()).unwrap();
    store
        .record(&CacheKey::of(request).unwrap(), &stale, None)
        .unwrap();
    let fresh = execute_cached(&Ctx::new(), request, Some(store)).unwrap();
    assert!(!fresh.run.cached, "{field}");
    assert_eq!(fresh.resource, expected.resource, "{field}");
}

#[test]
fn unavailable_models_preserve_scientific_results_and_round_trip_without_counts() {
    let mut v = request("direct", false);
    let normal = run(&v);
    v["task"]["encoding"]["parallel_factory"]["error_rate"] = json!(0.01);
    let result = run(&v);
    assert_eq!(result.energy, normal.energy);
    assert_eq!(result.unc, normal.unc);
    check_native(&result);
    for row in &result.resource.as_ref().unwrap().encodings {
        assert!(matches!(
            &row.parallel_factory.as_ref().unwrap().estimate,
            Estimate::Unavailable { .. }
        ));
    }
    assert!(
        qemicore_common::report::markdown::render(&result)
            .unwrap()
            .contains("Parallel factory scenario unavailable")
    );
    assert_eq!(
        CalcResult::from_json(&result.to_json().unwrap())
            .unwrap()
            .resource,
        result.resource
    );
    let cap = qemicore_workflow::capabilities_document().unwrap();
    assert_eq!(
        cap["resource_encoding"]["parallel_magic_state_factory"]["routing_included"],
        false
    );
}

#[test]
fn custom_noise_timing_and_search_controls_reach_the_native_model() {
    let mut v = request("direct", false);
    let controls = json!({"factories":2,"injection_error":0.01,"target_failure":0.1,
        "max_levels":2,"max_distance":55,"toffoli_steps":3,"error_rate":0.0,
        "cycle_seconds":0.000_002,"threshold":0.02,"prefactor":0.2});
    v["task"]["encoding"]["parallel_factory"] = controls.clone();
    let result = run(&v);
    check_native(&result);
    for row in &result.resource.as_ref().unwrap().encodings {
        let info = row.parallel_factory.as_ref().unwrap();
        assert_eq!(serde_json::to_value(info.controls).unwrap(), controls);
        let Estimate::Estimated { resources, .. } = &info.estimate else {
            panic!("noiseless hardware must support this bounded fixture");
        };
        assert_eq!(resources.distance, 3);
        assert_eq!(resources.factories, 2);
        assert_eq!(
            resources.logical_failure_upper_estimate.to_bits(),
            0_f64.to_bits()
        );
    }
}
