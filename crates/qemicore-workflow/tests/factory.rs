//! Factory scenarios through the normal native molecular workflow and cache.
use qemicore_common::{
    ctx::Ctx,
    schema::{
        job::JobSpec,
        result::{CalcResult, FactoryInfo, Status},
    },
};
use qemicore_workflow::{
    execute,
    store::{CacheKey, ResultStore, SqliteStore, execute_cached},
};
use serde_json::json;

fn job(fock: &str, active: bool) -> JobSpec {
    let mut value = json!({"mol":{"geom":if active {"O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587"} else {"H 0 0 0\nH 0 0 0.74"}},"method":{"method":"RHF","basis":"STO-3G"},"engine":{"fock":fock,"cholesky_threshold":0.01,"stability":{"mode":"off"}},"task":{"prop":"resource","precision":0.001}});
    if active {
        value["task"]["active_space"] = json!({"selection":"window","electrons":2,"orbitals":2});
    }
    JobSpec::from_json(&value.to_string()).unwrap()
}

#[test]
fn dense_direct_fitted_and_active_encodings_get_native_factory_scenarios() {
    for fock in ["dense", "direct", "df"] {
        for active in [false, true] {
            let ctx = Ctx::new();
            let spec = job(fock, active);
            let result = execute(&ctx, &spec).unwrap();
            assert_ne!(result.status, Status::Fail, "{:?}", result.error);
            assert_eq!(
                result.run.id,
                qemicore_workflow::plan(&spec, 1 << 28).unwrap().run_id
            );
            let encodings = &result.resource.as_ref().unwrap().encodings;
            assert_eq!(encodings.len(), 2);
            for e in encodings {
                let native = qemicore_resource::factory::estimate(
                    &ctx,
                    qemicore_resource::SurfaceCode::default(),
                    qemicore_resource::Device::default(),
                    e.logical_qubits,
                    e.toffolis,
                    qemicore_resource::factory::Settings::default(),
                )
                .unwrap();
                assert_eq!(e.factory.as_ref().unwrap(), &native);
                let FactoryInfo::Estimated { resources, model } = native else {
                    panic!("small fixture must be feasible");
                };
                assert_eq!(resources.t_states, 4 * e.toffolis);
                assert_eq!(resources.factory_tiles, 11);
                assert!(resources.total_qubits > e.physical_qubits);
                assert!(resources.expected_seconds > e.seconds);
                assert!(model.contains("HEURISTIC"));
                assert!(model.contains("not T-depth"));
                assert!(e.budget.as_ref().unwrap().total().0.is_nan());
            }
            let report = qemicore_common::report::markdown::render(&result).unwrap();
            assert!(report.contains("magic-state factory scenario"));
            assert!(report.contains("not a runtime deadline"));
            assert_eq!(
                CalcResult::from_json(&result.to_json().unwrap())
                    .unwrap()
                    .resource,
                result.resource
            );
            assert_eq!(ctx.memory().used(), 0);
        }
    }
}

#[test]
fn legacy_factory_absence_is_readable_but_not_a_current_cache_answer() {
    let root = std::env::temp_dir().join(format!("qemicore-factory-cache-{}", std::process::id()));
    std::fs::create_dir(&root).unwrap();
    let path = root.join("store.qdb");
    let spec = job("dense", false);
    let result = execute(&Ctx::new(), &spec).unwrap();
    let mut legacy = serde_json::to_value(&result).unwrap();
    for e in legacy["resource"]["encodings"].as_array_mut().unwrap() {
        e.as_object_mut().unwrap().remove("factory");
    }
    let legacy = CalcResult::from_json(&legacy.to_string()).unwrap();
    let mut store = SqliteStore::open(&path).unwrap();
    store
        .record(&CacheKey::of(&spec).unwrap(), &legacy, None)
        .unwrap();
    let fresh = execute_cached(&Ctx::new(), &spec, Some(&mut store)).unwrap();
    assert!(!fresh.run.cached);
    assert!(
        fresh.resource.as_ref().unwrap().encodings[0]
            .factory
            .is_some()
    );
    let hit = execute_cached(&Ctx::new(), &spec, Some(&mut store)).unwrap();
    assert!(hit.run.cached);
    assert_eq!(hit.resource, fresh.resource);
    assert_eq!(hit.energy, result.energy);
    assert_eq!(hit.unc, result.unc);
    drop(store);
    std::fs::remove_file(path).unwrap();
    std::fs::remove_dir(root).unwrap();
}

#[test]
fn unavailable_factory_report_has_no_numeric_machine_and_capabilities_are_honest() {
    let mut result = execute(&Ctx::new(), &job("dense", false)).unwrap();
    result.resource.as_mut().unwrap().encodings[0].factory = Some(FactoryInfo::Unavailable {
        reason: "bounded search exhausted".into(),
        model: "test model, not a machine".into(),
    });
    let report = qemicore_common::report::markdown::render(&result).unwrap();
    assert!(report.contains("Factory scenario unavailable: bounded search exhausted"));
    let back = CalcResult::from_json(&result.to_json().unwrap()).unwrap();
    assert_eq!(back.resource, result.resource);
    let cap = qemicore_workflow::capabilities_document().unwrap();
    assert_eq!(
        cap["resource_encoding"]["magic_state_factory"]["hardware_accuracy_certified"],
        false
    );
    assert_eq!(
        cap["resource_encoding"]["magic_state_factory"]["routing_included"],
        false
    );
}
