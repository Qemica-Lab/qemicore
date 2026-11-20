//! `resource.qec_scheme` and `resource.factory_model` on a tiny H2 resource
//! job, through `qemicore_workflow::execute`, `plan` and the result store.

#![allow(
    clippy::float_cmp,
    reason = "the table's figures pass through unchanged and are compared to the bit"
)]

use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_common::schema::costing::QecSchemeName;
use qemicore_common::schema::job::JobSpec;
use qemicore_common::schema::result::{CalcResult, FactoryInfo, Status};
use qemicore_resource::factory::cultivation;
use qemicore_workflow::store::{CacheKey, SqliteStore, execute_cached};
use qemicore_workflow::{execute, plan};
use serde_json::{Value, json};

fn job(resource: Option<Value>) -> JobSpec {
    let mut value = json!({"mol": {"geom": "H 0 0 0\nH 0 0 0.74"},
        "method": {"method": "RHF", "basis": "STO-3G"},
        "engine": {"fock": "dense", "cholesky_threshold": 0.01, "stability": {"mode": "off"}},
        "task": {"prop": "resource", "precision": 0.001}});
    if let Some(resource) = resource {
        value["resource"] = resource;
    }
    JobSpec::from_json(&value.to_string()).unwrap()
}

/// The result with its one run-varying number cleared.
fn document(result: &CalcResult) -> Value {
    let mut value = serde_json::to_value(result).unwrap();
    value["run"]["wall_seconds"] = json!(0.0);
    value
}

#[test]
fn the_default_spelled_out_is_the_job_without_the_block() {
    let ctx = Ctx::new();
    let plain = execute(&ctx, &job(None)).unwrap();
    assert_eq!(plain.status, Status::Ok, "{:?}", plain.error);
    let spelled = execute(
        &ctx,
        &job(Some(
            json!({"qec_scheme": "surface_code", "factory_model": "fifteen_to_one"}),
        )),
    )
    .unwrap();
    assert_eq!(document(&spelled), document(&plain));
    let planned = plan(&job(Some(json!({"qec_scheme": "surface_code"}))), 1 << 28).unwrap();
    assert_eq!(planned.run_id, plain.run.id);
    assert!(planned.spec.resource.is_none());
    for e in &plain.resource.as_ref().unwrap().encodings {
        assert!(matches!(e.factory, Some(FactoryInfo::Estimated { .. })));
    }
}

#[test]
fn a_memory_only_code_is_refused_for_a_full_estimate() {
    for name in QecSchemeName::ALL {
        if name == QecSchemeName::SurfaceCode {
            continue;
        }
        let spec = job(Some(json!({"qec_scheme": name.as_str()})));
        for refusal in [
            execute(&Ctx::new(), &spec).unwrap_err(),
            plan(&spec, 1 << 28).unwrap_err(),
        ] {
            let QError::Unsupported { what, hint } = refusal else {
                panic!("{name:?}: {refusal:?}");
            };
            assert!(
                what.contains(&format!("resource.qec_scheme = \"{}\"", name.as_str())),
                "{what}"
            );
            assert!(what.contains("bivariate-bicycle"), "{what}");
            let hint = hint.unwrap();
            assert!(hint.contains("Drop resource.qec_scheme"), "{hint}");
            assert!(hint.contains("logical operations"), "{hint}");
        }
    }
    // The gross code, by its name.
    let gross = job(Some(json!({"qec_scheme": "bb_144_12_12"})));
    let error = execute(&Ctx::new(), &gross).unwrap_err();
    assert!(error.to_string().contains("[[144,12,12]]"), "{error}");
    // The remediation drops the member.
    let ways = qemicore_workflow::remediation::for_error(&error, &gross);
    assert!(
        ways.iter().any(|r| serde_json::to_string(r)
            .unwrap()
            .contains("/resource/qec_scheme")),
        "{ways:?}"
    );
}

#[test]
fn cultivation_replaces_every_factory_scenario_with_the_table_figures() {
    let ctx = Ctx::new();
    let plain = execute(&ctx, &job(None)).unwrap();
    let spec = job(Some(json!({"factory_model": "cultivation"})));
    let result = execute(&ctx, &spec).unwrap();
    assert_eq!(result.status, Status::Ok, "{:?}", result.error);
    assert_ne!(result.run.id, plain.run.id);
    let planned = plan(&spec, 1 << 28).unwrap();
    assert_eq!(planned.run_id, result.run.id);
    assert!(planned.spec.resource.is_some());
    let (rows, before) = (
        &result.resource.as_ref().unwrap().encodings,
        &plain.resource.as_ref().unwrap().encodings,
    );
    assert_eq!(rows.len(), before.len());
    for (row, old) in rows.iter().zip(before) {
        // Everything but the factory is the default job's, bit for bit.
        let (mut a, mut b) = (
            serde_json::to_value(row).unwrap(),
            serde_json::to_value(old).unwrap(),
        );
        a["factory"] = Value::Null;
        b["factory"] = Value::Null;
        assert_eq!(a, b);
        let native = cultivation::estimate(
            &ctx,
            qemicore_resource::Device::default(),
            4 * row.toffolis,
            cultivation::Settings::default(),
        )
        .unwrap();
        let cultivation::Estimate::Estimated { resources, .. } = native else {
            panic!("the default device's noise is a printed row");
        };
        let Some(FactoryInfo::Cultivated {
            resources: r,
            model,
        }) = &row.factory
        else {
            panic!("{:?}", row.factory);
        };
        assert_eq!(r.t_states, 4 * row.toffolis);
        assert_eq!(r.noise, resources.row.noise);
        assert_eq!(r.fault_distance, resources.row.fault_distance);
        assert_eq!(r.final_distance, cultivation::FINAL_DISTANCE);
        assert_eq!(r.t_state_error, resources.t_state_error);
        assert_eq!(r.discard_rate, resources.discard_rate);
        assert_eq!(r.attempts_per_state, resources.attempts_per_state);
        assert_eq!(r.expected_attempts, resources.expected_attempts);
        assert_eq!(r.magic_state_failure, resources.magic_state_failure);
        assert!(model.contains(cultivation::METHOD));
        assert!(model.contains("No physical qubits or time"));
    }
    let report = qemicore_common::report::markdown::render(&result).unwrap();
    assert!(report.contains("Magic-state cultivation"));
    assert_eq!(
        CalcResult::from_json(&result.to_json().unwrap())
            .unwrap()
            .resource,
        result.resource
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn a_cultivation_result_is_served_from_the_store() {
    let root = std::env::temp_dir().join(format!("qemicore-costing-cache-{}", std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    let path = root.join("store.qdb");
    let spec = job(Some(json!({"factory_model": "cultivation"})));
    let mut store = SqliteStore::open(&path).unwrap();
    let first = execute_cached(&Ctx::new(), &spec, Some(&mut store)).unwrap();
    assert!(!first.run.cached);
    let second = execute_cached(&Ctx::new(), &spec, Some(&mut store)).unwrap();
    assert!(second.run.cached, "a current cultivation answer is reused");
    assert_eq!(second.resource, first.resource);
    let _ = CacheKey::of(&spec).unwrap();
    drop(store);
    std::fs::remove_dir_all(&root).unwrap();
}

#[test]
fn the_block_is_refused_where_it_is_not_wired() {
    // On a job that is not a resource estimate.
    let mut energy = job(Some(json!({"factory_model": "cultivation"})));
    energy.task.prop = "energy".into();
    let QError::InvalidInput { field, .. } = execute(&Ctx::new(), &energy).unwrap_err() else {
        panic!("not an InvalidInput");
    };
    assert_eq!(field, "resource");
    // Beside a 15-to-1-only control.
    let mut value =
        serde_json::to_value(job(Some(json!({"factory_model": "cultivation"})))).unwrap();
    value["task"]["encoding"] = json!({"parallel_factory": {"factories": 2}});
    let spec = JobSpec::from_json(&value.to_string()).unwrap();
    let QError::Unsupported { what, .. } = execute(&Ctx::new(), &spec).unwrap_err() else {
        panic!("not Unsupported");
    };
    assert_eq!(
        what,
        "task.encoding.parallel_factory with resource.factory_model = \"cultivation\""
    );
    // An unknown member or name is a parse error, not a silent default.
    for bad in [
        json!({"qec_scheme": "color_code"}),
        json!({"code": "surface_code"}),
    ] {
        let mut value = serde_json::to_value(job(None)).unwrap();
        value["resource"] = bad;
        assert!(JobSpec::from_json(&value.to_string()).is_err());
    }
}

/// `resource.layout` lays every encoding row out by lattice surgery: the
/// library's `Layout::estimate` on the row's logical qubits and four `T`
/// gates per Toffoli, beside rows that are the plain job's to the bit; the
/// defaults written back, so spelling them is the same run id.
#[test]
fn a_layout_lays_every_encoding_row_out() {
    use qemicore_resource::qec::surgery::{DataBlock, DistillationBlock, Layout};
    let ctx = Ctx::new();
    let plain = execute(&ctx, &job(None)).unwrap();
    let spec = job(Some(json!({"layout": {"block": "fast", "factories": 2}})));
    let result = execute(&ctx, &spec).unwrap();
    assert_eq!(result.status, Status::Ok, "{:?}", result.error);
    assert_ne!(result.run.id, plain.run.id);
    let spelled = job(Some(json!({"layout": {"block": "fast", "factories": 2,
        "storage_per_factory": 0, "extra_tiles": 0}})));
    assert_eq!(plan(&spelled, 1 << 28).unwrap().run_id, result.run.id);
    let resource = result.resource.as_ref().unwrap();
    let before = plain.resource.as_ref().unwrap();
    assert_eq!(resource.encodings, before.encodings);
    let layout = resource.layout.as_ref().expect("the layout block");
    assert_eq!(
        (layout.block.as_str(), layout.factories, layout.rows.len()),
        ("fast", 2, before.encodings.len())
    );
    let acceptance = qemicore_resource::factory::fifteen_to_one(&ctx, 1e-3)
        .unwrap()
        .acceptance;
    assert_eq!(layout.acceptance, acceptance);
    for (row, encoding) in layout.rows.iter().zip(&before.encodings) {
        #[allow(clippy::cast_precision_loss, reason = "a small count")]
        let t_count = 4.0 * encoding.toffolis as f64;
        let native = Layout {
            block: DataBlock::Fast,
            qubits: encoding.logical_qubits,
            distillation: DistillationBlock::fifteen_to_one(acceptance),
            factories: 2,
            storage_per_factory: 0,
            extra_tiles: 0,
        }
        .estimate(
            &qemicore_resource::SurfaceCode::default(),
            qemicore_resource::Device::default(),
            t_count,
            0.01,
        )
        .unwrap();
        assert_eq!(row.encoding, encoding.encoding);
        assert_eq!(row.t_count, t_count);
        assert_eq!(
            (row.data_tiles, row.tiles, row.code_distance),
            (native.data_tiles, native.tiles, native.physical.distance)
        );
        assert_eq!(row.physical_qubits, native.physical.data_qubits);
        assert_eq!(row.seconds, native.physical.seconds);
        // Every tile is charged: more than the row's data-only footprint.
        assert!(row.physical_qubits > encoding.physical_qubits);
        assert!(row.model.contains("Litinski"), "{}", row.model);
    }
    assert!(
        qemicore_common::report::markdown::render(&result)
            .unwrap()
            .contains("Lattice-surgery layout"),
        "the report shows the layout"
    );
}

#[test]
fn a_layout_is_refused_where_it_cannot_be_laid_out() {
    let refused = |resource: Value, engine: Option<Value>| {
        let mut value = serde_json::to_value(job(Some(resource))).unwrap();
        if let Some(engine) = engine {
            value["engine"] = engine;
        }
        let spec = JobSpec::from_json(&value.to_string()).unwrap();
        let ran = execute(&Ctx::new(), &spec).unwrap_err();
        assert_eq!(
            ran.to_string(),
            plan(&spec, 1 << 28).unwrap_err().to_string()
        );
        ran
    };
    let error = refused(
        json!({"layout": {"block": "compact"}, "factory_model": "cultivation"}),
        None,
    );
    assert!(error.to_string().contains("cultivation"), "{error}");
    let error = refused(
        json!({"layout": {"block": "compact", "factories": 0}}),
        None,
    );
    assert!(
        matches!(&error, QError::InvalidInput { field, .. } if field == "resource.layout.factories"),
        "{error}"
    );
    let error = refused(
        json!({"layout": {"block": "intermediate"}}),
        Some(json!({"fock": "dense"})),
    );
    assert!(error.to_string().contains("cholesky_threshold"), "{error}");
    // An unknown block is a parse error.
    let mut value = serde_json::to_value(job(None)).unwrap();
    value["resource"] = json!({"layout": {"block": "huge"}});
    assert!(JobSpec::from_json(&value.to_string()).is_err());
}
