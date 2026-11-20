//! Opt-in native Bader convergence: requests, references, plans, reports and cache.
use qemicore_common::{
    ctx::Ctx,
    schema::{
        bader::{BaderBlock, BaderResult},
        bader_convergence::BaderConvergenceStop,
        job::JobSpec,
        result::{CalcResult, Status},
    },
};
use qemicore_workflow::{
    execute, settings,
    store::{CacheKey, ResultStore, SqliteStore, execute_cached},
};
use serde_json::{Value, json};

fn request() -> Value {
    json!({"mol":{"geom":"He 0 0 0"},"method":{"method":"RHF","basis":"STO-3G"},
        "engine":{"fock":"dense","stability":{"mode":"off"}},"task":{"charges":"bader",
        "bader":{"spacing":0.6,"padding":2.4,"association_radius":0.6},
        "bader_convergence":{"population_tolerance":0.5,"count_tolerance":0.5,
            "expansion_cells":2,"max_rounds":1,"consecutive_rounds":1}}})
}
fn spec(v: &Value) -> JobSpec {
    JobSpec::from_json(&v.to_string()).unwrap()
}
fn data(result: &CalcResult) -> &BaderBlock {
    assert_ne!(result.status, Status::Fail, "{:?}", result.error);
    match result.props.as_ref().unwrap().bader.as_ref().unwrap() {
        BaderResult::Computed { data } => data,
        BaderResult::Unavailable { error } => panic!("{error}"),
    }
}

fn assert_failed_job(result: &CalcResult, input: &JobSpec, code: &str) {
    // Once a run identity exists, execution failures are correlated result
    // documents, not raw errors. Never accept a partial successful property.
    assert_eq!(result.status, Status::Fail);
    assert_eq!(result.error.as_ref().unwrap().code(), code);
    assert_eq!(
        result.run.id,
        settings::canonical_spec(input)
            .unwrap()
            .content_hash()
            .unwrap()
            .short()
    );
    assert!(!result.run.cached);
    assert!(!result.diag.converged);
    assert!(result.props.is_none());
    assert!(result.energy.total.is_nan());
}

fn assert_plan(input: &JobSpec, plain: &JobSpec, result: &CalcResult) {
    use qemicore_workflow::bader::convergence::{Settings, workspace_bytes};
    let plan = qemicore_workflow::plan(input, u64::MAX).unwrap();
    let baseline = qemicore_workflow::plan(plain, u64::MAX).unwrap();
    let mol =
        qemicore_mol::io::xyz::parse(&input.mol.geom, input.mol.charge, input.mol.mult).unwrap();
    let basis = qemicore_basis::BasisSet::build(&input.method.basis, &mol).unwrap();
    let c = input.task.bader_convergence.unwrap();
    let controls = Settings {
        initial: input.task.bader.unwrap(),
        population_tolerance: c.population_tolerance,
        count_tolerance: c.count_tolerance,
        expansion_cells: c.expansion_cells,
        max_rounds: c.max_rounds,
        consecutive_rounds: c.consecutive_rounds,
    };
    let bytes = workspace_bytes(&Ctx::new(), &mol, basis.n_functions(), controls).unwrap();
    assert_eq!(plan.run_id, result.run.id);
    // These one- and two-AO references occupy the documented 1-MiB handoff class.
    assert_eq!(
        plan.memory.required_bytes,
        baseline.memory.required_bytes
            + bytes
            + (1 << 20)
            + 2 * qemicore_workflow::bader::owned::output_bytes(mol.len(), c.max_rounds).unwrap()
    );
    assert!(
        serde_json::to_value(plan.cost)
            .unwrap()
            .to_string()
            .contains("uniform-grid")
    );
}

#[test]
fn canonical_controls_are_explicit_and_fixed_grid_identity_is_unchanged() {
    let value = request();
    let input = spec(&value);
    let canonical = settings::canonical_spec(&input).unwrap();
    assert_eq!(canonical, settings::canonical_spec(&canonical).unwrap());
    assert_eq!(
        CacheKey::of(&input).unwrap(),
        CacheKey::of(&canonical).unwrap()
    );
    let mut fixed = value.clone();
    fixed["task"]
        .as_object_mut()
        .unwrap()
        .remove("bader_convergence");
    let fixed_key = CacheKey::of(&spec(&fixed)).unwrap();
    fixed["task"]["bader_convergence"] = Value::Null;
    assert_eq!(fixed_key, CacheKey::of(&spec(&fixed)).unwrap());
    assert_ne!(fixed_key, CacheKey::of(&input).unwrap());
    assert!(
        !spec(&fixed)
            .to_json()
            .unwrap()
            .contains("bader_convergence")
    );
    for (key, val) in [
        ("population_tolerance", json!(0.25)),
        ("count_tolerance", json!(0.25)),
        ("expansion_cells", json!(3)),
        ("max_rounds", json!(2)),
    ] {
        let mut changed = value.clone();
        changed["task"]["bader_convergence"][key] = val;
        assert_ne!(
            CacheKey::of(&input).unwrap(),
            CacheKey::of(&spec(&changed)).unwrap(),
            "{key}"
        );
    }
    let mut consecutive = value.clone();
    consecutive["task"]["bader_convergence"]["max_rounds"] = json!(2);
    let one_pass = CacheKey::of(&spec(&consecutive)).unwrap();
    consecutive["task"]["bader_convergence"]["consecutive_rounds"] = json!(2);
    assert_ne!(one_pass, CacheKey::of(&spec(&consecutive)).unwrap());
    for (key, val) in [
        ("population_tolerance", json!(0.)),
        ("count_tolerance", json!(-1.)),
        ("expansion_cells", json!(0)),
        ("max_rounds", json!(9)),
        ("consecutive_rounds", json!(2)),
    ] {
        let mut invalid = value.clone();
        invalid["task"]["bader_convergence"][key] = val;
        assert!(settings::canonical_spec(&spec(&invalid)).is_err(), "{key}");
    }
    let mut invalid = value.clone();
    invalid["task"]["charges"] = json!("becke");
    invalid["task"].as_object_mut().unwrap().remove("bader");
    assert!(settings::canonical_spec(&spec(&invalid)).is_err());
    invalid = value;
    invalid["task"]["bader_convergence"]["unknown"] = json!(true);
    assert!(JobSpec::from_json(&invalid.to_string()).is_err());
}

#[test]
fn native_job_paths_preserve_energy_and_other_properties_and_report_actual_grids() {
    let ctx = Ctx::new();
    for (method, functional, fock, open) in [
        ("RHF", None, "dense", false),
        ("RHF", None, "direct", false),
        ("RHF", None, "df", false),
        ("UHF", None, "dense", true),
        ("ROHF", None, "direct", true),
        ("RHF", Some("PBE"), "dense", false),
        ("UHF", Some("PBE"), "dense", true),
        ("MP2", None, "dense", false),
    ] {
        let mut value = request();
        value["method"]["method"] = json!(method);
        value["engine"]["fock"] = json!(fock);
        if method == "MP2" {
            value["method"]["basis"] = json!("6-31G");
        }
        if let Some(functional) = functional {
            value["method"]["functional"] = json!(functional);
        }
        if open {
            value["mol"] = json!({"geom":"H 0 0 0","mult":2});
        }
        let input = spec(&value);
        let result = execute(&ctx, &input).unwrap();
        let block = data(&result);
        let info = block.convergence.as_ref().unwrap();
        assert_eq!(info.stop, BaderConvergenceStop::Converged, "{info:?}");
        assert_eq!(block.counts, [26; 3]);
        assert_eq!(block.spin.is_some(), open);
        assert!(info.history[0].passed);
        assert_eq!(info.history[0].samples[3].charges, block.charges);
        let mut plain = input.clone();
        plain.task.charges = None;
        plain.task.bader = None;
        plain.task.bader_convergence = None;
        assert_plan(&input, &plain, &result);
        let plain = execute(&ctx, &plain).unwrap();
        assert_eq!(plain.energy, result.energy);
        assert_eq!(plain.unc, result.unc);
        let mut properties = result.props.clone().unwrap();
        properties.bader = None;
        assert_eq!(Some(properties), plain.props);
        let report = qemicore_common::report::markdown::render(&result).unwrap();
        assert!(report.contains("Independent Bader grid/box convergence"));
        assert!(report.contains("Final physical cell faces"));
        assert!(report.contains("numerical grid stability only"));
        assert_eq!(
            CalcResult::from_json(&result.to_json().unwrap())
                .unwrap()
                .props,
            result.props
        );
        assert_eq!(
            JobSpec::from_toml(&input.to_toml().unwrap()).unwrap(),
            input
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}

fn tamper(value: &mut Value, fault: usize) {
    let block = &mut value["props"]["bader"];
    match fault {
        0 => {
            block.as_object_mut().unwrap().remove("convergence");
        }
        1 => block["convergence"]["method"] = json!("stale"),
        2 => block["convergence"]["settings"]["count_tolerance"] = json!(1.),
        3 => block["convergence"]["stop"] = json!({"status":"round_limit"}),
        4 => block["convergence"]["history"] = json!([]),
        5 => block["convergence"]["history"][0]["passed"] = json!(false),
        6 => block["convergence"]["history"][0]["samples"][0]["counts"] = json!([2, 2, 2]),
        7 => block["convergence"]["history"][0]["samples"][1]["bounds_bohr"][0][0] = json!(-99.),
        8 => block["convergence"]["history"][0]["samples"][2]["charges"][0] = Value::Null,
        9 => block["convergence"]["history"][0]["charge_changes"]["spacing"] = json!(99.),
        10 => block["convergence"]["history"][0]["samples"][3]["electron_difference"] = json!(0.),
        11 => block["convergence"]["history"][0]["samples"][0]["unassigned_basins"] = json!(1),
        12 => block["convergence"]["history"][0]["samples"][0]["spin"] = json!([0.]),
        13 => block["spacing_bohr"] = json!(0.6),
        _ => block["convergence"]["history"][0]["samples"][3]["boundary_electrons"] = json!(99.),
    }
}

#[test]
fn missing_stale_or_tampered_convergence_evidence_is_refreshed_before_warm_reuse() {
    let input = spec(&request());
    let ctx = Ctx::new();
    let mut store = SqliteStore::in_memory().unwrap();
    let original = execute_cached(&ctx, &input, Some(&mut store)).unwrap();
    data(&original);
    let key = CacheKey::of(&input).unwrap();
    assert!(
        execute_cached(&ctx, &input, Some(&mut store))
            .unwrap()
            .run
            .cached
    );
    for fault in 0..15 {
        let mut value = serde_json::to_value(&original).unwrap();
        tamper(&mut value, fault);
        let stale: CalcResult = serde_json::from_value(value).unwrap();
        store.record(&key, &stale, None).unwrap();
        let refreshed = execute_cached(&ctx, &input, Some(&mut store)).unwrap();
        assert!(!refreshed.run.cached, "fault {fault}");
        assert_eq!(refreshed.props, original.props, "fault {fault}");
        assert!(
            execute_cached(&ctx, &input, Some(&mut store))
                .unwrap()
                .run
                .cached
        );
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn nonconverged_jobs_warn_and_are_never_reused_as_converged_populations() {
    let mut value = request();
    value["task"]["bader_convergence"]["count_tolerance"] = json!(1e-30);
    value["task"]["bader_convergence"]["population_tolerance"] = json!(1e-30);
    let ctx = Ctx::new();
    let input = spec(&value);
    let mut store = SqliteStore::in_memory().unwrap();
    for _ in 0..2 {
        let result = execute_cached(&ctx, &input, Some(&mut store)).unwrap();
        assert!(!result.run.cached);
        assert_eq!(
            data(&result).convergence.as_ref().unwrap().stop,
            BaderConvergenceStop::RoundLimit
        );
        assert!(
            result
                .warnings
                .iter()
                .any(|w| w.code == "BADER_NOT_CONVERGED")
        );
        assert!(
            qemicore_common::report::markdown::render(&result)
                .unwrap()
                .contains("not converged: round limit")
        );
        assert_eq!(ctx.memory().used(), 0);
    }
    let short = Ctx::new().with_memory_limit(1 << 20);
    let refused = execute(&short, &input).unwrap();
    // Resource failures fail the requested job, unlike scientific unavailability.
    assert_failed_job(&refused, &input, "MEM_EXCEEDED");
    assert_eq!(short.memory().used(), 0);
}

#[test]
fn later_grid_limits_preserve_typed_evidence_and_never_become_converged_cache_hits() {
    let mut value = request();
    value["mol"] = json!({"geom":"H 0 0 0","mult":2});
    value["method"]["method"] = json!("UHF");
    value["task"]["bader"] = json!({"spacing":1.0,"padding":12.0,"association_radius":0.6});
    value["task"]["bader_convergence"]["max_rounds"] = json!(8);
    value["task"]["bader_convergence"]["population_tolerance"] = json!(1e-30);
    value["task"]["bader_convergence"]["count_tolerance"] = json!(1e-30);
    let input = spec(&value);
    let ctx = Ctx::new();
    let result = execute(&ctx, &input).unwrap();
    assert_eq!(result.status, Status::Warn);
    let block = data(&result);
    let info = block.convergence.as_ref().unwrap();
    let BaderConvergenceStop::GridLimit(error) = &info.stop else {
        panic!("expected a structural grid limit: {info:?}");
    };
    assert_eq!(error.code(), "INVALID_INPUT");
    // The first complete comparison fits; the second fine-expanded grid
    // exceeds MAX_POINTS. No incomplete round or convergence is invented.
    assert_eq!(info.history.len(), 1);
    assert!(!info.history[0].passed);
    assert_eq!(block.counts, [58; 3]);
    assert_eq!(block.points, 195_112);
    assert_eq!(info.history[0].samples[3].charges, block.charges);
    assert_eq!(info.history[0].samples[3].spin, block.spin);
    assert!(
        result
            .warnings
            .iter()
            .any(|w| w.code == "BADER_NOT_CONVERGED")
    );
    let report = qemicore_common::report::markdown::render(&result).unwrap();
    assert!(report.contains("not converged: grid-domain limit"));
    assert!(report.contains("Next complete grid comparison refused: `INVALID_INPUT`"));
    let decoded = CalcResult::from_json(&result.to_json().unwrap()).unwrap();
    assert_eq!(decoded.props, result.props);
    let mut plain = input.clone();
    plain.task.charges = None;
    plain.task.bader = None;
    plain.task.bader_convergence = None;
    assert_plan(&input, &plain, &result);

    // Explicitly seed the nonconverged record so a miss cannot be explained
    // merely by the execution path choosing not to store it.
    let mut store = SqliteStore::in_memory().unwrap();
    let key = CacheKey::of(&input).unwrap();
    store.record(&key, &decoded, None).unwrap();
    assert!(store.lookup(&key).unwrap().is_some());
    let repeated = execute_cached(&ctx, &input, Some(&mut store)).unwrap();
    assert!(!repeated.run.cached);
    assert_eq!(repeated.props, result.props);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn two_round_cache_revalidates_the_consecutive_rule_and_shared_corner() {
    let mut value = request();
    value["mol"] = json!({"geom":"H 0 0 0","mult":2});
    value["method"]["method"] = json!("UHF");
    value["task"]["bader"] = json!({"spacing":0.75,"padding":2.25,"association_radius":0.6});
    value["task"]["bader_convergence"]["expansion_cells"] = json!(1);
    value["task"]["bader_convergence"]["max_rounds"] = json!(2);
    value["task"]["bader_convergence"]["consecutive_rounds"] = json!(2);
    let input = spec(&value);
    let ctx = Ctx::new();
    let mut store = SqliteStore::in_memory().unwrap();
    let original = execute_cached(&ctx, &input, Some(&mut store)).unwrap();
    assert_eq!(
        data(&original).convergence.as_ref().unwrap().history.len(),
        2
    );
    assert!(
        execute_cached(&ctx, &input, Some(&mut store))
            .unwrap()
            .run
            .cached
    );
    let mut stale = serde_json::to_value(&original).unwrap();
    // Boundary mass does not affect the convergence verdict, but repeated
    // evaluation of exactly the same grid must retain identical raw evidence.
    stale["props"]["bader"]["convergence"]["history"][1]["samples"][0]["boundary_electrons"] =
        json!(0.123);
    store
        .record(
            &CacheKey::of(&input).unwrap(),
            &serde_json::from_value(stale).unwrap(),
            None,
        )
        .unwrap();
    assert!(
        !execute_cached(&ctx, &input, Some(&mut store))
            .unwrap()
            .run
            .cached
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn full_cache_audit_recomputes_physical_diagnostics_without_overwriting_the_entry() {
    use qemicore_common::schema::cache::AuditOutcome;
    use qemicore_workflow::store::{Verification, execute_cached_verified};
    let ctx = Ctx::new();
    let input = spec(&request());
    let original = execute(&ctx, &input).unwrap();
    let mut value = serde_json::to_value(&original).unwrap();
    value["props"]["bader"]["boundary_max_density"] = json!(0.123);
    let stale: CalcResult = serde_json::from_value(value).unwrap();
    let key = CacheKey::of(&input).unwrap();
    let mut store = SqliteStore::in_memory().unwrap();
    store.record(&key, &stale, None).unwrap();
    assert!(
        execute_cached(&ctx, &input, Some(&mut store))
            .unwrap()
            .run
            .cached
    );
    let before = store.lookup(&key).unwrap().unwrap().to_json().unwrap();
    let checked =
        execute_cached_verified(&ctx, &input, &mut store, Verification::default()).unwrap();
    assert_eq!(
        checked.cache_audit.as_ref().unwrap().outcome,
        AuditOutcome::Mismatch
    );
    assert_eq!(checked.props, original.props);
    assert_eq!(
        before,
        store.lookup(&key).unwrap().unwrap().to_json().unwrap()
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn live_grid_cancellation_propagates_through_the_job_and_never_records_a_cache_entry() {
    use qemicore_common::ctx::{Progress, ProgressSink};
    use std::sync::Arc;
    struct CancelAtGrid(Ctx);
    impl ProgressSink for CancelAtGrid {
        fn emit(&self, progress: &Progress) {
            if progress.stage.ends_with("bader/convergence")
                && progress.iteration == Some(1)
                && progress.fraction.is_none()
            {
                self.0.cancel_token().cancel();
            }
        }
    }
    let input = spec(&request());
    let ctx = Ctx::new();
    let ctx = ctx.clone().with_progress(Arc::new(CancelAtGrid(ctx)));
    let mut store = SqliteStore::in_memory().unwrap();
    let cancelled = execute_cached(&ctx, &input, Some(&mut store)).unwrap();
    assert_failed_job(&cancelled, &input, "CANCELLED");
    assert!(ctx.cancel_token().is_cancelled());
    assert_eq!(store.len().unwrap(), 0);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn job_adapter_retains_the_exact_native_reference_and_controller_evidence() {
    use qemicore_workflow::bader::convergence::{self, Settings};
    let ctx = Ctx::new();
    let input = spec(&request());
    let resolved = settings::resolve(&input).unwrap();
    let mol =
        qemicore_mol::io::xyz::parse(&input.mol.geom, input.mol.charge, input.mol.mult).unwrap();
    let basis = qemicore_basis::BasisSet::build(&input.method.basis, &mol).unwrap();
    let reference =
        qemicore_scf::rhf::run(&ctx, &mol, &basis, &qemicore_ints::MdEngine, resolved.scf).unwrap();
    let c = input.task.bader_convergence.unwrap();
    let native = convergence::analyze(
        &ctx,
        &mol,
        &basis,
        &reference.density,
        None,
        Settings {
            initial: input.task.bader.unwrap(),
            population_tolerance: c.population_tolerance,
            count_tolerance: c.count_tolerance,
            expansion_cells: c.expansion_cells,
            max_rounds: c.max_rounds,
            consecutive_rounds: c.consecutive_rounds,
        },
    )
    .unwrap();
    let result = execute(&ctx, &input).unwrap();
    let mut job = data(&result).clone();
    let info = job.convergence.take().unwrap();
    assert_eq!(info.method, native.method);
    assert_eq!(info.stop, native.stop);
    assert_eq!(info.history, native.history);
    assert_eq!(job, native.data);
    drop(native);
    assert_eq!(ctx.memory().used(), 0);
}
