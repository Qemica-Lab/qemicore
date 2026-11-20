use super::*;

#[test]
fn unsupported_controls_functionals_properties_and_fe_grids_never_fall_back() {
    let base = serde_json::to_value(request(true, "PBE")).unwrap();
    for (pointer, value) in [
        // Gradient is supported only at its fixed tight stationarity controls;
        // this energy fixture explicitly requests 1e-10 and remains refused.
        ("/task/prop", json!("gradient")),
        ("/task/prop", json!("optimize")),
        ("/task/prop", json!("polarizability")),
        ("/method/functional", json!("")),
        ("/method/functional", json!("missing")),
        ("/method/functional", json!("P".repeat(65))),
        ("/engine/grid", json!({"radial":91})),
        ("/engine/grid", json!({"angular_degree":4})),
        ("/engine/grid", json!({"radial":0})),
        ("/engine", json!({"level_shift":-0.1})),
        ("/engine", json!({"level_shift":1.01})),
        ("/engine", json!({"fock":"direct"})),
        ("/engine", json!({"guess":"sad"})),
        ("/engine", json!({"rohf_convention":"roothaan"})),
    ] {
        let mut value_base = base.clone();
        *value_base.pointer_mut(pointer).unwrap() = value;
        let spec: JobSpec = serde_json::from_value(value_base).unwrap();
        assert!(canonical_spec(&spec).is_err(), "{pointer}: {spec:?}");
    }
    let mut ambiguous = request(true, "PBE");
    ambiguous.method.xc =
        Some(serde_json::from_value(json!({"exact":0.,"terms":[[1.,"slater"]]})).unwrap());
    assert!(canonical_spec(&ambiguous).is_err());
    let mut stale = canonical_spec(&request(true, "PBE")).unwrap();
    stale.method.ecp.as_mut().unwrap().convention = "native-paired-hf/1".into();
    assert!(canonical_spec(&stale).is_err());
    // Paired KS on iron is validated for energy in every functional, and for
    // gradients and low moments in PBE and in followed B3LYP (2026-11-04,
    // ecp_fe_ks_jobs.rs); unfollowed B3LYP moments and the higher moments are
    // refused by name, before any work.
    let mut fe = request(false, "PBE");
    fe.mol.geom = "Fe 0 0 0".into();
    fe.mol.mult = 5;
    assert!(plan_with_ctx(&Ctx::new(), &fe).is_ok());
    fe.task.prop = "dipole".into();
    assert!(plan_with_ctx(&Ctx::new(), &fe).is_ok());
    for (functional, prop) in [("B3LYP", "dipole"), ("PBE", "octupole")] {
        fe.method.functional = functional.into();
        fe.task.prop = prop.into();
        assert_eq!(
            plan_with_ctx(&Ctx::new(), &fe).unwrap_err().code(),
            "UNSUPPORTED",
            "{functional} {prop}"
        );
        assert_eq!(
            execute(&Ctx::new(), &fe).unwrap().error.unwrap().code(),
            "UNSUPPORTED",
            "{functional} {prop}"
        );
    }
    let mut open = request(false, "PBE");
    open.method.method = "ECP-RKS".into();
    assert_eq!(
        plan_with_ctx(&Ctx::new(), &open).unwrap_err().code(),
        "INVALID_INPUT"
    );
}

#[test]
fn complete_admission_covers_exact_short_occupied_and_hot_cache_work() {
    let job = request(false, "PBE0");
    let plan = plan_with_ctx(&Ctx::new(), &job).unwrap();
    let bytes = plan.memory.required_bytes;
    let ctx = Ctx::new().with_memory_limit(bytes);
    let mut db = SqliteStore::in_memory().unwrap();
    passed(&store::execute_cached(&ctx, &job, Some(&mut db)).unwrap());
    assert!(
        store::execute_cached(&ctx, &job, Some(&mut db))
            .unwrap()
            .run
            .cached
    );
    assert_eq!(ctx.memory().used(), 0);
    let held = ctx.reserve_memory(1).unwrap();
    assert_eq!(
        store::execute_cached(&ctx, &job, Some(&mut db))
            .unwrap()
            .error
            .unwrap()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(ctx.memory().used(), 1);
    drop(held);
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert_eq!(
        execute(&short, &job).unwrap().error.unwrap().code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);
    let parent = Ctx::new().with_memory_limit(bytes);
    let observer = parent.clone();
    let work = parent.reserve_memory(bytes).unwrap();
    drop(parent);
    passed(&execute(&work, &job).unwrap());
    assert_eq!(work.memory().used(), 0);
    assert_eq!(observer.memory().used(), bytes);
    drop(work);
    assert_eq!(observer.memory().used(), 0);
}

#[test]
fn scf_failure_and_live_cancellation_are_not_recorded_as_successful_cache_entries() {
    use qemicore_common::ctx::{Detail, Progress, ProgressSink};
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    struct Cancel {
        ctx: Ctx,
        leave: bool,
        calls: AtomicUsize,
    }
    impl ProgressSink for Cancel {
        fn emit(&self, p: &Progress) {
            if p.stage.ends_with("dft/ecp")
                && ((!self.leave && matches!(p.detail, Detail::Enter))
                    || (self.leave && matches!(p.detail, Detail::Leave { .. })))
            {
                self.calls.fetch_add(1, Ordering::SeqCst);
                self.ctx.cancel_token().cancel();
            }
        }
    }
    let mut job = request(true, "PBE");
    job.engine.max_iterations = Some(1);
    let ctx = Ctx::new();
    let mut db = SqliteStore::in_memory().unwrap();
    let failed = store::execute_cached(&ctx, &job, Some(&mut db)).unwrap();
    assert_eq!(failed.status, Status::Fail);
    assert_eq!(failed.error.unwrap().code(), "SCF_NO_CONV");
    assert!(failed.ecp.is_none());
    assert!(db.lookup(&CacheKey::of(&job).unwrap()).unwrap().is_none());
    for leave in [false, true] {
        let base = Ctx::new();
        let sink = Arc::new(Cancel {
            ctx: base.clone(),
            leave,
            calls: AtomicUsize::new(0),
        });
        let ctx = base.with_progress(sink.clone());
        let job = request(false, "PBE");
        let failed = store::execute_cached(&ctx, &job, Some(&mut db)).unwrap();
        assert_eq!(failed.error.unwrap().code(), "CANCELLED");
        assert!(failed.ecp.is_none());
        assert_eq!(ctx.memory().used(), 0);
        assert_eq!(sink.calls.load(Ordering::SeqCst), 1);
        assert!(db.lookup(&CacheKey::of(&job).unwrap()).unwrap().is_none());
    }
}

#[test]
fn grid_refinement_reports_raw_counts_and_prices_the_requested_work() {
    let ctx = Ctx::new();
    let mut records = Vec::new();
    for preset in ["coarse", "medium", "fine"] {
        let mut job = request(true, "PBE");
        job.engine.grid.as_mut().unwrap().preset = Some(preset.into());
        let plan = plan_with_ctx(&ctx, &job).unwrap();
        let got = execute(&ctx, &job).unwrap();
        passed(&got);
        let ks = got.ecp.unwrap().ks.unwrap();
        records.push((
            got.energy.total,
            ks.integrated_electrons,
            ks.grid_points,
            plan.memory.required_bytes,
        ));
    }
    assert!(records[0].2 < records[1].2 && records[1].2 < records[2].2);
    assert!(records[0].3 <= records[1].3 && records[1].3 <= records[2].3);
    assert!((records[2].1 - 2.).abs() < 1e-6);
    assert_ne!(records[0].1.to_bits(), 2_f64.to_bits());
    assert!((records[1].0 - records[2].0).abs() < 1e-5);
}

#[test]
fn public_worker_identity_includes_every_ks_and_uncertainty_field() {
    let mut expected = None;
    for workers in [1, 2, 8] {
        let result=rayon::ThreadPoolBuilder::new().num_threads(workers).build().unwrap().install(|| {
            let got=execute(&Ctx::new(),&request(true,"B3LYP")).unwrap(); passed(&got);
            serde_json::to_string(&json!({"id":got.run.id,"energy":got.energy,"ecp":got.ecp,"diag":got.diag,"unc":got.unc})).unwrap()
        });
        if let Some(expected) = &expected {
            assert_eq!(&result, expected);
        } else {
            expected = Some(result);
        }
    }
}
