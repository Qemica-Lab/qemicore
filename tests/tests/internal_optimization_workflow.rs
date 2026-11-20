//! Normal job dispatch for the standalone fixed-chart optimizer.
use qemicore_common::{
    ctx::Ctx,
    schema::{
        job::JobSpec,
        result::{CalcResult, Status},
    },
};
use qemicore_workflow::{
    execute,
    settings::resolve,
    store::{CacheKey, ResultStore, SqliteStore, execute_cached},
};
use serde_json::json;
use std::fmt::Write as _;

fn job() -> JobSpec {
    JobSpec::from_json(
        &json!({
            "mol":{"geom":"H 0 0 -0.45\nH 0 0 0.45"},
            "method":{"method":"RHF","basis":"STO-3G"}, "task":{"prop":"optimize"},
            "engine":{"convergence":1e-11,"opt":{"coordinates":"internal","bonds":[[1,2]],
                "max_force":1e-6,"rms_force":1e-6,"max_displacement":1e-5,"rms_displacement":1e-5}}
        })
        .to_string(),
    )
    .unwrap()
}
fn run(ctx: &Ctx, spec: &JobSpec) -> CalcResult {
    let result = execute(ctx, spec).unwrap();
    assert_ne!(result.status, Status::Fail, "{:?}", result.error);
    assert!(result.opt.as_ref().unwrap().internal.is_some());
    assert_eq!(ctx.memory().used(), 0);
    result
}

#[test]
fn canonical_graph_and_cartesian_default_identities() {
    let mut spec = job();
    let canonical = resolve(&spec).unwrap().spec;
    assert_eq!(resolve(&canonical).unwrap().spec, canonical);
    let id = canonical.content_hash().unwrap();
    let opt = spec.engine.opt.as_mut().unwrap();
    opt.coordinates = Some("INTERNAL".into());
    opt.bonds = Some(vec![[2, 1], [1, 2]]);
    assert_eq!(resolve(&spec).unwrap().spec.content_hash().unwrap(), id);
    let opt = spec.engine.opt.as_mut().unwrap();
    opt.coordinates = None;
    opt.bonds = None;
    let old = resolve(&spec).unwrap().spec;
    assert_ne!(old.content_hash().unwrap(), id);
    assert!(
        serde_json::to_value(&old).unwrap()["engine"]["opt"]
            .get("coordinates")
            .is_none()
    );
    spec.engine.opt.as_mut().unwrap().coordinates = Some("cartesian".into());
    assert_eq!(resolve(&spec).unwrap().spec, old);
}

#[test]
fn invalid_controls_and_rank_fail_before_execution() {
    for case in 0..11 {
        let mut spec = job();
        let opt = spec.engine.opt.as_mut().unwrap();
        match case {
            0 => opt.coordinates = Some("unknown".into()),
            1 => opt.coordinates = None,
            2 => opt.bonds = None,
            3 => opt.bonds = Some(vec![]),
            4 => opt.bonds = Some(vec![[0, 1]]),
            5 => opt.bonds = Some(vec![[1, 1]]),
            6 => opt.bonds = Some(vec![[1, 3]]),
            7 => opt.max_cycles = Some(10001),
            8 => spec.task.prop = "saddle".into(),
            9 => spec.mol.geom = "H 0 0 -0.45\nH 0 0 0.45\nHe 0 2 0".into(),
            _ => spec.mol.geom = "H 0 0 0\nH 0 0 0".into(),
        }
        assert!(
            qemicore_workflow::plan(&spec, u64::MAX).is_err(),
            "case {case}"
        );
        assert!(execute(&Ctx::new(), &spec).is_err(), "case {case}");
    }
    let mut spec = job();
    spec.mol.geom = "O 0 0 0\nH 0 0 1\nH 0 0 -1".into();
    spec.engine.opt.as_mut().unwrap().bonds = Some(vec![[1, 2], [1, 3]]);
    assert!(qemicore_workflow::plan(&spec, u64::MAX).is_err());
}

#[test]
fn native_job_matches_cartesian_and_reports_real_metadata() {
    let ctx = Ctx::new();
    let spec = job();
    let internal = run(&ctx, &spec);
    let opt = internal.opt.as_ref().unwrap();
    let info = opt.internal.as_ref().unwrap();
    assert_eq!((info.primitives, info.rank), (1, 1));
    assert!(info.evaluations > opt.cycles);
    assert!(
        qemicore_common::report::markdown::render(&internal)
            .unwrap()
            .contains("Internal-coordinate RFO/BFGS")
    );
    assert_eq!(internal.gradient.as_ref().unwrap().method, "analytic");
    assert!(internal.gradient.as_ref().unwrap().step.is_none());
    let mut cartesian = spec;
    cartesian.engine.opt.as_mut().unwrap().coordinates = None;
    cartesian.engine.opt.as_mut().unwrap().bonds = None;
    let old = execute(&ctx, &cartesian).unwrap();
    assert_ne!(old.status, Status::Fail);
    assert!(old.opt.as_ref().unwrap().internal.is_none());
    assert!((internal.energy.total - old.energy.total).abs() < 1e-8);
    for (a, b) in opt
        .geometry
        .iter()
        .flatten()
        .zip(old.opt.as_ref().unwrap().geometry.iter().flatten())
    {
        assert!((a - b).abs() < 2e-4);
    }
}

#[test]
fn exact_short_live_memory_and_cancel_apply_to_warm_hits() {
    let spec = job();
    let plan = qemicore_workflow::plan(&spec, u64::MAX).unwrap();
    let needed = plan.memory.required_bytes;
    assert!(needed >= qemicore_opt::internal::optimizer::WORKSPACE_BYTES);
    let ctx = Ctx::new().with_memory_limit(needed);
    let result = run(&ctx, &spec);
    let mut store = SqliteStore::in_memory().unwrap();
    store
        .record(&CacheKey::of(&spec).unwrap(), &result, None)
        .unwrap();
    assert!(
        execute_cached(&ctx, &spec, Some(&mut store))
            .unwrap()
            .run
            .cached
    );
    let short = Ctx::new().with_memory_limit(needed - 1);
    assert!(execute(&short, &spec).is_err());
    assert!(execute_cached(&short, &spec, Some(&mut store)).is_err());
    let live = qemicore_tensor::workspace::Reservation::new(&ctx, 1 << 20).unwrap();
    assert_eq!(ctx.memory().used(), 1 << 20);
    assert!(execute_cached(&ctx, &spec, Some(&mut store)).is_err());
    drop(live);
    ctx.cancel_token().cancel();
    assert!(execute_cached(&ctx, &spec, Some(&mut store)).is_err());
}

#[test]
fn malformed_cached_internal_metadata_is_recomputed() {
    let spec = job();
    let ctx = Ctx::new();
    let result = run(&ctx, &spec);
    let key = CacheKey::of(&spec).unwrap();
    let mut store = SqliteStore::in_memory().unwrap();
    for case in 0..8 {
        let mut bad = result.clone();
        let opt = bad.opt.as_mut().unwrap();
        let info = opt.internal.as_mut().unwrap();
        match case {
            0 => info.algorithm = "stale".into(),
            1 => info.rank += 1,
            2 => info.bonds = vec![[2, 1]],
            3 => info.evaluations = 0,
            4 => info.accepted_corrections = usize::MAX,
            5 => opt.geometry[1] = opt.geometry[0],
            6 => info.algorithm = "native-fixed-chart-rfo-bfgs-v1".into(),
            _ => opt.max_force = 0.5,
        }
        store.record(&key, &bad, None).unwrap();
        let fresh = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
        assert!(!fresh.run.cached, "case {case}");
        assert_eq!(fresh.opt, result.opt);
    }
}

#[test]
fn cycle_limit_preserves_restartable_geometry() {
    let mut spec = job();
    spec.engine.opt.as_mut().unwrap().max_cycles = Some(1);
    let result = execute(&Ctx::new(), &spec).unwrap();
    assert_eq!(result.status, Status::Fail);
    let opt = result.opt.unwrap();
    assert!(!opt.converged);
    assert_eq!(opt.cycles, 1);
    assert!(opt.internal.is_some());
    let mut geometry = String::new();
    for (symbol, p) in opt.symbols.iter().zip(&opt.geometry) {
        writeln!(
            geometry,
            "{symbol} {} {} {}",
            p[0] * 0.529_177_210_903,
            p[1] * 0.529_177_210_903,
            p[2] * 0.529_177_210_903
        )
        .unwrap();
    }
    spec.mol.geom = geometry;
    spec.engine.opt.as_mut().unwrap().max_cycles = None;
    assert!(run(&Ctx::new(), &spec).opt.unwrap().converged);
}

#[test]
fn full_cache_audit_compares_valid_looking_internal_metadata() {
    use qemicore_workflow::store::{audit::Verification, execute_cached_verified};
    let ctx = Ctx::new();
    let spec = job();
    let mut store = SqliteStore::in_memory().unwrap();
    let mut original = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
    let matched =
        execute_cached_verified(&ctx, &spec, &mut store, Verification::default()).unwrap();
    assert_eq!(
        serde_json::to_value(matched.cache_audit).unwrap()["outcome"],
        "matched"
    );
    original
        .opt
        .as_mut()
        .unwrap()
        .internal
        .as_mut()
        .unwrap()
        .accepted_corrections += 1;
    let key = CacheKey::of(&spec).unwrap();
    store.record(&key, &original, None).unwrap();
    let audited =
        execute_cached_verified(&ctx, &spec, &mut store, Verification::default()).unwrap();
    assert_eq!(audited.status, Status::Fail);
    assert_eq!(audited.cache_audit.unwrap().differing_fields, ["/opt"]);
}

#[test]
fn workflow_numerical_state_is_bitwise_across_threads() {
    let reference = run(&Ctx::new(), &job());
    for threads in [1, 2, 8] {
        let result = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| run(&Ctx::new(), &job()));
        assert_eq!(result.opt, reference.opt);
        assert_eq!(result.gradient, reference.gradient);
        assert_eq!(
            result.energy.total.to_bits(),
            reference.energy.total.to_bits()
        );
    }
}

#[test]
fn open_shell_and_ks_use_existing_native_gradient_dispatch() {
    for method in ["UHF", "PBE"] {
        let mut spec = job();
        if method == "UHF" {
            spec.method.method = "UHF".into();
            spec.mol.charge = 1;
            spec.mol.mult = 2;
        } else {
            spec.method.functional = method.into();
        }
        let required = qemicore_workflow::plan(&spec, u64::MAX)
            .unwrap()
            .memory
            .required_bytes;
        let result = run(&Ctx::new().with_memory_limit(required), &spec);
        assert_eq!(result.gradient.as_ref().unwrap().method, "analytic");
        let mut cartesian = spec;
        cartesian.engine.opt.as_mut().unwrap().coordinates = None;
        cartesian.engine.opt.as_mut().unwrap().bonds = None;
        let reference = execute(&Ctx::new(), &cartesian).unwrap();
        assert_ne!(reference.status, Status::Fail, "{:?}", reference.error);
        assert!((reference.energy.total - result.energy.total).abs() < 1e-8);
    }
}

#[test]
fn verification_and_nested_endpoint_refusals_are_explicit() {
    let mut spec = job();
    spec.engine.opt.as_mut().unwrap().verify = Some(true);
    let ctx = Ctx::new();
    let mut store = SqliteStore::in_memory().unwrap();
    let result = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
    assert_ne!(result.status, Status::Fail, "{:?}", result.error);
    assert_eq!(
        result
            .opt
            .as_ref()
            .unwrap()
            .verification
            .as_ref()
            .unwrap()
            .imaginary,
        0
    );
    assert!(
        execute_cached(&ctx, &spec, Some(&mut store))
            .unwrap()
            .run
            .cached
    );
    for route in ["neb", "irc"] {
        let mut request = json!({
            "mol":{"geom":"H 0 0 -0.45\nH 0 0 0.45"},
            "method":{"method":"RHF","basis":"STO-3G"},"task":{"prop":route},
            "engine":{route:{"endpoint_opt":{"coordinates":"internal","bonds":[[1,2]]}}}
        });
        // Only a band has a second endpoint; on an IRC `product` is its own refusal.
        if route == "neb" {
            request["product"] = json!({"geom":"H 0 0 -0.5\nH 0 0 0.5"});
        }
        let nested = JobSpec::from_json(&request.to_string()).unwrap();
        let Err(qemicore_common::QError::InvalidInput { field, .. }) = resolve(&nested) else {
            panic!("{route}: expected an invalid-input refusal");
        };
        assert_eq!(field, "engine.endpoint_opt", "{route}");
    }
}

#[test]
fn live_cancellation_releases_optimizer_storage() {
    use qemicore_common::ctx::{Detail, Progress, ProgressSink};
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    struct Sink {
        watcher: Ctx,
        calls: AtomicUsize,
    }
    impl ProgressSink for Sink {
        fn emit(&self, p: &Progress) {
            if matches!(p.detail, Detail::ScfIteration { .. }) {
                self.calls.fetch_add(1, Ordering::Relaxed);
                self.watcher.cancel_token().cancel();
            }
        }
    }
    let watcher = Ctx::new();
    let sink = Arc::new(Sink {
        watcher: watcher.clone(),
        calls: AtomicUsize::new(0),
    });
    let ctx = watcher.with_progress(sink.clone());
    let result = execute(&ctx, &job());
    assert!(result.is_err() || result.as_ref().is_ok_and(|r| r.status == Status::Fail));
    assert_eq!(sink.calls.load(Ordering::Relaxed), 1);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn redundant_water_graph_reaches_the_same_native_minimum() {
    let mut spec = job();
    spec.mol.geom = "O 0 0 0\nH 0 0.85 0.65\nH 0 -0.85 0.65".into();
    spec.engine.opt.as_mut().unwrap().bonds = Some(vec![[1, 2], [1, 3], [2, 3]]);
    let result = run(&Ctx::new(), &spec);
    let info = result.opt.as_ref().unwrap().internal.as_ref().unwrap();
    assert_eq!((info.primitives, info.rank), (6, 3));
    spec.engine.opt.as_mut().unwrap().coordinates = None;
    spec.engine.opt.as_mut().unwrap().bonds = None;
    let cartesian = execute(&Ctx::new(), &spec).unwrap();
    assert_ne!(cartesian.status, Status::Fail, "{:?}", cartesian.error);
    assert!((cartesian.energy.total - result.energy.total).abs() < 1e-8);
}

fn fragment_job() -> JobSpec {
    let mut spec = job();
    let opt = spec.engine.opt.as_mut().unwrap();
    opt.bonds = Some(vec![]);
    opt.fragment_completion = Some("distance".into());
    spec
}

#[test]
fn fragment_controls_preserve_defaults_and_have_separate_identity() {
    let caps = qemicore_workflow::capabilities_document().unwrap();
    assert_eq!(caps["internal_optimization"]["fragment_completion"], true);
    assert_eq!(
        caps["internal_optimization"]["fragment_completion_details"]["algorithm"],
        qemicore_opt::internal::fragments::ALGORITHM
    );
    let mut spec = job();
    let old = resolve(&spec).unwrap().spec;
    spec.engine.opt.as_mut().unwrap().fragment_completion = Some("none".into());
    assert_eq!(resolve(&spec).unwrap().spec, old);
    assert!(
        serde_json::to_value(&old).unwrap()["engine"]["opt"]
            .get("fragment_completion")
            .is_none()
    );
    spec.engine.opt.as_mut().unwrap().fragment_completion = Some("DISTANCE".into());
    let completed = resolve(&spec).unwrap().spec;
    assert_ne!(
        completed.content_hash().unwrap(),
        old.content_hash().unwrap()
    );
    assert_eq!(resolve(&completed).unwrap().spec, completed);
    assert_eq!(
        completed.engine.opt.unwrap().fragment_completion.as_deref(),
        Some("distance")
    );
    for case in 0..4 {
        let mut bad = fragment_job();
        match case {
            0 => bad.engine.opt.as_mut().unwrap().fragment_completion = Some("unknown".into()),
            1 => bad.engine.opt.as_mut().unwrap().coordinates = None,
            2 => bad.engine.opt.as_mut().unwrap().bonds = None,
            _ => {
                bad.mol.geom = "H 0 0 0\nH 0 0 1\nH 0 0 2".into();
                bad.mol.mult = 2;
                bad.method.method = "UHF".into();
            }
        }
        let refusal = qemicore_workflow::plan(&bad, u64::MAX)
            .err()
            .unwrap_or_else(|| panic!("case {case}"));
        // The collinear doublet must reach the coordinate span check itself.
        assert!(
            case != 3 || refusal.to_string().contains("span all non-rigid motion"),
            "{refusal}"
        );
        assert!(execute(&Ctx::new(), &bad).is_err(), "case {case}");
    }
}

#[test]
fn isolated_atom_fragment_job_records_links_and_matches_explicit_coordinates() {
    let spec = fragment_job();
    let needed = qemicore_workflow::plan(&spec, u64::MAX)
        .unwrap()
        .memory
        .required_bytes;
    let result = run(&Ctx::new().with_memory_limit(needed), &spec);
    let info = result.opt.as_ref().unwrap().internal.as_ref().unwrap();
    assert!(info.bonds.is_empty());
    let fragments = info.fragment_completion.as_ref().unwrap();
    assert_eq!(fragments.fragments, [vec![1], vec![2]]);
    assert_eq!(fragments.links, [[1, 2]]);
    assert_eq!(
        fragments.algorithm,
        qemicore_opt::internal::fragments::ALGORITHM
    );
    assert!(
        qemicore_common::report::markdown::render(&result)
            .unwrap()
            .contains("not chemical bond assignments")
    );
    let explicit = run(&Ctx::new(), &job());
    assert_eq!(
        explicit.energy.total.to_bits(),
        result.energy.total.to_bits()
    );
    assert_eq!(explicit.gradient, result.gradient);
    assert_eq!(
        explicit.opt.as_ref().unwrap().geometry,
        result.opt.as_ref().unwrap().geometry
    );
    assert!(execute(&Ctx::new().with_memory_limit(needed - 1), &spec).is_err());
}

#[test]
fn fragment_cache_reconstructs_starting_links_and_audits_the_completed_job() {
    use qemicore_workflow::store::{audit::Verification, execute_cached_verified};
    let ctx = Ctx::new();
    let spec = fragment_job();
    let result = run(&ctx, &spec);
    let key = CacheKey::of(&spec).unwrap();
    let mut store = SqliteStore::in_memory().unwrap();
    store.record(&key, &result, None).unwrap();
    assert!(
        execute_cached(&ctx, &spec, Some(&mut store))
            .unwrap()
            .run
            .cached
    );
    for case in 0..4 {
        let mut bad = result.clone();
        let info = bad.opt.as_mut().unwrap().internal.as_mut().unwrap();
        match case {
            0 => info.fragment_completion = None,
            1 => info.fragment_completion.as_mut().unwrap().links.clear(),
            2 => info.fragment_completion.as_mut().unwrap().fragments = vec![vec![1, 2]],
            _ => info.fragment_completion.as_mut().unwrap().algorithm = "stale".into(),
        }
        store.record(&key, &bad, None).unwrap();
        let fresh = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
        assert!(!fresh.run.cached, "case {case}");
        assert_eq!(fresh.opt, result.opt);
    }
    let verified =
        execute_cached_verified(&ctx, &spec, &mut store, Verification::default()).unwrap();
    assert_eq!(
        serde_json::to_value(verified.cache_audit).unwrap()["outcome"],
        "matched"
    );
    ctx.cancel_token().cancel();
    assert!(execute_cached(&ctx, &spec, Some(&mut store)).is_err());
}

#[test]
fn two_methyl_fragments_reach_the_native_cartesian_ethane_minimum() {
    let mut spec = job();
    spec.mol.geom="C -0.80 0 0\nH -1.1633 1.027 0\nH -1.1633 -0.5135 0.8894\nH -1.1633 -0.5135 -0.8894\nC 0.80 0 0\nH 1.1633 0.5135 0.8894\nH 1.1633 -1.027 0\nH 1.1633 0.5135 -0.8894".into();
    spec.engine.opt.as_mut().unwrap().bonds =
        Some(vec![[1, 2], [1, 3], [1, 4], [5, 6], [5, 7], [5, 8]]);
    spec.engine.opt.as_mut().unwrap().fragment_completion = Some("distance".into());
    let internal = run(&Ctx::new(), &spec);
    let info = internal.opt.as_ref().unwrap().internal.as_ref().unwrap();
    assert_eq!(info.rank, 18);
    assert_eq!(
        info.fragment_completion.as_ref().unwrap().fragments,
        [vec![1, 2, 3, 4], vec![5, 6, 7, 8]]
    );
    assert_eq!(info.fragment_completion.as_ref().unwrap().links, [[1, 5]]);
    let opt = spec.engine.opt.as_mut().unwrap();
    opt.coordinates = None;
    opt.bonds = None;
    opt.fragment_completion = None;
    let cartesian = execute(&Ctx::new(), &spec).unwrap();
    assert_ne!(cartesian.status, Status::Fail, "{:?}", cartesian.error);
    // Same predeclared cross-optimizer energy gate as the H2/water checks.
    assert!((cartesian.energy.total - internal.energy.total).abs() < 1e-8);
}

#[test]
fn fragment_job_fields_are_bitwise_across_threads() {
    let reference = run(&Ctx::new(), &fragment_job());
    for threads in [1, 2, 8] {
        let result = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| run(&Ctx::new(), &fragment_job()));
        assert_eq!(result.opt, reference.opt);
        assert_eq!(result.gradient, reference.gradient);
        assert_eq!(
            result.energy.total.to_bits(),
            reference.energy.total.to_bits()
        );
    }
}
