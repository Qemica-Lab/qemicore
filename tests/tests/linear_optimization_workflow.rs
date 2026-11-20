//! Fixed linear-frame job identity, scientific results and cache provenance.
use qemicore_common::{
    ctx::Ctx,
    schema::{
        job::JobSpec,
        result::{CalcResult, InternalPrimitiveInfo, Status},
    },
};
use qemicore_workflow::{
    execute,
    settings::resolve,
    store::{CacheKey, ResultStore, SqliteStore, execute_cached},
};
use serde_json::json;

fn job(fragment: bool) -> JobSpec {
    JobSpec::from_json(
        &json!({
            "mol":{"geom":"O 0 0 -1.24\nC 0 0 0\nO 0 0 1.16"},
            "method":{"method":"RHF","basis":"STO-3G"},"task":{"prop":"optimize"},
            "engine":{"convergence":1e-11,"opt":{"coordinates":"internal",
                "bonds":if fragment {json!([])} else {json!([[1,2],[2,3]])},
                "fragment_completion":if fragment {"distance"} else {"none"},
                "linear_bends":"framed", "max_force":1e-6,"rms_force":1e-6,
                "max_displacement":1e-5,"rms_displacement":1e-5}}
        })
        .to_string(),
    )
    .unwrap()
}
fn run(ctx: &Ctx, spec: &JobSpec) -> CalcResult {
    let result = execute(ctx, spec).unwrap();
    assert_ne!(result.status, Status::Fail, "{:?}", result.error);
    assert!(result.opt.as_ref().unwrap().converged);
    assert_eq!(ctx.memory().used(), 0);
    result
}

#[test]
fn framed_controls_are_canonical_opt_in_and_do_not_change_defaults() {
    let mut spec = job(false);
    let canonical = resolve(&spec).unwrap().spec;
    assert_eq!(resolve(&canonical).unwrap().spec, canonical);
    spec.engine.opt.as_mut().unwrap().linear_bends = Some("FRAMED".into());
    assert_eq!(resolve(&spec).unwrap().spec, canonical);
    spec.mol.geom = "H 0 0 -0.45\nH 0 0 0.45".into();
    spec.engine.opt.as_mut().unwrap().bonds = Some(vec![[1, 2]]);
    let framed = resolve(&spec).unwrap().spec.content_hash().unwrap();
    spec.engine.opt.as_mut().unwrap().linear_bends = None;
    let old = resolve(&spec).unwrap().spec;
    assert_ne!(old.content_hash().unwrap(), framed);
    spec.engine.opt.as_mut().unwrap().linear_bends = Some("NONE".into());
    assert_eq!(resolve(&spec).unwrap().spec, old);
    assert!(
        serde_json::to_value(&old).unwrap()["engine"]["opt"]
            .get("linear_bends")
            .is_none()
    );
    for case in 0..4 {
        let mut bad = job(false);
        match case {
            0 => bad.engine.opt.as_mut().unwrap().linear_bends = Some("auto".into()),
            1 => {
                let opt = bad.engine.opt.as_mut().unwrap();
                opt.coordinates = None;
                opt.bonds = None;
            }
            2 => bad.task.prop = "saddle".into(),
            _ => bad.engine.opt.as_mut().unwrap().linear_bends = None,
        }
        assert!(
            qemicore_workflow::plan(&bad, u64::MAX).is_err(),
            "case {case}"
        );
    }
    let caps = qemicore_workflow::capabilities_document().unwrap();
    assert_eq!(caps["internal_optimization"]["linear_bends"], true);
    assert_eq!(
        caps["internal_optimization"]["linear_bend_details"]["fixed_at_start"],
        true
    );
}

#[test]
fn linear_job_and_fragment_completion_match_the_native_cartesian_minimum() {
    let ctx = Ctx::new();
    let result = run(&ctx, &job(false));
    let info = result.opt.as_ref().unwrap().internal.as_ref().unwrap();
    assert_eq!((info.primitives, info.rank), (7, 6));
    let frames = info.linear_bends.as_ref().unwrap();
    assert_eq!(
        (frames.initial_non_rigid, frames.initial_rotational_gauge),
        (4, 2)
    );
    assert_eq!(
        (frames.final_non_rigid, frames.final_rotational_gauge),
        (4, 2)
    );
    assert_eq!(frames.coordinates.len(), 7);
    assert!(
        frames
            .coordinates
            .contains(&InternalPrimitiveInfo::AxialBend {
                atoms: [1, 2, 3],
                axis: 0,
                component: 0
            })
    );
    assert_eq!(
        frames
            .coordinates
            .iter()
            .filter(|p| matches!(p, InternalPrimitiveInfo::Direction { .. }))
            .count(),
        3
    );
    assert!(
        qemicore_common::report::markdown::render(&result)
            .unwrap()
            .contains("not vibrational modes")
    );
    let completed = run(&ctx, &job(true));
    assert_eq!(
        completed.energy.total.to_bits(),
        result.energy.total.to_bits()
    );
    assert_eq!(completed.gradient, result.gradient);
    assert_eq!(
        completed.opt.as_ref().unwrap().geometry,
        result.opt.as_ref().unwrap().geometry
    );
    let ci = completed.opt.as_ref().unwrap().internal.as_ref().unwrap();
    assert_eq!(ci.linear_bends, info.linear_bends);
    let links = ci.fragment_completion.as_ref().unwrap();
    assert_eq!(
        links.algorithm,
        qemicore_opt::internal::fragments::FRAMED_ALGORITHM
    );
    assert_eq!(links.links, [[1, 2], [2, 3]]);
    assert_eq!(links.fragments, [vec![1], vec![2], vec![3]]);
    let mut cartesian = job(false);
    let opt = cartesian.engine.opt.as_mut().unwrap();
    opt.coordinates = None;
    opt.bonds = None;
    opt.linear_bends = None;
    let cartesian = run(&ctx, &cartesian);
    assert!((result.energy.total - cartesian.energy.total).abs() < 1e-8);
    for result_geometry in [&result, &completed] {
        for [a, b] in [[0, 1], [1, 2]] {
            let distance = |r: &CalcResult| {
                let g = &r.opt.as_ref().unwrap().geometry;
                (0..3)
                    .map(|i| (g[a][i] - g[b][i]).powi(2))
                    .sum::<f64>()
                    .sqrt()
            };
            assert!((distance(result_geometry) - distance(&cartesian)).abs() < 2e-4);
        }
    }
}

#[test]
fn fixed_frame_cache_metadata_is_reconstructed_and_audited() {
    use qemicore_workflow::store::{audit::Verification, execute_cached_verified};
    let spec = job(true);
    let ctx = Ctx::new();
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
    for case in 0..8 {
        let mut bad = result.clone();
        let info = bad.opt.as_mut().unwrap().internal.as_mut().unwrap();
        match case {
            0 => info.linear_bends = None,
            1 => info.linear_bends.as_mut().unwrap().algorithm = "stale".into(),
            2 => info
                .linear_bends
                .as_mut()
                .unwrap()
                .coordinates
                .pop()
                .map(|_| ())
                .unwrap(),
            3 => info.linear_bends.as_mut().unwrap().initial_non_rigid += 1,
            4 => info.linear_bends.as_mut().unwrap().final_rotational_gauge += 1,
            5 => info.fragment_completion.as_mut().unwrap().algorithm = "stale".into(),
            6 => info.algorithm = "native-framed-linear-rfo-bfgs-v1".into(),
            _ => {
                info.linear_bends.as_mut().unwrap().coordinates[0] =
                    InternalPrimitiveInfo::Direction {
                        atoms: [1, 3],
                        axis: 1,
                    }
            }
        }
        store.record(&key, &bad, None).unwrap();
        let fresh = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
        assert!(!fresh.run.cached, "case {case}");
        assert_eq!(fresh.opt, result.opt);
    }
    let audit = execute_cached_verified(&ctx, &spec, &mut store, Verification::default()).unwrap();
    assert_eq!(
        serde_json::to_value(audit.cache_audit).unwrap()["outcome"],
        "matched"
    );
}

#[test]
fn framed_admission_honors_exact_short_live_and_cancelled_budgets() {
    let spec = job(true);
    let needed = qemicore_workflow::plan(&spec, u64::MAX)
        .unwrap()
        .memory
        .required_bytes;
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
    assert!(execute_cached(&ctx, &spec, Some(&mut store)).is_err());
    drop(live);
    ctx.cancel_token().cancel();
    assert!(execute_cached(&ctx, &spec, Some(&mut store)).is_err());
}

#[test]
fn framed_job_fields_are_bitwise_across_threads() {
    let reference = run(&Ctx::new(), &job(true));
    for threads in [1, 2, 8] {
        let got = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| run(&Ctx::new(), &job(true)));
        assert_eq!(
            serde_json::to_string(&got.opt).unwrap(),
            serde_json::to_string(&reference.opt).unwrap()
        );
        assert_eq!(
            serde_json::to_string(&got.gradient).unwrap(),
            serde_json::to_string(&reference.gradient).unwrap()
        );
        assert_eq!(got.energy.total.to_bits(), reference.energy.total.to_bits());
    }
}

#[test]
fn framed_request_without_linear_angles_retains_provenance_and_scalar_results() {
    let mut spec = job(false);
    spec.mol.geom = "H 0 0 -0.45\nH 0 0 0.45".into();
    spec.engine.opt.as_mut().unwrap().bonds = Some(vec![[1, 2]]);
    let got = run(&Ctx::new(), &spec);
    let frames = got
        .opt
        .as_ref()
        .unwrap()
        .internal
        .as_ref()
        .unwrap()
        .linear_bends
        .as_ref()
        .unwrap();
    assert_eq!((frames.initial_non_rigid, frames.final_non_rigid), (1, 1));
    assert_eq!(
        (
            frames.initial_rotational_gauge,
            frames.final_rotational_gauge
        ),
        (0, 0)
    );
    spec.engine.opt.as_mut().unwrap().linear_bends = None;
    let old = run(&Ctx::new(), &spec);
    assert_eq!(got.energy.total.to_bits(), old.energy.total.to_bits());
    assert_eq!(got.gradient, old.gradient);
    assert!(
        old.opt
            .as_ref()
            .unwrap()
            .internal
            .as_ref()
            .unwrap()
            .linear_bends
            .is_none()
    );
}

#[test]
fn bent_start_retains_its_initial_chart_in_a_warm_cache() {
    let mut spec = job(false);
    spec.mol.geom = "O 0.02 0 -1.24\nC 0 0 0\nO 0 0.015 1.16".into();
    let ctx = Ctx::new();
    let got = run(&ctx, &spec);
    let info = got.opt.as_ref().unwrap().internal.as_ref().unwrap();
    let frames = info.linear_bends.as_ref().unwrap();
    assert_eq!(
        (frames.initial_non_rigid, frames.initial_rotational_gauge),
        (3, 3)
    );
    assert_eq!(
        frames.final_non_rigid + frames.final_rotational_gauge,
        info.rank
    );
    let mut store = SqliteStore::in_memory().unwrap();
    store
        .record(&CacheKey::of(&spec).unwrap(), &got, None)
        .unwrap();
    let cached = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
    assert!(cached.run.cached);
    assert_eq!(cached.opt, got.opt);
}
