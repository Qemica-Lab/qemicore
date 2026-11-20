//! Standalone jobs for native constrained fixed-chart internal optimization.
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
use serde_json::{Value, json};

const WATER: &str = "O 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692";

fn job(geometry: &str, bonds: &Value, constraints: &Value) -> JobSpec {
    JobSpec::from_json(
        &json!({
            "mol":{"geom":geometry}, "method":{"method":"RHF","basis":"STO-3G"},
            "task":{"prop":"optimize"}, "engine":{"convergence":1e-11,
            "opt":{"coordinates":"internal","bonds":bonds,"constraints":constraints,
            "max_force":1e-6,"rms_force":1e-6,"max_displacement":1e-5,"rms_displacement":1e-5}}
        })
        .to_string(),
    )
    .unwrap()
}
fn diatomic() -> JobSpec {
    job(
        "H 0 0 -0.45\nH 0 0 0.45",
        &json!([[1, 2]]),
        &json!([{"kind":"bond","atoms":[1,2],"value":1.1}]),
    )
}
fn run(ctx: &Ctx, spec: &JobSpec) -> CalcResult {
    let result = execute(ctx, spec).unwrap();
    assert_ne!(result.status, Status::Fail, "{:?}", result.error);
    assert!(result.opt.as_ref().unwrap().converged);
    assert_eq!(ctx.memory().used(), 0);
    result
}
fn warm(ctx: &Ctx, spec: &JobSpec, result: &CalcResult) {
    let mut store = SqliteStore::in_memory().unwrap();
    store
        .record(&CacheKey::of(spec).unwrap(), result, None)
        .unwrap();
    let cached = execute_cached(ctx, spec, Some(&mut store)).unwrap();
    assert!(cached.run.cached);
    assert_eq!(cached.opt, result.opt);
    assert_eq!(cached.gradient, result.gradient);
}

#[test]
fn zero_cycle_feasible_start_preserves_raw_reaction_gradient_and_warm_cache() {
    let ctx = Ctx::new();
    let spec = diatomic();
    let result = run(&ctx, &spec);
    let opt = result.opt.as_ref().unwrap();
    let info = opt.internal.as_ref().unwrap();
    let held = info.constraints.as_ref().unwrap();
    assert_eq!(
        (opt.cycles, info.evaluations, info.accepted_corrections),
        (0, 1, 0)
    );
    assert_eq!(held.rank, 1);
    assert!(held.initial_corrections > 0);
    assert_eq!(opt.energy_change.to_bits(), 0_f64.to_bits());
    assert!((opt.initial_energy - result.energy.total).abs() < 1e-12);
    assert!((opt.constraints[0].value - 1.1).abs() < 1e-10);
    assert!(
        result
            .gradient
            .as_ref()
            .unwrap()
            .components
            .iter()
            .flatten()
            .any(|v| v.abs() > 0.01)
    );
    assert!(opt.max_force < 1e-12);
    let report = qemicore_common::report::markdown::render(&result).unwrap();
    assert!(report.contains("initial feasibility corrections"));
    assert!(report.contains("reported gradient remains raw"));
    warm(&ctx, &spec, &result);
    let json = serde_json::to_string(&result).unwrap();
    let roundtrip: CalcResult = serde_json::from_str(&json).unwrap();
    assert_eq!(roundtrip.opt, result.opt);
    let caps = qemicore_workflow::capabilities_document().unwrap();
    assert_eq!(caps["internal_optimization"]["constraints"], true);
    assert_eq!(
        caps["internal_optimization"]["constraint_details"]["analytic_rows"],
        true
    );
}

#[test]
fn held_job_identity_is_canonical_and_empty_constraints_retain_old_results() {
    let mut spec = diatomic();
    let resolved = resolve(&spec).unwrap().spec;
    assert_eq!(resolve(&resolved).unwrap().spec, resolved);
    spec.engine.opt.as_mut().unwrap().bonds = Some(vec![[2, 1], [1, 2]]);
    assert_eq!(
        resolve(&spec).unwrap().spec.content_hash().unwrap(),
        resolved.content_hash().unwrap()
    );
    let opt = spec.engine.opt.as_mut().unwrap();
    opt.constraints = None;
    let old = resolve(&spec).unwrap().spec;
    assert_ne!(
        old.content_hash().unwrap(),
        resolved.content_hash().unwrap()
    );
    spec.engine.opt.as_mut().unwrap().constraints = Some(vec![]);
    assert_eq!(resolve(&spec).unwrap().spec, old);
    let result = run(&Ctx::new(), &spec);
    assert!(
        result
            .opt
            .as_ref()
            .unwrap()
            .internal
            .as_ref()
            .unwrap()
            .constraints
            .is_none()
    );
    assert_eq!(
        serde_json::to_value(&result).unwrap()["opt"]["internal"].get("constraints"),
        None
    );
    let mut omitted = diatomic();
    omitted
        .engine
        .opt
        .as_mut()
        .unwrap()
        .constraints
        .as_mut()
        .unwrap()[0]
        .value = None;
    let explicit = resolve(&omitted).unwrap().spec;
    assert_eq!(resolve(&explicit).unwrap().spec, explicit);
    let frozen = run(&Ctx::new(), &omitted);
    assert_eq!(
        frozen
            .opt
            .as_ref()
            .unwrap()
            .internal
            .as_ref()
            .unwrap()
            .constraints
            .as_ref()
            .unwrap()
            .initial_corrections,
        0
    );
    warm(&Ctx::new(), &omitted, &frozen);
}

#[test]
fn held_water_jobs_match_cartesian_minima_and_analytic_force_cache() {
    // Retain the native comparison gates: 1e-8 Ha and 2e-4 Bohr.
    for held in [
        json!([{"kind":"bond","atoms":[1,2],"value":1.05}]),
        json!([{"kind":"angle","atoms":[2,1,3],"value":100.0}]),
        json!([{"kind":"bond","atoms":[2,3],"value":1.6}]),
    ] {
        let spec = job(WATER, &json!([[1, 2], [1, 3]]), &held);
        let ctx = Ctx::new();
        let got = run(&ctx, &spec);
        assert!(got.opt.as_ref().unwrap().cycles > 0);
        warm(&ctx, &spec, &got);
        let mut cartesian = spec;
        cartesian.engine.opt.as_mut().unwrap().coordinates = None;
        cartesian.engine.opt.as_mut().unwrap().bonds = None;
        let expected = run(&ctx, &cartesian);
        assert!((got.energy.total - expected.energy.total).abs() < 1e-8);
        // Bond lengths, not arbitrary rigid-body alignment.
        let lengths = |result: &CalcResult| {
            let p = &result.opt.as_ref().unwrap().geometry;
            [[0, 1], [0, 2], [1, 2]].map(|[a, b]| {
                (0..3)
                    .map(|k| (p[a][k] - p[b][k]).powi(2))
                    .sum::<f64>()
                    .sqrt()
            })
        };
        for (a, b) in lengths(&got).iter().zip(lengths(&expected)) {
            assert!((a - b).abs() < 2e-4, "{a} vs {b}");
        }
    }
}

#[test]
fn fully_held_torsion_and_framed_fragment_jobs_remain_standalone() {
    let torsion = job(
        "H 0 0 0\nH 0.8 0 0\nH 1.0 0.8 0\nH 1.2 0.8 0.8",
        &json!([[1, 2], [2, 3], [3, 4]]),
        &json!([{"kind":"bond","atoms":[1,2]}, {"kind":"bond","atoms":[2,3]}, {"kind":"bond","atoms":[3,4]},
            {"kind":"angle","atoms":[1,2,3]}, {"kind":"angle","atoms":[2,3,4]},
            {"kind":"dihedral","atoms":[1,2,3,4],"value":90.0}]),
    );
    let ctx = Ctx::new();
    let got = run(&ctx, &torsion);
    let opt = got.opt.as_ref().unwrap();
    assert_eq!(opt.cycles, 0);
    assert!((opt.constraints[5].value - 90.).abs() < 1e-8);
    warm(&ctx, &torsion, &got);
    let mut spec = job(
        "O 0 0 -1.24\nC 0 0 0\nO 0 0 1.16",
        &json!([]),
        &json!([{"kind":"bond","atoms":[1,2],"value":1.2},{"kind":"bond","atoms":[2,3],"value":1.2}]),
    );
    let opt = spec.engine.opt.as_mut().unwrap();
    opt.fragment_completion = Some("distance".into());
    opt.linear_bends = Some("framed".into());
    let got = run(&ctx, &spec);
    let info = got.opt.as_ref().unwrap().internal.as_ref().unwrap();
    assert!(info.fragment_completion.is_some());
    assert!(info.linear_bends.is_some());
    assert_eq!(info.constraints.as_ref().unwrap().rank, 2);
    warm(&ctx, &spec, &got);
}

#[test]
fn dependent_and_infeasible_constraints_are_refused_by_planning_and_execution() {
    for held in [
        json!([{"kind":"bond","atoms":[1,2]},{"kind":"bond","atoms":[2,1]}]),
        json!([{"kind":"bond","atoms":[1,2],"value":1.0},{"kind":"bond","atoms":[1,2],"value":1.1}]),
        json!([{"kind":"bond","atoms":[1,2],"value":1.0},{"kind":"bond","atoms":[1,3],"value":1.0},{"kind":"bond","atoms":[2,3],"value":3.0}]),
    ] {
        let spec = job(WATER, &json!([[1, 2], [1, 3]]), &held);
        assert!(qemicore_workflow::plan(&spec, u64::MAX).is_err());
        let ctx = Ctx::new();
        assert!(execute(&ctx, &spec).is_err());
        assert_eq!(ctx.memory().used(), 0);
        let mut store = SqliteStore::in_memory().unwrap();
        assert!(execute_cached(&ctx, &spec, Some(&mut store)).is_err());
    }
}

#[test]
fn constrained_cache_rejects_stale_metadata_and_geometry_and_passes_full_audit() {
    use qemicore_workflow::store::{audit::Verification, execute_cached_verified};
    let ctx = Ctx::new();
    let spec = diatomic();
    let good = run(&ctx, &spec);
    let key = CacheKey::of(&spec).unwrap();
    let mut store = SqliteStore::in_memory().unwrap();
    for case in 0..11 {
        let mut bad = good.clone();
        let opt = bad.opt.as_mut().unwrap();
        let info = opt.internal.as_mut().unwrap();
        match case {
            0 => info.constraints = None,
            1 => info.constraints.as_mut().unwrap().algorithm = "stale".into(),
            2 => info.constraints.as_mut().unwrap().rank += 1,
            3 => info.constraints.as_mut().unwrap().initial_corrections += 1,
            4 => info.algorithm = "native-fixed-chart-rfo-bfgs-v2".into(),
            5 => opt.constraints.clear(),
            6 => opt.constraints[0].value += 0.01,
            7 => opt.constraints[0].target += 0.01,
            8 => opt.geometry[0][2] += 0.01,
            9 => info.algorithm = "native-constrained-fixed-chart-rfo-bfgs-v1".into(),
            _ => opt.max_force = 0.1,
        }
        store.record(&key, &bad, None).unwrap();
        let fresh = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
        assert!(!fresh.run.cached, "case {case}");
        assert_eq!(fresh.opt, good.opt);
    }
    let audited =
        execute_cached_verified(&ctx, &spec, &mut store, Verification::default()).unwrap();
    assert_eq!(
        serde_json::to_value(audited.cache_audit).unwrap()["outcome"],
        "matched"
    );
}

#[test]
fn constrained_admission_checks_exact_short_live_and_cancelled_memory() {
    let spec = diatomic();
    let needed = qemicore_workflow::plan(&spec, u64::MAX)
        .unwrap()
        .memory
        .required_bytes;
    let ctx = Ctx::new().with_memory_limit(needed);
    let got = run(&ctx, &spec);
    warm(&ctx, &spec, &got);
    let mut store = SqliteStore::in_memory().unwrap();
    store
        .record(&CacheKey::of(&spec).unwrap(), &got, None)
        .unwrap();
    let short = Ctx::new().with_memory_limit(needed - 1);
    assert!(execute(&short, &spec).is_err());
    assert!(execute_cached(&short, &spec, Some(&mut store)).is_err());
    let live = qemicore_tensor::workspace::Reservation::new(&ctx, 1 << 20).unwrap();
    assert!(execute_cached(&ctx, &spec, Some(&mut store)).is_err());
    drop(live);
    ctx.cancel_token().cancel();
    assert!(execute_cached(&ctx, &spec, Some(&mut store)).is_err());
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn constrained_job_scientific_fields_are_bitwise_across_threads() {
    let spec = job(
        WATER,
        &json!([[1, 2], [1, 3]]),
        &json!([{"kind":"angle","atoms":[2,1,3],"value":100.0}]),
    );
    let compute = |threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| run(&Ctx::new(), &spec))
    };
    let reference = compute(1);
    for threads in [2, 8] {
        let got = compute(threads);
        assert_eq!(
            serde_json::to_string(&got.opt).unwrap(),
            serde_json::to_string(&reference.opt).unwrap()
        );
        assert_eq!(got.gradient, reference.gradient);
        assert_eq!(got.energy.total.to_bits(), reference.energy.total.to_bits());
        assert_eq!(got.run.id, reference.run.id);
    }
}

#[test]
fn constrained_cycle_limit_retains_feasible_restart_geometry() {
    use std::fmt::Write as _;
    let mut spec = job(
        WATER,
        &json!([[1, 2], [1, 3]]),
        &json!([{"kind":"bond","atoms":[1,2],"value":1.05}]),
    );
    spec.engine.opt.as_mut().unwrap().max_cycles = Some(1);
    let result = execute(&Ctx::new(), &spec).unwrap();
    assert_eq!(result.status, Status::Fail);
    let opt = result.opt.as_ref().unwrap();
    assert!(!opt.converged);
    assert_eq!(opt.cycles, 1);
    assert!((opt.constraints[0].value - 1.05).abs() < 1e-10);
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
    spec.engine.opt.as_mut().unwrap().max_cycles = Some(100);
    let got = run(&Ctx::new(), &spec);
    assert_eq!(
        got.opt
            .as_ref()
            .unwrap()
            .internal
            .as_ref()
            .unwrap()
            .constraints
            .as_ref()
            .unwrap()
            .initial_corrections,
        0
    );
    assert!(got.energy.total <= result.energy.total);
    warm(&Ctx::new(), &spec, &got);
}
