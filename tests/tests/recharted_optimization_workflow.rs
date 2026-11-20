//! Periodic native chart resets through ordinary JobSpec, reports and cache.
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
fn job(geom: &str, bonds: &Value, held: &Value) -> JobSpec {
    JobSpec::from_json(&json!({"mol":{"geom":geom},"method":{"method":"RHF","basis":"STO-3G"},"task":{"prop":"optimize"},
        "engine":{"convergence":1e-11,"opt":{"coordinates":"internal","bonds":bonds,"constraints":held,"reset_interval":1,
        "max_force":1e-6,"rms_force":1e-6,"max_displacement":1e-5,"rms_displacement":1e-5}}}).to_string()).unwrap()
}
fn water() -> JobSpec {
    job(WATER, &json!([[1, 2], [1, 3]]), &json!([]))
}
fn hydrogen() -> JobSpec {
    job(
        "H 0 0 -0.45\nH 0 0 0.45",
        &json!([[1, 2]]),
        &json!([{"kind":"bond","atoms":[1,2],"value":1.1}]),
    )
}
fn run(ctx: &Ctx, spec: &JobSpec) -> CalcResult {
    let r = execute(ctx, spec).unwrap();
    assert_ne!(r.status, Status::Fail, "{:?}", r.error);
    assert!(r.opt.as_ref().unwrap().converged);
    assert_eq!(ctx.memory().used(), 0);
    r
}
fn warm(ctx: &Ctx, spec: &JobSpec, r: &CalcResult) {
    let mut store = SqliteStore::in_memory().unwrap();
    store.record(&CacheKey::of(spec).unwrap(), r, None).unwrap();
    let cached = execute_cached(ctx, spec, Some(&mut store)).unwrap();
    assert!(cached.run.cached);
    assert_eq!(cached.opt, r.opt);
    assert_eq!(cached.gradient, r.gradient);
}

#[test]
fn reset_controls_are_canonical_opt_in_and_preserve_absent_defaults() {
    let mut spec = water();
    let canonical = resolve(&spec).unwrap().spec;
    assert_eq!(resolve(&canonical).unwrap().spec, canonical);
    spec.engine.opt.as_mut().unwrap().bonds = Some(vec![[3, 1], [2, 1], [1, 2]]);
    assert_eq!(resolve(&spec).unwrap().spec, canonical);
    spec.engine.opt.as_mut().unwrap().reset_interval = Some(2);
    assert_ne!(
        resolve(&spec).unwrap().spec.content_hash().unwrap(),
        canonical.content_hash().unwrap()
    );
    spec.engine.opt.as_mut().unwrap().reset_interval = None;
    let old = resolve(&spec).unwrap().spec;
    assert_eq!(
        serde_json::to_value(&old).unwrap()["engine"]["opt"].get("reset_interval"),
        None
    );
    assert_eq!(resolve(&old).unwrap().spec, old);
    let mut null = serde_json::to_value(&spec).unwrap();
    null["engine"]["opt"]["reset_interval"] = Value::Null;
    assert_eq!(
        resolve(&serde_json::from_value(null).unwrap())
            .unwrap()
            .spec,
        old
    );
    let result = run(&Ctx::new(), &spec);
    assert!(result.opt.unwrap().internal.unwrap().chart_resets.is_none());
    for interval in [0, 10001] {
        spec.engine.opt.as_mut().unwrap().reset_interval = Some(interval);
        assert!(resolve(&spec).is_err());
    }
    spec = water();
    spec.task.prop = "energy".into();
    assert!(resolve(&spec).is_err());
    spec = water();
    let opt = spec.engine.opt.as_mut().unwrap();
    opt.coordinates = None;
    opt.bonds = None;
    assert!(resolve(&spec).is_err());
}

#[test]
fn recharted_water_matches_cartesian_and_has_reconstructible_checkpoints() {
    // Unchanged native comparison gates: 1e-8 Ha and 2e-4 Bohr.
    for constraints in [
        json!([]),
        json!([{"kind":"angle","atoms":[2,1,3],"value":100.0}]),
    ] {
        let spec = job(WATER, &json!([[1, 2], [1, 3]]), &constraints);
        let ctx = Ctx::new();
        let got = run(&ctx, &spec);
        warm(&ctx, &spec, &got);
        let opt = got.opt.as_ref().unwrap();
        let info = opt.internal.as_ref().unwrap();
        let resets = info.chart_resets.as_ref().unwrap();
        assert_eq!(resets.records.len(), opt.cycles - 1);
        assert!(!resets.records.is_empty());
        for (index, r) in resets.records.iter().enumerate() {
            assert_eq!(r.after_cycle, index + 1);
            assert_eq!(r.geometry.len(), 3);
            assert_eq!(r.to_rank, info.rank);
        }
        let wire = serde_json::to_string(&got).unwrap();
        let round: CalcResult = serde_json::from_str(&wire).unwrap();
        assert_eq!(round.opt, got.opt);
        let report = qemicore_common::report::markdown::render(&got).unwrap();
        assert!(report.contains("Periodic chart resets"));
        assert!(report.contains("Scalar energy-Hessian history"));
        let mut cart = spec.clone();
        let o = cart.engine.opt.as_mut().unwrap();
        o.coordinates = None;
        o.bonds = None;
        o.reset_interval = None;
        let reference = run(&ctx, &cart);
        assert!((got.energy.total - reference.energy.total).abs() < 1e-8);
        compare_lengths(&got, &reference);
    }
    let caps = qemicore_workflow::capabilities_document().unwrap();
    assert_eq!(
        caps["internal_optimization"]["chart_resets"]["cache_reconstructs_checkpoints"],
        true
    );
}
fn compare_lengths(a: &CalcResult, b: &CalcResult) {
    let lengths = |r: &CalcResult| {
        let p = &r.opt.as_ref().unwrap().geometry;
        [[0, 1], [1, 2], [0, 2]].map(|[i, j]| {
            (0..3)
                .map(|k| (p[i][k] - p[j][k]).powi(2))
                .sum::<f64>()
                .sqrt()
        })
    };
    for (a, b) in lengths(a).iter().zip(lengths(b)) {
        assert!((a - b).abs() < 2e-4, "{a} vs {b}");
    }
}

#[test]
fn framed_fragment_resets_keep_initial_links_and_support_constraints() {
    for held in [
        json!([]),
        json!([{"kind":"bond","atoms":[1,2],"value":1.2}]),
    ] {
        let mut spec = job("O 0.02 0 -1.24\nC 0 0 0\nO 0 0.015 1.16", &json!([]), &held);
        let o = spec.engine.opt.as_mut().unwrap();
        o.fragment_completion = Some("distance".into());
        o.linear_bends = Some("framed".into());
        let ctx = Ctx::new();
        let got = run(&ctx, &spec);
        warm(&ctx, &spec, &got);
        let info = got.opt.as_ref().unwrap().internal.as_ref().unwrap();
        let resets = info.chart_resets.as_ref().unwrap();
        assert!(!resets.records.is_empty());
        assert!(info.fragment_completion.is_some());
        assert!(info.linear_bends.is_some());
        assert_eq!(resets.final_coordinates.len(), info.primitives);
        assert!(
            qemicore_common::report::markdown::render(&got)
                .unwrap()
                .contains("Initial linear frames")
        );
        let mut cart = spec;
        let o = cart.engine.opt.as_mut().unwrap();
        o.coordinates = None;
        o.bonds = None;
        o.reset_interval = None;
        o.fragment_completion = None;
        o.linear_bends = None;
        let reference = run(&ctx, &cart);
        assert!((got.energy.total - reference.energy.total).abs() < 1e-8);
        compare_lengths(&got, &reference);
    }
}

#[test]
fn fully_held_zero_cycle_resets_are_empty_and_preserve_reaction_gradients() {
    let spec = hydrogen();
    let ctx = Ctx::new();
    let got = run(&ctx, &spec);
    warm(&ctx, &spec, &got);
    let opt = got.opt.as_ref().unwrap();
    let info = opt.internal.as_ref().unwrap();
    let resets = info.chart_resets.as_ref().unwrap();
    assert_eq!((opt.cycles, info.evaluations), (0, 1));
    assert!(resets.records.is_empty());
    assert!(info.constraints.as_ref().unwrap().initial_corrections > 0);
    assert!(
        got.gradient
            .as_ref()
            .unwrap()
            .components
            .iter()
            .flatten()
            .any(|v| v.abs() > 0.01)
    );
    assert_eq!(opt.energy_change.to_bits(), 0_f64.to_bits());
    assert!(opt.max_force < 1e-12);
}

#[test]
fn altered_reset_metadata_is_recomputed_and_full_audit_detects_plausible_geometry() {
    use qemicore_workflow::store::{audit::Verification, execute_cached_verified};
    let spec = water();
    let ctx = Ctx::new();
    let good = run(&ctx, &spec);
    let key = CacheKey::of(&spec).unwrap();
    let mut store = SqliteStore::in_memory().unwrap();
    for case in 0..12 {
        let mut bad = good.clone();
        let info = bad.opt.as_mut().unwrap().internal.as_mut().unwrap();
        let r = info.chart_resets.as_mut().unwrap();
        match case {
            0 => r.algorithm = "stale".into(),
            1 => r.interval += 1,
            2 => r.initial_rank += 1,
            3 => r.initial_primitives += 1,
            4 => r.records.clear(),
            5 => r.records[0].after_cycle += 1,
            6 => r.records[0].from_rank += 1,
            7 => r.records[0].to_primitives += 1,
            8 => r.records[0].geometry[0] = r.records[0].geometry[1],
            9 => r.final_coordinates.clear(),
            10 => info.algorithm = "native-periodic-rechart-energy-rfo-bfgs-v1".into(),
            _ => info.chart_resets = None,
        }
        store.record(&key, &bad, None).unwrap();
        let fresh = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
        assert!(!fresh.run.cached, "case {case}");
        assert_eq!(fresh.opt, good.opt);
    }
    let checked =
        execute_cached_verified(&ctx, &spec, &mut store, Verification::default()).unwrap();
    assert_eq!(
        serde_json::to_value(checked.cache_audit).unwrap()["outcome"],
        "matched"
    );
    let mut bad = good.clone();
    for p in &mut bad
        .opt
        .as_mut()
        .unwrap()
        .internal
        .as_mut()
        .unwrap()
        .chart_resets
        .as_mut()
        .unwrap()
        .records[0]
        .geometry
    {
        p[0] += 1e-4;
    }
    store.record(&key, &bad, None).unwrap();
    let cached = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
    assert!(cached.run.cached);
    let audited =
        execute_cached_verified(&ctx, &spec, &mut store, Verification::default()).unwrap();
    assert_eq!(audited.status, Status::Fail);
    assert_eq!(audited.cache_audit.unwrap().differing_fields, ["/opt"]);
}

#[test]
fn reset_admission_applies_to_exact_short_live_and_cancelled_warm_calls() {
    let spec = hydrogen();
    let needed = qemicore_workflow::plan(&spec, u64::MAX)
        .unwrap()
        .memory
        .required_bytes;
    let mut fixed = spec.clone();
    fixed.engine.opt.as_mut().unwrap().reset_interval = None;
    assert_eq!(
        needed
            - qemicore_workflow::plan(&fixed, u64::MAX)
                .unwrap()
                .memory
                .required_bytes,
        38 << 20
    );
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
fn reset_job_full_scientific_fields_are_bitwise_at_one_two_and_eight_threads() {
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
    for n in [2, 8] {
        let got = compute(n);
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
fn reset_cycle_limit_keeps_evaluated_geometry_for_restart() {
    use std::fmt::Write as _;
    let mut spec = water();
    spec.engine.opt.as_mut().unwrap().max_cycles = Some(2);
    let limited = execute(&Ctx::new(), &spec).unwrap();
    assert_eq!(limited.status, Status::Fail);
    let opt = limited.opt.as_ref().unwrap();
    assert_eq!(opt.cycles, 2);
    assert!(!opt.converged);
    assert_eq!(
        opt.internal
            .as_ref()
            .unwrap()
            .chart_resets
            .as_ref()
            .unwrap()
            .records
            .len(),
        1
    );
    let mut geometry = String::new();
    for (s, p) in opt.symbols.iter().zip(&opt.geometry) {
        writeln!(
            geometry,
            "{s} {} {} {}",
            p[0] * 0.529_177_210_903,
            p[1] * 0.529_177_210_903,
            p[2] * 0.529_177_210_903
        )
        .unwrap();
    }
    spec.mol.geom = geometry;
    spec.engine.opt.as_mut().unwrap().max_cycles = Some(100);
    let got = run(&Ctx::new(), &spec);
    assert!(got.energy.total <= limited.energy.total);
    warm(&Ctx::new(), &spec, &got);
}

#[test]
fn live_reset_cancellation_releases_checkpoint_and_native_workspace() {
    use qemicore_common::ctx::{Detail, Progress, ProgressSink};
    use std::sync::Arc;
    struct Sink(Ctx);
    impl ProgressSink for Sink {
        fn emit(&self, p: &Progress) {
            if matches!(p.detail, Detail::Enter) && p.stage.ends_with("chart_reset") {
                self.0.cancel_token().cancel();
            }
        }
    }
    let watcher = Ctx::new();
    let ctx = watcher.clone().with_progress(Arc::new(Sink(watcher)));
    let result = execute(&ctx, &water()).unwrap();
    assert_eq!(result.status, Status::Fail);
    assert!(matches!(
        result.error,
        Some(qemicore_common::QError::Cancelled { stage }) if stage.ends_with("chart_reset")
    ));
    assert!(ctx.check_cancelled().is_err());
    assert_eq!(ctx.memory().used(), 0);
}
