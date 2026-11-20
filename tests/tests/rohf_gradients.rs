//! Native ordinary ROHF gradient jobs and every dispatch boundary.
use qemicore_common::{
    ctx::Ctx,
    schema::{
        job::{JobSpec, OptSpec},
        result::{CalcResult, Status},
    },
};
use qemicore_workflow::{
    execute, plan,
    settings::resolve,
    store::{CacheKey, ResultStore, SqliteStore, execute_cached},
};
use serde_json::json;

fn job(geom: &str, charge: i32, mult: u32) -> JobSpec {
    JobSpec::from_json(
        &json!({
            "mol":{"geom":geom,"charge":charge,"mult":mult},
            "method":{"method":"ROHF","basis":"STO-3G"},"task":{"prop":"gradient"},
            "engine":{"convergence":1e-11,"max_iterations":200,"stability":{"mode":"off"}}
        })
        .to_string(),
    )
    .unwrap()
}
fn radical() -> JobSpec {
    job("Li 0.1 -0.2 0.3\nH 1.16 0.12 1.31", 1, 2)
}
fn run(ctx: &Ctx, spec: &JobSpec) -> CalcResult {
    let r = execute(ctx, spec).unwrap();
    assert_ne!(r.status, Status::Fail, "{:?}", r.error);
    assert_eq!(ctx.memory().used(), 0);
    r
}
fn components(r: &CalcResult) -> Vec<f64> {
    r.gradient
        .as_ref()
        .unwrap()
        .components
        .iter()
        .flatten()
        .copied()
        .collect()
}
fn close(a: &[f64], b: &[f64], tolerance: f64) {
    assert_eq!(a.len(), b.len());
    for (&x, &y) in a.iter().zip(b) {
        assert!((x - y).abs() < tolerance, "{x} != {y}, gate {tolerance}");
    }
}

#[test]
fn dense_and_direct_gradients_match_two_independent_energy_difference_steps() {
    for spec in vec![
        radical(),
        job("O 0 0 0\nH 0.758 0 0.586\nH -0.7 0.1 0.6", 1, 2),
    ]
    .into_boxed_slice()
    {
        let a = run(&Ctx::new(), &spec);
        assert_eq!(a.gradient.as_ref().unwrap().method, "analytic");
        assert!(a.gradient.as_ref().unwrap().step.is_none());
        for fock in ["dense", "direct"] {
            let mut explicit = spec.clone();
            explicit.engine.fock = Some(fock.into());
            let b = run(&Ctx::new(), &explicit);
            close(&components(&a), &components(&b), 2e-8);
            for step in [2e-4, 1e-4] {
                explicit.task.step = Some(step);
                let finite = run(&Ctx::new(), &explicit);
                assert_eq!(
                    finite.gradient.as_ref().unwrap().method,
                    "finite-difference"
                );
                assert_eq!(finite.gradient.as_ref().unwrap().step, Some(step));
                close(&components(&b), &components(&finite), 2e-6);
            }
        }
    }
}

#[test]
fn default_controls_spin_limits_and_pure_f_shell_jobs() {
    for (geom, charge, mult, comparison) in [
        ("H 0 0 0\nH 0 0 0.74", 0, 1, "RHF"),
        ("H 0 0 0\nH 0.1 0 1.1", 1, 2, "UHF"),
        ("H 0 0 0\nH 0.1 0 1.1", 0, 3, "UHF"),
    ] {
        let mut spec = job(geom, charge, mult);
        let a = run(&Ctx::new(), &spec);
        spec.method.method = comparison.into();
        let b = run(&Ctx::new(), &spec);
        close(&components(&a), &components(&b), 2e-8);
    }
    let mut spec = radical();
    spec.engine.convergence = None;
    spec.engine.max_iterations = None;
    spec.engine.stability = None;
    let default = run(&Ctx::new(), &spec);
    close(
        &components(&default),
        &components(&run(&Ctx::new(), &radical())),
        2e-6,
    );
    let mut atom = job("H 0 0 0", 0, 2);
    atom.method.basis = "cc-pVQZ".into();
    atom.engine.fock = Some("direct".into());
    let r = run(&Ctx::new(), &atom);
    close(&components(&r), &[0.; 3], 2e-10);
}

#[test]
fn fitted_rohf_remains_numerical_with_distinct_canonical_identity() {
    let mut spec = job("H 0 0 0\nH 0.1 0 1.1", 1, 2);
    spec.engine.fock = Some("df".into());
    let resolved = resolve(&spec).unwrap();
    assert!(resolved.step.is_some());
    assert_eq!(resolve(&resolved.spec).unwrap().spec, resolved.spec);
    let a = run(&Ctx::new(), &spec);
    assert_eq!(a.gradient.as_ref().unwrap().method, "finite-difference");
    assert_eq!(a.gradient.as_ref().unwrap().step, resolved.step);
    spec.task.step = resolved.step;
    assert_eq!(
        CacheKey::of(&spec).unwrap(),
        CacheKey::of(&resolved.spec).unwrap()
    );
    spec.engine.fock = Some("dense".into());
    spec.task.step = None;
    assert_ne!(
        CacheKey::of(&spec).unwrap(),
        CacheKey::of(&resolved.spec).unwrap()
    );
}

#[test]
fn exact_admission_short_refusal_and_one_two_eight_thread_bits() {
    let spec = radical();
    let planned = plan(&spec, u64::MAX).unwrap();
    let bytes = planned.memory.required_bytes;
    assert!(bytes > planned.memory.dense_bytes);
    let ctx = Ctx::new().with_memory_limit(bytes);
    let a = run(&ctx, &spec);
    assert_eq!(a.run.id, planned.run_id);
    let short = Ctx::new().with_memory_limit(bytes - 1);
    let failed = execute(&short, &spec).unwrap();
    assert_eq!(failed.status, Status::Fail);
    assert_eq!(failed.error.unwrap().code(), "MEM_EXCEEDED");
    assert_eq!(short.memory().used(), 0);
    for threads in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let b = pool.install(|| run(&Ctx::new().with_memory_limit(bytes), &spec));
        assert_eq!(
            components(&a)
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>(),
            components(&b)
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>()
        );
    }
}

#[test]
fn cache_reuse_stale_gradient_rejection_and_short_hit_refusal() {
    let spec = radical();
    let ctx = Ctx::new();
    let mut store = SqliteStore::in_memory().unwrap();
    let a = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
    assert_ne!(a.status, Status::Fail, "{:?}", a.error);
    assert!(
        execute_cached(&ctx, &spec, Some(&mut store))
            .unwrap()
            .run
            .cached
    );
    for case in 0..4 {
        let mut stale = a.clone();
        match case {
            0 => stale.gradient.as_mut().unwrap().method = "finite-difference".into(),
            1 => stale.gradient.as_mut().unwrap().step = Some(0.001),
            2 => {
                stale.gradient.as_mut().unwrap().components.pop();
            }
            _ => stale.gradient = None,
        }
        store
            .record(&CacheKey::of(&spec).unwrap(), &stale, None)
            .unwrap();
        let fresh = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
        assert!(!fresh.run.cached);
        assert_eq!(fresh.gradient, a.gradient);
    }
    let bytes = plan(&spec, u64::MAX).unwrap().memory.required_bytes;
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert!(execute_cached(&short, &spec, Some(&mut store)).is_err());
    assert_eq!(short.memory().used(), 0);
}

#[test]
fn projected_references_are_refused_and_live_cancellation_releases_storage() {
    use qemicore_common::ctx::{Detail, Progress, ProgressSink};
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    struct Watch {
        ctx: Ctx,
        iterations: AtomicUsize,
        cancel: bool,
    }
    impl ProgressSink for Watch {
        fn emit(&self, p: &Progress) {
            if matches!(p.detail, Detail::ScfIteration { .. }) {
                self.iterations.fetch_add(1, Ordering::Relaxed);
            }
            if self.cancel
                && matches!(p.detail, Detail::Enter)
                && p.stage.ends_with("gradient/analytic-rohf")
            {
                assert!(self.ctx.memory().used() > 0);
                self.ctx.cancel_token().cancel();
            }
        }
    }
    let mut spec = job("H 0 0 0\nH 0 0 0.74", 0, 1);
    spec.engine.linear_dependency_threshold = Some(0.9);
    let base = Ctx::new();
    let watch = Arc::new(Watch {
        ctx: base.clone(),
        iterations: AtomicUsize::new(0),
        cancel: false,
    });
    let r = execute(&base.with_progress(watch.clone()), &spec).unwrap();
    assert_eq!(r.status, Status::Fail);
    assert!(r.error.unwrap().to_string().contains("projected overlap"));
    assert_eq!(watch.iterations.load(Ordering::Relaxed), 0);
    assert_eq!(watch.ctx.memory().used(), 0);
    // The user can explicitly select differences of the projected model.
    spec.task.step = Some(1e-4);
    let r = run(&Ctx::new(), &spec);
    assert_eq!(r.gradient.as_ref().unwrap().method, "finite-difference");
    for prop in [
        "gradient",
        "optimize",
        "frequencies",
        "saddle",
        "irc",
        "neb",
    ] {
        let base = Ctx::new();
        let watch = Arc::new(Watch {
            ctx: base.clone(),
            iterations: AtomicUsize::new(0),
            cancel: true,
        });
        let mut spec = job("H 0 0 0\nH 0 0 1.1", 1, 2);
        spec.task.prop = prop.into();
        if prop == "neb" {
            let mut product = spec.mol.clone();
            product.geom = "H 0 0 0\nH 0 0 1.3".into();
            spec.product = Some(product);
        }
        let r = execute(&base.with_progress(watch.clone()), &spec).unwrap();
        assert_eq!(r.status, Status::Fail, "{prop}");
        assert_eq!(r.error.unwrap().code(), "CANCELLED", "{prop}");
        assert!(watch.iterations.load(Ordering::Relaxed) > 0, "{prop}");
        assert_eq!(watch.ctx.memory().used(), 0, "{prop}");
    }
}

#[test]
fn optimization_and_numerical_hessian_consume_analytic_rohf_gradients() {
    let mut spec = job("H 0 0 0\nH 0 0 1.2", 1, 2);
    spec.task.prop = "optimize".into();
    // Compare stationary energies, not endpoints within loose default force tolerances.
    spec.engine.opt = Some(OptSpec {
        max_force: Some(1e-7),
        rms_force: Some(1e-7),
        max_displacement: Some(1e-6),
        rms_displacement: Some(1e-6),
        ..OptSpec::default()
    });
    let analytic = run(&Ctx::new(), &spec);
    assert!(analytic.opt.as_ref().unwrap().converged);
    assert!(analytic.gradient.as_ref().unwrap().max_component < 1e-7);
    assert_eq!(analytic.gradient.as_ref().unwrap().method, "analytic");
    let mut internal = serde_json::to_value(&spec).unwrap();
    internal["engine"]["opt"]["coordinates"] = json!("internal");
    internal["engine"]["opt"]["bonds"] = json!([[1, 2]]);
    let internal = run(
        &Ctx::new(),
        &JobSpec::from_json(&internal.to_string()).unwrap(),
    );
    assert!(internal.opt.as_ref().unwrap().converged);
    assert!(internal.gradient.as_ref().unwrap().max_component < 1e-7);
    assert!(internal.opt.as_ref().unwrap().internal.is_some());
    assert_eq!(internal.gradient.as_ref().unwrap().method, "analytic");
    assert!(
        (analytic.energy.scf - internal.energy.scf).abs() < 2e-8,
        "Cartesian {} vs internal {} Ha",
        analytic.energy.scf,
        internal.energy.scf
    );
    spec.task.step = Some(1e-4);
    let numerical = run(&Ctx::new(), &spec);
    assert!(numerical.opt.as_ref().unwrap().converged);
    assert!(numerical.gradient.as_ref().unwrap().max_component < 1e-7);
    assert!((analytic.energy.scf - numerical.energy.scf).abs() < 2e-8);
    spec.task.prop = "frequencies".into();
    spec.engine.opt = None;
    spec.task.step = None;
    let analytic = run(&Ctx::new(), &spec);
    spec.task.step = Some(1e-4);
    let numerical = run(&Ctx::new(), &spec);
    close(
        &analytic.freq.unwrap().wavenumbers,
        &numerical.freq.unwrap().wavenumbers,
        0.1,
    );
}
