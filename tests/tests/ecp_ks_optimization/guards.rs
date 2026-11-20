use super::*;
use qemicore_common::ctx::{Detail, Progress, ProgressSink};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

#[test]
fn complete_native_gradient_and_journal_admission_covers_exact_short_and_hot_work() {
    let request = atom();
    let bytes = plan_with_ctx(&Ctx::new(), &request)
        .unwrap()
        .memory
        .required_bytes;
    let ctx = Ctx::new().with_memory_limit(bytes);
    let mut db = SqliteStore::in_memory().unwrap();
    checked(&store::execute_cached(&ctx, &request, Some(&mut db)).unwrap());
    assert!(
        store::execute_cached(&ctx, &request, Some(&mut db))
            .unwrap()
            .run
            .cached
    );
    let held = ctx.reserve_memory(1).unwrap();
    assert_eq!(
        store::execute_cached(&ctx, &request, Some(&mut db))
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
        execute(&short, &request).unwrap().error.unwrap().code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);
    let parent = Ctx::new().with_memory_limit(bytes);
    let observer = parent.clone();
    let work = parent.reserve_memory(bytes).unwrap();
    drop(parent);
    checked(&execute(&work, &request).unwrap());
    assert_eq!(work.memory().used(), 0);
    assert_eq!(observer.memory().used(), bytes);
    drop(work);
    assert_eq!(observer.memory().used(), 0);
    let mut large = request.clone();
    large.engine.opt.as_mut().unwrap().max_cycles = Some(256);
    let max = qemicore_opt::Settings {
        max_cycles: 256,
        ..Default::default()
    }
    .maximum_energy_gradient_evaluations()
    .unwrap();
    let min = qemicore_opt::Settings {
        max_cycles: 1,
        ..Default::default()
    }
    .maximum_energy_gradient_evaluations()
    .unwrap();
    assert_eq!(
        plan_with_ctx(&ctx, &large).unwrap().memory.required_bytes - bytes,
        (max - min) as u64 * 4096
    );
    // Fine unpruned molecular gradients dominate the cache floor. Optimization
    // must retain the same full native peak as a gradient, plus its own journal.
    let mut fine = job();
    // Keep all centres inside the reviewed scaled-displacement envelope;
    // this is a planning-only memory fixture, not a physical dimer assertion.
    fine.mol.geom = "Na 0 0 0\nH 1.85 0.1 -0.05\nNa 0 2 0\nH 1.85 2.1 -0.05".into();
    fine.engine.grid =
        Some(serde_json::from_value(json!({"preset":"fine","prune":false})).unwrap());
    let opt = plan_with_ctx(&Ctx::new(), &fine).unwrap();
    fine.task.prop = "gradient".into();
    fine.engine.opt = None;
    let gradient = plan_with_ctx(&Ctx::new(), &fine).unwrap();
    assert!(gradient.memory.required_bytes > 393 << 20);
    assert_eq!(
        opt.memory.required_bytes,
        gradient.memory.required_bytes.max(393 << 20) + (8 << 20) + min as u64 * 4096
    );
    assert_eq!(ctx.memory().used(), 0);
}

struct Watch {
    ctx: Ctx,
    cancel_cycle: bool,
    cycles: AtomicUsize,
    components: AtomicUsize,
}
impl ProgressSink for Watch {
    fn emit(&self, p: &Progress) {
        if matches!(p.detail, Detail::GradientComponent { .. }) {
            self.components.fetch_add(1, Ordering::SeqCst);
        }
        if matches!(p.detail, Detail::OptCycle { .. }) {
            self.cycles.fetch_add(1, Ordering::SeqCst);
            if self.cancel_cycle {
                self.ctx.cancel_token().cancel();
            }
        }
    }
}

#[test]
fn cache_replays_all_native_components_and_cancellation_after_nonzero_cycle_refunds() {
    let request = atom();
    let ctx = Ctx::new();
    let mut db = SqliteStore::in_memory().unwrap();
    let clean = store::execute_cached(&ctx, &request, Some(&mut db)).unwrap();
    checked(&clean);
    let sink = Arc::new(Watch {
        ctx: ctx.clone(),
        cancel_cycle: false,
        cycles: AtomicUsize::new(0),
        components: AtomicUsize::new(0),
    });
    let ctx = ctx.with_progress(sink.clone());
    let hot = store::execute_cached(&ctx, &request, Some(&mut db)).unwrap();
    assert!(hot.run.cached);
    assert_eq!(sink.components.load(Ordering::SeqCst), 6); // initial + independent final, three axes each
    let base = Ctx::new();
    let sink = Arc::new(Watch {
        ctx: base.clone(),
        cancel_cycle: true,
        cycles: AtomicUsize::new(0),
        components: AtomicUsize::new(0),
    });
    let ctx = base.with_progress(sink.clone());
    let request = job();
    let stopped = store::execute_cached(&ctx, &request, Some(&mut db)).unwrap();
    assert_eq!(stopped.status, Status::Fail);
    assert_eq!(stopped.error.unwrap().code(), "CANCELLED");
    assert!(sink.cycles.load(Ordering::SeqCst) > 0 && sink.components.load(Ordering::SeqCst) >= 12);
    assert!(
        db.lookup(&CacheKey::of(&request).unwrap())
            .unwrap()
            .is_none()
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn unsupported_controls_stale_routes_and_fe_metadata_never_fall_back() {
    let request = job();
    let base = serde_json::to_value(&request).unwrap();
    for opt in [
        json!({"coordinates":"internal"}),
        // `verify` is now the opt-in harmonic check; saddle controls stay refused.
        json!({"recompute_hessian":1}),
        json!({"max_cycles":257}),
        json!({"follow":0}),
        json!({"constraints":[{"kind":"bond","atoms":[1,3]}]}),
    ] {
        let mut bad = base.clone();
        bad["engine"]["opt"] = opt;
        let bad: JobSpec = serde_json::from_value(bad).unwrap();
        assert!(canonical_spec(&bad).is_err());
    }
    let mut bad = request.clone();
    bad.engine.convergence = Some(1e-10);
    assert!(canonical_spec(&bad).is_err());
    bad = request.clone();
    bad.engine.max_iterations = Some(255);
    assert!(canonical_spec(&bad).is_err());
    bad = request.clone();
    bad.task.step = Some(1e-4);
    assert!(canonical_spec(&bad).is_err());
    let mut prior = request.clone();
    prior.task.prop = "gradient".into();
    prior.engine.opt = None;
    bad = request.clone();
    bad.method.ecp = canonical_spec(&prior).unwrap().method.ecp;
    assert!(canonical_spec(&bad).is_err());
    bad = request;
    bad.mol.geom = "Fe 0 0 0".into();
    bad.mol.mult = 5;
    bad.method.method = "ECP-UKS".into();
    assert_eq!(
        plan_with_ctx(&Ctx::new(), &bad).unwrap_err().code(),
        "UNSUPPORTED"
    );
    assert_eq!(
        execute(&Ctx::new(), &bad).unwrap().error.unwrap().code(),
        "UNSUPPORTED"
    );
}
