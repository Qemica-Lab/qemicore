use super::*;
use qemicore_common::ctx::{Detail, Progress, ProgressSink};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

#[test]
fn complete_gradient_admission_applies_to_fresh_and_hot_cache_execution() {
    let job = request();
    let plan = plan_with_ctx(&Ctx::new(), &job).unwrap();
    let bytes = plan.memory.required_bytes;
    assert_native_quote(&job, GridSettings::coarse());
    // The existing 201-MiB public cache/replay floor dominates both coarse
    // jobs. A fine unpruned grid must expose the larger native gradient peak.
    let mut fine = job.clone();
    fine.engine.grid =
        Some(serde_json::from_value(json!({"preset":"fine", "prune":false})).unwrap());
    assert_native_quote(
        &fine,
        GridSettings {
            prune: false,
            ..GridSettings::fine()
        },
    );
    let mut energy = fine.clone();
    energy.task.prop = "energy".into();
    assert!(
        plan_with_ctx(&Ctx::new(), &fine)
            .unwrap()
            .memory
            .required_bytes
            > plan_with_ctx(&Ctx::new(), &energy)
                .unwrap()
                .memory
                .required_bytes
    );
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

fn assert_native_quote(job: &JobSpec, grid: GridSettings) {
    let ctx = Ctx::new();
    let mol = io::parse(&job.mol.geom, io::Format::Xyz, job.mol.charge, job.mol.mult).unwrap();
    let pair = ecp_library::build(&ctx, &job.method.basis, &mol).unwrap();
    let sites: Vec<_> = pair
        .potentials()
        .iter()
        .enumerate()
        .map(|(atom, potential)| Site { atom, potential })
        .collect();
    let mut controls = gradient::Settings::default();
    controls.energy.model.envelope.exponent_ratio = 65536;
    controls.energy.model.envelope.scaled_displacement = 256;
    let native = gradient::work_plan(
        &ctx,
        &mol,
        pair.basis(),
        &sites,
        controls,
        Spin::Restricted,
        grid,
    )
    .unwrap();
    assert_eq!(
        plan_with_ctx(&ctx, job).unwrap().memory.required_bytes,
        ((64 << 20) + native.memory_bytes).max(201 << 20)
    );
}

#[test]
fn unsupported_properties_controls_and_fe_metadata_remain_refused() {
    let job = request();
    for prop in ["saddle", "polarizability", "dotriacontapole", "frequency"] {
        let mut bad = job.clone();
        bad.task.prop = prop.into();
        assert!(canonical_spec(&bad).is_err());
    }
    let mut bad = job.clone();
    bad.engine.convergence = Some(1e-10);
    assert!(canonical_spec(&bad).is_err());
    bad = job.clone();
    bad.task.step = Some(1e-4);
    assert!(canonical_spec(&bad).is_err());
    bad = job.clone();
    bad.engine.max_iterations = Some(255);
    assert!(canonical_spec(&bad).is_err());
    bad = job.clone();
    bad.engine.level_shift = Some(-0.1);
    assert!(canonical_spec(&bad).is_err());
    bad = job.clone();
    bad.method.ecp = canonical_spec(&{
        let mut energy = job.clone();
        energy.task.prop = "energy".into();
        energy
    })
    .unwrap()
    .method
    .ecp;
    assert!(canonical_spec(&bad).is_err());
    bad = job;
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

struct Watch {
    ctx: Ctx,
    stop: bool,
    iterations: AtomicUsize,
    components: AtomicUsize,
}
impl ProgressSink for Watch {
    fn emit(&self, p: &Progress) {
        if matches!(p.detail, Detail::ScfIteration { .. }) {
            self.iterations.fetch_add(1, Ordering::SeqCst);
        }
        if matches!(p.detail, Detail::GradientComponent { .. }) {
            self.components.fetch_add(1, Ordering::SeqCst);
        }
        if self.stop
            && matches!(
                p.detail,
                Detail::GradientComponent {
                    atom: 1,
                    axis: 0,
                    ..
                }
            )
        {
            self.ctx.cancel_token().cancel();
        }
    }
}

#[test]
fn hot_cache_recomputes_every_gradient_and_late_cancel_preserves_cached_evidence() {
    let job = request();
    let key = CacheKey::of(&job).unwrap();
    let mut db = SqliteStore::in_memory().unwrap();
    let clean = store::execute_cached(&Ctx::new(), &job, Some(&mut db)).unwrap();
    passed(&clean);
    for stop in [false, true] {
        let base = Ctx::new();
        let sink = Arc::new(Watch {
            ctx: base.clone(),
            stop,
            iterations: AtomicUsize::new(0),
            components: AtomicUsize::new(0),
        });
        let ctx = base.with_progress(sink.clone());
        let got = store::execute_cached(&ctx, &job, Some(&mut db)).unwrap();
        assert!(sink.iterations.load(Ordering::SeqCst) > 0);
        if stop {
            assert_eq!(got.status, Status::Fail);
            assert_eq!(got.error.unwrap().code(), "CANCELLED");
            assert!(got.gradient.is_none() && got.ecp.is_none());
            assert_eq!(sink.components.load(Ordering::SeqCst), 4);
        } else {
            passed(&got);
            assert!(got.run.cached);
            assert_eq!(sink.components.load(Ordering::SeqCst), 6);
        }
        assert_eq!(ctx.memory().used(), 0);
        assert_eq!(db.lookup(&key).unwrap().unwrap().gradient, clean.gradient);
    }
}
