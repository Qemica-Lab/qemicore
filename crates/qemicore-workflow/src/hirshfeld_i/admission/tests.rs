use super::super::{
    HirshfeldISpec, Matrix, charges, charges_with_reference, settings, workspace_bytes,
};
use super::*;
use qemicore_common::ctx::{Detail, Progress, ProgressSink};
use std::sync::{Arc, Mutex};

struct Trace {
    parent: Ctx,
    events: Mutex<Vec<(String, u64)>>,
    cancel_at: Option<&'static str>,
}
impl ProgressSink for Trace {
    fn emit(&self, event: &Progress) {
        if matches!(event.detail, Detail::Enter) {
            self.events
                .lock()
                .unwrap()
                .push((event.stage.clone(), self.parent.memory().used()));
            if self.cancel_at.is_some_and(|s| event.stage.ends_with(s)) {
                self.parent.cancel_token().cancel();
            }
        }
    }
}
fn observed(parent: &Ctx, cancel_at: Option<&'static str>) -> (Ctx, Arc<Trace>) {
    let trace = Arc::new(Trace {
        parent: parent.clone(),
        events: Mutex::new(Vec::new()),
        cancel_at,
    });
    (parent.clone().with_progress(trace.clone()), trace)
}
fn fixture(xyz: &str, charge: i32, mult: u32, name: &str) -> (Molecule, BasisSet, Matrix<f64>) {
    let mol = qemicore_mol::io::xyz::parse(xyz, charge, mult).unwrap();
    let basis = BasisSet::build(name, &mol).unwrap();
    let mut controls = qemicore_scf::driver::ScfSettings::default();
    controls.stability.mode = qemicore_scf::stability::StabilityMode::Off;
    let density = if mult == 1 {
        qemicore_scf::rhf::run(
            &Ctx::new(),
            &mol,
            &basis,
            &qemicore_ints::MdEngine,
            controls,
        )
        .unwrap()
        .density
    } else {
        qemicore_scf::rohf::run(
            &Ctx::new(),
            &mol,
            &basis,
            &qemicore_ints::MdEngine,
            controls,
        )
        .unwrap()
        .density_total()
        .unwrap()
    };
    (mol, basis, density)
}

#[test]
fn preparation_and_execution_owners_enforce_exact_short_and_held_limits() {
    let (mol, basis, density) = fixture("1\nH\nH 0 0 0\n", 0, 2, "6-31G");
    let grid = GridSettings::default();
    let planning = Ctx::new();
    let prepared = prepare(&planning, &mol, &basis, grid).unwrap();
    let storage = planning.memory().used();
    let total = prepared.total().unwrap();
    assert_eq!(total, storage + prepared.execution.total);
    assert_eq!(prepared.plans.len(), 4);
    drop(prepared);
    assert_eq!(planning.memory().used(), 0);
    for (limit, preparation_seen) in [(storage - 1, false), (total - 1, true)] {
        let parent = Ctx::new().with_memory_limit(limit);
        let (ctx, trace) = observed(&parent, None);
        let error = charges(
            &ctx,
            &mol,
            &basis,
            &density,
            grid,
            HirshfeldISpec::default(),
        )
        .unwrap_err();
        assert_eq!(error.code(), "MEM_EXCEEDED");
        let events = trace.events.lock().unwrap();
        assert_eq!(
            events
                .iter()
                .any(|(s, _)| s.ends_with("hirshfeld-i/prepare")),
            preparation_seen
        );
        assert!(
            !events
                .iter()
                .any(|(s, _)| s.ends_with("evaluate") || s.ends_with("integrals"))
        );
        assert_eq!(parent.memory().used(), 0);
    }
    let parent = Ctx::new().with_memory_limit(total);
    let held = parent.reserve_memory(1).unwrap();
    assert_eq!(
        charges(
            &parent,
            &mol,
            &basis,
            &density,
            grid,
            HirshfeldISpec::default()
        )
        .unwrap_err()
        .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(parent.memory().used(), 1);
    drop(held);
    let (ctx, trace) = observed(&parent, None);
    let result = charges(
        &ctx,
        &mol,
        &basis,
        &density,
        grid,
        HirshfeldISpec::default(),
    )
    .unwrap();
    assert!(result.converged);
    let events = trace.events.lock().unwrap();
    assert!(
        events
            .iter()
            .any(|(s, used)| s.ends_with("hirshfeld-i/prepare") && *used == storage)
    );
    assert!(
        events
            .iter()
            .any(|(s, used)| s.ends_with("hirshfeld-i/evaluate") && *used == total)
    );
    for (_, used) in events
        .iter()
        .filter(|(s, _)| s.ends_with("hirshfeld-i/ion/evaluate"))
    {
        assert_eq!(*used, total);
    }
    assert_eq!(parent.memory().used(), 0);
}

#[test]
fn live_preparation_partition_and_ionic_cancellation_release_both_owners() {
    let (mol, basis, density) = fixture("1\nH\nH 0 0 0\n", 0, 2, "6-31G");
    let grid = GridSettings::default();
    let total = workspace_bytes(&Ctx::new(), &mol, &basis, grid).unwrap();
    for suffix in [
        "hirshfeld-i/prepare",
        "hirshfeld-i/evaluate",
        "hirshfeld-i/ion/evaluate",
    ] {
        let parent = Ctx::new().with_memory_limit(total);
        let (ctx, trace) = observed(&parent, Some(suffix));
        assert_eq!(
            charges(
                &ctx,
                &mol,
                &basis,
                &density,
                grid,
                HirshfeldISpec::default()
            )
            .unwrap_err()
            .code(),
            "CANCELLED"
        );
        assert!(
            trace
                .events
                .lock()
                .unwrap()
                .iter()
                .any(|(s, used)| s.ends_with(suffix) && *used > 0)
        );
        assert_eq!(parent.memory().used(), 0);
    }
}

#[test]
fn lazy_native_reference_replay_and_threads_keep_full_partition_bits() {
    for (xyz, charge, mult, name) in [
        ("1\nH\nH 0 0 0\n", 0, 2, "6-31G"),
        ("2\nHeH+\nHe 0 0 0\nH 0 0 0.77\n", 1, 1, "STO-3G"),
        (
            "3\nwater\nO 0 0 0\nH 0 0.75716 0.58626\nH 0 -0.75716 0.58626\n",
            0,
            1,
            "cc-pVDZ",
        ),
    ] {
        let (mol, basis, density) = fixture(xyz, charge, mult, name);
        let ctx = Ctx::new();
        let grid = GridSettings::default();
        // The quote grows with the workers of the pool it is taken in, so it
        // is taken in the widest pool run below, not in the ambient one,
        // which a host with fewer cores or RAYON_NUM_THREADS makes narrower.
        let widest = rayon::ThreadPoolBuilder::new()
            .num_threads(8)
            .build()
            .unwrap();
        let plan = widest.install(|| prepare(&ctx, &mol, &basis, grid).unwrap());
        let total = plan.total().unwrap();
        let available = plan.plans.len();
        // Original numerical body with on-demand construction, independently
        // of the new prepared-reference callback. Not a physical accuracy oracle.
        // Run in the pool the plan was quoted for: a wider ambient pool
        // would need more than the plan's execution allowance.
        let expected = widest
            .install(|| {
                charges_with_reference(
                    &ctx,
                    &mol,
                    &basis,
                    &density,
                    grid,
                    settings(HirshfeldISpec::default()).unwrap(),
                    &plan.execution,
                    |call, z, electrons| atomic::build(call, z, electrons, &basis.name),
                )
            })
            .unwrap();
        drop(plan);
        assert_eq!(ctx.memory().used(), 0);
        for threads in [1, 2, 8] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            let parent = Ctx::new().with_memory_limit(total);
            let (ctx, trace) = observed(&parent, None);
            let actual = pool
                .install(|| {
                    charges(
                        &ctx,
                        &mol,
                        &basis,
                        &density,
                        grid,
                        HirshfeldISpec::default(),
                    )
                })
                .unwrap();
            assert_eq!(
                serde_json::to_vec(&actual).unwrap(),
                serde_json::to_vec(&expected).unwrap()
            );
            let events = trace.events.lock().unwrap();
            let references = events
                .iter()
                .filter(|(s, _)| s.ends_with("hirshfeld-i/ion/evaluate"))
                .count();
            assert_eq!(references, actual.references.len());
            assert!(
                references < available,
                "unused integer ions must not be computed"
            );
            assert_eq!(parent.memory().used(), 0);
        }
    }
}

#[test]
fn cycle_limited_results_keep_native_unconverged_state() {
    let (mol, basis, density) = fixture("2\nHeH+\nHe 0 0 0\nH 0 0 0.77\n", 1, 1, "STO-3G");
    let ctx = Ctx::new();
    let grid = GridSettings::default();
    let controls = HirshfeldISpec {
        max_iterations: Some(1),
        convergence: Some(1e-16),
        mixing: Some(0.5),
    };
    let plan = prepare(&ctx, &mol, &basis, grid).unwrap();
    let expected = charges_with_reference(
        &ctx,
        &mol,
        &basis,
        &density,
        grid,
        settings(controls).unwrap(),
        &plan.execution,
        |call, z, electrons| atomic::build(call, z, electrons, &basis.name),
    )
    .unwrap();
    drop(plan);
    let actual = charges(&ctx, &mol, &basis, &density, grid, controls).unwrap();
    assert!(!actual.converged);
    assert_eq!(actual.iterations, 1);
    assert_eq!(
        serde_json::to_vec(&actual).unwrap(),
        serde_json::to_vec(&expected).unwrap()
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn preparation_quotes_cover_samples_and_refuse_invalid_or_overflowing_inputs() {
    let (mol, basis, _) = fixture("1\nH\nH 0 0 0\n", 0, 2, "6-31G");
    let ctx = Ctx::new();
    let grid = GridSettings::default();
    let plan = prepare(&ctx, &mol, &basis, grid).unwrap();
    assert_eq!(
        plan.execution.field,
        field::workspace_bytes::<f64>(basis.n_functions()).unwrap()
            + basis_eval::workspace_bytes(&ctx, &basis, 1, false).unwrap()
    );
    let total = plan.total().unwrap();
    drop(plan);
    assert!(workspace_bytes(&ctx, &mol, &basis, GridSettings::fine()).unwrap() > total);
    for long_name in [false, true] {
        let mut bad = basis.clone();
        if long_name {
            bad.name = "x".repeat(257);
        } else {
            bad.shells[0].exponents[0] *= 1.1;
        }
        assert!(prepare(&ctx, &mol, &bad, grid).is_err());
        assert_eq!(ctx.memory().used(), 0);
    }
    assert!(grid_bytes(usize::MAX, usize::MAX, grid).is_err());
    assert!(add(u64::MAX, 1).is_err());
    assert_eq!(range(1), [0, 3]);
    assert_eq!(range(19), [17, 21]);
    assert_eq!(range(20), [18, 22]);
    assert_eq!(range(35), [33, 36]);
    assert_eq!(range(36), [34, 36]);
    ctx.cancel_token().cancel();
    assert_eq!(
        workspace_bytes(&ctx, &mol, &basis, grid)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn nonfinite_arithmetic_and_unavailable_requested_ions_leave_no_owners() {
    let (mol, basis, mut density) = fixture("2\nH2\nH 0 0 0\nH 0 0 0.74\n", 0, 1, "6-31G");
    let grid = GridSettings::default();
    let total = workspace_bytes(&Ctx::new(), &mol, &basis, grid).unwrap();
    density = Matrix::identity(density.rows());
    for i in 0..density.rows() {
        density.set(i, i, f64::MAX);
    }
    let ctx = Ctx::new().with_memory_limit(total);
    assert!(
        charges(
            &ctx,
            &mol,
            &basis,
            &density,
            grid,
            HirshfeldISpec::default()
        )
        .is_err()
    );
    assert_eq!(ctx.memory().used(), 0);
    let (mol, basis, _) = fixture("1\nHe\nHe 0 0 0\n", 0, 1, "STO-3G");
    let density = Matrix::identity(1).axpy(2.0, &Matrix::identity(1)).unwrap();
    let total = workspace_bytes(&Ctx::new(), &mol, &basis, grid).unwrap();
    let ctx = Ctx::new().with_memory_limit(total);
    assert!(
        charges(
            &ctx,
            &mol,
            &basis,
            &density,
            grid,
            HirshfeldISpec::default()
        )
        .is_err()
    );
    assert_eq!(ctx.memory().used(), 0);
}
