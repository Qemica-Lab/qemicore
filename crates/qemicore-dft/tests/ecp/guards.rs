use super::*;
use qemicore_dft::{
    functional::{Density, Value},
    xc::sampled,
};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

struct Null {
    calls: Arc<[AtomicUsize; 3]>,
}
impl Functional for Null {
    fn name(&self) -> &'static str {
        self.calls[0].fetch_add(1, Ordering::SeqCst);
        "null-XC/full-exchange"
    }
    fn exact_exchange(&self) -> f64 {
        self.calls[1].fetch_add(1, Ordering::SeqCst);
        1.
    }
    fn needs_gradient(&self) -> bool {
        self.calls[2].fetch_add(1, Ordering::SeqCst);
        false
    }
    fn evaluate(&self, _: &Density) -> Value {
        Value::default()
    }
}

#[test]
fn null_xc_preserves_hf_bits_and_functional_metadata_is_captured_once() {
    let ctx = Ctx::new();
    for which in [0, 2] {
        let mol = molecule(which);
        let pair = ecp_library::build(&ctx, "LANL2DZ+6-31G", &mol).unwrap();
        let sites = sites(pair.potentials());
        let spin = if which == 0 {
            Spin::Unrestricted
        } else {
            Spin::Restricted
        };
        let calls = Arc::new(std::array::from_fn(|_| AtomicUsize::new(0)));
        let got = ecp::run(
            &ctx,
            &mol,
            pair.basis(),
            &sites,
            model(),
            spin,
            Box::new(Null {
                calls: calls.clone(),
            }),
            GridSettings::coarse(),
        )
        .unwrap();
        let expected = if spin == Spin::Restricted {
            extended::run_rhf(&ctx, &mol, pair.basis(), &sites, model().model)
                .unwrap()
                .result
                .scf
                .energy_total
        } else {
            extended::run_uhf(&ctx, &mol, pair.basis(), &sites, model().model)
                .unwrap()
                .result
                .energy_total()
        };
        assert_eq!(got.state.energy_total().to_bits(), expected.to_bits());
        assert_eq!(got.xc_energy.to_bits(), 0_f64.to_bits());
        for call in calls.iter() {
            assert_eq!(call.load(Ordering::SeqCst), 1);
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn exact_short_occupied_and_ancestor_budgets_retain_only_output() {
    let input = Ctx::new();
    let mol = molecule(2);
    let pair = ecp_library::build(&input, "LANL2DZ+6-31G", &mol).unwrap();
    let sites = sites(pair.potentials());
    let grid = GridSettings::coarse();
    let plan = ecp::work_plan(
        &input,
        &mol,
        pair.basis(),
        &sites,
        model(),
        Spin::Restricted,
        grid,
    )
    .unwrap();
    for shortage in [0, 1] {
        let ctx = Ctx::new().with_memory_limit(plan.memory_bytes - shortage);
        let got = ecp::run(
            &ctx,
            &mol,
            pair.basis(),
            &sites,
            model(),
            Spin::Restricted,
            Box::new(Pbe0),
            grid,
        );
        if shortage == 0 {
            let got = got.unwrap();
            assert_eq!(ctx.memory().used(), plan.native.result_bytes);
            drop(got);
        } else {
            assert_eq!(got.unwrap_err().code(), "MEM_EXCEEDED");
        }
        assert_eq!(ctx.memory().used(), 0);
    }
    let parent = Ctx::new().with_memory_limit(plan.memory_bytes);
    let occupied = parent.reserve_memory(1).unwrap();
    assert_eq!(
        ecp::run(
            &parent,
            &mol,
            pair.basis(),
            &sites,
            model(),
            Spin::Restricted,
            Box::new(Pbe),
            grid
        )
        .unwrap_err()
        .code(),
        "MEM_EXCEEDED"
    );
    drop(occupied);
    let observer = parent.clone();
    let work = parent.reserve_memory(plan.memory_bytes).unwrap();
    drop(parent);
    let got = ecp::run(
        &work,
        &mol,
        pair.basis(),
        &sites,
        model(),
        Spin::Restricted,
        Box::new(Pbe0),
        grid,
    )
    .unwrap();
    assert_eq!(observer.memory().used(), plan.memory_bytes);
    assert_eq!(work.memory().used(), plan.native.result_bytes);
    drop(got);
    assert_eq!(work.memory().used(), 0);
    drop(work);
    assert_eq!(observer.memory().used(), 0);
}

/// Paired iron has reviewed grid data since the grid reached krypton
/// (2026-10-20): it is planned like any admitted atom.
/// The grid's own refusal past krypton is in the grid's unit tests; no
/// paired basis reaches past it.
#[test]
fn paired_fe_is_planned_and_invalid_controls_are_refused_before_evaluation() {
    let ctx = Ctx::new();
    let mol = Molecule::new(
        vec![Atom::new("Fe", Point::bohr(0., 0., 0.)).unwrap()],
        0,
        5,
    )
    .unwrap();
    let pair = ecp_library::build(&ctx, "LANL2DZ", &mol).unwrap();
    assert!(
        ecp::work_plan(
            &ctx,
            &mol,
            pair.basis(),
            &sites(pair.potentials()),
            model(),
            Spin::Unrestricted,
            GridSettings::coarse()
        )
        .is_ok()
    );
    let work = Ctx::new().with_memory_limit(0);
    let mol = molecule(0);
    let pair = ecp_library::build(&ctx, "LANL2DZ", &mol).unwrap();
    for (radial, degree) in [(0, 17), (91, 17), (35, 4), (35, 42)] {
        let grid = GridSettings {
            radial,
            angular_degree: degree,
            prune: false,
        };
        assert_eq!(
            ecp::work_plan(
                &work,
                &mol,
                pair.basis(),
                &sites(pair.potentials()),
                model(),
                Spin::Unrestricted,
                grid
            )
            .unwrap_err()
            .code(),
            "INVALID_INPUT"
        );
    }
}

struct Bad(usize);
impl Functional for Bad {
    fn name(&self) -> &'static str {
        if self.0 == 0 { " " } else { "bad-test-XC" }
    }
    fn exact_exchange(&self) -> f64 {
        if self.0 == 1 { f64::NAN } else { 0. }
    }
    fn evaluate(&self, _: &Density) -> Value {
        match self.0 {
            2 => Value {
                e: f64::INFINITY,
                ..Value::default()
            },
            _ => Value {
                v_rho_alpha: 0.1,
                v_rho_beta: 0.2,
                ..Value::default()
            },
        }
    }
}
#[test]
fn invalid_metadata_nonfinite_values_and_closed_spin_asymmetry_release_storage() {
    let input = Ctx::new();
    let mol = molecule(2);
    let pair = ecp_library::build(&input, "LANL2DZ+6-31G", &mol).unwrap();
    for mode in 0..4 {
        let ctx = Ctx::new();
        let error = ecp::run(
            &ctx,
            &mol,
            pair.basis(),
            &sites(pair.potentials()),
            model(),
            Spin::Restricted,
            Box::new(Bad(mode)),
            GridSettings::coarse(),
        )
        .unwrap_err();
        assert_eq!(
            error.code(),
            if mode < 2 { "INVALID_INPUT" } else { "NUMERIC" }
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn stage_entry_and_exit_cancellation_release_grid_xc_and_reference() {
    use qemicore_common::ctx::{Detail, Progress, ProgressSink};
    struct Cancel {
        ctx: Ctx,
        leave: bool,
        count: AtomicUsize,
    }
    impl ProgressSink for Cancel {
        fn emit(&self, p: &Progress) {
            if p.stage.ends_with("dft/ecp")
                && (matches!(p.detail, Detail::Enter) && !self.leave
                    || matches!(p.detail, Detail::Leave { .. }) && self.leave)
            {
                self.count.fetch_add(1, Ordering::SeqCst);
                self.ctx.cancel_token().cancel();
            }
        }
    }
    let input = Ctx::new();
    let mol = molecule(2);
    let pair = ecp_library::build(&input, "LANL2DZ+6-31G", &mol).unwrap();
    for leave in [false, true] {
        let base = Ctx::new();
        let sink = Arc::new(Cancel {
            ctx: base.clone(),
            leave,
            count: AtomicUsize::new(0),
        });
        let ctx = base.with_progress(sink.clone());
        assert_eq!(
            ecp::run(
                &ctx,
                &mol,
                pair.basis(),
                &sites(pair.potentials()),
                model(),
                Spin::Restricted,
                Box::new(Pbe),
                GridSettings::coarse()
            )
            .unwrap_err()
            .code(),
            "CANCELLED"
        );
        assert_eq!(sink.count.load(Ordering::SeqCst), 1);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn sampled_shape_quote_matches_constructed_integrator_and_refuses_overflow() {
    use qemicore_dft::{basis_eval::Gaussian, grid::MolecularGrid};
    let ctx = Ctx::new();
    let mol = molecule(0);
    let pair = ecp_library::build(&ctx, "LANL2DZ", &mol).unwrap();
    let grid = MolecularGrid::build(&ctx, &mol, GridSettings::coarse()).unwrap();
    let gaussian = Gaussian::new(&ctx, pair.basis()).unwrap();
    let extra =
        qemicore_dft::basis_eval::workspace_bytes(&ctx, pair.basis(), grid.len(), true).unwrap();
    let sampled = sampled::Integrator::<f64>::new(
        &ctx,
        Box::new(Pbe),
        &gaussian,
        &grid.points,
        &grid.weights,
        extra,
    )
    .unwrap();
    for closed in [false, true] {
        assert_eq!(
            sampled.workspace_bytes(closed).unwrap(),
            sampled::Integrator::<f64>::estimate_workspace_bytes(
                pair.basis().n_functions(),
                grid.len(),
                closed
            )
            .unwrap()
        );
    }
    assert!(sampled::Integrator::<f64>::estimate_workspace_bytes(0, 1, false).is_err());
    assert!(
        sampled::Integrator::<f64>::estimate_workspace_bytes(usize::MAX, usize::MAX, false)
            .is_err()
    );
}

#[test]
fn construction_dominated_plan_funds_native_grid_and_sampling_before_scf() {
    use qemicore_common::ctx::{Detail, Progress, ProgressSink};
    struct Stop {
        ctx: Ctx,
        entered: AtomicUsize,
    }
    impl ProgressSink for Stop {
        fn emit(&self, p: &Progress) {
            if p.stage.ends_with("scf/model/ks") && matches!(p.detail, Detail::Enter) {
                self.entered.fetch_add(1, Ordering::SeqCst);
                self.ctx.cancel_token().cancel();
            }
        }
    }
    let input = Ctx::new();
    let mol = Molecule::new(
        vec![
            Atom::new("He", Point::bohr(0., 0., 0.)).unwrap(),
            Atom::new("He", Point::bohr(4., 0., 0.)).unwrap(),
            Atom::new("He", Point::bohr(0., 4., 0.)).unwrap(),
            Atom::new("He", Point::bohr(0., 0., 4.)).unwrap(),
        ],
        0,
        1,
    )
    .unwrap();
    let pair = ecp_library::build(&input, "LANL2DZ+6-31G", &mol).unwrap();
    let sites = sites(pair.potentials());
    let grid = GridSettings {
        prune: false,
        ..GridSettings::fine()
    };
    let plan = ecp::work_plan(
        &input,
        &mol,
        pair.basis(),
        &sites,
        model(),
        Spin::Restricted,
        grid,
    )
    .unwrap();
    assert!(plan.construction_bytes > plan.solve_bytes);
    let base = Ctx::new().with_memory_limit(plan.memory_bytes);
    let sink = Arc::new(Stop {
        ctx: base.clone(),
        entered: AtomicUsize::new(0),
    });
    let ctx = base.with_progress(sink.clone());
    let error = ecp::run(
        &ctx,
        &mol,
        pair.basis(),
        &sites,
        model(),
        Spin::Restricted,
        Box::new(Pbe),
        grid,
    )
    .unwrap_err();
    assert_eq!(error.code(), "CANCELLED");
    assert_eq!(sink.entered.load(Ordering::SeqCst), 1);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn level_shift_controls_are_explicit_bounded_and_refunded() {
    let ctx = Ctx::new();
    let mol = molecule(0);
    let pair = ecp_library::build(&ctx, "LANL2DZ", &mol).unwrap();
    let before = ctx.memory().used();
    for level_shift in [f64::NAN, f64::INFINITY, -0.1, 1.01] {
        let controls = ecp::Settings {
            level_shift,
            ..model()
        };
        assert_eq!(
            ecp::work_plan(
                &ctx,
                &mol,
                pair.basis(),
                &sites(pair.potentials()),
                controls,
                Spin::Unrestricted,
                GridSettings::coarse()
            )
            .unwrap_err()
            .code(),
            "INVALID_INPUT"
        );
        assert_eq!(ctx.memory().used(), before);
    }
    for level_shift in [0., 1.] {
        let controls = ecp::Settings {
            level_shift,
            ..model()
        };
        let plan = ecp::work_plan(
            &ctx,
            &mol,
            pair.basis(),
            &sites(pair.potentials()),
            controls,
            Spin::Unrestricted,
            GridSettings::coarse(),
        )
        .unwrap();
        assert_eq!(plan.settings.level_shift.to_bits(), level_shift.to_bits());
    }
}
