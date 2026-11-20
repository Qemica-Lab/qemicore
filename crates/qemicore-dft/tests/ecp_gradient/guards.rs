use super::*;
use qemicore_common::ctx::{Detail, Progress, ProgressSink};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

struct Bad(usize);
impl Functional for Bad {
    fn name(&self) -> &'static str {
        if self.0 == 0 { " " } else { "bad" }
    }
    fn exact_exchange(&self) -> f64 {
        if self.0 == 1 { f64::NAN } else { 0. }
    }
    fn evaluate(&self, _: &Density) -> Value {
        if self.0 == 2 {
            Value {
                e: f64::INFINITY,
                ..Value::default()
            }
        } else {
            Value {
                v_rho_alpha: 0.1,
                v_rho_beta: 0.2,
                ..Value::default()
            }
        }
    }
}

#[test]
fn invalid_functionals_release_construction_and_scf_owners() {
    let input = Ctx::new();
    let mol = molecule(0, 1);
    let pair = ecp_library::build(&input, "LANL2DZ+6-31G", &mol).unwrap();
    for mode in 0..4 {
        let ctx = Ctx::new();
        let error = gradient::run(
            &ctx,
            &mol,
            pair.basis(),
            &sites(pair.potentials()),
            controls(),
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

/// Paired iron has reviewed grid data since the grid reached krypton
/// (2026-10-20), so its gradient is planned; invalid grids and loose
/// stationarity are still refused.
#[test]
fn paired_fe_is_planned_and_invalid_grids_and_loose_stationarity_are_refused() {
    let ctx = Ctx::new();
    let fe = Molecule::new(
        vec![Atom::new("Fe", Point::bohr(0., 0., 0.)).unwrap()],
        0,
        5,
    )
    .unwrap();
    let pair = ecp_library::build(&ctx, "LANL2DZ", &fe).unwrap();
    assert!(
        gradient::work_plan(
            &ctx,
            &fe,
            pair.basis(),
            &sites(pair.potentials()),
            controls(),
            Spin::Unrestricted,
            GridSettings::coarse()
        )
        .is_ok()
    );
    let mol = molecule(0, 1);
    let pair = ecp_library::build(&ctx, "LANL2DZ+6-31G", &mol).unwrap();
    for (radial, angular_degree) in [(0, 17), (91, 17), (35, 4), (35, 42)] {
        assert_eq!(
            gradient::work_plan(
                &ctx,
                &mol,
                pair.basis(),
                &sites(pair.potentials()),
                controls(),
                Spin::Restricted,
                GridSettings {
                    radial,
                    angular_degree,
                    prune: false
                }
            )
            .unwrap_err()
            .code(),
            "INVALID_INPUT"
        );
    }
    let mut loose = controls();
    loose.energy.model.scf.convergence = 1e-8;
    assert_eq!(
        gradient::work_plan(
            &ctx,
            &mol,
            pair.basis(),
            &sites(pair.potentials()),
            loose,
            Spin::Restricted,
            GridSettings::coarse()
        )
        .unwrap_err()
        .code(),
        "INVALID_INPUT"
    );
    loose = controls();
    loose.derivative_tolerance = f64::NAN;
    assert_eq!(
        gradient::work_plan(
            &ctx,
            &mol,
            pair.basis(),
            &sites(pair.potentials()),
            loose,
            Spin::Restricted,
            GridSettings::coarse()
        )
        .unwrap_err()
        .code(),
        "INVALID_INPUT"
    );
}

struct Cancel {
    ctx: Ctx,
    suffix: &'static str,
    leave: bool,
    count: AtomicUsize,
}
impl ProgressSink for Cancel {
    fn emit(&self, p: &Progress) {
        if (p.stage.ends_with(self.suffix)
            && (matches!(p.detail, Detail::Enter) && !self.leave
                || matches!(p.detail, Detail::Leave { .. }) && self.leave))
            || (self.suffix == "late-component"
                && matches!(
                    p.detail,
                    Detail::GradientComponent {
                        atom: 1,
                        axis: 0,
                        ..
                    }
                ))
        {
            self.count.fetch_add(1, Ordering::SeqCst);
            self.ctx.cancel_token().cancel();
        }
    }
}

#[test]
fn cancellation_at_construction_scf_late_component_and_exit_returns_no_vector() {
    let input = Ctx::new();
    let mol = molecule(0, 1);
    let pair = ecp_library::build(&input, "LANL2DZ+6-31G", &mol).unwrap();
    for (suffix, leave) in [
        ("dft/ecp/gradient", false),
        ("scf/model/ks", false),
        ("late-component", false),
        ("dft/ecp/gradient", true),
    ] {
        let base = Ctx::new();
        let sink = Arc::new(Cancel {
            ctx: base.clone(),
            suffix,
            leave,
            count: AtomicUsize::new(0),
        });
        let ctx = base.with_progress(sink.clone());
        let error = gradient::run(
            &ctx,
            &mol,
            pair.basis(),
            &sites(pair.potentials()),
            controls(),
            Spin::Restricted,
            functional(2),
            GridSettings::coarse(),
        )
        .unwrap_err();
        assert_eq!(error.code(), "CANCELLED");
        assert_eq!(sink.count.load(Ordering::SeqCst), 1);
        assert_eq!(ctx.memory().used(), 0);
    }
}
