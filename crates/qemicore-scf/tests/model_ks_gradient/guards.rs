use super::*;
use qemicore_common::ctx::{Detail, Progress, ProgressSink};
use std::sync::Arc;

struct Stop {
    ctx: Ctx,
    components: AtomicUsize,
}
impl ProgressSink for Stop {
    fn emit(&self, p: &Progress) {
        if matches!(p.detail, Detail::GradientComponent { .. }) {
            self.components.fetch_add(1, Ordering::SeqCst);
            self.ctx.cancel_token().cancel();
        }
    }
}

#[test]
fn invalid_response_and_late_cancellation_return_no_partial_gradient() {
    let (mol, basis, ecp) = fixture(0, 1);
    let sites = [Site {
        atom: 0,
        potential: &ecp,
    }];
    for (fault, code) in [
        (1, "INVALID_INPUT"),
        (2, "INVALID_INPUT"),
        (3, "INVALID_INPUT"),
        (4, "NUMERIC"),
        (5, "CANCELLED"),
        (6, "MEM_EXCEEDED"),
        (7, "UNSUPPORTED"),
    ] {
        let ctx = Ctx::new();
        let mut term = Term::new(&mol, 0.25);
        term.fault = fault;
        let error = gradient::run(
            &ctx,
            &mol,
            &basis,
            &sites,
            gradient::Settings::default(),
            Spin::Restricted,
            &term,
        )
        .unwrap_err();
        assert_eq!(error.code(), code);
        assert_eq!(ctx.memory().used(), 0);
        assert_eq!(term.nuclear_calls.load(Ordering::SeqCst), 1);
    }
    let base = Ctx::new();
    let stop = Arc::new(Stop {
        ctx: base.clone(),
        components: AtomicUsize::new(0),
    });
    let ctx = base.with_progress(stop.clone());
    let result = gradient::run(
        &ctx,
        &mol,
        &basis,
        &sites,
        gradient::Settings::default(),
        Spin::Restricted,
        &Term::new(&mol, 0.25),
    );
    assert_eq!(result.unwrap_err().code(), "CANCELLED");
    assert_eq!(stop.components.load(Ordering::SeqCst), 1);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn complete_admission_retains_reports_reference_and_both_escaped_quotas() {
    let (mol, basis, ecp) = fixture(0, 1);
    let sites = [Site {
        atom: 0,
        potential: &ecp,
    }];
    let settings = gradient::Settings::default();
    let plan = gradient::work_plan(
        &Ctx::new(),
        &mol,
        &basis,
        &sites,
        settings,
        Spin::Restricted,
    )
    .unwrap();
    for short in [false, true] {
        let ctx = Ctx::new().with_memory_limit(plan.memory_bytes - u64::from(short));
        let mut term = Term::new(&mol, 0.25);
        term.retain = true;
        let result = gradient::run(
            &ctx,
            &mol,
            &basis,
            &sites,
            settings,
            Spin::Restricted,
            &term,
        );
        if short {
            assert_eq!(result.unwrap_err().code(), "MEM_EXCEEDED");
            assert_eq!(term.metadata_calls.load(Ordering::SeqCst), 0);
        } else {
            let got = result.unwrap();
            assert_eq!(
                ctx.memory().used(),
                plan.report_bytes
                    + plan.ks.result_bytes
                    + plan.ks.contribution_bytes
                    + plan.nuclear_bytes
            );
            drop(got);
            assert_eq!(
                ctx.memory().used(),
                plan.ks.contribution_bytes + plan.nuclear_bytes
            );
            term.saved.lock().unwrap()[0] = None;
            assert_eq!(ctx.memory().used(), plan.nuclear_bytes);
            term.saved.lock().unwrap()[1] = None;
        }
        assert_eq!(ctx.memory().used(), 0);
    }
    let root = Ctx::new().with_memory_limit(plan.memory_bytes);
    let occupied = root.reserve_memory(1).unwrap();
    let child = root.child("gradient-ancestor");
    assert_eq!(
        gradient::run(
            &child,
            &mol,
            &basis,
            &sites,
            settings,
            Spin::Restricted,
            &Term::new(&mol, 0.25)
        )
        .unwrap_err()
        .code(),
        "MEM_EXCEEDED"
    );
    drop(occupied);
    assert_eq!(root.memory().used(), 0);
}

#[test]
fn controls_rank_and_preexisting_cancellation_are_not_silently_repaired() {
    let (mol, basis, ecp) = fixture(0, 1);
    let sites = [Site {
        atom: 0,
        potential: &ecp,
    }];
    let ctx = Ctx::new();
    for case in 0..5 {
        let mut settings = gradient::Settings::default();
        match case {
            0 => settings.ks.model.scf.convergence = 1e-8,
            1 => settings.derivative_tolerance = f64::NAN,
            2 => settings.nuclear_workspace_bytes = u64::MAX,
            3 => settings.ks.level_shift = f64::INFINITY,
            _ => settings.ks.model.scf.max_iterations = 0,
        }
        assert_eq!(
            gradient::work_plan(&ctx, &mol, &basis, &sites, settings, Spin::Restricted)
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
    }
    let mut dependent = basis.clone();
    dependent.shells.push(basis.shells[0].clone());
    assert_eq!(
        gradient::run(
            &ctx,
            &mol,
            &dependent,
            &sites,
            gradient::Settings::default(),
            Spin::Restricted,
            &Term::new(&mol, 0.25)
        )
        .unwrap_err()
        .code(),
        "UNSUPPORTED"
    );
    assert_eq!(ctx.memory().used(), 0);
    ctx.cancel_token().cancel();
    assert_eq!(
        gradient::run(
            &ctx,
            &mol,
            &basis,
            &sites,
            gradient::Settings::default(),
            Spin::Restricted,
            &Term::new(&mol, 0.25)
        )
        .unwrap_err()
        .code(),
        "CANCELLED"
    );
    assert_eq!(ctx.memory().used(), 0);
}
