use super::*;
use qemicore_common::ctx::{Detail, Progress, ProgressSink};
use std::sync::{
    Arc,
    atomic::{AtomicBool, AtomicUsize, Ordering},
};

struct Observe {
    base: Ctx,
    armed: AtomicBool,
    fired: AtomicBool,
    scf: AtomicUsize,
    target: &'static str,
    leave: bool,
}
impl Observe {
    fn new(base: &Ctx, target: &'static str, leave: bool, armed: bool) -> Arc<Self> {
        Arc::new(Self {
            base: base.clone(),
            target,
            leave,
            armed: AtomicBool::new(armed),
            fired: AtomicBool::new(false),
            scf: AtomicUsize::new(0),
        })
    }
}
impl ProgressSink for Observe {
    fn emit(&self, p: &Progress) {
        if p.stage.ends_with("scf/model/ks") && matches!(p.detail, Detail::Enter) {
            self.scf.fetch_add(1, Ordering::SeqCst);
        }
        if self.armed.load(Ordering::SeqCst)
            && p.stage.ends_with(self.target)
            && matches!(p.detail, Detail::Leave { .. }) == self.leave
        {
            self.fired.store(true, Ordering::SeqCst);
            self.base.cancel_token().cancel();
        }
    }
}

#[test]
fn construction_cancellation_at_entry_and_final_exit_refunds_every_owner() {
    let base = Ctx::new();
    let m = molecule(0, 1);
    let pair = ecp_library::build(&base, "LANL2DZ+6-31G", &m).unwrap();
    let sites: Vec<_> = pair
        .potentials()
        .iter()
        .enumerate()
        .map(|(atom, potential)| Site { atom, potential })
        .collect();
    for leave in [false, true] {
        let base = Ctx::new();
        let sink = Observe::new(&base, "dft/ecp/response", leave, true);
        let ctx = base.with_progress(sink.clone());
        assert_eq!(
            Reference::new(
                &ctx,
                &m,
                pair.basis(),
                &sites,
                settings(),
                Spin::Restricted,
                functional(2),
                grid()
            )
            .unwrap_err()
            .code(),
            "CANCELLED"
        );
        assert!(sink.fired.load(Ordering::SeqCst));
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn retained_functional_runs_one_scf_and_response_cancellation_refunds_scratch() {
    let base = Ctx::new();
    let m = molecule(-1, 2);
    let pair = ecp_library::build(&base, "LANL2DZ+6-31G", &m).unwrap();
    let sites: Vec<_> = pair
        .potentials()
        .iter()
        .enumerate()
        .map(|(atom, potential)| Site { atom, potential })
        .collect();
    for leave in [false, true] {
        let base = Ctx::new();
        let sink = Observe::new(&base, "cpks/directional", leave, false);
        let ctx = base.with_progress(sink.clone());
        let r = Reference::new(
            &ctx,
            &m,
            pair.basis(),
            &sites,
            settings(),
            Spin::Unrestricted,
            functional(2),
            grid(),
        )
        .unwrap();
        let used = ctx.memory().used();
        for _ in 0..2 {
            drop(r.directional(&D).unwrap());
        }
        assert_eq!(sink.scf.load(Ordering::SeqCst), 1);
        assert_eq!(ctx.memory().used(), used);
        sink.armed.store(true, Ordering::SeqCst);
        assert_eq!(r.directional(&D).unwrap_err().code(), "CANCELLED");
        assert!(sink.fired.load(Ordering::SeqCst));
        assert_eq!(ctx.memory().used(), used);
        drop(r);
        assert_eq!(ctx.memory().used(), 0);
    }
}

struct ValueOnly;
impl Functional for ValueOnly {
    fn name(&self) -> &'static str {
        "PBE0"
    }
    fn needs_gradient(&self) -> bool {
        true
    }
    fn exact_exchange(&self) -> f64 {
        Pbe0.exact_exchange()
    }
    fn evaluate(&self, p: &qemicore_dft::functional::Density) -> qemicore_dft::functional::Value {
        Pbe0.evaluate(p)
    }
}

#[test]
fn hessian_staged_cancellation_retains_one_scf_and_refunds_every_temporary() {
    let base = Ctx::new();
    let m = molecule(0, 1);
    let pair = ecp_library::build(&base, "LANL2DZ+6-31G", &m).unwrap();
    let sites: Vec<_> = pair
        .potentials()
        .iter()
        .enumerate()
        .map(|(atom, potential)| Site { atom, potential })
        .collect();
    for (target, leave) in [
        ("model-ks-hessian-response", false),
        ("xc-geometry-second", false),
        ("model-ks-hessian", true),
    ] {
        let base = Ctx::new();
        let sink = Observe::new(&base, target, leave, false);
        let ctx = base.with_progress(sink.clone());
        let r = Reference::new_second_order(
            &ctx,
            &m,
            pair.basis(),
            &sites,
            settings(),
            Spin::Restricted,
            functional(2),
            grid(),
        )
        .unwrap();
        let used = ctx.memory().used();
        if target == "model-ks-hessian-response" {
            drop(
                r.hessian(response::hessian::HessianSettings::default())
                    .unwrap(),
            );
            assert_eq!(sink.scf.load(Ordering::SeqCst), 1);
            assert_eq!(ctx.memory().used(), used);
        }
        sink.armed.store(true, Ordering::SeqCst);
        assert_eq!(
            r.hessian(response::hessian::HessianSettings::default())
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
        assert!(sink.fired.load(Ordering::SeqCst));
        assert_eq!(sink.scf.load(Ordering::SeqCst), 1);
        assert_eq!(ctx.memory().used(), used);
        drop(r);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn custom_value_only_functional_is_not_replaced_by_its_registered_name() {
    let base = Ctx::new();
    let m = molecule(0, 1);
    let pair = ecp_library::build(&base, "LANL2DZ+6-31G", &m).unwrap();
    let sites: Vec<_> = pair
        .potentials()
        .iter()
        .enumerate()
        .map(|(atom, potential)| Site { atom, potential })
        .collect();
    let ctx = Ctx::new();
    let r = Reference::new(
        &ctx,
        &m,
        pair.basis(),
        &sites,
        settings(),
        Spin::Restricted,
        Box::new(ValueOnly),
        grid(),
    )
    .unwrap();
    let used = ctx.memory().used();
    assert_eq!(r.directional(&D).unwrap_err().code(), "UNSUPPORTED");
    assert_eq!(ctx.memory().used(), used);
    drop(r);
    assert_eq!(ctx.memory().used(), 0);
}
