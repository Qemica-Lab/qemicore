use super::*;
use qemicore_common::ctx::{Detail, Progress, ProgressSink};
use std::sync::{
    Arc,
    atomic::{AtomicBool, AtomicUsize, Ordering},
};

#[test]
fn exact_short_live_parent_and_retained_hessian_ownership() {
    let (m, b, ecp) = fixture(-1, 2);
    let sites = [Site {
        atom: 0,
        potential: &ecp,
    }];
    let ctx = Ctx::new();
    let r = make_ref(&ctx, &m, &b, &sites, settings()).unwrap();
    let plan = r.hessian_work_plan(hessian::Settings::default()).unwrap();
    assert_eq!(plan.coordinates, 6);
    assert_eq!(plan.pairs, 21);
    assert!(
        plan.additional_bytes
            >= plan.output_bytes + hessian::WORKSPACE_BYTES + plan.mixed_integrals.memory_bytes
    );
    drop(r);
    assert_eq!(ctx.memory().used(), 0);
    let peak = response::REFERENCE_BYTES + plan.additional_bytes;
    let parent = Ctx::new().with_memory_limit(peak);
    let funded = parent.reserve_memory(peak).unwrap();
    let r = make_ref(&funded, &m, &b, &sites, settings()).unwrap();
    let held = funded.reserve_memory(1).unwrap();
    assert_eq!(
        r.hessian(hessian::Settings::default()).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(funded.memory().used(), response::REFERENCE_BYTES + 1);
    drop(held);
    let h = r.hessian(hessian::Settings::default()).unwrap();
    assert_eq!(
        funded.memory().used(),
        response::REFERENCE_BYTES + plan.output_bytes
    );
    assert_eq!(
        r.hessian(hessian::Settings::default()).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    drop(r);
    assert_eq!(funded.memory().used(), plan.output_bytes);
    drop(h);
    assert_eq!(funded.memory().used(), 0);
    assert_eq!(parent.memory().used(), peak);
    drop(funded);
    assert_eq!(parent.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(peak - 1);
    let r = make_ref(&short, &m, &b, &sites, settings()).unwrap();
    assert_eq!(
        r.hessian(hessian::Settings::default()).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), response::REFERENCE_BYTES);
    drop(r);
    assert_eq!(short.memory().used(), 0);
}

#[test]
fn invalid_mixed_controls_and_pre_cancel_never_publish_a_hessian() {
    let ctx = Ctx::new();
    let (m, b, ecp) = fixture(-1, 2);
    let sites = [Site {
        atom: 0,
        potential: &ecp,
    }];
    let r = make_ref(&ctx, &m, &b, &sites, settings()).unwrap();
    for mixed_tolerance in [0., -1., 1e-14, 1e-5, f64::NAN, f64::INFINITY] {
        let settings = hessian::Settings { mixed_tolerance };
        assert_eq!(
            r.hessian_work_plan(settings).unwrap_err().code(),
            "INVALID_INPUT"
        );
        assert_eq!(r.hessian(settings).unwrap_err().code(), "INVALID_INPUT");
        assert_eq!(ctx.memory().used(), response::REFERENCE_BYTES);
    }
    ctx.cancel_token().cancel();
    assert_eq!(
        r.hessian(hessian::Settings::default()).unwrap_err().code(),
        "CANCELLED"
    );
    drop(r);
    assert_eq!(ctx.memory().used(), 0);
}

struct Observe {
    base: Ctx,
    scf: AtomicUsize,
    responses: AtomicUsize,
    pairs: AtomicUsize,
    armed: AtomicBool,
    fired: AtomicBool,
    target: &'static str,
}
impl ProgressSink for Observe {
    fn emit(&self, p: &Progress) {
        if matches!(p.detail, Detail::ScfIteration { .. }) {
            self.scf.fetch_add(1, Ordering::SeqCst);
        }
        if p.stage.ends_with("model-rohf-hessian-response") {
            self.responses.fetch_add(1, Ordering::SeqCst);
        }
        if p.stage.ends_with("model-rohf-hessian-pair") {
            self.pairs.fetch_add(1, Ordering::SeqCst);
        }
        let matches = match self.target {
            "entry" => p.stage.ends_with("model-rohf-hessian") && matches!(p.detail, Detail::Enter),
            "response" => {
                p.stage.ends_with("model-rohf-hessian-response") && p.iteration == Some(2)
            }
            "mixed_grid" => {
                self.responses.load(Ordering::SeqCst) == 6
                    && p.stage.ends_with("ecp_extended_radial_grid")
            }
            "pair" => p.stage.ends_with("model-rohf-hessian-pair") && p.iteration == Some(4),
            "exit" => {
                p.stage.ends_with("model-rohf-hessian") && matches!(p.detail, Detail::Leave { .. })
            }
            _ => false,
        };
        if self.armed.load(Ordering::SeqCst) && matches {
            self.fired.store(true, Ordering::SeqCst);
            self.base.cancel_token().cancel();
        }
    }
}

#[test]
fn no_extra_scf_and_cancellation_at_every_retained_hessian_stage() {
    let (m, b, ecp) = fixture(-1, 2);
    let sites = [Site {
        atom: 0,
        potential: &ecp,
    }];
    for target in ["none", "entry", "response", "mixed_grid", "pair", "exit"] {
        let base = Ctx::new();
        let observe = Arc::new(Observe {
            base: base.clone(),
            scf: AtomicUsize::new(0),
            responses: AtomicUsize::new(0),
            pairs: AtomicUsize::new(0),
            armed: AtomicBool::new(false),
            fired: AtomicBool::new(false),
            target,
        });
        let ctx = base.with_progress(observe.clone());
        let r = make_ref(&ctx, &m, &b, &sites, settings()).unwrap();
        let scf = observe.scf.load(Ordering::SeqCst);
        assert!(scf > 0);
        observe.armed.store(true, Ordering::SeqCst);
        let result = r.hessian(hessian::Settings::default());
        if target == "none" {
            drop(result.unwrap());
            assert_eq!(observe.responses.load(Ordering::SeqCst), 6);
            assert_eq!(observe.pairs.load(Ordering::SeqCst), 21);
        } else {
            assert_eq!(result.unwrap_err().code(), "CANCELLED");
            assert!(observe.fired.load(Ordering::SeqCst));
        }
        assert_eq!(observe.scf.load(Ordering::SeqCst), scf);
        assert_eq!(ctx.memory().used(), response::REFERENCE_BYTES);
        drop(r);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn mixed_radial_failure_keeps_only_the_original_reference() {
    let ctx = Ctx::new();
    let (m, b, _) = fixture(-1, 2);
    // Net corrections cancel, but independently priced raw terms must still
    // pass. This exercises the mixed-only refusal after a valid SCF/response.
    let ecp = SemilocalEcp::new(
        LocalEcp::new(11, 10, vec![GaussianTerm::new(0, 0.6, -0.15).unwrap()]).unwrap(),
        vec![
            ProjectorChannel::new(
                0,
                vec![
                    GaussianTerm::new(2, 0.6, 1e4).unwrap(),
                    GaussianTerm::new(2, 0.6, -1e4).unwrap(),
                ],
            )
            .unwrap(),
        ],
    )
    .unwrap();
    let sites = [Site {
        atom: 0,
        potential: &ecp,
    }];
    let mut settings = settings();
    settings.radial.value.max_rounds = 1;
    settings.radial.value.tolerance = 1e-6;
    settings.radial.derivative_tolerance = 1e-6;
    let r = make_ref(&ctx, &m, &b, &sites, settings).unwrap();
    let loose = r
        .hessian(hessian::Settings {
            mixed_tolerance: 1e-6,
        })
        .unwrap();
    assert!(
        loose
            .refinement
            .iter()
            .flat_map(|p| &p.sites)
            .any(|s| s.mixed.term_sum > 1e-13)
    );
    assert!(
        loose
            .refinement
            .iter()
            .flat_map(|p| &p.sites)
            .all(|s| s.mixed.net.abs() < 1e-20)
    );
    drop(loose);
    let error = r
        .hessian(hessian::Settings {
            mixed_tolerance: 1e-13,
        })
        .unwrap_err();
    assert_eq!(error.code(), "NUMERIC");
    assert!(
        error
            .to_string()
            .contains("mixed ECP finest-mesh refinement")
    );
    assert_eq!(ctx.memory().used(), response::REFERENCE_BYTES);
    drop(r);
    assert_eq!(ctx.memory().used(), 0);
}
