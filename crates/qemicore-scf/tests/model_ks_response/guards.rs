use super::*;
use qemicore_common::ctx::{Detail, Progress, ProgressSink};
use std::sync::{Arc, atomic::AtomicBool};

#[test]
fn construction_prices_escaped_scf_and_reconstruction_callback_quotas() {
    let (m, b, e) = fixture(0, 1);
    let sites = [Site {
        atom: 0,
        potential: &e,
    }];
    let mut settings = Settings::default();
    settings.ks.contribution_workspace_bytes = 64 << 20;
    let plan = response::work_plan(
        &Ctx::new(),
        &m,
        &b,
        &sites,
        settings,
        Spin::Restricted,
        1 << 20,
    )
    .unwrap();
    let ctx = Ctx::new().with_memory_limit(plan.construction_bytes);
    let term = Term::new(&m, 0.35);
    term.fault.store(9, Ordering::SeqCst);
    let r = Reference::new(&ctx, &m, &b, &sites, settings, Spin::Restricted, term).unwrap();
    assert_eq!(
        ctx.memory().used(),
        response::REFERENCE_BYTES
            + plan.native.ks.result_bytes
            + 2 * plan.native.ks.contribution_bytes
    );
    drop(r);
    assert_eq!(ctx.memory().used(), 0);
}
struct Observe {
    base: Ctx,
    armed: AtomicBool,
    fired: AtomicBool,
    scf: AtomicUsize,
    target: &'static str,
    leave: bool,
}
impl ProgressSink for Observe {
    fn emit(&self, p: &Progress) {
        if p.stage.ends_with("scf/model/ks") && matches!(p.detail, Detail::Enter) {
            self.scf.fetch_add(1, Ordering::SeqCst);
        }
        if self.armed.load(Ordering::SeqCst)
            && p.stage.ends_with(self.target)
            && (!self.leave || matches!(p.detail, Detail::Leave { .. }))
        {
            self.fired.store(true, Ordering::SeqCst);
            self.base.cancel_token().cancel();
        }
    }
}

#[test]
fn exactly_one_scf_and_staged_response_cancellation() {
    let (m, b, e) = fixture(-1, 2);
    let sites = [Site {
        atom: 0,
        potential: &e,
    }];
    for (target, leave) in [
        ("ecp_extended_radial_grid", false),
        ("model-ks-response/explicit", true),
        ("cpks/directional", false),
        ("cpks/directional", true),
    ] {
        let base = Ctx::new();
        let sink = Arc::new(Observe {
            base: base.clone(),
            armed: AtomicBool::new(false),
            fired: AtomicBool::new(false),
            scf: AtomicUsize::new(0),
            target,
            leave,
        });
        let ctx = base.with_progress(sink.clone());
        let r = Reference::new(
            &ctx,
            &m,
            &b,
            &sites,
            Settings::default(),
            Spin::Unrestricted,
            Term::new(&m, 0.35),
        )
        .unwrap();
        let used = ctx.memory().used();
        assert_eq!(sink.scf.load(Ordering::SeqCst), 1);
        for _ in 0..2 {
            drop(r.directional(&D).unwrap());
        }
        assert_eq!(sink.scf.load(Ordering::SeqCst), 1);
        sink.armed.store(true, Ordering::SeqCst);
        assert_eq!(r.directional(&D).unwrap_err().code(), "CANCELLED");
        assert!(sink.fired.load(Ordering::SeqCst));
        assert_eq!(ctx.memory().used(), used);
        drop(r);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn staged_reference_cancellation_leaves_no_output() {
    let (m, b, e) = fixture(0, 1);
    let sites = [Site {
        atom: 0,
        potential: &e,
    }];
    for target in ["ecp_extended_radial_grid", "scf/model/ks"] {
        let base = Ctx::new();
        let sink = Arc::new(Observe {
            base: base.clone(),
            armed: AtomicBool::new(true),
            fired: AtomicBool::new(false),
            scf: AtomicUsize::new(0),
            target,
            leave: false,
        });
        let ctx = base.with_progress(sink.clone());
        assert_eq!(
            Reference::new(
                &ctx,
                &m,
                &b,
                &sites,
                Settings::default(),
                Spin::Restricted,
                Term::new(&m, 0.35)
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
fn escaped_callback_quotas_remain_charged_after_reference_drop() {
    let ctx = Ctx::new();
    let (m, b, e) = fixture(0, 1);
    let sites = [Site {
        atom: 0,
        potential: &e,
    }];
    let r = Reference::new(
        &ctx,
        &m,
        &b,
        &sites,
        Settings::default(),
        Spin::Restricted,
        Term::new(&m, 0.35),
    )
    .unwrap();
    let plan = r.work_plan();
    let used = ctx.memory().used();
    r.contribution().fault.store(9, Ordering::SeqCst);
    let out = r.directional(&D).unwrap();
    let callback_bytes = plan.native.ks.contribution_bytes + plan.native.nuclear_bytes;
    assert_eq!(
        ctx.memory().used(),
        used + plan.response_output_bytes + callback_bytes
    );
    let held = std::mem::take(&mut *r.contribution().saved.lock().unwrap());
    assert_eq!(held.len(), 2);
    drop(out);
    drop(r);
    assert_eq!(ctx.memory().used(), callback_bytes);
    drop(held);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn malformed_settings_sites_rank_and_dense_admission_are_explicit() {
    let ctx = Ctx::new();
    let (m, mut b, e) = fixture(0, 1);
    let sites = [Site {
        atom: 0,
        potential: &e,
    }];
    let bad = [Site {
        atom: usize::MAX,
        potential: &e,
    }];
    assert!(
        response::work_plan(
            &ctx,
            &m,
            &b,
            &bad,
            Settings::default(),
            Spin::Restricted,
            1 << 20
        )
        .is_err()
    );
    let mut settings = Settings::default();
    settings.ks.model.scf.convergence = 1e-7;
    assert!(
        response::work_plan(&ctx, &m, &b, &sites, settings, Spin::Restricted, 1 << 20).is_err()
    );
    b.shells.push(b.shells[0].clone());
    assert!(
        Reference::new(
            &ctx,
            &m,
            &b,
            &sites,
            Settings::default(),
            Spin::Restricted,
            Term::new(&m, 0.35)
        )
        .is_err()
    );
    assert_eq!(ctx.memory().used(), 0);
    b.shells = vec![b.shells[0].clone(); 32];
    let plan = response::work_plan(
        &ctx,
        &m,
        &b,
        &sites,
        Settings::default(),
        Spin::Restricted,
        1 << 20,
    )
    .unwrap();
    let dense = qemicore_ints::MdEngine::eri_dense_workspace_bytes(&ctx, &b).unwrap();
    assert!(plan.construction_scratch_bytes >= dense);
    assert!(
        plan.construction_bytes >= response::REFERENCE_BYTES + plan.native.ks.result_bytes + dense
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn exact_short_live_and_output_memory_ownership() {
    let (m, b, e) = fixture(0, 1);
    let sites = [Site {
        atom: 0,
        potential: &e,
    }];
    let settings = Settings::default();
    let plan = response::work_plan(
        &Ctx::new(),
        &m,
        &b,
        &sites,
        settings,
        Spin::Restricted,
        1 << 20,
    )
    .unwrap();
    let short = Ctx::new().with_memory_limit(plan.construction_bytes - 1);
    assert_eq!(
        Reference::new(
            &short,
            &m,
            &b,
            &sites,
            settings,
            Spin::Restricted,
            Term::new(&m, 0.35)
        )
        .unwrap_err()
        .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);
    let ctx = Ctx::new().with_memory_limit(plan.construction_bytes);
    let r = Reference::new(
        &ctx,
        &m,
        &b,
        &sites,
        settings,
        Spin::Restricted,
        Term::new(&m, 0.35),
    )
    .unwrap();
    let used = ctx.memory().used();
    assert_eq!(
        used,
        response::REFERENCE_BYTES + plan.native.ks.result_bytes
    );
    let free = ctx.memory().limit() - used;
    if free >= plan.directional_bytes {
        let held = ctx
            .reserve_memory(free - plan.directional_bytes + 1)
            .unwrap();
        assert_eq!(r.directional(&D).unwrap_err().code(), "MEM_EXCEEDED");
        drop(held);
        let held = ctx.reserve_memory(free - plan.directional_bytes).unwrap();
        let out = r.directional(&D).unwrap();
        assert_eq!(
            ctx.memory().used(),
            used + free - plan.directional_bytes + plan.response_output_bytes
        );
        drop(held);
        drop(r);
        assert_eq!(ctx.memory().used(), plan.response_output_bytes);
        drop(out);
        assert_eq!(ctx.memory().used(), 0);
    } else {
        panic!("fixture construction must also admit a live direction");
    }
}

#[test]
fn callback_failures_metadata_changes_and_cancellation_refund() {
    let (m, b, e) = fixture(0, 1);
    let sites = [Site {
        atom: 0,
        potential: &e,
    }];
    for fault in 1..=8 {
        let ctx = Ctx::new();
        let r = Reference::new(
            &ctx,
            &m,
            &b,
            &sites,
            Settings::default(),
            Spin::Restricted,
            Term::new(&m, 0.35),
        )
        .unwrap();
        let used = ctx.memory().used();
        r.contribution().fault.store(fault, Ordering::SeqCst);
        let error = r.directional(&D).unwrap_err();
        assert_eq!(
            error.code(),
            match fault {
                6 => "CANCELLED",
                7 => "MEM_EXCEEDED",
                _ => "INVALID_INPUT",
            }
        );
        assert_eq!(ctx.memory().used(), used);
        drop(r);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn planning_and_seed_refusals_do_not_run_callbacks() {
    let (m, b, e) = fixture(0, 1);
    let sites = [Site {
        atom: 0,
        potential: &e,
    }];
    let ctx = Ctx::new();
    assert!(
        response::work_plan(
            &ctx,
            &m,
            &b,
            &sites,
            Settings::default(),
            Spin::Restricted,
            u64::MAX
        )
        .is_err()
    );
    let r = Reference::new(
        &ctx,
        &m,
        &b,
        &sites,
        Settings::default(),
        Spin::Restricted,
        Term::new(&m, 0.35),
    )
    .unwrap();
    let calls = r.contribution().calls.load(Ordering::SeqCst);
    for d in [vec![], vec![[f64::NAN, 0., 0.]; 2], vec![[1.01, 0., 0.]; 2]] {
        assert!(r.directional(&d).is_err());
    }
    assert_eq!(r.contribution().calls.load(Ordering::SeqCst), calls);
    ctx.cancel_token().cancel();
    assert_eq!(r.directional(&D).unwrap_err().code(), "CANCELLED");
    drop(r);
    assert_eq!(ctx.memory().used(), 0);
}
