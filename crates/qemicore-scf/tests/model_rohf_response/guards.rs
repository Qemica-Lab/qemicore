use super::{
    BasisSet, Convention, Ctx, D, Reference, Settings, Site, bits, fixture, response, settings,
};
use qemicore_common::ctx::{Detail, Progress, ProgressSink};
use std::sync::{
    Arc,
    atomic::{AtomicBool, AtomicUsize, Ordering},
};

#[test]
fn planner_prices_dense_source_workspace_without_requiring_an_scf_root() {
    let ctx = Ctx::new();
    let (m, mut b, ecp) = fixture(0, 1);
    // Deliberately rank-deficient: admission planning prices the domain but
    // cannot certify full rank or convergence without constructing a reference.
    b.shells = vec![b.shells[0].clone(); 32];
    let sites = [Site {
        atom: 0,
        potential: &ecp,
    }];
    let plan = response::work_plan(&ctx, &m, &b, &sites, settings()).unwrap();
    let dense = qemicore_ints::MdEngine::eri_dense_workspace_bytes(&ctx, &b).unwrap();
    let one = qemicore_ints::MdEngine::core_one_electron_workspace_bytes(&ctx, &b, 0).unwrap();
    assert!(dense > response::BUILD_SCRATCH_BYTES);
    assert!(plan.construction_scratch_bytes >= dense.max(one));
    assert!(plan.construction_bytes >= response::REFERENCE_BYTES + plan.construction_scratch_bytes);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn exact_short_live_and_ancestor_budgets_retain_and_refund_each_owner() {
    let (m, b, ecp) = fixture(1, 2);
    let sites = [Site {
        atom: 0,
        potential: &ecp,
    }];
    let plan = response::work_plan(&Ctx::new(), &m, &b, &sites, settings()).unwrap();
    let exact = Ctx::new().with_memory_limit(plan.construction_bytes);
    let reference = make_ref(&exact, &m, &b, &sites, settings()).unwrap();
    assert_eq!(exact.memory().used(), response::REFERENCE_BYTES);
    drop(reference);
    assert_eq!(exact.memory().used(), 0);
    let held = exact.reserve_memory(1).unwrap();
    assert_eq!(
        make_ref(&exact, &m, &b, &sites, settings())
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(exact.memory().used(), 1);
    drop(held);
    let short = Ctx::new().with_memory_limit(plan.construction_bytes - 1);
    assert_eq!(
        make_ref(&short, &m, &b, &sites, settings())
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);
    let peak = plan
        .construction_bytes
        .max(response::REFERENCE_BYTES + plan.directional_bytes);
    let parent = Ctx::new().with_memory_limit(peak);
    let funded = parent.reserve_memory(peak).unwrap();
    let reference = make_ref(&funded, &m, &b, &sites, settings()).unwrap();
    let held = funded.reserve_memory(1).unwrap();
    assert_eq!(
        reference.directional(&D).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    drop(held);
    let result = reference.directional(&D).unwrap();
    assert_eq!(
        funded.memory().used(),
        response::REFERENCE_BYTES + plan.response_output_bytes
    );
    assert_eq!(
        reference.directional(&D).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    drop(reference);
    assert_eq!(funded.memory().used(), plan.response_output_bytes);
    drop(result);
    assert_eq!(funded.memory().used(), 0);
    assert_eq!(parent.memory().used(), peak);
    drop(funded);
    assert_eq!(parent.memory().used(), 0);
}

#[test]
fn malformed_seeds_sites_settings_and_projected_rank_fail_without_leaks() {
    let ctx = Ctx::new();
    let (m, b, ecp) = fixture(1, 2);
    let sites = [Site {
        atom: 0,
        potential: &ecp,
    }];
    let reference = make_ref(&ctx, &m, &b, &sites, settings()).unwrap();
    for d in [
        vec![],
        vec![[0.; 3]],
        vec![[f64::NAN, 0., 0.]; 2],
        vec![[1.01, 0., 0.]; 2],
    ] {
        assert_eq!(
            reference.directional(&d).unwrap_err().code(),
            "INVALID_INPUT"
        );
        assert_eq!(ctx.memory().used(), response::REFERENCE_BYTES);
    }
    drop(reference);
    let mut duplicate = b.clone();
    duplicate.shells.push(duplicate.shells[0].clone());
    assert_eq!(
        make_ref(&ctx, &m, &duplicate, &sites, settings())
            .unwrap_err()
            .code(),
        "INVALID_INPUT"
    );
    let bad = [Site {
        atom: usize::MAX,
        potential: &ecp,
    }];
    assert!(response::work_plan(&ctx, &m, &b, &bad, settings()).is_err());
    let mut invalid = settings();
    invalid.radial.value.max_rounds = 0;
    assert!(make_ref(&ctx, &m, &b, &sites, invalid).is_err());
    assert_eq!(ctx.memory().used(), 0);
    ctx.cancel_token().cancel();
    assert_eq!(
        make_ref(&ctx, &m, &b, &sites, settings())
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
}

struct Observe {
    base: Ctx,
    scf: AtomicUsize,
    armed: AtomicBool,
    fired: AtomicBool,
    target: &'static str,
    leave: bool,
}
impl ProgressSink for Observe {
    fn emit(&self, p: &Progress) {
        if matches!(p.detail, Detail::ScfIteration { .. }) {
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
fn repeated_directions_do_not_run_scf_and_staged_cancellation_refunds_outputs() {
    let (m, b, ecp) = fixture(-1, 2);
    let sites = [Site {
        atom: 0,
        potential: &ecp,
    }];
    for (target, leave) in [
        ("ecp_extended_radial_grid", false),
        ("model-rohf-response/explicit", true),
        ("cphf/directional/rohf", false),
        ("model-rohf-response/relaxed", true),
    ] {
        let base = Ctx::new();
        let observe = Arc::new(Observe {
            base: base.clone(),
            scf: AtomicUsize::new(0),
            armed: AtomicBool::new(false),
            fired: AtomicBool::new(false),
            target,
            leave,
        });
        let ctx = base.with_progress(observe.clone());
        let reference = make_ref(&ctx, &m, &b, &sites, settings()).unwrap();
        let iterations = observe.scf.load(Ordering::SeqCst);
        assert!(iterations > 0);
        let first = reference.directional(&D).unwrap();
        let second = reference.directional(&D).unwrap();
        assert_eq!(bits(&first), bits(&second));
        drop((first, second));
        assert_eq!(observe.scf.load(Ordering::SeqCst), iterations);
        observe.armed.store(true, Ordering::SeqCst);
        assert_eq!(reference.directional(&D).unwrap_err().code(), "CANCELLED");
        assert!(observe.fired.load(Ordering::SeqCst));
        assert_eq!(ctx.memory().used(), response::REFERENCE_BYTES);
        drop(reference);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn cancellation_during_reference_construction_releases_funded_scratch() {
    let (m, b, ecp) = fixture(1, 2);
    let sites = [Site {
        atom: 0,
        potential: &ecp,
    }];
    for target in ["ecp_extended_radial_grid", "model-rohf-response/reference"] {
        let base = Ctx::new();
        let observe = Arc::new(Observe {
            base: base.clone(),
            scf: AtomicUsize::new(0),
            armed: AtomicBool::new(true),
            fired: AtomicBool::new(false),
            target,
            leave: false,
        });
        let ctx = base.with_progress(observe.clone());
        assert_eq!(
            make_ref(&ctx, &m, &b, &sites, settings())
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
        assert!(observe.fired.load(Ordering::SeqCst));
        if target == "model-rohf-response/reference" {
            assert!(observe.scf.load(Ordering::SeqCst) > 0);
        }
        assert_eq!(ctx.memory().used(), 0);
    }
}

fn make_ref<'a>(
    ctx: &'a Ctx,
    m: &'a qemicore_mol::Molecule,
    b: &'a BasisSet,
    sites: &'a [Site<'a>],
    settings: Settings,
) -> qemicore_common::Result<Reference<'a>> {
    Reference::new(ctx, m, b, sites, settings, Convention::Roothaan)
}
