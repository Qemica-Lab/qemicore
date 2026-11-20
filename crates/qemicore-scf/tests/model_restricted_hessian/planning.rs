use super::*;
use qemicore_common::ctx::{Progress, ProgressSink};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

#[derive(Default)]
struct Events(AtomicUsize);
impl ProgressSink for Events {
    fn emit(&self, _: &Progress) {
        self.0.fetch_add(1, Ordering::SeqCst);
    }
}

pub(super) fn same(a: hessian::WorkPlan, b: hessian::WorkPlan) {
    assert_eq!(a.coordinates, b.coordinates);
    assert_eq!(a.pairs, b.pairs);
    assert_eq!(a.output_bytes, b.output_bytes);
    assert_eq!(a.additional_bytes, b.additional_bytes);
    assert_eq!(a.mixed_integrals.first, b.mixed_integrals.first);
    assert_eq!(
        a.mixed_integrals.memory_bytes,
        b.mixed_integrals.memory_bytes
    );
}

#[test]
fn pre_scf_quote_matches_live_plan_and_funds_the_complete_hessian() {
    let (m, b, ecp) = fixture(0, 1);
    let sites = [Site {
        atom: 0,
        potential: &ecp,
    }];
    let ctx = Ctx::new();
    let plan = hessian::work_plan(
        &ctx,
        &m,
        &b,
        &sites,
        settings(),
        hessian::Settings::default(),
    )
    .unwrap();
    assert_eq!(ctx.memory().used(), 0);
    assert_eq!(
        plan.required_bytes,
        plan.reference
            .construction_bytes
            .max(response::REFERENCE_BYTES + plan.hessian.additional_bytes)
    );
    let parent = Ctx::new().with_memory_limit(plan.required_bytes);
    let funded = parent.reserve_memory(plan.required_bytes).unwrap();
    let r = Reference::new(&funded, &m, &b, &sites, settings()).unwrap();
    assert_eq!(plan.reference, r.work_plan());
    same(
        plan.hessian,
        r.hessian_work_plan(hessian::Settings::default()).unwrap(),
    );
    let h = r.hessian(hessian::Settings::default()).unwrap();
    same(plan.hessian, h.work_plan);
    assert_eq!(
        funded.memory().used(),
        response::REFERENCE_BYTES + plan.hessian.output_bytes
    );
    drop(r);
    assert_eq!(funded.memory().used(), plan.hessian.output_bytes);
    drop(h);
    assert_eq!(funded.memory().used(), 0);
    drop(funded);
    assert_eq!(parent.memory().used(), 0);
}

#[test]
fn zero_raw_terms_are_retained_but_local_only_sites_are_not_reports() {
    let (m, b, _) = fixture(0, 1);
    let ecp = SemilocalEcp::new(
        LocalEcp::new(11, 10, vec![]).unwrap(),
        vec![ProjectorChannel::new(0, vec![GaussianTerm::new(0, 0.6, 0.).unwrap(); 9]).unwrap()],
    )
    .unwrap();
    let hydrogen = SemilocalEcp::new(LocalEcp::new(1, 0, vec![]).unwrap(), vec![]).unwrap();
    let sites = [
        Site {
            atom: 1,
            potential: &hydrogen,
        },
        Site {
            atom: 0,
            potential: &ecp,
        },
    ];
    let ctx = Ctx::new();
    for rounds in [1, 2] {
        let mut controls = settings();
        controls.radial.value.max_rounds = rounds;
        let plan = hessian::work_plan(&ctx, &m, &b, &sites, controls, hessian::Settings::default())
            .unwrap();
        let reversed = [sites[1], sites[0]];
        same(
            plan.hessian,
            hessian::work_plan(
                &ctx,
                &m,
                &b,
                &reversed,
                controls,
                hessian::Settings::default(),
            )
            .unwrap()
            .hessian,
        );
        let r = Reference::new(&ctx, &m, &b, &sites, controls).unwrap();
        same(
            plan.hessian,
            r.hessian_work_plan(hessian::Settings::default()).unwrap(),
        );
        assert_eq!(r.state().model.refinement.len(), 1);
        assert_eq!(r.state().model.refinement[0].value.terms.len(), 9);
        let h = r.hessian(hessian::Settings::default()).unwrap();
        for pair in &h.refinement {
            assert_eq!(pair.sites.len(), 1);
            for changes in [
                &pair.sites[0].value,
                &pair.sites[0].first[0],
                &pair.sites[0].first[1],
                &pair.sites[0].mixed,
            ] {
                assert_eq!(changes.terms.len(), 9);
            }
        }
        drop(h);
        drop(r);
        assert_eq!(ctx.memory().used(), 0);
    }
    let local = SemilocalEcp::new(LocalEcp::new(11, 10, vec![]).unwrap(), vec![]).unwrap();
    let sites = [Site {
        atom: 0,
        potential: &local,
    }];
    let plan = hessian::work_plan(
        &ctx,
        &m,
        &b,
        &sites,
        settings(),
        hessian::Settings::default(),
    )
    .unwrap();
    let r = Reference::new(&ctx, &m, &b, &sites, settings()).unwrap();
    same(
        plan.hessian,
        r.hessian_work_plan(hessian::Settings::default()).unwrap(),
    );
    assert!(r.state().model.refinement.is_empty());
}

#[test]
fn planning_32_aos_needs_no_scf_rank_or_execution_sized_budget() {
    let (m, mut b, ecp) = fixture(0, 1);
    // Deliberately rank deficient: a plan cannot certify electronic convergence.
    b.shells = vec![b.shells[0].clone(); 32];
    let sites = [Site {
        atom: 0,
        potential: &ecp,
    }];
    let events = Arc::new(Events::default());
    let ctx = Ctx::new()
        .with_memory_limit(8 << 20)
        .with_progress(events.clone());
    let plan = hessian::work_plan(
        &ctx,
        &m,
        &b,
        &sites,
        settings(),
        hessian::Settings::default(),
    )
    .unwrap();
    assert_eq!(plan.reference.integrals.functions, 32);
    assert_eq!(plan.hessian.mixed_integrals.first, plan.reference.integrals);
    assert!(
        plan.reference.construction_scratch_bytes
            >= qemicore_ints::MdEngine::eri_dense_workspace_bytes(&ctx, &b).unwrap()
    );
    assert!(plan.required_bytes > ctx.memory().limit());
    assert_eq!(events.0.load(Ordering::SeqCst), 0);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn planning_prices_every_zero_term_at_the_32_site_boundary() {
    let m = Molecule::new(
        (0..32)
            .map(|i| Atom::new("Na", Point::bohr(0.2 * f64::from(i), 0., 0.)).unwrap())
            .collect(),
        0,
        1,
    )
    .unwrap();
    let b = BasisSet {
        name: "planning-only 32-site shape".into(),
        shells: m
            .atoms
            .iter()
            .enumerate()
            .map(|(i, a)| Shell::new(0, vec![0.7], &[1.], a.position, i).unwrap())
            .collect(),
    };
    let ecp = SemilocalEcp::new(
        LocalEcp::new(11, 10, vec![]).unwrap(),
        (0..3)
            .map(|l| {
                ProjectorChannel::new(l, vec![GaussianTerm::new(0, 0.6, 0.).unwrap(); 16]).unwrap()
            })
            .collect(),
    )
    .unwrap();
    let sites: Vec<_> = (0..32)
        .map(|atom| Site {
            atom,
            potential: &ecp,
        })
        .collect();
    let ctx = Ctx::new().with_memory_limit(8 << 20);
    let plan = hessian::work_plan(
        &ctx,
        &m,
        &b,
        &sites,
        settings(),
        hessian::Settings::default(),
    )
    .unwrap();
    assert_eq!(plan.hessian.coordinates, 96);
    assert_eq!(plan.hessian.pairs, 4656);
    // Even ignoring Vec capacity and site/pair headers, all four mixed raw
    // channels alone require this many bytes. Filtering zero amplitudes would
    // underprice this by hundreds of MiB despite the zero net potential.
    let floor = 4656
        * 32
        * 4
        * 48
        * size_of::<qemicore_ints::relativistic::semilocal::analytic::TermChange>();
    assert!(plan.hessian.output_bytes > floor as u64);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn planning_refunds_short_live_and_parent_scratch_and_honors_cancellation() {
    let (m, b, ecp) = fixture(0, 1);
    let sites = [Site {
        atom: 0,
        potential: &ecp,
    }];
    let plan = |ctx: &Ctx| {
        hessian::work_plan(
            ctx,
            &m,
            &b,
            &sites,
            settings(),
            hessian::Settings::default(),
        )
    };
    let short = Ctx::new().with_memory_limit(1);
    assert_eq!(plan(&short).unwrap_err().code(), "MEM_EXCEEDED");
    assert_eq!(short.memory().used(), 0);
    let parent = Ctx::new().with_memory_limit(8 << 20);
    let funded = parent.reserve_memory(8 << 20).unwrap();
    let held = funded.reserve_memory((8 << 20) - 1).unwrap();
    assert_eq!(plan(&funded).unwrap_err().code(), "MEM_EXCEEDED");
    assert_eq!(funded.memory().used(), (8 << 20) - 1);
    assert_eq!(plan(&parent).unwrap_err().code(), "MEM_EXCEEDED");
    drop(held);
    plan(&funded).unwrap();
    assert_eq!(funded.memory().used(), 0);
    drop(funded);
    assert_eq!(parent.memory().used(), 0);
    parent.cancel_token().cancel();
    assert_eq!(plan(&parent).unwrap_err().code(), "CANCELLED");
    assert_eq!(parent.memory().used(), 0);
}

#[test]
fn pre_scf_planner_refuses_invalid_controls_sites_and_valence_occupation() {
    let ctx = Ctx::new();
    let (m, b, ecp) = fixture(0, 1);
    let sites = [Site {
        atom: 0,
        potential: &ecp,
    }];
    for mixed_tolerance in [0., -1., 1e-14, 1e-5, f64::NAN, f64::INFINITY] {
        assert_eq!(
            hessian::work_plan(
                &ctx,
                &m,
                &b,
                &sites,
                settings(),
                hessian::Settings { mixed_tolerance }
            )
            .unwrap_err()
            .code(),
            "INVALID_INPUT"
        );
    }
    let mut controls = [settings(); 4];
    controls[0].radial.value.max_rounds = 0;
    controls[1].radial.value.tolerance = f64::NAN;
    controls[2].radial.derivative_tolerance = 1e-14;
    controls[3].envelope.exponent_ratio = 0;
    for controls in controls {
        assert_eq!(
            hessian::work_plan(&ctx, &m, &b, &sites, controls, hessian::Settings::default())
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
    }
    for bad in [
        vec![sites[0], sites[0]],
        vec![Site {
            atom: 2,
            potential: &ecp,
        }],
    ] {
        assert_eq!(
            hessian::work_plan(&ctx, &m, &b, &bad, settings(), hessian::Settings::default())
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
    }
    let (empty, b, ecp) = fixture(2, 1);
    let sites = [Site {
        atom: 0,
        potential: &ecp,
    }];
    assert_eq!(
        hessian::work_plan(
            &ctx,
            &empty,
            &b,
            &sites,
            settings(),
            hessian::Settings::default()
        )
        .unwrap_err()
        .code(),
        "INVALID_INPUT"
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn unequal_valence_occupations_are_not_a_restricted_hessian() {
    let ctx = Ctx::new();
    let (m, b, ecp) = fixture(1, 2);
    let sites = [Site {
        atom: 0,
        potential: &ecp,
    }];
    assert_eq!(
        hessian::work_plan(
            &ctx,
            &m,
            &b,
            &sites,
            settings(),
            hessian::Settings::default()
        )
        .unwrap_err()
        .code(),
        "INVALID_INPUT"
    );
    assert_eq!(ctx.memory().used(), 0);
}
