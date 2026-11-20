use super::*;
use qemicore_common::ctx::{Progress, ProgressSink};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

#[test]
fn cancelling_raw_terms_cannot_hide_unresolved_mixed_refinement() {
    let (mol, basis, _) = fixture(false);
    let model = |coefficient| {
        SemilocalEcp::new(
            LocalEcp::new(11, 10, vec![]).unwrap(),
            vec![
                ProjectorChannel::new(
                    0,
                    vec![
                        GaussianTerm::new(2, 0.6, coefficient).unwrap(),
                        GaussianTerm::new(2, 0.6, -coefficient).unwrap(),
                    ],
                )
                .unwrap(),
            ],
        )
        .unwrap()
    };
    let ctx = Ctx::new();
    let mut settings = mixed::Settings {
        first: analytic::DirectionalSettings {
            value: analytic::Settings {
                tolerance: 1e-6,
                max_rounds: 1,
            },
            derivative_tolerance: 1e-6,
        },
        mixed_tolerance: 1e-6,
    };
    // The largest allowed cancelling coefficients fail earlier raw-term gates
    // too. Keep that refusal, then isolate mixed-channel failure at smaller scale.
    let large = model(1e6);
    assert_eq!(
        mixed::terms(
            &ctx,
            &mol,
            &basis,
            &[Site {
                atom: 0,
                potential: &large
            }],
            [&A, &B],
            envelope(),
            settings
        )
        .unwrap_err()
        .code(),
        "NUMERIC"
    );
    assert_eq!(ctx.memory().used(), 0);
    let model = model(1e4);
    let sites = [Site {
        atom: 0,
        potential: &model,
    }];
    let got = mixed::terms(&ctx, &mol, &basis, &sites, [&A, &B], envelope(), settings).unwrap();
    let report = &got.refinement[0];
    assert_eq!(report.mixed.net.to_bits(), 0_f64.to_bits());
    assert!(report.mixed.term_sum > 1e-13 && report.mixed.term_sum <= 1e-6);
    assert_eq!(report.mixed.terms.len(), 2);
    settings.mixed_tolerance = 1e-13;
    let error =
        mixed::terms(&ctx, &mol, &basis, &sites, [&A, &B], envelope(), settings).unwrap_err();
    assert_eq!(error.code(), "NUMERIC");
    assert!(
        error
            .to_string()
            .contains("failed mixed ECP finest-mesh refinement")
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn complete_nested_dual_peak_exact_short_live_and_parent_admission_refund() {
    let (mol, basis, model) = fixture(false);
    let sites = [Site {
        atom: 0,
        potential: &model,
    }];
    let settings = mixed::Settings::default();
    let quote = mixed::work_plan(&Ctx::new(), &mol, &basis, &sites, envelope(), settings).unwrap();
    assert!(quote.memory_bytes > quote.first.directional_bytes);
    let ctx = Ctx::new().with_memory_limit(quote.memory_bytes);
    let run = |ctx: &Ctx| mixed::terms(ctx, &mol, &basis, &sites, [&A, &B], envelope(), settings);
    let got = run(&ctx).unwrap();
    assert_eq!(ctx.memory().used(), 0); // caller-owned matrices, documented API
    let short = Ctx::new().with_memory_limit(quote.memory_bytes - 1);
    assert_eq!(run(&short).unwrap_err().code(), "MEM_EXCEEDED");
    assert_eq!(short.memory().used(), 0);
    let held = ctx.reserve_memory(1).unwrap();
    assert_eq!(run(&ctx).unwrap_err().code(), "MEM_EXCEEDED");
    assert_eq!(ctx.memory().used(), 1);
    drop(held);
    let parent = Ctx::new().with_memory_limit(quote.memory_bytes);
    let observer = parent.clone();
    let funded = parent.reserve_memory(quote.memory_bytes).unwrap();
    drop(parent);
    let next = run(&funded).unwrap();
    assert_eq!(bits(&got.hamiltonian), bits(&next.hamiltonian));
    assert_eq!(funded.memory().used(), 0);
    assert_eq!(observer.memory().used(), quote.memory_bytes);
    drop(funded);
    assert_eq!(observer.memory().used(), 0);
    let local = [ecp::Site {
        atom: 0,
        potential: model.local(),
    }];
    let short = Ctx::new().with_memory_limit(ecp::mixed::WORKSPACE_BYTES - 1);
    assert_eq!(
        ecp::mixed::terms(&short, &mol, &basis, &local, [&A, &B])
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);
}

struct Cancel {
    ctx: Ctx,
    count: AtomicUsize,
}
impl ProgressSink for Cancel {
    fn emit(&self, p: &Progress) {
        if p.stage.contains("ecp_extended_radial_grid") {
            self.count.fetch_add(1, Ordering::SeqCst);
            self.ctx.cancel_token().cancel();
        }
    }
}

#[test]
fn malformed_seeds_controls_geometry_and_live_cancellation_return_no_partial_operator() {
    let (mol, basis, model) = fixture(false);
    let sites = [Site {
        atom: 0,
        potential: &model,
    }];
    let ctx = Ctx::new();
    for bad in [
        vec![],
        vec![[f64::NAN, 0., 0.]; 2],
        vec![[0., f64::INFINITY, 0.]; 2],
        vec![[0., 0., 1.01]; 2],
    ] {
        for directions in [
            [bad.as_slice(), B.as_slice()],
            [A.as_slice(), bad.as_slice()],
        ] {
            assert_eq!(
                mixed::terms(
                    &ctx,
                    &mol,
                    &basis,
                    &sites,
                    directions,
                    envelope(),
                    mixed::Settings::default()
                )
                .unwrap_err()
                .code(),
                "INVALID_INPUT"
            );
            assert_eq!(ctx.memory().used(), 0);
        }
    }
    for tolerance in [f64::NAN, 0., 1e-5] {
        let s = mixed::Settings {
            mixed_tolerance: tolerance,
            ..Default::default()
        };
        assert!(mixed::work_plan(&ctx, &mol, &basis, &sites, envelope(), s).is_err());
    }
    let mut s = mixed::Settings::default();
    s.first.value.max_rounds = 3;
    assert!(mixed::work_plan(&ctx, &mol, &basis, &sites, envelope(), s).is_err());
    let mut bad = basis.clone();
    bad.shells[0].atom = mol.len();
    assert!(
        mixed::work_plan(
            &ctx,
            &mol,
            &bad,
            &sites,
            envelope(),
            mixed::Settings::default()
        )
        .is_err()
    );
    let sink = Arc::new(Cancel {
        ctx: ctx.clone(),
        count: AtomicUsize::new(0),
    });
    let ctx = ctx.with_progress(sink.clone());
    assert_eq!(
        mixed::terms(
            &ctx,
            &mol,
            &basis,
            &sites,
            [&A, &B],
            envelope(),
            mixed::Settings::default()
        )
        .unwrap_err()
        .code(),
        "CANCELLED"
    );
    assert!(sink.count.load(Ordering::SeqCst) > 0);
    assert_eq!(ctx.memory().used(), 0);
    assert_eq!(
        mixed::work_plan(
            &ctx,
            &mol,
            &basis,
            &sites,
            envelope(),
            mixed::Settings::default()
        )
        .unwrap_err()
        .code(),
        "CANCELLED"
    );
}

#[test]
fn site_order_and_nuclear_analytic_curvature_are_independent_of_assignment_order() {
    let (mol, basis, model) = fixture(true);
    let h = SemilocalEcp::new(
        LocalEcp::new(1, 0, vec![GaussianTerm::new(2, 0.4, -0.2).unwrap()]).unwrap(),
        vec![ProjectorChannel::new(0, vec![GaussianTerm::new(0, 0.6, 0.15).unwrap()]).unwrap()],
    )
    .unwrap();
    let sites = [
        Site {
            atom: 0,
            potential: &model,
        },
        Site {
            atom: 1,
            potential: &h,
        },
    ];
    let ctx = Ctx::new();
    let run = |s: &[Site<'_>]| {
        mixed::terms(
            &ctx,
            &mol,
            &basis,
            s,
            [&A, &B],
            envelope(),
            mixed::Settings::default(),
        )
        .unwrap()
    };
    let got = run(&sites);
    let next = run(&[sites[1], sites[0]]);
    assert_eq!(bits(&got.hamiltonian), bits(&next.hamiltonian));
    assert_eq!(got.refinement, next.refinement);
    let r = [
        mol.atoms[0].position.x - mol.atoms[1].position.x,
        mol.atoms[0].position.y - mol.atoms[1].position.y,
        mol.atoms[0].position.z - mol.atoms[1].position.z,
    ];
    let distance = r.iter().map(|v| v * v).sum::<f64>().sqrt();
    let mut exact = 0.;
    for i in 0..3 {
        for j in 0..3 {
            let hessian = 3. * r[i] * r[j] / distance.powi(5)
                - if i == j { 1. / distance.powi(3) } else { 0. };
            exact += (A[0][i] - A[1][i]) * hessian * (B[0][j] - B[1][j]);
        }
    }
    close(got.hamiltonian.nuclear_repulsion_mixed, exact, 2e-15);
    assert_eq!(ctx.memory().used(), 0);
}
