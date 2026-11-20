//! Standalone KS analytic IR jobs over unchanged numerical normal modes.
use super::*;

fn spec(open: bool, functional: &str) -> JobSpec {
    let mut s = job(
        if open {
            "Li 0 0 0\nH 1.2 0.1 -0.05"
        } else {
            "He 0 0 0\nH 0.8 0.1 -0.05"
        },
        1,
    );
    s.method.method = if open { "UHF" } else { "RHF" }.into();
    s.mol.mult = if open { 2 } else { 1 };
    s.method.functional = functional.into();
    s.engine.grid = Some(
        serde_json::from_value(json!({"radial":24,"angular_degree":11,"prune":false})).unwrap(),
    );
    s
}

pub(super) fn check_ks(result: &CalcResult, open: bool) {
    let ir = block(result);
    assert_eq!(ir.reference, if open { "UKS" } else { "RKS" });
    assert_eq!(
        ir.algorithm,
        format!(
            "native-{}-nuclear-cpks-ir-v1",
            ir.reference.to_ascii_lowercase()
        )
    );
    assert!(ir.reference_convention.is_none());
    let ks = ir.kohn_sham.as_ref().unwrap();
    assert_eq!(
        ks.residual_convention,
        "true-relative-gmres-orbital-equation"
    );
    let positive = result
        .freq
        .as_ref()
        .unwrap()
        .wavenumbers
        .iter()
        .filter(|&&w| w > 0.)
        .count();
    assert_eq!(ir.response_evaluations, positive);
    assert_eq!(ir.scf_evaluations, usize::from(positive > 0));
    if positive > 0 {
        assert!(ks.grid_points.unwrap() > 0);
        assert!(ir.primary_density_max_difference.unwrap() <= 2e-7);
        assert!(ir.primary_energy_difference_hartree.unwrap() <= 2e-7);
    } else {
        assert!(ks.grid_points.is_none());
        assert!(ir.primary_density_max_difference.is_none());
    }
    for m in ir.modes.iter().flatten() {
        assert!(m.relative_residual <= qemicore_scf::cpks::TOLERANCE);
    }
}

#[test]
fn rks_uks_ir_matches_both_displacement_steps_without_changing_modes() {
    for open in [false, true] {
        for functional in ["SVWN", "PBE0"] {
            let s = spec(open, functional);
            let a = run(&Ctx::new(), &s);
            check_ks(&a, open);
            assert!(block(&a).response_evaluations > 0);
            // Predeclared same gates as HF: BOTH steps, no best-step selection.
            for step in [0.001, 0.0005] {
                let mut fd = s.clone();
                fd.engine.ir_response = None;
                fd.engine.ir_step = Some(step);
                let b = run(&Ctx::new(), &fd);
                assert_eq!(
                    a.freq.as_ref().unwrap().normal_modes,
                    b.freq.as_ref().unwrap().normal_modes
                );
                assert_eq!(
                    a.freq.as_ref().unwrap().wavenumbers,
                    b.freq.as_ref().unwrap().wavenumbers
                );
                let numerical = b.freq.as_ref().unwrap().infrared.as_ref().unwrap();
                for (a, b) in block(&a)
                    .dipole_derivatives_au
                    .iter()
                    .zip(&numerical.dipole_derivatives_au)
                {
                    match (a, b) {
                        (Some(a), Some(b)) => {
                            for (&a, &b) in a.iter().zip(b) {
                                assert!(
                                    (a - b).abs() <= 2e-7 + 2e-4 * b.abs(),
                                    "{open} {functional}: {a} {b}"
                                );
                            }
                        }
                        (None, None) => (),
                        _ => panic!("mode mismatch"),
                    }
                }
                for (a, b) in block(&a)
                    .intensities_km_mol
                    .iter()
                    .flatten()
                    .zip(numerical.intensities_km_mol.iter().flatten())
                {
                    assert!((a - b).abs() <= 1e-3 + 5e-4 * b.abs());
                }
            }
            let report = qemicore_common::report::markdown::render(&a).unwrap();
            assert!(report.contains("true relative GMRES"));
            let round: CalcResult =
                serde_json::from_value(serde_json::to_value(&a).unwrap()).unwrap();
            assert_eq!(round.freq, a.freq);
        }
    }
}

#[test]
fn ks_ir_memory_identity_custom_mixtures_and_thread_bits() {
    let s = spec(false, "PBE0");
    let a = run(&Ctx::new(), &s);
    let canonical = resolve(&s).unwrap().spec;
    assert_eq!(
        canonical.content_hash().unwrap(),
        resolve(&canonical).unwrap().spec.content_hash().unwrap()
    );
    let bytes = qemicore_workflow::plan(&s, u64::MAX)
        .unwrap()
        .memory
        .required_bytes;
    let limited = Ctx::new().with_memory_limit(bytes);
    let admitted = run(&limited, &s);
    assert_eq!(admitted.freq, a.freq);
    let low = Ctx::new().with_memory_limit(bytes - 1);
    let refused = execute(&low, &s).unwrap();
    assert_eq!(refused.status, Status::Fail);
    assert_eq!(refused.error.as_ref().unwrap().code(), "MEM_EXCEEDED");
    assert_eq!(low.memory().used(), 0);
    for threads in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let b = pool.install(|| run(&Ctx::new(), &s));
        assert_eq!(b.freq, a.freq);
        assert_eq!(b.run.id, a.run.id);
    }
    let mut mixture = s.clone();
    mixture.method.functional.clear();
    mixture.method.xc = Some(
        serde_json::from_value(json!({"label":"same-label","exact":0.25,
        "terms":[[0.75,"pbe-x"],[1.0,"pbe-c"]]}))
        .unwrap(),
    );
    let b = run(&Ctx::new(), &mixture);
    assert_eq!(
        block(&a).dipole_derivatives_au,
        block(&b).dipole_derivatives_au
    );
    assert_ne!(a.run.id, b.run.id);
    mixture.method.xc.as_mut().unwrap().exact = 0.3;
    let c = run(&Ctx::new(), &mixture);
    assert_ne!(b.run.id, c.run.id);
    assert_ne!(
        block(&b).dipole_derivatives_au,
        block(&c).dipole_derivatives_au
    );
}

#[test]
fn ks_ir_cache_rejects_missing_or_wrong_functional_grid_solver_evidence() {
    let ctx = Ctx::new();
    let s = spec(true, "PBE0");
    let mut store = SqliteStore::in_memory().unwrap();
    let original = execute_cached(&ctx, &s, Some(&mut store)).unwrap();
    check_ks(&original, true);
    assert!(
        execute_cached(&ctx, &s, Some(&mut store))
            .unwrap()
            .run
            .cached
    );
    for fault in 0..6 {
        let mut stale = original.clone();
        let ir = stale
            .freq
            .as_mut()
            .unwrap()
            .infrared_analytic
            .as_mut()
            .unwrap();
        match fault {
            0 => ir.kohn_sham = None,
            1 => ir.kohn_sham.as_mut().unwrap().exact_exchange = 0.5,
            2 => ir.kohn_sham.as_mut().unwrap().grid.radial = Some(25),
            3 => ir.kohn_sham.as_mut().unwrap().residual_convention = "cg".into(),
            4 => ir.primary_density_max_difference = None,
            _ => ir.response_tolerance = 1e-3,
        }
        store
            .record(&CacheKey::of(&s).unwrap(), &stale, None)
            .unwrap();
        let fresh = execute_cached(&ctx, &s, Some(&mut store)).unwrap();
        assert!(!fresh.run.cached, "fault={fault}");
        check_ks(&fresh, true);
    }
    ctx.cancel_token().cancel();
    assert!(matches!(
        execute_cached(&ctx, &s, Some(&mut store)),
        Err(QError::Cancelled { .. })
    ));
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn ks_ir_atomic_zero_cost_and_unsupported_combinations() {
    let mut atom = spec(false, "SVWN");
    atom.mol.geom = "He 0 0 0".into();
    atom.mol.charge = 0;
    let a = run(&Ctx::new(), &atom);
    check_ks(&a, false);
    assert_eq!(block(&a).scf_evaluations, 0);
    for case in 0..6 {
        let mut s = spec(false, "PBE0");
        match case {
            0 => {
                s.engine.hessian_response = Some("analytic".into());
                s.engine.hessian_step = Some(0.001);
            }
            1 => s.engine.fock = Some("df".into()),
            2 => s.method.method = "ROHF".into(),
            3 => s.engine.ir_step = Some(0.001),
            4 => s.method.basis = "cc-pV[DT]Z".into(),
            _ => s.task.target = Some("1 kcal/mol".into()),
        }
        assert!(resolve(&s).is_err(), "case {case}");
    }
    let mut s = spec(false, "PBE0");
    s.engine.linear_dependency_threshold = Some(0.9);
    let refused = execute(&Ctx::new(), &s).unwrap();
    assert_eq!(refused.status, Status::Fail);
    assert!(
        refused
            .error
            .as_ref()
            .unwrap()
            .to_string()
            .contains("projected")
    );
}

#[test]
fn ks_ir_full_audit_isotopes_and_combined_raman() {
    let mut s = spec(false, "PBE0");
    check_open_audit(&s);
    s.engine.thermo = Some(serde_json::from_value(json!({"masses_u":[4.0026,2.0141]})).unwrap());
    s.engine.raman_step = Some(0.001);
    let bytes = qemicore_workflow::plan(&s, u64::MAX)
        .unwrap()
        .memory
        .required_bytes;
    let a = run(&Ctx::new().with_memory_limit(bytes), &s);
    check_ks(&a, false);
    assert!(
        a.freq
            .as_ref()
            .unwrap()
            .raman
            .as_ref()
            .unwrap()
            .kohn_sham
            .is_some()
    );
    assert_eq!(
        a.freq
            .as_ref()
            .unwrap()
            .normal_modes
            .as_ref()
            .unwrap()
            .masses_u,
        vec![4.0026, 2.0141]
    );
}

#[test]
fn ks_ir_reuses_one_reference_across_modes_and_live_cancellation_releases_memory() {
    use qemicore_common::ctx::{Detail, Progress, ProgressSink};
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    struct Watch {
        base: Ctx,
        count: AtomicUsize,
        cancel: bool,
    }
    impl ProgressSink for Watch {
        fn emit(&self, p: &Progress) {
            if p.stage.contains("analytic_ks_ir") && matches!(p.detail, Detail::ScfIteration { .. })
            {
                self.count.fetch_add(1, Ordering::Relaxed);
            }
            if self.cancel
                && p.stage.ends_with("molecular-ks-dipole")
                && matches!(p.detail, Detail::Enter)
            {
                self.base.cancel_token().cancel();
            }
        }
    }
    for cancel in [false, true] {
        let mut s = spec(false, "PBE0");
        if !cancel {
            s.mol.geom = "O 0 0 0\nH 0.758 0 0.586\nH -0.758 0 0.586".into();
            s.mol.charge = 0;
        }
        let base = Ctx::new();
        let watch = Arc::new(Watch {
            base: base.clone(),
            count: AtomicUsize::new(0),
            cancel,
        });
        let ctx = base.with_progress(watch.clone());
        let result = execute(&ctx, &s).unwrap();
        if cancel {
            assert_eq!(result.status, Status::Fail);
            assert_eq!(result.error.as_ref().unwrap().code(), "CANCELLED");
        } else {
            assert_ne!(result.status, Status::Fail, "{:?}", result.error);
            let ir = block(&result);
            assert!(ir.response_evaluations > 1);
            assert_eq!(ir.scf_evaluations, 1);
            assert_eq!(
                watch.count.load(Ordering::Relaxed),
                ir.reference_iterations.unwrap() as usize
            );
        }
        assert_eq!(ctx.memory().used(), 0);
    }
}
