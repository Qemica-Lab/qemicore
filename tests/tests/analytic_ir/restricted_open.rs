//! ROHF analytic IR with the ordinary numerical nuclear Hessian.
use super::*;

fn open() -> JobSpec {
    let mut spec = radical();
    spec.method.method = "ROHF".into();
    spec
}

#[test]
fn rohf_ir_agrees_with_two_dipole_steps_for_radicals_and_one_electron() {
    let mut water = job("O 0 0 0\nH 0.758 0 0.586\nH -0.7 0.1 0.6", 1);
    water.mol.mult = 2;
    water.method.method = "ROHF".into();
    let mut hydrogen = job("H 0 0 0\nH 1.0 0.1 0.05", 1);
    hydrogen.mol.mult = 2;
    hydrogen.method.method = "ROHF".into();
    let cases = vec![open(), water, hydrogen].into_boxed_slice();
    compare_difference_routes(&cases, "ROHF");
}

#[test]
fn rohf_ir_admission_identity_thread_bits_and_atomic_zero_cost() {
    check_open_admission(&open(), "ROHF");
    let mut spec = open();
    spec.engine.convergence = None;
    spec.engine.max_iterations = None;
    let result = run(&Ctx::new(), &spec);
    check_reference(&result, "ROHF");
    assert!(result.freq_analytic.is_none());
    assert!(result.freq.as_ref().unwrap().step > 0.);
}

#[test]
fn rohf_ir_cache_primary_matching_cancellation_and_missing_convention() {
    check_open_cache(&open(), "ROHF");
    let ctx = Ctx::new();
    let spec = open();
    let mut store = SqliteStore::in_memory().unwrap();
    let mut stale = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
    stale
        .freq
        .as_mut()
        .unwrap()
        .infrared_analytic
        .as_mut()
        .unwrap()
        .reference_convention = None;
    store
        .record(&CacheKey::of(&spec).unwrap(), &stale, None)
        .unwrap();
    let fresh = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
    assert!(!fresh.run.cached);
    check_reference(&fresh, "ROHF");
}

#[test]
fn rohf_ir_audit_detects_consistent_sign_tampering() {
    check_open_audit(&open());
}

#[test]
fn rohf_ir_closed_shell_isotopes_and_projected_primary_refusal() {
    check_open_limits("ROHF");
    let mut hydrogen = job("H 0 0 0\nH 0 0 0.74", 0);
    hydrogen.method.method = "ROHF".into();
    let dark = run(&Ctx::new(), &hydrogen);
    assert!(block(&dark).intensities_km_mol[0].unwrap() < 1e-10);
}

#[test]
fn rohf_ir_reuses_one_additional_reference_across_multiple_modes() {
    use qemicore_common::ctx::{Detail, Progress, ProgressSink};
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    struct Count(AtomicUsize);
    impl ProgressSink for Count {
        fn emit(&self, progress: &Progress) {
            if progress.stage.contains("analytic_ir")
                && matches!(progress.detail, Detail::ScfIteration { .. })
            {
                self.0.fetch_add(1, Ordering::Relaxed);
            }
        }
    }
    let mut spec = job("O 0 0 0\nH 0.758 0 0.586\nH -0.7 0.1 0.6", 1);
    spec.mol.mult = 2;
    spec.method.method = "ROHF".into();
    let counter = Arc::new(Count(AtomicUsize::new(0)));
    let result = run(&Ctx::new().with_progress(counter.clone()), &spec);
    let ir = block(&result);
    assert!(ir.response_evaluations > 1);
    assert_eq!(ir.scf_evaluations, 1);
    assert_eq!(
        counter.0.load(Ordering::Relaxed),
        ir.reference_iterations.unwrap() as usize
    );
}
