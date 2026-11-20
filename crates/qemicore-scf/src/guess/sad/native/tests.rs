use super::*;
use qemicore_common::ctx::{Detail, Progress, ProgressSink};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

fn bits(atom: &SphericalAtom) -> (Vec<u64>, u32, u64) {
    (
        atom.density
            .as_slice()
            .iter()
            .map(|v| v.to_bits())
            .collect(),
        atom.iterations,
        atom.change.to_bits(),
    )
}

#[test]
fn admitted_atoms_reproduce_legacy_density_and_stopping_bits() {
    for (z, name) in [(2, "cc-pVDZ"), (6, "STO-3G"), (8, "6-31G")] {
        let initial = NativeAtomPlan::new(&Ctx::new(), z, name).unwrap();
        let expected =
            super::super::spherical_atom(&Ctx::new(), z, initial.basis(), &MdEngine, 1e-9, 200)
                .unwrap();
        let quote = initial.workspace_bytes();
        for threads in [1, 2, 8] {
            let ctx = Ctx::new().with_memory_limit(quote);
            let plan = NativeAtomPlan::new(&ctx, z, name).unwrap();
            assert_eq!(plan.workspace_bytes(), quote);
            let actual = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| plan.run(&ctx, 1e-9, 200))
                .unwrap();
            assert_eq!(bits(&actual), bits(&expected));
            assert_eq!(ctx.memory().used(), 0);
        }
    }
}

struct AdmissionProbe {
    owner: Ctx,
    expected: u64,
    entered: AtomicUsize,
    cancel: bool,
}
impl ProgressSink for AdmissionProbe {
    fn emit(&self, progress: &Progress) {
        if progress.stage.ends_with("native-spherical-atom/iteration")
            && matches!(progress.detail, Detail::Enter)
        {
            assert_eq!(self.owner.memory().used(), self.expected);
            self.entered.fetch_add(1, Ordering::Relaxed);
            if self.cancel {
                self.owner.cancel_token().cancel();
            }
        }
    }
}

#[test]
fn short_and_occupied_budgets_refuse_before_provider_stage() {
    let quote = NativeAtomPlan::new(&Ctx::new(), 2, "STO-3G")
        .unwrap()
        .workspace_bytes();
    for held_bytes in [0, 1 << 20] {
        let owner = Ctx::new().with_memory_limit(quote - 1 + held_bytes);
        let held = Reservation::new(&owner, held_bytes).unwrap();
        let probe = Arc::new(AdmissionProbe {
            owner: owner.clone(),
            expected: quote + held_bytes,
            entered: AtomicUsize::new(0),
            cancel: false,
        });
        let ctx = owner.clone().with_progress(probe.clone());
        let plan = NativeAtomPlan::new(&ctx, 2, "STO-3G").unwrap();
        let error = plan.run(&ctx, 1e-9, 200).unwrap_err();
        let QError::MemoryExceeded {
            requested_bytes,
            available_bytes,
        } = error
        else {
            panic!("expected memory refusal, got {error:?}");
        };
        assert_eq!(requested_bytes, quote);
        assert_eq!(available_bytes, quote - 1);
        assert_eq!(probe.entered.load(Ordering::Relaxed), 0);
        assert_eq!(ctx.memory().used(), held_bytes);
        drop(held);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn exact_owner_is_live_at_entry_and_cancellation_releases_it() {
    for cancel in [false, true] {
        let plan = NativeAtomPlan::new(&Ctx::new(), 2, "STO-3G").unwrap();
        let quote = plan.workspace_bytes();
        let owner = Ctx::new().with_memory_limit(quote);
        let probe = Arc::new(AdmissionProbe {
            owner: owner.clone(),
            expected: quote,
            entered: AtomicUsize::new(0),
            cancel,
        });
        let ctx = owner.clone().with_progress(probe.clone());
        let result = plan.run(&ctx, 1e-9, 200);
        if cancel {
            assert_eq!(result.unwrap_err().code(), "CANCELLED");
        } else {
            assert!(result.is_ok());
        }
        assert_eq!(probe.entered.load(Ordering::Relaxed), 1);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn bounded_iteration_keeps_best_effort_reference_without_claiming_convergence() {
    let plan = NativeAtomPlan::new(&Ctx::new(), 8, "6-31G").unwrap();
    let expected =
        super::super::spherical_atom(&Ctx::new(), 8, plan.basis(), &MdEngine, 1e-14, 1).unwrap();
    let ctx = Ctx::new().with_memory_limit(plan.workspace_bytes());
    let actual = plan.run(&ctx, 1e-14, 1).unwrap();
    assert_eq!(bits(&actual), bits(&expected));
    assert_eq!(actual.iterations, 1);
    assert!(actual.change > 1e-14);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn preparation_uses_actual_element_basis_and_refuses_invalid_controls() {
    let ctx = Ctx::new();
    let small = NativeAtomPlan::new(&ctx, 2, "STO-3G").unwrap();
    let carbon = NativeAtomPlan::new(&ctx, 6, "STO-3G").unwrap();
    assert_eq!(small.basis().n_functions(), 1);
    assert_eq!(carbon.basis().n_functions(), 5);
    assert!(carbon.workspace_bytes() > small.workspace_bytes());
    for (convergence, iterations) in [
        (f64::NAN, 1),
        (f64::INFINITY, 1),
        (0., 1),
        (-1., 1),
        (1e-9, 0),
    ] {
        let plan = NativeAtomPlan::new(&ctx, 2, "STO-3G").unwrap();
        assert_eq!(
            plan.run(&ctx, convergence, iterations).unwrap_err().code(),
            "INVALID_INPUT"
        );
    }
    assert!(total(u64::MAX, 1, 1).is_err());
    assert!(total(1, u64::MAX, 1).is_err());
    assert!(total(1, 1, usize::MAX).is_err());
    assert!(total(1, 1, 0).is_err());
    assert!(NativeAtomPlan::new(&ctx, 0, "STO-3G").is_err());
    assert!(NativeAtomPlan::new(&ctx, 2, "not-embedded").is_err());
    let plan = NativeAtomPlan::new(&ctx, 2, "STO-3G").unwrap();
    ctx.cancel_token().cancel();
    assert_eq!(
        NativeAtomPlan::new(&ctx, 2, "STO-3G").unwrap_err().code(),
        "CANCELLED"
    );
    assert_eq!(plan.run(&ctx, 1e-9, 200).unwrap_err().code(), "CANCELLED");
    assert_eq!(ctx.memory().used(), 0);
}
