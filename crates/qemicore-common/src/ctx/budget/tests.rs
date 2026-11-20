use super::*;
use crate::ctx::{DeterminismTier, Progress, ProgressSink};
use std::sync::{Barrier, Mutex};

#[test]
fn exact_quota_and_one_short_admission_share_capacity_without_double_charging() {
    let parent = Ctx::new().with_memory_limit(64);
    parent.memory().reserve(10).unwrap();
    assert!(matches!(
        parent.reserve_memory(55).unwrap_err(),
        QError::MemoryExceeded {
            requested_bytes: 55,
            available_bytes: 54
        }
    ));
    assert_eq!(parent.memory().used(), 10);
    let workspace = parent.reserve_memory(54).unwrap();
    assert_eq!(parent.memory().used(), 64);
    assert_eq!(workspace.memory().limit(), 54);
    assert_eq!(workspace.memory().used(), 0);
    assert_eq!(parent.reserve_memory(1).unwrap_err().code(), "MEM_EXCEEDED");
    assert_eq!(
        workspace.memory().reserve(55).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(workspace.memory().used(), 0);
    workspace.memory().reserve(54).unwrap();
    assert_eq!(workspace.memory().used(), 54);
    assert_eq!(parent.memory().used(), 64);
    workspace.memory().release(54);
    drop(workspace);
    assert_eq!(parent.memory().used(), 10);
    parent.memory().release(10);
    assert_eq!(parent.memory().used(), 0);
}

#[test]
fn descendants_and_nested_quotas_keep_every_ancestor_charge_alive() {
    let parent = Ctx::new().with_memory_limit(1000);
    parent.memory().reserve(100).unwrap();
    let workspace = parent.reserve_memory(600).unwrap();
    let owner = Arc::downgrade(&workspace.inner);
    let nested = workspace.reserve_memory(400).unwrap();
    let descendant = nested.child("consumer");
    assert_eq!(workspace.memory().used(), 400);
    assert_eq!(
        workspace.reserve_memory(201).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(workspace.memory().used(), 400);
    drop(workspace);
    drop(nested);
    assert!(owner.upgrade().is_some());
    assert_eq!(parent.memory().used(), 700);
    drop(descendant);
    assert!(owner.upgrade().is_none());
    assert_eq!(parent.memory().used(), 100);
    parent.memory().release(100);
}

#[test]
fn zero_overflow_and_zero_capacity_refuse_without_leaking_quota() {
    let parent = Ctx::new();
    parent.memory().reserve(1).unwrap();
    assert_eq!(
        parent.reserve_memory(0).unwrap_err().code(),
        "INVALID_INPUT"
    );
    assert_eq!(
        parent.reserve_memory(u64::MAX).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(parent.memory().used(), 1);
    let workspace = parent.reserve_memory(u64::MAX - 1).unwrap();
    assert_eq!(parent.memory().used(), u64::MAX);
    drop(workspace);
    assert_eq!(parent.memory().used(), 1);
    parent.memory().release(1);
    let zero = Ctx::new().with_memory_limit(0);
    assert_eq!(zero.reserve_memory(1).unwrap_err().code(), "MEM_EXCEEDED");
    assert_eq!(zero.memory().used(), 0);
}

#[derive(Default)]
struct Events(Mutex<Vec<Progress>>);
impl ProgressSink for Events {
    fn emit(&self, progress: &Progress) {
        self.0.lock().unwrap().push(progress.clone());
    }
}

#[test]
fn scope_progress_seed_and_determinism_are_inherited_without_new_progress_events() {
    let events = Arc::new(Events::default());
    let mut parent = Ctx::new().with_progress(events.clone()).child("automatic");
    parent = parent.with_seed(42);
    let inner = Arc::get_mut(&mut parent.inner).unwrap();
    inner.tier = DeterminismTier::Recorded;
    let workspace = parent.reserve_memory(1000).unwrap();
    assert_eq!(workspace.seed(), 42);
    assert_eq!(workspace.tier(), DeterminismTier::Recorded);
    assert_eq!(workspace.scope(), parent.scope());
    assert!(events.0.lock().unwrap().is_empty());
    workspace.child("fit").progress(Some(3), Some(0.5), None);
    let observed = events.0.lock().unwrap();
    assert_eq!(observed.len(), 1);
    assert_eq!(observed[0].stage, "root/automatic/fit");
    assert_eq!(observed[0].iteration, Some(3));
    assert_eq!(observed[0].value.map(f64::to_bits), Some(0.5_f64.to_bits()));
}

#[test]
fn cancellation_is_shared_in_both_directions_and_prevents_new_admission() {
    for cancel_parent in [true, false] {
        let parent = Ctx::new().with_memory_limit(1000);
        let workspace = parent.reserve_memory(600).unwrap();
        if cancel_parent {
            parent.cancel_token().cancel();
        } else {
            workspace.cancel_token().cancel();
        }
        assert_eq!(parent.check_cancelled().unwrap_err().code(), "CANCELLED");
        assert_eq!(workspace.check_cancelled().unwrap_err().code(), "CANCELLED");
        assert_eq!(parent.reserve_memory(1).unwrap_err().code(), "CANCELLED");
        assert_eq!(workspace.reserve_memory(1).unwrap_err().code(), "CANCELLED");
        assert_eq!(parent.memory().used(), 600);
        assert_eq!(workspace.memory().used(), 0);
        drop(workspace);
        assert_eq!(parent.memory().used(), 0);
    }
}

#[test]
fn competing_concurrent_quotas_admit_exactly_one_and_preserve_other_storage() {
    let parent = Ctx::new().with_memory_limit(1000);
    parent.memory().reserve(100).unwrap();
    let barrier = Barrier::new(2);
    let results = std::thread::scope(|scope| {
        let request = || {
            barrier.wait();
            let result = parent.reserve_memory(600);
            barrier.wait(); // Both admissions finish before either owner can drop.
            result
        };
        let a = scope.spawn(request);
        let b = scope.spawn(request);
        [a.join().unwrap(), b.join().unwrap()]
    });
    assert_eq!(results.iter().filter(|r| r.is_ok()).count(), 1);
    assert_eq!(results.iter().filter(|r| r.is_err()).count(), 1);
    assert_eq!(
        results
            .iter()
            .find_map(|r| r.as_ref().err())
            .unwrap()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(parent.memory().used(), 700);
    drop(results);
    assert_eq!(parent.memory().used(), 100);
    parent.memory().release(100);
}

#[test]
fn early_errors_and_unwinding_release_all_nested_quotas() {
    let parent = Ctx::new().with_memory_limit(1000);
    let result = failing_consumer(&parent);
    assert_eq!(result.unwrap_err().code(), "UNSUPPORTED");
    assert_eq!(parent.memory().used(), 0);
    let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let workspace = parent.reserve_memory(600).unwrap();
        let _nested = workspace.reserve_memory(400).unwrap();
        panic!("consumer sentinel");
    }));
    assert!(panic.is_err());
    assert_eq!(parent.memory().used(), 0);
}

fn failing_consumer(parent: &Ctx) -> Result<()> {
    let workspace = parent.reserve_memory(600)?;
    let _nested = workspace.reserve_memory(400)?;
    Err(QError::Unsupported {
        what: "consumer sentinel".into(),
        hint: None,
    })
}

#[test]
fn a_retained_workspace_keeps_the_parent_owner_alive() {
    let parent = Ctx::new();
    let owner = Arc::downgrade(&parent.inner);
    let workspace = parent.reserve_memory(600).unwrap();
    drop(parent);
    assert_eq!(owner.upgrade().unwrap().memory.used(), 600);
    drop(workspace);
    assert!(owner.upgrade().is_none());
}

#[test]
fn the_existing_limit_builder_remains_an_explicit_independent_budget_reset() {
    let parent = Ctx::new().with_memory_limit(1000);
    let workspace = parent.reserve_memory(600).unwrap();
    let retained = workspace.clone();
    let reset = workspace.with_memory_limit(800);
    assert_eq!(parent.memory().used(), 600);
    assert_eq!(reset.memory().limit(), 800);
    assert_eq!(reset.memory().used(), 0);
    drop(retained);
    assert_eq!(parent.memory().used(), 0);
    reset.cancel_token().cancel();
    assert!(parent.check_cancelled().is_err());
}
