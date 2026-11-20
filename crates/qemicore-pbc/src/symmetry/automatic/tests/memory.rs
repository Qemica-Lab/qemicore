use super::*;
use qemicore_common::ctx::MemoryBudget;
use qemicore_tensor::workspace::Reservation;

const OUTPUT_BYTES: u64 = MemoryBudget::THRESHOLD;
const MEMORY_LIMIT: u64 = 1 << 30;

#[test]
fn funded_workspace_contains_the_complete_pipeline_with_separately_retained_output() {
    let parent = Ctx::new().with_memory_limit(MEMORY_LIMIT + OUTPUT_BYTES);
    let workspace = parent.reserve_memory(MEMORY_LIMIT).unwrap();
    let original = small([true; 3]);
    let before = original.content_hash(&parent).unwrap();
    let output = run(&workspace, &original, SETTINGS, &LIMITS, |_| {
        assert!(workspace.memory().used() > 0);
        assert_eq!(parent.memory().used(), MEMORY_LIMIT);
        Reservation::new(&parent, OUTPUT_BYTES)
    })
    .unwrap();
    assert_eq!(workspace.memory().used(), 0);
    assert_eq!(parent.memory().used(), MEMORY_LIMIT + OUTPUT_BYTES);
    drop(workspace);
    assert_eq!(parent.memory().used(), OUTPUT_BYTES);
    assert_eq!(original.content_hash(&parent).unwrap(), before);
    drop(output);
    assert_eq!(parent.memory().used(), 0);
}

#[test]
fn undersized_funded_workspace_cannot_spend_unreserved_parent_capacity() {
    let parent = Ctx::new().with_memory_limit(MEMORY_LIMIT);
    let workspace = parent.reserve_memory(1).unwrap();
    let called = AtomicUsize::new(0);
    let error = run(&workspace, &small([true; 3]), SETTINGS, &LIMITS, |_| {
        called.fetch_add(1, Ordering::SeqCst);
        Ok(())
    })
    .unwrap_err();
    assert_eq!(error.code(), "MEM_EXCEEDED");
    assert_eq!(called.load(Ordering::SeqCst), 0);
    assert_eq!(workspace.memory().used(), 0);
    assert_eq!(parent.memory().used(), 1);
    drop(workspace);
    assert_eq!(parent.memory().used(), 0);
}

#[test]
fn consumer_owned_admission_survives_while_all_pipeline_storage_is_released() {
    let ctx = Ctx::new().with_memory_limit(MEMORY_LIMIT);
    let original = small([true; 3]);
    let caller = Reservation::new(&ctx, OUTPUT_BYTES).unwrap();
    let output = run(&ctx, &original, SETTINGS, &LIMITS, |_| {
        let retained = ctx.memory().used();
        assert!(retained > caller.bytes(), "pipeline storage is still live");
        let output = Reservation::new(&ctx, OUTPUT_BYTES)?;
        assert_eq!(ctx.memory().used(), retained + output.bytes());
        Ok(output)
    })
    .unwrap();
    assert_eq!(ctx.memory().used(), caller.bytes() + output.bytes());
    drop(output);
    assert_eq!(ctx.memory().used(), caller.bytes());
    drop(caller);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn consumer_admission_failure_shares_the_pipeline_budget_and_preserves_caller_storage() {
    let ctx = Ctx::new().with_memory_limit(MEMORY_LIMIT);
    let original = small([true; 3]);
    let caller = Reservation::new(&ctx, OUTPUT_BYTES).unwrap();
    let calls = AtomicUsize::new(0);
    let error = run(&ctx, &original, SETTINGS, &LIMITS, |_| {
        calls.fetch_add(1, Ordering::SeqCst);
        let retained = ctx.memory().used();
        assert!(retained > caller.bytes());
        let result = Reservation::new(&ctx, MEMORY_LIMIT);
        assert_eq!(ctx.memory().used(), retained, "failed admission is atomic");
        result
    })
    .unwrap_err();
    assert_eq!(error.code(), "MEM_EXCEEDED");
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert_eq!(ctx.memory().used(), caller.bytes());
    drop(caller);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn consumer_cancellation_releases_output_admission_without_releasing_caller_storage() {
    let ctx = Ctx::new().with_memory_limit(MEMORY_LIMIT);
    let original = small([true; 3]);
    let caller = Reservation::new(&ctx, OUTPUT_BYTES).unwrap();
    let calls = AtomicUsize::new(0);
    let error = run(&ctx, &original, SETTINGS, &LIMITS, |_| {
        calls.fetch_add(1, Ordering::SeqCst);
        assert!(ctx.memory().used() > caller.bytes());
        let output = Reservation::new(&ctx, OUTPUT_BYTES)?;
        ctx.cancel_token().cancel();
        Ok(output)
    })
    .unwrap_err();
    assert_eq!(error.code(), "CANCELLED");
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert_eq!(ctx.memory().used(), caller.bytes());
    drop(caller);
    assert_eq!(ctx.memory().used(), 0);
}
