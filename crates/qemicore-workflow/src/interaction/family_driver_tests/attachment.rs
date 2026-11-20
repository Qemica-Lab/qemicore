//! Native candidate selection with synthetic, independently funded attachments.
//! These test ownership/association, not export bytes or reference conventions.
use super::*;
use std::sync::{Arc, Mutex};

const ATTACHMENT_BYTES: u64 = 64;

struct Attachment {
    index: usize,
    drops: Arc<Mutex<Vec<usize>>>,
    root: Ctx,
    _memory: Ctx,
}

impl Attachment {
    fn new(ctx: &Ctx, index: usize, drops: &Arc<Mutex<Vec<usize>>>) -> Result<Self> {
        Ok(Self {
            index,
            drops: drops.clone(),
            root: ctx.clone(),
            _memory: ctx.reserve_memory(ATTACHMENT_BYTES)?,
        })
    }
}

impl Drop for Attachment {
    fn drop(&mut self) {
        assert!(self.root.memory().used() >= ATTACHMENT_BYTES);
        self.drops.lock().unwrap().push(self.index);
    }
}

fn dropped(drops: &Arc<Mutex<Vec<usize>>>) -> Vec<usize> {
    let mut values = drops.lock().unwrap().clone();
    values.sort_unstable();
    values
}

#[test]
fn actual_winner_keeps_its_attachment_without_changing_history_or_repeating_candidates() {
    let ctx = Ctx::new();
    let mut fixture = Fixture::new(&ctx);
    let baseline = ctx.memory().used();
    let reference = fixture.run(&ctx, |_, _| Ok(())).unwrap();
    let report = reference.report().clone();
    let expected_hash = family_history::payload_hash(&ctx, reference.result()).unwrap();
    drop(reference);
    let drops = Arc::new(Mutex::new(Vec::new()));
    let mut calls = Vec::new();
    let selected = fixture
        .run_with_attachment(&ctx, |index, _| {
            calls.push(index);
            Attachment::new(&ctx, index, &drops)
        })
        .unwrap();
    assert_eq!(calls, [0, 1, 2]);
    assert_eq!(selected.report(), &report);
    let checked = family_validation::check(
        &ctx,
        &fixture.controls,
        fixture.overlap.rows(),
        fixture.settings.dependency_threshold,
        selected.report(),
    )
    .unwrap();
    assert!(
        checked
            .matches_native(&ctx, selected.result(), &selected)
            .unwrap()
    );
    let mut corrupted = selected.result().clone();
    corrupted.energy.total += 1e-7;
    assert!(!checked.matches_native(&ctx, &corrupted, &selected).unwrap());
    assert_eq!(
        family_history::payload_hash(&ctx, selected.result()).unwrap(),
        expected_hash
    );
    let winner = report.selected_candidate;
    assert_eq!(
        dropped(&drops),
        (0..3).filter(|&i| i != winner).collect::<Vec<_>>()
    );
    let held = baseline
        + fixture.settings.result_bytes
        + family_history::workspace_bytes(3).unwrap()
        + ATTACHMENT_BYTES;
    assert_eq!(ctx.memory().used(), held);
    let (result, attachment) = selected
        .with_attachment(&ctx, |result, attachment| {
            assert_eq!(ctx.memory().used(), held);
            assert_eq!(attachment.index, winner);
            assert_eq!(family_result::history(&result), Some(&report));
            Ok((result, attachment))
        })
        .unwrap();
    assert_eq!(
        family_history::payload_hash(&ctx, &result).unwrap(),
        expected_hash
    );
    // Only the independently owned attachment remains funded after handoff.
    assert_eq!(ctx.memory().used(), baseline + ATTACHMENT_BYTES);
    drop(attachment);
    assert_eq!(dropped(&drops), [0, 1, 2]);
    assert_eq!(ctx.memory().used(), baseline);
}

#[test]
fn later_errors_cancellation_and_invalid_results_drop_current_and_previous_attachments() {
    let input_ctx = Ctx::new();
    let mut fixture = Fixture::new(&input_ctx);
    for case in 0..3 {
        let ctx = Ctx::new();
        let drops = Arc::new(Mutex::new(Vec::new()));
        let mut calls = 0;
        let result = fixture.run_with_attachment(&ctx, |index, result| {
            calls += 1;
            let attachment = Attachment::new(&ctx, index, &drops)?;
            if index == 1 {
                match case {
                    0 => return Err(invalid("intentional attached-candidate error")),
                    1 => ctx.cancel_token().cancel(),
                    _ => result.resource = None,
                }
            }
            Ok(attachment)
        });
        let Err(error) = result else {
            panic!("injected failure must abort selection");
        };
        assert_eq!(
            error.code(),
            if case == 1 {
                "CANCELLED"
            } else {
                "INVALID_INPUT"
            }
        );
        assert_eq!(calls, 2);
        assert_eq!(dropped(&drops), [0, 1]);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn attachment_finalization_failure_and_pre_handoff_cancellation_release_all_owners() {
    let input_ctx = Ctx::new();
    let mut fixture = Fixture::new(&input_ctx);
    for cancel in [false, true] {
        let ctx = Ctx::new();
        let drops = Arc::new(Mutex::new(Vec::new()));
        let selected = fixture
            .run_with_attachment(&ctx, |index, _| Attachment::new(&ctx, index, &drops))
            .unwrap();
        let held = ctx.memory().used();
        if cancel {
            ctx.cancel_token().cancel();
        }
        let mut called = false;
        let result: Result<()> = selected.with_attachment(&ctx, |_, attachment| {
            called = true;
            assert_eq!(ctx.memory().used(), held);
            assert_eq!(dropped(&drops).len(), 2);
            drop(attachment);
            Err(invalid("intentional attached-finalization error"))
        });
        assert_eq!(
            result.unwrap_err().code(),
            if cancel { "CANCELLED" } else { "INVALID_INPUT" }
        );
        assert_eq!(called, !cancel);
        assert_eq!(dropped(&drops), [0, 1, 2]);
        assert_eq!(ctx.memory().used(), 0);
    }
}
