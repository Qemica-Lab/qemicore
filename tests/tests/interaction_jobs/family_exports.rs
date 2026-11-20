//! Public automatic exports must belong to the actually selected candidate.
use super::*;
use qemicore_common::ctx::{Detail, Progress, ProgressSink};
use qemicore_workflow::execute::{Exports, execute_with_exports};

#[test]
fn exported_family_winner_matches_single_candidate_replay_and_never_uses_document_cache() {
    for (method, n, objective) in [("MP2", 2, "factors"), ("UHF", 3, "integrals")] {
        let mut spec = job(n, method, objective);
        spec.task.cubes = vec!["density".into(), "spin-density".into(), "esp".into()];
        spec.task.molden = true;
        let references = Arc::new(References::default());
        let ctx = Ctx::new()
            .with_memory_limit(plan(&spec, u64::MAX).unwrap().memory.required_bytes)
            .with_progress(references.clone());
        let (actual, files) = execute_with_exports(&ctx, &spec).unwrap();
        assert_ne!(actual.status, Status::Fail, "{:?}", actual.error);
        assert_eq!(references.0.load(Ordering::Relaxed), 3);
        assert_eq!(ctx.memory().used(), 0);
        assert_eq!(files.cubes.len(), 3);
        assert!(files.molden.is_some());
        let report = history(&actual);
        let chosen = report.candidates[report.selected_candidate].candidate;
        let mut one = spec.clone();
        controls(&mut one).candidates = vec![chosen];
        if matches!(chosen, Candidate::Spectral { .. }) {
            controls(&mut one).thc = None;
        }
        let (replayed, expected) = execute_with_exports(&Ctx::new(), &one).unwrap();
        assert_ne!(replayed.status, Status::Fail, "{:?}", replayed.error);
        assert_eq!(files, expected);
        assert_eq!(actual.energy, replayed.energy);
        assert_eq!(actual.props, replayed.props);
        let mut store = SqliteStore::in_memory().unwrap();
        let key = CacheKey::of(&spec).unwrap();
        store.record(&key, &actual, None).unwrap();
        let stored = store.lookup(&key).unwrap().unwrap().to_json().unwrap();
        let fresh = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
        assert_ne!(fresh.status, Status::Fail, "{:?}", fresh.error);
        assert!(!fresh.run.cached);
        assert_eq!(fresh.energy, actual.energy);
        assert_eq!(
            store.lookup(&key).unwrap().unwrap().to_json().unwrap(),
            stored
        );
        assert_eq!(
            execute_cached_verified(&ctx, &spec, &mut store, Verification::default())
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}

struct CancelSecondExport {
    root: Ctx,
    seen: AtomicUsize,
}
impl ProgressSink for CancelSecondExport {
    fn emit(&self, event: &Progress) {
        if event.stage.ends_with("exports/molden")
            && matches!(event.detail, Detail::Enter)
            && self.seen.fetch_add(1, Ordering::Relaxed) == 1
        {
            assert!(self.root.memory().used() > 0);
            self.root.cancel_token().cancel();
        }
    }
}

#[test]
fn whole_family_export_admission_and_later_cancellation_release_the_previous_winner() {
    let mut spec = job(2, "RHF", "factors");
    spec.task.cubes = vec!["density".into()];
    spec.task.molden = true;
    let bytes = plan(&spec, u64::MAX).unwrap().memory.required_bytes;
    for held in [false, true] {
        let ctx = Ctx::new().with_memory_limit(if held { bytes } else { bytes - 1 });
        let owner = held.then(|| ctx.reserve_memory(1).unwrap());
        let (failed, files) = execute_with_exports(&ctx, &spec).unwrap();
        assert_eq!(failed.status, Status::Fail);
        assert_eq!(failed.error.unwrap().code(), "MEM_EXCEEDED");
        assert_eq!(files, Exports::default());
        drop(owner);
        assert_eq!(ctx.memory().used(), 0);
    }
    let root = Ctx::new().with_memory_limit(bytes);
    let sink = Arc::new(CancelSecondExport {
        root: root.clone(),
        seen: AtomicUsize::new(0),
    });
    let (failed, files) =
        execute_with_exports(&root.clone().with_progress(sink.clone()), &spec).unwrap();
    assert_eq!(sink.seen.load(Ordering::Relaxed), 2);
    assert_eq!(failed.status, Status::Fail);
    assert_eq!(failed.error.unwrap().code(), "CANCELLED");
    assert_eq!(files, Exports::default());
    assert_eq!(root.memory().used(), 0);
}
