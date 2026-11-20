//! Ordinary point-group reporting must honor caller resources, including hits.
use qemicore_common::{
    Result,
    ctx::{Ctx, Detail, Progress, ProgressSink},
    schema::{
        job::JobSpec,
        result::{CalcResult, Status},
    },
};
use qemicore_workflow::{
    execute, plan,
    store::{CacheKey, ResultStore, SqliteStore, execute_cached},
};
use serde_json::json;
use std::{
    cell::Cell,
    path::Path,
    sync::{Arc, Mutex},
};

fn job(family: usize) -> JobSpec {
    let mut value = json!({"mol":{"geom":"He 0 0 0"},
        "method":{"method":"RHF","basis":"6-31G"},
        "engine":{"stability":{"mode":"off"}}});
    match family {
        1 => value["method"]["method"] = json!("MP2"),
        2 => value["method"]["functional"] = json!("SVWN"),
        3..=5 => {
            value["mol"]["geom"] = json!("H 0 0 0");
            value["mol"]["mult"] = json!(2);
            value["method"]["method"] = json!(if family == 4 { "ROHF" } else { "UHF" });
            if family == 5 {
                value["method"]["functional"] = json!("SVWN");
            }
        }
        _ => {}
    }
    serde_json::from_value(value).unwrap()
}

struct Store {
    value: CalcResult,
    reads: Cell<usize>,
}
impl ResultStore for Store {
    fn lookup(&self, _: &CacheKey) -> Result<Option<CalcResult>> {
        self.reads.set(self.reads.get() + 1);
        Ok(Some(self.value.clone()))
    }
    fn record(&mut self, _: &CacheKey, value: &CalcResult, _: Option<&Path>) -> Result<()> {
        self.value = value.clone();
        Ok(())
    }
    fn backend(&self) -> &'static str {
        "symmetry-test"
    }
}

#[test]
fn ordinary_reference_plans_and_cache_hits_require_the_complete_admitted_budget() {
    for family in 0..6 {
        let spec = job(family);
        let planned = plan(&spec, u64::MAX).unwrap();
        let bytes = planned.memory.required_bytes;
        let ctx = Ctx::new().with_memory_limit(bytes);
        let value = execute(&ctx, &spec).unwrap();
        assert_ne!(value.status, Status::Fail, "{:?}", value.error);
        assert!(value.symmetry.is_some());
        assert_eq!(value.run.id, planned.run_id);
        assert_eq!(ctx.memory().used(), 0);
        let mut store = Store {
            value,
            reads: Cell::new(0),
        };
        let hit = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
        assert!(hit.run.cached);
        assert_eq!(hit.symmetry, store.value.symmetry);
        assert_eq!(hit.energy, store.value.energy);
        for held in [0, 1 << 20] {
            let root = Ctx::new().with_memory_limit(bytes + held - 1);
            let owner = (held != 0).then(|| root.reserve_memory(held).unwrap());
            let before = store.reads.get();
            assert_eq!(
                execute_cached(&root, &spec, Some(&mut store))
                    .unwrap_err()
                    .code(),
                "MEM_EXCEEDED"
            );
            assert_eq!(store.reads.get(), before);
            assert_eq!(root.memory().used(), held);
            drop(owner);
        }
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn reporting_memory_failure_is_not_silently_missing_symmetry_or_a_published_success() {
    struct Occupy {
        root: Ctx,
        held: Mutex<Option<Ctx>>,
    }
    impl ProgressSink for Occupy {
        fn emit(&self, p: &Progress) {
            if p.stage.ends_with("properties/symmetry-report") && matches!(p.detail, Detail::Enter)
            {
                let remaining = self.root.memory().limit() - self.root.memory().used();
                *self.held.lock().unwrap() = Some(self.root.reserve_memory(remaining).unwrap());
            }
        }
    }
    for family in 0..6 {
        let spec = job(family);
        let root =
            Ctx::new().with_memory_limit(plan(&spec, u64::MAX).unwrap().memory.required_bytes);
        let watch = Arc::new(Occupy {
            root: root.clone(),
            held: Mutex::new(None),
        });
        let ctx = root.clone().with_progress(watch.clone());
        let mut store = SqliteStore::in_memory().unwrap();
        let result = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
        assert_eq!(result.status, Status::Fail);
        assert_eq!(result.error.unwrap().code(), "MEM_EXCEEDED");
        assert!(result.symmetry.is_none());
        assert!(store.is_empty().unwrap());
        assert!(watch.held.lock().unwrap().take().is_some());
        assert_eq!(root.memory().used(), 0);
    }
}

#[test]
fn reporting_and_thermochemistry_cancellation_cannot_publish_success() {
    struct Cancel(Ctx, &'static str, bool);
    impl ProgressSink for Cancel {
        fn emit(&self, p: &Progress) {
            let edge = if self.2 {
                matches!(p.detail, Detail::Leave { .. })
            } else {
                matches!(p.detail, Detail::Enter)
            };
            if p.stage.ends_with(self.1) && edge {
                self.0.cancel_token().cancel();
            }
        }
    }
    for frequency in [false, true] {
        let mut spec = job(0);
        spec.mol.geom = "H 0 0 0\nH 0 0 0.74".into();
        spec.method.basis = "STO-3G".into();
        if frequency {
            spec.task.prop = "frequencies".into();
        }
        for stage in ["symmetry/electronic", "properties/symmetry-report"] {
            for exit in [false, true] {
                let root = Ctx::new();
                let ctx = root
                    .clone()
                    .with_progress(Arc::new(Cancel(root.clone(), stage, exit)));
                let mut store = SqliteStore::in_memory().unwrap();
                let result = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
                assert_eq!(result.status, Status::Fail);
                assert_eq!(result.error.unwrap().code(), "CANCELLED");
                assert!(store.is_empty().unwrap());
                assert_eq!(root.memory().used(), 0);
            }
        }
    }
}
