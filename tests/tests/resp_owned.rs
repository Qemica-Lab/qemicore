//! Ordinary complete RESP document ownership, admission and refusal fidelity.
use qemicore_common::{
    Result,
    ctx::{Ctx, Detail, Progress, ProgressSink},
    schema::{
        job::JobSpec,
        result::{CalcResult, RespResult, Status},
    },
};
use qemicore_workflow::{
    execute, plan,
    store::{CacheKey, ResultStore, SqliteStore, execute_cached},
};
use serde_json::json;
use std::{cell::Cell, path::Path, sync::Arc};

fn job(kind: usize, open: bool) -> JobSpec {
    let atom = if open { "H" } else { "He" };
    let mut value = json!({"mol":{"geom":format!("{atom} 0 0 0"),"mult":if open {2} else {1}},
        "method":{"method":if open {"UHF"} else {"RHF"},"basis":"6-31G"},
        "engine":{"stability":{"mode":"off"}},
        "task":{"charges":"resp-two-stage","resp":{"stage_two_free":[0]}}});
    if kind == 1 || kind == 3 {
        value["task"].as_object_mut().unwrap().remove("resp");
        value["task"]["resp_topology"] = json!({"bonds":[]});
    }
    if kind >= 2 {
        value["task"]["resp_ensemble"] =
            json!({"conformers":[{"geom":format!("{atom} 0.2 0 0")}],"weights":[1.0,3.0]});
    }
    if kind == 4 {
        value["task"].as_object_mut().unwrap().remove("resp");
        value["task"]["resp_ensemble"]["variables"] = json!({"stage_one_equivalences":[],"stage_two_equivalences":[],"stage_two_free":[
            {"conformer":0,"atom":0},{"conformer":1,"atom":0}]});
    }
    serde_json::from_value(value).unwrap()
}

fn computed(result: &CalcResult) {
    assert_ne!(result.status, Status::Fail, "{:?}", result.error);
    assert!(
        matches!(
            result.props.as_ref().and_then(|p| p.resp.as_ref()),
            Some(RespResult::Computed { .. } | RespResult::ComputedMapped { .. })
        ),
        "{result:?}"
    );
}

#[test]
fn all_constraint_ensemble_variants_and_six_reference_families_fit_exact_plans() {
    for kind in 0..5 {
        for (method, functional, open) in [
            ("RHF", None, false),
            ("UHF", None, true),
            ("ROHF", None, true),
            ("MP2", None, false),
            ("RHF", Some("SVWN"), false),
            ("UHF", Some("SVWN"), true),
        ] {
            let mut spec = job(kind, open);
            spec.method.method = method.into();
            if let Some(f) = functional {
                spec.method.functional = f.into();
                spec.engine.grid =
                    Some(serde_json::from_value(json!({"preset":"coarse"})).unwrap());
            }
            let full = plan(&spec, u64::MAX).unwrap();
            if kind < 2 {
                let mut plain = spec.clone();
                plain.task.charges = None;
                plain.task.resp = None;
                plain.task.resp_topology = None;
                assert_eq!(
                    full.memory.required_bytes,
                    plan(&plain, u64::MAX).unwrap().memory.required_bytes
                        + qemicore_props::esp::resp::workspace::density_bytes(1).unwrap()
                        + (16 << 20)
                );
            } else {
                assert!(full.memory.required_bytes > (33 << 20));
            }
            let ctx = Ctx::new().with_memory_limit(full.memory.required_bytes);
            let result = execute(&ctx, &spec).unwrap();
            computed(&result);
            assert_eq!(result.run.id, full.run_id);
            assert_eq!(ctx.memory().used(), 0);
        }
    }
}

struct Store {
    key: CacheKey,
    value: CalcResult,
    lookups: Cell<usize>,
}
impl ResultStore for Store {
    fn lookup(&self, key: &CacheKey) -> Result<Option<CalcResult>> {
        self.lookups.set(self.lookups.get() + 1);
        Ok((key == &self.key).then(|| self.value.clone()))
    }
    fn lookup_bounded(&self, key: &CacheKey, _: u64) -> Result<Option<CalcResult>> {
        self.lookup(key)
    }
    fn record(&mut self, key: &CacheKey, value: &CalcResult, _: Option<&Path>) -> Result<()> {
        self.key = key.clone();
        self.value = value.clone();
        Ok(())
    }
    fn backend(&self) -> &'static str {
        "resp-owned-test"
    }
}

#[test]
fn all_resp_cache_variants_admit_aliases_before_lookup_and_reject_unrequested_fits() {
    for kind in 0..5 {
        let spec = job(kind, false);
        let ctx = Ctx::new();
        let fresh = execute(&ctx, &spec).unwrap();
        computed(&fresh);
        let mut store = Store {
            key: CacheKey::of(&spec).unwrap(),
            value: fresh.clone(),
            lookups: Cell::new(0),
        };
        let required = plan(&spec, u64::MAX).unwrap().memory.required_bytes;
        for name in ["resp-two-stage", " RESP-TWO-STAGE "] {
            let mut alias = spec.clone();
            alias.task.charges = Some(name.into());
            assert!(
                execute_cached(&ctx, &alias, Some(&mut store))
                    .unwrap()
                    .run
                    .cached
            );
            for held in [0, 1 << 20] {
                let short = Ctx::new().with_memory_limit(required + held - 1);
                let owner = (held > 0).then(|| short.reserve_memory(held).unwrap());
                let before = store.lookups.get();
                assert_eq!(
                    execute_cached(&short, &alias, Some(&mut store))
                        .unwrap_err()
                        .code(),
                    "MEM_EXCEEDED"
                );
                assert_eq!(store.lookups.get(), before);
                assert_eq!(short.memory().used(), held);
                drop(owner);
            }
        }
        let mut plain = spec;
        plain.task.charges = None;
        plain.task.resp = None;
        plain.task.resp_topology = None;
        plain.task.resp_ensemble = None;
        let clean = execute(&ctx, &plain).unwrap();
        store.key = CacheKey::of(&plain).unwrap();
        store.value = clean.clone();
        store.value.props.as_mut().unwrap().resp = fresh.props.unwrap().resp;
        let refreshed = execute_cached(&ctx, &plain, Some(&mut store)).unwrap();
        assert!(!refreshed.run.cached);
        assert_eq!(refreshed.props, clean.props);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn late_resp_owner_cancellation_cannot_publish_any_variant_to_sqlite() {
    struct Cancel(Ctx);
    impl ProgressSink for Cancel {
        fn emit(&self, p: &Progress) {
            if p.stage.ends_with("properties/resp-owned")
                && matches!(p.detail, Detail::Leave { .. })
            {
                assert!(self.0.memory().used() >= 8 << 20);
                self.0.cancel_token().cancel();
            }
        }
    }
    for kind in 0..5 {
        let spec = job(kind, false);
        let root = Ctx::new();
        let ctx = root.clone().with_progress(Arc::new(Cancel(root.clone())));
        let mut store = SqliteStore::in_memory().unwrap();
        let result = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
        assert_eq!(result.status, Status::Fail);
        assert_eq!(result.error.unwrap().code(), "CANCELLED");
        assert!(result.props.is_none());
        assert!(
            store
                .lookup(&CacheKey::of(&spec).unwrap())
                .unwrap()
                .is_none()
        );
        assert_eq!(root.memory().used(), 0);
    }
}
