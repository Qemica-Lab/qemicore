use super::*;
use qemicore_basis::BasisSet;
use qemicore_common::{
    Result,
    ctx::{Detail, Progress, ProgressSink},
};
use std::{cell::Cell, path::Path, sync::Arc};

fn small(open: bool, refined: bool) -> JobSpec {
    let mut v = json!({
        "mol":{"geom":if open { "H 0 0 0" } else { "He 0 0 0" }, "mult":if open { 2 } else { 1 }},
        "method":{"method":if open { "UHF" } else { "RHF" }, "basis":"6-31G"},
        "engine":{"stability":{"mode":"off"}},
        "task":{"charges":"bader","bader":{"spacing":0.5,"padding":1.0,"association_radius":0.5}}
    });
    if refined {
        v["task"]["bader_convergence"] = json!({"population_tolerance":10.0,"count_tolerance":10.0,
            "expansion_cells":1,"max_rounds":1,"consecutive_rounds":1});
    }
    spec(&v)
}

#[test]
fn fixed_and_refined_six_reference_families_run_with_exact_owned_plans() {
    for refined in [false, true] {
        for (method, functional, open) in [
            ("RHF", None, false),
            ("UHF", None, true),
            ("ROHF", None, true),
            ("MP2", None, false),
            ("RHF", Some("SVWN"), false),
            ("UHF", Some("SVWN"), true),
        ] {
            let mut spec = small(open, refined);
            spec.method.method = method.into();
            if let Some(f) = functional {
                spec.method.functional = f.into();
                spec.engine.grid =
                    Some(serde_json::from_value(json!({"preset":"coarse"})).unwrap());
            }
            let mol = qemicore_mol::io::xyz::parse(&spec.mol.geom, 0, spec.mol.mult).unwrap();
            let basis = BasisSet::build(&spec.method.basis, &mol).unwrap();
            let full = qemicore_workflow::plan(&spec, u64::MAX).unwrap();
            let mut plain = spec.clone();
            plain.task.charges = None;
            plain.task.bader = None;
            plain.task.bader_convergence = None;
            let baseline = qemicore_workflow::plan(&plain, u64::MAX).unwrap();
            let addition = (1 << 20)
                + bader::owned::workspace_bytes(
                    &Ctx::new(),
                    &mol,
                    basis.n_functions(),
                    spec.task.bader.unwrap(),
                    spec.task.bader_convergence,
                )
                .unwrap()
                + bader::owned::output_bytes(1, usize::from(refined)).unwrap();
            assert_eq!(
                full.memory.required_bytes,
                baseline.memory.required_bytes + addition
            );
            let ctx = Ctx::new().with_memory_limit(full.memory.required_bytes);
            let result = execute(&ctx, &spec).unwrap();
            assert_eq!(data(&result).convergence.is_some(), refined);
            assert_eq!(data(&result).spin.is_some(), open);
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
    fn record(&mut self, key: &CacheKey, value: &CalcResult, _: Option<&Path>) -> Result<()> {
        self.key = key.clone();
        self.value = value.clone();
        Ok(())
    }
    fn backend(&self) -> &'static str {
        "bader-owned-test"
    }
}

#[test]
fn bader_cache_aliases_admit_before_lookup_and_unrequested_records_refresh() {
    for refined in [false, true] {
        let spec = small(true, refined);
        let ctx = Ctx::new();
        let fresh = execute(&ctx, &spec).unwrap();
        data(&fresh);
        let mut store = Store {
            key: CacheKey::of(&spec).unwrap(),
            value: fresh.clone(),
            lookups: Cell::new(0),
        };
        let bytes = qemicore_workflow::plan(&spec, u64::MAX)
            .unwrap()
            .memory
            .required_bytes;
        for name in ["bader", " BADER "] {
            let mut alias = spec.clone();
            alias.task.charges = Some(name.into());
            assert!(
                execute_cached(&ctx, &alias, Some(&mut store))
                    .unwrap()
                    .run
                    .cached
            );
            for held in [0, 1 << 20] {
                let short = Ctx::new().with_memory_limit(bytes + held - 1);
                let prior = (held > 0).then(|| short.reserve_memory(held).unwrap());
                let before = store.lookups.get();
                assert_eq!(
                    execute_cached(&short, &alias, Some(&mut store))
                        .unwrap_err()
                        .code(),
                    "MEM_EXCEEDED"
                );
                assert_eq!(store.lookups.get(), before);
                assert_eq!(short.memory().used(), held);
                drop(prior);
            }
        }
        let mut plain = spec;
        plain.task.charges = None;
        plain.task.bader = None;
        plain.task.bader_convergence = None;
        let clean = execute(&ctx, &plain).unwrap();
        store.key = CacheKey::of(&plain).unwrap();
        store.value = clean.clone();
        store.value.props.as_mut().unwrap().bader = fresh.props.unwrap().bader;
        let result = execute_cached(&ctx, &plain, Some(&mut store)).unwrap();
        assert!(!result.run.cached);
        assert_eq!(result.props, clean.props);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn fixed_and_controller_exit_cancellation_never_publish_sqlite_success() {
    struct Cancel {
        root: Ctx,
        stage: &'static str,
    }
    impl ProgressSink for Cancel {
        fn emit(&self, p: &Progress) {
            if p.stage.ends_with(self.stage) && matches!(p.detail, Detail::Leave { .. }) {
                assert!(self.root.memory().used() > 0);
                self.root.cancel_token().cancel();
            }
        }
    }
    for (refined, stage) in [
        (false, "population/bader"),
        (true, "population/bader/convergence"),
    ] {
        let spec = small(true, refined);
        let root = Ctx::new();
        let ctx = root.clone().with_progress(Arc::new(Cancel {
            root: root.clone(),
            stage,
        }));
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
