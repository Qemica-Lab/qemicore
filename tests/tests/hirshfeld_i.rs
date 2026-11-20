//! Ordinary ionic populations retain complete output funding and refusal fidelity.
use qemicore_basis::BasisSet;
use qemicore_common::{
    Result,
    ctx::{Ctx, Detail, Progress, ProgressSink},
    schema::{
        hirshfeld_i::{HirshfeldIBlock, HirshfeldIResult, HirshfeldISpec},
        job::JobSpec,
        result::{CalcResult, Status},
    },
};
use qemicore_dft::grid::GridSettings;
use qemicore_workflow::{
    execute, hirshfeld_i, plan,
    store::{CacheKey, ResultStore, SqliteStore, execute_cached},
};
use serde_json::json;
use std::{cell::Cell, path::Path, sync::Arc};

fn job(open: bool) -> JobSpec {
    serde_json::from_value(json!({
        "mol":{"geom":if open { "H 0 0 0" } else { "He 0 0 0" }, "mult":if open { 2 } else { 1 }},
        "method":{"method":if open { "UHF" } else { "RHF" }, "basis":"6-31G"},
        "engine":{"stability":{"mode":"off"}},
        "task":{"charges":"hirshfeld-i","charge_grid":{"preset":"medium"}}
    }))
    .unwrap()
}

fn data(result: &CalcResult) -> &HirshfeldIBlock {
    assert_ne!(result.status, Status::Fail, "{:?}", result.error);
    let Some(HirshfeldIResult::Computed { data }) =
        result.props.as_ref().and_then(|p| p.hirshfeld_i.as_ref())
    else {
        panic!("{:?}", result.props);
    };
    data
}

#[test]
fn ordinary_ionic_jobs_admit_the_native_peak_and_two_outputs_for_all_reference_families() {
    for (method, functional, open) in [
        ("RHF", None, false),
        ("UHF", None, true),
        ("ROHF", None, true),
        ("MP2", None, false),
        ("RHF", Some("SVWN"), false),
        ("UHF", Some("SVWN"), true),
    ] {
        let mut spec = job(open);
        spec.method.method = method.into();
        if let Some(functional) = functional {
            spec.method.functional = functional.into();
            spec.engine.grid = Some(serde_json::from_value(json!({"preset":"coarse"})).unwrap());
        }
        let mol = qemicore_mol::io::xyz::parse(
            &format!("1\natom\n{}\n", spec.mol.geom),
            0,
            spec.mol.mult,
        )
        .unwrap();
        let basis = BasisSet::build(&spec.method.basis, &mol).unwrap();
        let full = plan(&spec, u64::MAX).unwrap();
        let mut plain = spec.clone();
        plain.task.charges = None;
        plain.task.charge_grid = None;
        let baseline = plan(&plain, u64::MAX).unwrap();
        let addition =
            hirshfeld_i::owned::workspace_bytes(&Ctx::new(), &mol, &basis, GridSettings::default())
                .unwrap()
                + hirshfeld_i::owned::output_bytes(mol.len(), basis.name.len()).unwrap();
        assert_eq!(
            full.memory.required_bytes,
            baseline.memory.required_bytes + addition
        );
        let ctx = Ctx::new().with_memory_limit(full.memory.required_bytes);
        let result = execute(&ctx, &spec).unwrap();
        assert!(
            data(&result).converged,
            "{method}/{functional:?}: {:?}",
            data(&result)
        );
        assert_eq!(data(&result).grid.radial, Some(60));
        assert_eq!(data(&result).density, "scf-spin-summed");
        assert_eq!(result.run.id, full.run_id);
        assert_eq!(ctx.memory().used(), 0);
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
        "ionic-test"
    }
}

#[test]
fn ionic_cache_admits_aliases_before_lookup_and_rejects_unrequested_or_cycle_limited_records() {
    // Registry metadata is exactly what an actual basis build records, without
    // another construction in the cache guard.
    let mol = qemicore_mol::io::xyz::parse("1\nH\nH 0 0 0\n", 0, 2).unwrap();
    for name in qemicore_basis::library::available_bases() {
        assert_eq!(
            qemicore_basis::library::canonical_name(name).unwrap(),
            BasisSet::build(name, &mol).unwrap().name
        );
    }
    let spec = job(true);
    let ctx = Ctx::new();
    let fresh = execute(&ctx, &spec).unwrap();
    assert!(data(&fresh).converged);
    let mut store = Store {
        key: CacheKey::of(&spec).unwrap(),
        value: fresh.clone(),
        lookups: Cell::new(0),
    };
    let required = plan(&spec, u64::MAX).unwrap().memory.required_bytes;
    for spelling in ["hirshfeld-i", " HIRSHFELD-I "] {
        let mut alias = spec.clone();
        alias.task.charges = Some(spelling.into());
        assert!(
            execute_cached(&ctx, &alias, Some(&mut store))
                .unwrap()
                .run
                .cached
        );
        for held in [0, 1 << 20] {
            let short = Ctx::new().with_memory_limit(required + held - 1);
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
    let mut plain = spec.clone();
    plain.task.charges = None;
    plain.task.charge_grid = None;
    let clean = execute(&ctx, &plain).unwrap();
    store.key = CacheKey::of(&plain).unwrap();
    store.value = clean.clone();
    store.value.props.as_mut().unwrap().hirshfeld_i = fresh.props.unwrap().hirshfeld_i;
    let result = execute_cached(&ctx, &plain, Some(&mut store)).unwrap();
    assert!(!result.run.cached);
    assert_eq!(result.props, clean.props);

    let mut limited = spec;
    limited.task.hirshfeld_i = Some(HirshfeldISpec {
        max_iterations: Some(1),
        convergence: Some(1e-16),
        mixing: Some(0.5),
    });
    let first = execute_cached(&ctx, &limited, Some(&mut store)).unwrap();
    assert!(!data(&first).converged);
    assert!(
        first
            .warnings
            .iter()
            .any(|w| w.code == "HIRSHFELD_I_NOT_CONVERGED")
    );
    let second = execute_cached(&ctx, &limited, Some(&mut store)).unwrap();
    assert!(!second.run.cached);
    assert_eq!(first.props, second.props);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn late_ionic_cancellation_returns_failure_and_cannot_publish_sqlite_success() {
    struct Cancel(Ctx);
    impl ProgressSink for Cancel {
        fn emit(&self, p: &Progress) {
            if p.stage.ends_with("hirshfeld-i/evaluate") && matches!(p.detail, Detail::Leave { .. })
            {
                assert!(self.0.memory().used() > 0);
                self.0.cancel_token().cancel();
            }
        }
    }
    let spec = job(true);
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
