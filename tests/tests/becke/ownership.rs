use super::*;
use qemicore_basis::BasisSet;
use qemicore_common::{
    Result,
    ctx::{Detail, Progress, ProgressSink},
};
use std::{cell::Cell, path::Path, sync::Arc};

fn atom(open: bool) -> JobSpec {
    spec(
        &json!({"mol":{"geom": if open { "H 0 0 0" } else { "He 0 0 0" }, "mult": if open { 2 } else { 1 }},
        "method":{"method":if open { "UHF" } else { "RHF" }, "basis":"6-31G"},
        "engine":{"stability":{"mode":"off"}}, "task":{"charges":"becke","charge_grid":{"preset":"coarse"}}}),
    )
}

#[test]
fn actual_independent_grid_and_both_output_sets_are_planned_for_every_reference_family() {
    for (method, functional, open) in [
        ("RHF", None, false),
        ("UHF", None, true),
        ("ROHF", None, true),
        ("MP2", None, false),
        ("RHF", Some("SVWN"), false),
        ("UHF", Some("SVWN"), true),
    ] {
        let mut request = atom(open);
        request.method.method = method.into();
        if let Some(functional) = functional {
            request.method.functional = functional.into();
            request.engine.grid = Some(serde_json::from_value(json!({"preset":"fine"})).unwrap());
        }
        let resolved = qemicore_workflow::settings::resolve(&request).unwrap();
        let mol = qemicore_mol::io::xyz::parse(
            &format!("1\natom\n{}\n", request.mol.geom),
            0,
            request.mol.mult,
        )
        .unwrap();
        let basis = BasisSet::build(&request.method.basis, &mol).unwrap();
        let grid = resolved.charge_grid.unwrap();
        assert_eq!(grid, GridSettings::coarse());
        let full = qemicore_workflow::plan(&request, u64::MAX).unwrap();
        let mut plain = request.clone();
        plain.task.charges = None;
        plain.task.charge_grid = None;
        let baseline = qemicore_workflow::plan(&plain, u64::MAX).unwrap();
        assert_eq!(
            full.memory.required_bytes,
            baseline.memory.required_bytes
                + becke::owned::workspace_bytes(mol.len(), basis.n_functions(), grid).unwrap()
                + becke::owned::output_bytes(mol.len()).unwrap()
        );
        let ctx = Ctx::new().with_memory_limit(full.memory.required_bytes);
        let result = execute(&ctx, &request).unwrap();
        assert_eq!(data(&result).spin.is_some(), open);
        assert_eq!(data(&result).grid.radial, Some(35));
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
    fn record(&mut self, key: &CacheKey, result: &CalcResult, _: Option<&Path>) -> Result<()> {
        self.key = key.clone();
        self.value = result.clone();
        Ok(())
    }
    fn backend(&self) -> &'static str {
        "becke-test"
    }
}

fn corrupt(value: &mut CalcResult, mutation: usize) {
    let Some(BeckeResult::Computed { data: p }) = value.props.as_mut().unwrap().becke.as_mut()
    else {
        panic!("fixture")
    };
    match mutation {
        0 => p.method = "obsolete".into(),
        1 => p.charges.clear(),
        2 => p.charges[0] = f64::NAN,
        3 => p.populations.clear(),
        4 => p.populations[0] += 0.25,
        5 => p.electrons = f64::INFINITY,
        6 => p.expected_electrons += 1.0,
        7 => p.electron_difference = f64::NAN,
        8 => p.points = 0,
        9 => p.points = usize::MAX,
        10 => p.grid.radial = Some(1),
        11 => p.spin = None,
        12 => p.spin = Some(vec![]),
        13 => p.spin = Some(vec![f64::NAN]),
        14 => p.integrated_spin = None,
        15 => p.integrated_spin = Some(f64::NAN),
        16 => p.expected_spin = None,
        17 => p.expected_spin = Some(7.0),
        18 => value.props.as_mut().unwrap().becke = None,
        _ => value.props = None,
    }
}

#[test]
fn cache_rejects_shape_grid_count_spin_tampering_and_admits_before_alias_lookup() {
    let request = atom(true);
    let ctx = Ctx::new();
    let fresh = execute(&ctx, &request).unwrap();
    data(&fresh);
    let mut store = Store {
        key: CacheKey::of(&request).unwrap(),
        value: fresh.clone(),
        lookups: Cell::new(0),
    };
    assert!(
        execute_cached(&ctx, &request, Some(&mut store))
            .unwrap()
            .run
            .cached
    );
    for mutation in 0..20 {
        store.value = fresh.clone();
        corrupt(&mut store.value, mutation);
        let got = execute_cached(&ctx, &request, Some(&mut store)).unwrap();
        assert!(!got.run.cached, "mutation {mutation}");
        assert_eq!(got.props, fresh.props);
    }
    let required = qemicore_workflow::plan(&request, u64::MAX)
        .unwrap()
        .memory
        .required_bytes;
    for spelling in ["becke", " BECKE "] {
        let mut alias = request.clone();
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
    let mut plain = request.clone();
    plain.task.charges = None;
    plain.task.charge_grid = None;
    let clean = execute(&ctx, &plain).unwrap();
    store.key = CacheKey::of(&plain).unwrap();
    store.value = clean.clone();
    store.value.props.as_mut().unwrap().becke = fresh.props.unwrap().becke;
    let got = execute_cached(&ctx, &plain, Some(&mut store)).unwrap();
    assert!(!got.run.cached);
    assert_eq!(got.props, clean.props);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn late_becke_cancellation_fails_without_a_sqlite_success_record() {
    struct Cancel(Ctx);
    impl ProgressSink for Cancel {
        fn emit(&self, p: &Progress) {
            if p.stage.ends_with("becke") && matches!(p.detail, Detail::Leave { .. }) {
                self.0.cancel_token().cancel();
            }
        }
    }
    let request = atom(true);
    let root = Ctx::new();
    let ctx = root.clone().with_progress(Arc::new(Cancel(root.clone())));
    let mut store = SqliteStore::in_memory().unwrap();
    let result = execute_cached(&ctx, &request, Some(&mut store)).unwrap();
    assert_eq!(result.status, Status::Fail);
    assert_eq!(result.error.unwrap().code(), "CANCELLED");
    assert!(result.props.is_none());
    assert!(
        store
            .lookup(&CacheKey::of(&request).unwrap())
            .unwrap()
            .is_none()
    );
    assert_eq!(root.memory().used(), 0);
}
