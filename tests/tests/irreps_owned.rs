//! Ordinary orbital-label ownership across native reference and cache paths.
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
use std::{cell::Cell, path::Path, sync::Arc};

#[test]
fn live_memory_refusal_in_every_label_dispatch_is_not_an_absent_successful_property() {
    use std::sync::Mutex;
    struct Occupy {
        root: Ctx,
        held: Mutex<Option<Ctx>>,
    }
    impl ProgressSink for Occupy {
        fn emit(&self, p: &Progress) {
            if p.stage.ends_with("properties/irreps-record") && matches!(p.detail, Detail::Enter) {
                let remaining = self.root.memory().limit() - self.root.memory().used();
                *self.held.lock().unwrap() = Some(self.root.reserve_memory(remaining).unwrap());
            }
        }
    }
    for family in [0, 3, 4, 6] {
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
        assert!(result.props.is_none());
        assert!(
            store
                .lookup(&CacheKey::of(&spec).unwrap())
                .unwrap()
                .is_none()
        );
        assert!(watch.held.lock().unwrap().take().is_some());
        assert_eq!(root.memory().used(), 0);
    }
}

fn job(family: usize) -> JobSpec {
    let mut spec: JobSpec = serde_json::from_value(json!({"mol":{"geom":"He 0 0 0"},
        "method":{"method":"RHF","basis":"6-31G"},"engine":{"stability":{"mode":"off"}},
        "task":{"irreps":true}}))
    .unwrap();
    match family {
        1 => spec.method.method = "MP2".into(),
        2 => spec.method.functional = "SVWN".into(),
        3..=5 => {
            spec.mol.geom = "H 0 0 0".into(); spec.mol.mult = 2;
            spec.method.method = if family == 4 { "ROHF" } else { "UHF" }.into();
            if family == 5 { spec.method.functional = "SVWN".into(); }
        }
        6 => spec = serde_json::from_value(json!({"mol":{"geom":"He 0 0 0\nH 0.8 0.1 -0.05","charge":1},
            "method":{"method":"RHF","basis":"STO-3G","functional":"SVWN"},
            "task":{"prop":"frequencies","irreps":true},
            "engine":{"hessian_response":"analytic","ir_response":"analytic","grid":{"radial":24,"angular_degree":11,"prune":false}}})).unwrap(),
        7 => spec.mol.charge = 2,
        _ => {},
    }
    spec
}

fn computed(value: &CalcResult) {
    assert_ne!(value.status, Status::Fail, "{:?}", value.error);
    assert!(value.props.as_ref().unwrap().irreps.is_some());
}

#[test]
fn exact_irrep_plans_cover_restricted_open_shell_correlated_and_primary_ks_references() {
    for family in 0..8 {
        let spec = job(family);
        let full = plan(&spec, u64::MAX).unwrap();
        let mut plain = spec.clone();
        plain.task.irreps = false;
        let mol =
            qemicore_mol::io::xyz::parse(&spec.mol.geom, spec.mol.charge, spec.mol.mult).unwrap();
        let basis = qemicore_basis::BasisSet::build(&spec.method.basis, &mol).unwrap();
        let grid = if family == 6 {
            qemicore_dft::grid::GridSettings {
                radial: 24,
                angular_degree: 11,
                prune: false,
            }
        } else {
            qemicore_dft::grid::GridSettings::default()
        };
        let expected =
            qemicore_workflow::irreps::owned::workspace_bytes(&Ctx::new(), &mol, &basis, grid)
                .unwrap()
                + qemicore_mol::symmetry::electronic_workspace_bytes(mol.len()).unwrap()
                + 256 * u64::try_from(mol.len()).unwrap()
                + 4096
                + 6 * qemicore_workflow::irreps::owned::output_bytes(basis.n_functions()).unwrap();
        assert_eq!(
            full.memory.required_bytes,
            plan(&plain, u64::MAX).unwrap().memory.required_bytes + expected
        );
        let ctx = Ctx::new().with_memory_limit(full.memory.required_bytes);
        let result = execute(&ctx, &spec).unwrap();
        computed(&result);
        assert_eq!(result.run.id, full.run_id);
        let b = result.props.as_ref().unwrap().irreps.as_ref().unwrap();
        assert_eq!(b.beta_labels.is_some(), matches!(family, 3 | 5));
        let ordinary = execute(&ctx, &plain).unwrap();
        assert_eq!(ordinary.energy, result.energy);
        if family == 6 {
            assert_eq!(result.freq_analytic.as_ref().unwrap().reference, "RKS");
        }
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
        "irreps-owned-test"
    }
}

fn corrupt(value: &mut CalcResult, change: usize) {
    if change == 8 {
        value.props.as_mut().unwrap().irreps = None;
        return;
    }
    if change == 9 {
        value.props = None;
        return;
    }
    let b = value.props.as_mut().unwrap().irreps.as_mut().unwrap();
    match change {
        0 => b.group = "wrong".into(),
        1 => b.operations.clear(),
        2 => b.deviation = f64::NAN,
        3 => b.deviation = -1.,
        4 => b.labels[0] = "wrong".into(),
        5 => b.labels.clear(),
        6 => {
            b.beta_labels = if b.beta_labels.is_some() {
                None
            } else {
                Some(b.labels.clone())
            }
        }
        _ => b.labels.resize(100, "?".into()),
    }
}

#[test]
fn irrep_cache_checks_shapes_spin_conventions_and_full_plan_before_lookup() {
    for family in [0, 3] {
        let spec = job(family);
        let ctx = Ctx::new();
        let fresh = execute(&ctx, &spec).unwrap();
        computed(&fresh);
        let mut store = Store {
            key: CacheKey::of(&spec).unwrap(),
            value: fresh.clone(),
            lookups: Cell::new(0),
        };
        assert!(
            execute_cached(&ctx, &spec, Some(&mut store))
                .unwrap()
                .run
                .cached
        );
        for change in 0..10 {
            store.value = fresh.clone();
            corrupt(&mut store.value, change);
            let actual = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
            assert!(!actual.run.cached, "change {change}");
            assert_eq!(actual.props, fresh.props);
        }
        let required = plan(&spec, u64::MAX).unwrap().memory.required_bytes;
        for held in [0, 1 << 20] {
            let short = Ctx::new().with_memory_limit(required + held - 1);
            let owner = (held > 0).then(|| short.reserve_memory(held).unwrap());
            let before = store.lookups.get();
            assert_eq!(
                execute_cached(&short, &spec, Some(&mut store))
                    .unwrap_err()
                    .code(),
                "MEM_EXCEEDED"
            );
            assert_eq!(store.lookups.get(), before);
            assert_eq!(short.memory().used(), held);
            drop(owner);
        }
        let mut plain = spec;
        plain.task.irreps = false;
        let clean = execute(&ctx, &plain).unwrap();
        store.key = CacheKey::of(&plain).unwrap();
        store.value = clean.clone();
        store.value.props.as_mut().unwrap().irreps = fresh.props.unwrap().irreps;
        let actual = execute_cached(&ctx, &plain, Some(&mut store)).unwrap();
        assert!(!actual.run.cached);
        assert_eq!(actual.props, clean.props);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn electronic_native_and_wire_exit_cancellation_never_publish_labels_to_sqlite() {
    struct Cancel(Ctx, &'static str);
    impl ProgressSink for Cancel {
        fn emit(&self, p: &Progress) {
            if p.stage.ends_with(self.1) && matches!(p.detail, Detail::Leave { .. }) {
                self.0.cancel_token().cancel();
            }
        }
    }
    for family in [0, 3, 4, 6] {
        for stage in [
            "symmetry/electronic",
            "properties/irreps-owned",
            "properties/irreps-record",
        ] {
            let spec = job(family);
            let root = Ctx::new();
            let ctx = root
                .clone()
                .with_progress(Arc::new(Cancel(root.clone(), stage)));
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
}
