use qemicore_basis::BasisSet;
use qemicore_common::{
    Result,
    ctx::Ctx,
    schema::{
        job::JobSpec,
        result::{CalcResult, Status},
    },
};
use qemicore_dft::grid::GridSettings;
use qemicore_workflow::{
    execute, hirshfeld, plan, settings,
    store::{CacheKey, ResultStore, SqliteStore, execute_cached},
};
use serde_json::json;
use std::{cell::Cell, path::Path, sync::Arc};

fn job(scheme: &str) -> JobSpec {
    serde_json::from_value(json!({"mol":{"geom":"He 0 0 0"},
        "method":{"method":"RHF","basis":"STO-3G"},"task":{"charges":scheme}}))
    .unwrap()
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
        "stockholder-test"
    }
}

#[test]
fn whole_jobs_price_the_actual_stockholder_grid_for_every_reference_family() {
    for (method, functional, open) in [
        ("RHF", None, false),
        ("UHF", None, true),
        ("ROHF", None, true),
        ("MP2", None, false),
        ("RHF", Some("SVWN"), false),
        ("UHF", Some("SVWN"), true),
    ] {
        for scheme in ["hirshfeld", "cm5"] {
            let mut spec = job(scheme);
            spec.method.method = method.into();
            if method == "MP2" {
                // Helium needs a second s function to supply an MP2 virtual.
                spec.method.basis = "6-31G".into();
            }
            if let Some(functional) = functional {
                spec.method.functional = functional.into();
            }
            if open {
                spec.mol.geom = "H 0 0 0".into();
                spec.mol.mult = 2;
            }
            if functional.is_some() {
                spec.engine.grid =
                    Some(serde_json::from_value(json!({"preset":"coarse"})).unwrap());
            }
            let resolved = settings::resolve(&spec).unwrap();
            let mol = qemicore_mol::io::xyz::parse(
                &format!("1\natom\n{}\n", spec.mol.geom),
                spec.mol.charge,
                spec.mol.mult,
            )
            .unwrap();
            let basis = BasisSet::build(&spec.method.basis, &mol).unwrap();
            let grid = resolved.grid.unwrap_or_default();
            let full = plan(&spec, u64::MAX).unwrap();
            let mut plain = spec.clone();
            plain.task.charges = None;
            let baseline = plan(&plain, u64::MAX).unwrap();
            let addition =
                hirshfeld::owned::workspace_bytes(&Ctx::new(), &mol, &basis, grid, scheme == "cm5")
                    .unwrap()
                    + hirshfeld::owned::output_bytes(mol.len()).unwrap();
            assert_eq!(
                full.memory.required_bytes,
                baseline.memory.required_bytes + addition
            );
            if functional.is_some() {
                assert_ne!(
                    addition,
                    hirshfeld::owned::workspace_bytes(
                        &Ctx::new(),
                        &mol,
                        &basis,
                        GridSettings::default(),
                        scheme == "cm5"
                    )
                    .unwrap()
                        + hirshfeld::owned::output_bytes(mol.len()).unwrap()
                );
            }
            let ctx = Ctx::new().with_memory_limit(full.memory.required_bytes);
            let result = execute(&ctx, &spec).unwrap();
            assert_ne!(
                result.status,
                Status::Fail,
                "{method}/{functional:?}: {:?}",
                result.error
            );
            let p = result.props.as_ref().unwrap().hirshfeld.as_ref().unwrap();
            assert_eq!(p.scheme, scheme);
            assert_eq!(p.cm5.is_some(), scheme == "cm5");
            assert!(p.points <= grid.max_points(mol.len()).unwrap());
            assert_eq!(result.run.id, full.run_id);
            assert_eq!(ctx.memory().used(), 0);
        }
    }
}

#[test]
fn stockholder_cache_requires_requested_finite_shapes_and_full_plan_before_lookup() {
    for scheme in ["hirshfeld", "cm5"] {
        let spec = job(scheme);
        let ctx = Ctx::new();
        let fresh = execute(&ctx, &spec).unwrap();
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
        for mutation in 0..12 {
            store.value = fresh.clone();
            let p = store
                .value
                .props
                .as_mut()
                .unwrap()
                .hirshfeld
                .as_mut()
                .unwrap();
            match mutation {
                0 => p.scheme = "obsolete".into(),
                1 => p.charges.clear(),
                2 => p.charges[0] = f64::NAN,
                3 => p.electrons = f64::INFINITY,
                4 => p.promolecule_electrons = f64::NAN,
                5 => p.points = 0,
                6 => p.points = usize::MAX,
                7 => {
                    p.cm5 = if scheme == "cm5" {
                        None
                    } else {
                        Some(vec![0.])
                    }
                }
                8 => p.cm5 = Some(vec![f64::NAN]),
                9 => p.cm5 = Some(vec![]),
                10 => store.value.props.as_mut().unwrap().hirshfeld = None,
                _ => store.value.props = None,
            }
            let result = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
            assert!(!result.run.cached, "{scheme}/{mutation}");
            assert_eq!(result.props, fresh.props);
            assert_eq!(ctx.memory().used(), 0);
        }
        let required = plan(&spec, u64::MAX).unwrap().memory.required_bytes;
        for spelling in [scheme.to_owned(), format!(" {} ", scheme.to_uppercase())] {
            let mut alias = spec.clone();
            alias.task.charges = Some(spelling);
            let short = Ctx::new().with_memory_limit(required - 1);
            let before = store.lookups.get();
            assert_eq!(
                execute_cached(&short, &alias, Some(&mut store))
                    .unwrap_err()
                    .code(),
                "MEM_EXCEEDED"
            );
            assert_eq!(store.lookups.get(), before);
            assert_eq!(short.memory().used(), 0);
        }
        let mut plain = spec.clone();
        plain.task.charges = None;
        let clean = execute(&ctx, &plain).unwrap();
        store.key = CacheKey::of(&plain).unwrap();
        store.value = clean.clone();
        store.value.props.as_mut().unwrap().hirshfeld = fresh.props.unwrap().hirshfeld;
        let result = execute_cached(&ctx, &plain, Some(&mut store)).unwrap();
        assert!(!result.run.cached);
        assert_eq!(result.props, clean.props);
        assert!(
            execute_cached(&ctx, &plain, Some(&mut store))
                .unwrap()
                .run
                .cached
        );
    }
}

#[test]
fn late_stockholder_cancellation_fails_the_job_and_cannot_record_success() {
    use qemicore_common::ctx::{Detail, Progress, ProgressSink};
    struct Cancel(Ctx);
    impl ProgressSink for Cancel {
        fn emit(&self, p: &Progress) {
            if p.stage.ends_with("hirshfeld-owned") && matches!(p.detail, Detail::Leave { .. }) {
                assert!(self.0.memory().used() > 0);
                self.0.cancel_token().cancel();
            }
        }
    }
    for scheme in ["hirshfeld", "cm5"] {
        let spec = job(scheme);
        let ctx = Ctx::new();
        // The real SQLite backend, not a mock accepting failed records, owns
        // the ordinary store's established failure non-caching policy.
        let mut store = SqliteStore::in_memory().unwrap();
        let live = ctx.clone().with_progress(Arc::new(Cancel(ctx.clone())));
        let result = execute_cached(&live, &spec, Some(&mut store)).unwrap();
        assert_eq!(result.status, Status::Fail);
        assert_eq!(result.error.unwrap().code(), "CANCELLED");
        assert!(result.props.is_none());
        assert!(
            store
                .lookup(&CacheKey::of(&spec).unwrap())
                .unwrap()
                .is_none()
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}
