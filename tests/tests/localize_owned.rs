//! Ordinary native localization ownership, reference paths and cache refusal.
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

fn job(scheme: &str) -> JobSpec {
    serde_json::from_value(json!({"mol":{"geom":"He 0 0 0"},
        "method":{"method":"RHF","basis":"6-31G"},
        "engine":{"stability":{"mode":"off"}},"task":{"localize":scheme}}))
    .unwrap()
}

fn computed(result: &CalcResult) {
    assert_ne!(result.status, Status::Fail, "{:?}", result.error);
    assert!(result.props.as_ref().unwrap().localized.is_some());
}

fn ks_frequency(scheme: &str) -> JobSpec {
    serde_json::from_value(
        json!({"mol":{"geom":"He 0 0 0\nH 0.8 0.1 -0.05","charge":1},
        "method":{"method":"RHF","basis":"STO-3G","functional":"SVWN"},
        "task":{"prop":"frequencies","localize":scheme},
        "engine":{"hessian_response":"analytic","ir_response":"analytic",
            "grid":{"radial":24,"angular_degree":11,"prune":false}}}),
    )
    .unwrap()
}

#[test]
fn exact_localization_plans_cover_hf_ks_mp2_and_the_primary_ks_nuclear_reference() {
    use qemicore_props::localize::owned;
    for scheme in ["boys", "pipek-mezey"] {
        for family in 0..5 {
            let mut spec = job(scheme);
            if family == 1 {
                spec.method.method = "MP2".into();
            }
            if family == 2 {
                spec.method.functional = "SVWN".into();
            }
            if family == 3 {
                spec = ks_frequency(scheme);
            }
            if family == 4 {
                spec.mol.charge = 2;
            }
            let full = plan(&spec, u64::MAX).unwrap();
            let mut plain = spec.clone();
            plain.task.localize = None;
            let mol = qemicore_mol::io::xyz::parse(&spec.mol.geom, spec.mol.charge, spec.mol.mult)
                .unwrap();
            let basis = qemicore_basis::BasisSet::build(&spec.method.basis, &mol).unwrap();
            let o = mol.occupation().unwrap().alpha;
            let wire = 4096 + (128 + 16 * mol.len() as u64) * o as u64;
            assert_eq!(
                full.memory.required_bytes,
                plan(&plain, u64::MAX).unwrap().memory.required_bytes
                    + owned::workspace_bytes(&Ctx::new(), &mol, &basis).unwrap()
                    + owned::output_bytes(basis.n_functions(), o.max(1), mol.len()).unwrap()
                    + 2 * wire
            );
            let ctx = Ctx::new().with_memory_limit(full.memory.required_bytes);
            let result = execute(&ctx, &spec).unwrap();
            if family == 4 {
                assert_ne!(result.status, Status::Fail, "{:?}", result.error);
                assert!(result.props.as_ref().unwrap().localized.is_none());
                assert_eq!(result.energy.total.to_bits(), 0_f64.to_bits());
            } else {
                computed(&result);
            }
            assert_eq!(result.run.id, full.run_id);
            if family == 3 {
                assert_eq!(result.freq_analytic.as_ref().unwrap().reference, "RKS");
            }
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
        "localization-owned-test"
    }
}

fn corrupt(value: &mut CalcResult, mutation: usize) {
    if mutation == 9 {
        value.props.as_mut().unwrap().localized = None;
        return;
    }
    if mutation == 10 {
        value.props = None;
        return;
    }
    let b = value.props.as_mut().unwrap().localized.as_mut().unwrap();
    match mutation {
        0 => b.scheme = "wrong".into(),
        1 => b.sweeps = 0,
        2 => b.sweeps = 501,
        3 => b.functional_before = f64::NAN,
        4 => b.functional_after = -1.,
        5 => b.orbitals[0].centroid_bohr[0] = f64::INFINITY,
        6 => b.orbitals[0].spread_bohr2 = f64::NAN,
        7 => b.orbitals[0].populations[0] += 0.25,
        _ => b.orbitals.clear(),
    }
}

#[test]
fn localization_cache_checks_descriptors_and_full_plan_before_alias_lookup() {
    for (name, alias) in [("boys", " Foster-Boys "), ("pipek-mezey", " PM ")] {
        let spec = job(name);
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
        for mutation in 0..11 {
            store.value = fresh.clone();
            corrupt(&mut store.value, mutation);
            let got = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
            assert!(!got.run.cached, "mutation {mutation}");
            assert_eq!(got.props, fresh.props);
        }
        let required = plan(&spec, u64::MAX).unwrap().memory.required_bytes;
        let mut alias_spec = spec.clone();
        alias_spec.task.localize = Some(alias.into());
        assert!(
            execute_cached(&ctx, &alias_spec, Some(&mut store))
                .unwrap()
                .run
                .cached
        );
        for held in [0, 1 << 20] {
            let short = Ctx::new().with_memory_limit(required + held - 1);
            let owner = (held > 0).then(|| short.reserve_memory(held).unwrap());
            let before = store.lookups.get();
            assert_eq!(
                execute_cached(&short, &alias_spec, Some(&mut store))
                    .unwrap_err()
                    .code(),
                "MEM_EXCEEDED"
            );
            assert_eq!(store.lookups.get(), before);
            assert_eq!(short.memory().used(), held);
            drop(owner);
        }
        let mut plain = spec;
        plain.task.localize = None;
        let clean = execute(&ctx, &plain).unwrap();
        store.key = CacheKey::of(&plain).unwrap();
        store.value = clean.clone();
        store.value.props.as_mut().unwrap().localized = fresh.props.unwrap().localized;
        let got = execute_cached(&ctx, &plain, Some(&mut store)).unwrap();
        assert!(!got.run.cached);
        assert_eq!(got.props, clean.props);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn native_and_wire_exit_cancellation_cannot_publish_localization_to_sqlite() {
    struct Cancel(Ctx, &'static str);
    impl ProgressSink for Cancel {
        fn emit(&self, p: &Progress) {
            if p.stage.ends_with(self.1) && matches!(p.detail, Detail::Leave { .. }) {
                assert!(self.0.memory().used() > 0);
                self.0.cancel_token().cancel();
            }
        }
    }
    for scheme in ["boys", "pipek-mezey"] {
        for stage in [
            "properties/localization-owned",
            "properties/localization-record",
        ] {
            for spec in vec![job(scheme), ks_frequency(scheme)].into_boxed_slice() {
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
}
