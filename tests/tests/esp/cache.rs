use qemicore_common::{
    Result,
    ctx::Ctx,
    schema::{job::JobSpec, result::CalcResult},
};
use qemicore_workflow::{
    execute,
    store::{CacheKey, ResultStore, execute_cached},
};
use std::path::Path;

struct MemoryStore {
    key: CacheKey,
    value: CalcResult,
}

impl ResultStore for MemoryStore {
    fn lookup(&self, key: &CacheKey) -> Result<Option<CalcResult>> {
        Ok((key == &self.key).then(|| self.value.clone()))
    }
    fn record(&mut self, key: &CacheKey, result: &CalcResult, _path: Option<&Path>) -> Result<()> {
        self.key = key.clone();
        self.value = result.clone();
        Ok(())
    }
    fn backend(&self) -> &'static str {
        "esp-test-memory"
    }
}

fn job(scheme: &str) -> JobSpec {
    serde_json::from_value(serde_json::json!({
        "mol":{"geom":"He 0 0 0\nH 0 0 0.77\n", "charge":1},
        "method":{"method":"RHF", "basis":"STO-3G"},
        "task":{"prop":"energy", "charges":scheme}
    }))
    .unwrap()
}

#[test]
fn ordinary_cache_refreshes_missing_malformed_and_nonconserving_esp() {
    for scheme in ["chelpg", "mk", "merz-kollman", "resp"] {
        let spec = job(scheme);
        let ctx = Ctx::new();
        let fresh = execute(&ctx, &spec).unwrap();
        let key = CacheKey::of(&spec).unwrap();
        let mut store = MemoryStore {
            key,
            value: fresh.clone(),
        };
        assert!(fresh.props.as_ref().unwrap().esp.is_some());
        assert!(
            execute_cached(&ctx, &spec, Some(&mut store))
                .unwrap()
                .run
                .cached
        );
        for mutation in 0..15 {
            let mut old = fresh.clone();
            let fit = &mut old.props.as_mut().unwrap().esp;
            if mutation == 0 {
                *fit = None;
            } else {
                let fit = fit.as_mut().unwrap();
                match mutation {
                    1 => fit.scheme = "obsolete".into(),
                    2 => {
                        fit.charges.pop();
                    }
                    3 => fit.charges[0] += 0.01,
                    4 => fit.charges[0] = f64::NAN,
                    5 => fit.points = 2,
                    6 => fit.points = (1 << 20) + 1,
                    7 => fit.rms = -1.0,
                    8 => fit.relative_rms = f64::INFINITY,
                    9 => fit.conditioning = 0.5,
                    10 => fit.conditioning = f64::NAN,
                    11 => fit.dipole_au[0] = f64::INFINITY,
                    12 => fit.rms = f64::NAN,
                    13 => fit.charges[0] += 1e-8,
                    _ => fit.relative_rms = -1.0,
                }
            }
            store.value = old;
            let refreshed = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
            assert!(!refreshed.run.cached, "{scheme} mutation {mutation}");
            assert_eq!(refreshed.props, fresh.props);
            assert_eq!(ctx.memory().used(), 0);
            assert!(
                execute_cached(&ctx, &spec, Some(&mut store))
                    .unwrap()
                    .run
                    .cached
            );
        }
        store.value = fresh.clone();
        store.value.props = None;
        let refreshed = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
        assert!(!refreshed.run.cached);
        assert_eq!(refreshed.props, fresh.props);
    }
}

#[test]
fn ordinary_cache_refuses_unrequested_esp_without_invalidating_clean_hits() {
    let ctx = Ctx::new();
    let fitted = execute(&ctx, &job("chelpg")).unwrap().props.unwrap().esp;
    let mut spec = job("chelpg");
    spec.task.charges = None;
    let fresh = execute(&ctx, &spec).unwrap();
    let mut store = MemoryStore {
        key: CacheKey::of(&spec).unwrap(),
        value: fresh.clone(),
    };
    assert!(
        execute_cached(&ctx, &spec, Some(&mut store))
            .unwrap()
            .run
            .cached
    );
    store.value.props.as_mut().unwrap().esp = fitted;
    let refreshed = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
    assert!(!refreshed.run.cached);
    assert_eq!(refreshed.props, fresh.props);
    assert_eq!(ctx.memory().used(), 0);
}
