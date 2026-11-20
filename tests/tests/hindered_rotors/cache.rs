use super::*;

#[test]
fn cached_derived_fields_are_replayed_and_legacy_injection_misses() {
    for analytic in [false, true] {
        let spec = job(analytic);
        let key = CacheKey::of(&spec).unwrap();
        let ctx = Ctx::new();
        let mut store = SqliteStore::in_memory().unwrap();
        let fresh = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
        assert_ne!(fresh.status, Status::Fail, "{:?}", fresh.error);
        assert!(
            execute_cached(&ctx, &spec, Some(&mut store))
                .unwrap()
                .run
                .cached
        );
        for pointer in [
            "/thermo/rotors",
            "/thermo/rotors/method",
            "/thermo/rotors/model_note",
            "/thermo/rotors/ground_energy_correction_hartree",
            "/thermo/rotors/entropy_torsional_hartree_per_kelvin",
            "/thermo/rotors/records/0/model/inertia_au",
            "/thermo/rotors/records/0/model/offset_hartree",
            "/thermo/rotors/records/0/levels_relative_to_offset_hartree/0",
            "/thermo/rotors/records/0/raw_wavenumber_cm1",
            "/thermo/rotors/records/0/thermal/energy_hartree",
            "/thermo/rotors/records/0/thermal/log_partition",
            "/thermo/rotors/records/0/history/1/changes/log_partition",
            "/thermo/rotors/records/0/history/1/log_tail_ratio_bound",
            "/thermo/rotors/records/0/history/1/stable_intervals",
            "/thermo/enthalpy",
            "/thermo/entropy",
            "/thermo/gibbs",
            "/thermo/zero_point_energy",
            "/thermo/entropy_vibrational",
        ] {
            let mut wire = serde_json::to_value(&fresh).unwrap();
            let target = wire.pointer_mut(pointer).unwrap();
            *target = if pointer == "/thermo/rotors" {
                Value::Null
            } else if let Some(n) = target.as_u64() {
                json!(n + 1)
            } else if let Some(n) = target.as_f64() {
                json!(n + 0.1)
            } else {
                json!("altered")
            };
            let tampered = CalcResult::from_json(&wire.to_string()).unwrap();
            store.record(&key, &tampered, None).unwrap();
            let repaired = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
            assert!(!repaired.run.cached, "{analytic}: {pointer}");
            assert_eq!(repaired.thermo, fresh.thermo);
            assert_eq!(ctx.memory().used(), 0);
        }
        let mut legacy = spec.clone();
        legacy.engine.thermo.as_mut().unwrap().rotors = None;
        let mut injected = run(&ctx, &legacy);
        injected.thermo.as_mut().unwrap().rotors = fresh.thermo.unwrap().rotors;
        store
            .record(&CacheKey::of(&legacy).unwrap(), &injected, None)
            .unwrap();
        let repaired = execute_cached(&ctx, &legacy, Some(&mut store)).unwrap();
        assert!(!repaired.run.cached);
        assert!(repaired.thermo.unwrap().rotors.is_none());
    }
}

#[test]
fn bounded_lookup_exact_short_occupied_invalid_and_cancelled_admission() {
    for analytic in [false, true] {
        let spec = job(analytic);
        let bytes = plan(&spec, u64::MAX).unwrap().memory.required_bytes;
        let ctx = Ctx::new().with_memory_limit(bytes);
        let fresh = run(&ctx, &spec);
        let mut store = ProbeStore {
            inner: SqliteStore::in_memory().unwrap(),
            lookups: std::cell::Cell::new(0),
        };
        store
            .record(&CacheKey::of(&spec).unwrap(), &fresh, None)
            .unwrap();
        assert!(
            execute_cached(&ctx, &spec, Some(&mut store))
                .unwrap()
                .run
                .cached
        );
        let count = store.lookups.get();
        let short = Ctx::new().with_memory_limit(bytes - 1);
        assert_eq!(execute(&short, &spec).unwrap_err().code(), "MEM_EXCEEDED");
        assert_eq!(
            execute_cached(&short, &spec, Some(&mut store))
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        let held = qemicore_tensor::workspace::Reservation::new(&ctx, 1 << 20).unwrap();
        assert_eq!(
            execute_cached(&ctx, &spec, Some(&mut store))
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        drop(held);
        let mut bad = spec.clone();
        bad.engine.thermo.as_mut().unwrap().rotors.as_mut().unwrap()[0].mode = 99;
        assert_eq!(
            execute_cached(&ctx, &bad, Some(&mut store))
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
        ctx.cancel_token().cancel();
        assert_eq!(
            execute_cached(&ctx, &spec, Some(&mut store))
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
        assert_eq!(store.lookups.get(), count);
        assert_eq!(ctx.memory().used(), 0);
    }
}

struct ProbeStore {
    inner: SqliteStore,
    lookups: std::cell::Cell<usize>,
}
impl ResultStore for ProbeStore {
    fn lookup(&self, _key: &CacheKey) -> qemicore_common::Result<Option<CalcResult>> {
        panic!("rotor jobs must not use unbounded lookup")
    }
    fn lookup_bounded(
        &self,
        key: &CacheKey,
        limit: u64,
    ) -> qemicore_common::Result<Option<CalcResult>> {
        assert_eq!(limit, 4 << 20);
        self.lookups.set(self.lookups.get() + 1);
        self.inner.lookup_bounded(key, limit)
    }
    fn record(
        &mut self,
        key: &CacheKey,
        result: &CalcResult,
        path: Option<&std::path::Path>,
    ) -> qemicore_common::Result<()> {
        self.inner.record(key, result, path)
    }
    fn backend(&self) -> &'static str {
        self.inner.backend()
    }
}
