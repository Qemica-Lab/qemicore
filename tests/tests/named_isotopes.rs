//! Named source masses must be the same physical mass path as explicit input.
use qemicore_common::{
    ctx::Ctx,
    schema::{
        job::{JobSpec, ThermoSpec},
        result::{CalcResult, Status},
    },
};
use qemicore_workflow::{
    execute, plan,
    settings::canonical_spec,
    store::{CacheKey, ResultStore, SqliteStore, execute_cached},
};
use serde_json::{Value, json};

fn job(analytic: bool, labels: &[&str]) -> JobSpec {
    let mut value = json!({
        "mol":{"geom":"H 0 0 0\nH 0 0 0.74"},
        "method":{"method":"RHF","basis":"STO-3G"}, "task":{"prop":"frequencies"},
        "engine":{"thermo":{"isotopes":{"labels":labels}}}
    });
    if analytic {
        value["engine"]["hessian_response"] = json!("analytic");
    }
    JobSpec::from_json(&value.to_string()).unwrap()
}

fn run(ctx: &Ctx, spec: &JobSpec) -> CalcResult {
    let result = execute(ctx, spec).unwrap();
    assert_ne!(result.status, Status::Fail, "{:?}", result.error);
    assert_eq!(ctx.memory().used(), 0);
    result
}

fn frequencies(result: &CalcResult) -> Value {
    result.freq.as_ref().map_or_else(
        || serde_json::to_value(result.freq_analytic.as_ref().unwrap()).unwrap(),
        |f| serde_json::to_value(f).unwrap(),
    )
}

#[test]
fn canonical_source_and_mass_identity_are_idempotent_and_legacy_is_unchanged() {
    let spec = job(false, &["H-2", "H-1"]);
    let canonical = canonical_spec(&spec).unwrap();
    assert_eq!(canonical_spec(&canonical).unwrap(), canonical);
    let thermo = canonical.engine.thermo.as_ref().unwrap();
    assert_eq!(
        thermo.isotopes.as_ref().unwrap().dataset.as_deref(),
        Some("ame2020-h-ar/1")
    );
    assert_eq!(
        thermo
            .masses_u
            .as_ref()
            .unwrap()
            .iter()
            .map(|x| x.to_bits())
            .collect::<Vec<_>>(),
        [2.014_101_777_844_f64, 1.007_825_031_898].map(f64::to_bits)
    );
    assert_eq!(
        plan(&spec, u64::MAX).unwrap().run_id,
        canonical.content_hash().unwrap().short()
    );
    assert_eq!(
        CacheKey::of(&spec).unwrap(),
        CacheKey::of(&canonical).unwrap()
    );
    let from_toml = JobSpec::from_toml(&canonical.to_toml().unwrap()).unwrap();
    assert_eq!(canonical_spec(&from_toml).unwrap(), canonical);
    let mut numeric = canonical.clone();
    numeric.engine.thermo.as_mut().unwrap().isotopes = None;
    assert_ne!(
        CacheKey::of(&numeric).unwrap(),
        CacheKey::of(&spec).unwrap()
    );
    let mut changed = spec.clone();
    changed
        .engine
        .thermo
        .as_mut()
        .unwrap()
        .isotopes
        .as_mut()
        .unwrap()
        .labels
        .swap(0, 1);
    assert_ne!(
        CacheKey::of(&changed).unwrap(),
        CacheKey::of(&spec).unwrap()
    );
    let mut legacy = numeric;
    legacy.engine.thermo = None;
    let mut defaults = legacy.clone();
    defaults.engine.thermo = Some(ThermoSpec::default());
    defaults.engine.thermo.as_mut().unwrap().masses_u =
        Some(vec![qemicore_mol::element::mass(1).unwrap(); 2]);
    assert_eq!(
        CacheKey::of(&legacy).unwrap(),
        CacheKey::of(&defaults).unwrap()
    );
    let wire = serde_json::to_value(canonical_spec(&legacy).unwrap()).unwrap();
    assert!(wire["engine"]["thermo"].get("isotopes").is_none());
    assert!(wire["engine"]["thermo"].get("masses_u").is_none());
}

#[test]
fn unsupported_ambiguous_and_conflicting_inputs_are_refused() {
    let spec = job(false, &["H-2", "H-1"]);
    for labels in [
        vec![],
        vec!["H-2"],
        vec!["H-2", "H-1", "H-1"],
        vec!["D", "H-1"],
        vec!["He-4", "H-1"],
        vec!["H-4", "H-1"],
        vec!["H-02", "H-1"],
    ] {
        let bad = job(false, &labels);
        assert_eq!(canonical_spec(&bad).unwrap_err().code(), "INVALID_INPUT");
        assert!(plan(&bad, u64::MAX).is_err());
    }
    for prop in ["energy", "optimize", "irc", "polarizability"] {
        let mut bad = spec.clone();
        bad.task.prop = prop.into();
        assert!(canonical_spec(&bad).is_err());
    }
    let mut bad = spec.clone();
    bad.engine
        .thermo
        .as_mut()
        .unwrap()
        .isotopes
        .as_mut()
        .unwrap()
        .dataset = Some("AME2012".into());
    assert!(canonical_spec(&bad).is_err());
    for masses in [
        vec![],
        vec![2.0, 1.0],
        vec![f64::NAN, 1.0],
        vec![2.014_101_777_844, 1.007_825_031_898_001],
    ] {
        let mut bad = spec.clone();
        bad.engine.thermo.as_mut().unwrap().masses_u = Some(masses);
        assert_eq!(canonical_spec(&bad).unwrap_err().code(), "INVALID_INPUT");
    }
    let mut wire = serde_json::to_value(&spec).unwrap();
    wire["engine"]["thermo"]["isotopes"]["abundances"] = json!([0.5, 0.5]);
    assert!(JobSpec::from_json(&wire.to_string()).is_err());
}

#[test]
fn named_and_numeric_masses_agree_for_both_hessians_and_all_response_families() {
    for analytic in [false, true] {
        for (method, functional, field) in [
            ("RHF", "", false),
            ("UHF", "", false),
            ("ROHF", "", false),
            ("RHF", "PBE", false),
            ("UHF", "PBE", false),
            ("RHF", "", true),
        ] {
            let mut spec = job(analytic, &["H-2", "H-1"]);
            spec.method.method = method.into();
            spec.method.functional = functional.into();
            if !functional.is_empty() {
                spec.engine.grid = Some(qemicore_common::schema::job::GridSpec {
                    radial: Some(24),
                    angular_degree: Some(11),
                    prune: Some(false),
                    ..Default::default()
                });
            }
            if method != "RHF" {
                spec.mol.charge = 1;
                spec.mol.mult = 2;
            }
            spec.engine.ir_step = Some(0.001);
            spec.engine.raman_step = Some(0.001);
            if field {
                spec.engine.raman_field = Some(0.0001);
            }
            let mut numeric = spec.clone();
            numeric.engine.thermo.as_mut().unwrap().isotopes = None;
            numeric.engine.thermo.as_mut().unwrap().masses_u =
                Some(vec![2.014_101_777_844, 1.007_825_031_898]);
            let ctx = Ctx::new();
            let named = run(&ctx, &spec);
            let explicit = run(&ctx, &numeric);
            assert_ne!(named.run.id, explicit.run.id);
            assert_eq!(named.energy, explicit.energy);
            assert_eq!(
                frequencies(&named),
                frequencies(&explicit),
                "{method}/{functional}/{analytic}/{field}"
            );
            let mut thermal = named.thermo.clone().unwrap();
            let source = thermal.isotopes.take().unwrap();
            assert_eq!(thermal, explicit.thermo.unwrap());
            assert_eq!(source.atoms.len(), 2);
            assert_eq!(source.atoms[0].label, "H-2");
            assert_eq!(source.license, "CC-BY-3.0");
            let report = qemicore_common::report::markdown::render(&named).unwrap();
            assert!(report.contains("Named-isotope masses"));
            assert!(report.contains("Meng Wang") && report.contains("CC-BY-3.0"));
            assert!(report.contains("not propagated") && report.contains("not bare nuclear"));
        }
    }
}

#[test]
fn independent_diatomic_mass_ratios_and_isotope_symmetry_hold() {
    let h = 1.007_825_031_898_f64;
    let d = 2.014_101_777_844_f64;
    for analytic in [false, true] {
        let ctx = Ctx::new();
        let hh = run(&ctx, &job(analytic, &["H-1", "H-1"]));
        let dd = run(&ctx, &job(analytic, &["H-2", "H-2"]));
        let hd = run(&ctx, &job(analytic, &["H-1", "H-2"]));
        let wave = |r: &CalcResult| frequencies(r)["wavenumbers"][0].as_f64().unwrap();
        assert!((wave(&dd) / wave(&hh) - (h / d).sqrt()).abs() < 2e-10);
        assert!((wave(&hd) / wave(&hh) - ((h + d) / (2.0 * d)).sqrt()).abs() < 2e-10);
        assert_eq!(hh.energy, dd.energy);
        assert_eq!(hh.energy, hd.energy);
        let thermal = |r: &CalcResult| r.thermo.clone().unwrap();
        assert_eq!(thermal(&hh).symmetry_number, Some(2));
        assert_eq!(thermal(&dd).symmetry_number, Some(2));
        assert_eq!(thermal(&hd).symmetry_number, Some(1));
        let shift = thermal(&dd).entropy_translational - thermal(&hh).entropy_translational;
        let expected = 1.5 * qemicore_common::units::BOLTZMANN_HARTREE_PER_KELVIN * (d / h).ln();
        assert!((shift - expected).abs() < 1e-14);
    }
}

#[test]
fn missing_or_tampered_source_and_actual_mass_fields_miss_cache() {
    for analytic in [false, true] {
        let spec = job(analytic, &["H-2", "H-1"]);
        let ctx = Ctx::new();
        let mut store = SqliteStore::in_memory().unwrap();
        let fresh = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
        assert!(
            execute_cached(&ctx, &spec, Some(&mut store))
                .unwrap()
                .run
                .cached
        );
        let key = CacheKey::of(&spec).unwrap();
        let freq = if analytic { "freq_analytic" } else { "freq" };
        for pointer in [
            "/thermo/isotopes",
            "/thermo/isotopes/dataset",
            "/thermo/isotopes/data_sha256",
            "/thermo/isotopes/license",
            "/thermo/isotopes/atoms/0/label",
            "/thermo/isotopes/atoms/0/uncertainty_u",
            "/thermo/masses_u/0",
            &format!("/{freq}/normal_modes/masses_u/0"),
        ] {
            let mut value = serde_json::to_value(&fresh).unwrap();
            let target = value.pointer_mut(pointer).unwrap();
            *target = if pointer == "/thermo/isotopes" {
                Value::Null
            } else {
                target
                    .as_f64()
                    .map_or_else(|| json!("altered"), |n| json!(n + 1.0))
            };
            store
                .record(
                    &key,
                    &CalcResult::from_json(&value.to_string()).unwrap(),
                    None,
                )
                .unwrap();
            let repaired = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
            assert!(!repaired.run.cached, "{analytic}: {pointer}");
            assert_eq!(repaired.thermo, fresh.thermo);
            assert_eq!(frequencies(&repaired), frequencies(&fresh));
            assert_eq!(ctx.memory().used(), 0);
        }
        let mut legacy = spec.clone();
        legacy.engine.thermo = None;
        let mut injected = run(&ctx, &legacy);
        injected.thermo.as_mut().unwrap().isotopes = fresh.thermo.unwrap().isotopes;
        store
            .record(&CacheKey::of(&legacy).unwrap(), &injected, None)
            .unwrap();
        let repaired = execute_cached(&ctx, &legacy, Some(&mut store)).unwrap();
        assert!(!repaired.run.cached);
        assert!(repaired.thermo.unwrap().isotopes.is_none());
        assert!(
            execute_cached(&ctx, &legacy, Some(&mut store))
                .unwrap()
                .run
                .cached
        );
    }
}

#[test]
fn atomic_empty_spectra_and_exact_legacy_mass_matches_retain_named_provenance() {
    for analytic in [false, true] {
        let mut spec = job(analytic, &["He-4"]);
        spec.mol.geom = "He 0 0 0".into();
        spec.engine.raman_step = Some(0.001);
        let result = run(&Ctx::new(), &spec);
        let freq = frequencies(&result);
        assert_eq!(freq["wavenumbers"], json!([]));
        assert_eq!(freq["raman"]["polarizability_evaluations"], 0);
        let thermal = result.thermo.unwrap();
        assert_eq!(thermal.symmetry_number, None);
        assert_eq!(thermal.isotopes.unwrap().atoms[0].label, "He-4");
    }
    // C-12 happens to equal the legacy default exactly. Names still identify
    // the reviewed source, whereas a numerical-only default canonicalizes away.
    let mut carbon = job(false, &["C-12"]);
    carbon.mol.geom = "C 0 0 0".into();
    let named = canonical_spec(&carbon).unwrap();
    assert_eq!(
        named
            .engine
            .thermo
            .as_ref()
            .unwrap()
            .masses_u
            .as_ref()
            .unwrap()[0]
            .to_bits(),
        12.0_f64.to_bits()
    );
    let mut numeric = named.clone();
    numeric.engine.thermo.as_mut().unwrap().isotopes = None;
    let numeric = canonical_spec(&numeric).unwrap();
    assert!(numeric.engine.thermo.as_ref().unwrap().masses_u.is_none());
    assert_ne!(
        named.content_hash().unwrap(),
        numeric.content_hash().unwrap()
    );
}

#[test]
fn admission_and_cancellation_precede_store_lookup() {
    for analytic in [false, true] {
        let spec = job(analytic, &["H-2", "H-1"]);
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
        bad.engine
            .thermo
            .as_mut()
            .unwrap()
            .isotopes
            .as_mut()
            .unwrap()
            .labels[0] = "He-4".into();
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
    fn lookup(&self, key: &CacheKey) -> qemicore_common::Result<Option<CalcResult>> {
        self.lookups.set(self.lookups.get() + 1);
        self.inner.lookup(key)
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
