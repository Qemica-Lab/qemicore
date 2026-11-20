//! Ordinary native intensity jobs, all existing producers, and cache freshness.
use qemicore_common::{
    ctx::{Ctx, Progress, ProgressSink},
    schema::{
        job::JobSpec,
        raman::RamanIntensitySpec,
        result::{CalcResult, RamanBlock, Status},
    },
};
use qemicore_workflow::{
    execute, plan,
    store::{CacheKey, ResultStore, SqliteStore, execute_cached},
};
use serde_json::{Value, json};
use std::sync::Arc;

fn job(method: &str, functional: &str, analytic: bool, finite_field: bool) -> JobSpec {
    let open = method != "RHF";
    let geometry = if open {
        "Li 0 0 0\nH 1.2 0.1 -0.05"
    } else {
        "He 0 0 0\nH 0.8 0.1 -0.05"
    };
    let mut value = json!({
        "mol": {"geom":geometry, "charge":1, "mult":if open {2} else {1}},
        "method":{"method":method, "basis":"STO-3G", "functional":functional},
        "task":{"prop":"frequencies"},
        "engine":{"raman_step":0.001, "raman_intensity":{"laser_wavelength_nm":532., "temperature_kelvin":300.}}
    });
    if analytic {
        value["engine"]["hessian_response"] = json!("analytic");
    }
    if finite_field {
        value["engine"]["raman_field"] = json!(0.0001);
    }
    if !functional.is_empty() {
        value["engine"]["grid"] = json!({"radial":24,"angular_degree":11,"prune":false});
    }
    JobSpec::from_json(&value.to_string()).unwrap()
}

fn run(ctx: &Ctx, spec: &JobSpec) -> CalcResult {
    let result = execute(ctx, spec).unwrap();
    assert_ne!(result.status, Status::Fail, "{:?}", result.error);
    assert_eq!(ctx.memory().used(), 0);
    result
}

fn block(result: &CalcResult) -> &RamanBlock {
    result
        .freq
        .as_ref()
        .and_then(|f| f.raman.as_ref())
        .or_else(|| result.freq_analytic.as_ref().and_then(|f| f.raman.as_ref()))
        .unwrap()
}

fn frequency_value(result: &CalcResult) -> Value {
    if let Some(f) = &result.freq {
        serde_json::to_value(f).unwrap()
    } else {
        serde_json::to_value(result.freq_analytic.as_ref().unwrap()).unwrap()
    }
}

fn verify_unchanged(legacy: &CalcResult, with_intensity: &CalcResult) {
    let mut actual = frequency_value(with_intensity);
    actual["raman"].as_object_mut().unwrap().remove("intensity");
    assert_eq!(actual, frequency_value(legacy));
    assert_eq!(
        serde_json::to_value(&legacy.energy).unwrap(),
        serde_json::to_value(&with_intensity.energy).unwrap()
    );
    assert_eq!(
        serde_json::to_value(&legacy.thermo).unwrap(),
        serde_json::to_value(&with_intensity.thermo).unwrap()
    );
    assert_eq!(
        block(legacy).scf_evaluations,
        block(with_intensity).scf_evaluations
    );
    assert_eq!(
        block(legacy).polarizability_evaluations,
        block(with_intensity).polarizability_evaluations
    );
    assert_ne!(legacy.run.id, with_intensity.run.id);
}

fn producer_routes(analytic: bool) {
    for (method, functional) in [
        ("RHF", ""),
        ("UHF", ""),
        ("ROHF", ""),
        ("RHF", "SVWN"),
        ("UHF", "SVWN"),
    ] {
        for finite_field in [false, true] {
            let spec = job(method, functional, analytic, finite_field);
            let result = run(&Ctx::new(), &spec);
            let intensity = block(&result).intensity.as_ref().unwrap();
            assert_eq!(intensity.method, qemicore_opt::raman::METHOD);
            assert_eq!(
                intensity.lines.len(),
                block(&result).activities_angstrom4_u.len()
            );
            assert!(
                intensity
                    .lines
                    .iter()
                    .flatten()
                    .any(|line| line.stokes.is_some_and(|c| c.power_m2_sr > 0.))
            );
            let mut legacy_spec = spec.clone();
            legacy_spec.engine.raman_intensity = None;
            let legacy = run(&Ctx::new(), &legacy_spec);
            verify_unchanged(&legacy, &result);
            let round_trip = CalcResult::from_json(&result.to_json().unwrap()).unwrap();
            assert_eq!(block(&round_trip), block(&result));
            let text = qemicore_common::report::markdown::render(&result).unwrap();
            assert!(text.contains("Harmonic Raman cross sections"));
            assert!(text.contains("power cross section / m^2 sr^-1"));
            assert!(text.contains("photon cross section / m^2 sr^-1"));
        }
    }
}

#[test]
fn numerical_hessian_hf_open_shell_ks_and_finite_fields_share_the_postprocessor() {
    producer_routes(false);
}

#[test]
fn analytic_hessian_hf_open_shell_ks_and_finite_fields_share_the_postprocessor() {
    producer_routes(true);
}

#[test]
fn explicit_conditions_are_independent_of_ir_and_thermochemistry_and_threads() {
    let mut spec = job("RHF", "", false, false);
    spec.engine.ir_step = Some(0.001);
    let mut value = serde_json::to_value(&spec).unwrap();
    value["engine"]["thermo"] = json!({"temperature":77., "frequency_scale":0.9});
    spec = JobSpec::from_json(&value.to_string()).unwrap();
    let baseline = run(&Ctx::new(), &spec);
    for threads in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let result = pool.install(|| run(&Ctx::new(), &spec));
        assert_eq!(frequency_value(&result), frequency_value(&baseline));
    }
    spec.engine.raman_intensity = None;
    verify_unchanged(&run(&Ctx::new(), &spec), &baseline);
    spec.engine.raman_intensity = Some(RamanIntensitySpec {
        laser_wavelength_nm: 633.,
        temperature_kelvin: 0.,
    });
    let cold = run(&Ctx::new(), &spec);
    assert_eq!(
        block(&cold).activities_angstrom4_u,
        block(&baseline).activities_angstrom4_u
    );
    assert_eq!(
        serde_json::to_value(&cold.thermo).unwrap(),
        serde_json::to_value(&baseline.thermo).unwrap()
    );
    for line in block(&cold)
        .intensity
        .as_ref()
        .unwrap()
        .lines
        .iter()
        .flatten()
    {
        assert_eq!(line.anti_stokes.power_m2_sr.to_bits(), 0_f64.to_bits());
    }
}

#[test]
fn cached_reports_are_rederived_and_tampering_misses_with_unchanged_parent_ceiling() {
    for analytic in [false, true] {
        let spec = job("RHF", "", analytic, false);
        let ctx = Ctx::new();
        let fresh = run(&ctx, &spec);
        let key = CacheKey::of(&spec).unwrap();
        let mut store = SqliteStore::in_memory().unwrap();
        store.record(&key, &fresh, None).unwrap();
        assert!(
            execute_cached(&ctx, &spec, Some(&mut store))
                .unwrap()
                .run
                .cached
        );
        let frequency = if analytic { "freq_analytic" } else { "freq" };
        for pointer in [
            "/method",
            "/geometry",
            "/laser_wavelength_nm",
            "/temperature_kelvin",
            "/incident_energy_hartree",
            "/thermal_energy_hartree",
            "/lines/0/stokes/scattered_energy_hartree",
            "/lines/0/stokes/power_m2_sr",
            "/lines/0/stokes/photon_m2_sr",
            "/lines/0/anti_stokes/scattered_energy_hartree",
            "/lines/0/anti_stokes/power_m2_sr",
            "/lines/0/anti_stokes/photon_m2_sr",
            "",
        ] {
            let mut stale = serde_json::to_value(&fresh).unwrap();
            let path = format!("/{frequency}/raman/intensity{pointer}");
            let target = stale.pointer_mut(&path).unwrap();
            *target = if pointer.is_empty() {
                Value::Null
            } else {
                target
                    .as_f64()
                    .map_or_else(|| json!("altered"), |n| json!(n + 1.))
            };
            let stale = CalcResult::from_json(&stale.to_string()).unwrap();
            store.record(&key, &stale, None).unwrap();
            let repaired = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
            assert!(!repaired.run.cached, "{analytic}: {pointer}");
            assert_eq!(block(&repaired), block(&fresh));
            assert_eq!(ctx.memory().used(), 0);
        }
    }
}

#[test]
fn legacy_requests_do_not_reuse_unrequested_cached_cross_sections() {
    for analytic in [false, true] {
        let ctx = Ctx::new();
        let mut spec = job("RHF", "", analytic, false);
        let requested = run(&ctx, &spec);
        let intensity = block(&requested).intensity.clone().unwrap();
        spec.engine.raman_intensity = None;
        let legacy = run(&ctx, &spec);
        assert!(block(&legacy).intensity.is_none());
        let frequency = if analytic { "freq_analytic" } else { "freq" };
        let mut injected = serde_json::to_value(&legacy).unwrap();
        injected[frequency]["raman"]["intensity"] = serde_json::to_value(intensity).unwrap();
        let injected = CalcResult::from_json(&injected.to_string()).unwrap();
        // Keep the legacy identity and every original activity/response field:
        // only the unexpected derived report should make this entry stale.
        assert_eq!(injected.run.id, legacy.run.id);
        let key = CacheKey::of(&spec).unwrap();
        let mut store = SqliteStore::in_memory().unwrap();
        store.record(&key, &injected, None).unwrap();
        let repaired = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
        assert!(!repaired.run.cached);
        assert_eq!(repaired.run.id, legacy.run.id);
        assert_eq!(frequency_value(&repaired), frequency_value(&legacy));
        assert!(
            serde_json::to_value(block(&repaired))
                .unwrap()
                .get("intensity")
                .is_none()
        );
        let reused = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
        assert!(reused.run.cached);
        assert_eq!(frequency_value(&reused), frequency_value(&legacy));
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn planned_admission_applies_before_fresh_and_cached_execution() {
    let spec = job("RHF", "", false, false);
    let plan = plan(&spec, u64::MAX).unwrap();
    let bytes = plan.memory.required_bytes;
    let exact = Ctx::new().with_memory_limit(bytes);
    let result = run(&exact, &spec);
    assert_eq!(result.run.id, plan.run_id);
    let mut store = ProbeStore {
        inner: SqliteStore::in_memory().unwrap(),
        lookups: std::cell::Cell::new(0),
    };
    store
        .record(&CacheKey::of(&spec).unwrap(), &result, None)
        .unwrap();
    assert!(
        execute_cached(&exact, &spec, Some(&mut store))
            .unwrap()
            .run
            .cached
    );
    let lookups = store.lookups.get();
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert_eq!(execute(&short, &spec).unwrap_err().code(), "MEM_EXCEEDED");
    assert_eq!(
        execute_cached(&short, &spec, Some(&mut store))
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);
    assert_eq!(store.lookups.get(), lookups);
    // The ceiling and cached run metadata stay identical: live parent storage
    // must prevent even lookup, not merely force a compatibility cache miss.
    let held = qemicore_tensor::workspace::Reservation::new(&exact, 1 << 20).unwrap();
    assert_eq!(
        execute_cached(&exact, &spec, Some(&mut store))
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(store.lookups.get(), lookups);
    assert_eq!(exact.memory().used(), 1 << 20);
    drop(held);
    assert_eq!(exact.memory().used(), 0);
    let mut invalid = spec.clone();
    invalid
        .engine
        .raman_intensity
        .as_mut()
        .unwrap()
        .temperature_kelvin = -1.;
    assert_eq!(
        execute_cached(&exact, &invalid, Some(&mut store))
            .unwrap_err()
            .code(),
        "INVALID_INPUT"
    );
    assert_eq!(store.lookups.get(), lookups);
    exact.cancel_token().cancel();
    assert_eq!(
        execute_cached(&exact, &spec, Some(&mut store))
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(store.lookups.get(), lookups);
    let mut legacy = spec.clone();
    legacy.engine.raman_intensity = None;
    assert!(
        qemicore_workflow::plan(&legacy, u64::MAX)
            .unwrap()
            .memory
            .required_bytes
            < bytes
    );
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

struct CancelSpectrum(Ctx);
impl ProgressSink for CancelSpectrum {
    fn emit(&self, progress: &Progress) {
        if progress.stage.ends_with("raman-intensity") && progress.fraction.is_some() {
            self.0.cancel_token().cancel();
        }
    }
}

#[test]
fn cancellation_during_postprocessing_returns_no_partial_result() {
    let parent = Ctx::new();
    let ctx = parent
        .clone()
        .with_progress(Arc::new(CancelSpectrum(parent)));
    assert_eq!(
        execute(&ctx, &job("RHF", "", false, false))
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn monatomic_request_has_an_empty_spectrum_and_no_response_solves() {
    let mut spec = job("RHF", "", false, false);
    spec.mol.geom = "He 0 0 0".into();
    spec.mol.charge = 0;
    let result = run(&Ctx::new(), &spec);
    assert!(block(&result).intensity.as_ref().unwrap().lines.is_empty());
    assert_eq!(block(&result).polarizability_evaluations, 0);
}
