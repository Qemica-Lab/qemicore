//! Actual-reference analytic response, public admission, report and cache binding.
use super::*;
use qemicore_common::{
    ctx::{Detail, Progress, ProgressSink},
    schema::cache::AuditOutcome,
};
use qemicore_workflow::execute::execute_with_exports;
use std::sync::{Arc, Mutex};

fn request(model: &Value, method: &str) -> JobSpec {
    let mut spec = job(model, method, method != "RHF");
    spec.mol.geom = if method == "RHF" {
        "He 0 0 0\nH 0.2 -0.3 0.77"
    } else {
        "H 0 0 0\nH 0.2 0.8 0.3\nH -0.5 0.1 1.4"
    }
    .into();
    spec.mol.charge = i32::from(method == "RHF");
    spec.task.prop = "polarizability".into();
    spec.engine.response = Some("analytic".into());
    spec.engine.convergence = Some(1e-12);
    spec
}

type ScfEvent = (String, Option<u64>, Option<u64>);
#[derive(Default)]
struct Trace(Mutex<Vec<ScfEvent>>);
impl ProgressSink for Trace {
    fn emit(&self, event: &Progress) {
        if event.stage.contains("finite-basis/") && !matches!(event.detail, Detail::Leave { .. }) {
            self.0.lock().unwrap().push((
                event.stage.clone(),
                event.iteration,
                event.value.map(f64::to_bits),
            ));
        }
    }
}

fn bits(result: &CalcResult) -> Value {
    let p = result.polarizability.as_ref().unwrap();
    let r = result
        .factorization
        .as_ref()
        .unwrap()
        .interaction
        .as_ref()
        .unwrap()
        .properties
        .as_ref()
        .unwrap()
        .response
        .as_ref()
        .unwrap();
    json!([
        p.au.map(|row| row.map(f64::to_bits)),
        p.isotropic_au.to_bits(),
        p.anisotropy_au.to_bits(),
        p.field_au.to_bits(),
        p.asymmetry.to_bits(),
        p.iterations,
        r.electronic.raw_au.map(|row| row.map(f64::to_bits)),
        r.electronic.relative_residual.to_bits(),
        r.electronic.tolerance.to_bits(),
        r.frame_hash,
        r.report_hash,
        r.electronic.reference
    ])
}

#[test]
fn fixed_response_keeps_exactly_the_energy_jobs_actual_scf_in_every_spin_convention() {
    for (method, convention) in [
        ("RHF", None),
        ("UHF", None),
        ("ROHF", Some("roothaan")),
        ("ROHF", Some("davidson")),
    ] {
        let rank = if method == "RHF" { 3 } else { 6 };
        let mut selected = thc(rank);
        selected["replacement_target_ha"] = json!(100.0);
        for model in [spectral(0.02), thc(rank), selected] {
            let mut spec = request(&model, method);
            spec.engine.rohf_convention = convention.map(str::to_owned);
            let mut energy = spec.clone();
            energy.task.prop = "energy".into();
            energy.engine.response = None;
            let trace = Arc::new(Trace::default());
            let ctx = Ctx::new().with_progress(trace.clone());
            let expected = run(&ctx, &energy);
            let events = std::mem::take(&mut *trace.0.lock().unwrap());
            assert!(!events.is_empty());
            let actual = run(&ctx, &spec);
            assert_eq!(
                *trace.0.lock().unwrap(),
                events,
                "additional or substituted SCF"
            );
            assert_eq!(actual.energy, expected.energy);
            assert_eq!(actual.diag, expected.diag);
            assert_eq!(actual.props, expected.props);
            let r = actual
                .factorization
                .as_ref()
                .unwrap()
                .interaction
                .as_ref()
                .unwrap()
                .properties
                .as_ref()
                .unwrap()
                .response
                .as_ref()
                .unwrap();
            assert_eq!(r.electronic.reference, method);
            assert_eq!(r.electronic.iterations.len(), 3);
            assert!(r.electronic.relative_residual <= qemicore_scf::cphf::TOLERANCE);
            assert_eq!(r.frame_hash.len(), 64);
            assert_eq!(r.report_hash.len(), 64);
            assert!(serde_json::to_value(&expected).unwrap()["factorization"]["interaction"]["properties"].get("response").is_none());
            let text = qemicore_common::report::markdown::render(&actual).unwrap();
            assert!(text.contains("Retained static response"));
            assert!(text.contains("not an independently recomputed true residual"));
        }
    }
}

#[test]
fn response_example_json_toml_and_thread_bits_have_one_canonical_identity() {
    let example = JobSpec::from_toml(include_str!(
        "../../../doc/examples/shared-interaction-response.toml"
    ))
    .unwrap();
    for spec in vec![example, request(&thc(6), "UHF")].into_boxed_slice() {
        let canonical = canonical_spec(&spec).unwrap();
        assert_eq!(canonical_spec(&canonical).unwrap(), canonical);
        let restored = JobSpec::from_toml(&canonical.to_toml().unwrap()).unwrap();
        let json = JobSpec::from_json(&canonical.to_json().unwrap()).unwrap();
        assert_eq!(
            CacheKey::of(&restored).unwrap(),
            CacheKey::of(&json).unwrap()
        );
        let mut previous = None;
        for threads in [1, 2, 8] {
            let result = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| run(&Ctx::new(), &restored));
            let value = bits(&result);
            if let Some(old) = previous.replace(value.clone()) {
                assert_eq!(old, value);
            }
        }
        let mut energy = canonical.clone();
        energy.task.prop = "energy".into();
        energy.engine.response = None;
        assert_ne!(
            CacheKey::of(&canonical).unwrap(),
            CacheKey::of(&energy).unwrap()
        );
        assert!(
            plan(&canonical, u64::MAX).unwrap().memory.required_bytes
                > plan(&energy, u64::MAX).unwrap().memory.required_bytes
        );
    }
}

#[test]
fn static_response_cache_requires_source_frame_raw_tensor_and_payload_bindings() {
    for model in [spectral(0.02), thc(3)] {
        let spec = request(&model, "RHF");
        let ctx = Ctx::new();
        let base = Box::new(run(&ctx, &spec));
        let key = CacheKey::of(&spec).unwrap();
        let mut store = SqliteStore::in_memory().unwrap();
        store.record(&key, &base, None).unwrap();
        let hit = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
        assert!(hit.run.cached);
        assert_eq!(bits(&hit), bits(&base));
        let audited =
            execute_cached_verified(&ctx, &spec, &mut store, Verification::default()).unwrap();
        assert_eq!(
            audited.cache_audit.as_ref().unwrap().outcome,
            AuditOutcome::Matched
        );
        for (pointer, value) in [
            ("/polarizability", Value::Null),
            ("/polarizability/method", json!("finite-field")),
            ("/polarizability/isotropic_au", json!(123.0)),
            (
                "/factorization/interaction/properties/response",
                Value::Null,
            ),
            (
                "/factorization/interaction/properties/response/frame_hash",
                json!("a".repeat(64)),
            ),
            (
                "/factorization/interaction/properties/response/report_hash",
                json!("b".repeat(64)),
            ),
            (
                "/factorization/interaction/properties/response/electronic/raw_au/0/0",
                json!(99.0),
            ),
            (
                "/factorization/interaction/properties/response/electronic/relative_residual",
                json!(1.0),
            ),
            (
                "/factorization/interaction/properties/response/electronic/iterations",
                json!([]),
            ),
        ] {
            let mut wire = serde_json::to_value(&base).unwrap();
            *wire.pointer_mut(pointer).unwrap() = value;
            let altered: Box<CalcResult> = serde_json::from_value(wire).unwrap();
            store.record(&key, &altered, None).unwrap();
            let fresh = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
            assert!(!fresh.run.cached, "accepted {pointer}");
            assert_eq!(bits(&fresh), bits(&base));
        }
        assert_eq!(ctx.memory().used(), 0);
    }
}

struct CancelStage(Ctx, &'static str);
impl ProgressSink for CancelStage {
    fn emit(&self, event: &Progress) {
        if event.stage.ends_with(self.1) && matches!(event.detail, Detail::Enter) {
            self.0.cancel_token().cancel();
        }
    }
}

#[test]
fn response_admission_precedes_cache_and_cancelled_jobs_publish_no_tensor() {
    let spec = request(&spectral(0.02), "RHF");
    let bytes = plan(&spec, u64::MAX).unwrap().memory.required_bytes;
    run(&Ctx::new().with_memory_limit(bytes), &spec);
    let mut probe = ProbeStore {
        lookups: std::cell::Cell::new(0),
    };
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert_eq!(
        execute_cached(&short, &spec, Some(&mut probe))
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    let exact = Ctx::new().with_memory_limit(bytes);
    // Quotas charge even one byte; small-allocation reservations do not.
    let held = exact.reserve_memory(1).unwrap();
    assert_eq!(exact.memory().used(), 1);
    assert_eq!(
        execute_cached(&exact, &spec, Some(&mut probe))
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(exact.memory().used(), 1);
    drop(held);
    assert_eq!(exact.memory().used(), 0);
    exact.cancel_token().cancel();
    assert_eq!(
        execute_cached(&exact, &spec, Some(&mut probe))
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(probe.lookups.get(), 0);
    for stage in ["response/reference", "properties/reference"] {
        let root = Ctx::new();
        let ctx = root
            .clone()
            .with_progress(Arc::new(CancelStage(root.clone(), stage)));
        let result = execute(&ctx, &spec).unwrap();
        assert_eq!(result.status, Status::Fail);
        assert_eq!(result.error.as_ref().unwrap().code(), "CANCELLED");
        assert!(result.polarizability.is_none());
        assert!(result.factorization.is_none());
        assert!(!result.diag.converged);
        assert_eq!(root.memory().used(), 0);
    }
}

#[test]
fn response_exports_remain_full_reference_artifacts_without_an_extra_scf() {
    for method in ["RHF", "UHF"] {
        let mut spec = request(&spectral(0.02), method);
        spec.task.cubes = vec!["density".into()];
        spec.task.molden = true;
        let mut energy = spec.clone();
        energy.task.prop = "energy".into();
        energy.engine.response = None;
        let ctx = Ctx::new();
        let (base, expected) = execute_with_exports(&ctx, &energy).unwrap();
        let (actual, files) = execute_with_exports(&ctx, &spec).unwrap();
        assert_ne!(base.status, Status::Fail, "{:?}", base.error);
        assert_ne!(actual.status, Status::Fail, "{:?}", actual.error);
        assert!(actual.polarizability.is_some());
        assert_eq!(files.molden, expected.molden);
        assert_eq!(files.cubes.len(), 1);
        assert_eq!(files.cubes[0].contents, expected.cubes[0].contents);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn unsupported_response_modes_and_combinations_are_refused_before_cache_lookup() {
    let base = request(&spectral(0.02), "RHF");
    let mut probe = ProbeStore {
        lookups: std::cell::Cell::new(0),
    };
    for case in 0..6 {
        let mut spec = base.clone();
        match case {
            0 => spec.engine.response = None,
            1 => spec.engine.response = Some("finite-field".into()),
            2 => spec.method.method = "MP2".into(),
            3 => spec.method.functional = "PBE".into(),
            4 => spec.engine.field = Some(0.001),
            _ => {
                spec = JobSpec::from_toml(include_str!(
                    "../../../doc/examples/shared-interaction-family.toml"
                ))
                .unwrap();
                spec.task.prop = "polarizability".into();
                spec.engine.response = Some("analytic".into());
            }
        }
        assert!(
            execute_cached(&Ctx::new(), &spec, Some(&mut probe)).is_err(),
            "accepted case {case}"
        );
    }
    assert_eq!(probe.lookups.get(), 0);
}
