//! Public retained exports: reference semantics, ownership, identity and cache boundaries.
use super::*;
use qemicore_common::ctx::{Detail, Progress, ProgressSink};
use qemicore_workflow::execute::{Exports, execute_with_exports};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, Ordering},
};

type ScfEvent = (String, Option<u64>, Option<u64>);
#[derive(Default)]
struct ScfTrace(Mutex<Vec<ScfEvent>>);
impl ProgressSink for ScfTrace {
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

fn export_request(model: &Value, method: &str, open: bool) -> JobSpec {
    let mut spec = job(model, method, open);
    spec.task.cubes = ["density", "spin-density", "esp"]
        .map(str::to_owned)
        .to_vec();
    if !open && method != "UHF" {
        spec.task.cubes.extend(["homo".into(), "lumo".into()]);
    }
    spec.task.molden = true;
    spec
}

fn exported(ctx: &Ctx, spec: &JobSpec) -> (CalcResult, Exports) {
    let (result, files) = execute_with_exports(ctx, spec).unwrap();
    assert_ne!(result.status, Status::Fail, "{:?}", result.error);
    assert_eq!(ctx.memory().used(), 0);
    assert_eq!(files.cubes.len(), spec.task.cubes.len());
    assert_eq!(files.molden.is_some(), spec.task.molden);
    (result, files)
}

#[test]
fn native_fixed_exports_keep_reference_results_and_exact_scf_progress_in_all_flavours() {
    for (method, open, convention) in [
        ("RHF", false, None),
        ("UHF", true, None),
        ("ROHF", true, Some("roothaan")),
        ("ROHF", true, Some("davidson")),
    ] {
        for model in [spectral(0.02), thc(if open { 6 } else { 3 })] {
            let mut spec = export_request(&model, method, open);
            spec.engine.rohf_convention = convention.map(str::to_owned);
            let mut plain = spec.clone();
            plain.task.cubes.clear();
            plain.task.molden = false;
            let trace = Arc::new(ScfTrace::default());
            let ctx = Ctx::new().with_progress(trace.clone());
            let reference = run(&ctx, &plain);
            let expected_trace = std::mem::take(&mut *trace.0.lock().unwrap());
            assert!(!expected_trace.is_empty());
            let (actual, files) = exported(&ctx, &spec);
            assert_eq!(
                *trace.0.lock().unwrap(),
                expected_trace,
                "no extra or substituted molecular SCF"
            );
            assert_eq!(actual.energy, reference.energy);
            assert_eq!(actual.diag, reference.diag);
            assert_eq!(actual.props, reference.props);
            let text = files.molden.unwrap();
            let n = if open { 3 } else { 2 };
            assert_eq!(text.matches(" Spin= Alpha").count(), n);
            assert_eq!(
                text.matches(" Spin= Beta").count(),
                if method == "UHF" { n } else { 0 }
            );
            assert!(!text.contains("NaN") && !text.contains("inf"));
            for cube in files.cubes {
                assert!(!cube.contents.contains("NaN") && !cube.contents.contains("inf"));
            }
        }
    }
}

#[test]
fn export_controls_are_canonical_and_files_keep_bits_across_threads() {
    let mut spec = export_request(&spectral(0.02), "RHF", false);
    spec.task.cubes = vec![
        " DENSITY ".into(),
        " SPIN-DENSITY ".into(),
        "potential".into(),
        "MO:02".into(),
    ];
    let canonical = canonical_spec(&spec).unwrap();
    assert_eq!(
        canonical.task.cubes,
        ["density", "spin-density", "esp", "mo:2"]
    );
    assert_eq!(canonical_spec(&canonical).unwrap(), canonical);
    let restored = JobSpec::from_toml(&canonical.to_toml().unwrap()).unwrap();
    assert_eq!(canonical_spec(&restored).unwrap(), canonical);
    assert_eq!(
        CacheKey::of(&spec).unwrap(),
        CacheKey::of(&restored).unwrap()
    );
    let expected = exported(&Ctx::new(), &spec).1;
    for threads in [1, 2, 8] {
        let (_, actual) = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| exported(&Ctx::new(), &restored));
        assert_eq!(actual, expected);
    }
    let mut plain = spec.clone();
    plain.task.cubes.clear();
    plain.task.molden = false;
    assert_ne!(CacheKey::of(&spec).unwrap(), CacheKey::of(&plain).unwrap());
}

#[test]
fn open_shell_spin_export_is_in_the_complete_retained_job_admission() {
    for method in ["UHF", "ROHF"] {
        for model in [spectral(0.02), thc(6)] {
            let spec = export_request(&model, method, true);
            let bytes = plan(&spec, u64::MAX).unwrap().memory.required_bytes;
            exported(&Ctx::new().with_memory_limit(bytes), &spec);
            for held in [false, true] {
                let ctx = Ctx::new().with_memory_limit(if held { bytes } else { bytes - 1 });
                let owner = held.then(|| ctx.reserve_memory(1).unwrap());
                let (failed, files) = execute_with_exports(&ctx, &spec).unwrap();
                assert_eq!(failed.status, Status::Fail);
                assert_eq!(failed.error.unwrap().code(), "MEM_EXCEEDED");
                assert_eq!(files, Exports::default());
                drop(owner);
                assert_eq!(ctx.memory().used(), 0);
            }
        }
    }
}

struct CancelMolden {
    root: Ctx,
    seen: AtomicBool,
}
impl ProgressSink for CancelMolden {
    fn emit(&self, event: &Progress) {
        if event.stage.ends_with("exports/molden") && matches!(event.detail, Detail::Enter) {
            assert!(self.root.memory().used() > 0);
            self.seen.store(true, Ordering::SeqCst);
            self.root.cancel_token().cancel();
        }
    }
}

#[test]
fn whole_export_exact_short_held_and_live_cancelled_jobs_never_return_partial_files() {
    let spec = export_request(&spectral(0.02), "RHF", false);
    let bytes = plan(&spec, u64::MAX).unwrap().memory.required_bytes;
    let root = Ctx::new().with_memory_limit(bytes);
    exported(&root, &spec);
    for held in [false, true] {
        let ctx = Ctx::new().with_memory_limit(if held { bytes } else { bytes - 1 });
        let owner = held.then(|| ctx.reserve_memory(1).unwrap());
        let (failed, files) = execute_with_exports(&ctx, &spec).unwrap();
        assert_eq!(failed.status, Status::Fail);
        assert_eq!(failed.error.unwrap().code(), "MEM_EXCEEDED");
        assert_eq!(files, Exports::default());
        drop(owner);
        assert_eq!(ctx.memory().used(), 0);
    }
    let sink = Arc::new(CancelMolden {
        root: root.clone(),
        seen: AtomicBool::new(false),
    });
    let (failed, files) =
        execute_with_exports(&root.clone().with_progress(sink.clone()), &spec).unwrap();
    assert!(sink.seen.load(Ordering::SeqCst));
    assert_eq!(failed.status, Status::Fail);
    assert_eq!(failed.error.unwrap().code(), "CANCELLED");
    assert_eq!(files, Exports::default());
    assert_eq!(root.memory().used(), 0);
}

#[test]
fn active_space_and_fno_exports_are_the_full_reference_not_the_resource_frame() {
    for model in [spectral(0.02), thc(28)] {
        let mut spec = export_request(&model, "MP2", false);
        spec.mol.geom = "O 0 0 0\nH 0 -0.757 0.587\nH 0 0.757 0.587".into();
        spec.task.prop = "resource".into();
        spec.task.cubes.push("mo:7".into());
        spec.method.frozen_core = Some(qemicore_common::schema::job::FrozenCoreSpec::Count(1));
        spec.method.fno_threshold = Some(1e-3);
        let (full, expected) = exported(&Ctx::new(), &spec);
        spec.task.active_space = Some(
            serde_json::from_value(json!({"selection":"window","electrons":2,"orbitals":2}))
                .unwrap(),
        );
        let (active, actual) = exported(&Ctx::new(), &spec);
        assert_eq!(actual, expected);
        assert_eq!(active.energy, full.energy);
        assert_eq!(active.correlation, full.correlation);
        assert_eq!(actual.molden.unwrap().matches(" Spin= Alpha").count(), 7);
        assert!(active.resource.unwrap().active_space.is_some());
    }
}

struct NoStore;
impl ResultStore for NoStore {
    fn backend(&self) -> &'static str {
        "test-no-export-store"
    }
    fn lookup(&self, _: &CacheKey) -> qemicore_common::Result<Option<CalcResult>> {
        panic!("export cache lookup")
    }
    fn record(
        &mut self,
        _: &CacheKey,
        _: &CalcResult,
        _: Option<&std::path::Path>,
    ) -> qemicore_common::Result<()> {
        panic!("export cache write")
    }
}

#[test]
fn exports_bypass_document_stores_and_refuse_cache_audits() {
    let spec = export_request(&thc(3), "RHF", false);
    let ctx = Ctx::new();
    let mut store = NoStore;
    let result = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
    assert_ne!(result.status, Status::Fail, "{:?}", result.error);
    assert!(!result.run.cached);
    assert_eq!(
        execute_cached_verified(&ctx, &spec, &mut store, Verification::default())
            .unwrap_err()
            .code(),
        "INVALID_INPUT"
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn bounded_duplicate_unknown_and_open_shell_orbital_requests_are_explicit_refusals() {
    for fields in [
        vec!["density".into(); 133],
        vec!["x".repeat(33)],
        vec!["esp".into(), "potential".into()],
        vec!["unknown".into()],
        vec!["mo:0".into()],
    ] {
        let mut spec = export_request(&spectral(0.02), "RHF", false);
        spec.task.cubes = fields;
        assert!(canonical_spec(&spec).is_err());
    }
    for (method, open, field) in [
        ("UHF", true, "homo"),
        // ROHF accepts `mo:<n>` on its one shared set since 2026-10-11; the
        // spin-indexed spelling is the one it refuses.
        ("ROHF", true, "alpha:1"),
        ("RHF", false, "mo:999"),
    ] {
        let mut spec = export_request(&spectral(0.02), method, open);
        spec.task.cubes = vec![field.into()];
        assert_eq!(plan(&spec, u64::MAX).unwrap_err().code(), "INVALID_INPUT");
    }
}
