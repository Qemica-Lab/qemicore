//! Standalone optimized physical scenarios over actual final native workloads.
use qemicore_common::{
    ctx::{Ctx, Progress, ProgressSink},
    schema::{
        job::JobSpec,
        result::{CalcResult, Status},
    },
};
use qemicore_resource::{
    Device, SurfaceCode,
    factory::{
        Settings,
        heterogeneous::optimization::{self as opt, record},
    },
};
use qemicore_workflow::{
    execute, plan,
    settings::canonical_spec,
    store::{
        CacheKey, ResultStore, SqliteStore, Verification, execute_cached, execute_cached_verified,
    },
};
use serde_json::{Value, json};
use std::sync::Arc;

fn value() -> Value {
    json!({"mol":{"geom":"H 0 0 0\nH 0 0 0.74"},"method":{"method":"RHF","basis":"STO-3G"},
        "engine":{"fock":"direct","cholesky_threshold":0.01,"stability":{"mode":"off"}},
        "task":{"prop":"resource","encoding":{"parallel_factory":{"factories":2},"heterogeneous_optimization":{
            "factories":[1,3],"levels":[1,2],"distances":[3,5],"data_distances":[3,7],"objective":"qubits","model":{"error_rate":0.0,"injection_error":0.0}}}}})
}
fn spec(v: &Value) -> JobSpec {
    JobSpec::from_json(&v.to_string()).unwrap()
}
fn ctx(s: &JobSpec) -> Ctx {
    Ctx::new().with_memory_limit(plan(s, u64::MAX).unwrap().memory.required_bytes)
}
fn run(s: &JobSpec) -> CalcResult {
    let ctx = ctx(s);
    let r = execute(&ctx, s).unwrap();
    assert_ne!(r.status, Status::Fail, "{:?}", r.error);
    assert_eq!(ctx.memory().used(), 0);
    assert_eq!(r.run.memory_limit_bytes, ctx.memory().limit());
    r
}
fn check(s: &JobSpec, r: &CalcResult) {
    let canonical = canonical_spec(s).unwrap();
    let c = canonical
        .task
        .encoding
        .unwrap()
        .heterogeneous_optimization
        .unwrap();
    for row in &r.resource.as_ref().unwrap().encodings {
        let request = opt::Request {
            logical_qubits: row.logical_qubits,
            toffolis: row.toffolis,
            code: SurfaceCode {
                threshold: c.model.threshold.unwrap(),
                prefactor: c.model.prefactor.unwrap(),
            },
            device: Device {
                error_rate: c.model.error_rate.unwrap(),
                cycle_seconds: c.model.cycle_seconds.unwrap(),
            },
            model: Settings {
                injection_error: c.model.injection_error.unwrap(),
                target_failure: c.model.target_failure.unwrap(),
                max_levels: c.levels[1],
                max_distance: c.distances[1].max(c.data_distances[1]),
                toffoli_steps: c.model.toffoli_steps.unwrap(),
            },
            search: opt::Search {
                factories: c.factories,
                levels: c.levels,
                distances: c.distances,
                data_distances: c.data_distances,
                max_candidates: c.max_candidates,
                objective: match c.objective {
                    qemicore_common::schema::heterogeneous_optimization::Objective::Qubits => {
                        opt::Objective::Qubits
                    }
                    qemicore_common::schema::heterogeneous_optimization::Objective::ExpectedSeconds => {
                        opt::Objective::ExpectedSeconds
                    }
                },
                max_qubits: c.max_qubits,
                max_expected_seconds: c.max_expected_seconds,
            },
        };
        assert!(
            record::replay(
                &Ctx::new(),
                request,
                row.heterogeneous_optimization.as_ref().unwrap()
            )
            .unwrap()
        );
    }
}
fn unchanged(s: &JobSpec, actual: &CalcResult) {
    let mut baseline = s.clone();
    baseline
        .task
        .encoding
        .as_mut()
        .unwrap()
        .heterogeneous_optimization = None;
    let baseline = run(&baseline);
    assert_eq!(actual.energy, baseline.energy);
    assert_eq!(actual.unc, baseline.unc);
    assert_eq!(actual.correlation, baseline.correlation);
    let mut r = actual.resource.clone().unwrap();
    for row in &mut r.encodings {
        row.heterogeneous_optimization = None;
    }
    assert_eq!(Some(r), baseline.resource);
    let mut a = actual.factorization.clone();
    let mut b = baseline.factorization.clone();
    for item in [&mut a, &mut b] {
        if let Some(source) = item.as_mut().and_then(|f| f.interaction.as_mut()) {
            if let Some(family) = &mut source.family {
                for candidate in &mut family.candidates {
                    candidate.payload_hash.clear();
                }
            }
            if let Some(frame) = &mut source.resource {
                frame.request_hash.clear();
                frame.report_hash.clear();
            }
            if let Some(props) = &mut source.properties {
                props.request_hash.clear();
                props.report_hash.clear();
            }
        }
    }
    assert_eq!(a, b);
}

#[test]
fn canonical_identity_strict_controls_and_json_toml_round_trips() {
    let document = qemicore_workflow::capabilities::capabilities_document().unwrap();
    let capabilities = &document["resource_encoding"]["heterogeneous_optimization"];
    assert_eq!(
        capabilities["request"],
        "task.encoding.heterogeneous_optimization"
    );
    assert_eq!(capabilities["scope"], opt::CONVENTION);
    assert_eq!(capabilities["max_candidates"], opt::MAX_CANDIDATES);
    assert_eq!(capabilities["external_runtime"], false);
    let v = value();
    let s = spec(&v);
    let c = canonical_spec(&s).unwrap();
    assert_eq!(c, canonical_spec(&c).unwrap());
    assert_eq!(
        c,
        canonical_spec(&JobSpec::from_toml(&c.to_toml().unwrap()).unwrap()).unwrap()
    );
    let key = CacheKey::of(&s).unwrap();
    for (field, value) in [
        ("injection_error", json!(0.01)),
        ("target_failure", json!(0.02)),
        ("toffoli_steps", json!(2)),
        ("error_rate", json!(0.002)),
        ("cycle_seconds", json!(0.000_002)),
        ("threshold", json!(0.02)),
        ("prefactor", json!(0.2)),
    ] {
        let mut b = v.clone();
        b["task"]["encoding"]["heterogeneous_optimization"]["model"] = json!({field:value});
        let changed = canonical_spec(&spec(&b)).unwrap();
        let model = changed
            .task
            .encoding
            .as_ref()
            .unwrap()
            .heterogeneous_optimization
            .unwrap()
            .model;
        assert_eq!(serde_json::to_value(model).unwrap()[field], value);
        assert_ne!(CacheKey::of(&changed).unwrap(), key);
    }
    for (field, val) in [
        ("factories", json!([2, 3])),
        ("levels", json!([2, 2])),
        ("distances", json!([5, 5])),
        ("data_distances", json!([5, 7])),
        ("max_candidates", json!(4095)),
        ("objective", json!("expected_seconds")),
        ("max_qubits", json!(0)),
        ("max_expected_seconds", json!(0.0)),
        (
            "model",
            json!({"injection_error":0.01,"target_failure":0.02,"toffoli_steps":2,"error_rate":0.002,
            "cycle_seconds":0.000_002,"threshold":0.02,"prefactor":0.2}),
        ),
    ] {
        let mut b = v.clone();
        b["task"]["encoding"]["heterogeneous_optimization"][field] = val;
        assert_ne!(CacheKey::of(&spec(&b)).unwrap(), key);
    }
    for (field, val) in [
        ("factories", json!([0, 4])),
        ("levels", json!([3, 2])),
        ("distances", json!([4, 5])),
        ("levels", json!([1, 9])),
        ("data_distances", json!([4, 7])),
        ("data_distances", json!([3, 257])),
        ("max_candidates", json!(0)),
        ("max_candidates", json!(1)),
        ("objective", json!("deadline")),
        ("unknown", json!(true)),
        ("max_expected_seconds", json!(-1.0)),
        ("model", json!({"error_rate":-0.1})),
        ("model", json!({"unknown":1})),
    ] {
        let mut b = v.clone();
        b["task"]["encoding"]["heterogeneous_optimization"][field] = val;
        assert!(
            JobSpec::from_json(&b.to_string())
                .and_then(|s| canonical_spec(&s))
                .is_err(),
            "{field}"
        );
    }
    let mut b = v.clone();
    b["task"]["prop"] = json!("energy");
    assert!(canonical_spec(&spec(&b)).is_err());
    b = v;
    b["engine"]
        .as_object_mut()
        .unwrap()
        .remove("cholesky_threshold");
    assert!(canonical_spec(&spec(&b)).is_err());
}

#[test]
fn ordinary_full_active_and_all_fock_paths_preserve_legacy_science() {
    for fock in ["dense", "direct", "df"] {
        for active in [false, true] {
            let mut v = value();
            v["engine"]["fock"] = json!(fock);
            if active {
                v["mol"]["geom"] = json!("O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587");
                v["task"]["active_space"] =
                    json!({"selection":"window","electrons":2,"orbitals":2});
            }
            let s = spec(&v);
            let r = run(&s);
            check(&s, &r);
            unchanged(&s, &r);
            assert_eq!(r.run.id, plan(&s, u64::MAX).unwrap().run_id);
            let back = CalcResult::from_json(&r.to_json().unwrap()).unwrap();
            assert_eq!(back.resource, r.resource);
            let report = qemicore_common::report::markdown::render(&r).unwrap();
            assert!(
                report.contains("heterogeneous optimized factory scenario")
                    && report.contains("not a deadline")
            );
        }
    }
}

fn allocations() -> Value {
    let mut v = value();
    let prep = json!({"min_root_bits":6,"max_root_bits":6,"min_conditional_bits":6,"max_conditional_bits":6});
    v["task"]["encoding"]["joint_allocation"] = json!(true);
    v["task"]["encoding"]["sf_allocation"] =
        json!({"algorithm_target_ha":100.0,"min_bits":6,"max_bits":7,"uniform_preparation":prep});
    v["task"]["encoding"]["df_allocation"] = json!({"algorithm_target_ha":100.0,"thresholds_ha":[0.0,0.1],"min_bits":6,"max_bits":7,
        "min_rotation_bits":6,"max_rotation_bits":6,"uniform_preparation":prep});
    v["task"]["encoding"]["thc"] = json!({"rank":2,"max_iterations":0});
    v["task"]["encoding"]["thc_allocation"] = json!({"algorithm_target_ha":100.0,"coefficient_bits":[6,7],"rotation_bits":[6,6],"preparation_bits":[6,6]});
    v
}

#[test]
fn selected_joint_allocations_and_independent_thc_families_use_final_workloads() {
    for family in [false, true] {
        let mut v = allocations();
        if family {
            v["task"]["encoding"]["thc_allocation"]["rank_window"] = json!([2, 3]);
        }
        let s = spec(&v);
        let r = run(&s);
        check(&s, &r);
        unchanged(&s, &r);
        assert_eq!(r.resource.as_ref().unwrap().encodings.len(), 3);
        assert!(
            r.resource
                .as_ref()
                .unwrap()
                .joint_allocation
                .as_ref()
                .unwrap()
                .selected
                .is_some()
        );
    }
}

fn retained(kind: &str) -> JobSpec {
    let mut v = value();
    v["engine"].as_object_mut().unwrap().remove("fock");
    v["engine"]
        .as_object_mut()
        .unwrap()
        .remove("cholesky_threshold");
    v["engine"]["interaction"] = match kind {
        "spectral" => {
            json!({"kind":"spectral","cholesky_threshold":0.01,"spectral_threshold":0.02})
        }
        "thc" => json!({"kind":"thc","rank":3,"cholesky_threshold":0.01,"max_iterations":0}),
        _ => {
            json!({"kind":"automatic","family":{"cholesky_threshold":1e-12,"replacement_target_ha":100.0,
            "objective":"logical_toffolis","candidates":[{"kind":"thc","rank":2},{"kind":"thc","rank":3}],"thc":{"max_iterations":0}}})
        }
    };
    spec(&v)
}

#[test]
fn retained_and_automatic_providers_preserve_reference_identity_without_refitting() {
    for kind in ["spectral", "thc", "automatic"] {
        let s = retained(kind);
        let r = run(&s);
        check(&s, &r);
        unchanged(&s, &r);
        binding(&r);
        for row in &r.resource.as_ref().unwrap().encodings {
            if row.encoding == "tensor-hypercontraction" {
                assert!(row.thc_fit.is_none());
            }
        }
    }
}

fn binding(result: &CalcResult) {
    let source = result
        .factorization
        .as_ref()
        .unwrap()
        .interaction
        .as_ref()
        .unwrap();
    let frame = source.resource.as_ref().unwrap();
    let payload = (
        &source.basis_hash,
        &source.retained_hash,
        &source.request,
        &frame.convention,
        &frame.request_hash,
        &frame.frame,
        frame.source_orbitals,
        frame.orbitals,
        &frame.coefficients_hash,
        &frame.factors_hash,
        result.resource.as_ref().unwrap(),
    );
    let bytes = if let Some(active) = &frame.active {
        serde_json::to_vec(&(payload, active)).unwrap()
    } else {
        serde_json::to_vec(&payload).unwrap()
    };
    let mut hash = blake3::Hasher::new();
    hash.update(b"qemicore-retained-report-json/1\0");
    hash.update(frame.convention.as_bytes());
    hash.update(b"\0");
    hash.update(&bytes);
    assert_eq!(hash.finalize().to_hex().as_str(), frame.report_hash);
}

#[test]
fn retained_active_counts_and_final_report_bindings_include_the_physical_history() {
    for kind in ["spectral", "thc"] {
        let mut v = serde_json::to_value(retained(kind)).unwrap();
        v["mol"]["geom"] = json!("O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587");
        v["task"]["active_space"] = json!({"selection":"window","electrons":2,"orbitals":2});
        if kind == "thc" {
            v["engine"]["interaction"]["rank"] = json!(28);
        }
        let s = spec(&v);
        let r = run(&s);
        check(&s, &r);
        unchanged(&s, &r);
        binding(&r);
        assert_eq!(r.resource.as_ref().unwrap().orbitals, 2);
    }
}

#[test]
fn objectives_caps_and_unavailable_families_are_explicit() {
    for case in 0..4 {
        let mut v = value();
        let c = &mut v["task"]["encoding"]["heterogeneous_optimization"];
        c["objective"] = json!("expected_seconds");
        match case {
            0 => c["model"] = json!({"error_rate":0.0,"injection_error":0.0}),
            1 => c["max_qubits"] = json!(0),
            2 => c["max_expected_seconds"] = json!(0.0),
            _ => c["model"] = json!({"error_rate":0.01}),
        }
        let s = spec(&v);
        let r = run(&s);
        check(&s, &r);
        for row in &r.resource.as_ref().unwrap().encodings {
            assert_eq!(
                row.heterogeneous_optimization
                    .as_ref()
                    .unwrap()
                    .selected
                    .is_some(),
                case == 0
            );
        }
        if case != 0 {
            assert!(
                qemicore_common::report::markdown::render(&r)
                    .unwrap()
                    .contains("No feasible heterogeneous factory candidate")
            );
        }
    }
}

struct Cancel {
    ctx: Ctx,
    stage: &'static str,
}
impl ProgressSink for Cancel {
    fn emit(&self, p: &Progress) {
        if p.stage.ends_with(self.stage) {
            self.ctx.cancel_token().cancel();
        }
    }
}

#[test]
fn exact_short_occupied_admission_and_live_publication_cancellation() {
    let s = spec(&value());
    let bytes = plan(&s, u64::MAX).unwrap().memory.required_bytes;
    let ctx = Ctx::new().with_memory_limit(bytes);
    assert!(execute(&ctx, &s).is_ok());
    assert_eq!(ctx.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert_eq!(execute(&short, &s).unwrap_err().code(), "MEM_EXCEEDED");
    let held = ctx.reserve_memory(1).unwrap();
    assert_eq!(execute(&ctx, &s).unwrap_err().code(), "MEM_EXCEEDED");
    drop(held);
    for stage in [
        "heterogeneous-optimization-candidate",
        "heterogeneous-record-copy",
        "factory-optimization-workflow-publish",
    ] {
        let base = Ctx::new().with_memory_limit(bytes);
        let ctx = base
            .clone()
            .with_progress(Arc::new(Cancel { ctx: base, stage }));
        assert_eq!(execute(&ctx, &s).unwrap_err().code(), "CANCELLED");
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn cached_jobs_recompute_all_fields_and_preserve_audited_mismatch_evidence() {
    let root = std::env::temp_dir().join(format!(
        "qemicore-heterogeneous-optimization-cache-{}",
        std::process::id()
    ));
    std::fs::create_dir(&root).unwrap();
    let path = root.join("cache.qdb");
    let mut store = SqliteStore::open(&path).unwrap();
    let s = spec(&value());
    let ctx = ctx(&s);
    let key = CacheKey::of(&s).unwrap();
    let first = execute_cached(&ctx, &s, Some(&mut store)).unwrap();
    let hit = execute_cached(&ctx, &s, Some(&mut store)).unwrap();
    assert!(hit.run.cached);
    assert_eq!(hit.resource, first.resource);
    for case in 0..7 {
        let mut bad = first.clone();
        let r = bad.resource.as_mut().unwrap();
        match case {
            0 => r.encodings[0].heterogeneous_optimization = None,
            1 => {
                r.encodings[0]
                    .heterogeneous_optimization
                    .as_mut()
                    .unwrap()
                    .selected = Some(usize::MAX);
            }
            2 => {
                r.encodings[0]
                    .heterogeneous_optimization
                    .as_mut()
                    .unwrap()
                    .candidates[0]
                    .data_distance += 2;
            }
            3 => {
                r.encodings[0]
                    .heterogeneous_optimization
                    .as_mut()
                    .unwrap()
                    .controls
                    .toffolis += 1;
            }
            4 => r.encodings[0].toffolis += 1,
            5 => r.encodings[0]
                .heterogeneous_optimization
                .as_mut()
                .unwrap()
                .frontier
                .clear(),
            _ => r.encodings.clear(),
        }
        store.record(&key, &bad, None).unwrap();
        let fresh = execute_cached(&ctx, &s, Some(&mut store)).unwrap();
        assert!(!fresh.run.cached, "{case}");
        assert_eq!(fresh.resource, first.resource);
    }
    let mut bad = first.clone();
    bad.resource.as_mut().unwrap().encodings[0]
        .heterogeneous_optimization
        .as_mut()
        .unwrap()
        .method
        .push('x');
    store.record(&key, &bad, None).unwrap();
    let audited = execute_cached_verified(&ctx, &s, &mut store, Verification::default()).unwrap();
    assert_eq!(
        serde_json::to_value(audited.cache_audit).unwrap()["outcome"],
        "mismatch"
    );
    assert_eq!(store.lookup(&key).unwrap().unwrap().resource, bad.resource);
    drop(store);
    std::fs::remove_file(path).unwrap();
    std::fs::remove_dir(root).unwrap();
}

#[test]
fn complete_physical_histories_repeat_at_all_worker_counts() {
    let s = spec(&value());
    let first = run(&s);
    for workers in [1, 2, 8] {
        std::thread::scope(|scope| {
            let jobs: Vec<_> = (0..workers).map(|_| scope.spawn(|| run(&s))).collect();
            for job in jobs {
                assert_eq!(
                    serde_json::to_vec(&job.join().unwrap().resource).unwrap(),
                    serde_json::to_vec(&first.resource).unwrap()
                );
            }
        });
    }
    println!(
        "HETEROGENEOUS_WORKFLOW_WITNESS {}",
        qemicore_common::hash::content_hash(&first.resource, "heterogeneous-workflow/1").unwrap()
    );
}

struct Probe(std::cell::Cell<Option<u64>>);
impl ResultStore for Probe {
    fn lookup(&self, _: &CacheKey) -> qemicore_common::Result<Option<CalcResult>> {
        panic!("unbounded read")
    }
    fn lookup_bounded(
        &self,
        _: &CacheKey,
        bytes: u64,
    ) -> qemicore_common::Result<Option<CalcResult>> {
        self.0.set(Some(bytes));
        Ok(None)
    }
    fn record(
        &mut self,
        _: &CacheKey,
        r: &CalcResult,
        _: Option<&std::path::Path>,
    ) -> qemicore_common::Result<()> {
        assert!((r.to_json().unwrap().len() as u64) < self.0.get().unwrap());
        Ok(())
    }
    fn backend(&self) -> &'static str {
        "factory-probe"
    }
}

#[test]
fn cache_lookup_is_bounded_after_admission_for_ordinary_retained_and_allocated_jobs() {
    for s in vec![
        spec(&value()),
        spec(&allocations()),
        retained("spectral"),
        retained("thc"),
        retained("automatic"),
    ]
    .into_boxed_slice()
    {
        let bytes = plan(&s, u64::MAX).unwrap().memory.required_bytes;
        let mut probe = Probe(std::cell::Cell::new(None));
        let short = Ctx::new().with_memory_limit(bytes - 1);
        assert_eq!(
            execute_cached(&short, &s, Some(&mut probe))
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(probe.0.get(), None);
        let ctx = Ctx::new().with_memory_limit(bytes);
        let r = execute_cached(&ctx, &s, Some(&mut probe)).unwrap();
        check(&s, &r);
        assert!(probe.0.get().unwrap() > 0 && probe.0.get().unwrap() <= 64 << 20);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn numeric_failure_never_publishes_a_partial_optimization() {
    let mut v = value();
    v["task"]["encoding"]["heterogeneous_optimization"]["model"] =
        json!({"cycle_seconds":f64::MAX});
    let s = spec(&v);
    let ctx = ctx(&s);
    assert_eq!(execute(&ctx, &s).unwrap_err().code(), "NUMERIC");
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn retained_and_automatic_cache_replay_binds_final_optimized_reports() {
    let root = std::env::temp_dir().join(format!(
        "qemicore-optimized-retained-cache-{}",
        std::process::id()
    ));
    std::fs::create_dir(&root).unwrap();
    let path = root.join("cache.qdb");
    let mut store = SqliteStore::open(&path).unwrap();
    for kind in ["spectral", "thc", "automatic"] {
        let s = retained(kind);
        let ctx = ctx(&s);
        let key = CacheKey::of(&s).unwrap();
        let first = execute_cached(&ctx, &s, Some(&mut store)).unwrap();
        binding(&first);
        let hit = execute_cached(&ctx, &s, Some(&mut store)).unwrap();
        assert!(hit.run.cached);
        assert_eq!(first.resource, hit.resource);
        let audited =
            execute_cached_verified(&ctx, &s, &mut store, Verification::default()).unwrap();
        assert_eq!(
            serde_json::to_value(audited.cache_audit).unwrap()["outcome"],
            "matched"
        );
        let mut bad = first.clone();
        bad.factorization
            .as_mut()
            .unwrap()
            .interaction
            .as_mut()
            .unwrap()
            .resource
            .as_mut()
            .unwrap()
            .report_hash
            .push('x');
        store.record(&key, &bad, None).unwrap();
        let fresh = execute_cached(&ctx, &s, Some(&mut store)).unwrap();
        assert!(!fresh.run.cached);
        binding(&fresh);
        assert_eq!(fresh.resource, first.resource);
        assert_eq!(ctx.memory().used(), 0);
    }
    drop(store);
    std::fs::remove_file(path).unwrap();
    std::fs::remove_dir(root).unwrap();
}

#[test]
fn common_and_heterogeneous_scenarios_coexist_without_changing_either_decision() {
    for mut v in [
        value(),
        allocations(),
        serde_json::to_value(retained("spectral")).unwrap(),
    ] {
        v["task"]["encoding"]["factory_optimization"] = json!({
            "factories":[1,3],"levels":[1,2],"distances":[3,5],"objective":"qubits",
            "model":{"error_rate":0.0,"injection_error":0.0}});
        let s = spec(&v);
        let r = run(&s);
        check(&s, &r);
        unchanged(&s, &r); // Removes only heterogeneous controls/history.
        let mut only = s.clone();
        only.task.encoding.as_mut().unwrap().factory_optimization = None;
        let only = run(&only);
        for (both, one) in r
            .resource
            .as_ref()
            .unwrap()
            .encodings
            .iter()
            .zip(&only.resource.unwrap().encodings)
        {
            assert!(both.factory_optimization.is_some());
            assert_eq!(
                both.heterogeneous_optimization,
                one.heterogeneous_optimization
            );
        }
        let mut probe = Probe(std::cell::Cell::new(None));
        execute_cached(&ctx(&s), &s, Some(&mut probe)).unwrap();
        assert!(probe.0.get().unwrap() <= 64 << 20);
    }
}

#[test]
fn complete_payload_limits_and_model_distance_ceiling_are_explicit() {
    let mut v = value();
    let c = &mut v["task"]["encoding"]["heterogeneous_optimization"];
    c["factories"] = json!([1, 1]);
    c["levels"] = json!([1, 8]);
    c["distances"] = json!([3, 129]);
    c["data_distances"] = json!([3, 17]);
    let s = spec(&v);
    // The native 4096-row family is admitted, but complete job/report/cache
    // storage has its own explicit 64 MiB envelope; it cannot truncate rows.
    assert!(canonical_spec(&s).is_ok());
    assert_eq!(plan(&s, u64::MAX).unwrap_err().code(), "INVALID_INPUT");
    let mut v = value();
    v["task"]["encoding"]["heterogeneous_optimization"]["distances"] = json!([3, 3]);
    v["task"]["encoding"]["heterogeneous_optimization"]["data_distances"] = json!([9, 11]);
    let s = spec(&v);
    let r = run(&s);
    check(&s, &r);
    for row in &r.resource.unwrap().encodings {
        assert_eq!(
            row.heterogeneous_optimization
                .as_ref()
                .unwrap()
                .controls
                .max_distance,
            11
        );
    }
}

#[test]
fn nested_cache_corruption_including_failed_costs_and_signed_zero_is_not_reused() {
    let root = std::env::temp_dir().join(format!(
        "qemicore-heterogeneous-nested-cache-{}",
        std::process::id()
    ));
    std::fs::create_dir(&root).unwrap();
    let path = root.join("cache.qdb");
    let mut store = SqliteStore::open(&path).unwrap();
    for failed in [false, true] {
        let mut v = value();
        if failed {
            v["task"]["encoding"]["heterogeneous_optimization"]["model"] =
                json!({"error_rate":0.001,"target_failure":1e-300});
        }
        let s = spec(&v);
        let ctx = ctx(&s);
        let key = CacheKey::of(&s).unwrap();
        let first = execute_cached(&ctx, &s, Some(&mut store)).unwrap();
        for case in 0..5 {
            let mut value = serde_json::to_value(&first).unwrap();
            let history = &mut value["resource"]["encodings"][0]["heterogeneous_optimization"];
            let row = &mut history["candidates"][0];
            match case {
                0 => row["lanes"][0]["states"] = json!(3),
                1 => {
                    row["outcome"]["resources"]["lanes"][0]["profiles"][0]["protocol"]["acceptance"] =
                        json!(0.5);
                }
                2 => row["outcome"]["resources"]["data_and_ready_qubits"] = json!(0),
                3 => {
                    row["outcome"]["resources"]["lanes"][0]["mean_cycles_per_barrier"] = json!(0.0);
                }
                _ => {
                    if failed {
                        row["outcome"]["status"] = json!("feasible");
                    } else {
                        row["outcome"]["resources"]["magic_state_failure_estimate"] = json!(-0.0);
                    }
                }
            }
            let bad = CalcResult::from_json(&value.to_string()).unwrap();
            store.record(&key, &bad, None).unwrap();
            let fresh = execute_cached(&ctx, &s, Some(&mut store)).unwrap();
            assert!(!fresh.run.cached, "failed={failed} case={case}");
            assert_eq!(fresh.resource, first.resource);
            assert_eq!(ctx.memory().used(), 0);
        }
    }
    drop(store);
    std::fs::remove_file(path).unwrap();
    std::fs::remove_dir(root).unwrap();
}

#[test]
fn unrequested_heterogeneous_histories_cannot_poison_legacy_cache_hits() {
    let root = std::env::temp_dir().join(format!(
        "qemicore-heterogeneous-unrequested-cache-{}",
        std::process::id()
    ));
    std::fs::create_dir(&root).unwrap();
    let path = root.join("cache.qdb");
    let mut store = SqliteStore::open(&path).unwrap();
    let mut s = spec(&value());
    let optimized = run(&s);
    s.task.encoding.as_mut().unwrap().heterogeneous_optimization = None;
    let ctx = ctx(&s);
    let key = CacheKey::of(&s).unwrap();
    let first = execute_cached(&ctx, &s, Some(&mut store)).unwrap();
    let mut bad = first.clone();
    bad.resource.as_mut().unwrap().encodings[0].heterogeneous_optimization =
        optimized.resource.as_ref().unwrap().encodings[0]
            .heterogeneous_optimization
            .clone();
    store.record(&key, &bad, None).unwrap();
    let fresh = execute_cached(&ctx, &s, Some(&mut store)).unwrap();
    assert!(!fresh.run.cached);
    assert_eq!(fresh.resource, first.resource);
    drop(store);
    std::fs::remove_file(path).unwrap();
    std::fs::remove_dir(root).unwrap();
}

#[test]
fn open_shell_reference_gates_and_retained_frames_preserve_existing_scope() {
    for provider in ["ordinary", "spectral", "thc"] {
        for method in ["UHF", "ROHF"] {
            let mut v = if provider == "ordinary" {
                value()
            } else {
                serde_json::to_value(retained(provider)).unwrap()
            };
            v["mol"] = json!({"geom":"H 0 0 0\nH 0 0 0.85\nH 0 0 1.8","mult":2});
            v["method"]["method"] = json!(method);
            v["engine"]["convergence"] = json!(1e-10);
            v["engine"]["max_iterations"] = json!(256);
            if provider == "thc" {
                v["engine"]["interaction"]["rank"] = json!(6);
            }
            let s = spec(&v);
            if provider == "ordinary" {
                // The ordinary spatial-orbital resource path intentionally
                // refuses unrestricted circuits; a physical scenario must not
                // turn that refusal into an invented closed-shell workload.
                let actual = execute(&ctx(&s), &s).unwrap();
                let mut baseline = s.clone();
                baseline
                    .task
                    .encoding
                    .as_mut()
                    .unwrap()
                    .heterogeneous_optimization = None;
                let baseline = execute(&ctx(&baseline), &baseline).unwrap();
                assert_eq!(actual.status, Status::Fail);
                assert_eq!(
                    serde_json::to_value(actual.error).unwrap(),
                    serde_json::to_value(baseline.error).unwrap()
                );
                assert!(actual.resource.is_none());
                continue;
            }
            let r = run(&s);
            check(&s, &r);
            unchanged(&s, &r);
            if provider != "ordinary" {
                binding(&r);
            }
        }
    }
}
