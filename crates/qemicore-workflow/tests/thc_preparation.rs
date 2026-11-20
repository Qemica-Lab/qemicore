//! Opt-in native THC workflow integration. Fine-width gate: <1e-10 Ha.
use qemicore_common::{
    ctx::{Ctx, Progress, ProgressSink},
    schema::{
        job::JobSpec,
        result::{CalcResult, EncodingInfo, Status},
    },
};
use qemicore_workflow::{
    execute,
    store::{
        CacheKey, ResultStore, SqliteStore, Verification, execute_cached, execute_cached_verified,
    },
};
use serde_json::json;
use std::sync::Arc;

fn request(fock: &str, active: bool, bits: u32) -> JobSpec {
    let mut v = json!({"mol":{"geom":if active {"O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587"} else {"H 0 0 0\nH 0 0 0.74"}},"method":{"method":"RHF","basis":"STO-3G"},"engine":{"fock":fock,"cholesky_threshold":0.01,"stability":{"mode":"off"}},"task":{"prop":"resource","encoding":{"thc_preparation_bits":bits,"coefficient_bits":bits,"rotation_bits":bits.max(3),"thc":{"rank":2}}}});
    if active {
        v["task"]["active_space"] = json!({"selection":"window","electrons":2,"orbitals":2});
    }
    JobSpec::from_json(&v.to_string()).unwrap()
}
fn row(r: &CalcResult) -> &EncodingInfo {
    r.resource
        .as_ref()
        .unwrap()
        .encodings
        .iter()
        .find(|e| e.encoding == "tensor-hypercontraction")
        .unwrap()
}
fn run(s: &JobSpec) -> CalcResult {
    let bytes = qemicore_workflow::plan(s, u64::MAX)
        .unwrap()
        .memory
        .required_bytes;
    let ctx = Ctx::new().with_memory_limit(bytes);
    let r = execute(&ctx, s).unwrap();
    assert_ne!(r.status, Status::Fail, "{:?}", r.error);
    assert_eq!(ctx.memory().used(), 0);
    r
}
fn check(r: &CalcResult) {
    let row = row(r);
    let p = row.thc_preparation.as_ref().unwrap();
    let c = row.thc_coefficient_precision.as_ref().unwrap();
    let rotations = row.thc_rotation_precision.as_ref().unwrap();
    let resource = r.resource.as_ref().unwrap();
    let native = qemicore_resource::encoding::thc::preparation::cost(
        qemicore_resource::encoding::TensorHypercontraction {
            rank: row.rank,
            rotation_bits: rotations.rotation_bits,
        },
        &qemicore_resource::encoding::Inputs {
            spin_orbitals: 2 * resource.orbitals,
            lambda: row.lambda,
            precision: resource.precision,
            coefficient_bits: c.coefficient_bits,
        },
        p.register.angle_bits,
    )
    .unwrap();
    assert_eq!(
        (
            row.toffolis,
            row.logical_qubits,
            row.steps,
            row.toffolis_per_step
        ),
        (
            native.toffolis,
            native.logical_qubits,
            native.steps,
            native.toffolis_per_step
        )
    );
    assert_eq!(row.preparation_rotation_bits, Some(p.register.angle_bits));
    physical_counts_match(row);
    assert_eq!(
        p.method,
        qemicore_resource::encoding::thc::preparation::METHOD
    );
    assert_eq!(p.register.entries, c.branches.len());
    assert_eq!(p.coefficient_bound.to_bits(), c.bound.to_bits());
    assert_eq!(
        p.rotation_bound.to_bits(),
        rotations.rotation_bound.to_bits()
    );
    assert_eq!(
        p.combined_bound.to_bits(),
        (rotations.combined_bound + p.preparation_bound).to_bits()
    );
    assert_eq!(
        p.failure_identity.to_bits(),
        (p.register.failure_probability * row.lambda).to_bits()
    );
    for (b, c) in p.branches.iter().zip(&c.branches) {
        assert_eq!(b.label, c.label);
        assert_eq!(b.finite_weight.to_bits(), c.encoded.to_bits());
        assert_eq!(
            b.success_weight.to_bits(),
            ((1.0 - p.register.failure_probability) * c.encoded).to_bits()
        );
    }
    let terms = &row.budget.as_ref().unwrap().terms;
    for (source, bound) in [
        ("THC coefficient precision:", p.coefficient_bound),
        ("THC orbital rotation precision:", p.rotation_bound),
        ("THC uniform preparation precision:", p.preparation_bound),
    ] {
        let selected: Vec<_> = terms
            .iter()
            .filter(|t| t.source.as_ref().is_some_and(|s| s.starts_with(source)))
            .collect();
        assert_eq!(selected.len(), 1);
        assert_eq!(
            selected[0].kind,
            qemicore_common::schema::error_term::TermKind::Numeric
        );
        assert_eq!(selected[0].magnitude().to_bits(), bound.to_bits());
    }
    let restored = CalcResult::from_json(&serde_json::to_string(r).unwrap()).unwrap();
    assert_eq!(restored.resource, r.resource);
    assert!(
        qemicore_common::report::markdown::render(r)
            .unwrap()
            .contains("tensor-hypercontraction flagged preparation")
    );
}
fn physical_counts_match(row: &EncodingInfo) {
    use qemicore_resource::QecScheme;
    let physical = qemicore_resource::SurfaceCode::default().physical(
        qemicore_resource::Device::default(),
        row.logical_qubits,
        row.toffolis as f64,
        0.01,
    );
    assert_eq!(row.code_distance, physical.distance);
    assert_eq!(row.physical_qubits, physical.data_qubits);
    assert_eq!(row.seconds.to_bits(), physical.seconds.to_bits());
    let factory = qemicore_resource::factory::estimate(
        &Ctx::new(),
        qemicore_resource::SurfaceCode::default(),
        qemicore_resource::Device::default(),
        row.logical_qubits,
        row.toffolis,
        qemicore_resource::factory::Settings::default(),
    )
    .unwrap();
    assert_eq!(row.factory.as_ref(), Some(&factory));
}

fn same_coefficients(a: &EncodingInfo, b: &EncodingInfo) {
    let mut x = a.thc_coefficient_precision.clone().unwrap();
    let mut y = b.thc_coefficient_precision.clone().unwrap();
    // Bindings include the final cost row, which intentionally differs here.
    x.witness_hash.clear();
    y.witness_hash.clear();
    assert_eq!(x, y);
}

#[test]
fn omitted_identity_and_ordinary_backends_preserve_chemistry_and_other_rows() {
    for fock in ["dense", "direct", "df"] {
        for active in [false, true] {
            let s = request(fock, active, 4);
            let prepared = run(&s);
            check(&prepared);
            let mut baseline = s.clone();
            baseline
                .task
                .encoding
                .as_mut()
                .unwrap()
                .thc_preparation_bits = None;
            let key = CacheKey::of(&baseline).unwrap();
            assert_ne!(key, CacheKey::of(&s).unwrap());
            baseline
                .task
                .encoding
                .as_mut()
                .unwrap()
                .thc_rotation_precision = Some(false);
            assert_eq!(key, CacheKey::of(&baseline).unwrap());
            let old = run(&baseline);
            assert!(row(&old).thc_preparation.is_none());
            assert_eq!(old.energy, prepared.energy);
            assert_eq!(old.unc, prepared.unc);
            assert_eq!(
                old.resource.as_ref().unwrap().budget,
                prepared.resource.as_ref().unwrap().budget
            );
            assert_eq!(
                &old.resource.as_ref().unwrap().encodings[..2],
                &prepared.resource.as_ref().unwrap().encodings[..2]
            );
            same_coefficients(row(&old), row(&prepared));
            assert_eq!(row(&old).energy_offset, row(&prepared).energy_offset);
            assert_eq!(row(&old).lambda.to_bits(), row(&prepared).lambda.to_bits());
            assert_eq!(row(&old).steps, row(&prepared).steps);
        }
    }
}

#[test]
fn fine_width_integral_fit_and_rank_search_keep_actual_factors() {
    let mut s = request("direct", false, 64);
    let thc = s.task.encoding.as_mut().unwrap().thc.as_mut().unwrap();
    thc.objective = Some(qemicore_common::schema::job::ThcObjective::Integrals);
    thc.replacement_target_ha = Some(qemicore_common::units::Energy::hartree(100.0));
    let r = run(&s);
    check(&r);
    assert!(row(&r).thc_fit.as_ref().unwrap().rank_search.is_some());
    assert!(row(&r).thc_preparation.as_ref().unwrap().combined_bound < 1e-10);
}

#[test]
fn retained_full_active_open_shell_and_automatic_providers_keep_rotations() {
    for (method, active) in [
        ("RHF", false),
        ("RHF", true),
        ("UHF", false),
        ("ROHF", false),
    ] {
        let mut v = serde_json::to_value(request("direct", active, 4)).unwrap();
        v["engine"].as_object_mut().unwrap().remove("fock");
        v["engine"]
            .as_object_mut()
            .unwrap()
            .remove("cholesky_threshold");
        v["task"]["encoding"].as_object_mut().unwrap().remove("thc");
        v["engine"]["interaction"] = json!({"kind":"thc","rank":if active {7}else{3},"cholesky_threshold":0.01,"max_iterations":0});
        v["method"]["method"] = json!(method);
        if method != "RHF" {
            v["mol"]["charge"] = json!(1);
            v["mol"]["mult"] = json!(2);
        }
        let mut s = JobSpec::from_json(&v.to_string()).unwrap();
        let r = run(&s);
        check(&r);
        assert!(row(&r).thc_fit.is_none());
        s.task.encoding.as_mut().unwrap().thc_preparation_bits = None;
        let coefficient = run(&s);
        assert_eq!(coefficient.energy, r.energy);
        assert_eq!(coefficient.unc, r.unc);
        same_coefficients(row(&coefficient), row(&r));
        assert_eq!(row(&coefficient).energy_offset, row(&r).energy_offset);
        assert_eq!(row(&coefficient).steps, row(&r).steps);
        assert_eq!(
            &coefficient.resource.as_ref().unwrap().encodings[..2],
            &r.resource.as_ref().unwrap().encodings[..2]
        );
    }
    let mut v = serde_json::to_value(request("direct", false, 64)).unwrap();
    v["engine"].as_object_mut().unwrap().remove("fock");
    v["engine"]
        .as_object_mut()
        .unwrap()
        .remove("cholesky_threshold");
    v["task"]["encoding"].as_object_mut().unwrap().remove("thc");
    v["engine"]["interaction"] = json!({"kind":"automatic","family":{"cholesky_threshold":1e-12,"replacement_target_ha":100.0,"objective":"logical_toffolis","candidates":[{"kind":"thc","rank":2},{"kind":"thc","rank":3}],"thc":{"objective":"factors","max_iterations":0}}});
    cache_audit(&JobSpec::from_json(&v.to_string()).unwrap());
}

fn cache_audit(s: &JobSpec) {
    let bytes = qemicore_workflow::plan(s, u64::MAX)
        .unwrap()
        .memory
        .required_bytes;
    let ctx = Ctx::new().with_memory_limit(bytes);
    let mut store = SqliteStore::in_memory().unwrap();
    let fresh = execute_cached(&ctx, s, Some(&mut store)).unwrap();
    check(&fresh);
    let hit = execute_cached(&ctx, s, Some(&mut store)).unwrap();
    assert!(hit.run.cached);
    assert_eq!(hit.resource, fresh.resource);
    let audit = execute_cached_verified(&ctx, s, &mut store, Verification::default()).unwrap();
    assert_eq!(
        audit.cache_audit.unwrap().outcome,
        qemicore_common::schema::cache::AuditOutcome::Matched
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn cache_audit_and_corrupt_missing_stray_witnesses_are_checked() {
    let s = request("direct", false, 4);
    cache_audit(&s);
    let fresh = run(&s);
    let key = CacheKey::of(&s).unwrap();
    let mut store = SqliteStore::in_memory().unwrap();
    for variant in 0..10 {
        let mut v = serde_json::to_value(&fresh).unwrap();
        let p = &mut v["resource"]["encodings"][2]["thc_preparation"];
        match variant {
            0 => *p = serde_json::Value::Null,
            1 => p["register"]["angle_bits"] = json!(64),
            2 => p["witness_hash"] = json!("stale"),
            3 => p["register"]["numerator"] = json!("01"),
            4 => p["register"]["bad_amplitudes"][1] = json!(-0.0),
            5 => p["branches"][0]["success_weight"] = json!(2.0),
            6 => p["combined_bound"] = json!(2.0),
            7 => p["branches"] = json!([]),
            8 => v["resource"]["encodings"][2]["budget"]["omitted"] = json!([]),
            _ => {
                let p = p.clone();
                v["resource"]["encodings"][0]["thc_preparation"] = p;
            }
        }
        store
            .record(&key, &CalcResult::from_json(&v.to_string()).unwrap(), None)
            .unwrap();
        let ctx = Ctx::new();
        let r = execute_cached(&ctx, &s, Some(&mut store)).unwrap();
        assert!(!r.run.cached, "variant {variant}");
        assert_eq!(r.resource, fresh.resource);
        assert_eq!(ctx.memory().used(), 0);
    }
    let mut diagnostic = s.clone();
    diagnostic.task.spectral =
        Some(serde_json::from_value(json!({"roots":2,"max_subspace":4})).unwrap());
    diagnostic.task.sparsity = Some(serde_json::from_value(json!({})).unwrap());
    diagnostic.task.encoding.as_mut().unwrap().parallel_factory =
        Some(serde_json::from_value(json!({"factories":2})).unwrap());
    diagnostic
        .task
        .encoding
        .as_mut()
        .unwrap()
        .uniform_preparation =
        Some(serde_json::from_value(json!({"root_bits":4,"conditional_bits":7})).unwrap());
    cache_audit(&diagnostic);
}

struct Cancel(Ctx);
impl ProgressSink for Cancel {
    fn emit(&self, p: &Progress) {
        if p.stage.ends_with("thc/preparation") && p.fraction == Some(1.0) {
            self.0.cancel_token().cancel();
        }
    }
}
fn refusal(result: qemicore_common::Result<CalcResult>) {
    match result {
        Err(e) => assert_eq!(e.code(), "MEM_EXCEEDED"),
        Ok(r) => {
            assert_eq!(r.status, Status::Fail);
            assert_eq!(r.error.unwrap().code(), "MEM_EXCEEDED");
        }
    }
}

#[test]
fn preparation_memory_admission_and_cancellation_do_not_publish_partial_rows() {
    let s = request("direct", false, 4);
    let bytes = qemicore_workflow::plan(&s, u64::MAX)
        .unwrap()
        .memory
        .required_bytes;
    run(&s);
    let short = Ctx::new().with_memory_limit(bytes - 1);
    refusal(execute(&short, &s));
    assert_eq!(short.memory().used(), 0);
    let ctx = Ctx::new().with_memory_limit(bytes);
    let owner = ctx.reserve_memory(1).unwrap();
    refusal(execute(&ctx, &s));
    drop(owner);
    assert_eq!(ctx.memory().used(), 0);
    let base = Ctx::new();
    let ctx = base.clone().with_progress(Arc::new(Cancel(base)));
    let r = execute(&ctx, &s).unwrap();
    assert_eq!(r.status, Status::Fail);
    assert_eq!(r.error.unwrap().code(), "CANCELLED");
    assert!(r.resource.is_none());
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn worker_determinism_and_capability_contract_are_explicit() {
    let s = request("direct", false, 64);
    let mut prior = None;
    for workers in [1, 2, 8] {
        let r = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap()
            .install(|| run(&s));
        check(&r);
        assert!(row(&r).thc_preparation.as_ref().unwrap().combined_bound < 1e-10);
        if let Some(old) = &prior {
            assert_eq!(&r.resource, old);
        }
        prior = Some(r.resource);
    }
    let caps = qemicore_workflow::capabilities_document().unwrap();
    let p = &caps["resource_encoding"]["thc_preparation"];
    assert!(p["default"].is_null());
    assert_eq!(p["external_resources_required"], false);
    assert_eq!(p["complete_circuit_accuracy_certified"], false);
    assert_eq!(p["additional_numeric_budget_terms"], 1);
}

struct Probe(std::cell::Cell<Option<u64>>);
impl ResultStore for Probe {
    fn lookup(&self, _: &CacheKey) -> qemicore_common::Result<Option<CalcResult>> {
        panic!("rotation cache lookup must be bounded")
    }
    fn lookup_bounded(
        &self,
        _: &CacheKey,
        cap: u64,
    ) -> qemicore_common::Result<Option<CalcResult>> {
        self.0.set(Some(cap));
        Ok(None)
    }
    fn record(
        &mut self,
        _: &CacheKey,
        _: &CalcResult,
        _: Option<&std::path::Path>,
    ) -> qemicore_common::Result<()> {
        Ok(())
    }
    fn backend(&self) -> &'static str {
        "probe"
    }
}

#[test]
fn preparation_cache_is_shape_bounded_and_admitted_before_lookup() {
    let s = request("direct", false, 4);
    let bytes = qemicore_workflow::plan(&s, u64::MAX)
        .unwrap()
        .memory
        .required_bytes;
    let mut probe = Probe(std::cell::Cell::new(None));
    let ctx = Ctx::new().with_memory_limit(bytes - 1);
    refusal(execute_cached(&ctx, &s, Some(&mut probe)));
    assert_eq!(probe.0.get(), None);
    let ctx = Ctx::new().with_memory_limit(bytes);
    let owner = ctx.reserve_memory(1).unwrap();
    refusal(execute_cached(&ctx, &s, Some(&mut probe)));
    assert_eq!(probe.0.get(), None);
    drop(owner);
    let r = execute_cached(&ctx, &s, Some(&mut probe)).unwrap();
    check(&r);
    let rotated_cap = probe.0.get().unwrap();
    let mut coefficient = s.clone();
    coefficient
        .task
        .encoding
        .as_mut()
        .unwrap()
        .thc_preparation_bits = None;
    execute_cached(&ctx, &coefficient, Some(&mut probe)).unwrap();
    assert!(rotated_cap > probe.0.get().unwrap());
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn opt_in_does_not_invent_absent_thc_rows() {
    let mut s = request("direct", false, 4);
    s.task.encoding.as_mut().unwrap().thc = None;
    let r = run(&s);
    assert!(
        r.resource
            .as_ref()
            .unwrap()
            .encodings
            .iter()
            .all(|e| e.thc_preparation.is_none())
    );
    s.task.encoding.as_mut().unwrap().thc_preparation_bits = None;
    assert_eq!(r.resource, run(&s).resource);
}

#[test]
fn canonical_controls_refuse_conflicts_and_bad_widths() {
    let s = request("direct", false, 7);
    let canonical = qemicore_workflow::settings::resolve(&s).unwrap().spec;
    assert_eq!(
        canonical
            .task
            .encoding
            .as_ref()
            .unwrap()
            .thc_rotation_precision,
        Some(true)
    );
    let mut explicit = s.clone();
    explicit
        .task
        .encoding
        .as_mut()
        .unwrap()
        .thc_rotation_precision = Some(true);
    assert_eq!(CacheKey::of(&s).unwrap(), CacheKey::of(&explicit).unwrap());
    explicit
        .task
        .encoding
        .as_mut()
        .unwrap()
        .thc_rotation_precision = Some(false);
    assert!(CacheKey::of(&explicit).is_err());
    for width in [0, 1, 2, 65, u32::MAX] {
        let mut bad = s.clone();
        bad.task.encoding.as_mut().unwrap().thc_preparation_bits = Some(width);
        assert!(CacheKey::of(&bad).is_err());
    }
}

#[test]
fn padded_low_density_layout_keeps_its_fine_width_failure_floor() {
    let mut s = request("direct", true, 64);
    s.task.active_space.as_mut().unwrap().orbitals = 3;
    s.task.encoding.as_mut().unwrap().thc.as_mut().unwrap().rank = 4;
    let r = run(&s);
    check(&r);
    let p = row(&r).thc_preparation.as_ref().unwrap();
    assert!(!p.register.exact_target_reachable);
    let density = 13.0 / 64.0_f64;
    let expected = (1.0 - density) * (1.0 - 4.0 * density).powi(2);
    assert!((p.register.failure_probability - expected).abs() < 3e-13);
    assert!(p.preparation_bound > 0.001);
    cache_audit(&s);
}
