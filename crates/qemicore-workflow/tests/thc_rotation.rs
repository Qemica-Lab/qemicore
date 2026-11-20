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
    let mut v = json!({"mol":{"geom":if active {"O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587"} else {"H 0 0 0\nH 0 0 0.74"}},"method":{"method":"RHF","basis":"STO-3G"},"engine":{"fock":fock,"cholesky_threshold":0.01,"stability":{"mode":"off"}},"task":{"prop":"resource","encoding":{"thc_rotation_precision":true,"coefficient_bits":bits,"rotation_bits":bits.max(3),"thc":{"rank":3}}}});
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
    let p = row.thc_rotation_precision.as_ref().unwrap();
    let c = row.thc_coefficient_precision.as_ref().unwrap();
    assert_eq!(p.method, qemicore_resource::encoding::thc::rotation::METHOD);
    assert_eq!(p.one_body.len(), c.orbitals);
    assert_eq!(p.leaves.len(), row.rank);
    assert_eq!(p.branches.len(), c.branches.len());
    let mut bounds = Vec::new();
    for (b, coefficient) in p.branches.iter().zip(&c.branches) {
        assert_eq!(b.label, coefficient.label);
        assert_eq!(b.encoded_weight.to_bits(), coefficient.encoded.to_bits());
        assert_eq!(
            b.bound.to_bits(),
            (b.encoded_weight.abs() * b.operator_bound).to_bits()
        );
        bounds.push(b.bound);
    }
    assert_eq!(
        p.rotation_bound.to_bits(),
        qemicore_tensor::reduce::sum(&bounds).to_bits()
    );
    assert_eq!(
        p.combined_bound.to_bits(),
        (c.bound + p.rotation_bound).to_bits()
    );
    for (prefix, bound) in [
        ("THC coefficient precision:", c.bound),
        ("THC orbital rotation precision:", p.rotation_bound),
    ] {
        let terms: Vec<_> = row
            .budget
            .as_ref()
            .unwrap()
            .terms
            .iter()
            .filter(|t| t.source.as_deref().is_some_and(|s| s.starts_with(prefix)))
            .collect();
        assert_eq!(terms.len(), 1);
        assert_eq!(terms[0].magnitude().to_bits(), bound.to_bits());
    }
    assert!(
        row.budget
            .as_ref()
            .unwrap()
            .omitted
            .iter()
            .any(|s| s == qemicore_resource::encoding::thc::rotation::OMISSION)
    );
    let restored = CalcResult::from_json(&serde_json::to_value(r).unwrap().to_string()).unwrap();
    assert_eq!(restored.resource, r.resource);
    assert!(
        qemicore_common::report::markdown::render(r)
            .unwrap()
            .contains("tensor-hypercontraction orbital rotation precision")
    );
}

#[test]
fn default_identity_ordinary_backends_and_active_spaces_preserve_cost_and_classical_data() {
    for fock in ["dense", "direct", "df"] {
        for active in [false, true] {
            let s = request(fock, active, 4);
            let rotated = run(&s);
            check(&rotated);
            let mut disabled = s.clone();
            disabled
                .task
                .encoding
                .as_mut()
                .unwrap()
                .thc_rotation_precision = None;
            let omitted_key = CacheKey::of(&disabled).unwrap();
            assert_ne!(omitted_key, CacheKey::of(&s).unwrap());
            disabled
                .task
                .encoding
                .as_mut()
                .unwrap()
                .thc_rotation_precision = Some(false);
            assert_eq!(omitted_key, CacheKey::of(&disabled).unwrap());
            let old = run(&disabled);
            assert!(row(&old).thc_rotation_precision.is_none());
            assert_eq!(old.energy, rotated.energy);
            assert_eq!(old.unc, rotated.unc);
            assert_eq!(
                old.resource.as_ref().unwrap().budget,
                rotated.resource.as_ref().unwrap().budget
            );
            assert_eq!(
                &old.resource.as_ref().unwrap().encodings[..2],
                &rotated.resource.as_ref().unwrap().encodings[..2]
            );
            let a = row(&old);
            let b = row(&rotated);
            assert_eq!(a.thc_coefficient_precision, b.thc_coefficient_precision);
            assert_eq!(a.energy_offset, b.energy_offset);
            assert_eq!(a.lambda.to_bits(), b.lambda.to_bits());
            assert_eq!(
                (a.toffolis, a.logical_qubits, a.steps),
                (b.toffolis, b.logical_qubits, b.steps)
            );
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
    assert!(
        row(&r)
            .thc_rotation_precision
            .as_ref()
            .unwrap()
            .combined_bound
            < 1e-10
    );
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
        s.task.encoding.as_mut().unwrap().thc_rotation_precision = None;
        let coefficient = run(&s);
        assert_eq!(coefficient.energy, r.energy);
        assert_eq!(coefficient.unc, r.unc);
        assert_eq!(
            row(&coefficient).thc_coefficient_precision,
            row(&r).thc_coefficient_precision
        );
        assert_eq!(row(&coefficient).energy_offset, row(&r).energy_offset);
        assert_eq!(row(&coefficient).toffolis, row(&r).toffolis);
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
        let p = &mut v["resource"]["encodings"][2]["thc_rotation_precision"];
        match variant {
            0 => *p = serde_json::Value::Null,
            1 => p["rotation_bits"] = json!(64),
            2 => p["witness_hash"] = json!("stale"),
            3 => p["one_body"][0]["angles"][0]["numerator"] = json!("01"),
            4 => p["leaves"][0]["encoded"][0] = json!(2.0),
            5 => p["branches"][0]["bound"] = json!(2.0),
            6 => p["combined_bound"] = json!(2.0),
            7 => p["one_body"] = json!([]),
            8 => v["resource"]["encodings"][2]["budget"]["omitted"] = json!([]),
            _ => {
                let p = p.clone();
                v["resource"]["encodings"][0]["thc_rotation_precision"] = p;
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
    cache_audit(&diagnostic);
}

struct Cancel(Ctx);
impl ProgressSink for Cancel {
    fn emit(&self, p: &Progress) {
        if p.stage.ends_with("thc/rotations") && p.fraction == Some(1.0) {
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
fn rotation_memory_admission_and_cancellation_do_not_publish_partial_rows() {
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
        assert!(
            row(&r)
                .thc_rotation_precision
                .as_ref()
                .unwrap()
                .combined_bound
                < 1e-10
        );
        if let Some(old) = &prior {
            assert_eq!(&r.resource, old);
        }
        prior = Some(r.resource);
    }
    let caps = qemicore_workflow::capabilities_document().unwrap();
    let p = &caps["resource_encoding"]["thc_rotation_precision"];
    assert_eq!(p["default"], false);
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
fn rotation_cache_is_shape_bounded_and_admitted_before_lookup() {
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
        .thc_rotation_precision = None;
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
            .all(|e| e.thc_rotation_precision.is_none())
    );
    s.task.encoding.as_mut().unwrap().thc_rotation_precision = None;
    assert_eq!(r.resource, run(&s).resource);
}
