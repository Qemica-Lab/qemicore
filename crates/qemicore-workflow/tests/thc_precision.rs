//! Complete ordinary/retained THC coefficient integration, without external data.
//! Predeclared fine-width gate: <1e-10 Ha on these small molecular fixtures.
use qemicore_common::{
    ctx::{Ctx, Progress, ProgressSink},
    schema::{
        error_term::{ConfidenceBasis, TermKind},
        job::JobSpec,
        result::{CalcResult, EncodingInfo, Status},
    },
};
use qemicore_resource::encoding::thc::precision as native;
use qemicore_workflow::{
    execute,
    store::{
        CacheKey, ResultStore, SqliteStore, Verification, execute_cached, execute_cached_verified,
    },
};
use serde_json::{Value, json};
use std::sync::Arc;

fn request(fock: &str, active: bool, bits: u32) -> JobSpec {
    let mut v = json!({"mol":{"geom":if active {"O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587"}else{"H 0 0 0\nH 0 0 0.74"}},"method":{"method":"RHF","basis":"STO-3G"},"engine":{"fock":fock,"cholesky_threshold":0.01,"stability":{"mode":"off"}},"task":{"prop":"resource","precision":0.001,"encoding":{"coefficient_bits":bits,"thc":{"rank":3}}}});
    if active {
        v["task"]["active_space"] = json!({"selection":"window","electrons":2,"orbitals":2});
    }
    JobSpec::from_json(&v.to_string()).unwrap()
}

fn run(s: &JobSpec) -> CalcResult {
    let ctx = Ctx::new();
    let r = execute(&ctx, s).unwrap();
    assert_ne!(r.status, Status::Fail, "{:?}", r.error);
    assert_eq!(ctx.memory().used(), 0);
    r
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

fn check(r: &CalcResult, bits: u32) {
    let e = row(r);
    let p = e.thc_coefficient_precision.as_ref().unwrap();
    assert_eq!(p.method, native::METHOD);
    assert_eq!(p.coefficient_bits, bits);
    assert_eq!(p.orbitals, r.resource.as_ref().unwrap().orbitals);
    assert_eq!(p.branches.len(), p.orbitals + e.rank * (e.rank + 1) / 2);
    let slots = 1_u128 << bits;
    let denominator = p.denominator.parse::<u128>().unwrap();
    assert_eq!(denominator, p.branches.len() as u128 * slots);
    let mut counts = vec![0_u128; p.branches.len()];
    for (i, b) in p.branches.iter().enumerate() {
        let keep = b.keep.parse::<u64>().unwrap();
        assert!(u128::from(keep) < slots);
        counts[i] += u128::from(keep);
        counts[b.alternate] += slots - u128::from(keep);
    }
    let mut errors = Vec::new();
    for (b, count) in p.branches.iter().zip(counts) {
        assert_eq!(b.outcomes, count.to_string());
        let encoded = (e.lambda * (count as f64 / denominator as f64)).copysign(b.ideal);
        assert_eq!(b.encoded.to_bits(), encoded.to_bits());
        assert_eq!(b.error.to_bits(), (encoded - b.ideal).abs().to_bits());
        errors.push(b.error);
    }
    assert_eq!(
        p.bound.to_bits(),
        qemicore_tensor::reduce::sum(&errors).to_bits()
    );
    let budget = e.budget.as_ref().unwrap();
    let terms: Vec<_> = budget
        .terms
        .iter()
        .filter(|t| {
            t.source
                .as_deref()
                .is_some_and(|s| s.starts_with("THC coefficient precision:"))
        })
        .collect();
    assert_eq!(terms.len(), 1);
    assert_eq!(terms[0].kind, TermKind::Numeric);
    assert_eq!(terms[0].basis, ConfidenceBasis::Bound);
    assert_eq!(terms[0].magnitude().to_bits(), p.bound.to_bits());
    assert!(budget.omitted.iter().any(|s| s == native::OMISSION));
    assert!(budget.total().0.is_nan());
    assert!(r.unc.terms.iter().all(|t| {
        !t.source
            .as_deref()
            .is_some_and(|s| s.starts_with("THC coefficient precision:"))
    }));
    assert_eq!(
        CalcResult::from_json(&serde_json::to_value(r).unwrap().to_string())
            .unwrap()
            .resource,
        r.resource
    );
    assert!(
        qemicore_common::report::markdown::render(r)
            .unwrap()
            .contains("tensor-hypercontraction coefficient precision")
    );
}

#[test]
fn every_ordinary_backend_and_space_keeps_ideal_cost_and_classical_conventions() {
    for fock in ["dense", "direct", "df"] {
        for active in [false, true] {
            let mut s = request(fock, active, 1);
            let coarse = run(&s);
            check(&coarse, 1);
            let mut absent = s.clone();
            absent.task.encoding.as_mut().unwrap().thc = None;
            let legacy = run(&absent);
            assert_eq!(coarse.energy, legacy.energy);
            assert_eq!(coarse.unc, legacy.unc);
            assert_eq!(
                &coarse.resource.as_ref().unwrap().encodings[..2],
                legacy.resource.as_ref().unwrap().encodings.as_slice()
            );
            assert_eq!(
                coarse.resource.as_ref().unwrap().budget,
                legacy.resource.as_ref().unwrap().budget
            );
            s.task.encoding.as_mut().unwrap().coefficient_bits = Some(64);
            let fine = run(&s);
            check(&fine, 64);
            assert_eq!(coarse.energy, fine.energy);
            assert_eq!(coarse.unc, fine.unc);
            assert_eq!(row(&coarse).lambda.to_bits(), row(&fine).lambda.to_bits());
            assert_eq!(row(&coarse).energy_offset, row(&fine).energy_offset);
            assert_eq!(row(&coarse).steps, row(&fine).steps);
            assert!(row(&fine).thc_coefficient_precision.as_ref().unwrap().bound < 1e-10);
            assert!(
                row(&fine).thc_coefficient_precision.as_ref().unwrap().bound
                    < row(&coarse)
                        .thc_coefficient_precision
                        .as_ref()
                        .unwrap()
                        .bound
            );
        }
    }
}

#[test]
fn integral_objective_and_allowance_search_use_actual_selected_factors() {
    let mut s = request("direct", false, 4);
    let controls = s.task.encoding.as_mut().unwrap().thc.as_mut().unwrap();
    controls.objective = Some(qemicore_common::schema::job::ThcObjective::Integrals);
    controls.replacement_target_ha = Some(qemicore_common::units::Energy::hartree(0.1));
    let r = run(&s);
    check(&r, 4);
    let e = row(&r);
    assert_eq!(
        e.rank,
        e.thc_fit
            .as_ref()
            .unwrap()
            .rank_search
            .as_ref()
            .unwrap()
            .selected_rank
    );
    assert!(
        e.budget
            .as_ref()
            .unwrap()
            .terms
            .contains(&e.thc_fit.as_ref().unwrap().replacement_error)
    );
}

#[test]
fn retained_full_active_and_open_shell_rows_have_separate_coefficient_bounds() {
    for (method, active) in [
        ("RHF", false),
        ("RHF", true),
        ("UHF", false),
        ("ROHF", false),
    ] {
        let mut v = serde_json::to_value(request("direct", active, 4)).unwrap();
        v["task"]["encoding"].as_object_mut().unwrap().remove("thc");
        v["engine"]
            .as_object_mut()
            .unwrap()
            .remove("cholesky_threshold");
        v["engine"].as_object_mut().unwrap().remove("fock");
        v["engine"]["interaction"] = json!({"kind":"thc","cholesky_threshold":0.01,"rank":if active {7}else{3},"max_iterations":0});
        v["method"]["method"] = json!(method);
        if method != "RHF" {
            v["mol"]["charge"] = json!(1);
            v["mol"]["mult"] = json!(2);
        }
        let s = JobSpec::from_json(&v.to_string()).unwrap();
        let bytes = qemicore_workflow::plan(&s, u64::MAX)
            .unwrap()
            .memory
            .required_bytes;
        let mut energy = s.clone();
        energy.task.prop = "energy".into();
        energy.task.precision = None;
        energy.task.encoding = None;
        energy.task.active_space = None;
        let primary_bytes = qemicore_workflow::plan(&energy, u64::MAX)
            .unwrap()
            .memory
            .required_bytes;
        // The retained surrogate has no interaction request. Planning must
        // still fund both its existing resource region and THC wire/cache work.
        assert!(bytes - primary_bytes > 128 << 20);
        let ctx = Ctx::new().with_memory_limit(bytes);
        let r = execute(&ctx, &s).unwrap();
        assert_ne!(r.status, Status::Fail, "{:?}", r.error);
        assert_eq!(ctx.memory().used(), 0);
        check(&r, 4);
        assert!(row(&r).thc_fit.is_none());
        assert!(r.factorization.as_ref().unwrap().interaction.is_some());
    }
}

#[test]
fn automatic_thc_winner_keeps_coefficients_through_native_replay_and_audit() {
    let s = JobSpec::from_json(
        &json!({
            "mol":{"geom":"H 0 0 0\nH 0 0 0.74"},
            "method":{"method":"HF","basis":"STO-3G"},
            "task":{"prop":"resource","encoding":{"coefficient_bits":64}},
            "engine":{"stability":{"mode":"off"},"interaction":{"kind":"automatic","family":{
                "cholesky_threshold":1e-12,"replacement_target_ha":100.0,
                "objective":"logical_toffolis",
                "candidates":[{"kind":"thc","rank":2},{"kind":"thc","rank":3}],
                "thc":{"objective":"factors","max_iterations":0}
            }}}
        })
        .to_string(),
    )
    .unwrap();
    let bytes = qemicore_workflow::plan(&s, u64::MAX)
        .unwrap()
        .memory
        .required_bytes;
    let ctx = Ctx::new().with_memory_limit(bytes);
    let mut store = SqliteStore::in_memory().unwrap();
    let fresh = execute_cached(&ctx, &s, Some(&mut store)).unwrap();
    assert_ne!(fresh.status, Status::Fail, "{:?}", fresh.error);
    check(&fresh, 64);
    let hit = execute_cached(&ctx, &s, Some(&mut store)).unwrap();
    assert!(hit.run.cached);
    assert_eq!(hit.resource, fresh.resource);
    let audit = execute_cached_verified(&ctx, &s, &mut store, Verification::default()).unwrap();
    assert_eq!(
        audit.cache_audit.unwrap().outcome,
        qemicore_common::schema::cache::AuditOutcome::Matched
    );
    assert_eq!(ctx.memory().used(), 0);
}

fn tamper(value: &mut Value, variant: usize) {
    let e = &mut value["resource"]["encodings"][2];
    match variant {
        0 => {
            e.as_object_mut()
                .unwrap()
                .remove("thc_coefficient_precision");
        }
        1 => e["thc_coefficient_precision"]["method"] = json!("stale"),
        2 => e["thc_coefficient_precision"]["coefficient_bits"] = json!(64),
        3 => e["thc_coefficient_precision"]["branches"][0]["ideal"] = json!(2.0),
        4 => e["thc_coefficient_precision"]["branches"][0]["encoded"] = json!(2.0),
        5 => e["thc_coefficient_precision"]["branches"][0]["error"] = json!(2.0),
        6 => e["thc_coefficient_precision"]["branches"][0]["keep"] = json!("01"),
        7 => e["thc_coefficient_precision"]["branches"][0]["alternate"] = json!(999),
        8 => e["thc_coefficient_precision"]["branches"][0]["outcomes"] = json!("0"),
        9 => e["thc_coefficient_precision"]["denominator"] = json!("18446744073709551616"),
        10 => e["thc_coefficient_precision"]["one_body_orbitals"][0] = json!(1.5),
        11 => e["thc_coefficient_precision"]["leaf_orbitals"][0] = json!(1.5),
        12 => e["thc_coefficient_precision"]["bound"] = json!(99.0),
        13 => e["thc_coefficient_precision"]["witness_hash"] = json!("bad"),
        14 => e["thc_coefficient_precision"]["branches"][0]["label"]["orbital"] = json!(1),
        15 => e["budget"]["terms"].as_array_mut().unwrap().retain(|t| {
            !t["source"]
                .as_str()
                .is_some_and(|s| s.starts_with("THC coefficient precision:"))
        }),
        16 => e["budget"]["omitted"] = json!([]),
        17 => e["lambda_one_body"] = json!(12.0),
        18 => e["energy_offset"]["one_body_trace"] = json!(12.0),
        _ => {
            let p = e["thc_coefficient_precision"].clone();
            value["resource"]["encodings"][0]["thc_coefficient_precision"] = p;
        }
    }
}

#[test]
fn missing_stray_and_deeply_corrupted_cache_witnesses_are_refreshed() {
    let path =
        std::env::temp_dir().join(format!("qemicore-thc-precision-{}.qdb", std::process::id()));
    let mut store = SqliteStore::open(&path).unwrap();
    let s = request("direct", false, 1);
    let fresh = run(&s);
    let key = CacheKey::of(&s).unwrap();
    for variant in 0..20 {
        let mut old = serde_json::to_value(&fresh).unwrap();
        tamper(&mut old, variant);
        store
            .record(
                &key,
                &CalcResult::from_json(&old.to_string()).unwrap(),
                None,
            )
            .unwrap();
        let ctx = Ctx::new();
        let r = execute_cached(&ctx, &s, Some(&mut store)).unwrap();
        assert!(!r.run.cached, "variant {variant}");
        assert_eq!(r.resource, fresh.resource);
        assert_eq!(ctx.memory().used(), 0);
    }
    let hit = execute_cached(&Ctx::new(), &s, Some(&mut store)).unwrap();
    assert!(hit.run.cached);
    drop(store);
    std::fs::remove_file(path).unwrap();
}

struct Cancel(Ctx);
impl ProgressSink for Cancel {
    fn emit(&self, p: &Progress) {
        if p.stage.ends_with("thc/coefficients") && p.fraction == Some(1.0) {
            self.0.cancel_token().cancel();
        }
    }
}

#[test]
fn exact_short_occupied_memory_and_late_cancellation_are_enforced() {
    let s = request("direct", false, 4);
    let plan = qemicore_workflow::plan(&s, u64::MAX).unwrap();
    let exact = Ctx::new().with_memory_limit(plan.memory.required_bytes);
    let r = execute(&exact, &s).unwrap();
    assert_ne!(r.status, Status::Fail, "{:?}", r.error);
    assert_eq!(exact.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(plan.memory.required_bytes - 1);
    assert_memory_refusal(execute(&short, &s));
    assert_eq!(short.memory().used(), 0);
    let occupied = Ctx::new().with_memory_limit(plan.memory.required_bytes + (1 << 20) - 1);
    let owner = occupied.reserve_memory(1 << 20).unwrap();
    assert_memory_refusal(execute(&occupied, &s));
    drop(owner);
    assert_eq!(occupied.memory().used(), 0);
    let base = Ctx::new();
    let cancelled = base.clone().with_progress(Arc::new(Cancel(base)));
    let r = execute(&cancelled, &s).unwrap();
    assert_eq!(r.status, Status::Fail);
    assert_eq!(r.error.unwrap().code(), "CANCELLED");
    assert!(r.resource.is_none());
    assert_eq!(cancelled.memory().used(), 0);
}

fn assert_memory_refusal(result: qemicore_common::Result<CalcResult>) {
    match result {
        Err(error) => assert_eq!(error.code(), "MEM_EXCEEDED"),
        Ok(result) => {
            assert_eq!(result.status, Status::Fail);
            assert_eq!(result.error.unwrap().code(), "MEM_EXCEEDED");
        }
    }
}

#[test]
fn bounded_cache_admission_and_audit_fit_the_exact_plan() {
    for diagnostics in [false, true] {
        let mut s = request("direct", false, 64);
        if diagnostics {
            s.task.spectral =
                Some(serde_json::from_value(json!({"roots":2,"max_subspace":4})).unwrap());
            s.task.sparsity = Some(serde_json::from_value(json!({})).unwrap());
        }
        let bytes = qemicore_workflow::plan(&s, u64::MAX)
            .unwrap()
            .memory
            .required_bytes;
        let ctx = Ctx::new().with_memory_limit(bytes);
        let mut store = SqliteStore::in_memory().unwrap();
        let fresh = execute_cached(&ctx, &s, Some(&mut store)).unwrap();
        assert_ne!(fresh.status, Status::Fail, "{:?}", fresh.error);
        let hit = execute_cached(&ctx, &s, Some(&mut store)).unwrap();
        assert!(hit.run.cached);
        assert_eq!(hit.resource, fresh.resource);
        let audit = execute_cached_verified(&ctx, &s, &mut store, Verification::default()).unwrap();
        assert_eq!(
            audit.cache_audit.unwrap().outcome,
            qemicore_common::schema::cache::AuditOutcome::Matched
        );
        assert_eq!(ctx.memory().used(), 0);
        let mut probe = ProbeStore(std::cell::Cell::new(None));
        let short = Ctx::new().with_memory_limit(bytes - 1);
        assert_memory_refusal(execute_cached(&short, &s, Some(&mut probe)));
        assert_eq!(probe.0.get(), None);
        let owner = ctx.reserve_memory(1).unwrap();
        assert_memory_refusal(execute_cached(&ctx, &s, Some(&mut probe)));
        assert_eq!(probe.0.get(), None);
        drop(owner);
        let miss = execute_cached(&ctx, &s, Some(&mut probe)).unwrap();
        assert_ne!(miss.status, Status::Fail, "{:?}", miss.error);
        assert!(probe.0.get().unwrap() >= 1 << 20);
        assert_eq!(ctx.memory().used(), 0);
    }
}

struct ProbeStore(std::cell::Cell<Option<u64>>);

impl ResultStore for ProbeStore {
    fn lookup(&self, _: &CacheKey) -> qemicore_common::Result<Option<CalcResult>> {
        panic!("THC cache reads must be bounded")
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
fn worker_identity_default_width_and_capability_contract_are_explicit() {
    let caps = qemicore_workflow::capabilities_document().unwrap();
    let p = &caps["resource_encoding"]["thc_coefficient_precision"];
    assert_eq!(p["method"], native::METHOD);
    assert_eq!(p["external_resources_required"], false);
    assert_eq!(p["complete_circuit_accuracy_certified"], false);
    assert_eq!(p["numeric_budget_terms"], 1);
    let s = request("direct", false, 10);
    let mut prior = None;
    for workers in [1, 2, 8] {
        let r = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap()
            .install(|| run(&s));
        if let Some(old) = &prior {
            assert_eq!(&r.resource, old);
        }
        prior = Some(r.resource);
    }
    let mut omitted = s.clone();
    omitted.task.encoding.as_mut().unwrap().coefficient_bits = None;
    assert_eq!(CacheKey::of(&s).unwrap(), CacheKey::of(&omitted).unwrap());
    assert_eq!(run(&omitted).resource, prior.unwrap());
}
