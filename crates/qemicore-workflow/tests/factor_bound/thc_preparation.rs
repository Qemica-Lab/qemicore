//! Public native THC preparation binding, replay and nonduplicated totals.
use super::thc_binding::{finite, row};
use super::*;
use qemicore_common::schema::{
    result::EncodingInfo,
    thc_preparation_bound::{Info, METHOD, MODEL},
};

fn prepared(mut s: JobSpec, bits: u32) -> JobSpec {
    s.task.encoding.as_mut().unwrap().thc_preparation_bits = Some(bits);
    s
}
fn info(r: &CalcResult) -> &Info {
    row(r)
        .thc_preparation
        .as_ref()
        .unwrap()
        .enclosure
        .as_ref()
        .unwrap()
}
fn verify_prepared(r: &CalcResult) {
    if r.resource
        .as_ref()
        .unwrap()
        .encodings
        .iter()
        .all(|e| e.uniform_preparation.is_none())
    {
        verify(r);
    } else {
        let mut uniform = r.clone();
        uniform
            .resource
            .as_mut()
            .unwrap()
            .encodings
            .retain(|e| e.encoding != "tensor-hypercontraction");
        super::uniform_binding::verify_uniform(&uniform);
        verify_rendering(r);
    }
    let row = row(r);
    let b = row.thc_operator_bound.as_ref().unwrap();
    let p = row.thc_preparation.as_ref().unwrap();
    let i = info(r);
    assert_eq!(i.method, METHOD);
    assert_eq!(i.native_method, factorized::thc::preparation::METHOD);
    assert_eq!(i.model, MODEL);
    assert_eq!((i.orbitals, i.leaves), (b.orbitals, b.leaves));
    assert_eq!(i.lambda_ha.to_bits(), row.lambda.to_bits());
    assert_eq!(
        i.restored_total_ha.to_bits(),
        row.energy_offset.as_ref().unwrap().total.to_bits()
    );
    assert_eq!(
        i.register.numerator.as_deref(),
        Some(p.register.numerator.as_str())
    );
    assert_eq!(i.register.valid_states, p.register.entries as u64);
    let c = factorized::residual::compose_correction(
        i.preparation_upper_ha,
        b.combined_minus_ha,
        b.combined_plus_ha,
    )
    .unwrap();
    assert_eq!(
        c.map(f64::to_bits),
        [i.combined_minus_ha, i.combined_plus_ha].map(f64::to_bits)
    );
    let budget = row.budget.as_ref().unwrap();
    let original = r.resource.as_ref().unwrap().budget.as_ref().unwrap();
    assert_eq!(budget.terms.len(), original.terms.len() + 1);
    for t in &original.terms {
        assert_eq!(budget.terms.iter().filter(|v| *v == t).count(), 1);
    }
    let numeric: Vec<_> = budget
        .terms
        .iter()
        .filter(|t| t.kind == TermKind::Numeric)
        .collect();
    assert_eq!(numeric.len(), 1);
    assert_eq!(
        numeric[0].source.as_deref(),
        Some(format!("{METHOD}: {MODEL}").as_str())
    );
    assert_eq!(numeric[0].basis, ConfidenceBasis::Bound);
    assert_eq!(
        [numeric[0].minus, numeric[0].plus].map(f64::to_bits),
        [i.operator_norm_upper_ha.to_bits(); 2]
    );
}

#[test]
fn thc_preparation_selectors_backends_preserve_base_and_classical_evidence() {
    for selector in ["window", "natural", "avas", "entropy"] {
        for fock in [Some("dense"), Some("direct"), Some("df"), None] {
            let mut s = job(selector);
            s.engine.fock = fock.map(str::to_string);
            let n = run(&Ctx::new(), &s).resource.unwrap().orbitals;
            let s = finite(s, n, 8, 8);
            let before = run(&Ctx::new(), &s);
            let r = run(&Ctx::new(), &prepared(s, 8));
            verify_prepared(&r);
            assert_eq!(r.energy, before.energy);
            assert_eq!(r.unc, before.unc);
            assert_eq!(
                r.resource.as_ref().unwrap().budget,
                before.resource.as_ref().unwrap().budget
            );
            assert_eq!(
                &r.resource.as_ref().unwrap().encodings[..2],
                &before.resource.as_ref().unwrap().encodings[..2]
            );
            assert_eq!(row(&r).thc_operator_bound, row(&before).thc_operator_bound);
            assert_eq!(row(&r).energy_offset, row(&before).energy_offset);
            assert_eq!(row(&r).thc_fit, row(&before).thc_fit);
            same_scientific_diagnostics(row(&r), row(&before));
            let md = qemicore_common::report::markdown::render(&r).unwrap();
            assert!(md.contains("Outward-composed AO/active/THC/preparation correction"));
            assert!(md.contains("replaced by the enclosed THC/preparation total, not added again"));
        }
    }
}

fn same_scientific_diagnostics(a: &EncodingInfo, b: &EncodingInfo) {
    // Existing coefficient hashes also bind operation counts and preparation
    // width; rotation hashes in turn bind that coefficient hash. Enabling
    // preparation legitimately changes those bindings, not the diagnostics.
    for (mut left, mut right) in [
        (
            serde_json::to_value(&a.thc_coefficient_precision).unwrap(),
            serde_json::to_value(&b.thc_coefficient_precision).unwrap(),
        ),
        (
            serde_json::to_value(&a.thc_rotation_precision).unwrap(),
            serde_json::to_value(&b.thc_rotation_precision).unwrap(),
        ),
    ] {
        left.as_object_mut().unwrap().remove("witness_hash");
        right.as_object_mut().unwrap().remove("witness_hash");
        assert_eq!(
            serde_json::to_vec(&left).unwrap(),
            serde_json::to_vec(&right).unwrap()
        );
    }
}

#[test]
fn thc_preparation_fixed_search_objectives_implied_controls_and_legacy_routes() {
    for objective in ["factors", "integrals"] {
        for search in [false, true] {
            let mut value = serde_json::to_value(prepared(finite(small(), 3, 8, 8), 8)).unwrap();
            value["task"]["encoding"]["thc"]["objective"] = json!(objective);
            if search {
                value["task"]["encoding"]["thc"]["replacement_target_ha"] = json!(1e-10);
            }
            let s: JobSpec = serde_json::from_value(value).unwrap();
            let r = run(&Ctx::new(), &s);
            verify_prepared(&r);
            assert_eq!(
                row(&r).thc_fit.as_ref().unwrap().rank_search.is_some(),
                search
            );
            let mut implied = s.clone();
            implied
                .task
                .encoding
                .as_mut()
                .unwrap()
                .thc_rotation_precision = None;
            assert_eq!(run(&Ctx::new(), &implied).resource, r.resource);
            let canonical = canonical_spec(&implied).unwrap();
            assert_eq!(canonical, canonical_spec(&s).unwrap());
            let toml = canonical.to_toml().unwrap();
            assert_eq!(
                canonical,
                canonical_spec(&JobSpec::from_toml(&toml).unwrap()).unwrap()
            );
            let wire = serde_json::to_string(&canonical).unwrap();
            assert_eq!(
                canonical,
                canonical_spec(&serde_json::from_str(&wire).unwrap()).unwrap()
            );
            let mut legacy = implied;
            let a = legacy.task.active_space.as_mut().unwrap();
            a.diagnostic = None;
            a.construction = None;
            let old = run(&Ctx::new(), &legacy);
            assert!(row(&old).thc_operator_bound.is_none());
            assert!(
                row(&old)
                    .thc_preparation
                    .as_ref()
                    .unwrap()
                    .enclosure
                    .is_none()
            );
            let mut absent = s.clone();
            absent.task.encoding.as_mut().unwrap().thc_preparation_bits = None;
            assert!(row(&run(&Ctx::new(), &absent)).thc_preparation.is_none());
        }
    }
    let mut combined = prepared(finite(small(), 3, 8, 8), 8);
    let e = combined.task.encoding.as_mut().unwrap();
    e.df_rotation_precision = Some(true);
    e.uniform_preparation =
        Some(serde_json::from_value(json!({"root_bits":8,"conditional_bits":8})).unwrap());
    let r = run(&Ctx::new(), &combined);
    verify_prepared(&r);
    assert!(
        r.resource.as_ref().unwrap().encodings[..2].iter().all(|e| e
            .uniform_preparation
            .as_ref()
            .unwrap()
            .enclosure
            .is_some())
    );
}

fn corrupt(wire: &mut serde_json::Value, mutation: usize) {
    let row = &mut wire["resource"]["encodings"][2];
    let i = &mut row["thc_preparation"]["enclosure"];
    match mutation {
        0 => *i = serde_json::Value::Null,
        1 => i["method"] = json!("forged"),
        2 => i["native_method"] = json!("forged"),
        3 => i["base_method"] = json!("forged"),
        4 => i["orbitals"] = json!(3),
        5 => i["leaves"] = json!(3),
        6 => i["lambda_ha"] = json!(0.5),
        7 => i["restored_total_ha"] = json!(0.),
        8 => {
            let n = i["register"]["numerator"]
                .as_str()
                .unwrap()
                .parse::<u64>()
                .unwrap();
            i["register"]["numerator"] = json!((n + 1).to_string());
        }
        9 => i["register"]["index_bits"] = json!(64),
        10 => i["register"]["failure"] = json!([0., 0.]),
        11 => i["register"]["success"] = json!([1., 1.]),
        12 => i["failure_identity_ha"] = json!([0., 0.]),
        13 => i["preparation_upper_ha"] = json!(0.),
        14 => i["combined_minus_ha"] = json!(0.),
        15 => {
            i["operator_norm_upper_ha"] = json!(0.);
            let mut changed = 0;
            for t in row["budget"]["terms"].as_array_mut().unwrap() {
                if t["kind"] == "numeric" {
                    changed += 1;
                    t["minus"] = json!(0.);
                    t["plus"] = json!(0.);
                }
            }
            assert_eq!(changed, 1);
        }
        16 => row["thc_operator_bound"] = serde_json::Value::Null,
        17 => {
            let t = row["budget"]["terms"]
                .as_array()
                .unwrap()
                .last()
                .unwrap()
                .clone();
            row["budget"]["terms"].as_array_mut().unwrap().push(t);
        }
        18 => {
            row["thc_preparation"]["register"]["register_bits"] = json!(u32::MAX);
            row["thc_preparation"]["enclosure"]["register"]["index_bits"] = json!(u32::MAX);
        }
        _ => row["thc_preparation"]["failure_identity"] = json!(123.),
    }
}
#[test]
fn thc_preparation_missing_and_consistently_forged_cache_requires_source_replay() {
    for (cb, rb, pb) in [(1, 3, 3), (8, 8, 8), (64, 64, 64)] {
        let s = prepared(finite(small(), 2, cb, rb), pb);
        let ctx = Ctx::new();
        let mut store = SqliteStore::in_memory().unwrap();
        let key = CacheKey::of(&s).unwrap();
        let original = execute_cached(&ctx, &s, Some(&mut store)).unwrap();
        verify_prepared(&original);
        assert!(
            execute_cached(&ctx, &s, Some(&mut store))
                .unwrap()
                .run
                .cached
        );
        for mutation in 0..20 {
            let mut wire = serde_json::to_value(&original).unwrap();
            corrupt(&mut wire, mutation);
            let stale: CalcResult = serde_json::from_value(wire).unwrap();
            assert_ne!(stale.resource, original.resource, "mutation {mutation}");
            store.record(&key, &stale, None).unwrap();
            let fresh = execute_cached(&ctx, &s, Some(&mut store)).unwrap();
            assert!(!fresh.run.cached, "mutation {mutation}");
            assert_eq!(fresh.resource, original.resource);
        }
        let mut wire = serde_json::to_value(&original).unwrap();
        wire["resource"]["encodings"][2]["thc_preparation"]["enclosure"]["future"] = json!(true);
        assert_eq!(
            serde_json::from_value::<CalcResult>(wire).unwrap().resource,
            original.resource
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}

struct CancelPreparation {
    ctx: Ctx,
    stage: &'static str,
    armed: std::sync::atomic::AtomicBool,
}
impl qemicore_common::ctx::ProgressSink for CancelPreparation {
    fn emit(&self, p: &qemicore_common::ctx::Progress) {
        use std::sync::atomic::Ordering::SeqCst;
        if p.stage.ends_with("thc_preparation_enclosure_binding") {
            self.armed.store(true, SeqCst);
        }
        if self.armed.load(SeqCst) && p.stage.ends_with(self.stage) {
            self.ctx.cancel_token().cancel();
        }
    }
}
#[test]
fn thc_preparation_exact_short_occupied_admission_and_live_cancellation() {
    let s = prepared(finite(small(), 3, 64, 64), 64);
    let bytes = plan(&s, u64::MAX).unwrap().memory.required_bytes;
    let ctx = Ctx::new().with_memory_limit(bytes);
    let mut store = SqliteStore::in_memory().unwrap();
    verify_prepared(&execute_cached(&ctx, &s, Some(&mut store)).unwrap());
    assert!(
        execute_cached(&ctx, &s, Some(&mut store))
            .unwrap()
            .run
            .cached
    );
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert_eq!(
        execute_cached(&short, &s, Some(&mut store))
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    let hold = ctx.reserve_memory(1).unwrap();
    assert_eq!(
        execute_cached(&ctx, &s, Some(&mut store))
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    drop(hold);
    for stage in [
        "thc_preparation_enclosure_binding",
        "thc_preparation_enclosure_binding_publish",
        "thc_preparation_enclosure_validate",
        "thc_preparation_enclosure_probability",
        "thc_preparation_enclosure_compose",
        "thc_preparation_enclosure_publish",
        "uniform_enclosure_validate",
        "uniform_enclosure_probability",
        "uniform_enclosure_publish",
        "orbital_enclosure_validate",
        "orbital_enclosure_pi",
        "orbital_enclosure_rotations",
        "orbital_enclosure_projector",
        "orbital_enclosure_publish",
    ] {
        let ctx = Ctx::new();
        let live = ctx
            .clone()
            .with_progress(std::sync::Arc::new(CancelPreparation {
                ctx: ctx.clone(),
                stage,
                armed: std::sync::atomic::AtomicBool::new(false),
            }));
        match execute_cached(&live, &s, Some(&mut NoLookup)) {
            Err(e) => assert_eq!(e.code(), "CANCELLED"),
            Ok(r) => {
                assert_eq!(r.status, Status::Fail);
                assert_eq!(r.error.unwrap().code(), "CANCELLED");
                assert!(r.resource.is_none());
            }
        }
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn thc_preparation_full_water_bounded_payload_and_worker_identity() {
    let mut s = prepared(finite(job("window"), 28, 64, 64), 64);
    let a = s.task.active_space.as_mut().unwrap();
    a.orbitals = 7;
    a.electrons = 10;
    let bytes = plan(&s, u64::MAX).unwrap().memory.required_bytes;
    let ctx = Ctx::new().with_memory_limit(bytes);
    let mut store = SqliteStore::in_memory().unwrap();
    let r = execute_cached(&ctx, &s, Some(&mut store)).unwrap();
    verify_prepared(&r);
    assert!(serde_json::to_vec(&r).unwrap().len() < 1 << 20);
    assert!(
        execute_cached(&ctx, &s, Some(&mut store))
            .unwrap()
            .run
            .cached
    );
    assert_eq!(ctx.memory().used(), 0);
    let s = prepared(finite(job("natural"), 4, 8, 8), 8);
    let expected = serde_json::to_vec(&run(&Ctx::new(), &s).resource).unwrap();
    for workers in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap();
        let r = pool.install(|| run(&Ctx::new(), &s));
        assert_eq!(serde_json::to_vec(&r.resource).unwrap(), expected);
    }
}

#[test]
fn thc_preparation_reconstructs_molecular_sources_and_actual_controls_independently() {
    for geom in ["H 0 0 0\nH 0 0 0.74", "Li 0 0 0\nH 0 0 1.6"] {
        for fock in ["dense", "direct", "df"] {
            for threshold in [1e-8, 0.05] {
                for bits in [3, 8, 64] {
                    super::thc_binding::reconstruct_thc(geom, fock, threshold, Some(bits));
                }
            }
        }
    }
}
pub(super) fn verify_native(
    ctx: &Ctx,
    row: &EncodingInfo,
    b: &factorized::thc::Evidence,
    p: qemicore_resource::encoding::uniform::Prepared,
) {
    let e =
        factorized::thc::preparation::run(ctx, b, factorized::uniform::Control::from_prepared(&p))
            .unwrap();
    let i = row
        .thc_preparation
        .as_ref()
        .unwrap()
        .enclosure
        .as_ref()
        .unwrap();
    assert_eq!(
        i.register.numerator,
        Some(p.angle().unwrap().numerator.to_string())
    );
    assert_eq!(
        i.register.failure.map(f64::to_bits),
        e.preparation().failure().map(f64::to_bits)
    );
    assert_eq!(
        i.register.success.map(f64::to_bits),
        e.preparation().success().map(f64::to_bits)
    );
    assert_eq!(
        i.failure_identity_ha.map(f64::to_bits),
        e.failure_identity_ha().map(f64::to_bits)
    );
    assert_eq!(
        i.preparation_upper_ha.to_bits(),
        e.preparation_upper_ha().to_bits()
    );
    assert_eq!(
        i.operator_norm_upper_ha.to_bits(),
        e.operator_norm_upper_ha().to_bits()
    );
}

#[test]
fn thc_preparation_unsupported_controls_refuse_without_implied_certificates() {
    let s = prepared(finite(small(), 3, 8, 8), 8);
    let mut disabled = s.clone();
    disabled
        .task
        .encoding
        .as_mut()
        .unwrap()
        .thc_rotation_precision = Some(false);
    assert!(canonical_spec(&disabled).is_err());
    let mut no_fit = s.clone();
    no_fit.task.encoding.as_mut().unwrap().thc = None;
    assert!(execute(&Ctx::new(), &no_fit).is_err());
    let mut dense = s.clone();
    dense.engine.cholesky_threshold = None;
    assert!(execute(&Ctx::new(), &dense).is_err());
    let mut allocated = s;
    allocated.task.encoding.as_mut().unwrap().joint_allocation = Some(true);
    assert!(execute(&Ctx::new(), &allocated).is_err());
}
