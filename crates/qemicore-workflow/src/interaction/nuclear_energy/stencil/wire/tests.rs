//! Actual native wire fixtures and adversarial internally rebound records.
use super::super::{quote, run, tests::request};
use super::*;
use crate::interaction::{PARSER_BYTES, execute, load};
use qemicore_common::schema::job::JobSpec;
use serde_json::{Value, json};

fn primary(spec: &JobSpec) -> Box<CalcResult> {
    let result = Box::new(execute(&Ctx::new(), spec).unwrap());
    assert_ne!(result.status, Status::Fail, "{:?}", result.error);
    result
}

fn rebind(ctx: &Ctx, block: &mut GradientBlock) {
    for row in &mut block.retained.as_mut().unwrap().records {
        row.hash = digest::hash(ctx, &row.payload, RECORD).unwrap();
    }
    let hash = report_hash(ctx, block).unwrap();
    block.retained.as_mut().unwrap().report_hash = hash;
}

#[test]
fn public_cache_replays_self_consistently_rebound_records_and_preserves_audit_evidence() {
    use crate::store::{
        CacheKey, ResultStore, SqliteStore, Verification, execute_cached, execute_cached_verified,
    };
    use qemicore_common::schema::cache::AuditOutcome;
    let ctx = Ctx::new();
    let mut spec = request("MP2", false, 2);
    spec.task.prop = "gradient".into();
    let base = primary(&spec);
    let input = load(&ctx, &spec).unwrap();
    let mut corrupt: Box<CalcResult> = serde_json::from_str(&base.to_json().unwrap()).unwrap();
    let gradient = corrupt.gradient.as_mut().unwrap();
    gradient.retained.as_mut().unwrap().records[0]
        .payload
        .density_hash = "a".repeat(64);
    rebind(&ctx, gradient);
    // Structural validation is deliberately insufficient to establish origin.
    check(&ctx, &input, &corrupt, corrupt.gradient.as_ref().unwrap()).unwrap();
    drop(input);
    let key = CacheKey::of(&spec).unwrap();
    let mut store = SqliteStore::in_memory().unwrap();
    store.record(&key, &corrupt, None).unwrap();
    let repaired = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
    assert!(!repaired.run.cached);
    assert_eq!(repaired.gradient, base.gradient);
    store.record(&key, &corrupt, None).unwrap();
    let audit = execute_cached_verified(&ctx, &spec, &mut store, Verification::default()).unwrap();
    assert_eq!(audit.cache_audit.unwrap().outcome, AuditOutcome::Mismatch);
    assert_eq!(
        store.lookup(&key).unwrap().unwrap().gradient,
        corrupt.gradient
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn actual_native_wire_roundtrips_all_providers_and_reference_flavours() {
    for provider in 0..3 {
        for (method, open) in [
            ("RHF", false),
            ("UHF", true),
            ("ROHF", true),
            ("MP2", false),
            ("MP2", true),
        ] {
            let ctx = Ctx::new();
            let spec = request(method, open, provider);
            let primary = primary(&spec);
            let input = load(&ctx, &spec).unwrap();
            let native = run(&ctx, &input, 0.001).unwrap();
            let before = native.journal.gradient.clone();
            let bound = bind(&ctx, &primary, native).unwrap();
            let price = quote(&ctx, &input).unwrap();
            let _copy = ctx.reserve_memory(price.retained).unwrap();
            let encoded = serde_json::to_vec(&bound.block).unwrap();
            let restored: GradientBlock = serde_json::from_slice(&encoded).unwrap();
            assert_eq!(serde_json::to_vec(&restored).unwrap(), encoded);
            let checked = check(&ctx, &input, &primary, &restored).unwrap();
            assert!(
                checked
                    .matches_native(&ctx, &input, &primary, &bound.block)
                    .unwrap()
            );
            assert_eq!(
                before
                    .components
                    .iter()
                    .map(|v| v.map(f64::to_bits))
                    .collect::<Vec<_>>(),
                restored
                    .components
                    .iter()
                    .map(|v| v.map(f64::to_bits))
                    .collect::<Vec<_>>()
            );
            assert_eq!(before.step.to_bits(), restored.step.unwrap().to_bits());
            assert!(
                restored.retained.as_ref().unwrap().records.iter().all(|r| r
                    .payload
                    .source
                    .properties
                    .is_none())
            );
        }
    }
}

#[test]
fn native_frozen_core_and_fno_wire_controls_survive_and_rebound_changes_are_refused() {
    for provider in 0..2 {
        let ctx = Ctx::new();
        let mut spec = request("MP2", false, provider);
        spec.mol.geom = "O 0 0 0\nH 0 -0.757 0.587\nH 0 0.757 0.587".into();
        spec.mol.charge = 0;
        spec.method.frozen_core = Some(qemicore_common::schema::job::FrozenCoreSpec::Count(1));
        spec.method.fno_threshold = Some(1e-3);
        if let Some(InteractionSpec::Thc { rank, .. }) = &mut spec.engine.interaction {
            *rank = 28;
        }
        let primary = primary(&spec);
        let input = load(&ctx, &spec).unwrap();
        let bound = bind(&ctx, &primary, run(&ctx, &input, 0.001).unwrap()).unwrap();
        check(&ctx, &input, &primary, &bound.block).unwrap();
        let _copy = ctx
            .reserve_memory(quote(&ctx, &input).unwrap().retained)
            .unwrap();
        for kind in 0..3 {
            let mut changed = bound.block.clone();
            let fno = changed.retained.as_mut().unwrap().records[0]
                .payload
                .correlation
                .as_mut()
                .unwrap()
                .fno
                .as_mut()
                .unwrap();
            match kind {
                0 => fno.threshold *= 2.,
                1 => fno.kept = usize::MAX,
                _ => fno.correction = f64::NAN,
            }
            rebind(&ctx, &mut changed);
            assert!(check(&ctx, &input, &primary, &changed).is_err());
        }
    }
}

#[test]
fn rebound_shape_geometry_recipe_and_arithmetic_corruption_are_refused() {
    let ctx = Ctx::new();
    let spec = request("MP2", false, 2);
    let primary = primary(&spec);
    let input = load(&ctx, &spec).unwrap();
    let bound = bind(&ctx, &primary, run(&ctx, &input, 0.001).unwrap()).unwrap();
    let _copies = ctx
        .reserve_memory(quote(&ctx, &input).unwrap().retained)
        .unwrap();
    for (pointer, replacement) in [
        ("/method", json!("analytic")),
        ("/step", json!(0.0)),
        ("/components/0/0", json!(1.0)),
        ("/net/0", json!(1.0)),
        ("/max_component", json!(100.0)),
        ("/retained/convention", json!("different")),
        ("/retained/limitations", json!("certified")),
        ("/retained/primary_request_hash", json!("0".repeat(64))),
        ("/retained/primary_payload_hash", json!("0".repeat(64))),
        ("/retained/primary_geometry/charge", json!(-3)),
        ("/retained/records/0/payload/atom", json!(1)),
        ("/retained/records/0/payload/axis", json!(3)),
        ("/retained/records/0/payload/positive", json!(false)),
        (
            "/retained/records/0/payload/geometry/atomic_numbers/0",
            json!(1),
        ),
        (
            "/retained/records/0/payload/geometry/positions_bohr/0/0",
            json!(0.0),
        ),
        (
            "/retained/records/0/payload/geometry/positions_bohr/1/1",
            json!(0.01),
        ),
        ("/retained/records/0/payload/energy/total", json!(0.0)),
        (
            "/retained/records/0/payload/diagnostics/converged",
            json!(false),
        ),
        (
            "/retained/records/0/payload/diagnostics/iterations",
            json!(1000),
        ),
        (
            "/retained/records/0/payload/reference",
            json!("restricted-other"),
        ),
        ("/retained/records/0/payload/density_hash", json!("short")),
        (
            "/retained/records/0/payload/source/request/rank",
            json!(100),
        ),
        ("/retained/records/0/payload/source/source_rank", json!(100)),
        (
            "/retained/records/0/payload/source/thc/loss_history",
            json!(vec![0.; 10_002]),
        ),
        (
            "/retained/records/0/payload/correlation/frozen_core",
            json!(1),
        ),
    ] {
        let mut value = serde_json::to_value(&bound.block).unwrap();
        *value
            .pointer_mut(pointer)
            .unwrap_or_else(|| panic!("missing fixture pointer {pointer}")) = replacement;
        let mut changed: GradientBlock = serde_json::from_value(value).unwrap();
        rebind(&ctx, &mut changed);
        assert!(
            check(&ctx, &input, &primary, &changed).is_err(),
            "{pointer}"
        );
    }
    check_typed_corruptions(&ctx, &input, &primary, &bound.block);
}

fn check_typed_corruptions(
    ctx: &Ctx,
    input: &Input<'_>,
    primary: &CalcResult,
    block: &GradientBlock,
) {
    for kind in 0..6 {
        let mut changed = block.clone();
        let j = changed.retained.as_mut().unwrap();
        match kind {
            0 => {
                j.records.pop();
            }
            1 => {
                j.records.swap(0, 1);
            }
            2 => j.records[0].payload.geometry.positions_bohr.clear(),
            3 => j.records[0].payload.energy.scf = f64::NAN,
            4 => j.records[0].payload.diagnostics.homo = Some(f64::INFINITY),
            _ => {
                j.records[0].payload.source.properties = primary
                    .factorization
                    .as_ref()
                    .unwrap()
                    .interaction
                    .as_ref()
                    .unwrap()
                    .properties
                    .clone();
            }
        }
        rebind(ctx, &mut changed);
        assert!(check(ctx, input, primary, &changed).is_err(), "kind {kind}");
    }
}

#[test]
fn self_consistent_scientific_changes_still_fail_independent_native_comparison() {
    let ctx = Ctx::new();
    let spec = request("MP2", false, 2);
    let primary = primary(&spec);
    let input = load(&ctx, &spec).unwrap();
    let first = bind(&ctx, &primary, run(&ctx, &input, 0.001).unwrap()).unwrap();
    let fresh = bind(&ctx, &primary, run(&ctx, &input, 0.001).unwrap()).unwrap();
    let _copy = ctx
        .reserve_memory(quote(&ctx, &input).unwrap().retained)
        .unwrap();
    for kind in 0..3 {
        let mut changed = first.block.clone();
        let p = &mut changed.retained.as_mut().unwrap().records[0].payload;
        match kind {
            0 => p.source.basis_hash = "0".repeat(64),
            1 => p.density_hash = "1".repeat(64),
            _ => p.correlation.as_mut().unwrap().same_spin += 0.01,
        }
        rebind(&ctx, &mut changed);
        let checked = check(&ctx, &input, &primary, &changed).unwrap();
        assert!(
            !checked
                .matches_native(&ctx, &input, &primary, &fresh.block)
                .unwrap()
        );
    }
}

#[test]
fn conversion_keeps_the_journal_quota_and_invalid_primary_or_cancellation_releases_it() {
    let spec = request("RHF", false, 0);
    let primary = primary(&spec);
    let price = {
        let ctx = Ctx::new();
        let input = load(&ctx, &spec).unwrap();
        quote(&ctx, &input).unwrap()
    };
    let ctx = Ctx::new().with_memory_limit(PARSER_BYTES + price.retained + price.energy);
    let input = load(&ctx, &spec).unwrap();
    let owned = run(&ctx, &input, 0.001).unwrap();
    assert_eq!(ctx.memory().used(), PARSER_BYTES + price.retained);
    let bound = bind(&ctx, &primary, owned).unwrap();
    assert_eq!(ctx.memory().used(), PARSER_BYTES + price.retained);
    check(&ctx, &input, &primary, &bound.block).unwrap();
    drop(input);
    assert_eq!(ctx.memory().used(), price.retained);
    assert_eq!(bound.block.retained.as_ref().unwrap().records.len(), 12);
    drop(bound);
    assert_eq!(ctx.memory().used(), 0);
    let input = load(&ctx, &spec).unwrap();
    for kind in 0..3 {
        let mut bad = Box::new((*primary).clone());
        match kind {
            0 => bad.run.id = "wrong-id".into(),
            1 => bad.status = Status::Fail,
            _ => bad.diag.converged = false,
        }
        assert!(bind(&ctx, &bad, run(&ctx, &input, 0.001).unwrap()).is_err());
        assert_eq!(ctx.memory().used(), PARSER_BYTES);
    }
    let owned = run(&ctx, &input, 0.001).unwrap();
    ctx.cancel_token().cancel();
    assert_eq!(
        bind(&ctx, &primary, owned).err().unwrap().code(),
        "CANCELLED"
    );
    assert_eq!(ctx.memory().used(), PARSER_BYTES);
    drop(input);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn primary_energy_changes_and_cancelled_checks_cannot_reuse_a_bound_stencil() {
    let ctx = Ctx::new();
    let spec = request("RHF", false, 0);
    let mut primary = primary(&spec);
    let input = load(&ctx, &spec).unwrap();
    let bound = bind(&ctx, &primary, run(&ctx, &input, 0.001).unwrap()).unwrap();
    primary.energy.total += 0.25;
    assert!(check(&ctx, &input, &primary, &bound.block).is_err());
    ctx.cancel_token().cancel();
    assert_eq!(
        check(&ctx, &input, &primary, &bound.block)
            .err()
            .unwrap()
            .code(),
        "CANCELLED"
    );
}

#[test]
fn legacy_gradients_remain_unchanged_and_ordinary_jobs_refuse_retained_metadata() {
    let old = json!({"components":[[0.0,0.0,1.0]],"method":"finite-difference","step":0.001,"max_component":1.0,"net":[0.0,0.0,1.0]});
    let restored: GradientBlock = serde_json::from_value(old.clone()).unwrap();
    assert!(restored.retained.is_none());
    assert_eq!(serde_json::to_value(&restored).unwrap(), old);
    let mut extended = old.clone();
    extended["future_field"] = json!(true);
    assert_eq!(
        serde_json::to_value(serde_json::from_value::<GradientBlock>(extended).unwrap()).unwrap(),
        old
    );

    let ctx = Ctx::new();
    let spec = request("RHF", false, 0);
    let primary = primary(&spec);
    let input = load(&ctx, &spec).unwrap();
    let bound = bind(&ctx, &primary, run(&ctx, &input, 0.001).unwrap()).unwrap();
    let _copy = ctx
        .reserve_memory(quote(&ctx, &input).unwrap().retained)
        .unwrap();
    let mut ordinary = Box::new((*primary).clone());
    ordinary.factorization = None;
    let mut spec = spec;
    spec.engine.interaction = None;
    ordinary.gradient = Some(restored);
    assert!(crate::interaction::is_current(&ctx, &ordinary, None, &spec));
    ordinary.gradient = Some(bound.block.clone());
    assert!(!crate::interaction::is_current(
        &ctx, &ordinary, None, &spec
    ));
}

#[test]
fn complete_wire_payloads_are_thread_identical() {
    let mut previous: Option<Value> = None;
    for threads in [1, 3] {
        let actual = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let ctx = Ctx::new();
                let spec = request("MP2", false, 2);
                let primary = primary(&spec);
                let input = load(&ctx, &spec).unwrap();
                let bound = bind(&ctx, &primary, run(&ctx, &input, 0.001).unwrap()).unwrap();
                serde_json::to_value(&bound.block).unwrap()
            });
        if let Some(old) = &previous {
            assert_eq!(old, &actual);
        }
        previous = Some(actual);
    }
}
