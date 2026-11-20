//! Public identity, complete native replay and standalone owned execution.
use super::*;
use crate::interaction::nuclear_energy::stencil::tests::request;
use qemicore_common::schema::job::{ConstraintSpec, OptSpec};

fn spec(method: &str, open: bool, provider: usize, limited: bool) -> JobSpec {
    let mut spec = request(method, open, provider);
    spec.task.prop = "optimize".into();
    spec.engine.opt = Some(OptSpec {
        max_cycles: Some(1),
        max_force: Some(if limited { 1e-12 } else { 10. }),
        rms_force: Some(if limited { 1e-12 } else { 10. }),
        ..Default::default()
    });
    spec
}

#[test]
fn canonical_controls_step_constraints_and_identity_are_stable() {
    let ctx = Ctx::new();
    let mut requested = spec("RHF", false, 0, false);
    requested.task.prop = "OPTIMIZE".into();
    requested.engine.opt.as_mut().unwrap().coordinates = Some("CARTESIAN".into());
    requested.engine.opt.as_mut().unwrap().constraints = Some(vec![ConstraintSpec {
        kind: "bond".into(),
        atoms: vec![1, 2],
        value: None,
    }]);
    let a = load(&ctx, &requested).unwrap();
    let b = load(&ctx, &a.spec).unwrap();
    assert_eq!(a.spec, b.spec);
    assert_eq!(
        a.spec.content_hash().unwrap(),
        b.spec.content_hash().unwrap()
    );
    assert_eq!(
        a.spec.task.step,
        Some(qemicore_scf::grad::numerical::DEFAULT_STEP)
    );
    assert!(
        a.spec
            .engine
            .opt
            .as_ref()
            .unwrap()
            .constraints
            .as_ref()
            .unwrap()[0]
            .value
            .is_some()
    );
    assert_eq!(a.resolved.constraints, b.resolved.constraints);
    let hash = a.spec.content_hash().unwrap();
    for change in 0..3 {
        let mut altered = a.spec.clone();
        match change {
            0 => altered.task.step = Some(altered.task.step.unwrap() * 2.),
            1 => altered.engine.opt.as_mut().unwrap().max_cycles = Some(2),
            _ => altered.engine.opt.as_mut().unwrap().max_force = Some(5.),
        }
        assert_ne!(
            load(&ctx, &altered).unwrap().spec.content_hash().unwrap(),
            hash
        );
    }
    let plan = crate::plan::plan_with_ctx(&ctx, &requested).unwrap();
    assert!(serde_json::to_string(&plan).unwrap().contains("optimize"));
}

#[test]
fn unsupported_and_oversized_optimization_controls_are_refused() {
    let ctx = Ctx::new();
    for invalid in [
        serde_json::json!({"coordinates":"internal"}),
        serde_json::json!({"verify":true}),
        serde_json::json!({"bonds":[]}),
        serde_json::json!({"follow":0}),
        serde_json::json!({"recompute_hessian":1}),
        serde_json::json!({"max_cycles":257}),
        serde_json::json!({"max_cycles":0}),
        serde_json::json!({"max_force":-1}),
        serde_json::json!({"constraints":[{"kind":"bond","atoms":[0,1]}]}),
        serde_json::json!({"constraints":[{"kind":"bond","atoms":[1,2,3,4,5]}]}),
    ] {
        let mut s = spec("RHF", false, 0, false);
        s.engine.opt = Some(serde_json::from_value(invalid).unwrap());
        assert!(load(&ctx, &s).is_err());
        assert_eq!(ctx.memory().used(), 0);
    }
    let mut s = spec("RHF", false, 0, false);
    s.engine.opt.as_mut().unwrap().constraints = Some(vec![
        ConstraintSpec {
            kind: "bond".into(),
            atoms: vec![1, 2],
            value: None,
        };
        385
    ]);
    assert!(load(&ctx, &s).is_err());
    s = spec("RHF", false, 0, false);
    s.task.step = Some(0.);
    assert!(load(&ctx, &s).is_err());
    s = spec("RHF", false, 0, false);
    s.task.prop = "energy".into();
    assert!(load(&ctx, &s).is_err());
}

#[test]
fn angular_target_roundtrips_do_not_drift_canonical_identity_or_native_controls() {
    let ctx = Ctx::new();
    for target in [None, Some(123.456)] {
        let mut s = spec("RHF", false, 0, false);
        s.mol.geom = "H 0 0 0\nH 0 0 1\nH 1 0 1\nH 1 1 1.2".into();
        s.mol.charge = 0;
        s.engine.opt.as_mut().unwrap().constraints = Some(vec![ConstraintSpec {
            kind: "dihedral".into(),
            atoms: vec![1, 2, 3, 4],
            value: target,
        }]);
        let first = load(&ctx, &s).unwrap();
        let expected = first.spec.content_hash().unwrap();
        if let Some(target) = target {
            assert_eq!(
                first
                    .spec
                    .engine
                    .opt
                    .as_ref()
                    .unwrap()
                    .constraints
                    .as_ref()
                    .unwrap()[0]
                    .value
                    .unwrap()
                    .to_bits(),
                target.to_bits()
            );
        }
        let mut next = first.spec.clone();
        for _ in 0..8 {
            let actual = load(&ctx, &next).unwrap();
            assert_eq!(actual.spec.content_hash().unwrap(), expected);
            assert_eq!(actual.resolved.constraints, first.resolved.constraints);
            next = actual.spec.clone();
        }
    }
}

#[test]
fn public_optimization_matches_native_owned_pipeline_for_every_recipe() {
    for provider in 0..3 {
        for (method, open) in [
            ("RHF", false),
            ("UHF", true),
            ("ROHF", true),
            ("MP2", false),
            ("MP2", true),
        ] {
            let ctx = Ctx::new();
            let s = spec(method, open, provider, true);
            let input = load(&ctx, &s).unwrap();
            let actual = crate::execute(&ctx, &s).unwrap();
            assert_eq!(actual.status, Status::Fail);
            assert_eq!(actual.error.as_ref().unwrap().code(), "OPT_NO_CONV");
            assert!(actual.diag.converged);
            let _comparison = ctx.reserve_memory(16 << 20).unwrap();
            run(&ctx, &input, |expected, _| {
                assert_eq!(actual.opt, expected.opt);
                assert_eq!(actual.gradient, expected.gradient);
                assert_eq!(actual.energy, expected.energy);
                assert_eq!(actual.props, expected.props);
                assert_eq!(actual.run.id, input.spec.content_hash().unwrap().short());
                Ok(())
            })
            .unwrap();
            let text = serde_json::to_string(&actual).unwrap();
            let restored: CalcResult = serde_json::from_str(&text).unwrap();
            assert_eq!(restored.opt, actual.opt);
        }
    }
}

#[test]
fn public_constrained_final_outputs_preserve_exact_final_geometry() {
    let ctx = Ctx::new();
    let mut s = spec("RHF", false, 2, false);
    s.engine.opt.as_mut().unwrap().constraints = Some(vec![ConstraintSpec {
        kind: "bond".into(),
        atoms: vec![1, 2],
        value: Some(0.95),
    }]);
    s.task.molden = true;
    s.task.cubes = vec!["density".into()];
    s.task.charges = Some("chelpg".into());
    let (actual, outputs) = crate::interaction::execute_with_exports(&ctx, &s).unwrap();
    assert_eq!(actual.status, Status::Warn, "{:?}", actual.error);
    let block = actual.opt.as_ref().unwrap();
    let journal = block.retained.as_ref().unwrap();
    assert!(block.converged);
    assert_eq!(block.cycles, 0);
    assert_ne!(journal.request.start, journal.evaluations[0].geometry);
    assert_eq!(
        block.geometry,
        journal.evaluations[0].geometry.positions_bohr
    );
    assert_eq!(outputs.cubes.len(), 1);
    assert!(outputs.molden.is_some());
    assert_eq!(
        journal.artifacts_hash,
        exports::hash_parts(&ctx, &outputs.cubes, outputs.molden.as_deref()).unwrap()
    );
    assert_eq!(
        journal.final_payload_hash,
        wire::final_payload_hash(&ctx, &actual).unwrap()
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn full_cache_replay_rejects_rebound_trajectory_and_final_payload_corruption() {
    use crate::store::{
        CacheKey, ResultStore, SqliteStore, Verification, execute_cached, execute_cached_verified,
    };
    use qemicore_common::schema::cache::AuditOutcome;
    let ctx = Ctx::new();
    let s = spec("MP2", false, 2, false);
    let mut store = SqliteStore::in_memory().unwrap();
    let original = execute_cached(&ctx, &s, Some(&mut store)).unwrap();
    assert_ne!(original.status, Status::Fail, "{:?}", original.error);
    assert_eq!(original.run.memory_limit_bytes, ctx.memory().limit());
    let hit = execute_cached(&ctx, &s, Some(&mut store)).unwrap();
    assert!(hit.run.cached);
    assert_eq!(original.opt, hit.opt);
    let key = CacheKey::of(&s).unwrap();
    let _copies = ctx.reserve_memory(16 << 20).unwrap();
    for change in 0..4 {
        let mut corrupt = original.clone();
        match change {
            0 => {
                corrupt
                    .opt
                    .as_mut()
                    .unwrap()
                    .retained
                    .as_mut()
                    .unwrap()
                    .evaluations[0]
                    .energy
                    .total += 0.1;
            }
            1 => corrupt.props.as_mut().unwrap().mulliken[0] += 0.1,
            2 => {
                corrupt
                    .gradient
                    .as_mut()
                    .unwrap()
                    .retained
                    .as_mut()
                    .unwrap()
                    .records[0]
                    .payload
                    .density_hash = "a".repeat(64);
            }
            _ => corrupt.opt.as_mut().unwrap().geometry[0][0] += 0.1,
        }
        // Rebind the changed displacement and gradient too: internally
        // consistent content hashes must not substitute for native replay.
        if change == 2 {
            let gradient = corrupt.gradient.as_mut().unwrap();
            let row = &mut gradient.retained.as_mut().unwrap().records[0];
            row.hash = crate::interaction::resource::digest::hash(
                &ctx,
                &row.payload,
                "retained-nuclear-wire-displacement/1",
            )
            .unwrap();
            let hash =
                crate::interaction::nuclear_energy::stencil::wire::report_hash(&ctx, gradient)
                    .unwrap();
            gradient.retained.as_mut().unwrap().report_hash = hash;
        }
        let hash = wire::final_payload_hash(&ctx, &corrupt).unwrap();
        corrupt
            .opt
            .as_mut()
            .unwrap()
            .retained
            .as_mut()
            .unwrap()
            .final_payload_hash = hash;
        let hash = wire::report_hash(&ctx, corrupt.opt.as_ref().unwrap()).unwrap();
        corrupt
            .opt
            .as_mut()
            .unwrap()
            .retained
            .as_mut()
            .unwrap()
            .report_hash = hash;
        store.record(&key, &corrupt, None).unwrap();
        let repaired = execute_cached(&ctx, &s, Some(&mut store)).unwrap();
        assert!(!repaired.run.cached);
        assert_eq!(repaired.opt, original.opt);
        assert_eq!(repaired.props, original.props);
        assert_eq!(repaired.gradient, original.gradient);
        store.record(&key, &corrupt, None).unwrap();
        let audited =
            execute_cached_verified(&ctx, &s, &mut store, Verification::default()).unwrap();
        assert_eq!(audited.cache_audit.unwrap().outcome, AuditOutcome::Mismatch);
        assert_eq!(store.lookup(&key).unwrap().unwrap().opt, corrupt.opt);
    }
}

#[test]
fn cycle_limited_cache_entries_are_recomputed_not_successful_hits() {
    use crate::store::{SqliteStore, execute_cached};
    let ctx = Ctx::new();
    let s = spec("RHF", false, 0, true);
    let mut store = SqliteStore::in_memory().unwrap();
    for _ in 0..2 {
        let result = execute_cached(&ctx, &s, Some(&mut store)).unwrap();
        assert_eq!(result.status, Status::Fail);
        assert_eq!(result.error.unwrap().code(), "OPT_NO_CONV");
        assert!(result.opt.is_some());
        assert!(!result.run.cached);
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn public_whole_peak_exact_short_and_held_admission() {
    let s = spec("RHF", false, 0, false);
    let total = {
        let ctx = Ctx::new();
        load(&ctx, &s).unwrap().total_bytes().unwrap()
    };
    for (short, hold) in [(0, 0), (1, 0), (0, 1)] {
        let ctx = Ctx::new().with_memory_limit(total - short);
        let guard = (hold > 0).then(|| ctx.reserve_memory(hold).unwrap());
        let actual = crate::execute(&ctx, &s);
        if short + hold == 0 {
            let actual = actual.unwrap();
            assert_ne!(actual.status, Status::Fail, "{:?}", actual.error);
        } else {
            let code = match actual {
                Ok(result) => result.error.unwrap().code(),
                Err(error) => error.code(),
            };
            assert_eq!(code, "MEM_EXCEEDED");
        }
        drop(guard);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn live_public_cancellation_releases_optimization_and_cache_owners() {
    use qemicore_common::ctx::{Detail, Progress, ProgressSink};
    use std::sync::Arc;
    struct Cancel(Ctx);
    impl ProgressSink for Cancel {
        fn emit(&self, progress: &Progress) {
            if matches!(progress.detail, Detail::ScfIteration { .. }) {
                self.0.cancel_token().cancel();
            }
        }
    }
    for cached in [false, true] {
        let root = Ctx::new();
        let work = root.clone().with_progress(Arc::new(Cancel(root.clone())));
        let s = spec("RHF", false, 0, false);
        let outcome = if cached {
            let mut store = crate::store::SqliteStore::in_memory().unwrap();
            crate::store::execute_cached(&work, &s, Some(&mut store))
        } else {
            crate::execute(&work, &s)
        };
        let code = match outcome {
            Ok(result) => result.error.unwrap().code(),
            Err(error) => error.code(),
        };
        assert_eq!(code, "CANCELLED");
        assert_eq!(root.memory().used(), 0);
    }
}
