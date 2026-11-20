use super::*;
use qemicore_common::schema::cache::AuditOutcome;
use qemicore_workflow::store::{self, CacheKey, ResultStore, SqliteStore, Verification};

#[test]
fn native_replay_checks_every_frequency_layer_and_audits_without_overwriting() {
    check_native_replay(&atom(), passed);
}

pub(super) fn check_native_replay(spec: &JobSpec, passed: fn(&CalcResult)) {
    let ctx = Ctx::new();
    let key = CacheKey::of(spec).unwrap();
    let mut db = SqliteStore::in_memory().unwrap();
    let clean = store::execute_cached(&ctx, spec, Some(&mut db)).unwrap();
    passed(&clean);
    assert!(
        store::execute_cached(&ctx, spec, Some(&mut db))
            .unwrap()
            .run
            .cached
    );
    let document = serde_json::to_value(&clean).unwrap();
    for (path, value) in [
        ("/ecp/plan/identity/convention", json!("wrong-family/1")),
        ("/ecp/frequencies/harmonic/reference", json!("wrong-family")),
        (
            "/ecp/frequencies/harmonic/algorithm",
            json!("wrong-family/1"),
        ),
        (
            "/ecp/frequencies/harmonic/reference_max_iterations",
            json!(1),
        ),
        ("/ecp/plan/frequencies/masses_u/0", json!(11.)),
        ("/ecp/plan/frequencies/native_required_bytes", json!(1)),
        (
            "/ecp/frequencies/harmonic/hessian_hartree_per_bohr2/0/0",
            json!(0.1),
        ),
        (
            "/ecp/frequencies/harmonic/normal_modes/masses_u/0",
            json!(11.),
        ),
        ("/ecp/frequencies/harmonic/response_residuals/0", json!(0.1)),
        ("/ecp/frequencies/mixed_tolerance", json!(1e-5)),
        ("/ecp/frequencies/energy_consistency_change", json!(0.01)),
        (
            "/ecp/frequencies/directional_refinement/0/0/derivative/terms/0/change",
            json!(0.001),
        ),
        (
            "/ecp/frequencies/mixed_refinement/0/sites/0/mixed/terms/0/change",
            json!(0.001),
        ),
        (
            "/ecp/frequencies/mixed_refinement/0/sites/0/first/1/net",
            json!(0.001),
        ),
        (
            "/ecp/frequencies/mixed_refinement/0/coordinates/0",
            json!(2),
        ),
        ("/ecp/frequencies", Value::Null),
    ] {
        let mut altered = document.clone();
        *altered.pointer_mut(path).unwrap() = value;
        db.record(&key, &serde_json::from_value(altered).unwrap(), None)
            .unwrap();
        let fresh = store::execute_cached(&ctx, spec, Some(&mut db)).unwrap();
        passed(&fresh);
        assert!(!fresh.run.cached, "{path}");
        assert_eq!(fresh.ecp, clean.ecp);
        assert_eq!(ctx.memory().used(), 0);
    }
    let mut altered = clean.clone();
    altered
        .ecp
        .as_mut()
        .unwrap()
        .frequencies
        .as_mut()
        .unwrap()
        .gradient_consistency_change = 1.;
    db.record(&key, &altered, None).unwrap();
    let audit =
        store::execute_cached_verified(&ctx, spec, &mut db, Verification::default()).unwrap();
    assert_eq!(audit.status, Status::Fail);
    assert_eq!(audit.cache_audit.unwrap().outcome, AuditOutcome::Mismatch);
    assert_eq!(db.lookup(&key).unwrap().unwrap().ecp, altered.ecp);
    assert_eq!(ctx.memory().used(), 0);
}
