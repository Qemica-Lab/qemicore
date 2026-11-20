use super::ks::{atom, passed};
use super::*;
use qemicore_workflow::store::{self, CacheKey, ResultStore, SqliteStore, Verification};

#[test]
fn native_replay_checks_every_hf_shared_frequency_layer_for_both_ks_families() {
    for restricted in [true, false] {
        super::cache::check_native_replay(&atom(restricted), passed);
    }
}

#[test]
fn replay_refuses_forged_ks_metadata_density_diagnostics_and_cross_family_payloads() {
    let ctx = Ctx::new();
    let spec = atom(false);
    let key = CacheKey::of(&spec).unwrap();
    let mut db = SqliteStore::in_memory().unwrap();
    let clean = store::execute_cached(&ctx, &spec, Some(&mut db)).unwrap();
    passed(&clean);
    let document = serde_json::to_value(&clean).unwrap();
    for (path, value) in [
        ("/ecp/plan/ks/functional_hash", json!("wrong")),
        ("/ecp/plan/ks/level_shift", json!(0.2)),
        ("/ecp/ks/xc_energy", json!(0.)),
        ("/ecp/ks/integrated_electrons", json!(11.)),
        (
            "/ecp/frequencies/harmonic/kohn_sham/functional",
            json!("SVWN"),
        ),
        (
            "/ecp/frequencies/harmonic/kohn_sham/exact_exchange",
            json!(0.),
        ),
        ("/ecp/frequencies/harmonic/kohn_sham/grid/radial", json!(90)),
        ("/ecp/frequencies/harmonic/kohn_sham/grid_points", json!(1)),
        (
            "/ecp/frequencies/harmonic/kohn_sham/residual_convention",
            json!("hf"),
        ),
        ("/ecp/frequencies/harmonic/mixed_xc_evaluations", json!(6)),
        ("/ecp/frequencies/harmonic/kohn_sham", Value::Null),
    ] {
        let mut forged = document.clone();
        *forged.pointer_mut(path).unwrap() = value;
        db.record(&key, &serde_json::from_value(forged).unwrap(), None)
            .unwrap();
        let fresh = store::execute_cached(&ctx, &spec, Some(&mut db)).unwrap();
        passed(&fresh);
        assert!(!fresh.run.cached, "{path}");
        assert_eq!(fresh.ecp, clean.ecp);
    }
    let mut hf = spec.clone();
    hf.method.method = "ECP-UHF".into();
    hf.method.functional.clear();
    hf.engine.grid = None;
    let other = execute(&ctx, &hf).unwrap();
    super::passed(&other);
    let mut forged = clean.clone();
    forged.ecp.as_mut().unwrap().frequencies = other.ecp.unwrap().frequencies;
    db.record(&key, &forged, None).unwrap();
    let audit =
        store::execute_cached_verified(&ctx, &spec, &mut db, Verification::default()).unwrap();
    assert_eq!(audit.status, Status::Fail);
    assert_eq!(db.lookup(&key).unwrap().unwrap().ecp, forged.ecp);
    let fresh = store::execute_cached(&ctx, &spec, Some(&mut db)).unwrap();
    passed(&fresh);
    assert!(!fresh.run.cached);
    assert_eq!(fresh.ecp, clean.ecp);
    assert_eq!(ctx.memory().used(), 0);
}
