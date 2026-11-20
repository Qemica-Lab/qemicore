//! Public import gates; original embedded geometry, no external parser/data.
use super::*;
use qemicore_common::schema::{cache::AuditOutcome, job::RespTopologySpec, result::Status};
use qemicore_workflow::store::{Verification, execute_cached_verified};

fn request() -> JobSpec {
    JobSpec::from_toml(include_str!("../../../doc/examples/resp-import-v3000.toml")).unwrap()
}

fn charges(result: &CalcResult) -> Vec<u64> {
    let Some(RespResult::Computed { data }) = &result.props.as_ref().unwrap().resp else {
        panic!("missing computed V3000 fit")
    };
    assert!(!data.stage_two_skipped);
    assert_eq!(
        data.topology.as_ref().unwrap().input.isotopes,
        [0, 0, 0, 0, 0, 2]
    );
    data.stage_two.charges.iter().map(|q| q.to_bits()).collect()
}

#[test]
fn v3000_example_canonicalizes_to_the_explicit_graph_and_keeps_geometry() {
    let raw = request();
    let canonical = canonical_spec(&raw).unwrap();
    let mut explicit = raw.clone();
    explicit.task.resp_import = None;
    explicit.task.resp_topology = Some(RespTopologySpec {
        bonds: vec![[0, 1, 1], [0, 2, 1], [0, 3, 1], [0, 4, 1], [1, 5, 1]],
        formal_charges: vec![0; 6],
        isotopes: vec![0, 0, 0, 0, 0, 2],
        max_search_nodes: None,
    });
    assert_eq!(canonical, canonical_spec(&explicit).unwrap());
    assert_eq!(canonical, canonical_spec(&canonical).unwrap());
    assert_eq!(
        CacheKey::of(&raw).unwrap(),
        CacheKey::of(&explicit).unwrap()
    );
    let json = JobSpec::from_json(&raw.to_json().unwrap()).unwrap();
    assert_eq!(canonical_spec(&json).unwrap(), canonical);
    let mut unnamed = raw.clone();
    unnamed.mol.format = None;
    assert_eq!(canonical_spec(&unnamed).unwrap().task, canonical.task);
    unnamed.mol.geom = unnamed
        .mol
        .geom
        .replace("V3000", "v3000")
        .replace("M  V30", "m  v30")
        .replace("M  END", "m  end");
    assert_eq!(canonical_spec(&unnamed).unwrap().task, canonical.task);
    let ctx = Ctx::new().with_memory_limit(128 << 20);
    let actual = execute(&ctx, &raw).unwrap();
    let other = execute(&ctx, &explicit).unwrap();
    assert_ne!(actual.status, Status::Fail, "{:?}", actual.error);
    assert_eq!(actual.energy, other.energy);
    assert_eq!(actual.props, other.props);
    assert_eq!(charges(&actual), charges(&other));
    let mut geometry_only = raw;
    geometry_only.task.charges = None;
    geometry_only.task.resp_import = None;
    assert_eq!(execute(&ctx, &geometry_only).unwrap().energy, actual.energy);
    assert!(
        qemicore_common::report::markdown::render(&actual)
            .unwrap()
            .contains("Stage-two charges are final")
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn v3000_import_keeps_thread_bits_and_rejects_stale_graph_cache_payloads() {
    let raw = request();
    let ctx = Ctx::new();
    let mut store = SqliteStore::in_memory().unwrap();
    let fresh = execute_cached(&ctx, &raw, Some(&mut store)).unwrap();
    let bits = charges(&fresh);
    for threads in [1, 3] {
        let actual = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| execute(&ctx, &raw).unwrap());
        assert_eq!(charges(&actual), bits);
        assert_eq!(actual.props, fresh.props);
    }
    assert!(
        execute_cached(&ctx, &raw, Some(&mut store))
            .unwrap()
            .run
            .cached
    );
    let audit = execute_cached_verified(&ctx, &raw, &mut store, Verification::default()).unwrap();
    assert_eq!(audit.cache_audit.unwrap().outcome, AuditOutcome::Matched);
    let mut stale = fresh.clone();
    let Some(RespResult::Computed { data }) = &mut stale.props.as_mut().unwrap().resp else {
        panic!("missing fit")
    };
    data.topology.as_mut().unwrap().input.isotopes[5] = 0;
    store
        .record(&CacheKey::of(&raw).unwrap(), &stale, None)
        .unwrap();
    let recomputed = execute_cached(&ctx, &raw, Some(&mut store)).unwrap();
    assert!(!recomputed.run.cached);
    assert_eq!(recomputed.props, fresh.props);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn v3000_unrepresented_chemistry_and_inconsistent_labels_fail_before_cache() {
    let raw = request();
    let mut store = SqliteStore::in_memory().unwrap();
    for (from, to) in [
        ("CHG=0", "CHG=0 CFG=1"),
        ("20 1 5 91", "20 9 5 91"),
        ("20 1 5 91", "20 1 5 999"),
        ("SS=2", "SS=2.5"),
        ("CHG=0", "CHG=1"),
        ("M  V30 END CTAB", "M  V30 BEGIN SGROUP"),
    ] {
        let mut bad = raw.clone();
        bad.mol.geom = bad.mol.geom.replace(from, to);
        assert_ne!(bad.mol.geom, raw.mol.geom);
        assert!(canonical_spec(&bad).is_err(), "{from} -> {to}");
        assert!(CacheKey::of(&bad).is_err());
        assert!(execute_cached(&Ctx::new(), &bad, Some(&mut store)).is_err());
    }
    let mut bad = raw;
    bad.task.resp_import.as_mut().unwrap().isotopes[5] = 0;
    assert!(canonical_spec(&bad).is_err());
}
