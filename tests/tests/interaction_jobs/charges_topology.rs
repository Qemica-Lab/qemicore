//! Native topology/import semantics remain attached to retained SCF densities.
use super::*;
use qemicore_common::schema::job::RespImportSpec;
use qemicore_common::schema::result::RespResult;
use std::fmt::Write as _;

const MOL2: &str = "@<TRIPOS>MOLECULE\nmethanol\n6 5 0 0 0\nSMALL\nNO_CHARGES\n@<TRIPOS>ATOM\n10 C1 0 0 0 C.3\n20 O1 1.43 0 0 O.3\n30 H1 -0.36 1.03 0 H\n40 H2 -0.36 -0.515 0.892 H\n50 H3 -0.36 -0.515 -0.892 H\n60 H4 1.75 0.90 0 H\n@<TRIPOS>BOND\n1 10 20 1\n2 10 30 1\n3 10 40 1\n4 10 50 1\n5 20 60 1\n";

fn sdf() -> String {
    let mut text = "water\nqemicore\nfixture\n  3  2  0  0  0  0  0  0  0  0999 V2000\n".to_owned();
    for (s, x, y, z) in [
        ("O", 0.0, 0.0, 0.0),
        ("H", 0.7586, 0.0, 0.5043),
        ("H", -0.7586, 0.0, 0.5043),
    ] {
        writeln!(
            text,
            "{x:10.4}{y:10.4}{z:10.4} {s:<3} 0  0  0  0  0  0  0  0  0  0  0  0"
        )
        .unwrap();
    }
    text + "  1  2  1  0  0  0  0\n  1  3  1  0  0  0  0\nM  ISO  1   2   2\nM  END\n"
}

pub(super) fn request(mol2: bool) -> JobSpec {
    let mut spec = job(&spectral(0.02), "HF", false);
    spec.mol.geom = if mol2 { MOL2.into() } else { sdf() };
    spec.mol.format = Some(if mol2 { "mol2" } else { "sdf" }.into());
    spec.task.charges = Some("resp-two-stage".into());
    spec.task.resp_import = Some(RespImportSpec::default());
    spec
}

#[test]
fn retained_imports_match_explicit_labelled_topology_and_native_density_replay() {
    for mol2 in [false, true] {
        let raw = request(mol2);
        let canonical = canonical_spec(&raw).unwrap();
        assert!(canonical.task.resp_import.is_none());
        assert_eq!(
            CacheKey::of(&raw).unwrap(),
            CacheKey::of(&canonical).unwrap()
        );
        let actual = run(&Ctx::new(), &raw);
        assert_eq!(actual.props, run(&Ctx::new(), &canonical).props);
        oracle::verify(&canonical, &actual);
        let Some(RespResult::Computed { data }) = &actual.props.as_ref().unwrap().resp else {
            panic!("computed imported fit")
        };
        assert_eq!(data.stage_two_skipped, !mol2);
        assert_eq!(
            data.topology.as_ref().unwrap().input,
            canonical.task.resp_topology.unwrap()
        );
        if !mol2 {
            assert_eq!(data.topology.as_ref().unwrap().input.isotopes, [0, 2, 0]);
        }
        let mut store = SqliteStore::in_memory().unwrap();
        store
            .record(&CacheKey::of(&raw).unwrap(), &actual, None)
            .unwrap();
        assert!(
            execute_cached(&Ctx::new(), &raw, Some(&mut store))
                .unwrap()
                .run
                .cached
        );
    }
}

#[test]
fn topology_search_refusal_keeps_energy_other_properties_and_a_bound_cache_diagnostic() {
    let mut spec = request(true);
    spec.task.resp_import.as_mut().unwrap().max_search_nodes = Some(1);
    let ctx = Ctx::new();
    let actual = run(&ctx, &spec);
    let props = actual.props.as_ref().unwrap();
    assert!(props.resp.is_none());
    assert!(props.dipole.is_some());
    let failures = &actual
        .factorization
        .as_ref()
        .unwrap()
        .interaction
        .as_ref()
        .unwrap()
        .properties
        .as_ref()
        .unwrap()
        .failures;
    assert_eq!(failures.len(), 1);
    assert_eq!(failures[0].property, "resp");
    assert_eq!(failures[0].error.code(), "NUMERIC");
    assert!(
        actual
            .warnings
            .iter()
            .any(|w| w.code == "RETAINED_PROPERTY_UNAVAILABLE")
    );
    let mut plain = spec.clone();
    plain.task.charges = None;
    plain.task.resp_import = None;
    assert_eq!(run(&ctx, &plain).energy, actual.energy);
    let mut store = SqliteStore::in_memory().unwrap();
    store
        .record(&CacheKey::of(&spec).unwrap(), &actual, None)
        .unwrap();
    assert!(
        execute_cached(&ctx, &spec, Some(&mut store))
            .unwrap()
            .run
            .cached
    );
    let audit = execute_cached_verified(&ctx, &spec, &mut store, Verification::default()).unwrap();
    assert_eq!(
        audit.cache_audit.unwrap().outcome,
        qemicore_common::schema::cache::AuditOutcome::Matched
    );
}

#[test]
fn v3000_import_preserves_both_native_providers_and_complete_cache_audit() {
    let example =
        JobSpec::from_toml(include_str!("../../../doc/examples/resp-import-v3000.toml")).unwrap();
    for model in [spectral(0.02), thc(6)] {
        let mut raw = job(&model, "RHF", false);
        raw.mol = example.mol.clone();
        raw.task = example.task.clone();
        let canonical = canonical_spec(&raw).unwrap();
        assert!(canonical.task.resp_import.is_none());
        assert_eq!(
            CacheKey::of(&raw).unwrap(),
            CacheKey::of(&canonical).unwrap()
        );
        let ctx = Ctx::new();
        let actual = run(&ctx, &raw);
        oracle::verify(&canonical, &actual);
        let explicit = run(&ctx, &canonical);
        assert_eq!(actual.energy, explicit.energy);
        assert_eq!(actual.props, explicit.props);
        assert_eq!(actual.factorization, explicit.factorization);
        let Some(RespResult::Computed { data }) = &actual.props.as_ref().unwrap().resp else {
            panic!("missing retained V3000 fit")
        };
        assert!(!data.stage_two_skipped);
        assert_eq!(
            data.topology.as_ref().unwrap().input.isotopes,
            [0, 0, 0, 0, 0, 2]
        );
        for threads in [1, 3] {
            let threaded = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| run(&ctx, &raw));
            assert_eq!(threaded.props, actual.props);
            assert_eq!(threaded.factorization, actual.factorization);
            let Some(RespResult::Computed { data: other }) = &threaded.props.as_ref().unwrap().resp
            else {
                panic!("missing threaded fit")
            };
            assert_eq!(
                data.stage_two
                    .charges
                    .iter()
                    .map(|q| q.to_bits())
                    .collect::<Vec<_>>(),
                other
                    .stage_two
                    .charges
                    .iter()
                    .map(|q| q.to_bits())
                    .collect::<Vec<_>>()
            );
        }
        let mut store = SqliteStore::in_memory().unwrap();
        store
            .record(&CacheKey::of(&raw).unwrap(), &actual, None)
            .unwrap();
        assert!(
            execute_cached(&ctx, &raw, Some(&mut store))
                .unwrap()
                .run
                .cached
        );
        let audit =
            execute_cached_verified(&ctx, &raw, &mut store, Verification::default()).unwrap();
        assert_eq!(
            audit.cache_audit.unwrap().outcome,
            qemicore_common::schema::cache::AuditOutcome::Matched
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}

struct CancelFit(Ctx);
impl qemicore_common::ctx::ProgressSink for CancelFit {
    fn emit(&self, event: &qemicore_common::ctx::Progress) {
        if event.stage.ends_with("/properties/reference") {
            self.0.cancel_token().cancel();
        }
    }
}

#[test]
fn cancellation_at_reference_properties_is_not_swallowed_as_unavailable_resp() {
    let spec = request(false);
    let ctx = Ctx::new();
    let live = ctx
        .clone()
        .with_progress(std::sync::Arc::new(CancelFit(ctx.clone())));
    let result = execute(&live, &spec).unwrap();
    assert_eq!(result.status, Status::Fail);
    assert_eq!(result.error.unwrap().code(), "CANCELLED");
    assert!(result.props.is_none());
    assert_eq!(ctx.memory().used(), 0);
}
