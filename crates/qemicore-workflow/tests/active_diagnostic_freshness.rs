//! Metadata freshness for the native canonical-window MP2 proxy.
//! Original test cases, with no imported reference numbers or external engine.

use qemicore_common::{
    ctx::Ctx,
    schema::{
        cache::AuditOutcome,
        error_term::{Budget, ConfidenceBasis, TermKind},
        job::JobSpec,
        result::{CalcResult, Status},
    },
};
use qemicore_workflow::store::{
    CacheKey, ResultStore, SqliteStore, Verification, execute_cached, execute_cached_verified,
};

fn job(space: &serde_json::Value, fock: &str) -> JobSpec {
    serde_json::from_value(serde_json::json!({
        "mol":{"geom":"O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587"},
        "method":{"method":"RHF","basis":"STO-3G"},
        "engine":{"fock":fock,"stability":{"mode":"off"},"cholesky_threshold":1e-10},
        "task":{"prop":"resource","active_space":space}
    }))
    .unwrap()
}

fn natural() -> JobSpec {
    job(
        &serde_json::json!({"selection":"natural","electrons":4,"orbitals":4}),
        "dense",
    )
}

fn budget(result: &mut CalcResult, target: usize) -> &mut Option<Budget> {
    let resource = result.resource.as_mut().unwrap();
    if target == 0 {
        &mut resource.budget
    } else {
        &mut resource.encodings[target - 1].budget
    }
}

#[test]
fn every_selector_and_native_route_names_its_actual_canonical_probe() {
    for fock in ["dense", "direct"] {
        for space in [
            serde_json::json!({"electrons":4,"orbitals":4}),
            serde_json::json!({"selection":"natural","electrons":4,"orbitals":4}),
            serde_json::json!({"selection":"entropy"}),
            serde_json::json!({"selection":"avas","atomic_orbitals":["O p"]}),
        ] {
            let ctx = Ctx::new();
            let spec = job(&space, fock);
            let mut store = SqliteStore::in_memory().unwrap();
            let fresh = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
            assert_ne!(fresh.status, Status::Fail, "{:?}", fresh.error);
            let resource = fresh.resource.as_ref().unwrap();
            let active = resource.active_space.as_ref().unwrap();
            let canonical = qemicore_workflow::execute(
                &ctx,
                &job(
                    &serde_json::json!({"electrons":active.electrons,"orbitals":active.orbitals}),
                    fock,
                ),
            )
            .unwrap();
            assert_ne!(canonical.status, Status::Fail, "{:?}", canonical.error);
            assert_eq!(
                active.correlation_outside.unwrap().to_bits(),
                canonical
                    .resource
                    .unwrap()
                    .active_space
                    .unwrap()
                    .correlation_outside
                    .unwrap()
                    .to_bits()
            );
            for b in std::iter::once(resource.budget.as_ref().unwrap()).chain(
                resource
                    .encodings
                    .iter()
                    .map(|row| row.budget.as_ref().unwrap()),
            ) {
                let term = b
                    .terms
                    .iter()
                    .find(|term| term.kind == TermKind::ActiveSpace)
                    .unwrap();
                assert_eq!(term.basis, ConfidenceBasis::Heuristic);
                assert!(term.source.as_ref().unwrap().contains("canonical-window"));
                assert_eq!(
                    term.magnitude().to_bits(),
                    active.correlation_outside.unwrap().abs().to_bits()
                );
            }
            let hit = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
            assert!(hit.run.cached, "{fock} {}", active.selection);
            assert_eq!(hit.resource, fresh.resource);
            assert_eq!(hit.run.id, fresh.run.id);
            assert_eq!(ctx.memory().used(), 0);
        }
    }
}

#[test]
fn stale_missing_duplicate_and_stronger_claims_refresh_every_budget() {
    let ctx = Ctx::new();
    let spec = natural();
    let key = CacheKey::of(&spec).unwrap();
    let mut store = SqliteStore::in_memory().unwrap();
    let original = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
    assert_ne!(original.status, Status::Fail, "{:?}", original.error);
    for target in 0..=original.resource.as_ref().unwrap().encodings.len() {
        for mutation in 0..7 {
            let mut stale = original.clone();
            let b = budget(&mut stale, target);
            if mutation == 0 {
                *b = None;
            } else {
                let b = b.as_mut().unwrap();
                let index = b
                    .terms
                    .iter()
                    .position(|term| term.kind == TermKind::ActiveSpace)
                    .unwrap();
                match mutation {
                    1 => {
                        b.terms.remove(index);
                    }
                    2 => b.terms.push(b.terms[index].clone()),
                    3 => b.terms[index].source = None,
                    4 => b.terms[index].basis = ConfidenceBasis::Bound,
                    5 => b.terms[index].coverage = Some(0.99),
                    _ => b.terms[index].plus *= 2.0,
                }
            }
            // Additive/old result documents remain readable; freshness is a
            // handoff decision, not an incompatible JSON schema change.
            let archived: CalcResult = serde_json::from_str(&stale.to_json().unwrap()).unwrap();
            store.record(&key, &archived, None).unwrap();
            let fresh =
                execute_cached_verified(&ctx, &spec, &mut store, Verification::default()).unwrap();
            assert_ne!(
                fresh.status,
                Status::Fail,
                "{target}/{mutation}: {:?}",
                fresh.error
            );
            assert!(!fresh.run.cached, "{target}/{mutation}");
            assert_eq!(fresh.cache_audit.unwrap().outcome, AuditOutcome::NotReused);
            assert_eq!(fresh.resource, original.resource);
            assert_eq!(fresh.run.id, original.run.id);
            assert_eq!(ctx.memory().used(), 0);
        }
    }
}

#[test]
fn missing_active_resource_metadata_cannot_bypass_freshness() {
    let ctx = Ctx::new();
    let spec = natural();
    let key = CacheKey::of(&spec).unwrap();
    let mut store = SqliteStore::in_memory().unwrap();
    let original = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
    assert_ne!(original.status, Status::Fail, "{:?}", original.error);
    for omit_whole_resource in [false, true] {
        let mut stale = original.clone();
        if omit_whole_resource {
            stale.resource = None;
        } else {
            stale.resource.as_mut().unwrap().active_space = None;
        }
        store.record(&key, &stale, None).unwrap();
        let fresh = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
        assert!(!fresh.run.cached);
        assert_eq!(fresh.resource, original.resource);
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn full_space_hits_remain_valid_but_unrequested_active_terms_do_not() {
    let ctx = Ctx::new();
    let spec = job(&serde_json::Value::Null, "dense");
    let key = CacheKey::of(&spec).unwrap();
    let mut store = SqliteStore::in_memory().unwrap();
    let original = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
    assert_ne!(original.status, Status::Fail, "{:?}", original.error);
    assert!(
        execute_cached(&ctx, &spec, Some(&mut store))
            .unwrap()
            .run
            .cached
    );
    for target in 0..=original.resource.as_ref().unwrap().encodings.len() {
        let mut stale = original.clone();
        budget(&mut stale, target)
            .as_mut()
            .unwrap()
            .terms
            .push(qemicore_resource::budget::active_space(-0.01, 4, 4));
        store.record(&key, &stale, None).unwrap();
        let fresh = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
        assert!(!fresh.run.cached);
        assert_eq!(fresh.resource, original.resource);
    }
    assert_eq!(ctx.memory().used(), 0);
}
