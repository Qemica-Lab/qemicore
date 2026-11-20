//! Canonical-window diagnostic claims must survive resource/cache handoff.
//! These native tests check report semantics, not physical error coverage.

use qemicore_common::{
    ctx::Ctx,
    schema::{
        error_term::{ConfidenceBasis, TermKind},
        job::JobSpec,
        result::Status,
    },
};
use qemicore_workflow::store::{CacheKey, ResultStore, SqliteStore, execute_cached};

fn job() -> JobSpec {
    JobSpec::from_json(
        r#"{
            "mol":{"geom":"O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587"},
            "method":{"method":"RHF","basis":"STO-3G"},
            "engine":{"stability":{"mode":"off"},"cholesky_threshold":1e-10},
            "task":{"prop":"resource","active_space":{
                "selection":"natural","electrons":4,"orbitals":4
            }}
        }"#,
    )
    .unwrap()
}

#[test]
fn rotated_space_budgets_name_the_canonical_proxy_not_an_error_bound() {
    let ctx = Ctx::new();
    let result = qemicore_workflow::execute(&ctx, &job()).unwrap();
    assert_ne!(result.status, Status::Fail, "{:?}", result.error);
    let resource = result.resource.as_ref().unwrap();
    let active = resource.active_space.as_ref().unwrap();
    assert_eq!(active.selection, "natural");
    assert!(active.occupations.is_some());
    assert!(!resource.encodings.is_empty());
    for budget in std::iter::once(resource.budget.as_ref().unwrap()).chain(
        resource
            .encodings
            .iter()
            .map(|row| row.budget.as_ref().unwrap()),
    ) {
        let terms: Vec<_> = budget
            .terms
            .iter()
            .filter(|term| term.kind == TermKind::ActiveSpace)
            .collect();
        assert_eq!(terms.len(), 1);
        let term = terms[0];
        assert_eq!(term.basis, ConfidenceBasis::Heuristic);
        assert_eq!(
            term.magnitude().to_bits(),
            active.correlation_outside.unwrap().abs().to_bits()
        );
        let source = term.source.as_deref().unwrap();
        assert!(source.contains("canonical-window"), "{source}");
        assert!(
            source.contains("not a rotated-space error bound"),
            "{source}"
        );
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn obsolete_root_and_encoding_diagnostic_claims_are_not_cache_hits() {
    let ctx = Ctx::new();
    let spec = job();
    let key = CacheKey::of(&spec).unwrap();
    let mut store = SqliteStore::in_memory().unwrap();
    let current = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
    assert_ne!(current.status, Status::Fail, "{:?}", current.error);
    assert!(
        execute_cached(&ctx, &spec, Some(&mut store))
            .unwrap()
            .run
            .cached
    );
    let resource = current.resource.as_ref().unwrap();
    let active = resource.active_space.as_ref().unwrap();
    assert!(!resource.encodings.is_empty());
    let legacy = format!(
        "MP2 correlation outside the ({}, {}) active space: {:.6} Ha, the second-order estimate of what the truncation leaves out",
        active.electrons,
        active.orbitals,
        active.correlation_outside.unwrap()
    );
    for target in 0..=resource.encodings.len() {
        let mut stale = current.clone();
        let changed = stale.resource.as_mut().unwrap();
        let budget = if target == 0 {
            changed.budget.as_mut().unwrap()
        } else {
            changed.encodings[target - 1].budget.as_mut().unwrap()
        };
        let term = budget
            .terms
            .iter_mut()
            .find(|term| term.kind == TermKind::ActiveSpace)
            .unwrap();
        term.source = Some(legacy.clone());
        store.record(&key, &stale, None).unwrap();
        let fresh = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
        assert_ne!(fresh.status, Status::Fail, "{:?}", fresh.error);
        assert!(!fresh.run.cached, "obsolete diagnostic in budget {target}");
        assert_eq!(fresh.resource, current.resource);
        assert_eq!(ctx.memory().used(), 0);
    }
}
