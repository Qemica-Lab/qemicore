//! Standalone cache audits: native recomputation, never silent cache repair.
use qemicore_common::{
    QError,
    ctx::{Ctx, Detail, Progress, ProgressSink},
    schema::{cache::AuditOutcome, job::JobSpec, result::Status},
};
use qemicore_workflow::store::{
    CacheKey, ResultStore, SqliteStore, Verification, execute_cached, execute_cached_verified,
};
use std::sync::Arc;

fn job() -> JobSpec {
    JobSpec::from_json(r#"{"mol":{"geom":"H 0 0 0\nH 0 0 0.74"},"method":{"method":"RHF","basis":"STO-3G"},"engine":{"stability":{"mode":"off"}}}"#).unwrap()
}

#[test]
fn miss_match_and_ordinary_hit_have_distinct_invocation_evidence() {
    let ctx = Ctx::new();
    let mut spec = job();
    let key = CacheKey::of(&spec).unwrap();
    let mut store = SqliteStore::in_memory().unwrap();
    let first = execute_cached_verified(&ctx, &spec, &mut store, Verification::default()).unwrap();
    assert_eq!(first.cache_audit.unwrap().outcome, AuditOutcome::NotReused);
    let stored = store.lookup(&key).unwrap().unwrap().to_json().unwrap();
    spec.task.intent = Some("audit with a different caller intent".into());
    let fresh = execute_cached_verified(&ctx, &spec, &mut store, Verification::default()).unwrap();
    assert_ne!(fresh.status, Status::Fail, "{fresh:?}");
    let audit = fresh.cache_audit.as_ref().unwrap();
    assert_eq!(audit.outcome, AuditOutcome::Matched);
    // Includes the analytic-frequency, paired-ECP and coupled-cluster blocks,
    // the implicit-solvent and point-charge embedding ones, and the orbital
    // table.
    assert_eq!(audit.compared_fields, 51);
    assert_eq!(audit.cached_digest, audit.recomputed_digest);
    assert!(!fresh.run.cached);
    assert_eq!(fresh.run.intent, spec.task.intent);
    assert_eq!(
        stored,
        store.lookup(&key).unwrap().unwrap().to_json().unwrap()
    );
    let hit = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
    assert!(hit.run.cached);
    assert!(hit.cache_audit.is_none());
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn one_bit_mismatch_returns_fresh_numbers_and_preserves_evidence() {
    let ctx = Ctx::new();
    let spec = job();
    let key = CacheKey::of(&spec).unwrap();
    let mut store = SqliteStore::in_memory().unwrap();
    let mut result = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
    let expected = result.energy.total.to_bits();
    result.energy.total = f64::from_bits(expected + 1);
    store.record(&key, &result, None).unwrap();
    let evidence = store.lookup(&key).unwrap().unwrap().to_json().unwrap();
    let fresh = execute_cached_verified(&ctx, &spec, &mut store, Verification::default()).unwrap();
    assert_eq!(fresh.status, Status::Fail);
    assert_eq!(fresh.energy.total.to_bits(), expected);
    assert!(
        matches!(fresh.error, Some(QError::Numeric { ref operation, .. }) if operation == "cache/verify")
    );
    assert_eq!(
        fresh.cache_audit.as_ref().unwrap().outcome,
        AuditOutcome::Mismatch
    );
    assert_eq!(
        fresh.cache_audit.as_ref().unwrap().differing_fields,
        ["/energy"]
    );
    assert!(!fresh.remediation.is_empty());
    let report = qemicore_common::report::markdown::render(&fresh).unwrap();
    assert!(report.contains("Native cache audit"));
    assert!(report.contains("/energy"));
    assert_eq!(
        store.lookup(&key).unwrap().unwrap().to_json().unwrap(),
        evidence
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn sampling_is_bounded_deterministic_and_never_claims_an_unselected_match() {
    assert!(Verification::every(0).is_err());
    assert!(Verification::every(1_000_001).is_err());
    let spec = job();
    let key = CacheKey::of(&spec).unwrap();
    let policy = (2..100)
        .map(|n| Verification::every(n).unwrap())
        .find(|p| !p.selects(&key))
        .unwrap();
    for _ in 0..20 {
        assert!(!policy.selects(&key));
    }
    assert!(Verification::default().selects(&key));
    let ctx = Ctx::new();
    let mut store = SqliteStore::in_memory().unwrap();
    execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
    let hit = execute_cached_verified(&ctx, &spec, &mut store, policy).unwrap();
    assert!(hit.run.cached);
    let audit = hit.cache_audit.unwrap();
    assert_eq!(audit.outcome, AuditOutcome::NotSelected);
    assert_eq!(audit.compared_fields, 0);
    assert!(audit.cached_digest.is_none());
    assert_eq!(CacheKey::of(&spec).unwrap(), key);
}

#[test]
fn changed_execution_profile_is_a_miss_not_an_audit_match() {
    let ctx = Ctx::new();
    let spec = job();
    let key = CacheKey::of(&spec).unwrap();
    let mut store = SqliteStore::in_memory().unwrap();
    let original = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
    for field in [
        "version",
        "engine",
        "determinism",
        "memory",
        "missing_convention",
        "stale_convention",
    ] {
        let mut stale = original.clone();
        match field {
            "version" => stale.run.version = "stale-version".into(),
            "engine" => stale.run.engine = "different-engine".into(),
            "determinism" => stale.run.determinism = "different-tier".into(),
            "missing_convention" => stale.run.numerical_convention = None,
            "stale_convention" => stale.run.numerical_convention = Some("old-convention".into()),
            _ => stale.run.memory_limit_bytes -= 1,
        }
        store.record(&key, &stale, None).unwrap();
        let fresh =
            execute_cached_verified(&ctx, &spec, &mut store, Verification::default()).unwrap();
        assert!(!fresh.run.cached);
        assert_eq!(fresh.cache_audit.unwrap().outcome, AuditOutcome::NotReused);
    }
}

struct CancelAudit(Ctx);
impl ProgressSink for CancelAudit {
    fn emit(&self, event: &Progress) {
        if event.stage.ends_with("/cache/verify") && matches!(event.detail, Detail::Enter) {
            self.0.cancel_token().cancel();
        }
    }
}

#[test]
fn cancellation_during_recomputation_preserves_original_error_and_entry() {
    let base = Ctx::new();
    let ctx = base.clone().with_progress(Arc::new(CancelAudit(base)));
    let spec = job();
    let key = CacheKey::of(&spec).unwrap();
    let mut store = SqliteStore::in_memory().unwrap();
    execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
    let before = store.lookup(&key).unwrap().unwrap().to_json().unwrap();
    let result = execute_cached_verified(&ctx, &spec, &mut store, Verification::default()).unwrap();
    assert!(
        ctx.cancel_token().is_cancelled(),
        "the progress fixture must actually cancel the audit"
    );
    assert_eq!(result.error.as_ref().unwrap().code(), "CANCELLED");
    assert_eq!(
        result.cache_audit.unwrap().outcome,
        AuditOutcome::RecomputeFailed
    );
    assert_eq!(
        before,
        store.lookup(&key).unwrap().unwrap().to_json().unwrap()
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn exports_refuse_verification_before_any_store_write() {
    let mut spec = job();
    spec.task.molden = true;
    let mut store = SqliteStore::in_memory().unwrap();
    let error = execute_cached_verified(&Ctx::new(), &spec, &mut store, Verification::default())
        .unwrap_err();
    assert_eq!(error.code(), "INVALID_INPUT");
    assert_eq!(store.len().unwrap(), 0);
}

#[test]
fn audit_memory_admission_fails_without_replacing_the_entry() {
    let spec = job();
    let key = CacheKey::of(&spec).unwrap();
    let mut store = SqliteStore::in_memory().unwrap();
    let mut original = execute_cached(&Ctx::new(), &spec, Some(&mut store)).unwrap();
    let ctx = Ctx::new().with_memory_limit(1 << 20);
    original.run.memory_limit_bytes = ctx.memory().limit();
    original.formula = "H".repeat(32 * 1024);
    store.record(&key, &original, None).unwrap();
    let before = store.lookup(&key).unwrap().unwrap().to_json().unwrap();
    let error =
        execute_cached_verified(&ctx, &spec, &mut store, Verification::default()).unwrap_err();
    assert_eq!(error.code(), "MEM_EXCEEDED");
    assert_eq!(
        store.lookup(&key).unwrap().unwrap().to_json().unwrap(),
        before
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn periodic_native_engine_and_unavailable_scf_values_match_after_storage() {
    let spec = JobSpec::from_json(&serde_json::json!({
        "mol":{"geom":"salt\n1\n2 0 0\n0 2 0\n0 0 2\nNa Cl\n1 1\nDirect\n0 0 0\n.5 .5 .5\n","format":"poscar"},
        "method":{"method":"EWALD","basis":"none"},
        "cell":{"periodic":[true,true,true],"charges_e":[1.0,-1.0],"ewald":{"screening_length_bohr":1.0,"real_cutoff_bohr":6.0,"reciprocal_cutoff_hartree":12.0,"charge_policy":"require_neutral","max_real_trials":1_000_000,"max_reciprocal_trials":1_000_000}}
    }).to_string()).unwrap();
    let ctx = Ctx::new();
    let mut store = SqliteStore::in_memory().unwrap();
    execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
    let fresh = execute_cached_verified(&ctx, &spec, &mut store, Verification::default()).unwrap();
    assert_ne!(fresh.status, Status::Fail, "{fresh:?}");
    assert_eq!(fresh.run.engine, "native-ewald");
    assert_eq!(fresh.cache_audit.unwrap().outcome, AuditOutcome::Matched);
}

#[test]
fn numerical_frequency_stencil_refusal_cannot_be_bypassed_by_a_rebound_cache_entry() {
    let ctx = Ctx::new();
    let mut spec = job();
    spec.mol.geom = "He 1 1 1".into();
    spec.task.prop = "frequencies".into();
    let spec = qemicore_workflow::settings::canonical_spec(&spec).unwrap();
    let mut store = SqliteStore::in_memory().unwrap();
    let original = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
    assert_ne!(original.status, Status::Fail, "{:?}", original.error);
    assert!(original.freq.is_some());
    assert!(
        execute_cached(&ctx, &spec, Some(&mut store))
            .unwrap()
            .run
            .cached
    );

    let mut invalid = spec.clone();
    invalid.engine.hessian_step = Some(1e-30);
    let fresh = qemicore_workflow::execute(&ctx, &invalid);
    let refusal =
        |outcome: qemicore_common::Result<qemicore_common::schema::result::CalcResult>| {
            let error = match outcome {
                Err(error) => error,
                Ok(result) => {
                    assert_eq!(result.status, Status::Fail, "stencil refusal was bypassed");
                    assert!(!result.run.cached);
                    result.error.expect("a failed result names its error")
                }
            };
            assert!(
                matches!(error, QError::InvalidInput { ref field, .. } if field == "hessian.step"),
                "{error:?}"
            );
        };
    refusal(fresh);

    // Deliberately rebind an otherwise valid native result. Cache identity is
    // not evidence that the requested numerical stencil is representable.
    let mut key = CacheKey::of(&spec).unwrap();
    key.spec_hash = invalid.content_hash().unwrap().to_string();
    let mut rebound = original;
    rebound.run.id = key.spec_hash[..8].into();
    rebound.freq.as_mut().unwrap().step = 1e-30;
    store.record(&key, &rebound, None).unwrap();
    let evidence = store.lookup(&key).unwrap().unwrap().to_json().unwrap();
    let cached = execute_cached(&ctx, &invalid, Some(&mut store));
    refusal(cached);
    assert_eq!(
        store.lookup(&key).unwrap().unwrap().to_json().unwrap(),
        evidence
    );
    assert_eq!(ctx.memory().used(), 0);
}

struct NoFrequencyWork;
impl ProgressSink for NoFrequencyWork {
    fn emit(&self, event: &Progress) {
        assert!(
            !matches!(event.detail, Detail::ScfIteration { .. }),
            "invalid stencil reached SCF"
        );
    }
}
impl ResultStore for NoFrequencyWork {
    fn lookup_bounded(
        &self,
        _: &CacheKey,
        _: u64,
    ) -> qemicore_common::Result<Option<qemicore_common::schema::result::CalcResult>> {
        panic!("invalid stencil reached bounded cache lookup");
    }
    fn lookup(
        &self,
        _: &CacheKey,
    ) -> qemicore_common::Result<Option<qemicore_common::schema::result::CalcResult>> {
        panic!("invalid stencil reached cache lookup");
    }
    fn record(
        &mut self,
        _: &CacheKey,
        _: &qemicore_common::schema::result::CalcResult,
        _: Option<&std::path::Path>,
    ) -> qemicore_common::Result<()> {
        panic!("invalid stencil reached cache write");
    }
    fn backend(&self) -> &'static str {
        "refuse-frequency-work"
    }
}

#[test]
fn invalid_frequency_stencils_are_refused_before_scf_lookup_or_audit() {
    let ctx = Ctx::new().with_progress(Arc::new(NoFrequencyWork));
    let mut spec = job();
    spec.mol.geom = "He 1 1 1".into();
    spec.task.prop = "frequencies".into();
    for step in [1e-30, f64::MAX] {
        spec.engine.hessian_step = Some(step);
        assert!(
            matches!(CacheKey::of(&spec), Err(QError::InvalidInput { field, .. }) if field == "hessian.step")
        );
        let mut store = NoFrequencyWork;
        for route in 0..3 {
            let result = match route {
                0 => execute_cached(&ctx, &spec, None),
                1 => execute_cached(&ctx, &spec, Some(&mut store)),
                _ => execute_cached_verified(&ctx, &spec, &mut store, Verification::default()),
            };
            let error = match result {
                Err(error) => error,
                Ok(result) => {
                    assert_eq!(result.status, Status::Fail);
                    assert!(!result.run.cached);
                    result.error.unwrap()
                }
            };
            assert!(
                matches!(error, QError::InvalidInput { ref field, .. } if field == "hessian.step"),
                "{error:?}"
            );
            assert_eq!(ctx.memory().used(), 0);
        }
    }
}
