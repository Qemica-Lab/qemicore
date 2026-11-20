//! Actual public finite-model binding, refusals, replay and legacy identity.
use qemicore_common::{
    ctx::Ctx,
    schema::{
        error_term::{ConfidenceBasis, TermKind},
        job::JobSpec,
        plan::CostEstimate,
        result::{CalcResult, Status},
    },
};
use qemicore_workflow::{
    execute, plan,
    settings::canonical_spec,
    store::{CacheKey, ResultStore, SqliteStore, execute_cached},
};
use serde_json::json;
use std::fmt::Write;

fn job() -> JobSpec {
    serde_json::from_value(json!({
        "mol":{"geom":"H 0 0 0\nH 0 0 0.74"},
        "method":{"method":"RHF","basis":"STO-3G"},
        "engine":{"fock":"dense","stability":{"mode":"off"}},
        "task":{"prop":"resource","active_space":{"electrons":2,"orbitals":1,"diagnostic":"enclosed"}}
    })).unwrap()
}
fn run(ctx: &Ctx, spec: &JobSpec) -> CalcResult {
    let r = execute(ctx, spec).unwrap();
    assert_ne!(r.status, Status::Fail, "{:?}", r.error);
    assert_eq!(ctx.memory().used(), 0);
    r
}
fn verify(r: &CalcResult) {
    let resource = r.resource.as_ref().unwrap();
    let a = resource.active_space.as_ref().unwrap();
    let b = a.bound.as_ref().unwrap();
    assert!(a.correction.is_none());
    assert_eq!(b.active.len(), a.orbitals);
    assert_eq!(b.core.len(), a.core_orbitals);
    assert_eq!(b.active_scalar_ha.to_bits(), a.core_energy.to_bits());
    let terms: Vec<_> = resource
        .budget
        .as_ref()
        .unwrap()
        .terms
        .iter()
        .filter(|t| t.kind == TermKind::ActiveSpace)
        .collect();
    assert_eq!(terms.len(), 1);
    assert_eq!(terms[0].basis, ConfidenceBasis::Bound);
    assert_eq!(terms[0].minus.to_bits(), b.minus_ha.to_bits());
    assert_eq!(terms[0].plus.to_bits(), b.plus_ha.to_bits());
    assert!(
        resource
            .budget_omits
            .iter()
            .any(|s| s.contains("physical orbital orthonormality"))
    );
    assert!(
        resource
            .budget
            .as_ref()
            .unwrap()
            .omitted
            .iter()
            .any(|s| s.contains("finite input model"))
    );
    let markdown = qemicore_common::report::markdown::render(r).unwrap();
    assert!(markdown.contains("Enclosed active-space finite-model bound"));
    assert!(markdown.contains("not an interval about the trial"));
    let round: CalcResult = serde_json::from_str(&r.to_json().unwrap()).unwrap();
    assert_eq!(round.resource, r.resource);
}

#[test]
fn dense_and_direct_bind_actual_operator_without_changing_classical_energy() {
    for fock in ["dense", "direct"] {
        let mut spec = job();
        spec.engine.fock = Some(fock.into());
        let r = run(&Ctx::new(), &spec);
        verify(&r);
        let b = r
            .resource
            .as_ref()
            .unwrap()
            .active_space
            .as_ref()
            .unwrap()
            .bound
            .as_ref()
            .unwrap();
        assert_eq!((b.full_dimension, b.selected_dimension), (4, 1));
        assert!(b.restriction_loss_upper_ha > 0.);
        assert!(b.operator_mismatch_upper_ha > 0.);
        assert_eq!(b.active, [0]);
        assert!(b.core.is_empty());
        spec.task.active_space.as_mut().unwrap().diagnostic = None;
        let old = run(&Ctx::new(), &spec);
        assert_eq!(old.energy, r.energy);
        assert_eq!(old.unc, r.unc);
        assert_eq!(
            old.resource
                .as_ref()
                .unwrap()
                .active_space
                .as_ref()
                .unwrap()
                .correlation_outside
                .unwrap()
                .to_bits(),
            r.resource
                .as_ref()
                .unwrap()
                .active_space
                .as_ref()
                .unwrap()
                .correlation_outside
                .unwrap()
                .to_bits()
        );
        assert!(old.resource.unwrap().active_space.unwrap().bound.is_none());
    }
}

#[test]
fn identity_defaults_and_refusals_are_explicit() {
    let spec = job();
    let canonical = canonical_spec(&spec).unwrap();
    assert_eq!(canonical_spec(&canonical).unwrap(), canonical);
    assert_eq!(
        canonical_spec(&JobSpec::from_toml(&canonical.to_toml().unwrap()).unwrap()).unwrap(),
        canonical
    );
    let mut upper = spec.clone();
    upper.task.active_space.as_mut().unwrap().diagnostic = Some("ENCLOSED".into());
    assert_eq!(CacheKey::of(&upper).unwrap(), CacheKey::of(&spec).unwrap());
    let mut legacy = spec.clone();
    legacy.task.active_space.as_mut().unwrap().diagnostic = None;
    let old = canonical_spec(&legacy).unwrap();
    assert!(
        !serde_json::to_value(&old).unwrap()["task"]["active_space"]
            .as_object()
            .unwrap()
            .contains_key("diagnostic")
    );
    legacy.task.active_space.as_mut().unwrap().diagnostic = Some("MP2".into());
    assert_eq!(canonical_spec(&legacy).unwrap(), old);
    assert_ne!(CacheKey::of(&legacy).unwrap(), CacheKey::of(&spec).unwrap());
    for mutation in 0..9 {
        let mut bad = spec.clone();
        match mutation {
            0 => bad.task.prop = "energy".into(),
            1 => bad.task.prop = "dynamics".into(),
            2 => bad.method.method = "UHF".into(),
            3 => bad.method.functional = "PBE".into(),
            4 => bad.task.target = Some("1 kcal/mol".into()),
            5 => bad.task.budget = Some("1 s".into()),
            6 => bad.engine.cholesky_threshold = Some(1e-10),
            7 => bad.engine.fock = Some("df".into()),
            _ => bad.engine.interaction = Some(
                serde_json::from_value(
                    json!({"kind":"spectral","cholesky_threshold":1e-12,"spectral_threshold":0.02}),
                )
                .unwrap(),
            ),
        }
        assert!(canonical_spec(&bad).is_err(), "mutation {mutation}");
    }
    assert!(matches!(
        plan(&spec, u64::MAX).unwrap().cost,
        CostEstimate::NotYet { .. }
    ));
}

#[test]
fn replay_rejects_self_consistent_corruption_and_legacy_injection() {
    let spec = job();
    let ctx = Ctx::new();
    let key = CacheKey::of(&spec).unwrap();
    let mut store = SqliteStore::in_memory().unwrap();
    let original = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
    assert_ne!(original.status, Status::Fail, "{:?}", original.error);
    assert!(!original.run.cached);
    assert!(
        execute_cached(&ctx, &spec, Some(&mut store))
            .unwrap()
            .run
            .cached
    );
    for mutation in 0..7 {
        let mut stale = original.clone();
        let r = stale.resource.as_mut().unwrap();
        let b = r.active_space.as_mut().unwrap().bound.as_mut().unwrap();
        match mutation {
            0 => {
                b.minus_ha *= 0.5;
                for t in &mut r.budget.as_mut().unwrap().terms {
                    if t.kind == TermKind::ActiveSpace {
                        t.minus = b.minus_ha;
                    }
                }
            }
            1 => b.core = vec![1],
            2 => b.trial_upper_ha += 0.01,
            3 => b.model = "physical certificate".into(),
            4 => r.budget.as_mut().unwrap().omitted.clear(),
            5 => r.active_space.as_mut().unwrap().bound = None,
            _ => stale.energy.total += 0.1,
        }
        store.record(&key, &stale, None).unwrap();
        let fresh = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
        assert!(!fresh.run.cached, "mutation {mutation}");
        assert_eq!(fresh.resource, original.resource);
        assert_eq!(fresh.energy, original.energy);
    }
    let mut legacy = spec.clone();
    legacy.task.active_space.as_mut().unwrap().diagnostic = None;
    let mut injected = run(&ctx, &legacy);
    injected
        .resource
        .as_mut()
        .unwrap()
        .active_space
        .as_mut()
        .unwrap()
        .bound = original.resource.unwrap().active_space.unwrap().bound;
    store
        .record(&CacheKey::of(&legacy).unwrap(), &injected, None)
        .unwrap();
    let fresh = execute_cached(&ctx, &legacy, Some(&mut store)).unwrap();
    assert!(!fresh.run.cached);
    assert!(
        fresh
            .resource
            .unwrap()
            .active_space
            .unwrap()
            .bound
            .is_none()
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn exact_and_short_admission_and_cancellation() {
    let spec = job();
    let bytes = plan(&spec, u64::MAX).unwrap().memory.required_bytes;
    let exact = Ctx::new().with_memory_limit(bytes);
    let mut store = SqliteStore::in_memory().unwrap();
    verify(&execute_cached(&exact, &spec, Some(&mut store)).unwrap());
    assert!(
        execute_cached(&exact, &spec, Some(&mut store))
            .unwrap()
            .run
            .cached
    );
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert_eq!(
        execute_cached(&short, &spec, Some(&mut store))
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    let occupied = exact.reserve_memory(1).unwrap();
    assert_eq!(
        execute_cached(&exact, &spec, Some(&mut store))
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    drop(occupied);
    exact.cancel_token().cancel();
    assert_eq!(
        execute_cached(&exact, &spec, Some(&mut store))
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(exact.memory().used(), 0);
    assert_eq!(short.memory().used(), 0);
}

#[test]
fn complete_report_is_identical_across_workers() {
    let baseline = run(&Ctx::new(), &job());
    let expected = serde_json::to_vec(&baseline.resource).unwrap();
    for workers in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap();
        let actual = pool.install(|| run(&Ctx::new(), &job()));
        assert_eq!(serde_json::to_vec(&actual.resource).unwrap(), expected);
    }
}

struct NoLookup;
impl ResultStore for NoLookup {
    fn lookup(&self, _: &CacheKey) -> qemicore_common::Result<Option<CalcResult>> {
        panic!("lookup before completed native enclosure")
    }
    fn lookup_bounded(&self, _: &CacheKey, _: u64) -> qemicore_common::Result<Option<CalcResult>> {
        panic!("bounded lookup before completed native enclosure")
    }
    fn record(
        &mut self,
        _: &CacheKey,
        _: &CalcResult,
        _: Option<&std::path::Path>,
    ) -> qemicore_common::Result<()> {
        panic!("recording incomplete enclosure")
    }
    fn backend(&self) -> &'static str {
        "no-lookup"
    }
}
struct Cancel(Ctx, &'static str);
impl qemicore_common::ctx::ProgressSink for Cancel {
    fn emit(&self, p: &qemicore_common::ctx::Progress) {
        if p.stage.ends_with(self.1) {
            self.0.cancel_token().cancel();
        }
    }
}
#[test]
fn cancellation_at_native_stages_precedes_lookup_and_publication() {
    for stage in [
        "orbital_bound_one_body",
        "orbital_bound_two_body",
        "orbital_bound_symmetry",
        "determinant_bound_assembly",
        "active_subspace_complement",
        "active_operator_compare",
        "active_operator_difference",
        "active_operator_publish",
    ] {
        let ctx = Ctx::new();
        let live = ctx
            .clone()
            .with_progress(std::sync::Arc::new(Cancel(ctx.clone(), stage)));
        match execute_cached(&live, &job(), Some(&mut NoLookup)) {
            Err(error) => assert_eq!(error.code(), "CANCELLED", "{stage}"),
            Ok(r) => {
                assert_eq!(r.status, Status::Fail, "{stage}");
                assert_eq!(r.error.unwrap().code(), "CANCELLED");
                assert!(r.resource.is_none());
            }
        }
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn selected_frames_and_frozen_core_are_not_replaced_by_canonical_proxies() {
    for selection in ["window", "natural"] {
        let mut spec = job();
        spec.mol.geom = "Li 0 0 0\nH 0 0 1.6".into();
        spec.task.active_space.as_mut().unwrap().selection = Some(selection.into());
        let r = run(&Ctx::new(), &spec);
        verify(&r);
        let a = r.resource.as_ref().unwrap().active_space.as_ref().unwrap();
        let b = a.bound.as_ref().unwrap();
        assert_eq!(
            (b.full_orbitals, b.alpha_electrons, b.beta_electrons),
            (6, 2, 2)
        );
        assert_eq!((b.full_dimension, b.selected_dimension), (225, 1));
        assert_eq!(b.core.len(), 1);
        assert!(b.active_scalar_ha.abs() > 0.);
        assert_eq!(a.selection, selection);
        assert_eq!(a.occupations.is_some(), selection == "natural");
    }
}

#[test]
fn full_space_has_zero_restriction_but_keeps_actual_rounding_mismatch() {
    let mut spec = job();
    spec.mol.geom = "He 0 0 0".into();
    let r = run(&Ctx::new(), &spec);
    verify(&r);
    let b = r.resource.unwrap().active_space.unwrap().bound.unwrap();
    assert_eq!((b.full_dimension, b.selected_dimension), (1, 1));
    assert_eq!(b.restriction_loss_upper_ha.to_bits(), 0_f64.to_bits());
    assert!(b.complement_lower_ha.is_none());
    assert!(b.operator_mismatch_upper_ha > 0.);
    assert_eq!(b.minus_ha.to_bits(), b.plus_ha.to_bits());
}

#[test]
fn dynamic_selection_plans_cover_all_admissible_partitions_and_pruned_ranks() {
    use qemicore_resource::budget::active_subspace::determinants::{
        Sector, Space, transformed::comparison,
    };
    let mut spec = job();
    spec.mol.geom = "Li 0 0 0\nH 0 0 1.6".into();
    spec.task.active_space = Some(
        serde_json::from_value(json!({"selection":"entropy","diagnostic":"enclosed"})).unwrap(),
    );
    let quote = plan(&spec, u64::MAX).unwrap().memory.required_bytes;
    for n in 2..=6 {
        for core in 0..=2 {
            for active in (2 - core)..=(n - core) {
                let native = comparison::work_plan(
                    6,
                    n,
                    Sector { alpha: 2, beta: 2 },
                    Space {
                        core: (1 << core) - 1,
                        active: ((1 << active) - 1) << core,
                    },
                )
                .unwrap();
                assert!(quote > native.bytes + (128 << 20));
            }
        }
    }
    spec.mol.geom.clear();
    for i in 0..18 {
        writeln!(spec.mol.geom, "H 0 0 {}", i * 2).unwrap();
    }
    assert!(plan(&spec, u64::MAX).is_err());
}

#[test]
fn rounded_asymmetry_refuses_without_repair_fallback_or_cache_lookup() {
    let mut spec = job();
    spec.task.active_space.as_mut().unwrap().orbitals = 2;
    let ctx = Ctx::new();
    let r = execute_cached(&ctx, &spec, Some(&mut NoLookup)).unwrap();
    assert_eq!(r.status, Status::Fail, "{:?}", r.resource);
    let error = r.error.unwrap();
    assert_eq!(error.code(), "INVALID_INPUT");
    assert!(error.to_string().contains("symmetr"), "{error}");
    assert!(r.resource.is_none());
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn explicit_cache_audit_preserves_altered_entry_and_reports_mismatch() {
    use qemicore_common::schema::cache::AuditOutcome;
    use qemicore_workflow::store::{Verification, execute_cached_verified};
    let spec = job();
    let ctx = Ctx::new();
    let key = CacheKey::of(&spec).unwrap();
    let mut store = SqliteStore::in_memory().unwrap();
    let mut stale = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
    stale
        .resource
        .as_mut()
        .unwrap()
        .active_space
        .as_mut()
        .unwrap()
        .bound
        .as_mut()
        .unwrap()
        .coupling_upper_ha += 0.1;
    store.record(&key, &stale, None).unwrap();
    let fresh = execute_cached_verified(&ctx, &spec, &mut store, Verification::default()).unwrap();
    assert_eq!(fresh.cache_audit.unwrap().outcome, AuditOutcome::Mismatch);
    assert!(!fresh.run.cached);
    assert_eq!(
        store.lookup(&key).unwrap().unwrap().resource,
        stale.resource
    );
    assert_eq!(ctx.memory().used(), 0);
}
