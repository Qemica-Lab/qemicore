//! Explicit constructed operators, not implicit repairs of legacy inputs.
use qemicore_common::{
    ctx::Ctx,
    schema::{
        error_term::{ConfidenceBasis, TermKind},
        job::JobSpec,
        result::{CalcResult, Status},
    },
};
use qemicore_resource::budget::active_subspace::determinants::transformed::projection;
use qemicore_workflow::{
    execute, plan,
    settings::canonical_spec,
    store::{CacheKey, ResultStore, SqliteStore, execute_cached},
};
use serde_json::json;

fn job(selection: &str) -> JobSpec {
    let mut active = match selection {
        "avas" => json!({"selection":"avas","atomic_orbitals":["O p"]}),
        "entropy" => json!({"selection":"entropy"}),
        name => json!({"selection":name,"electrons":4,"orbitals":4}),
    };
    active["diagnostic"] = json!("enclosed");
    active["construction"] = json!("enclosed-hermitian");
    serde_json::from_value(json!({
        "mol":{"geom":"O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587"},
        "method":{"method":"RHF","basis":"STO-3G"},
        "engine":{"fock":"dense","stability":{"mode":"off"}},
        "task":{"prop":"resource","active_space":active}
    }))
    .unwrap()
}
fn small() -> JobSpec {
    let mut s = job("window");
    s.mol.geom = "H 0 0 0\nH 0 0 0.74".into();
    let a = s.task.active_space.as_mut().unwrap();
    a.electrons = 2;
    a.orbitals = 2;
    s
}
fn run(ctx: &Ctx, s: &JobSpec) -> CalcResult {
    let r = execute(ctx, s).unwrap();
    assert_ne!(r.status, Status::Fail, "{:?}", r.error);
    assert_eq!(ctx.memory().used(), 0);
    r
}
fn verify(r: &CalcResult) {
    let resource = r.resource.as_ref().unwrap();
    let a = resource.active_space.as_ref().unwrap();
    let b = a.bound.as_ref().unwrap();
    assert_eq!(b.operator_construction.as_deref(), Some(projection::METHOD));
    assert_eq!(b.active_scalar_ha.to_bits(), a.core_energy.to_bits());
    assert_eq!(b.core.len(), a.core_orbitals);
    assert_eq!(b.active.len(), a.orbitals);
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
    assert!(
        terms[0]
            .source
            .as_ref()
            .unwrap()
            .contains(projection::METHOD)
    );
    assert_eq!(terms[0].minus.to_bits(), b.minus_ha.to_bits());
    assert_eq!(terms[0].plus.to_bits(), b.plus_ha.to_bits());
    let markdown = qemicore_common::report::markdown::render(r).unwrap();
    assert!(markdown.contains(projection::METHOD));
    assert!(markdown.contains("classical SCF operator unchanged"));
    let back: CalcResult = serde_json::from_str(&r.to_json().unwrap()).unwrap();
    assert_eq!(r.resource, back.resource);
}

#[test]
fn explicit_construction_enables_full_spaces_without_changing_legacy_behavior() {
    let spec = small();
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
    assert_eq!((b.full_dimension, b.selected_dimension), (4, 4));
    assert_eq!(b.restriction_loss_upper_ha.to_bits(), 0_f64.to_bits());
    assert!(b.operator_mismatch_upper_ha > 0.);
    let mut legacy = spec.clone();
    legacy.task.active_space.as_mut().unwrap().construction = None;
    let refused = execute(&Ctx::new(), &legacy).unwrap();
    assert_eq!(refused.status, Status::Fail);
    assert!(refused.error.unwrap().to_string().contains("symmetr"));
    legacy.task.active_space.as_mut().unwrap().diagnostic = None;
    let reference = run(&Ctx::new(), &legacy);
    assert_eq!(r.energy, reference.energy);
    assert_eq!(r.unc, reference.unc);
    assert_ne!(CacheKey::of(&spec).unwrap(), CacheKey::of(&legacy).unwrap());
}

#[test]
fn request_controls_have_distinct_canonical_identity_and_no_unused_fallback() {
    let spec = small();
    let canonical = canonical_spec(&spec).unwrap();
    assert_eq!(canonical_spec(&canonical).unwrap(), canonical);
    assert_eq!(
        canonical_spec(&JobSpec::from_toml(&canonical.to_toml().unwrap()).unwrap()).unwrap(),
        canonical
    );
    let mut upper = spec.clone();
    upper.task.active_space.as_mut().unwrap().construction = Some("ENCLOSED-HERMITIAN".into());
    assert_eq!(CacheKey::of(&spec).unwrap(), CacheKey::of(&upper).unwrap());
    let mut legacy = spec.clone();
    legacy.task.active_space.as_mut().unwrap().construction = None;
    let key = CacheKey::of(&legacy).unwrap();
    legacy.task.active_space.as_mut().unwrap().construction = Some("LEGACY".into());
    assert_eq!(CacheKey::of(&legacy).unwrap(), key);
    assert!(
        canonical_spec(&legacy)
            .unwrap()
            .task
            .active_space
            .unwrap()
            .construction
            .is_none()
    );
    assert_ne!(key, CacheKey::of(&spec).unwrap());
    for diagnostic in [None, Some("mp2"), Some("nevpt2")] {
        let mut bad = spec.clone();
        bad.task.active_space.as_mut().unwrap().diagnostic = diagnostic.map(str::to_string);
        assert!(canonical_spec(&bad).is_err());
        assert!(plan(&bad, u64::MAX).is_err());
        assert!(execute(&Ctx::new(), &bad).is_err());
    }
    let mut bad = spec;
    bad.task.active_space.as_mut().unwrap().construction = Some("symmetrize".into());
    assert!(canonical_spec(&bad).is_err());
    let caps = qemicore_workflow::capabilities_document().unwrap();
    assert_eq!(
        caps["active_bound"]["construction"]["method"],
        projection::METHOD
    );
}

#[test]
fn all_selectors_and_dense_direct_paths_use_the_declared_operator() {
    for fock in ["dense", "direct"] {
        for selector in ["window", "natural", "avas", "entropy"] {
            let mut spec = job(selector);
            spec.engine.fock = Some(fock.into());
            let r = run(&Ctx::new(), &spec);
            verify(&r);
            let a = r.resource.as_ref().unwrap().active_space.as_ref().unwrap();
            assert_eq!(a.selection, selector);
            let b = a.bound.as_ref().unwrap();
            assert_eq!(
                (b.full_orbitals, b.alpha_electrons, b.beta_electrons),
                (7, 5, 5)
            );
            assert_eq!(b.full_dimension, 441);
            assert!(b.operator_mismatch_upper_ha < 1e-8);
            let mut legacy = spec.clone();
            let a = legacy.task.active_space.as_mut().unwrap();
            a.construction = None;
            a.diagnostic = None;
            let old = run(&Ctx::new(), &legacy);
            assert_eq!(r.energy, old.energy);
            assert_eq!(r.unc, old.unc);
        }
    }
}

#[test]
fn memory_quote_admits_construction_and_replay_and_refuses_short_or_occupied_budget() {
    let spec = small();
    let bytes = plan(&spec, u64::MAX).unwrap().memory.required_bytes;
    let mut legacy = spec.clone();
    legacy.task.active_space.as_mut().unwrap().construction = None;
    assert!(bytes > plan(&legacy, u64::MAX).unwrap().memory.required_bytes);
    let ctx = Ctx::new().with_memory_limit(bytes);
    let mut store = SqliteStore::in_memory().unwrap();
    verify(&execute_cached(&ctx, &spec, Some(&mut store)).unwrap());
    assert!(
        execute_cached(&ctx, &spec, Some(&mut store))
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
    let owner = ctx.reserve_memory(1).unwrap();
    assert_eq!(
        execute_cached(&ctx, &spec, Some(&mut store))
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    drop(owner);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn constructed_operator_metadata_and_budget_cannot_be_detached_from_cache_replay() {
    let spec = small();
    let ctx = Ctx::new();
    let key = CacheKey::of(&spec).unwrap();
    let mut store = SqliteStore::in_memory().unwrap();
    let original = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
    verify(&original);
    for mutation in 0..4 {
        let mut stale = original.clone();
        let r = stale.resource.as_mut().unwrap();
        let b = r.active_space.as_mut().unwrap().bound.as_mut().unwrap();
        match mutation {
            0 => b.operator_construction = None,
            1 => b.operator_construction = Some("invented-convention".into()),
            2 => {
                b.minus_ha = 0.;
                b.plus_ha = 0.;
                b.operator_mismatch_upper_ha = 0.;
                for t in &mut r.budget.as_mut().unwrap().terms {
                    if t.kind == TermKind::ActiveSpace {
                        t.minus = 0.;
                        t.plus = 0.;
                    }
                }
            }
            _ => r.lambda += 0.125,
        }
        store.record(&key, &stale, None).unwrap();
        let fresh = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
        assert!(!fresh.run.cached);
        assert_eq!(fresh.resource, original.resource);
    }
    assert_eq!(ctx.memory().used(), 0);
}

struct NoLookup;
impl ResultStore for NoLookup {
    fn lookup(&self, _: &CacheKey) -> qemicore_common::Result<Option<CalcResult>> {
        panic!("lookup before native construction completed")
    }
    fn lookup_bounded(&self, _: &CacheKey, _: u64) -> qemicore_common::Result<Option<CalcResult>> {
        panic!("lookup before native construction completed")
    }
    fn record(
        &mut self,
        _: &CacheKey,
        _: &CalcResult,
        _: Option<&std::path::Path>,
    ) -> qemicore_common::Result<()> {
        panic!("recording incomplete construction")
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
fn construction_cancellation_never_reaches_cache_lookup_or_publication() {
    for stage in [
        "hermitian_projection_core",
        "hermitian_projection_active",
        "hermitian_projection_publish",
    ] {
        let ctx = Ctx::new();
        let live = ctx
            .clone()
            .with_progress(std::sync::Arc::new(Cancel(ctx.clone(), stage)));
        match execute_cached(&live, &job("window"), Some(&mut NoLookup)) {
            Err(error) => assert_eq!(error.code(), "CANCELLED"),
            Ok(r) => {
                assert_eq!(r.status, Status::Fail);
                assert_eq!(r.error.unwrap().code(), "CANCELLED");
                assert!(r.resource.is_none());
            }
        }
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn complete_constructed_reports_match_across_worker_counts() {
    let spec = job("natural");
    let expected = serde_json::to_vec(&run(&Ctx::new(), &spec).resource).unwrap();
    for n in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build()
            .unwrap();
        let actual = pool.install(|| run(&Ctx::new(), &spec));
        assert_eq!(serde_json::to_vec(&actual.resource).unwrap(), expected);
    }
}
