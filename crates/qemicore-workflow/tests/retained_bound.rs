//! Public retained-source enclosures: actual providers, classical identity and replay.
use qemicore_common::{
    ctx::{Ctx, Progress, ProgressSink},
    schema::{
        active_bound::{RETAINED_METHOD, RETAINED_MODEL},
        error_term::{ConfidenceBasis, TermKind},
        job::JobSpec,
        result::{CalcResult, Status},
    },
};
use qemicore_workflow::{
    execute, plan,
    settings::canonical_spec,
    store::{CacheKey, ResultStore, SqliteStore, execute_cached},
};
use serde_json::{Value, json};
use std::sync::Arc;

#[path = "retained_bound/allocation.rs"]
mod allocation;
#[path = "retained_bound/automatic.rs"]
mod automatic;
#[path = "retained_bound/automatic_allocation.rs"]
mod automatic_allocation;
#[path = "retained_bound/finite.rs"]
mod finite;
#[path = "retained_bound/oracle.rs"]
mod oracle;

fn spectral() -> Value {
    json!({"kind":"spectral","cholesky_threshold":1e-8,"spectral_threshold":0.02})
}
fn thc(rank: usize, searched: bool) -> Value {
    let mut p = json!({"kind":"thc","cholesky_threshold":1e-8,"rank":rank,"max_iterations":0});
    if searched {
        p["replacement_target_ha"] = json!(1e-4);
    }
    p
}
fn job(provider: &Value) -> JobSpec {
    serde_json::from_value(json!({
        "mol":{"geom":"H 0 0 0\nH 0 0 0.74"},
        "method":{"method":"RHF","basis":"STO-3G"},
        "engine":{"interaction":provider,"convergence":1e-10,"max_iterations":256,"stability":{"mode":"off"}},
        "task":{"prop":"resource","active_space":{"selection":"window","electrons":2,"orbitals":2,
            "diagnostic":"enclosed","construction":"enclosed-hermitian"}}
    })).unwrap()
}
fn run(ctx: &Ctx, spec: &JobSpec) -> CalcResult {
    let r = execute(ctx, spec).unwrap();
    assert_ne!(r.status, Status::Fail, "{:?}", r.error);
    assert_eq!(ctx.memory().used(), 0);
    r
}
fn verify(r: &CalcResult) {
    let res = r.resource.as_ref().unwrap();
    let a = res.active_space.as_ref().unwrap();
    let b = a.bound.as_ref().unwrap();
    let i = b.retained_input.as_ref().unwrap();
    assert_eq!(b.method, RETAINED_METHOD);
    assert_eq!(b.model, RETAINED_MODEL);
    assert!(b.factor_input.is_none() && a.correction.is_none());
    assert_eq!(b.active_scalar_ha.to_bits(), a.core_energy.to_bits());
    assert_eq!(i.full_frame_hash.len(), 64);
    assert!(i.source_factors > 0 && i.actual_factors > 0);
    let s = &i.source_residual;
    assert_eq!(s.screening_threshold.to_bits(), 0_f64.to_bits());
    let combined = qemicore_resource::budget::active_subspace::determinants::transformed::factorized::residual::compose_correction(
        s.operator_norm_upper_ha,b.minus_ha,b.plus_ha).unwrap();
    assert_eq!(
        combined.map(f64::to_bits),
        [s.combined_minus_ha.to_bits(), s.combined_plus_ha.to_bits()]
    );
    for budget in std::iter::once(res.budget.as_ref().unwrap())
        .chain(res.encodings.iter().map(|e| e.budget.as_ref().unwrap()))
    {
        let active: Vec<_> = budget
            .terms
            .iter()
            .filter(|t| t.kind == TermKind::ActiveSpace)
            .collect();
        assert_eq!(active.len(), 1);
        assert_eq!(active[0].basis, ConfidenceBasis::Bound);
        assert_eq!(
            [active[0].minus.to_bits(), active[0].plus.to_bits()],
            [b.minus_ha.to_bits(), b.plus_ha.to_bits()]
        );
        let source: Vec<_> = budget
            .terms
            .iter()
            .filter(|t| {
                t.kind == TermKind::Factorization
                    && t.source
                        .as_deref()
                        .is_some_and(|s| s.starts_with(RETAINED_METHOD))
            })
            .collect();
        assert_eq!(source.len(), 1);
        assert_eq!(
            source[0].magnitude().to_bits(),
            s.operator_norm_upper_ha.to_bits()
        );
    }
    assert!(res.encodings.iter().any(|e| e.sf_operator_bound.is_some()));
    let markdown = qemicore_common::report::markdown::render(r).unwrap();
    assert!(
        markdown.contains("Retained-provider source")
            && markdown.contains("original-AO-to-actual-active")
    );
    assert!(res.model.contains(RETAINED_MODEL));
    let round: CalcResult = serde_json::from_str(&r.to_json().unwrap()).unwrap();
    assert_eq!(round.resource, r.resource);
}

#[test]
fn pinned_providers_and_classical_methods_preserve_the_actual_classical_calculation() {
    for provider in [spectral(), thc(2, false), thc(3, true)] {
        for method in ["RHF", "MP2"] {
            let mut spec = job(&provider);
            spec.method.method = method.into();
            let canonical = canonical_spec(&spec).unwrap();
            assert_eq!(canonical_spec(&canonical).unwrap(), canonical);
            assert_eq!(
                CacheKey::of(&spec).unwrap(),
                CacheKey::of(&canonical).unwrap()
            );
            let r = run(&Ctx::new(), &spec);
            verify(&r);
            let a = spec.task.active_space.as_mut().unwrap();
            a.diagnostic = None;
            a.construction = None;
            let legacy = run(&Ctx::new(), &spec);
            assert_eq!(r.energy, legacy.energy);
            assert_eq!(r.unc, legacy.unc);
            assert_eq!(r.correlation, legacy.correlation);
            let retained = |r: &CalcResult| {
                r.factorization
                    .as_ref()
                    .unwrap()
                    .interaction
                    .as_ref()
                    .unwrap()
                    .retained_hash
                    .clone()
            };
            assert_eq!(retained(&r), retained(&legacy));
            assert!(
                legacy
                    .resource
                    .unwrap()
                    .active_space
                    .unwrap()
                    .bound
                    .is_none()
            );
        }
    }
}

#[test]
fn all_selectors_bind_actual_full_frames_for_spectral_and_thc_providers() {
    for provider in [spectral(), thc(28, false)] {
        for selector in ["window", "natural", "entropy", "avas"] {
            let mut s = job(&provider);
            s.mol.geom = "O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587".into();
            let mut active = match selector {
                "avas" => json!({"selection":"avas","atomic_orbitals":["O p"]}),
                "entropy" => json!({"selection":"entropy"}),
                name => json!({"selection":name,"electrons":4,"orbitals":4}),
            };
            active["diagnostic"] = json!("enclosed");
            active["construction"] = json!("enclosed-hermitian");
            s.task.active_space = Some(serde_json::from_value(active).unwrap());
            let r = run(&Ctx::new(), &s);
            verify(&r);
            let a = r.resource.as_ref().unwrap().active_space.as_ref().unwrap();
            assert_eq!(a.selection, selector);
            assert_eq!(a.bound.as_ref().unwrap().full_dimension, 441);
        }
    }
}

#[test]
fn native_molecular_reconstruction_binds_original_source_and_actual_operator() {
    for p in [spectral(), thc(2, false)] {
        let s = job(&p);
        let r = run(&Ctx::new(), &s);
        verify(&r);
        oracle::verify(&s, &r);
    }
}

#[test]
fn unsupported_retained_controls_refuse_before_lookup() {
    let spec = job(&spectral());
    for encoding in [
        json!({"joint_allocation":true}),
        json!({"thc_rotation_precision":true}),
        json!({"df_allocation":{"algorithm_target_ha":1.,"thresholds_ha":[0.]}}),
    ] {
        let mut s = spec.clone();
        s.task.encoding = Some(serde_json::from_value(encoding).unwrap());
        assert!(canonical_spec(&s).is_err());
        assert!(plan(&s, u64::MAX).is_err());
        assert!(execute_cached(&Ctx::new(), &s, Some(&mut NoLookup)).is_err());
    }
    for construction in [None, Some("legacy")] {
        let mut s = spec.clone();
        s.task.active_space.as_mut().unwrap().construction = construction.map(str::to_owned);
        assert!(canonical_spec(&s).is_err());
    }
    let mut s = spec;
    s.task.encoding =
        Some(serde_json::from_value(json!({"coefficient_bits":8,"rotation_bits":8})).unwrap());
    verify(&run(&Ctx::new(), &s));
}

#[test]
fn stale_source_frame_operator_and_budget_records_require_complete_replay() {
    for provider in [spectral(), thc(3, true)] {
        let spec = job(&provider);
        let ctx = Ctx::new();
        let mut store = SqliteStore::in_memory().unwrap();
        let key = CacheKey::of(&spec).unwrap();
        let original = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
        verify(&original);
        assert!(
            execute_cached(&ctx, &spec, Some(&mut store))
                .unwrap()
                .run
                .cached
        );
        for mutation in 0..12 {
            let mut stale = original.clone();
            let r = stale.resource.as_mut().unwrap();
            let b = r.active_space.as_mut().unwrap().bound.as_mut().unwrap();
            let i = b.retained_input.as_mut().unwrap();
            match mutation {
                0 => i.source_factors += 1,
                1 => i.actual_factors += 1,
                2 => i.full_frame_hash = "0".repeat(64),
                3 => i.provider = "spectral-forged".into(),
                4 => i.source_residual.screening_threshold = 1e-12,
                5 => i.source_residual.operator_norm_upper_ha = 0.,
                6 => i.source_residual.combined_minus_ha = 0.,
                7 => i.native_method.clear(),
                8 => b.retained_input = None,
                9 => b.active_scalar_ha += 0.1,
                10 => r
                    .budget
                    .as_mut()
                    .unwrap()
                    .terms
                    .retain(|t| t.kind != TermKind::ActiveSpace),
                _ => r.encodings[0].budget.as_mut().unwrap().terms.clear(),
            }
            store.record(&key, &stale, None).unwrap();
            let fresh = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
            assert!(!fresh.run.cached, "mutation {mutation}");
            assert_eq!(fresh.resource, original.resource);
            assert_eq!(ctx.memory().used(), 0);
        }
    }
}

struct NoLookup;
impl ResultStore for NoLookup {
    fn lookup(&self, _: &CacheKey) -> qemicore_common::Result<Option<CalcResult>> {
        panic!("premature lookup")
    }
    fn lookup_bounded(&self, _: &CacheKey, _: u64) -> qemicore_common::Result<Option<CalcResult>> {
        panic!("premature bounded lookup")
    }
    fn record(
        &mut self,
        _: &CacheKey,
        _: &CalcResult,
        _: Option<&std::path::Path>,
    ) -> qemicore_common::Result<()> {
        panic!("partial publication")
    }
    fn backend(&self) -> &'static str {
        "no-lookup"
    }
}
struct Cancel(Ctx, &'static str);
impl ProgressSink for Cancel {
    fn emit(&self, p: &Progress) {
        if p.stage.ends_with(self.1) {
            self.0.cancel_token().cancel();
        }
    }
}
#[test]
fn exact_short_occupied_and_live_cancellation_admission_precedes_cache_access() {
    let spec = job(&thc(2, false));
    let bytes = plan(&spec, u64::MAX).unwrap().memory.required_bytes;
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
        execute_cached(&short, &spec, Some(&mut NoLookup))
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    let owner = ctx.reserve_memory(1).unwrap();
    assert_eq!(
        execute_cached(&ctx, &spec, Some(&mut NoLookup))
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    drop(owner);
    for stage in [
        "retained_enclosure_construct",
        "retained_enclosure_source_factor",
        "retained_enclosure_compare",
        "ao_eri_source_bounds",
        "ao_eri_source_quartet",
        "retained_bound_source",
        "factor_residual_quartets",
        "retained_bound_compose",
        "retained_enclosure_publish",
    ] {
        let ctx = Ctx::new();
        let live = ctx
            .clone()
            .with_progress(Arc::new(Cancel(ctx.clone(), stage)));
        match execute_cached(&live, &spec, Some(&mut NoLookup)) {
            Err(e) => assert_eq!(e.code(), "CANCELLED", "{stage}"),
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
fn retained_reports_are_identical_across_worker_counts() {
    for p in [spectral(), thc(3, true)] {
        let s = job(&p);
        let expected = run(&Ctx::new(), &s).resource;
        for n in [1, 2, 8] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(n)
                .build()
                .unwrap();
            assert_eq!(pool.install(|| run(&Ctx::new(), &s)).resource, expected);
        }
    }
}
