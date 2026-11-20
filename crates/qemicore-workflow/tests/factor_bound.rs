//! Public binding of exact AO-factor models to final recompressed operators.
use qemicore_common::{
    ctx::Ctx,
    schema::{
        active_bound::FACTOR_METHOD,
        error_term::{ConfidenceBasis, TermKind},
        job::JobSpec,
        result::{CalcResult, Status},
    },
};
use qemicore_resource::budget::active_subspace::determinants::transformed::factorized;
use qemicore_workflow::{
    execute, plan,
    settings::canonical_spec,
    store::{CacheKey, ResultStore, SqliteStore, execute_cached},
};
use serde_json::json;

#[path = "factor_bound/df_allocation.rs"]
mod df_allocation_binding;
#[path = "factor_bound/df.rs"]
mod df_binding;
#[path = "factor_bound/joint.rs"]
mod joint_binding;
#[path = "factor_bound/reconstruct.rs"]
mod reconstruct;
#[path = "factor_bound/sf_allocation.rs"]
mod sf_allocation_binding;
#[path = "factor_bound/sf_uniform_allocation.rs"]
mod sf_uniform_allocation_binding;
#[path = "factor_bound/thc_allocation.rs"]
mod thc_allocation_binding;
#[path = "factor_bound/thc.rs"]
mod thc_binding;
#[path = "factor_bound/thc_preparation.rs"]
mod thc_preparation_binding;
#[path = "factor_bound/uniform.rs"]
mod uniform_binding;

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
        "engine":{"fock":"direct","cholesky_threshold":1e-5,"stability":{"mode":"off"}},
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
    let input = b.factor_input.as_ref().unwrap();
    assert_eq!(b.method, FACTOR_METHOD);
    assert_eq!(
        b.operator_construction.as_deref(),
        Some(factorized::CONSTRUCTION)
    );
    assert_eq!(b.active_scalar_ha.to_bits(), a.core_energy.to_bits());
    assert!(input.source_factors > 0 && input.actual_factors > 0);
    assert!(input.actual_factors <= a.orbitals * a.orbitals);
    let budget = resource.budget.as_ref().unwrap();
    let terms: Vec<_> = budget
        .terms
        .iter()
        .filter(|t| t.kind == TermKind::ActiveSpace)
        .collect();
    assert_eq!(terms.len(), 1);
    assert_eq!(terms[0].basis, ConfidenceBasis::Bound);
    assert_eq!(terms[0].minus.to_bits(), b.minus_ha.to_bits());
    assert_eq!(terms[0].plus.to_bits(), b.plus_ha.to_bits());
    assert!(
        budget
            .omitted
            .iter()
            .any(|s| s.contains("earlier AO integral generation"))
    );
    let prior = budget
        .terms
        .iter()
        .find(|t| t.kind == TermKind::Factorization)
        .unwrap();
    assert!(
        prior
            .source
            .as_ref()
            .unwrap()
            .contains("actual selected full frame")
    );
    assert!(
        !prior
            .source
            .as_ref()
            .unwrap()
            .contains("adds the active recompression")
    );
    assert!(!resource.encodings.is_empty());
    verify_source(b, prior);
    assert_eq!(resource.encodings[0].rank, input.actual_factors);
    assert_eq!(r.factorization.as_ref().unwrap().rank, input.source_factors);
    for encoding in &resource.encodings {
        let budget = encoding.budget.as_ref().unwrap();
        verify_sf_binding(resource, encoding);
        let enclosed = budget
            .terms
            .iter()
            .find(|t| t.kind == TermKind::ActiveSpace)
            .unwrap();
        assert_eq!(enclosed.minus.to_bits(), b.minus_ha.to_bits());
        assert_eq!(enclosed.plus.to_bits(), b.plus_ha.to_bits());
        let factors: Vec<_> = budget
            .terms
            .iter()
            .filter(|t| t.kind == TermKind::Factorization)
            .collect();
        assert_eq!(
            factors.iter().filter(|t| t.source == prior.source).count(),
            1
        );
        assert_eq!(
            *factors.iter().find(|t| t.source == prior.source).unwrap(),
            prior
        );
        for term in factors.into_iter().filter(|t| t.source != prior.source) {
            // Existing SF/DF normal-ordering shifts use Factorization too;
            // DF additionally appends its separate spectral replacement term.
            assert!(
                [
                    "second-factorization:",
                    "SF normal-ordering one-body shift:",
                    "DF normal-ordering one-body shift:"
                ]
                .iter()
                .any(|prefix| term.source.as_deref().unwrap().starts_with(prefix)),
                "unexpected factorization contribution: {:?}",
                term.source
            );
        }
        assert!(
            budget
                .omitted
                .iter()
                .any(|s| s.contains("earlier AO integral generation"))
        );
    }
    verify_rendering(r);
}

fn verify_rendering(r: &CalcResult) {
    let markdown = qemicore_common::report::markdown::render(r).unwrap();
    assert!(markdown.contains("actual final post-recompression operator"));
    assert!(markdown.contains(factorized::CONSTRUCTION));
    assert!(markdown.contains("Outward-composed AO-source-to-actual-active"));
    assert!(markdown.contains("Outward-composed AO/active/SF correction"));
    assert!(markdown.contains("Descriptive legacy coefficient diagnostic only"));
    let back: CalcResult = serde_json::from_str(&r.to_json().unwrap()).unwrap();
    assert_eq!(r.resource, back.resource);
}

fn verify_sf_binding(
    resource: &qemicore_common::schema::result::ResourceInfo,
    encoding: &qemicore_common::schema::result::EncodingInfo,
) {
    let a = resource.active_space.as_ref().unwrap();
    let input = a.bound.as_ref().unwrap().factor_input.as_ref().unwrap();
    let budget = encoding.budget.as_ref().unwrap();
    if encoding.encoding == "single-factorization" {
        let sf = encoding.sf_operator_bound.as_ref().unwrap();
        assert_eq!(sf.method, qemicore_common::schema::active_bound::SF_METHOD);
        assert_eq!(sf.native_method, factorized::sf::METHOD);
        assert_eq!(sf.orbitals, a.orbitals);
        assert_eq!(sf.factors, input.actual_factors);
        assert_eq!(Some(sf.coefficient_bits), encoding.coefficient_bits);
        assert_eq!(sf.lambda_ha.to_bits(), encoding.lambda.to_bits());
        let offset = encoding.energy_offset.as_ref().unwrap();
        assert_eq!(sf.reference_scalar_ha.to_bits(), a.core_energy.to_bits());
        assert_eq!(
            sf.common_scalar_ha.to_bits(),
            offset.nuclear_repulsion.to_bits()
        );
        assert_eq!(sf.restored_total_ha.to_bits(), offset.total.to_bits());
        let source = input.source_residual.as_ref().unwrap();
        let combined = factorized::residual::compose_correction(
            sf.operator_norm_upper_ha,
            source.combined_minus_ha,
            source.combined_plus_ha,
        )
        .unwrap();
        assert_eq!(
            combined.map(f64::to_bits),
            [
                sf.combined_minus_ha.to_bits(),
                sf.combined_plus_ha.to_bits()
            ]
        );
        assert_eq!(
            budget.terms.len(),
            resource.budget.as_ref().unwrap().terms.len() + 1
        );
        let terms: Vec<_> = budget
            .terms
            .iter()
            .filter(|t| t.kind == TermKind::Numeric)
            .collect();
        assert_eq!(terms.len(), 1);
        assert_eq!(terms[0].basis, ConfidenceBasis::Bound);
        assert!(terms[0].source.as_deref().unwrap().starts_with(&sf.method));
        assert_eq!(
            terms[0].minus.to_bits(),
            sf.operator_norm_upper_ha.to_bits()
        );
        assert_eq!(terms[0].plus.to_bits(), sf.operator_norm_upper_ha.to_bits());
        assert!(!budget.terms.iter().any(|t| {
            t.source.as_deref().is_some_and(|s| {
                s.starts_with("SF coefficient precision:") || s.starts_with("SF normal-ordering")
            })
        }));
    } else {
        assert!(encoding.sf_operator_bound.is_none());
        if encoding.df_operator_bound.is_some() {
            df_binding::verify_binding(resource, encoding);
        } else if encoding.encoding == "double-factorization" {
            assert!(budget.terms.iter().any(|t| {
                t.source
                    .as_deref()
                    .is_some_and(|s| s.starts_with("DF normal-ordering"))
            }));
        }
    }
}

fn verify_source(
    b: &qemicore_common::schema::active_bound::ActiveBoundInfo,
    prior: &qemicore_common::schema::error_term::ErrorTerm,
) {
    let source = b
        .factor_input
        .as_ref()
        .unwrap()
        .source_residual
        .as_ref()
        .unwrap();
    assert_eq!(source.method, factorized::residual::METHOD);
    assert_eq!(
        prior.minus.to_bits(),
        source.operator_norm_upper_ha.to_bits()
    );
    assert_eq!(
        prior.plus.to_bits(),
        source.operator_norm_upper_ha.to_bits()
    );
    assert_eq!(prior.basis, ConfidenceBasis::Bound);
    let composed = factorized::residual::compose_correction(
        source.operator_norm_upper_ha,
        b.minus_ha,
        b.plus_ha,
    )
    .unwrap();
    assert_eq!(
        composed.map(f64::to_bits),
        [
            source.combined_minus_ha.to_bits(),
            source.combined_plus_ha.to_bits()
        ]
    );
}

#[test]
fn selectors_and_fock_paths_bind_final_factors_without_changing_classical_results() {
    for fock in [Some("dense"), Some("direct"), Some("df"), None] {
        for selection in ["window", "natural", "avas", "entropy"] {
            let mut spec = job(selection);
            spec.engine.fock = fock.map(str::to_string);
            let r = run(&Ctx::new(), &spec);
            verify(&r);
            let a = r.resource.as_ref().unwrap().active_space.as_ref().unwrap();
            let source = a
                .bound
                .as_ref()
                .unwrap()
                .factor_input
                .as_ref()
                .unwrap()
                .source_residual
                .as_ref()
                .unwrap();
            assert_eq!(
                source.source,
                if fock == Some("direct") || fock == Some("df") {
                    "native-md-canonical-eri-stream/1"
                } else {
                    "native-md-held-canonical-eri/1"
                }
            );
            assert_eq!(a.selection, selection);
            assert_eq!(a.bound.as_ref().unwrap().full_dimension, 441);
            let active = spec.task.active_space.as_mut().unwrap();
            active.construction = None;
            active.diagnostic = None;
            let legacy = run(&Ctx::new(), &spec);
            assert_eq!(r.energy, legacy.energy);
            assert_eq!(r.unc, legacy.unc);
            assert!(
                legacy
                    .resource
                    .as_ref()
                    .unwrap()
                    .encodings
                    .iter()
                    .all(|e| e.sf_operator_bound.is_none())
            );
        }
    }
}

#[test]
fn full_and_frozen_core_models_cover_recompression_at_multiple_thresholds() {
    for geometry in ["H 0 0 0\nH 0 0 0.74", "Li 0 0 0\nH 0 0 1.6"] {
        for threshold in [1e-8, 1e-3] {
            let mut spec = small();
            spec.mol.geom = geometry.into();
            spec.engine.cholesky_threshold = Some(threshold);
            let r = run(&Ctx::new(), &spec);
            verify(&r);
            let a = r.resource.as_ref().unwrap().active_space.as_ref().unwrap();
            let b = a.bound.as_ref().unwrap();
            assert_eq!(
                b.factor_input
                    .as_ref()
                    .unwrap()
                    .cholesky_threshold
                    .to_bits(),
                threshold.to_bits()
            );
            assert!(b.operator_mismatch_upper_ha > 0.);
            if geometry.starts_with("Li") {
                assert_eq!(a.core_orbitals, 1);
            } else {
                assert_eq!(b.restriction_loss_upper_ha.to_bits(), 0_f64.to_bits());
            }
        }
    }
}

#[test]
fn canonical_roundtrips_and_unsupported_controls_are_explicit() {
    let spec = small();
    let canonical = canonical_spec(&spec).unwrap();
    assert_eq!(canonical_spec(&canonical).unwrap(), canonical);
    assert_eq!(
        canonical_spec(&JobSpec::from_toml(&canonical.to_toml().unwrap()).unwrap()).unwrap(),
        canonical
    );
    assert_eq!(
        CacheKey::of(&spec).unwrap(),
        CacheKey::of(&canonical).unwrap()
    );
    let mut bits = spec.clone();
    bits.task.encoding =
        Some(serde_json::from_value(json!({"coefficient_bits":18,"rotation_bits":20})).unwrap());
    verify(&run(&Ctx::new(), &bits));
    for construction in [None, Some("legacy")] {
        let mut bad = spec.clone();
        bad.task.active_space.as_mut().unwrap().construction = construction.map(str::to_string);
        assert!(canonical_spec(&bad).is_err());
        assert!(plan(&bad, u64::MAX).is_err());
    }
    for extra in [
        json!({"joint_allocation":true}),
        json!({"thc_rotation_precision":true}),
    ] {
        let mut bad = spec.clone();
        bad.task.encoding = Some(serde_json::from_value(extra).unwrap());
        assert!(canonical_spec(&bad).is_err());
    }
    let mut legacy = spec.clone();
    let a = legacy.task.active_space.as_mut().unwrap();
    a.construction = None;
    a.diagnostic = None;
    assert_ne!(CacheKey::of(&spec).unwrap(), CacheKey::of(&legacy).unwrap());
}

#[test]
fn exact_short_and_occupied_admission_includes_native_cache_replay() {
    let spec = small();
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
fn stale_factor_metadata_scalars_norms_and_budgets_are_replayed() {
    let spec = small();
    let ctx = Ctx::new();
    let key = CacheKey::of(&spec).unwrap();
    let mut store = SqliteStore::in_memory().unwrap();
    let original = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
    verify(&original);
    for mutation in 0..12 {
        let mut stale = original.clone();
        let r = stale.resource.as_mut().unwrap();
        let b = r.active_space.as_mut().unwrap().bound.as_mut().unwrap();
        match mutation {
            0 => b.factor_input.as_mut().unwrap().source_factors += 1,
            1 => b.factor_input.as_mut().unwrap().actual_factors += 1,
            2 => b.factor_input.as_mut().unwrap().cholesky_threshold *= 2.,
            3 => b.operator_construction = None,
            4 => b.active_scalar_ha += 0.125,
            5 => b.model.push_str("stale"),
            6 => {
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
            7 => r.lambda += 0.125,
            8 => b.factor_input.as_mut().unwrap().source_residual = None,
            9 => b
                .factor_input
                .as_mut()
                .unwrap()
                .source_residual
                .as_mut()
                .unwrap()
                .source
                .push_str("stale"),
            10 => {
                b.factor_input
                    .as_mut()
                    .unwrap()
                    .source_residual
                    .as_mut()
                    .unwrap()
                    .combined_minus_ha += 0.125;
            }
            _ => {
                b.factor_input
                    .as_mut()
                    .unwrap()
                    .source_residual
                    .as_mut()
                    .unwrap()
                    .operator_norm_upper_ha = 0.;
            }
        }
        store.record(&key, &stale, None).unwrap();
        let fresh = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
        assert!(!fresh.run.cached);
        assert_eq!(fresh.resource, original.resource);
    }
    assert_eq!(ctx.memory().used(), 0);
}

struct NoLookup;

#[test]
fn finite_sf_widths_and_consistently_forged_certificates_are_replayed() {
    for bits in [1, 8, 64] {
        let mut spec = small();
        spec.task.encoding =
            Some(serde_json::from_value(json!({"coefficient_bits":bits})).unwrap());
        let ctx = Ctx::new();
        let key = CacheKey::of(&spec).unwrap();
        let mut store = SqliteStore::in_memory().unwrap();
        let original = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
        verify(&original);
        assert!(
            execute_cached(&ctx, &spec, Some(&mut store))
                .unwrap()
                .run
                .cached
        );
        for mutation in 0..10 {
            let mut stale = original.clone();
            let source = stale
                .resource
                .as_ref()
                .unwrap()
                .active_space
                .as_ref()
                .unwrap()
                .bound
                .as_ref()
                .unwrap()
                .factor_input
                .as_ref()
                .unwrap()
                .source_residual
                .as_ref()
                .unwrap()
                .clone();
            let row = &mut stale.resource.as_mut().unwrap().encodings[0];
            let bound = row.sf_operator_bound.as_mut().unwrap();
            match mutation {
                0 => row.sf_operator_bound = None,
                1 => bound.native_method.push_str("stale"),
                2 => bound.scalar_upper_ha += 0.125,
                3 => bound.one_body_upper_ha += 0.125,
                4 => bound.two_body_upper_ha += 0.125,
                5 => bound.combined_minus_ha += 0.125,
                6 => bound.combined_plus_ha += 0.125,
                7 => {
                    // Internal agreement cannot authenticate an actual restored total.
                    bound.restored_total_ha += 0.125;
                    row.energy_offset.as_mut().unwrap().total = bound.restored_total_ha;
                }
                8 => {
                    // Even a consistent smaller Numeric term requires full replay.
                    bound.operator_norm_upper_ha = 0.;
                    bound.scalar_upper_ha = 0.;
                    bound.one_body_upper_ha = 0.;
                    bound.two_body_upper_ha = 0.;
                    bound.combined_minus_ha = source.combined_minus_ha;
                    bound.combined_plus_ha = source.combined_plus_ha;
                    for term in &mut row.budget.as_mut().unwrap().terms {
                        if term.kind == TermKind::Numeric {
                            term.minus = 0.;
                            term.plus = 0.;
                        }
                    }
                }
                _ => {
                    let duplicated = row
                        .budget
                        .as_ref()
                        .unwrap()
                        .terms
                        .iter()
                        .find(|t| t.kind == TermKind::Numeric)
                        .unwrap()
                        .clone();
                    row.budget.as_mut().unwrap().terms.push(duplicated);
                }
            }
            store.record(&key, &stale, None).unwrap();
            let fresh = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
            assert!(!fresh.run.cached);
            assert_eq!(fresh.resource, original.resource);
        }
        assert_eq!(ctx.memory().used(), 0);
    }
}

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
        panic!("incomplete publication")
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
fn factor_source_cancellation_precedes_cache_lookup() {
    for stage in [
        "active_factor_source",
        "ao_eri_source_bounds",
        "ao_eri_source_quartet",
        "ao_eri_source_publish",
        "factor_residual_validate",
        "factor_residual_weights",
        "factor_residual_quartets",
        "factor_residual_publish",
        "factor_bound_validate",
        "factor_bound_transform",
        "factor_bound_products",
        "factor_bound_project",
        "factor_bound_project_publish",
        "factor_bound_actual_products",
        "factor_bound_publish",
        "sf_enclosure_validate",
        "sf_enclosure_tables",
        "sf_enclosure_conditionals",
        "sf_enclosure_one_body",
        "sf_enclosure_two_body",
        "sf_enclosure_publish",
    ] {
        let ctx = Ctx::new();
        let live = ctx
            .clone()
            .with_progress(std::sync::Arc::new(Cancel(ctx.clone(), stage)));
        match execute_cached(&live, &small(), Some(&mut NoLookup)) {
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
fn complete_factor_reports_match_across_worker_counts() {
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
