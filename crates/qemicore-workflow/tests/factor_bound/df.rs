//! Explicit finite-angle DF adoption; old diagnostics are not counted again.
use super::*;
use qemicore_common::schema::{
    active_bound::{DF_METHOD, DF_MODEL},
    result::{EncodingInfo, ResourceInfo},
};

fn finite(mut spec: JobSpec, cb: u32, rb: u32) -> JobSpec {
    spec.task.encoding = Some(
        serde_json::from_value(json!({
            "coefficient_bits":cb,"rotation_bits":rb,"df_rotation_precision":true
        }))
        .unwrap(),
    );
    spec
}
fn df_row(r: &CalcResult) -> &EncodingInfo {
    r.resource
        .as_ref()
        .unwrap()
        .encodings
        .iter()
        .find(|e| e.encoding == "double-factorization")
        .unwrap()
}
pub(super) fn verify_binding(r: &ResourceInfo, row: &EncodingInfo) {
    let i = row.df_operator_bound.as_ref().unwrap();
    let active = r.active_space.as_ref().unwrap();
    let root = active.bound.as_ref().unwrap();
    let f = root.factor_input.as_ref().unwrap();
    assert_eq!(i.method, DF_METHOD);
    assert_eq!(i.native_method, factorized::df::METHOD);
    assert_eq!(i.model, DF_MODEL);
    assert_eq!(i.orbitals, active.orbitals);
    assert_eq!(i.factors, f.actual_factors);
    assert_eq!(i.retained_factors, row.rank);
    assert_eq!(Some(i.eigenvectors), row.eigenvectors);
    assert_eq!(Some(i.coefficient_bits), row.coefficient_bits);
    assert_eq!(Some(i.rotation_bits), row.rotation_bits);
    assert_eq!(i.threshold_ha.to_bits(), f.cholesky_threshold.to_bits());
    assert_eq!(i.lambda_ha.to_bits(), row.lambda.to_bits());
    let o = row.energy_offset.as_ref().unwrap();
    assert_eq!(
        [
            i.reference_scalar_ha,
            i.common_scalar_ha,
            i.restored_total_ha
        ]
        .map(f64::to_bits),
        [active.core_energy, o.nuclear_repulsion, o.total].map(f64::to_bits)
    );
    let source = f.source_residual.as_ref().unwrap();
    let correction = factorized::residual::compose_correction(
        i.operator_norm_upper_ha,
        source.combined_minus_ha,
        source.combined_plus_ha,
    )
    .unwrap();
    assert_eq!(
        correction.map(f64::to_bits),
        [i.combined_minus_ha, i.combined_plus_ha].map(f64::to_bits)
    );
    let b = row.budget.as_ref().unwrap();
    assert_eq!(b.terms.len(), r.budget.as_ref().unwrap().terms.len() + 1);
    for term in &r.budget.as_ref().unwrap().terms {
        assert_eq!(b.terms.iter().filter(|t| *t == term).count(), 1);
    }
    let terms: Vec<_> = b
        .terms
        .iter()
        .filter(|t| t.kind == TermKind::Numeric)
        .collect();
    assert_eq!(terms.len(), 1);
    assert_eq!(terms[0].basis, ConfidenceBasis::Bound);
    assert_eq!(
        terms[0].source.as_deref(),
        Some(format!("{DF_METHOD}: {DF_MODEL}").as_str())
    );
    assert_eq!(
        [terms[0].minus, terms[0].plus].map(f64::to_bits),
        [i.operator_norm_upper_ha.to_bits(); 2]
    );
    assert!(
        !b.terms.iter().any(|t| t.source.as_deref().is_some_and(|s| [
            "second-factorization:",
            "DF normal-ordering",
            "DF coefficient precision:",
            "DF orbital rotation precision:"
        ]
        .iter()
        .any(|prefix| s.starts_with(prefix))))
    );
    assert!(row.df_coefficient_precision.is_some() && row.df_rotation_precision.is_some());
    assert!(row.sf_operator_bound.is_none());
    assert!(row.model.contains(DF_MODEL));
}

#[test]
fn explicit_df_enclosure_covers_selectors_fock_paths_and_preserves_other_results() {
    for selector in ["window", "natural", "avas", "entropy"] {
        for fock in ["dense", "direct", "df", "auto"] {
            let mut spec = finite(job(selector), 8, 8);
            spec.engine.fock = (fock != "auto").then(|| fock.into());
            let r = run(&Ctx::new(), &spec);
            verify(&r);
            let row = df_row(&r);
            verify_binding(r.resource.as_ref().unwrap(), row);
            let mut baseline = spec.clone();
            baseline
                .task
                .encoding
                .as_mut()
                .unwrap()
                .df_rotation_precision = Some(false);
            let old = run(&Ctx::new(), &baseline);
            assert_eq!(r.energy, old.energy);
            assert_eq!(r.unc, old.unc);
            assert_eq!(
                r.resource.as_ref().unwrap().budget,
                old.resource.as_ref().unwrap().budget
            );
            assert_eq!(
                r.resource.as_ref().unwrap().encodings[0],
                old.resource.as_ref().unwrap().encodings[0]
            );
            assert_eq!(
                row.df_coefficient_precision,
                df_row(&old).df_coefficient_precision
            );
            assert_eq!(row.lambda.to_bits(), df_row(&old).lambda.to_bits());
            assert!(df_row(&old).df_operator_bound.is_none());
            let markdown = qemicore_common::report::markdown::render(&r).unwrap();
            assert!(markdown.contains("Outward-composed AO/active/DF correction"));
            assert!(markdown.contains("Descriptive legacy rotation diagnostic only"));
            assert!(
                markdown.contains("replaced by the enclosed DF operator term, not added again")
            );
        }
    }
}

#[test]
fn df_requests_canonicalize_and_cost_only_or_legacy_jobs_do_not_gain_evidence() {
    let spec = finite(small(), 8, 8);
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
    let mut cost_only = spec.clone();
    cost_only
        .task
        .encoding
        .as_mut()
        .unwrap()
        .df_rotation_precision = None;
    assert_ne!(
        CacheKey::of(&spec).unwrap(),
        CacheKey::of(&cost_only).unwrap()
    );
    assert!(
        df_row(&run(&Ctx::new(), &cost_only))
            .df_operator_bound
            .is_none()
    );
    let mut legacy = spec.clone();
    let active = legacy.task.active_space.as_mut().unwrap();
    active.diagnostic = None;
    active.construction = None;
    let old = run(&Ctx::new(), &legacy);
    assert!(df_row(&old).df_operator_bound.is_none());
    assert!(df_row(&old).df_rotation_precision.is_some());
    for extra in [
        json!({"joint_allocation":true}),
        json!({"thc_rotation_precision":true}),
    ] {
        let mut bad = serde_json::to_value(&spec).unwrap();
        for (key, value) in extra.as_object().unwrap() {
            bad["task"]["encoding"][key] = value.clone();
        }
        let bad: JobSpec = serde_json::from_value(bad).unwrap();
        assert!(canonical_spec(&bad).is_err());
    }
}

#[test]
fn df_certificates_are_replayed_after_missing_or_consistently_forged_fields() {
    for (cb, rb) in [(1, 3), (8, 8), (64, 64)] {
        let spec = finite(small(), cb, rb);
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
        for mutation in 0..16 {
            let mut stale = original.clone();
            let row = stale
                .resource
                .as_mut()
                .unwrap()
                .encodings
                .iter_mut()
                .find(|e| e.encoding == "double-factorization")
                .unwrap();
            let i = row.df_operator_bound.as_mut().unwrap();
            match mutation {
                0 => row.df_operator_bound = None,
                1 => i.native_method.push_str("stale"),
                2 => i.threshold_ha *= 2.,
                3 => i.rotation_bits = 4,
                4 => i.factors += 1,
                5 => i.retained_factors += 1,
                6 => i.eigenvectors += 1,
                7 => i.scalar_upper_ha += 0.125,
                8 => i.one_body_upper_ha += 0.125,
                9 => i.two_body_upper_ha += 0.125,
                10 => i.combined_minus_ha += 0.125,
                11 => i.combined_plus_ha += 0.125,
                12 => {
                    i.restored_total_ha += 0.125;
                    row.energy_offset.as_mut().unwrap().total = i.restored_total_ha;
                }
                13 => {
                    i.scalar_upper_ha = 0.;
                    i.one_body_upper_ha = 0.;
                    i.two_body_upper_ha = 0.;
                    i.operator_norm_upper_ha = 0.;
                    for t in &mut row.budget.as_mut().unwrap().terms {
                        if t.kind == TermKind::Numeric {
                            t.minus = 0.;
                            t.plus = 0.;
                        }
                    }
                }
                14 => {
                    let budget = row.budget.as_mut().unwrap();
                    let t = budget
                        .terms
                        .iter()
                        .find(|t| t.kind == TermKind::Numeric)
                        .unwrap()
                        .clone();
                    budget.terms.push(t);
                }
                _ => {
                    row.df_rotation_precision.as_mut().unwrap().rotation_bound += 0.125;
                }
            }
            store.record(&key, &stale, None).unwrap();
            let fresh = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
            assert!(!fresh.run.cached, "mutation {mutation}");
            assert_eq!(fresh.resource, original.resource);
        }
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn df_native_workspace_is_included_in_exact_short_and_occupied_cache_admission() {
    let spec = finite(small(), 64, 64);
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
fn df_live_cancellation_precedes_cache_lookup_and_publication() {
    let spec = finite(small(), 8, 8);
    for stage in [
        "df_enclosure_validate",
        "df_enclosure_eigensystems",
        "df_enclosure_tables",
        "df_enclosure_conditionals",
        "orbital_enclosure_validate",
        "orbital_enclosure_pi",
        "orbital_enclosure_rotations",
        "orbital_enclosure_projector",
        "orbital_enclosure_publish",
        "df_enclosure_one_body",
        "df_enclosure_two_body",
        "df_enclosure_publish",
    ] {
        let ctx = Ctx::new();
        let live = ctx
            .clone()
            .with_progress(std::sync::Arc::new(Cancel(ctx.clone(), stage)));
        match execute_cached(&live, &spec, Some(&mut NoLookup)) {
            Err(e) => assert_eq!(e.code(), "CANCELLED"),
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
fn df_complete_resource_reports_are_identical_across_worker_counts() {
    let spec = finite(job("natural"), 8, 8);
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

#[test]
fn df_final_factors_and_actual_restoration_are_independently_reconstructed() {
    for geometry in ["H 0 0 0\nH 0 0 0.74", "Li 0 0 0\nH 0 0 1.6"] {
        for threshold in [1e-8, 0.05] {
            for fock in ["dense", "direct", "df"] {
                reconstruct::reconstruct(geometry, threshold, fock, true);
            }
        }
    }
}
