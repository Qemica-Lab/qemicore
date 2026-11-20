//! Actual selected-fit THC binding, budgets and mandatory source replay.
use super::*;
use qemicore_common::schema::{
    active_bound::{THC_METHOD, THC_MODEL},
    result::EncodingInfo,
};

pub(super) fn finite(mut s: JobSpec, n: usize, cb: u32, rb: u32) -> JobSpec {
    s.task.encoding = Some(serde_json::from_value(json!({"thc":{"rank":n,"max_iterations":0},"thc_rotation_precision":true,"coefficient_bits":cb,"rotation_bits":rb})).unwrap());
    s
}
pub(super) fn row(r: &CalcResult) -> &EncodingInfo {
    r.resource
        .as_ref()
        .unwrap()
        .encodings
        .iter()
        .find(|e| e.encoding == "tensor-hypercontraction")
        .unwrap()
}
fn verify_thc(r: &CalcResult) {
    verify(r);
    let resource = r.resource.as_ref().unwrap();
    let row = row(r);
    let i = row.thc_operator_bound.as_ref().unwrap();
    let a = resource.active_space.as_ref().unwrap();
    let f = a.bound.as_ref().unwrap().factor_input.as_ref().unwrap();
    let prior = f.source_residual.as_ref().unwrap();
    assert_eq!(i.method, THC_METHOD);
    assert_eq!(i.native_method, factorized::thc::METHOD);
    assert_eq!(i.model, THC_MODEL);
    assert_eq!(
        (i.orbitals, i.factors, i.leaves),
        (a.orbitals, f.actual_factors, row.rank)
    );
    assert_eq!(Some(i.coefficient_bits), row.coefficient_bits);
    assert_eq!(Some(i.rotation_bits), row.rotation_bits);
    assert_eq!(i.qpe_precision_ha.to_bits(), resource.precision.to_bits());
    assert_eq!(i.lambda_ha.to_bits(), row.lambda.to_bits());
    let o = row.energy_offset.as_ref().unwrap();
    assert_eq!(
        [
            i.reference_scalar_ha,
            i.common_scalar_ha,
            i.restored_total_ha
        ]
        .map(f64::to_bits),
        [a.core_energy, o.nuclear_repulsion, o.total].map(f64::to_bits)
    );
    let combined = factorized::residual::compose_correction(
        i.operator_norm_upper_ha,
        prior.combined_minus_ha,
        prior.combined_plus_ha,
    )
    .unwrap();
    assert_eq!(
        combined.map(f64::to_bits),
        [i.combined_minus_ha, i.combined_plus_ha].map(f64::to_bits)
    );
    let b = row.budget.as_ref().unwrap();
    let original = resource.budget.as_ref().unwrap();
    assert_eq!(b.terms.len(), original.terms.len() + 1);
    for t in &original.terms {
        assert_eq!(b.terms.iter().filter(|v| *v == t).count(), 1);
    }
    let numeric: Vec<_> = b
        .terms
        .iter()
        .filter(|t| t.kind == TermKind::Numeric)
        .collect();
    assert_eq!(numeric.len(), 1);
    assert_eq!(numeric[0].basis, ConfidenceBasis::Bound);
    assert_eq!(
        numeric[0].source.as_deref(),
        Some(format!("{THC_METHOD}: {THC_MODEL}").as_str())
    );
    assert_eq!(
        [numeric[0].minus, numeric[0].plus].map(f64::to_bits),
        [i.operator_norm_upper_ha.to_bits(); 2]
    );
    assert!(
        !b.terms
            .contains(&row.thc_fit.as_ref().unwrap().replacement_error)
    );
    assert!(row.thc_coefficient_precision.is_some() && row.thc_rotation_precision.is_some());
    assert!(row.sf_operator_bound.is_none() && row.df_operator_bound.is_none());
}

#[test]
fn thc_enclosure_supports_selectors_backends_and_preserves_classical_sf_df() {
    for selector in ["window", "natural", "avas", "entropy"] {
        for fock in ["dense", "direct", "df", "auto"] {
            let mut s = job(selector);
            s.engine.fock = (fock != "auto").then(|| fock.into());
            s.task.encoding = Some(
                serde_json::from_value(json!({"coefficient_bits":8,"rotation_bits":8})).unwrap(),
            );
            let baseline = run(&Ctx::new(), &s);
            let n = baseline.resource.as_ref().unwrap().orbitals;
            let s = finite(s, n, 8, 8);
            let r = run(&Ctx::new(), &s);
            verify_thc(&r);
            assert_eq!(r.energy, baseline.energy);
            assert_eq!(r.unc, baseline.unc);
            let rr = r.resource.as_ref().unwrap();
            let old = baseline.resource.as_ref().unwrap();
            assert_eq!(rr.budget, old.budget);
            assert_eq!(&rr.encodings[..2], old.encodings.as_slice());
            let md = qemicore_common::report::markdown::render(&r).unwrap();
            assert!(md.contains("Outward-composed AO/active/THC correction"));
            assert!(md.contains("replaced by the enclosed THC operator term, not added again"));
        }
    }
}

#[test]
fn thc_fixed_and_searched_objectives_keep_actual_fit_and_legacy_routes() {
    for objective in ["factors", "integrals"] {
        for search in [false, true] {
            let mut value = serde_json::to_value(finite(small(), 3, 8, 8)).unwrap();
            value["task"]["encoding"]["thc"]["objective"] = json!(objective);
            if search {
                value["task"]["encoding"]["thc"]["replacement_target_ha"] = json!(1e-10);
            }
            let s: JobSpec = serde_json::from_value(value).unwrap();
            let r = run(&Ctx::new(), &s);
            verify_thc(&r);
            assert_eq!(
                row(&r).thc_fit.as_ref().unwrap().rank_search.is_some(),
                search
            );
            let mut cost = s.clone();
            cost.task.encoding.as_mut().unwrap().thc_rotation_precision = Some(false);
            let old = run(&Ctx::new(), &cost);
            assert!(row(&old).thc_operator_bound.is_none());
            assert_eq!(row(&r).thc_fit, row(&old).thc_fit);
            assert_eq!(
                row(&r).thc_coefficient_precision,
                row(&old).thc_coefficient_precision
            );
            assert_eq!(row(&r).energy_offset, row(&old).energy_offset);
            let a = cost.task.active_space.as_mut().unwrap();
            a.diagnostic = None;
            a.construction = None;
            cost.task.encoding.as_mut().unwrap().thc_rotation_precision = Some(true);
            assert!(row(&run(&Ctx::new(), &cost)).thc_operator_bound.is_none());
            let canonical = canonical_spec(&s).unwrap();
            assert_eq!(canonical_spec(&canonical).unwrap(), canonical);
            assert_eq!(
                canonical_spec(&JobSpec::from_toml(&canonical.to_toml().unwrap()).unwrap())
                    .unwrap(),
                canonical
            );
        }
    }
}

#[test]
fn thc_missing_and_forged_certificates_require_fresh_source_replay() {
    for (cb, rb) in [(1, 3), (8, 8), (64, 64)] {
        let s = finite(small(), 3, cb, rb);
        let ctx = Ctx::new();
        let key = CacheKey::of(&s).unwrap();
        let mut store = SqliteStore::in_memory().unwrap();
        let original = execute_cached(&ctx, &s, Some(&mut store)).unwrap();
        verify_thc(&original);
        assert!(
            execute_cached(&ctx, &s, Some(&mut store))
                .unwrap()
                .run
                .cached
        );
        for mutation in 0..18 {
            let mut stale = original.clone();
            let row = stale
                .resource
                .as_mut()
                .unwrap()
                .encodings
                .iter_mut()
                .find(|e| e.encoding == "tensor-hypercontraction")
                .unwrap();
            let i = row.thc_operator_bound.as_mut().unwrap();
            match mutation {
                0 => row.thc_operator_bound = None,
                1 => i.native_method.push_str("stale"),
                2 => i.factors += 1,
                3 => i.leaves += 1,
                4 => i.rotation_bits = 4,
                5 => i.qpe_precision_ha *= 2.,
                6 => i.scalar_upper_ha += 0.125,
                7 => i.one_body_upper_ha += 0.125,
                8 => i.two_body_upper_ha += 0.125,
                9 => i.combined_minus_ha += 0.125,
                10 => i.combined_plus_ha += 0.125,
                11 => {
                    i.restored_total_ha += 0.125;
                    row.energy_offset.as_mut().unwrap().total = i.restored_total_ha;
                }
                12 => {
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
                13 => row
                    .budget
                    .as_mut()
                    .unwrap()
                    .terms
                    .push(row.thc_fit.as_ref().unwrap().replacement_error.clone()),
                14 => {
                    let b = row.budget.as_mut().unwrap();
                    let t = b.terms.last().unwrap().clone();
                    b.terms.push(t);
                }
                15 => row.thc_rotation_precision.as_mut().unwrap().rotation_bound += 0.125,
                16 => row.thc_coefficient_precision.as_mut().unwrap().bound += 0.125,
                _ => row.thc_fit.as_mut().unwrap().loss_history[0] += 0.125,
            }
            store.record(&key, &stale, None).unwrap();
            let fresh = execute_cached(&ctx, &s, Some(&mut store)).unwrap();
            assert!(!fresh.run.cached, "mutation {mutation}");
            assert_eq!(fresh.resource, original.resource);
        }
        let mut wire = serde_json::to_value(&original).unwrap();
        wire["resource"]["encodings"][2]["thc_operator_bound"]["future_field"] = json!(true);
        let additive: CalcResult = serde_json::from_value(wire).unwrap();
        assert_eq!(additive.resource, original.resource);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn thc_exact_short_occupied_admission_and_live_cancellation_include_binding() {
    let s = finite(small(), 3, 64, 64);
    let bytes = plan(&s, u64::MAX).unwrap().memory.required_bytes;
    let ctx = Ctx::new().with_memory_limit(bytes);
    let mut store = SqliteStore::in_memory().unwrap();
    verify_thc(&execute_cached(&ctx, &s, Some(&mut store)).unwrap());
    assert!(
        execute_cached(&ctx, &s, Some(&mut store))
            .unwrap()
            .run
            .cached
    );
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert_eq!(
        execute_cached(&short, &s, Some(&mut store))
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    let owner = ctx.reserve_memory(1).unwrap();
    assert_eq!(
        execute_cached(&ctx, &s, Some(&mut store))
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    drop(owner);
    for stage in [
        "thc_enclosure_binding",
        "thc_enclosure_validate",
        "thc_enclosure_tables",
        "thc_enclosure_orbitals",
        "thc_enclosure_probabilities",
        "thc_enclosure_one_body",
        "thc_enclosure_two_body",
        "thc_enclosure_publish",
        "thc_enclosure_binding_publish",
    ] {
        let ctx = Ctx::new();
        let live = ctx
            .clone()
            .with_progress(std::sync::Arc::new(Cancel(ctx.clone(), stage)));
        match execute_cached(&live, &s, Some(&mut NoLookup)) {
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
fn thc_complete_resource_reports_are_worker_identical() {
    let s = finite(job("natural"), 4, 8, 8);
    let expected = serde_json::to_vec(&run(&Ctx::new(), &s).resource).unwrap();
    for n in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build()
            .unwrap();
        let result = pool.install(|| run(&Ctx::new(), &s));
        assert_eq!(serde_json::to_vec(&result.resource).unwrap(), expected);
    }
}

#[test]
fn thc_enclosed_route_refuses_uncovered_allocation() {
    let s = finite(small(), 3, 8, 8);
    let mut wire = serde_json::to_value(&s).unwrap();
    wire["task"]["encoding"]["joint_allocation"] = json!(true);
    let parsed = serde_json::from_value::<JobSpec>(wire).unwrap();
    assert!(canonical_spec(&parsed).is_err());
    let mut dense = s;
    dense.engine.cholesky_threshold = None;
    assert!(canonical_spec(&dense).is_err());
}

#[test]
fn thc_full_water_pair_rank_fits_planned_memory_and_bounded_cache_payload() {
    let mut s = job("window");
    let active = s.task.active_space.as_mut().unwrap();
    active.orbitals = 7;
    active.electrons = 10;
    let s = finite(s, 28, 64, 64);
    let bytes = plan(&s, u64::MAX).unwrap().memory.required_bytes;
    let ctx = Ctx::new().with_memory_limit(bytes);
    let mut store = SqliteStore::in_memory().unwrap();
    let result = execute_cached(&ctx, &s, Some(&mut store)).unwrap();
    verify_thc(&result);
    assert_eq!(row(&result).rank, 28);
    assert!(result.to_json().unwrap().len() < (1 << 20));
    assert!(
        execute_cached(&ctx, &s, Some(&mut store))
            .unwrap()
            .run
            .cached
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn thc_reconstructs_actual_molecular_sources_and_restoration_independently() {
    for geometry in ["H 0 0 0\nH 0 0 0.74", "Li 0 0 0\nH 0 0 1.6"] {
        for fock in ["dense", "direct", "df"] {
            for threshold in [1e-8, 0.05] {
                reconstruct_thc(geometry, fock, threshold, None);
            }
        }
    }
}
pub(super) fn reconstruct_thc(
    geometry: &str,
    fock: &str,
    threshold: f64,
    preparation: Option<u32>,
) {
    use qemicore_ints::{
        Derivative, IntegralEngine, Screening, backend::native::MdEngine, cholesky,
    };
    let ctx = Ctx::new();
    let mut s = finite(small(), 3, 8, 8);
    s.task.encoding.as_mut().unwrap().thc_preparation_bits = preparation;
    s.mol.geom = geometry.into();
    s.engine.fock = Some(fock.into());
    s.engine.cholesky_threshold = Some(threshold);
    let r = run(&ctx, &s);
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
    let mol = qemicore_mol::io::xyz::parse(geometry, 0, 1).unwrap();
    let basis = qemicore_basis::BasisSet::build("STO-3G", &mol).unwrap();
    let resolved = qemicore_workflow::settings::resolve(&s).unwrap();
    let reference = qemicore_scf::rhf::run(&ctx, &mol, &basis, &MdEngine, resolved.scf).unwrap();
    let h = reconstruct::core_hamiltonian(&ctx, &mol, &basis);
    let chol = if fock == "dense" {
        let eri = MdEngine
            .eri_dense(&ctx, &basis, Screening::default(), Derivative::Value)
            .unwrap();
        cholesky::decompose(&ctx, &eri, basis.n_functions(), threshold).unwrap()
    } else {
        cholesky::decompose_direct(&ctx, &basis, threshold, Screening::default()).unwrap()
    };
    let source = reconstruct::matrices(&chol);
    let p = factorized::project(
        &ctx,
        factorized::Source {
            one_body: &h,
            factors: &source,
            coefficients: &reference.coefficients,
        },
        qemicore_resource::budget::active_subspace::determinants::Space {
            core: b.core.iter().fold(0, |mask, p| mask | (1 << p)),
            active: b.active.iter().fold(0, |mask, p| mask | (1 << p)),
        },
    )
    .unwrap();
    let actual = reconstruct::matrices(
        &cholesky::decompose_vectors(&ctx, &p.factors, p.one_body.rows(), threshold).unwrap(),
    );
    verify_native_thc(
        &ctx,
        &p,
        &actual,
        mol.nuclear_repulsion().unwrap(),
        row(&r),
        resolved.encoding.as_ref().unwrap(),
    );
}

fn verify_native_thc(
    ctx: &Ctx,
    p: &factorized::Hamiltonian,
    actual: &[qemicore_tensor::dense::Matrix<f64>],
    nuclear: f64,
    row: &EncodingInfo,
    settings: &qemicore_workflow::settings::EncodingSettings,
) {
    let fit_settings = settings.thc.unwrap();
    let leaves =
        qemicore_resource::thc::pair_leaves(ctx, p.one_body.rows(), fit_settings.rank).unwrap();
    let fit = qemicore_resource::thc::fit_thc(ctx, actual, &leaves, fit_settings.fit).unwrap();
    let i = row.thc_operator_bound.as_ref().unwrap();
    let native = qemicore_resource::encoding::thc::analyze(
        ctx,
        &p.one_body,
        &fit,
        i.qpe_precision_ha,
        settings.precision,
    )
    .unwrap();
    let restored = native.electronic_offset + nuclear + p.core_energy;
    assert_eq!(
        restored.to_bits(),
        row.energy_offset.as_ref().unwrap().total.to_bits()
    );
    let evidence = factorized::thc::run(
        ctx,
        factorized::Active {
            one_body: &p.one_body,
            factors: actual,
            scalar_ha: p.core_energy,
        },
        &fit,
        restored,
        nuclear,
        factorized::thc::Settings {
            coefficient_bits: settings.precision.coefficient_bits,
            rotation_bits: settings.precision.rotation_bits,
            qpe_precision_ha: i.qpe_precision_ha,
        },
    )
    .unwrap();
    assert_eq!(
        [
            evidence.scalar_upper_ha(),
            evidence.one_body_upper_ha(),
            evidence.two_body_upper_ha(),
            evidence.operator_norm_upper_ha()
        ]
        .map(f64::to_bits),
        [
            i.scalar_upper_ha,
            i.one_body_upper_ha,
            i.two_body_upper_ha,
            i.operator_norm_upper_ha
        ]
        .map(f64::to_bits)
    );
    if let Some(bits) = settings.thc_preparation_bits {
        let a = qemicore_resource::encoding::thc::preparation::analyze(
            ctx,
            &p.one_body,
            &fit,
            i.qpe_precision_ha,
            settings.precision,
            bits,
        )
        .unwrap();
        super::thc_preparation_binding::verify_native(ctx, row, &evidence, a.preparation);
    }
}
