//! Public exact-control evidence, nonduplicated budgets and authenticated cache.
use super::*;
use qemicore_common::schema::{uniform_bound::METHOD, uniform_preparation::Spec};

fn finite(mut s: JobSpec, bits: u32, rotations: bool) -> JobSpec {
    s.task.encoding = Some(
        serde_json::from_value(json!({
            "coefficient_bits":bits,"rotation_bits":bits.max(3),
            "df_rotation_precision":rotations,
            "uniform_preparation":{"root_bits":bits.max(3),"conditional_bits":bits.max(3)}
        }))
        .unwrap(),
    );
    s
}

pub(super) fn verify_uniform(r: &CalcResult) {
    let resource = r.resource.as_ref().unwrap();
    for row in &resource.encodings {
        let point = row.uniform_preparation.as_ref().unwrap();
        let Some(i) = &point.enclosure else {
            assert_eq!(row.encoding, "double-factorization");
            assert!(row.df_operator_bound.is_none());
            continue;
        };
        assert_eq!(i.method, METHOD);
        assert_eq!(i.native_method, factorized::uniform::METHOD);
        assert_eq!(i.lambda_ha.to_bits(), row.lambda.to_bits());
        assert_eq!(
            i.restored_total_ha.to_bits(),
            row.energy_offset.as_ref().unwrap().total.to_bits()
        );
        assert_eq!(i.branches.len(), row.rank + 1);
        let counts: u128 = i
            .branches
            .iter()
            .map(|b| b.count.parse::<u128>().unwrap())
            .sum();
        assert_eq!(counts.to_string(), i.denominator);
        assert_eq!(counts, ((row.rank + 1) as u128) << i.coefficient_bits);
        for (b, old) in i.branches.iter().zip(&point.branches) {
            assert_eq!(b.label, old.label);
            assert_eq!(b.preparation.valid_states, old.preparation.valid_states);
            assert_eq!(b.preparation.angle_bits, point.conditional_bits);
            assert!(b.probability[0] <= b.probability[1]);
        }
        let base = if let Some(b) = &row.sf_operator_bound {
            assert_eq!(i.base_method, b.method);
            [b.combined_minus_ha, b.combined_plus_ha]
        } else {
            let b = row.df_operator_bound.as_ref().unwrap();
            assert_eq!(i.base_method, b.method);
            [b.combined_minus_ha, b.combined_plus_ha]
        };
        assert_eq!(
            factorized::residual::compose_correction(i.operator_norm_upper_ha, base[0], base[1])
                .unwrap()
                .map(f64::to_bits),
            [i.combined_minus_ha, i.combined_plus_ha].map(f64::to_bits)
        );
        let budget = row.budget.as_ref().unwrap();
        assert_eq!(
            budget.terms.len(),
            resource.budget.as_ref().unwrap().terms.len() + 2
        );
        assert_eq!(
            budget
                .terms
                .iter()
                .filter(|t| t.kind == TermKind::Numeric)
                .count(),
            2
        );
        for term in &resource.budget.as_ref().unwrap().terms {
            assert_eq!(budget.terms.iter().filter(|t| *t == term).count(), 1);
        }
        let terms: Vec<_> = budget
            .terms
            .iter()
            .filter(|t| t.source.as_deref().is_some_and(|s| s.starts_with(METHOD)))
            .collect();
        assert_eq!(terms.len(), 1);
        assert_eq!(terms[0].basis, ConfidenceBasis::Bound);
        assert_eq!(
            [terms[0].minus, terms[0].plus].map(f64::to_bits),
            [i.operator_norm_upper_ha.to_bits(); 2]
        );
        assert!(!budget.terms.iter().any(|t| {
            t.source
                .as_deref()
                .is_some_and(|s| s.starts_with("SF/DF uniform preparation:"))
        }));
    }
    let text = qemicore_common::report::markdown::render(r).unwrap();
    assert!(text.contains("Descriptive legacy uniform diagnostic only"));
    assert!(text.contains("Outward-composed AO/active/encoding/uniform correction"));
}

#[test]
fn uniform_binding_covers_selectors_fock_paths_and_preserves_base_evidence() {
    for selector in ["window", "natural", "avas", "entropy"] {
        for fock in [Some("dense"), Some("direct"), Some("df"), None] {
            let mut spec = finite(job(selector), 8, true);
            spec.engine.fock = fock.map(str::to_string);
            let actual = run(&Ctx::new(), &spec);
            verify_uniform(&actual);
            let mut baseline = spec.clone();
            baseline.task.encoding.as_mut().unwrap().uniform_preparation = None;
            let baseline = run(&Ctx::new(), &baseline);
            assert_eq!(actual.energy, baseline.energy);
            assert_eq!(actual.unc, baseline.unc);
            let (a, b) = (actual.resource.unwrap(), baseline.resource.unwrap());
            assert_eq!(a.budget, b.budget);
            for (a, b) in a.encodings.iter().zip(b.encodings) {
                assert_eq!(a.sf_operator_bound, b.sf_operator_bound);
                assert_eq!(a.df_operator_bound, b.df_operator_bound);
                assert_eq!(a.energy_offset, b.energy_offset);
                assert_eq!(a.lambda.to_bits(), b.lambda.to_bits());
            }
        }
    }
}

#[test]
fn uniform_requires_explicit_controls_and_preserves_cost_only_df_and_legacy_jobs() {
    for bits in [1, 8, 64] {
        let spec = finite(small(), bits, false);
        let canonical = canonical_spec(&spec).unwrap();
        assert_eq!(
            canonical_spec(&JobSpec::from_toml(&canonical.to_toml().unwrap()).unwrap()).unwrap(),
            canonical
        );
        assert_eq!(
            CacheKey::of(&spec).unwrap(),
            CacheKey::of(&canonical).unwrap()
        );
        let actual = run(&Ctx::new(), &spec);
        verify_uniform(&actual);
        assert!(
            actual.resource.as_ref().unwrap().encodings[1]
                .uniform_preparation
                .as_ref()
                .unwrap()
                .enclosure
                .is_none()
        );
        let mut legacy = spec.clone();
        let a = legacy.task.active_space.as_mut().unwrap();
        a.diagnostic = None;
        a.construction = None;
        let old = run(&Ctx::new(), &legacy);
        assert!(
            old.resource.unwrap().encodings.iter().all(|r| r
                .uniform_preparation
                .as_ref()
                .unwrap()
                .enclosure
                .is_none())
        );
        let mut absent = spec.clone();
        absent.task.encoding.as_mut().unwrap().uniform_preparation = None;
        assert!(
            run(&Ctx::new(), &absent)
                .resource
                .unwrap()
                .encodings
                .iter()
                .all(|r| r.uniform_preparation.is_none())
        );
        for width in [0, 2, 65] {
            let mut bad = spec.clone();
            bad.task.encoding.as_mut().unwrap().uniform_preparation = Some(Spec {
                root_bits: width,
                conditional_bits: 8,
            });
            assert!(canonical_spec(&bad).is_err());
        }
    }
}

#[test]
fn uniform_cache_replays_exact_controls_and_consistently_forged_evidence() {
    for bits in [1, 8, 64] {
        let spec = finite(small(), bits, true);
        let ctx = Ctx::new();
        let key = CacheKey::of(&spec).unwrap();
        let mut store = SqliteStore::in_memory().unwrap();
        let original = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
        verify_uniform(&original);
        let mut future = serde_json::to_value(&original).unwrap();
        future["resource"]["encodings"][0]["uniform_preparation"]["enclosure"]["future"] =
            json!(true);
        let decoded: CalcResult = serde_json::from_value(future).unwrap();
        assert_eq!(decoded.resource, original.resource);
        assert!(
            execute_cached(&ctx, &spec, Some(&mut store))
                .unwrap()
                .run
                .cached
        );
        for row in 0..2 {
            for mutation in 0..16 {
                let mut stale = original.clone();
                let row = &mut stale.resource.as_mut().unwrap().encodings[row];
                let point = row.uniform_preparation.as_mut().unwrap();
                let i = point.enclosure.as_mut().unwrap();
                match mutation {
                    0 => point.enclosure = None,
                    1 => i.native_method.push_str("stale"),
                    2 => i.base_method.push_str("stale"),
                    3 => i.denominator.push('0'),
                    4 => i.root.numerator = Some("123".into()),
                    5 => i.root.failure[1] += 0.125,
                    6 => i.root.success[0] -= 0.125,
                    7 => i.branches[0].count.push('0'),
                    8 => i.branches[0].label += 1,
                    9 => i.branches[0].preparation.numerator = Some("456".into()),
                    10 => i.branches[0].probability[0] += 0.125,
                    11 => i.branches[0].operator_upper += 0.125,
                    12 => i.combined_plus_ha += 0.125,
                    13 => {
                        let forged = if i.operator_norm_upper_ha == 0. {
                            0.125
                        } else {
                            0.
                        };
                        i.operator_norm_upper_ha = forged;
                        i.root_upper_ha = forged;
                        i.conditional_upper_ha = 0.;
                        for b in &mut i.branches {
                            b.weighted_upper_ha = 0.;
                        }
                        for t in &mut row.budget.as_mut().unwrap().terms {
                            if t.source.as_deref().is_some_and(|s| s.starts_with(METHOD)) {
                                t.minus = forged;
                                t.plus = forged;
                            }
                        }
                    }
                    14 => {
                        let b = row.budget.as_mut().unwrap();
                        let t = b.terms.last().unwrap().clone();
                        b.terms.push(t);
                    }
                    _ => point.bound += 0.125,
                }
                assert_ne!(
                    stale.resource, original.resource,
                    "ineffective mutation {mutation}"
                );
                store.record(&key, &stale, None).unwrap();
                let fresh = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
                assert!(!fresh.run.cached, "mutation {mutation}, bits {bits}");
                assert_eq!(fresh.resource, original.resource);
            }
        }
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn uniform_exact_short_occupied_admission_and_live_cancellation() {
    let spec = finite(small(), 64, true);
    let bytes = plan(&spec, u64::MAX).unwrap().memory.required_bytes;
    let ctx = Ctx::new().with_memory_limit(bytes);
    let mut store = SqliteStore::in_memory().unwrap();
    verify_uniform(&execute_cached(&ctx, &spec, Some(&mut store)).unwrap());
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
    let occupied = ctx.reserve_memory(1).unwrap();
    assert_eq!(
        execute_cached(&ctx, &spec, Some(&mut store))
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    drop(occupied);
    assert_eq!(ctx.memory().used(), 0);
    for stage in [
        "uniform_enclosure_validate",
        "uniform_enclosure_root",
        "uniform_enclosure_probability",
        "uniform_enclosure_conditional",
        "uniform_enclosure_accumulate",
        "uniform_enclosure_publish",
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
fn uniform_complete_reports_are_identical_across_worker_counts() {
    let spec = finite(job("natural"), 8, true);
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
fn uniform_actual_factor_controls_are_independently_reconstructed() {
    for geometry in ["H 0 0 0\nH 0 0 0.74", "Li 0 0 0\nH 0 0 1.6"] {
        for threshold in [1e-8, 0.05] {
            for fock in ["dense", "direct", "df"] {
                reconstruct::reconstruct_with_uniform(geometry, threshold, fock, true, true);
            }
        }
    }
}

pub(super) fn verify_native(
    ctx: &Ctx,
    corrected: &qemicore_tensor::dense::Matrix<f64>,
    actual: &[qemicore_tensor::dense::Matrix<f64>],
    threshold: f64,
    row: &qemicore_common::schema::result::EncodingInfo,
) {
    use qemicore_resource::encoding::{self, uniform_encoding as adapter};
    let declared = row.uniform_preparation.as_ref().unwrap();
    let i = declared.enclosure.as_ref().unwrap();
    let angles = adapter::AngleBits {
        root: declared.root_bits,
        conditional: declared.conditional_bits,
    };
    if row.encoding == "single-factorization" {
        let a = adapter::single(ctx, corrected, actual, i.coefficient_bits, angles).unwrap();
        compare_native(ctx, i, &a.coefficients.root, &a.preparation);
    } else {
        let factors = encoding::double_factorize(ctx, actual, threshold).unwrap();
        let a = adapter::double(ctx, corrected, &factors, i.coefficient_bits, angles).unwrap();
        compare_native(ctx, i, &a.coefficients.root, &a.preparation);
        assert_eq!(
            i.branches.iter().map(|b| b.label).collect::<Vec<_>>(),
            a.coefficients.root_labels
        );
    }
}

fn compare_native(
    ctx: &Ctx,
    i: &qemicore_common::schema::uniform_bound::Info,
    table: &qemicore_resource::encoding::alias::Table<'_>,
    prepared: &qemicore_resource::encoding::uniform_nested::Analysis<'_>,
) {
    use factorized::uniform::{Control, run_nested};
    let controls: Vec<_> = prepared
        .branches
        .iter()
        .map(|b| Control::from_prepared(&b.preparation))
        .collect();
    let evidence = run_nested(
        ctx,
        prepared.lambda.as_hartree(),
        Control::from_prepared(&prepared.root),
        table,
        &controls,
    )
    .unwrap();
    assert_eq!(i.denominator, table.denominator().to_string());
    assert_eq!(
        i.root.numerator,
        evidence.root().control().numerator.map(|v| v.to_string())
    );
    assert_eq!(
        i.root.failure.map(f64::to_bits),
        evidence.root().failure().map(f64::to_bits)
    );
    for (k, (a, b)) in i.branches.iter().zip(evidence.branches()).enumerate() {
        assert_eq!(a.count, table.counts()[k].to_string());
        assert_eq!(
            a.preparation.numerator,
            b.preparation.control().numerator.map(|v| v.to_string())
        );
        assert_eq!(
            a.preparation.failure.map(f64::to_bits),
            b.preparation.failure().map(f64::to_bits)
        );
        assert_eq!(
            a.probability.map(f64::to_bits),
            b.probability.map(f64::to_bits)
        );
        assert_eq!(a.weighted_upper_ha.to_bits(), b.weighted_upper_ha.to_bits());
    }
    assert_eq!(
        [
            i.root_upper_ha,
            i.conditional_upper_ha,
            i.operator_norm_upper_ha
        ]
        .map(f64::to_bits),
        [
            evidence.root_upper_ha(),
            evidence.conditional_upper_ha(),
            evidence.operator_norm_upper_ha()
        ]
        .map(f64::to_bits)
    );
}
