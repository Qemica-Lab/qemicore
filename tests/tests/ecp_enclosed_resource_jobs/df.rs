//! Actual finite DF control binding and ordered paired-source comparison.
use super::{
    CalcResult, Ctx, JobSpec, Status, canonical_spec, execute, job, native, plan_with_ctx,
};
use qemicore_common::schema::{
    ecp::factor,
    error_term::{ConfidenceBasis, TermKind},
    job::EncodingSpec,
    result::EncodingInfo,
};
use qemicore_resource::{
    budget::active_subspace::determinants::{
        Space,
        transformed::{
            comparison,
            factorized::{Active, df, residual},
            projection,
        },
    },
    encoding,
};
use qemicore_tensor::dense::Matrix;
use serde_json::json;

fn request(family: &str, selection: &str) -> JobSpec {
    let mut spec = job(family, selection);
    spec.task.encoding = Some(EncodingSpec {
        df_rotation_precision: Some(true),
        ..Default::default()
    });
    spec
}

fn row(result: &CalcResult) -> &EncodingInfo {
    result
        .resource
        .as_ref()
        .unwrap()
        .encodings
        .iter()
        .find(|r| r.encoding == "double-factorization")
        .unwrap()
}

fn checked(result: &CalcResult) {
    assert_eq!(result.status, Status::Warn, "{:?}", result.error);
    let raw = result.ecp.as_ref().unwrap();
    assert_eq!(
        raw.plan.resource.as_ref().unwrap().df_rotation_precision,
        Some(true)
    );
    assert_eq!(
        raw.plan.identity.convention,
        "native-paired-restricted-enclosed-df-resource/1"
    );
    let source = raw
        .resource
        .as_ref()
        .unwrap()
        .active_factor_residual
        .as_ref()
        .unwrap();
    let r = row(result);
    let i = r.df_operator_bound.as_ref().unwrap();
    assert_eq!(i.method, factor::DF_METHOD);
    assert_eq!(i.native_method, df::METHOD);
    assert_eq!(i.model, factor::DF_MODEL);
    assert_eq!(i.orbitals, source.orbitals);
    assert_eq!(i.factors, source.factors);
    assert_eq!(i.retained_factors, r.rank);
    assert_eq!(Some(i.eigenvectors), r.eigenvectors);
    assert_eq!(Some(i.coefficient_bits), r.coefficient_bits);
    assert_eq!(Some(i.rotation_bits), r.rotation_bits);
    assert_eq!(i.lambda_ha.to_bits(), r.lambda.to_bits());
    let o = r.energy_offset.as_ref().unwrap();
    assert_eq!(i.reference_scalar_ha.to_bits(), o.core_energy.to_bits());
    assert_eq!(i.common_scalar_ha.to_bits(), o.nuclear_repulsion.to_bits());
    assert_eq!(i.restored_total_ha.to_bits(), o.total.to_bits());
    assert_eq!(
        [i.combined_minus_ha, i.combined_plus_ha].map(f64::to_bits),
        residual::compose_correction(
            i.operator_norm_upper_ha,
            source.combined_minus_ha,
            source.combined_plus_ha
        )
        .unwrap()
        .map(f64::to_bits)
    );
    let budget = r.budget.as_ref().unwrap();
    for kind in [
        TermKind::Numeric,
        TermKind::Factorization,
        TermKind::ActiveSpace,
    ] {
        assert_eq!(budget.terms.iter().filter(|t| t.kind == kind).count(), 1);
    }
    let term = budget
        .terms
        .iter()
        .find(|t| t.kind == TermKind::Numeric)
        .unwrap();
    assert_eq!(term.basis, ConfidenceBasis::Bound);
    assert_eq!(term.plus.to_bits(), i.operator_norm_upper_ha.to_bits());
    assert_eq!(term.minus.to_bits(), i.operator_norm_upper_ha.to_bits());
    let factor_term = budget
        .terms
        .iter()
        .find(|t| t.kind == TermKind::Factorization)
        .unwrap();
    assert_eq!(factor_term.basis, ConfidenceBasis::Bound);
    assert_eq!(
        factor_term.plus.to_bits(),
        source.operator_norm_upper_ha.to_bits()
    );
    assert!(
        term.source
            .as_deref()
            .unwrap()
            .starts_with(factor::DF_METHOD)
    );
    assert!(r.df_coefficient_precision.is_some());
    assert!(
        r.df_rotation_precision
            .as_ref()
            .unwrap()
            .convention
            .contains("Descriptive")
    );
    assert!(r.sf_operator_bound.is_none());
    assert!(!result.resource.as_ref().unwrap().precision_is_dominant);
    let markdown = qemicore_common::report::markdown::render(result).unwrap();
    assert!(markdown.contains(factor::DF_METHOD));
}

#[test]
fn all_selectors_and_families_keep_classical_targets_and_sf_evidence() {
    for family in ["ECP-RHF", "ECP-RKS"] {
        for selection in ["window", "natural", "entropy", "avas"] {
            let spec = request(family, selection);
            let ctx = Ctx::new();
            let result = execute(&ctx, &spec).unwrap();
            checked(&result);
            let baseline = execute(&ctx, &job(family, selection)).unwrap();
            assert_eq!(result.energy, baseline.energy);
            assert_eq!(result.diag, baseline.diag);
            assert_eq!(
                result.ecp.as_ref().unwrap().ks,
                baseline.ecp.as_ref().unwrap().ks
            );
            let a = result.resource.as_ref().unwrap();
            let b = baseline.resource.as_ref().unwrap();
            assert_eq!(a.active_space, b.active_space);
            assert_eq!(a.lambda.to_bits(), b.lambda.to_bits());
            let mut actual_sf = a.encodings[0].clone();
            let mut old_sf = b.encodings[0].clone();
            // Only job-wide omission prose differs; SF controls/evidence/terms/costs do not.
            // Existing projected-budget and missing lists each carry this scope note.
            for sf in [&mut actual_sf, &mut old_sf] {
                let omissions = &mut sf.budget.as_mut().unwrap().omitted;
                assert_eq!(
                    omissions
                        .iter()
                        .filter(|s| s.starts_with("Paired bare AO finite-input model:"))
                        .count(),
                    2
                );
                omissions.retain(|s| !s.starts_with("Paired bare AO finite-input model:"));
            }
            assert_eq!(actual_sf, old_sf);
            assert_eq!(
                result
                    .ecp
                    .as_ref()
                    .unwrap()
                    .resource
                    .as_ref()
                    .unwrap()
                    .active_factor_residual,
                baseline
                    .ecp
                    .as_ref()
                    .unwrap()
                    .resource
                    .as_ref()
                    .unwrap()
                    .active_factor_residual
            );
            for workers in [1, 2, 8] {
                let repeated = rayon::ThreadPoolBuilder::new()
                    .num_threads(workers)
                    .build()
                    .unwrap()
                    .install(|| execute(&ctx, &spec).unwrap());
                assert_eq!(result.resource, repeated.resource);
                assert_eq!(result.ecp, repeated.ecp);
            }
            assert_eq!(ctx.memory().used(), 0);
        }
    }
}

fn native_comparison(
    ctx: &Ctx,
    result: &CalcResult,
    target: &projection::Hamiltonian,
    vectors: &[Matrix<f64>],
    ion: f64,
    threshold: f64,
) {
    checked(result);
    let r = row(result);
    let corrected = encoding::corrected_one_body(&target.one_body, &target.two_body).unwrap();
    let settings = df::Settings {
        coefficient_bits: r.coefficient_bits.unwrap(),
        rotation_bits: r.rotation_bits.unwrap(),
        threshold,
    };
    let e = df::run(
        ctx,
        Active {
            one_body: &target.one_body,
            factors: vectors,
            scalar_ha: target.core_energy,
        },
        &corrected,
        r.energy_offset.as_ref().unwrap().total,
        ion,
        settings,
    )
    .unwrap();
    let i = r.df_operator_bound.as_ref().unwrap();
    assert_eq!(i.threshold_ha.to_bits(), threshold.to_bits());
    assert_eq!(i.scalar_upper_ha.to_bits(), e.scalar_upper_ha().to_bits());
    assert_eq!(
        i.one_body_upper_ha.to_bits(),
        e.one_body_upper_ha().to_bits()
    );
    assert_eq!(
        i.two_body_upper_ha.to_bits(),
        e.two_body_upper_ha().to_bits()
    );
    assert_eq!(
        i.operator_norm_upper_ha.to_bits(),
        e.operator_norm_upper_ha().to_bits()
    );
    assert_eq!(i.lambda_ha.to_bits(), e.lambda_ha().to_bits());
    assert_eq!(
        i.reference_scalar_ha.to_bits(),
        target.core_energy.to_bits()
    );
    assert_eq!(i.common_scalar_ha.to_bits(), ion.to_bits());
    let summary = encoding::double_factorize(ctx, vectors, threshold).unwrap();
    let diagnostic = encoding::df_rotation::analyze_vectors(
        ctx,
        &corrected,
        vectors,
        &summary,
        settings.coefficient_bits,
        settings.rotation_bits,
    )
    .unwrap();
    assert_eq!(
        r.df_rotation_precision
            .as_ref()
            .unwrap()
            .rotation_bound
            .to_bits(),
        diagnostic.rotation_bound.as_hartree().to_bits()
    );
}

#[test]
fn literal_core_and_ion_models_match_native_tables_and_angles_through_64_bits() {
    for core in [false, true] {
        let mut spec = request("ECP-RHF", "window");
        spec.task.active_space.as_mut().unwrap().orbitals = 2;
        let space = if core {
            spec.mol.geom = "Cl 0 0 0".into();
            spec.mol.charge = 3;
            Space {
                core: 1,
                active: 0b110,
            }
        } else {
            spec.mol.geom = "H 0 0 0\nH 0 0 0.74".into();
            spec.mol.charge = 0;
            spec.method.basis = "LANL2DZ+6-31G".into();
            Space {
                core: 0,
                active: 0b11,
            }
        };
        let ctx = Ctx::new();
        let (pair, state) = native(&ctx, &spec);
        let ao = super::ecp::source::assemble(&ctx, &pair, &state.model.hamiltonian).unwrap();
        let target = projection::run(
            &ctx,
            comparison::Source {
                one_body: ao.one_body(),
                two_body: ao.two_body(),
                coefficients: &state.scf.coefficients,
            },
            space,
        )
        .unwrap();
        if core {
            assert!(target.core_energy.abs() > 1.);
        } else {
            assert!(ao.ion_repulsion() > 0.5);
        }
        for threshold in [1e-2, 1e-8] {
            spec.engine.cholesky_threshold = Some(threshold);
            let vectors = super::encoding::factors(&ctx, &target.two_body, 2, threshold);
            for (cb, rb) in [(1, 3), (10, 16), (64, 64)] {
                let e = spec.task.encoding.as_mut().unwrap();
                e.coefficient_bits = Some(cb);
                e.rotation_bits = Some(rb);
                let result = execute(&ctx, &spec).unwrap();
                native_comparison(
                    &ctx,
                    &result,
                    &target,
                    &vectors,
                    ao.ion_repulsion(),
                    threshold,
                );
            }
        }
        drop(ao);
        drop(state);
        drop(pair);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn canonical_controls_preserve_absent_false_and_refuse_stale_or_unsupported_routes() {
    let spec = request("ECP-RHF", "window");
    let canonical = canonical_spec(&spec).unwrap();
    assert_eq!(canonical, canonical_spec(&canonical).unwrap());
    let baseline = canonical_spec(&job("ECP-RHF", "window")).unwrap();
    assert_ne!(canonical.method.ecp, baseline.method.ecp);
    let mut off = spec.clone();
    off.task.encoding.as_mut().unwrap().df_rotation_precision = Some(false);
    assert_eq!(canonical_spec(&off).unwrap(), baseline);
    let mut stale = canonical.clone();
    stale.method.ecp = baseline.method.ecp;
    assert!(canonical_spec(&stale).is_err());
    stale = canonical.clone();
    stale.task.encoding.as_mut().unwrap().df_rotation_precision = Some(false);
    assert!(canonical_spec(&stale).is_err());
    for diagnostic in [None, Some("nevpt2".into())] {
        let mut bad = spec.clone();
        let a = bad.task.active_space.as_mut().unwrap();
        a.diagnostic = diagnostic;
        a.construction = None;
        assert!(canonical_spec(&bad).is_err());
    }
    let mut full = spec.clone();
    full.task.active_space = None;
    assert!(canonical_spec(&full).is_err());
    for bits in [2, 65] {
        let mut bad = spec.clone();
        bad.task.encoding.as_mut().unwrap().rotation_bits = Some(bits);
        assert!(canonical_spec(&bad).is_err());
    }
    let base = plan_with_ctx(&Ctx::new(), &job("ECP-RHF", "window")).unwrap();
    let plan = plan_with_ctx(&Ctx::new(), &spec).unwrap();
    assert!(plan.memory.required_bytes > base.memory.required_bytes);
}

#[test]
fn full_active_df_keeps_zero_restriction_loss_and_separate_bounds() {
    let mut spec = request("ECP-RHF", "window");
    spec.task.active_space.as_mut().unwrap().orbitals = 8;
    let ctx = Ctx::new();
    let result = execute(&ctx, &spec).unwrap();
    checked(&result);
    let active = result
        .resource
        .as_ref()
        .unwrap()
        .active_space
        .as_ref()
        .unwrap()
        .bound
        .as_ref()
        .unwrap();
    assert_eq!(active.restriction_loss_upper_ha.abs().to_bits(), 0);
    assert_eq!(active.full_dimension, active.selected_dimension);
    assert_eq!(row(&result).df_operator_bound.as_ref().unwrap().orbitals, 8);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn complete_angle_admission_and_warm_replay_respect_parent_ownership() {
    use qemicore_workflow::store::{self, SqliteStore};
    for family in ["ECP-RHF", "ECP-RKS"] {
        let spec = request(family, "natural");
        let bytes = plan_with_ctx(&Ctx::new(), &spec)
            .unwrap()
            .memory
            .required_bytes;
        let parent = Ctx::new().with_memory_limit(bytes);
        let ctx = parent.reserve_memory(bytes).unwrap();
        let mut db = SqliteStore::in_memory().unwrap();
        for cached in [false, true] {
            let result = store::execute_cached(&ctx, &spec, Some(&mut db)).unwrap();
            checked(&result);
            assert_eq!(result.run.cached, cached);
            assert_eq!(ctx.memory().used(), 0);
        }
        let held = ctx.reserve_memory(1).unwrap();
        let failed = execute(&ctx, &spec).unwrap();
        assert_eq!(failed.error.unwrap().code(), "MEM_EXCEEDED");
        assert!(failed.resource.is_none() && failed.ecp.is_none());
        drop(held);
        drop(ctx);
        assert_eq!(parent.memory().used(), 0);
        let short = Ctx::new().with_memory_limit(bytes - 1);
        assert_eq!(
            execute(&short, &spec).unwrap().error.unwrap().code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(short.memory().used(), 0);
    }
}

#[test]
fn df_entry_and_exit_cancellation_never_publish_partial_rows() {
    use qemicore_common::ctx::{Detail, Progress, ProgressSink};
    use std::sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    };
    struct Watch {
        root: Ctx,
        leave: bool,
        fired: AtomicBool,
    }
    impl ProgressSink for Watch {
        fn emit(&self, p: &Progress) {
            let edge = if self.leave {
                matches!(p.detail, Detail::Leave { .. })
            } else {
                matches!(p.detail, Detail::Enter)
            };
            if p.stage.ends_with("ecp/resource/df-enclosure") && edge {
                self.fired.store(true, Ordering::SeqCst);
                self.root.cancel_token().cancel();
            }
        }
    }
    for family in ["ECP-RHF", "ECP-RKS"] {
        for leave in [false, true] {
            let root = Ctx::new();
            let watch = Arc::new(Watch {
                root: root.clone(),
                leave,
                fired: AtomicBool::new(false),
            });
            let ctx = root.with_progress(watch.clone());
            let failed = execute(&ctx, &request(family, "natural")).unwrap();
            assert!(watch.fired.load(Ordering::SeqCst));
            assert_eq!(failed.error.unwrap().code(), "CANCELLED");
            assert!(failed.ecp.is_none() && failed.resource.is_none());
            assert_eq!(ctx.memory().used(), 0);
        }
    }
}

#[test]
fn df_controls_source_and_bound_tampering_force_native_replay_and_preserve_audit_evidence() {
    use qemicore_workflow::store::{self, CacheKey, ResultStore, SqliteStore, Verification};
    for family in ["ECP-RHF", "ECP-RKS"] {
        let ctx = Ctx::new();
        let spec = request(family, "window");
        let key = CacheKey::of(&spec).unwrap();
        let mut db = SqliteStore::in_memory().unwrap();
        let clean = store::execute_cached(&ctx, &spec, Some(&mut db)).unwrap();
        checked(&clean);
        assert_eq!(
            clean.resource.as_ref().unwrap().encodings[1].encoding,
            "double-factorization"
        );
        for (path, value) in [
            ("/resource/encodings/1/df_operator_bound", json!(null)),
            (
                "/resource/encodings/1/df_operator_bound/combined_minus_ha",
                json!(99.),
            ),
            (
                "/resource/encodings/1/df_operator_bound/operator_norm_upper_ha",
                json!(99.),
            ),
            (
                "/resource/encodings/1/df_operator_bound/restored_total_ha",
                json!(99.),
            ),
            (
                "/resource/encodings/1/df_operator_bound/method",
                json!("native-job-finite-table-angle-df-enclosure/1"),
            ),
            (
                "/resource/encodings/1/df_operator_bound/threshold_ha",
                json!(0.01),
            ),
            (
                "/resource/encodings/1/df_operator_bound/rotation_bits",
                json!(3),
            ),
            (
                "/resource/encodings/1/df_operator_bound/coefficient_bits",
                json!(1),
            ),
            ("/resource/encodings/1/df_rotation_precision", json!(null)),
            (
                "/resource/encodings/1/df_rotation_precision/rotation_bound",
                json!(99.),
            ),
            ("/ecp/plan/resource/df_rotation_precision", json!(false)),
            (
                "/ecp/resource/active_factor_residual/combined_plus_ha",
                json!(99.),
            ),
        ] {
            let mut document = serde_json::to_value(&clean).unwrap();
            *document.pointer_mut(path).unwrap() = value;
            let bad = serde_json::from_value(document).unwrap();
            db.record(&key, &bad, None).unwrap();
            let audit =
                store::execute_cached_verified(&ctx, &spec, &mut db, Verification::default())
                    .unwrap();
            assert_eq!(
                audit.cache_audit.unwrap().outcome,
                qemicore_common::schema::cache::AuditOutcome::Mismatch
            );
            assert_eq!(db.lookup(&key).unwrap().unwrap().resource, bad.resource);
            let fresh = store::execute_cached(&ctx, &spec, Some(&mut db)).unwrap();
            checked(&fresh);
            assert!(!fresh.run.cached);
            assert_eq!(fresh.resource, clean.resource);
            assert_eq!(fresh.ecp, clean.ecp);
        }
        assert_eq!(ctx.memory().used(), 0);
    }
}
