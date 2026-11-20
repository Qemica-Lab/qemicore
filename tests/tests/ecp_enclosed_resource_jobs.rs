//! Exact supplied AO source to actual constructed valence target, not physics certification.
#[path = "ecp_enclosed_resource_jobs/allocation.rs"]
mod allocation;
#[path = "ecp_enclosed_resource_jobs/df.rs"]
mod df;
#[path = "ecp_enclosed_resource_jobs/df_allocation.rs"]
mod df_allocation;
#[path = "ecp_enclosed_resource_jobs/encoding.rs"]
mod encoding;
#[path = "ecp_enclosed_resource_jobs/joint.rs"]
mod joint;
#[path = "ecp_enclosed_resource_jobs/thc.rs"]
mod thc;
#[path = "ecp_enclosed_resource_jobs/thc_allocation.rs"]
mod thc_allocation;
#[path = "ecp_enclosed_resource_jobs/uniform.rs"]
mod uniform;
use qemicore_common::{
    ctx::Ctx,
    schema::{
        error_term::{ConfidenceBasis, TermKind},
        job::JobSpec,
        result::{CalcResult, Status},
    },
};
use qemicore_corr::ao2mo::ecp;
use qemicore_resource::budget::active_subspace::determinants::{
    Sector, Space,
    transformed::{comparison, projection},
};
use qemicore_workflow::{execute, plan::plan_with_ctx, settings::canonical_spec};
use serde_json::json;

fn job(family: &str, selection: &str) -> JobSpec {
    let mut active = match selection {
        "avas" => json!({"selection":"avas","atomic_orbitals":["Na s"],"threshold":0.1}),
        "entropy" => json!({"selection":"entropy","threshold":0.1}),
        _ => json!({"selection":selection,"electrons":2,"orbitals":4}),
    };
    active["diagnostic"] = json!("enclosed");
    active["construction"] = json!("enclosed-hermitian");
    let mut value = json!({"mol":{"geom":"Na 0 0 0","charge":-1},
        "method":{"method":family,"basis":"LANL2DZ"},
        "task":{"prop":"resource","active_space":active}});
    if family.ends_with("KS") {
        value["method"]["functional"] = json!("PBE0");
        value["engine"]["grid"] = json!({"radial":12,"angular_degree":9,"prune":false});
    }
    serde_json::from_value(value).unwrap()
}

fn passed(result: &CalcResult) {
    assert_eq!(result.status, Status::Warn, "{:?}", result.error);
    let resource = result.resource.as_ref().unwrap();
    let active = resource.active_space.as_ref().unwrap();
    let bound = active.bound.as_ref().unwrap();
    let binding = result
        .ecp
        .as_ref()
        .unwrap()
        .resource
        .as_ref()
        .unwrap()
        .active
        .as_ref()
        .unwrap();
    assert!(active.correction.is_none());
    assert_eq!(binding.ao_source_hash.as_ref().unwrap().len(), 64);
    assert_eq!(bound.core, binding.core);
    assert_eq!(bound.active, binding.selected);
    assert_eq!(
        bound.operator_construction.as_deref(),
        Some(projection::METHOD)
    );
    assert!(bound.factor_input.is_none() && bound.retained_input.is_none());
    assert_eq!(
        bound.active_scalar_ha.to_bits(),
        active.core_energy.to_bits()
    );
    assert!(!resource.precision_is_dominant);
    for budget in std::iter::once(resource.budget.as_ref().unwrap()).chain(
        resource
            .encodings
            .iter()
            .map(|r| r.budget.as_ref().unwrap()),
    ) {
        let terms: Vec<_> = budget
            .terms
            .iter()
            .filter(|t| t.kind == TermKind::ActiveSpace)
            .collect();
        assert_eq!(terms.len(), 1);
        assert_eq!(terms[0].minus.to_bits(), bound.minus_ha.to_bits());
        assert_eq!(terms[0].plus.to_bits(), bound.plus_ha.to_bits());
        assert_eq!(terms[0].basis, ConfidenceBasis::Bound);
        assert!(budget.omitted.iter().any(|s| s.contains("AO generation")));
    }
    let markdown = qemicore_common::report::markdown::render(result).unwrap();
    assert!(markdown.contains(binding.ao_source_hash.as_ref().unwrap()));
    encoding::check(result);
}

#[test]
fn all_selectors_bind_bare_sources_preserve_classical_energies_and_repeat() {
    for family in ["ECP-RHF", "ECP-RKS"] {
        for selection in ["window", "natural", "entropy", "avas"] {
            let spec = job(family, selection);
            let ctx = Ctx::new();
            let result = execute(&ctx, &spec).unwrap();
            passed(&result);
            let mut base = spec.clone();
            let a = base.task.active_space.as_mut().unwrap();
            a.diagnostic = None;
            a.construction = None;
            let base = execute(&ctx, &base).unwrap();
            assert!(
                base.ecp
                    .as_ref()
                    .unwrap()
                    .resource
                    .as_ref()
                    .unwrap()
                    .active_factor_residual
                    .is_none()
            );
            assert!(
                base.resource
                    .as_ref()
                    .unwrap()
                    .encodings
                    .iter()
                    .all(|r| r.sf_operator_bound.is_none())
            );
            assert_eq!(result.energy, base.energy);
            assert_eq!(result.diag.iterations, base.diag.iterations);
            assert_eq!(
                result.ecp.as_ref().unwrap().ks,
                base.ecp.as_ref().unwrap().ks
            );
            for workers in [1, 2, 8] {
                let repeated = rayon::ThreadPoolBuilder::new()
                    .num_threads(workers)
                    .build()
                    .unwrap()
                    .install(|| execute(&ctx, &spec).unwrap());
                passed(&repeated);
                assert_eq!(
                    result.resource, repeated.resource,
                    "{family}/{selection}/{workers}"
                );
                assert_eq!(result.ecp, repeated.ecp);
            }
            assert_eq!(ctx.memory().used(), 0);
        }
    }
}

fn native(
    ctx: &Ctx,
    spec: &JobSpec,
) -> (
    qemicore_basis::ecp_library::PairedBasis,
    qemicore_scf::rhf::analytic_model::ModelRhfResult,
) {
    let canonical = canonical_spec(spec).unwrap();
    let mol = qemicore_mol::io::xyz::parse(&spec.mol.geom, spec.mol.charge, 1).unwrap();
    let pair = qemicore_basis::ecp_library::build(ctx, &spec.method.basis, &mol).unwrap();
    let sites: Vec<_> = pair
        .potentials()
        .iter()
        .enumerate()
        .map(|(atom, potential)| qemicore_ints::relativistic::semilocal::Site { atom, potential })
        .collect();
    let state = qemicore_scf::model::extended::run_rhf(
        ctx,
        &mol,
        pair.basis(),
        &sites,
        qemicore_scf::model::extended::Settings {
            envelope: qemicore_scf::model::extended::Envelope {
                exponent_ratio: 65536,
                scaled_displacement: 256,
            },
            scf: qemicore_scf::model::Settings {
                convergence: canonical.engine.convergence.unwrap(),
                max_iterations: canonical.engine.max_iterations.unwrap(),
                ..Default::default()
            },
        },
    )
    .unwrap()
    .result;
    (pair, state)
}

#[test]
fn actual_ao_projection_and_comparison_include_nonzero_valence_core_once() {
    let mut spec = job("ECP-RHF", "window");
    spec.mol.geom = "Cl 0 0 0".into();
    spec.mol.charge = 3;
    spec.task.active_space.as_mut().unwrap().orbitals = 2;
    let ctx = Ctx::new();
    let (pair, state) = native(&ctx, &spec);
    let ao = ecp::source::assemble(&ctx, &pair, &state.model.hamiltonian).unwrap();
    let coefficients = &state.scf.coefficients;
    let source = comparison::Source {
        one_body: ao.one_body(),
        two_body: ao.two_body(),
        coefficients,
    };
    let space = Space {
        core: 1,
        active: 0b110,
    };
    let target = projection::run(&ctx, source, space).unwrap();
    let evidence = comparison::run(
        &ctx,
        source,
        Sector { alpha: 2, beta: 2 },
        space,
        &[1., 0., 0., 0.],
        comparison::Active {
            one_body: &target.one_body,
            two_body: &target.two_body,
            scalar_ha: target.core_energy,
        },
    )
    .unwrap();
    let result = execute(&ctx, &spec).unwrap();
    passed(&result);
    let resource = result.resource.as_ref().unwrap();
    let info = resource.active_space.as_ref().unwrap();
    let bound = info.bound.as_ref().unwrap();
    assert_eq!(bound.full_dimension, 784);
    assert_eq!(bound.selected_dimension, 4);
    assert_eq!(bound.minus_ha.to_bits(), evidence.minus_ha().to_bits());
    assert_eq!(bound.plus_ha.to_bits(), evidence.plus_ha().to_bits());
    assert_eq!(info.core_orbitals, 1);
    assert!(info.core_energy.abs() > 1.);
    assert_eq!(info.core_energy.to_bits(), target.core_energy.to_bits());
    let lambda =
        qemicore_resource::hamiltonian::lambda(&target.one_body, &target.two_body).unwrap();
    assert_eq!(resource.lambda.to_bits(), lambda.total().to_bits());
    let hash = qemicore_common::hash::content_hash(
        &(
            ao.one_body().as_slice(),
            ao.two_body(),
            ao.ion_repulsion(),
            ao.occupation().alpha,
            ao.occupation().beta,
        ),
        ecp::source::CONVENTION,
    )
    .unwrap()
    .to_string();
    assert_eq!(
        result
            .ecp
            .as_ref()
            .unwrap()
            .resource
            .as_ref()
            .unwrap()
            .active
            .as_ref()
            .unwrap()
            .ao_source_hash
            .as_deref(),
        Some(hash.as_str())
    );
    for row in &resource.encodings {
        let offset = row.energy_offset.as_ref().unwrap();
        assert_eq!(offset.core_energy.to_bits(), target.core_energy.to_bits());
        assert_eq!(
            offset.nuclear_repulsion.to_bits(),
            ao.ion_repulsion().to_bits()
        );
    }
}

#[test]
fn ao_source_is_literal_native_data_retained_and_refuses_roundoff_asymmetry() {
    use qemicore_ints::{Derivative, IntegralEngine, MdEngine, OneElectronOperator, Screening};
    let ctx = Ctx::new();
    let (pair, state) = native(&ctx, &job("ECP-RHF", "window"));
    let model = &state.model.hamiltonian;
    let bytes = ecp::source::workspace_bytes(&ctx, &pair).unwrap();
    let parent = Ctx::new().with_memory_limit(bytes);
    let work = parent.reserve_memory(bytes).unwrap();
    let source = ecp::source::assemble(&work, &pair, model).unwrap();
    let t = MdEngine
        .one_electron(
            &ctx,
            pair.molecule(),
            pair.basis(),
            OneElectronOperator::Kinetic,
            Derivative::Value,
        )
        .unwrap();
    let expected = t.axpy(1., &model.attraction).unwrap();
    assert_eq!(source.one_body().as_slice(), expected.as_slice());
    let eri = MdEngine
        .eri_dense(
            &ctx,
            pair.basis(),
            Screening { threshold: 0. },
            Derivative::Value,
        )
        .unwrap();
    assert_eq!(source.two_body(), eri);
    assert_eq!(source.occupation().total(), 2);
    assert!(work.memory().used() > 0);
    drop(work);
    assert_eq!(parent.memory().used(), bytes);
    drop(source);
    assert_eq!(parent.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert_eq!(
        ecp::source::assemble(&short, &pair, model)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);
    let mut bad = model.clone();
    bad.attraction.set(0, 1, bad.attraction.get(0, 1) + 1e-14);
    assert!(
        ecp::source::assemble(&ctx, &pair, &bad)
            .unwrap_err()
            .to_string()
            .contains("exactly symmetric")
    );
    bad = model.clone();
    bad.removed_core_electrons += 2;
    assert!(ecp::source::assemble(&ctx, &pair, &bad).is_err());
}

#[test]
fn full_active_bound_has_no_restriction_loss_and_bounds_rounded_target() {
    let mut spec = job("ECP-RHF", "window");
    spec.task.active_space.as_mut().unwrap().orbitals = 8;
    let ctx = Ctx::new();
    let result = execute(&ctx, &spec).unwrap();
    passed(&result);
    let info = result
        .resource
        .as_ref()
        .unwrap()
        .active_space
        .as_ref()
        .unwrap();
    let b = info.bound.as_ref().unwrap();
    assert_eq!(b.restriction_loss_upper_ha.abs().to_bits(), 0);
    assert_eq!(b.complement_lower_ha, None);
    assert_eq!(b.full_dimension, b.selected_dimension);
    assert_eq!(b.plus_ha.to_bits(), b.operator_mismatch_upper_ha.to_bits());
    assert!(b.operator_mismatch_upper_ha < 1e-7);
}

#[test]
fn explicit_construction_identity_and_native_full_frame_caps_are_enforced() {
    let spec = job("ECP-RHF", "window");
    let canonical = canonical_spec(&spec).unwrap();
    assert_eq!(canonical, canonical_spec(&canonical).unwrap());
    assert_eq!(
        canonical.method.ecp.as_ref().unwrap().convention,
        "native-paired-restricted-enclosed-resource/2"
    );
    let mut stale = canonical.clone();
    stale.method.ecp.as_mut().unwrap().convention =
        "native-paired-restricted-enclosed-resource/1".into();
    assert!(canonical_spec(&stale).is_err());
    for construction in [None, Some("legacy".into())] {
        let mut bad = spec.clone();
        bad.task.active_space.as_mut().unwrap().construction = construction;
        assert!(canonical_spec(&bad).is_err());
    }
    let mut larger = spec.clone();
    larger.mol.geom = "Na 0 0 0\nH 1.85 0.1 -0.05".into();
    larger.mol.charge = 0;
    larger.method.basis = "LANL2DZ+6-31G".into();
    assert!(
        plan_with_ctx(&Ctx::new(), &larger)
            .unwrap_err()
            .to_string()
            .contains("eight full orbitals")
    );
    larger = spec;
    larger.mol.geom = "Cl 0 0 0".into();
    assert!(
        plan_with_ctx(&Ctx::new(), &larger)
            .unwrap_err()
            .to_string()
            .contains("4096 full determinants")
    );
    for family in ["ECP-UHF", "ECP-ROHF", "ECP-UKS"] {
        assert!(canonical_spec(&job(family, "window")).is_err());
    }
}

#[test]
fn all_electron_limit_has_separate_nonzero_ion_and_custom_owned_ks_reference() {
    let mut value = serde_json::to_value(job("ECP-RKS", "window")).unwrap();
    value["mol"] = json!({"geom":"H 0 0 0\nH 0 0 0.74"});
    value["method"]["basis"] = json!("LANL2DZ+6-31G");
    value["method"]["functional"] = json!("");
    value["method"]["xc"] = json!({"exact":0.23,"terms":[[0.37,"slater"],[0.4,"pbe-c"]]});
    value["task"]["active_space"]["orbitals"] = json!(2);
    let mut spec: JobSpec = serde_json::from_value(value).unwrap();
    let result = execute(&Ctx::new(), &spec).unwrap();
    passed(&result);
    let raw = result.ecp.as_ref().unwrap().resource.as_ref().unwrap();
    assert!(raw.ion_repulsion_hartree > 0.5);
    let resource = result.resource.as_ref().unwrap();
    assert_eq!(
        resource
            .active_space
            .as_ref()
            .unwrap()
            .bound
            .as_ref()
            .unwrap()
            .active_scalar_ha
            .abs()
            .to_bits(),
        0
    );
    for row in &resource.encodings {
        let offset = row.energy_offset.as_ref().unwrap();
        assert_eq!(
            offset.nuclear_repulsion.to_bits(),
            raw.ion_repulsion_hartree.to_bits()
        );
        assert_eq!(offset.core_energy.abs().to_bits(), 0);
    }
    spec.task.active_space = None;
    let reference = execute(&Ctx::new(), &spec).unwrap();
    assert_eq!(result.energy, reference.energy);
    assert_eq!(
        result.ecp.as_ref().unwrap().ks,
        reference.ecp.as_ref().unwrap().ks
    );
}

#[test]
fn enclosed_admission_and_warm_replay_respect_parent_ownership() {
    use qemicore_workflow::store::{self, SqliteStore};
    for family in ["ECP-RHF", "ECP-RKS"] {
        let spec = job(family, "avas");
        let bytes = plan_with_ctx(&Ctx::new(), &spec)
            .unwrap()
            .memory
            .required_bytes;
        let parent = Ctx::new().with_memory_limit(bytes);
        let ctx = parent.reserve_memory(bytes).unwrap();
        let mut db = SqliteStore::in_memory().unwrap();
        for cached in [false, true] {
            let result = store::execute_cached(&ctx, &spec, Some(&mut db)).unwrap();
            passed(&result);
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
fn source_and_comparison_cancellation_never_publish_partial_reference_or_bound() {
    use qemicore_common::ctx::{Detail, Progress, ProgressSink};
    use std::sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    };
    struct Watch {
        root: Ctx,
        stage: &'static str,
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
            if p.stage.ends_with(self.stage) && edge {
                self.fired.store(true, Ordering::SeqCst);
                self.root.cancel_token().cancel();
            }
        }
    }
    for family in ["ECP-RHF", "ECP-RKS"] {
        for stage in [
            "ao2mo/ecp/source",
            "ecp/resource/enclosed",
            "ecp/resource/active-factor-residual",
            "ecp/resource/sf-enclosure",
        ] {
            for leave in [false, true] {
                let root = Ctx::new();
                let watch = Arc::new(Watch {
                    root: root.clone(),
                    stage,
                    leave,
                    fired: AtomicBool::new(false),
                });
                let ctx = root.with_progress(watch.clone());
                let failed = execute(&ctx, &job(family, "natural")).unwrap();
                assert!(watch.fired.load(Ordering::SeqCst));
                assert_eq!(failed.error.unwrap().code(), "CANCELLED");
                assert!(failed.ecp.is_none() && failed.resource.is_none());
                assert_eq!(ctx.memory().used(), 0);
            }
        }
    }
}

#[test]
fn source_partition_and_bound_tampering_require_full_native_replay() {
    use qemicore_workflow::store::{self, CacheKey, ResultStore, SqliteStore, Verification};
    for family in ["ECP-RHF", "ECP-RKS"] {
        let ctx = Ctx::new();
        let spec = job(family, "window");
        let key = CacheKey::of(&spec).unwrap();
        let mut db = SqliteStore::in_memory().unwrap();
        let clean = store::execute_cached(&ctx, &spec, Some(&mut db)).unwrap();
        passed(&clean);
        for (path, value) in [
            ("/ecp/resource/active/ao_source_hash", json!("wrong")),
            ("/resource/active_space/bound/minus_ha", json!(99.)),
            ("/resource/active_space/bound/active_scalar_ha", json!(99.)),
            ("/resource/active_space/bound/active/0", json!(7)),
            ("/ecp/resource/active_factor_residual", json!(null)),
            (
                "/ecp/resource/active_factor_residual/operator_norm_upper_ha",
                json!(99.),
            ),
            (
                "/ecp/resource/active_factor_residual/combined_plus_ha",
                json!(99.),
            ),
            ("/ecp/resource/factors_hash", json!("wrong")),
            ("/resource/encodings/0/sf_operator_bound", json!(null)),
            (
                "/resource/encodings/0/sf_operator_bound/combined_minus_ha",
                json!(99.),
            ),
            (
                "/resource/encodings/0/sf_operator_bound/restored_total_ha",
                json!(99.),
            ),
            (
                "/resource/encodings/0/sf_operator_bound/method",
                json!("native-job-finite-table-sf-enclosure/1"),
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
            passed(&fresh);
            assert!(!fresh.run.cached);
            assert_eq!(fresh.resource, clean.resource);
            assert_eq!(fresh.ecp, clean.ecp);
        }
        assert_eq!(ctx.memory().used(), 0);
    }
}
