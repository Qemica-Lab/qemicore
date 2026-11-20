//! Bare full-frame ECP correction, energy separation, admission and replay.
use qemicore_common::{
    ctx::Ctx,
    schema::{
        error_term::{ConfidenceBasis, TermKind},
        job::JobSpec,
        result::{CalcResult, Status},
    },
};
use qemicore_corr::{active, ao2mo, casci::Sector, mrpt};
use qemicore_tensor::dense::Matrix;
use qemicore_workflow::{execute, plan::plan_with_ctx, settings::canonical_spec};
use serde_json::json;

fn job(family: &str, selection: &str) -> JobSpec {
    let mut active = match selection {
        "avas" => json!({"selection":"avas","atomic_orbitals":["H s"],"threshold":0.1}),
        "entropy" => json!({"selection":"entropy","threshold":0.1}),
        _ => json!({"selection":selection,"electrons":2,"orbitals":4}),
    };
    active["diagnostic"] = json!("nevpt2");
    let mut value = json!({"mol":{"geom":"Na 0 0 0\nH 1.85 0.1 -0.05"},
        "method":{"method":family,"basis":"LANL2DZ+6-31G"},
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
    let correction = active.correction.as_ref().unwrap();
    correction.validate().unwrap();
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
    assert_eq!(correction.core, binding.core);
    assert_eq!(correction.active, binding.selected);
    assert_eq!(correction.alpha_electrons, binding.occupation[0]);
    assert_eq!(correction.beta_electrons, binding.occupation[1]);
    assert!(binding.model.contains("not a KS energy correction"));
    assert!(matches!(
        correction.input,
        qemicore_common::schema::active_correction::ActiveCorrectionInput::Dense
    ));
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
        assert_eq!(
            terms[0].magnitude().to_bits(),
            correction.correction_energy_ha.abs().to_bits()
        );
        assert_eq!(terms[0].basis, ConfidenceBasis::Heuristic);
    }
}

#[test]
fn all_selectors_preserve_classical_energy_target_offsets_and_worker_identity() {
    for family in ["ECP-RHF", "ECP-RKS"] {
        for selection in ["window", "natural", "entropy", "avas"] {
            let spec = job(family, selection);
            let ctx = Ctx::new();
            let result = execute(&ctx, &spec).unwrap();
            passed(&result);
            let mut baseline = spec.clone();
            baseline.task.active_space.as_mut().unwrap().diagnostic = None;
            let baseline = execute(&ctx, &baseline).unwrap();
            assert_eq!(result.energy, baseline.energy);
            assert_eq!(result.diag.iterations, baseline.diag.iterations);
            assert_eq!(
                result.ecp.as_ref().unwrap().ks,
                baseline.ecp.as_ref().unwrap().ks
            );
            let (r, b) = (
                result.resource.as_ref().unwrap(),
                baseline.resource.as_ref().unwrap(),
            );
            assert_eq!(r.lambda.to_bits(), b.lambda.to_bits());
            assert_eq!(
                r.active_space
                    .as_ref()
                    .unwrap()
                    .correlation_outside
                    .unwrap()
                    .to_bits(),
                b.active_space
                    .as_ref()
                    .unwrap()
                    .correlation_outside
                    .unwrap()
                    .to_bits()
            );
            for (r, b) in r.encodings.iter().zip(&b.encodings) {
                assert_eq!(r.energy_offset, b.energy_offset);
            }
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

fn native(ctx: &Ctx, spec: &JobSpec) -> (ao2mo::ecp::Hamiltonian, Vec<f64>) {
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
    (
        ao2mo::ecp::assemble(
            ctx,
            &pair,
            &state.model.hamiltonian,
            &state.scf.coefficients,
        )
        .unwrap(),
        state.scf.orbital_energies,
    )
}

#[test]
fn independently_rotated_full_operator_and_inactive_valence_excitations_match() {
    let mut chloride = job("ECP-RHF", "window");
    chloride.mol.geom = "Cl 0 0 0".into();
    chloride.mol.charge = -1;
    chloride.method.basis = "LANL2DZ".into();
    chloride.task.active_space.as_mut().unwrap().orbitals = 2;
    for spec in vec![job("ECP-RHF", "natural"), chloride].into_boxed_slice() {
        let ctx = Ctx::new();
        let (h, energies) = native(&ctx, &spec);
        let n = h.one_body().rows();
        let request = spec.task.active_space.as_ref().unwrap();
        let (rotation, space) = if request.selection.as_deref() == Some("natural") {
            let natural = active::natural_orbitals(
                &ctx,
                h.two_body(),
                &Matrix::identity(n),
                &energies,
                h.occupation().alpha,
            )
            .unwrap();
            let space = active::by_occupation(&natural, 2, 4).unwrap();
            (natural.coefficients, space)
        } else {
            (
                Matrix::identity(n),
                active::window(h.occupation().alpha, n, 2, 2).unwrap(),
            )
        };
        let full = active::ActiveHamiltonian {
            one_body: ao2mo::one_electron(h.one_body(), &rotation).unwrap(),
            two_body: ao2mo::full(&ctx, h.two_body(), &rotation).unwrap(),
            core_energy: 0.,
        };
        let expected = mrpt::nevpt2::run(
            &ctx,
            &mrpt::Reference {
                hamiltonian: &full,
                space: &space,
                sector: Sector { alpha: 1, beta: 1 },
            },
            &mrpt::nevpt2::Settings::default(),
        )
        .unwrap();
        let result = execute(&ctx, &spec).unwrap();
        passed(&result);
        let info = result
            .resource
            .as_ref()
            .unwrap()
            .active_space
            .as_ref()
            .unwrap();
        let correction = info.correction.as_ref().unwrap();
        assert_eq!(
            correction.reference_energy_ha.to_bits(),
            expected.reference_energy.to_bits()
        );
        assert_eq!(
            correction.correction_energy_ha.to_bits(),
            expected.strongly_contracted.correction.to_bits()
        );
        assert_eq!(correction.perturber_count, expected.perturbers);
        assert!(correction.correction_energy_ha < 0.);
        if spec.mol.charge == -1 {
            assert_eq!(correction.core.len(), 3);
            assert!(info.core_energy.abs() > 1.);
            // Some class with a hole in the reference-inactive orbitals
            // lowers the energy: every class but V(-2)_ab and V(-1)_a.
            assert!(
                mrpt::Class::ALL
                    .iter()
                    .zip(expected.strongly_contracted.classes)
                    .any(|(class, energy)| {
                        !matches!(class, mrpt::Class::TwoExternal | mrpt::Class::External)
                            && energy < 0.
                    })
            );
        }
    }
}

#[test]
fn full_active_limit_has_zero_correction_and_keeps_ion_offset_separate() {
    let mut spec = job("ECP-RHF", "window");
    spec.task.active_space.as_mut().unwrap().orbitals = 10;
    let result = execute(&Ctx::new(), &spec).unwrap();
    passed(&result);
    let active = result
        .resource
        .as_ref()
        .unwrap()
        .active_space
        .as_ref()
        .unwrap();
    let correction = active.correction.as_ref().unwrap();
    assert_eq!(correction.correction_energy_ha.abs().to_bits(), 0);
    assert_eq!(correction.perturber_count, 0);
    assert_eq!(correction.minimum_gap_ha, None);
    assert_eq!(active.core_energy.abs().to_bits(), 0);
    let ion = result
        .ecp
        .as_ref()
        .unwrap()
        .resource
        .as_ref()
        .unwrap()
        .ion_repulsion_hartree;
    assert!(ion > 0.);
    assert!(
        qemicore_common::report::markdown::render(&result)
            .unwrap()
            .contains("Selected-space correlated diagnostic")
    );
}

#[test]
fn canonical_identity_limits_and_unsupported_controls_are_explicit() {
    let spec = job("ECP-RHF", "window");
    let canonical = canonical_spec(&spec).unwrap();
    assert_eq!(canonical, canonical_spec(&canonical).unwrap());
    assert_eq!(
        canonical.method.ecp.as_ref().unwrap().convention,
        "native-paired-restricted-nevpt2-resource/2"
    );
    let mut stale = canonical.clone();
    stale.method.ecp.as_mut().unwrap().convention =
        "native-paired-restricted-active-resource/1".into();
    assert!(canonical_spec(&stale).is_err());
    for family in ["ECP-UHF", "ECP-ROHF", "ECP-UKS"] {
        assert!(canonical_spec(&job(family, "window")).is_err());
    }
    let mut limit = spec.clone();
    limit.mol.geom = "Na 0 0 0\nCl 0 0 2.38".into();
    limit.method.basis = "LANL2DZ".into();
    // Eight electrons in eight orbitals: 4900 determinants in the reference
    // sector, above the ceiling of 4096.
    let a = limit.task.active_space.as_mut().unwrap();
    (a.electrons, a.orbitals) = (8, 8);
    let error = plan_with_ctx(&Ctx::new(), &limit).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("no admissible native correction"),
        "{error}"
    );
    // Four in six was refused by the first-order-support bound of the
    // implementation removed on 2026-11-18; the general one has no such
    // bound and the partition is planned.
    let a = limit.task.active_space.as_mut().unwrap();
    (a.electrons, a.orbitals) = (4, 6);
    plan_with_ctx(&Ctx::new(), &limit).unwrap();
    let mut invalid = spec;
    invalid.task.active_space.as_mut().unwrap().diagnostic = Some("enclosed".into());
    assert!(canonical_spec(&invalid).is_err());
    let caps = qemicore_workflow::capabilities::capabilities_document().unwrap();
    let caps = &caps["ecp"]["resource"]["active_space"]["correlated_diagnostic"];
    assert_eq!(caps["max_full_orbitals"], 32);
    assert_eq!(caps["max_cas_determinants"], 4096);
    assert!(caps.get("max_support").is_none());
    assert!(
        caps["cas_determinants_scope"]
            .as_str()
            .is_some_and(|scope| scope.contains("two electrons added or removed"))
    );
}

#[test]
fn custom_ks_correction_uses_one_owned_reference_without_changing_its_energy() {
    use qemicore_common::ctx::{Detail, Progress, ProgressSink};
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    struct Count(AtomicUsize);
    impl ProgressSink for Count {
        fn emit(&self, p: &Progress) {
            if p.stage.ends_with("scf/model/ks") && matches!(p.detail, Detail::Enter) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }
    }
    let mut value = serde_json::to_value(job("ECP-RKS", "natural")).unwrap();
    value["method"]["functional"] = json!("");
    value["method"]["xc"] = json!({"exact":0.23,"terms":[[0.37,"slater"],[0.4,"pbe-c"]]});
    let mut spec: JobSpec = serde_json::from_value(value).unwrap();
    let count = Arc::new(Count(AtomicUsize::new(0)));
    let ctx = Ctx::new().with_progress(count.clone());
    let result = execute(&ctx, &spec).unwrap();
    passed(&result);
    assert_eq!(count.0.load(Ordering::SeqCst), 1);
    spec.task.active_space.as_mut().unwrap().diagnostic = None;
    let base = execute(&Ctx::new(), &spec).unwrap();
    assert_eq!(result.energy, base.energy);
    assert_eq!(
        result.ecp.as_ref().unwrap().ks,
        base.ecp.as_ref().unwrap().ks
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn exact_short_and_parent_admission_include_correction_and_cache_replay() {
    use qemicore_workflow::store::{self, SqliteStore};
    for family in ["ECP-RHF", "ECP-RKS"] {
        let spec = job(family, "avas");
        let bytes = plan_with_ctx(&Ctx::new(), &spec)
            .unwrap()
            .memory
            .required_bytes;
        let mut base = spec.clone();
        base.task.active_space.as_mut().unwrap().diagnostic = None;
        assert!(
            bytes
                > plan_with_ctx(&Ctx::new(), &base)
                    .unwrap()
                    .memory
                    .required_bytes
        );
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
        assert!(failed.ecp.is_none() && failed.resource.is_none());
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
fn correction_stage_cancellation_publishes_no_partial_reference_or_diagnostic() {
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
            if p.stage.ends_with("ecp/resource/nevpt2") && edge {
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
            let result = execute(&ctx, &job(family, "natural")).unwrap();
            assert!(watch.fired.load(Ordering::SeqCst));
            assert_eq!(result.error.unwrap().code(), "CANCELLED");
            assert!(result.ecp.is_none() && result.resource.is_none());
            assert_eq!(ctx.memory().used(), 0);
        }
    }
}

#[test]
fn correction_cache_tampering_is_recomputed_and_audit_preserves_evidence() {
    use qemicore_workflow::store::{self, CacheKey, ResultStore, SqliteStore, Verification};
    for family in ["ECP-RHF", "ECP-RKS"] {
        let ctx = Ctx::new();
        let spec = job(family, "window");
        let key = CacheKey::of(&spec).unwrap();
        let mut db = SqliteStore::in_memory().unwrap();
        let clean = store::execute_cached(&ctx, &spec, Some(&mut db)).unwrap();
        passed(&clean);
        for field in [
            "reference_energy_ha",
            "correction_energy_ha",
            "total_energy_ha",
            "full_orbitals",
        ] {
            let mut value = serde_json::to_value(&clean).unwrap();
            value["resource"]["active_space"]["correction"][field] = json!(99);
            let bad = serde_json::from_value(value).unwrap();
            db.record(&key, &bad, None).unwrap();
            let audit =
                store::execute_cached_verified(&ctx, &spec, &mut db, Verification::default())
                    .unwrap();
            assert_eq!(
                audit.cache_audit.unwrap().outcome,
                qemicore_common::schema::cache::AuditOutcome::Mismatch
            );
            assert_eq!(db.lookup(&key).unwrap().unwrap().resource, bad.resource);
            let replay = store::execute_cached(&ctx, &spec, Some(&mut db)).unwrap();
            passed(&replay);
            assert!(!replay.run.cached);
            assert_eq!(replay.resource, clean.resource);
            assert_eq!(replay.ecp, clean.ecp);
        }
        assert_eq!(ctx.memory().used(), 0);
    }
}
