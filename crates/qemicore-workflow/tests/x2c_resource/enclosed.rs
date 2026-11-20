//! Exact supplied bare AO source to actual constructed all-electron target.
use super::*;
use qemicore_common::{
    hash::content_hash,
    schema::error_term::{ConfidenceBasis, TermKind},
};
use qemicore_corr::ao2mo::x2c::source;
use qemicore_resource::budget::active_subspace::determinants::{
    Sector, Space,
    transformed::{comparison, projection},
};
use qemicore_tensor::dense::Matrix;
use qemicore_workflow::store::{self, CacheKey, ResultStore, SqliteStore, Verification};

const CONVENTION: &str = "native-sf-x2c-1e-restricted-enclosed-resource/1";

fn request(family: &str, selection: &str, finite: bool, direct: bool) -> JobSpec {
    let mut s = super::active::request(family, selection, finite, direct);
    let a = s.task.active_space.as_mut().unwrap();
    a.diagnostic = Some("enclosed".into());
    a.construction = Some("enclosed-hermitian".into());
    s
}

fn passed(r: &CalcResult) {
    let x = r.x2c.as_ref().unwrap();
    let binding = x.resource.as_ref().unwrap().active.as_ref().unwrap();
    let resource = r.resource.as_ref().unwrap();
    let a = resource.active_space.as_ref().unwrap();
    let bound = a.bound.as_ref().unwrap();
    assert!(a.correction.is_none());
    assert_eq!(binding.ao_source_hash.as_ref().unwrap().len(), 64);
    assert_eq!(bound.core, binding.core);
    assert_eq!(bound.active, binding.selected);
    assert_eq!(
        bound.operator_construction.as_deref(),
        Some(projection::METHOD)
    );
    assert!(bound.factor_input.is_none() && bound.retained_input.is_none());
    assert_eq!(bound.active_scalar_ha.to_bits(), a.core_energy.to_bits());
    assert_eq!(binding.core_energy.to_bits(), a.core_energy.to_bits());
    assert!(
        binding
            .model
            .contains("Bare SF-X2C-1e AO finite-input model")
    );
    assert_eq!(x.plan.resource.as_ref().unwrap().convention, CONVENTION);
    assert!(!resource.precision_is_dominant);
    for budget in std::iter::once(resource.budget.as_ref().unwrap()).chain(
        resource
            .encodings
            .iter()
            .map(|e| e.budget.as_ref().unwrap()),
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
    for e in &resource.encodings {
        let offset = e.energy_offset.as_ref().unwrap();
        assert_eq!(offset.core_energy.to_bits(), a.core_energy.to_bits());
    }
    assert!(
        r.warnings
            .iter()
            .any(|w| w.code == "X2C_RESOURCE_ACCURACY_UNVALIDATED"
                && w.message.contains("AO generation"))
    );
    let markdown = qemicore_common::report::markdown::render(r).unwrap();
    assert!(markdown.contains(binding.ao_source_hash.as_ref().unwrap()));
}

#[test]
fn all_selectors_bind_bare_sources_preserve_classical_outputs_and_repeat() {
    for family in ["X2C-RHF", "X2C-RKS"] {
        for finite in [false, true] {
            for selection in ["window", "natural", "entropy", "avas"] {
                let s = request(family, selection, finite, finite);
                let ctx = Ctx::new();
                let r = success(&ctx, &s);
                passed(&r);
                let mut legacy = s.clone();
                let a = legacy.task.active_space.as_mut().unwrap();
                a.diagnostic = None;
                a.construction = None;
                let old = success(&Ctx::new(), &legacy);
                assert_eq!(r.energy, old.energy);
                assert_eq!(r.diag, old.diag);
                assert_eq!(r.unc, old.unc);
                let (x, f) = (r.x2c.as_ref().unwrap(), old.x2c.as_ref().unwrap());
                assert_eq!(x.hamiltonian_hash, f.hamiltonian_hash);
                let (new, prior) = (
                    x.resource.as_ref().unwrap().active.as_ref().unwrap(),
                    f.resource.as_ref().unwrap().active.as_ref().unwrap(),
                );
                // Same reference, selector and frame; only the construction differs.
                assert!(prior.ao_source_hash.is_none());
                assert_eq!(new.source_operator_hash, prior.source_operator_hash);
                assert_eq!(new.selected_frame_hash, prior.selected_frame_hash);
                assert_eq!((&new.core, &new.selected), (&prior.core, &prior.selected));
                assert!((new.core_energy - prior.core_energy).abs() < 1e-9);
                let prior_active = old.resource.as_ref().unwrap().active_space.as_ref();
                assert!(prior_active.unwrap().bound.is_none());
                for workers in [1, 2, 8] {
                    let repeated = rayon::ThreadPoolBuilder::new()
                        .num_threads(workers)
                        .build()
                        .unwrap()
                        .install(|| success(&Ctx::new(), &s));
                    passed(&repeated);
                    assert_eq!(
                        r.resource, repeated.resource,
                        "{family}/{selection}/{workers}"
                    );
                    assert_eq!(r.x2c, repeated.x2c);
                }
                assert_eq!(ctx.memory().used(), 0);
            }
        }
    }
}

type Native = (
    qemicore_mol::Molecule,
    qemicore_basis::BasisSet,
    qemicore_scf::x2c::NuclearModel,
    Matrix<f64>,
);

// Independent of the workflow: the same native reference the job must use.
fn native(ctx: &Ctx, s: &JobSpec) -> Native {
    use qemicore_common::units::Length;
    use qemicore_scf::x2c as scf;
    let m = qemicore_mol::io::xyz::parse(&s.mol.geom, s.mol.charge, s.mol.mult).unwrap();
    let b = qemicore_basis::BasisSet::build(&s.method.basis, &m).unwrap();
    let nuclei = if s.method.nuclei.is_some() {
        scf::NuclearModel::Gaussian(
            scf::GaussianNuclei::from_rms_radii(&[Length::bohr(0.4), Length::bohr(0.7)]).unwrap(),
        )
    } else {
        scf::NuclearModel::Point
    };
    let settings = scf::Settings {
        convergence: 1e-12,
        max_iterations: 256,
        direct: s.engine.fock.as_deref() == Some("direct"),
        ..Default::default()
    };
    let c = if s.method.method == "X2C-RHF" {
        scf::run_rhf_with_nuclei(ctx, &m, &b, settings, &nuclei)
            .unwrap()
            .coefficients()
            .clone()
    } else {
        let f: Box<dyn qemicore_dft::functional::Functional> = if s.method.nuclei.is_some() {
            Box::new(qemicore_dft::functional::pbe::Pbe0)
        } else {
            Box::new(qemicore_dft::functional::lda::Svwn)
        };
        qemicore_dft::x2c::run_with_nuclei(
            ctx,
            &m,
            &b,
            settings,
            scf::ks::Spin::Restricted,
            f,
            qemicore_dft::grid::GridSettings {
                radial: 12,
                angular_degree: 9,
                prune: false,
            },
            &nuclei,
        )
        .unwrap()
        .state
        .alpha()
        .coefficients
        .clone()
    };
    (m, b, nuclei, c)
}

#[test]
fn independent_ao_projection_and_comparison_match_job_bits_with_core_once() {
    for family in ["X2C-RHF", "X2C-RKS"] {
        for finite in [false, true] {
            let s = request(family, "window", finite, true);
            let ctx = Ctx::new();
            let (m, b, nuclei, c) = native(&ctx, &s);
            let ao = source::assemble(&ctx, &m, &b, &nuclei).unwrap();
            let input = comparison::Source {
                one_body: ao.one_body(),
                two_body: ao.two_body(),
                coefficients: &c,
            };
            // LiH/STO-3G: one doubly occupied core, three active orbitals.
            let space = Space {
                core: 0b1,
                active: 0b1110,
            };
            let sector = Sector { alpha: 2, beta: 2 };
            let target = projection::run(&ctx, input, space).unwrap();
            let mut trial = vec![0.; 9];
            trial[0] = 1.;
            let evidence = comparison::run(
                &ctx,
                input,
                sector,
                space,
                &trial,
                comparison::Active {
                    one_body: &target.one_body,
                    two_body: &target.two_body,
                    scalar_ha: target.core_energy,
                },
            )
            .unwrap();
            let r = success(&Ctx::new(), &s);
            passed(&r);
            let resource = r.resource.as_ref().unwrap();
            let info = resource.active_space.as_ref().unwrap();
            let bound = info.bound.as_ref().unwrap();
            assert_eq!((bound.ao_functions, bound.full_orbitals), (6, 6));
            assert_eq!((bound.full_dimension, bound.selected_dimension), (225, 9));
            assert_eq!(bound.minus_ha.to_bits(), evidence.minus_ha().to_bits());
            assert_eq!(bound.plus_ha.to_bits(), evidence.plus_ha().to_bits());
            assert!(bound.minus_ha >= bound.restriction_loss_upper_ha);
            assert!(bound.complement_lower_ha.is_some());
            assert_eq!(info.core_orbitals, 1);
            assert!(info.core_energy.abs() > 1.);
            assert_eq!(info.core_energy.to_bits(), target.core_energy.to_bits());
            let lambda =
                qemicore_resource::hamiltonian::lambda(&target.one_body, &target.two_body).unwrap();
            assert_eq!(resource.lambda.to_bits(), lambda.total().to_bits());
            let x = r.x2c.as_ref().unwrap();
            let hash = content_hash(
                &(
                    &x.plan.basis_hash,
                    &x.plan.nuclei,
                    ao.one_body().as_slice(),
                    ao.two_body(),
                    ao.overlap().as_slice(),
                    ao.nuclear_repulsion(),
                    ao.occupation().alpha,
                    ao.occupation().beta,
                ),
                source::CONVENTION,
            )
            .unwrap()
            .to_string();
            let binding = x.resource.as_ref().unwrap().active.as_ref().unwrap();
            assert_eq!(binding.ao_source_hash.as_deref(), Some(hash.as_str()));
            for e in &resource.encodings {
                let offset = e.energy_offset.as_ref().unwrap();
                assert_eq!(offset.core_energy.to_bits(), target.core_energy.to_bits());
                assert_eq!(
                    offset.nuclear_repulsion.to_bits(),
                    ao.nuclear_repulsion().to_bits()
                );
            }
            // The constructed target differs from the legacy rounded MO
            // contraction only at roundoff, and the bound says how much.
            let h = native_h(&Ctx::new(), &s);
            let legacy = qemicore_corr::active::hamiltonian(
                &Ctx::new(),
                h.one_body(),
                h.two_body(),
                &Matrix::identity(6),
                &qemicore_corr::active::window(2, 6, 2, 3).unwrap(),
            )
            .unwrap();
            assert!((legacy.core_energy - target.core_energy).abs() < 1e-10);
            assert!(
                legacy
                    .one_body
                    .axpy(-1., &target.one_body)
                    .unwrap()
                    .max_abs()
                    < 1e-10
            );
        }
    }
}

#[test]
fn full_active_window_has_no_restriction_loss_and_no_folded_core() {
    for family in ["X2C-RHF", "X2C-RKS"] {
        let mut s = request(family, "window", true, true);
        let a = s.task.active_space.as_mut().unwrap();
        a.electrons = 4;
        a.orbitals = 6;
        let r = success(&Ctx::new(), &s);
        passed(&r);
        let info = r.resource.as_ref().unwrap().active_space.as_ref().unwrap();
        let bound = info.bound.as_ref().unwrap();
        assert_eq!(bound.full_dimension, bound.selected_dimension);
        assert_eq!(bound.full_dimension, 225);
        assert!(bound.complement_lower_ha.is_none());
        assert_eq!(bound.restriction_loss_upper_ha.to_bits(), 0f64.to_bits());
        assert_eq!(bound.minus_ha.to_bits(), bound.plus_ha.to_bits());
        assert_eq!(info.core_orbitals, 0);
        assert_eq!(info.core_energy.to_bits(), 0f64.to_bits());
    }
}

#[test]
fn enclosed_controls_canonicalize_and_refuse_unsupported_science_and_sizes() {
    let s = request("X2C-RHF", "window", false, false);
    let canonical = canonical_spec(&s).unwrap();
    let mut alias = s.clone();
    alias.method.method = "x2c-rhf".into();
    let a = alias.task.active_space.as_mut().unwrap();
    a.diagnostic = Some("ENCLOSED".into());
    a.construction = Some("Enclosed-Hermitian".into());
    assert_eq!(canonical_spec(&alias).unwrap(), canonical);
    assert_eq!(canonical_spec(&canonical).unwrap(), canonical);
    let planned = plan_with_ctx(&Ctx::new(), &s).unwrap();
    let x = planned.x2c.as_ref().unwrap().resource.as_ref().unwrap();
    assert_eq!(x.convention, CONVENTION);
    let mut legacy = s.clone();
    let a = legacy.task.active_space.as_mut().unwrap();
    a.diagnostic = None;
    a.construction = None;
    let old = plan_with_ctx(&Ctx::new(), &legacy).unwrap();
    assert!(planned.memory.required_bytes > old.memory.required_bytes);
    assert_ne!(
        CacheKey::of(&s).unwrap().spec_hash,
        CacheKey::of(&legacy).unwrap().spec_hash
    );
    for family in ["X2C-UHF", "X2C-ROHF", "X2C-UKS"] {
        let mut bad = s.clone();
        bad.method.method = family.into();
        assert!(canonical_spec(&bad).is_err());
    }
    // The enclosure is defined for the enclosed-Hermitian target only, and
    // that construction is never applied without its comparison.
    let mut bad = s.clone();
    bad.task.active_space.as_mut().unwrap().construction = None;
    assert!(canonical_spec(&bad).is_err());
    let mut bad = s.clone();
    bad.task.active_space.as_mut().unwrap().construction = Some("legacy".into());
    assert!(canonical_spec(&bad).is_err());
    let mut bad = s.clone();
    bad.task.active_space.as_mut().unwrap().diagnostic = Some("mp2".into());
    assert!(canonical_spec(&bad).is_err());
    let mut bad = s.clone();
    bad.task.prop = "energy".into();
    assert!(canonical_spec(&bad).is_err());
    // Eleven 6-31G functions exceed the eight-orbital enclosed frame.
    let mut bad = s.clone();
    bad.method.basis = "6-31G".into();
    let error = plan_with_ctx(&Ctx::new(), &bad).unwrap_err();
    assert!(error.to_string().contains("eight full orbitals"));
    let r = execute(&Ctx::new(), &bad).unwrap();
    assert!(r.error.is_some() && r.resource.is_none() && r.x2c.is_none());
}

#[test]
fn enclosed_cache_evidence_is_fully_replayed_and_admission_is_exact() {
    for family in ["X2C-RHF", "X2C-RKS"] {
        let s = request(family, "natural", true, true);
        let planned = plan_with_ctx(&Ctx::new(), &s).unwrap();
        let ctx = Ctx::new().with_memory_limit(planned.memory.required_bytes);
        let mut db = SqliteStore::in_memory().unwrap();
        let key = CacheKey::of(&s).unwrap();
        let clean = store::execute_cached(&ctx, &s, Some(&mut db)).unwrap();
        passed(&clean);
        assert!(
            store::execute_cached(&ctx, &s, Some(&mut db))
                .unwrap()
                .run
                .cached
        );
        for (path, value) in [
            ("/x2c/resource/active/ao_source_hash", json!("a".repeat(64))),
            ("/resource/active_space/bound/minus_ha", json!(1e-3)),
            ("/resource/active_space/bound/plus_ha", json!(0.)),
            (
                "/resource/active_space/bound/restriction_loss_upper_ha",
                json!(0.),
            ),
            ("/resource/active_space/bound/full_dimension", json!(9)),
        ] {
            let mut v = serde_json::to_value(&clean).unwrap();
            *v.pointer_mut(path).unwrap() = value;
            let bad: CalcResult = serde_json::from_value(v).unwrap();
            db.record(&key, &bad, None).unwrap();
            let audit =
                store::execute_cached_verified(&ctx, &s, &mut db, Verification::default()).unwrap();
            assert_eq!(
                audit.cache_audit.unwrap().outcome,
                qemicore_common::schema::cache::AuditOutcome::Mismatch,
                "{path}"
            );
            let fresh = store::execute_cached(&ctx, &s, Some(&mut db)).unwrap();
            assert!(!fresh.run.cached, "{path}");
            assert_eq!(fresh.resource, clean.resource);
            assert_eq!(fresh.x2c, clean.x2c);
            assert_eq!(ctx.memory().used(), 0);
        }
        let short = Ctx::new().with_memory_limit(planned.memory.required_bytes - 1);
        let r = execute(&short, &s).unwrap();
        assert_eq!(r.error.unwrap().code(), "MEM_EXCEEDED");
        assert!(r.x2c.is_none() && r.resource.is_none());
        assert_eq!(short.memory().used(), 0);
    }
}

#[test]
fn cancellation_in_the_enclosed_stage_never_publishes_a_partial_bound() {
    struct Watch {
        root: Ctx,
        leave: bool,
        fired: std::sync::atomic::AtomicBool,
    }
    impl ProgressSink for Watch {
        fn emit(&self, p: &Progress) {
            if p.stage.ends_with("x2c/resource/enclosed")
                && if self.leave {
                    matches!(p.detail, Detail::Leave { .. })
                } else {
                    matches!(p.detail, Detail::Enter)
                }
            {
                self.fired.store(true, Ordering::SeqCst);
                self.root.cancel_token().cancel();
            }
        }
    }
    for family in ["X2C-RHF", "X2C-RKS"] {
        for leave in [false, true] {
            let root = Ctx::new();
            let watch = Arc::new(Watch {
                root: root.clone(),
                leave,
                fired: std::sync::atomic::AtomicBool::new(false),
            });
            let ctx = root.with_progress(watch.clone());
            let mut db = SqliteStore::in_memory().unwrap();
            let s = request(family, "avas", true, true);
            let r = store::execute_cached(&ctx, &s, Some(&mut db)).unwrap();
            assert!(watch.fired.load(Ordering::SeqCst));
            assert_eq!(r.error.unwrap().code(), "CANCELLED");
            assert!(r.x2c.is_none() && r.resource.is_none());
            assert_eq!(db.len().unwrap(), 0);
            assert_eq!(ctx.memory().used(), 0);
        }
    }
}
