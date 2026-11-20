//! Restricted paired valence selection, actual core folding and complete replay.
use qemicore_common::{
    ctx::Ctx,
    schema::{
        job::JobSpec,
        result::{CalcResult, Status},
    },
};
use qemicore_tensor::dense::Matrix;
use qemicore_workflow::{execute, plan::plan_with_ctx, settings::canonical_spec};
use serde_json::json;

fn job(family: &str, selection: &str) -> JobSpec {
    let active = match selection {
        "avas" => json!({"selection":"avas", "atomic_orbitals":["H s"],"threshold":0.1}),
        "entropy" => json!({"selection":"entropy", "threshold":0.1}),
        _ => json!({"selection":selection, "electrons":2,"orbitals":4}),
    };
    let mut v = json!({"mol":{"geom":"Na 0 0 0\nH 1.85 0.1 -0.05"},
        "method":{"method":family,"basis":"LANL2DZ+6-31G"},
        "task":{"prop":"resource","active_space":active}});
    if family.ends_with("KS") {
        v["method"]["functional"] = json!("PBE0");
        v["engine"]["grid"] = json!({"radial":12,"angular_degree":9,"prune":false});
    }
    serde_json::from_value(v).unwrap()
}

fn passed(r: &CalcResult) {
    assert_eq!(r.status, Status::Warn, "{:?}", r.error);
    let raw = r.ecp.as_ref().unwrap().resource.as_ref().unwrap();
    let binding = raw.active.as_ref().unwrap();
    let resource = r.resource.as_ref().unwrap();
    let active = resource.active_space.as_ref().unwrap();
    assert_eq!(resource.orbitals, active.orbitals);
    assert_eq!(
        resource.system_qubits,
        u64::try_from(2 * active.orbitals).unwrap()
    );
    assert_eq!(binding.core.len(), active.core_orbitals);
    assert_eq!(binding.selected.len(), active.orbitals);
    assert_eq!(binding.occupation, [active.electrons / 2; 2]);
    assert_eq!(binding.core_energy.to_bits(), active.core_energy.to_bits());
    assert!(!resource.precision_is_dominant);
    assert!(binding.model.contains("not discarded correlation"));
    for row in &resource.encodings {
        let offset = row.energy_offset.as_ref().unwrap();
        assert_eq!(offset.core_energy.to_bits(), active.core_energy.to_bits());
        assert_eq!(
            offset.nuclear_repulsion.to_bits(),
            raw.ion_repulsion_hartree.to_bits()
        );
        assert!(
            row.budget
                .as_ref()
                .unwrap()
                .omitted
                .iter()
                .any(|x| x.contains("ECP transferability"))
        );
    }
}

#[test]
fn all_selectors_use_actual_rhf_rks_valence_references_and_repeat_across_workers() {
    for family in ["ECP-RHF", "ECP-RKS"] {
        for selection in ["window", "natural", "entropy", "avas"] {
            let spec = job(family, selection);
            let ctx = Ctx::new();
            let r = execute(&ctx, &spec).unwrap();
            assert_eq!(
                r.status,
                Status::Warn,
                "{family}/{selection}: {:?}",
                r.error
            );
            passed(&r);
            let info = r.resource.as_ref().unwrap().active_space.as_ref().unwrap();
            assert_eq!(info.selection, selection);
            let mut full = spec.clone();
            full.task.active_space = None;
            let full = execute(&ctx, &full).unwrap();
            assert_eq!(r.energy, full.energy);
            assert_eq!(r.diag.iterations, full.diag.iterations);
            assert_eq!(r.ecp.as_ref().unwrap().ks, full.ecp.as_ref().unwrap().ks);
            let source = &r
                .ecp
                .as_ref()
                .unwrap()
                .resource
                .as_ref()
                .unwrap()
                .active
                .as_ref()
                .unwrap()
                .source_operator_hash;
            assert_eq!(
                source,
                &full
                    .ecp
                    .as_ref()
                    .unwrap()
                    .resource
                    .as_ref()
                    .unwrap()
                    .operator_hash
            );
            for workers in [1, 2, 8] {
                let repeated = rayon::ThreadPoolBuilder::new()
                    .num_threads(workers)
                    .build()
                    .unwrap()
                    .install(|| execute(&ctx, &spec).unwrap());
                passed(&repeated);
                assert_eq!(
                    r.resource, repeated.resource,
                    "{family}/{selection}/{workers}"
                );
                assert_eq!(r.ecp, repeated.ecp, "{family}/{selection}/{workers}");
            }
            assert_eq!(ctx.memory().used(), 0);
        }
    }
}

fn native_hamiltonian(
    ctx: &Ctx,
    spec: &JobSpec,
) -> (qemicore_corr::ao2mo::ecp::Hamiltonian, Vec<f64>) {
    let canonical = canonical_spec(spec).unwrap();
    let mol = qemicore_mol::io::xyz::parse(&spec.mol.geom, 0, 1).unwrap();
    let pair = qemicore_basis::ecp_library::build(ctx, &spec.method.basis, &mol).unwrap();
    let sites: Vec<_> = pair
        .potentials()
        .iter()
        .enumerate()
        .map(|(atom, potential)| qemicore_ints::relativistic::semilocal::Site { atom, potential })
        .collect();
    let reference = qemicore_scf::model::extended::run_rhf(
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
    let h = qemicore_corr::ao2mo::ecp::assemble(
        ctx,
        &pair,
        &reference.model.hamiltonian,
        &reference.scf.coefficients,
    )
    .unwrap();
    (h, reference.scf.orbital_energies.clone())
}

#[test]
fn nonzero_valence_core_matches_literal_contractions_offsets_and_outside_budget() {
    let ctx = Ctx::new();
    let mut spec = job("ECP-RHF", "window");
    spec.mol.geom = "Na 0 0 0\nCl 0 0 2.38".into();
    spec.method.basis = "LANL2DZ".into();
    let (h, energies) = native_hamiltonian(&ctx, &spec);
    let n = h.one_body().rows();
    let g = |p, q, r, s| h.two_body()[((p * n + q) * n + r) * n + s];
    let (nc, m) = (3, 4);
    let mut core = 0.;
    for c in 0..nc {
        core += 2. * h.one_body().get(c, c);
        for d in 0..nc {
            core += 2. * g(c, c, d, d) - g(c, d, d, c);
        }
    }
    let mut one = Matrix::zeros(m, m);
    let mut two = Vec::new();
    for p in 0..m {
        for q in 0..m {
            let mut value = h.one_body().get(p + nc, q + nc);
            for c in 0..nc {
                value += 2. * g(p + nc, q + nc, c, c) - g(p + nc, c, c, q + nc);
            }
            one.set(p, q, value);
            for r in 0..m {
                for s in 0..m {
                    two.push(g(p + nc, q + nc, r + nc, s + nc));
                }
            }
        }
    }
    let r = execute(&ctx, &spec).unwrap();
    passed(&r);
    let resource = r.resource.as_ref().unwrap();
    let info = resource.active_space.as_ref().unwrap();
    assert_eq!(info.core_orbitals, 3);
    assert!((info.core_energy - core).abs() < 1e-12);
    let lambda = qemicore_resource::hamiltonian::lambda(&one, &two).unwrap();
    assert!((resource.lambda - lambda.total()).abs() < 1e-10);
    let window = qemicore_corr::active::window(4, n, 2, 4).unwrap();
    let outside = qemicore_corr::active::correlation_outside(
        &ctx,
        h.two_body(),
        &Matrix::identity(n),
        &energies,
        4,
        &window,
    )
    .unwrap();
    assert_eq!(
        info.correlation_outside.unwrap().to_bits(),
        outside.to_bits()
    );
    let expected = qemicore_resource::budget::active_space(outside, 2, 4);
    assert!(resource.budget.as_ref().unwrap().terms.contains(&expected));
    assert_eq!(r.ecp.as_ref().unwrap().plan.removed_core_electrons, 20);
    let report = qemicore_common::report::markdown::render(&r).unwrap();
    assert!(
        report.contains("Additional valence-core folding")
            && report.contains("Active-valence resource")
    );
}

#[test]
fn all_active_window_preserves_full_operator_and_zero_core() {
    let ctx = Ctx::new();
    let mut spec = job("ECP-RHF", "window");
    spec.task.active_space = None;
    let full = execute(&ctx, &spec).unwrap();
    let n = full.resource.as_ref().unwrap().orbitals;
    let mut value = serde_json::to_value(&spec).unwrap();
    value["task"]["active_space"] = json!({"electrons":2,"orbitals":n});
    let selected = execute(&ctx, &serde_json::from_value(value).unwrap()).unwrap();
    passed(&selected);
    let info = selected
        .resource
        .as_ref()
        .unwrap()
        .active_space
        .as_ref()
        .unwrap();
    assert_eq!(info.core_energy.to_bits(), 0.0_f64.to_bits());
    assert_eq!(
        info.correlation_outside.unwrap().to_bits(),
        0.0_f64.to_bits()
    );
    assert!(
        (selected.resource.as_ref().unwrap().lambda - full.resource.as_ref().unwrap().lambda).abs()
            < 1e-10
    );
    assert_ne!(selected.run.id, full.run.id);
}

#[test]
fn controls_canonicalize_without_changing_full_space_and_refuse_unimplemented_spin_models() {
    let mut spec = job("ECP-RHF", "window");
    spec.task.active_space.as_mut().unwrap().selection = None;
    let canonical = canonical_spec(&spec).unwrap();
    assert_eq!(canonical, canonical_spec(&canonical).unwrap());
    assert_eq!(
        canonical
            .task
            .active_space
            .as_ref()
            .unwrap()
            .selection
            .as_deref(),
        Some("window")
    );
    for family in ["ECP-UHF", "ECP-ROHF", "ECP-UKS"] {
        let bad = job(family, "window");
        assert!(canonical_spec(&bad).is_err());
    }
    for patch in [
        json!({"diagnostic":"enclosed"}),
        json!({"diagnostic":"unknown"}),
        json!({"electrons":3}),
        json!({"orbitals":1}),
        json!({"selection":"window","threshold":0.1}),
        json!({"selection":"avas","electrons":0,"orbitals":0,"atomic_orbitals":["C p"]}),
    ] {
        let mut v = serde_json::to_value(&spec).unwrap();
        for (k, value) in patch.as_object().unwrap() {
            v["task"]["active_space"][k] = value.clone();
        }
        let bad: JobSpec = serde_json::from_value(v).unwrap();
        assert!(canonical_spec(&bad).is_err(), "{patch}");
    }
    let mut bad = spec.clone();
    bad.task.active_space.as_mut().unwrap().electrons = 4;
    assert!(plan_with_ctx(&Ctx::new(), &bad).is_err()); // two valence, not twelve physical electrons
    let caps = qemicore_workflow::capabilities::capabilities_document().unwrap();
    assert_eq!(
        caps["ecp"]["resource"]["active_space"]["selections"],
        json!(["window", "natural", "entropy", "avas"])
    );
}

#[test]
fn active_cache_replay_binds_selected_partition_operator_and_diagnostic() {
    use qemicore_workflow::store::{self, CacheKey, ResultStore, SqliteStore, Verification};
    for family in ["ECP-RHF", "ECP-RKS"] {
        let ctx = Ctx::new();
        let spec = job(family, "natural");
        let key = CacheKey::of(&spec).unwrap();
        let mut db = SqliteStore::in_memory().unwrap();
        let clean = store::execute_cached(&ctx, &spec, Some(&mut db)).unwrap();
        passed(&clean);
        let document = serde_json::to_value(&clean).unwrap();
        for (path, value) in [
            ("/ecp/resource/active/selected_frame_hash", json!("wrong")),
            ("/ecp/resource/active/source_operator_hash", json!("wrong")),
            ("/ecp/resource/active/selected/0", json!(99)),
            ("/ecp/resource/active/occupation/0", json!(99)),
            ("/ecp/resource/active/core_energy", json!(99.)),
            ("/resource/active_space/correlation_outside", json!(99.)),
            ("/ecp/plan/resource/active_space/selection", json!("window")),
        ] {
            let mut bad = document.clone();
            *bad.pointer_mut(path).unwrap() = value;
            db.record(&key, &serde_json::from_value(bad).unwrap(), None)
                .unwrap();
            let fresh = store::execute_cached(&ctx, &spec, Some(&mut db)).unwrap();
            passed(&fresh);
            assert!(!fresh.run.cached, "{family}/{path}");
            assert_eq!(fresh.resource, clean.resource);
            assert_eq!(fresh.ecp, clean.ecp);
        }
        let mut bad = clean.clone();
        bad.resource
            .as_mut()
            .unwrap()
            .active_space
            .as_mut()
            .unwrap()
            .core_energy += 1.;
        db.record(&key, &bad, None).unwrap();
        let audit =
            store::execute_cached_verified(&ctx, &spec, &mut db, Verification::default()).unwrap();
        assert_eq!(
            audit.cache_audit.unwrap().outcome,
            qemicore_common::schema::cache::AuditOutcome::Mismatch
        );
        assert_eq!(db.lookup(&key).unwrap().unwrap().resource, bad.resource);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn selector_memory_is_admitted_before_scf_and_refunded_with_cached_parent_ownership() {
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
            let r = store::execute_cached(&ctx, &spec, Some(&mut db)).unwrap();
            passed(&r);
            assert_eq!(r.run.cached, cached);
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
        let failed = execute(&short, &spec).unwrap();
        assert_eq!(failed.error.unwrap().code(), "MEM_EXCEEDED");
        assert_eq!(short.memory().used(), 0);
    }
}

#[test]
fn cancellation_at_both_selection_edges_never_publishes_a_partial_result() {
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
            if p.stage.ends_with("ecp/resource/active") && edge {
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
fn owned_custom_ks_functional_and_single_scf_are_preserved() {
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
    let spec: JobSpec = serde_json::from_value(value).unwrap();
    let count = Arc::new(Count(AtomicUsize::new(0)));
    let ctx = Ctx::new().with_progress(count.clone());
    let selected = execute(&ctx, &spec).unwrap();
    passed(&selected);
    assert_eq!(count.0.load(Ordering::SeqCst), 1);
    let mut full = spec;
    full.task.active_space = None;
    let full = execute(&Ctx::new(), &full).unwrap();
    assert_eq!(selected.energy, full.energy);
    assert_eq!(
        selected.ecp.as_ref().unwrap().ks,
        full.ecp.as_ref().unwrap().ks
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn rotated_natural_and_entropy_targets_match_full_mo_rotation_then_column_projection() {
    use qemicore_corr::{active, ao2mo};
    let ctx = Ctx::new();
    for selection in ["natural", "entropy"] {
        let spec = job("ECP-RHF", selection);
        let (h, energies) = native_hamiltonian(&ctx, &spec);
        let n = h.one_body().rows();
        let natural =
            active::natural_orbitals(&ctx, h.two_body(), &Matrix::identity(n), &energies, 1)
                .unwrap();
        let space = if selection == "natural" {
            active::by_occupation(&natural, 2, 4).unwrap()
        } else {
            active::by_entropy(&natural, 0.1).unwrap().0
        };
        assert!(space.core.is_empty());
        let full_one = ao2mo::one_electron(h.one_body(), &natural.coefficients).unwrap();
        let full_two = ao2mo::full(&ctx, h.two_body(), &natural.coefficients).unwrap();
        let m = space.orbitals();
        let mut one = Matrix::zeros(m, m);
        let mut two = Vec::new();
        for (p, &pp) in space.active.iter().enumerate() {
            for (q, &qq) in space.active.iter().enumerate() {
                one.set(p, q, full_one.get(pp, qq));
                for &rr in &space.active {
                    for &ss in &space.active {
                        two.push(full_two[((pp * n + qq) * n + rr) * n + ss]);
                    }
                }
            }
        }
        let expected = qemicore_resource::hamiltonian::lambda(&one, &two).unwrap();
        let result = execute(&ctx, &spec).unwrap();
        passed(&result);
        let resource = result.resource.as_ref().unwrap();
        assert!((resource.lambda - expected.total()).abs() < 1e-10);
        assert_eq!(
            resource
                .active_space
                .as_ref()
                .unwrap()
                .occupations
                .as_ref()
                .unwrap(),
            &space
                .active
                .iter()
                .map(|&i| natural.occupations[i])
                .collect::<Vec<_>>()
        );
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
                .selected,
            space.active
        );
    }
}
