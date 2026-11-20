//! Explicit active spaces must retain the classical provider and core constants.
use super::*;

fn selected(model: &Value, selection: &str) -> JobSpec {
    let mut spec = job(model, "MP2", false);
    spec.mol.geom = "O 0 0 0\nH 0 -0.757 0.587\nH 0 0.757 0.587".into();
    spec.task.prop = "resource".into();
    spec.method.frozen_core = Some(qemicore_common::schema::job::FrozenCoreSpec::Count(1));
    spec.method.fno_threshold = Some(1e-3);
    let request = match selection {
        "avas" => json!({"selection":"avas","atomic_orbitals":["O p"],"threshold":0.2}),
        "entropy" => json!({"selection":"entropy","threshold":0.1}),
        name => json!({"selection":name,"electrons":2,"orbitals":2}),
    };
    spec.task.active_space = Some(serde_json::from_value(request).unwrap());
    spec
}

#[test]
fn selected_correlated_diagnostics_match_independent_retained_dense_integrals() {
    for model in [spectral(0.02), thc(28)] {
        for selection in ["window", "natural", "entropy", "avas"] {
            let mut spec = selected(&model, selection);
            let legacy = run(&Ctx::new(), &spec);
            spec.task.active_space.as_mut().unwrap().diagnostic = Some("nevpt2".into());
            let result = run(&Ctx::new(), &spec);
            oracle::verify(&spec, &result);
            assert_eq!(result.energy, legacy.energy);
            assert_eq!(result.correlation, legacy.correlation);
            let resource = result.resource.as_ref().unwrap();
            let correction = resource
                .active_space
                .as_ref()
                .unwrap()
                .correction
                .as_ref()
                .unwrap();
            let expected = qemicore_resource::budget::correlated_active_space(correction).unwrap();
            for budget in std::iter::once(resource.budget.as_ref().unwrap()).chain(
                resource
                    .encodings
                    .iter()
                    .map(|row| row.budget.as_ref().unwrap()),
            ) {
                let terms: Vec<_> = budget
                    .terms
                    .iter()
                    .filter(|term| {
                        term.kind == qemicore_common::schema::error_term::TermKind::ActiveSpace
                    })
                    .collect();
                assert_eq!(terms, [&expected]);
            }
        }
    }
}

#[test]
fn four_selectors_match_retained_dense_projection_and_keep_classical_fno_separate() {
    let example = JobSpec::from_toml(include_str!(
        "../../../doc/examples/shared-interaction-active.toml"
    ))
    .unwrap();
    oracle::verify(&example, &run(&Ctx::new(), &example));
    for model in [spectral(0.02), thc(28)] {
        let mut full = selected(&model, "window");
        full.task.active_space = None;
        let reference = run(&Ctx::new(), &full);
        assert!(
            reference
                .factorization
                .as_ref()
                .unwrap()
                .interaction
                .as_ref()
                .unwrap()
                .resource
                .as_ref()
                .unwrap()
                .active
                .is_none()
        );
        for selection in ["window", "natural", "entropy", "avas"] {
            let spec = selected(&model, selection);
            let canonical = canonical_spec(&spec).unwrap();
            assert_eq!(canonical_spec(&canonical).unwrap(), canonical);
            assert_eq!(
                canonical_spec(&JobSpec::from_toml(&canonical.to_toml().unwrap()).unwrap())
                    .unwrap(),
                canonical
            );
            let result = run(&Ctx::new(), &spec);
            assert_eq!(result.energy, reference.energy);
            assert_eq!(result.correlation, reference.correlation);
            assert_eq!(result.diag, reference.diag);
            let mut actual_provider = result.factorization.clone().unwrap();
            let mut full_provider = reference.factorization.clone().unwrap();
            actual_provider.interaction.as_mut().unwrap().resource = None;
            full_provider.interaction.as_mut().unwrap().resource = None;
            clear_property_request_binding(&mut actual_provider);
            clear_property_request_binding(&mut full_provider);
            assert_eq!(result.props, reference.props);
            assert_eq!(actual_provider, full_provider);
            oracle::verify(&spec, &result);
            let markdown = qemicore_common::report::markdown::render(&result).unwrap();
            assert!(markdown.contains("Active projection"));
            assert!(
                markdown.contains("Classical frozen-core/FNO controls do not choose this space")
            );
            let resource = result.resource.as_ref().unwrap();
            assert!(
                resource
                    .model
                    .contains("same-sized canonical-window MP2 heuristic")
            );
            assert!(!resource.precision_is_dominant);
            assert_ne!(CacheKey::of(&spec).unwrap(), CacheKey::of(&full).unwrap());
        }
    }
}

#[test]
fn selected_frames_have_bounded_admission_cache_audit_and_thread_identity() {
    for model in [spectral(0.02), thc(28)] {
        let spec = selected(&model, "window");
        let bytes = plan(&spec, u64::MAX).unwrap().memory.required_bytes;
        let ctx = Ctx::new().with_memory_limit(bytes);
        let expected = run(&ctx, &spec);
        let key = CacheKey::of(&spec).unwrap();
        let mut store = SqliteStore::in_memory().unwrap();
        store.record(&key, &expected, None).unwrap();
        assert!(
            execute_cached(&ctx, &spec, Some(&mut store))
                .unwrap()
                .run
                .cached
        );
        verify_audit_memory(&ctx, &spec, &mut store);
        for (pointer, replacement) in [
            (
                "/factorization/interaction/resource/active/core_hash",
                json!("0".repeat(64)),
            ),
            (
                "/factorization/interaction/resource/active/one_body_hash",
                json!("0".repeat(64)),
            ),
            (
                "/factorization/interaction/resource/active/coefficients_hash",
                json!("0".repeat(64)),
            ),
            ("/factorization/interaction/resource/active", Value::Null),
            (
                "/factorization/interaction/resource/active/selected/0",
                json!(128),
            ),
            ("/resource/active_space/core_energy", json!(0.0)),
        ] {
            let mut wire = serde_json::to_value(&expected).unwrap();
            *wire.pointer_mut(pointer).unwrap() = replacement;
            store
                .record(&key, &serde_json::from_value(wire).unwrap(), None)
                .unwrap();
            let repaired = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
            assert!(!repaired.run.cached);
            assert_eq!(
                serde_json::to_value(repaired.resource).unwrap(),
                serde_json::to_value(&expected.resource).unwrap()
            );
        }
        for threads in [1, 2, 8] {
            let result = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| run(&ctx, &spec));
            assert_eq!(
                serde_json::to_value(result.resource).unwrap(),
                serde_json::to_value(&expected.resource).unwrap()
            );
            assert_eq!(result.factorization, expected.factorization);
        }
        let mut probe = ProbeStore {
            lookups: std::cell::Cell::new(0),
        };
        let short = Ctx::new().with_memory_limit(bytes - 1);
        assert_eq!(
            execute_cached(&short, &spec, Some(&mut probe))
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        let held = qemicore_tensor::workspace::Reservation::new(&ctx, 1 << 20).unwrap();
        assert_eq!(
            execute_cached(&ctx, &spec, Some(&mut probe))
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        drop(held);
        ctx.cancel_token().cancel();
        assert!(execute_cached(&ctx, &spec, Some(&mut probe)).is_err());
        assert_eq!(probe.lookups.get(), 0);
        assert_eq!(ctx.memory().used(), 0);
    }
}

fn verify_audit_memory(ctx: &Ctx, spec: &JobSpec, store: &mut SqliteStore) {
    use qemicore_common::schema::cache::AuditOutcome;

    // The exact calculation allowance excludes the audit's retained snapshot.
    let short = execute_cached_verified(ctx, spec, store, Verification::default()).unwrap();
    assert_eq!(
        short.cache_audit.unwrap().outcome,
        AuditOutcome::RecomputeFailed
    );
    assert_eq!(short.error.unwrap().code(), "MEM_EXCEEDED");
    assert_eq!(ctx.memory().used(), 0);

    // A compatible audit must use the same memory ceiling as its cached run.
    let roomy = Ctx::new();
    let expected = run(&roomy, spec);
    let key = CacheKey::of(spec).unwrap();
    let mut audit_store = SqliteStore::in_memory().unwrap();
    audit_store.record(&key, &expected, None).unwrap();
    let audited =
        execute_cached_verified(&roomy, spec, &mut audit_store, Verification::default()).unwrap();
    assert_eq!(
        audited.cache_audit.unwrap().outcome,
        AuditOutcome::Matched,
        "{:?}",
        audited.error
    );
    assert_eq!(roomy.memory().used(), 0);
}

#[test]
fn active_selection_refuses_open_shell_and_out_of_domain_requests_before_cache() {
    for method in ["UHF", "ROHF"] {
        // A real doublet without the MP2-only frozen-core/FNO controls, so the
        // active-space guard is the refusal rather than a later resolver.
        let mut spec = selected(&spectral(0.02), "window");
        spec.mol.geom = "H 0 0 0\nH 0 0 0.85\nH 0 0 1.8".into();
        spec.mol.mult = 2;
        spec.method.method = method.into();
        spec.method.frozen_core = None;
        spec.method.fno_threshold = None;
        let mut store = ProbeStore {
            lookups: std::cell::Cell::new(0),
        };
        let refusal = execute_cached(&Ctx::new(), &spec, Some(&mut store)).unwrap_err();
        assert!(
            refusal
                .to_string()
                .contains("bounded active-space controls require a closed-shell"),
            "{refusal}"
        );
        assert_eq!(store.lookups.get(), 0);
    }
    for selection in ["window", "natural"] {
        for (electrons, orbitals) in [
            (2, 1),
            (1, 2),
            (12, 7),
            (2, 7),
            (2, u32::MAX),
            (u32::MAX, 2),
        ] {
            let mut spec = selected(&spectral(0.02), selection);
            let active = spec.task.active_space.as_mut().unwrap();
            active.electrons = electrons;
            active.orbitals = orbitals;
            let mut store = ProbeStore {
                lookups: std::cell::Cell::new(0),
            };
            let ctx = Ctx::new();
            assert!(
                execute_cached(&ctx, &spec, Some(&mut store)).is_err(),
                "accepted {selection} ({electrons},{orbitals})"
            );
            assert_eq!(store.lookups.get(), 0);
            assert_eq!(ctx.memory().used(), 0);
        }
    }
}
