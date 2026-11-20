//! Full-reference density semantics, covariance, guarded caches and admission.
use super::*;

#[test]
fn retained_cache_rejects_unrequested_response_blocks() {
    use qemicore_common::schema::cache::AuditOutcome;

    for model in [spectral(0.02), thc(3)] {
        for property in ["energy", "resource"] {
            let mut spec = job(&model, "RHF", false);
            spec.task.prop = property.into();
            let ctx = Ctx::new();
            let base = Box::new(run(&ctx, &spec));
            assert!(base.polarizability.is_none());
            assert!(base.hyperpolarizability.is_none());
            let key = CacheKey::of(&spec).unwrap();
            let mut store = SqliteStore::in_memory().unwrap();
            store.record(&key, &base, None).unwrap();
            assert!(
                execute_cached(&ctx, &spec, Some(&mut store))
                    .unwrap()
                    .run
                    .cached
            );
            for (field, block) in [
                (
                    "polarizability",
                    json!({
                        "method":"analytic", "iterations":[0,0,0],
                        "au":([[0.0;3];3]), "isotropic_au":0.0, "anisotropy_au":0.0,
                        "field_au":0.0, "asymmetry":0.0
                    }),
                ),
                (
                    "hyperpolarizability",
                    json!({
                        "method":"finite-field", "au":([[[0.0;3];3];3]),
                        "field_au":0.001, "asymmetry":0.0, "evaluations":19
                    }),
                ),
            ] {
                let mut wire = serde_json::to_value(&base).unwrap();
                wire[field] = block;
                let altered: Box<CalcResult> = serde_json::from_value(wire).unwrap();
                for audited in [false, true] {
                    store.record(&key, &altered, None).unwrap();
                    let fresh = if audited {
                        execute_cached_verified(&ctx, &spec, &mut store, Verification::default())
                    } else {
                        execute_cached(&ctx, &spec, Some(&mut store))
                    }
                    .unwrap();
                    assert!(!fresh.run.cached, "reused {property}/{field}");
                    assert!(fresh.polarizability.is_none());
                    assert!(fresh.hyperpolarizability.is_none());
                    assert_eq!(fresh.factorization, base.factorization);
                    assert_eq!(fresh.props, base.props);
                    assert_eq!(fresh.energy.total.to_bits(), base.energy.total.to_bits());
                    if audited {
                        assert_eq!(fresh.cache_audit.unwrap().outcome, AuditOutcome::NotReused);
                    }
                    let stored = store.lookup(&key).unwrap().unwrap();
                    assert!(stored.polarizability.is_none());
                    assert!(stored.hyperpolarizability.is_none());
                    assert_eq!(ctx.memory().used(), 0);
                }
            }
        }
    }
}

struct CancelProperties(Ctx);
impl qemicore_common::ctx::ProgressSink for CancelProperties {
    fn emit(&self, event: &qemicore_common::ctx::Progress) {
        if event.stage.ends_with("/properties/reference") {
            self.0.cancel_token().cancel();
        }
    }
}

#[test]
fn reference_properties_cover_restricted_unrestricted_and_both_rohf_conventions() {
    for open in [false, true] {
        for model in [spectral(0.02), thc(if open { 6 } else { 3 })] {
            for method in if open {
                vec!["UHF", "ROHF", "MP2"]
            } else {
                vec!["HF", "RHF", "MP2"]
            } {
                let mut spec = job(&model, method, open);
                for convention in if method == "ROHF" {
                    vec![Some("roothaan"), Some("davidson")]
                } else {
                    vec![None]
                } {
                    spec.engine.rohf_convention = convention.map(str::to_string);
                    let actual = run(&Ctx::new(), &spec);
                    oracle::verify(&spec, &actual);
                    let binding = actual
                        .factorization
                        .as_ref()
                        .unwrap()
                        .interaction
                        .as_ref()
                        .unwrap()
                        .properties
                        .as_ref()
                        .unwrap();
                    assert!(binding.failures.is_empty());
                    assert!(binding.model.contains("not"));
                    assert!(
                        qemicore_common::report::markdown::render(&actual)
                            .unwrap()
                            .contains("SCF-reference properties")
                    );
                    assert_eq!(actual.props.as_ref().unwrap().spin.is_some(), open);
                }
            }
        }
    }
}

#[test]
fn mp2_frozen_core_fno_and_active_selection_do_not_replace_the_reference_density() {
    for model in [spectral(0.02), thc(28)] {
        let mut spec = allocation_jobs::request(&model, true, "none");
        let mp2 = run(&Ctx::new(), &spec);
        let mut hf = spec.clone();
        hf.method.method = "HF".into();
        let reference = run(&Ctx::new(), &hf);
        assert_eq!(mp2.props, reference.props);
        spec.method.frozen_core = Some(qemicore_common::schema::job::FrozenCoreSpec::Count(1));
        spec.method.fno_threshold = Some(1e-3);
        let fno = run(&Ctx::new(), &spec);
        assert_eq!(fno.props, reference.props);
        oracle::verify(&spec, &fno);
        spec.task.active_space = None;
        let full = run(&Ctx::new(), &spec);
        assert_eq!(full.props, fno.props);
        assert_ne!(
            full.resource.as_ref().unwrap().orbitals,
            fno.resource.as_ref().unwrap().orbitals
        );
    }
}

#[test]
fn charged_s_orbital_references_preserve_translation_and_rotate_every_moment_rank() {
    let geometry = [[0., 0., 0.], [0.2, 0.8, 0.1], [-0.5, 0.1, 1.4]];
    for model in [spectral(0.02), thc(6)] {
        let mut spec = job(&model, "HF", false);
        spec.mol.charge = 1;
        spec.mol.geom = geom(geometry);
        let reference = run(&Ctx::new(), &spec);
        oracle::verify(&spec, &reference);
        for rotate in [false, true] {
            spec.mol.geom = geom(geometry.map(|r| {
                let r = if rotate { [-r[1], r[0], r[2]] } else { r };
                [r[0] + 0.37, r[1] - 0.81, r[2] + 1.2]
            }));
            let actual = run(&Ctx::new(), &spec);
            oracle::verify(&spec, &actual);
            assert!((actual.energy.scf - reference.energy.scf).abs() < 1e-9);
            let a = serde_json::to_value(actual.props.unwrap()).unwrap();
            let b = serde_json::to_value(reference.props.as_ref().unwrap()).unwrap();
            for (rank, name) in [
                (1, "dipole"),
                (2, "quadrupole"),
                (3, "octupole"),
                (4, "hexadecapole"),
            ] {
                covariant(&a[name]["au"], &b[name]["au"], rank, rotate);
            }
        }
    }
}

fn geom(points: [[f64; 3]; 3]) -> String {
    points
        .map(|p| format!("H {} {} {}", p[0], p[1], p[2]))
        .join("\n")
}

fn covariant(a: &Value, b: &Value, rank: u32, rotate: bool) {
    for flat in 0..3usize.pow(rank) {
        let mut remaining = flat;
        let mut indices = vec![0; rank as usize];
        for i in indices.iter_mut().rev() {
            *i = remaining % 3;
            remaining /= 3;
        }
        let (mut left, mut right) = (a, b);
        let mut sign = 1.;
        for i in indices {
            left = &left[i];
            right = &right[if rotate { [1, 0, 2][i] } else { i }];
            if rotate && i == 0 {
                sign = -sign;
            }
        }
        assert!((left.as_f64().unwrap() - sign * right.as_f64().unwrap()).abs() < 1e-9);
    }
}

#[test]
fn property_cache_migration_audit_threads_and_live_admission() {
    for model in [spectral(0.02), thc(3)] {
        let spec = job(&model, "MP2", false);
        let ctx = Ctx::new();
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
        let audit =
            execute_cached_verified(&ctx, &spec, &mut store, Verification::default()).unwrap();
        assert_eq!(
            audit.cache_audit.unwrap().outcome,
            qemicore_common::schema::cache::AuditOutcome::Matched
        );
        for (pointer, value) in [
            ("/props", Value::Null),
            ("/factorization/interaction/properties", Value::Null),
            (
                "/factorization/interaction/properties/reference",
                json!("active"),
            ),
            (
                "/factorization/interaction/properties/density_hash",
                json!("0".repeat(64)),
            ),
            ("/props/mulliken", json!([])),
            ("/props/dipole", Value::Null),
            ("/props/dipole/origin_bohr/0", json!(2.0)),
            ("/props/hexadecapole/au/0/0/0/0", json!(123.0)),
        ] {
            let mut wire = serde_json::to_value(&expected).unwrap();
            *wire.pointer_mut(pointer).unwrap() = value;
            store
                .record(&key, &serde_json::from_value(wire).unwrap(), None)
                .unwrap();
            let actual = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
            assert!(!actual.run.cached);
            assert_eq!(actual.props, expected.props);
        }
        for threads in [1, 2, 8] {
            let actual = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| run(&ctx, &spec));
            assert_eq!(actual.props, expected.props);
            assert_eq!(actual.factorization, expected.factorization);
        }
        let bytes = plan(&spec, u64::MAX).unwrap().memory.required_bytes;
        run(&Ctx::new().with_memory_limit(bytes), &spec);
        let mut probe = ProbeStore {
            lookups: std::cell::Cell::new(0),
        };
        assert_eq!(
            execute_cached(
                &Ctx::new().with_memory_limit(bytes - 1),
                &spec,
                Some(&mut probe)
            )
            .unwrap_err()
            .code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(probe.lookups.get(), 0);
        let live = ctx
            .clone()
            .with_progress(std::sync::Arc::new(CancelProperties(ctx.clone())));
        let failed = execute(&live, &spec).unwrap();
        assert_eq!(failed.status, Status::Fail);
        assert_eq!(failed.error.unwrap().code(), "CANCELLED");
        assert!(failed.props.is_none());
        assert_eq!(ctx.memory().used(), 0);
    }
}
