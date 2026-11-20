//! Ordinary jobs must retain one interaction through SCF, MP2 and cache replay.
use qemicore_common::{
    ctx::Ctx,
    schema::{
        job::JobSpec,
        result::{CalcResult, Status},
    },
};
use qemicore_workflow::{
    execute, plan,
    settings::canonical_spec,
    store::{
        CacheKey, ResultStore, SqliteStore, Verification, execute_cached, execute_cached_verified,
    },
};
use serde_json::{Value, json};

#[path = "interaction_jobs/active_jobs.rs"]
mod active_jobs;
#[path = "interaction_jobs/allocation_jobs.rs"]
mod allocation_jobs;
#[path = "interaction_jobs/charges_jobs.rs"]
mod charges_jobs;
#[path = "interaction_jobs/charges_topology.rs"]
mod charges_topology;
#[path = "interaction_jobs/ensemble_jobs.rs"]
mod ensemble_jobs;
#[path = "interaction_jobs/exports_jobs.rs"]
mod exports_jobs;
#[path = "interaction_jobs/factory_jobs.rs"]
mod factory_jobs;
#[path = "interaction_jobs/gradient_jobs.rs"]
mod gradient_jobs;
#[path = "interaction_jobs/localization_jobs.rs"]
mod localization_jobs;
#[path = "interaction_jobs/oracle.rs"]
mod oracle;
#[path = "interaction_jobs/partitions_jobs.rs"]
mod partitions_jobs;
#[path = "interaction_jobs/population_ownership.rs"]
mod population_ownership;
#[path = "interaction_jobs/properties_jobs.rs"]
mod properties_jobs;
#[path = "interaction_jobs/rank_jobs.rs"]
mod rank_jobs;
#[path = "interaction_jobs/response_jobs.rs"]
mod response_jobs;
#[path = "interaction_jobs/sparsity_jobs.rs"]
mod sparsity_jobs;
#[path = "interaction_jobs/spectral_jobs.rs"]
mod spectral_jobs;

fn job(interaction: &Value, method: &str, open: bool) -> JobSpec {
    JobSpec::from_json(&json!({
        "mol":{"geom":if open { "H 0 0 0\nH 0 0 0.85\nH 0 0 1.8" } else { "H 0 0 0\nH 0 0 0.74" },"mult":if open {2} else {1}},
        "method":{"method":method,"basis":"STO-3G"},"task":{"prop":"energy"},
        "engine":{"interaction":interaction,"convergence":1e-10,"max_iterations":256,"stability":{"mode":"off"}}
    }).to_string()).unwrap()
}

fn spectral(threshold: f64) -> Value {
    json!({"kind":"spectral","cholesky_threshold":1e-12,"spectral_threshold":threshold})
}
fn thc(rank: usize) -> Value {
    json!({"kind":"thc","cholesky_threshold":1e-12,"rank":rank,"max_iterations":0})
}

fn run(ctx: &Ctx, spec: &JobSpec) -> CalcResult {
    let result = execute(ctx, spec).unwrap();
    assert_ne!(result.status, Status::Fail, "{:?}", result.error);
    assert!(result.unc.total().0.is_nan());
    assert_eq!(ctx.memory().used(), 0);
    result
}

#[test]
fn funded_fixed_population_contractions_use_the_complete_plan_and_refund_on_cancel() {
    for method in ["RHF", "UHF", "ROHF", "MP2"] {
        let open = matches!(method, "UHF" | "ROHF");
        for model in [spectral(0.02), thc(if open { 6 } else { 3 })] {
            let spec = job(&model, method, open);
            let bytes = plan(&spec, u64::MAX).unwrap().memory.required_bytes;
            let ctx = Ctx::new().with_memory_limit(bytes);
            let watch = population_ownership::Watch::new(&ctx, Some(bytes), false);
            let result = run(&ctx.clone().with_progress(watch.clone()), &spec);
            assert!(result.props.is_some());
            assert_eq!(watch.counts(), [1, 1, usize::from(open)]);
            assert_eq!(watch.moment_counts(), [1; 4]);
            assert_eq!(ctx.memory().used(), 0);
            let ctx = Ctx::new().with_memory_limit(bytes);
            let watch = population_ownership::Watch::new(&ctx, Some(bytes), true);
            let result = execute(&ctx.clone().with_progress(watch.clone()), &spec).unwrap();
            assert_eq!(result.status, Status::Fail);
            assert_eq!(result.error.unwrap().code(), "CANCELLED");
            assert!(result.props.is_none());
            assert_eq!(watch.counts(), [1, 1, 0]);
            assert_eq!(watch.moment_counts(), [0; 4]);
            assert_eq!(ctx.memory().used(), 0);
        }
    }
}

fn clear_property_request_binding(report: &mut qemicore_common::schema::result::FactorizationInfo) {
    let binding = report
        .interaction
        .as_mut()
        .unwrap()
        .properties
        .as_mut()
        .unwrap();
    assert_eq!(binding.request_hash.len(), 64);
    assert_eq!(binding.report_hash.len(), 64);
    // Resource knobs change the request-bound digest, not the full SCF density.
    binding.request_hash.clear();
    binding.report_hash.clear();
}

#[test]
fn canonical_controls_are_fixed_points_and_legacy_identity_is_preserved() {
    for model in [spectral(0.02), thc(2)] {
        let spec = job(&model, "mp2", false);
        assert!(qemicore_workflow::settings::resolve(&spec).is_err());
        let canonical = canonical_spec(&spec).unwrap();
        assert_eq!(canonical_spec(&canonical).unwrap(), canonical);
        assert_eq!(
            CacheKey::of(&spec).unwrap(),
            CacheKey::of(&canonical).unwrap()
        );
        let restored = JobSpec::from_toml(&canonical.to_toml().unwrap()).unwrap();
        assert_eq!(canonical_spec(&restored).unwrap(), canonical);
        assert_eq!(
            plan(&spec, u64::MAX).unwrap().run_id,
            canonical.content_hash().unwrap().short()
        );
        let mut legacy = spec.clone();
        legacy.engine.interaction = None;
        let old = qemicore_workflow::settings::resolve(&legacy).unwrap().spec;
        assert_eq!(canonical_spec(&legacy).unwrap(), old);
        assert!(
            serde_json::to_value(&old).unwrap()["engine"]
                .get("interaction")
                .is_none()
        );
        assert_ne!(CacheKey::of(&spec).unwrap(), CacheKey::of(&legacy).unwrap());
    }
    assert_ne!(
        CacheKey::of(&job(&spectral(0.0), "MP2", false)).unwrap(),
        CacheKey::of(&job(&spectral(0.1), "MP2", false)).unwrap()
    );
}

#[test]
fn both_providers_match_reconstructed_hf_and_mp2_oracles() {
    for model in [
        spectral(0.0),
        spectral(0.02),
        spectral(100.0),
        thc(2),
        thc(3),
    ] {
        let spec = job(&model, "MP2", false);
        let result = run(&Ctx::new(), &spec);
        oracle::verify(&spec, &result);
        let report = qemicore_common::report::markdown::render(&result).unwrap();
        assert!(report.contains("Retained SCF/correlation interaction"));
        assert!(report.contains("not molecular energy error bounds"));
    }
    for model in [spectral(0.02), thc(6)] {
        for method in ["MP2", "UHF", "ROHF"] {
            let mut spec = job(&model, method, true);
            oracle::verify(&spec, &run(&Ctx::new(), &spec));
            if method == "ROHF" {
                spec.engine.rohf_convention = Some("davidson".into());
                oracle::verify(&spec, &run(&Ctx::new(), &spec));
            }
        }
    }
}

#[test]
fn iterated_thc_objectives_keep_the_fitted_interaction_through_mp2_and_cache() {
    for objective in ["factors", "integrals"] {
        let mut model = thc(4);
        model["objective"] = json!(objective);
        model["max_iterations"] = json!(8);
        let spec = job(&model, "MP2", true);
        let mut previous = None;
        for threads in [1, 2, 8] {
            let result = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| run(&Ctx::new(), &spec));
            oracle::verify(&spec, &result);
            let interaction = result
                .factorization
                .as_ref()
                .unwrap()
                .interaction
                .as_ref()
                .unwrap();
            let fit = interaction.thc.as_ref().unwrap();
            assert!(fit.loss_history.len() > 1);
            assert!(fit.loss_history.len() <= 9);
            assert!(fit.loss_history.windows(2).all(|w| w[1] < w[0]));
            let bits = serde_json::to_value((
                &result.energy,
                &result.diag,
                &result.correlation,
                &result.factorization,
                &result.unc,
            ))
            .unwrap();
            if let Some(old) = previous.replace(bits.clone()) {
                assert_eq!(old, bits);
            }
            let ctx = Ctx::new();
            let mut store = SqliteStore::in_memory().unwrap();
            store
                .record(&CacheKey::of(&spec).unwrap(), &result, None)
                .unwrap();
            let cached = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
            assert!(cached.run.cached);
            assert_eq!(cached.factorization, result.factorization);
            assert_eq!(cached.correlation, result.correlation);
            assert_eq!(ctx.memory().used(), 0);
        }
    }
}

#[test]
fn frozen_and_restricted_fno_use_the_retained_reference() {
    for model in [spectral(0.02), thc(28)] {
        let mut spec = job(&model, "MP2", false);
        spec.mol.geom = "O 0 0 0\nH 0 -0.757 0.587\nH 0 0.757 0.587".into();
        spec.method.frozen_core = Some(qemicore_common::schema::job::FrozenCoreSpec::Count(1));
        spec.method.fno_threshold = Some(1e-3);
        let result = run(&Ctx::new(), &spec);
        assert_eq!(result.correlation.as_ref().unwrap().frozen_core, 1);
        assert!(result.correlation.as_ref().unwrap().fno.is_some());
        oracle::verify(&spec, &result);
        spec.task.prop = "resource".into();
        let resources = run(&Ctx::new(), &spec);
        assert_eq!(resources.energy, result.energy);
        assert_eq!(resources.correlation, result.correlation);
        assert_eq!(resources.resource.as_ref().unwrap().orbitals, 7);
        assert!(resources.resource.as_ref().unwrap().active_space.is_none());
        oracle::verify(&spec, &resources);
    }
}

#[test]
fn incompatible_controls_and_malformed_provider_requests_are_refused() {
    for (pointer, value) in [
        ("/task/prop", json!("saddle")),
        ("/task/target", json!("1 kcal/mol")),
        ("/engine/fock", json!("dense")),
        ("/engine/guess", json!("sad")),
        ("/method/functional", json!("PBE")),
        ("/engine/rohf_convention", json!("davidson")),
        ("/engine/interaction/spectral_threshold", json!(-1)),
        ("/engine/interaction/cholesky_threshold", json!(0)),
    ] {
        let mut wire = serde_json::to_value(job(&spectral(0.0), "MP2", false)).unwrap();
        let (parent, key) = pointer.rsplit_once('/').unwrap();
        wire.pointer_mut(parent)
            .unwrap()
            .as_object_mut()
            .unwrap()
            .insert(key.into(), value);
        let bad: JobSpec = serde_json::from_value(wire).unwrap();
        assert!(canonical_spec(&bad).is_err(), "accepted {pointer}");
    }
    let mut optimization = job(&spectral(0.0), "MP2", false);
    optimization.task.prop = "optimize".into();
    assert!(canonical_spec(&optimization).is_ok());
    let mut open = job(&spectral(0.0), "MP2", true);
    open.method.fno_threshold = Some(1e-3);
    assert!(plan(&open, u64::MAX).is_err());
    assert!(plan(&job(&thc(4), "MP2", false), u64::MAX).is_err());
    let mut wire = serde_json::to_value(job(&spectral(0.0), "HF", false)).unwrap();
    wire["engine"]["interaction"]["misspelled"] = json!(true);
    assert!(serde_json::from_value::<JobSpec>(wire).is_err());
}

#[test]
fn empty_source_and_no_correlation_pairs_keep_their_distinct_wire_conventions() {
    let mut model = spectral(0.0);
    model["cholesky_threshold"] = json!(100.0);
    let mut spec = job(&model, "MP2", false);
    spec.method.frozen_core = Some(qemicore_common::schema::job::FrozenCoreSpec::Count(1));
    let ctx = Ctx::new();
    let fresh = run(&ctx, &spec);
    assert_eq!(fresh.factorization.as_ref().unwrap().rank, 0);
    assert_eq!(
        fresh.factorization.as_ref().unwrap().compression.to_bits(),
        f64::INFINITY.to_bits()
    );
    assert_eq!(
        fresh
            .correlation
            .as_ref()
            .unwrap()
            .smallest_denominator
            .to_bits(),
        0.0_f64.to_bits()
    );
    let restored: CalcResult =
        serde_json::from_value(serde_json::to_value(&fresh).unwrap()).unwrap();
    assert_eq!(restored.factorization, fresh.factorization);
    assert_eq!(restored.correlation, fresh.correlation);
    let mut store = SqliteStore::in_memory().unwrap();
    store
        .record(&CacheKey::of(&spec).unwrap(), &fresh, None)
        .unwrap();
    assert!(
        execute_cached(&ctx, &spec, Some(&mut store))
            .unwrap()
            .run
            .cached
    );
}

#[test]
fn source_and_retained_records_are_rebuilt_before_cache_acceptance() {
    for model in [spectral(0.02), thc(2)] {
        let spec = job(&model, "MP2", false);
        let ctx = Ctx::new();
        let key = CacheKey::of(&spec).unwrap();
        let fresh = run(&ctx, &spec);
        let mut store = SqliteStore::in_memory().unwrap();
        store.record(&key, &fresh, None).unwrap();
        assert!(
            execute_cached(&ctx, &spec, Some(&mut store))
                .unwrap()
                .run
                .cached
        );
        for pointer in [
            "/factorization/interaction",
            "/factorization/interaction/basis_hash",
            "/factorization/interaction/retained_hash",
            "/factorization/interaction/source_rank",
            "/factorization/residual",
        ] {
            let mut wire = serde_json::to_value(&fresh).unwrap();
            *wire.pointer_mut(pointer).unwrap() = if pointer.ends_with("interaction") {
                Value::Null
            } else if pointer.ends_with("hash") {
                json!("stale")
            } else {
                json!(123)
            };
            let corrupt: CalcResult = serde_json::from_value(wire).unwrap();
            store.record(&key, &corrupt, None).unwrap();
            let repaired = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
            assert!(!repaired.run.cached, "accepted {pointer}");
            assert_eq!(repaired.factorization, fresh.factorization);
        }
        let audit =
            execute_cached_verified(&ctx, &spec, &mut store, Verification::default()).unwrap();
        assert_eq!(
            serde_json::to_value(audit.cache_audit.unwrap()).unwrap()["outcome"],
            "matched"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn exact_short_held_admission_and_cancellation_precede_cache_lookup() {
    for model in [spectral(0.02), thc(2)] {
        for property in ["energy", "resource"] {
            let mut spec = job(&model, "MP2", false);
            spec.task.prop = property.into();
            let bytes = plan(&spec, u64::MAX).unwrap().memory.required_bytes;
            let ctx = Ctx::new().with_memory_limit(bytes);
            run(&ctx, &spec);
            let mut store = ProbeStore {
                lookups: std::cell::Cell::new(0),
            };
            let short = Ctx::new().with_memory_limit(bytes - 1);
            assert_eq!(
                execute_cached(&short, &spec, Some(&mut store))
                    .unwrap_err()
                    .code(),
                "MEM_EXCEEDED"
            );
            let held = qemicore_tensor::workspace::Reservation::new(&ctx, 1 << 20).unwrap();
            assert_eq!(
                execute_cached(&ctx, &spec, Some(&mut store))
                    .unwrap_err()
                    .code(),
                "MEM_EXCEEDED"
            );
            drop(held);
            ctx.cancel_token().cancel();
            assert!(execute_cached(&ctx, &spec, Some(&mut store)).is_err());
            assert_eq!(store.lookups.get(), 0);
            assert_eq!(ctx.memory().used(), 0);
        }
    }
}

struct ProbeStore {
    lookups: std::cell::Cell<usize>,
}
impl ResultStore for ProbeStore {
    fn lookup(&self, _: &CacheKey) -> qemicore_common::Result<Option<CalcResult>> {
        self.lookups.set(self.lookups.get() + 1);
        Ok(None)
    }
    fn record(
        &mut self,
        _: &CacheKey,
        _: &CalcResult,
        _: Option<&std::path::Path>,
    ) -> qemicore_common::Result<()> {
        Ok(())
    }
    fn backend(&self) -> &'static str {
        "probe"
    }
}

#[test]
fn results_and_provider_hashes_match_one_two_and_eight_threads() {
    for model in [spectral(0.02), thc(2)] {
        for property in ["energy", "resource"] {
            let mut spec = job(&model, "MP2", false);
            spec.task.prop = property.into();
            let mut previous = None;
            for threads in [1, 2, 8] {
                let result = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap()
                    .install(|| run(&Ctx::new(), &spec));
                let bits = serde_json::to_value((
                    &result.energy,
                    &result.diag,
                    &result.correlation,
                    &result.factorization,
                    &result.resource,
                    &result.unc,
                ))
                .unwrap();
                if let Some(old) = previous.replace(bits.clone()) {
                    assert_eq!(old, bits);
                }
            }
        }
    }
}

#[test]
fn full_space_resources_keep_the_classical_provider_and_match_dense_oracles() {
    for (model, open) in [
        (spectral(0.02), false),
        (thc(2), false),
        (spectral(0.02), true),
        (thc(4), true),
    ] {
        for method in if open {
            vec!["MP2", "UHF", "ROHF"]
        } else {
            vec!["HF", "MP2"]
        } {
            let energy = job(&model, method, open);
            let mut resource = energy.clone();
            resource.task.prop = "resource".into();
            let reference = run(&Ctx::new(), &energy);
            let result = run(&Ctx::new(), &resource);
            assert_eq!(
                serde_json::to_value((&reference.energy, &reference.diag, &reference.correlation))
                    .unwrap(),
                serde_json::to_value((&result.energy, &result.diag, &result.correlation)).unwrap()
            );
            let mut provider = result.factorization.clone().unwrap();
            provider.interaction.as_mut().unwrap().resource = None;
            let mut expected = reference.factorization.clone().unwrap();
            clear_property_request_binding(&mut provider);
            clear_property_request_binding(&mut expected);
            assert_eq!(provider, expected);
            assert_eq!(result.props, reference.props);
            oracle::verify(&resource, &result);
            if method == "ROHF" {
                resource.engine.rohf_convention = Some("davidson".into());
                oracle::verify(&resource, &run(&Ctx::new(), &resource));
            }
        }
    }
    // A valid rank-one zero THC operator still has SF costs, not fabricated THC costs.
    let mut model = thc(1);
    model["cholesky_threshold"] = json!(100.0);
    let mut spec = job(&model, "HF", false);
    spec.task.prop = "resource".into();
    let result = run(&Ctx::new(), &spec);
    let report = result.resource.as_ref().unwrap();
    assert!(
        report
            .encodings
            .iter()
            .all(|e| e.encoding != "tensor-hypercontraction")
    );
    assert!(report.model.contains("THC circuit not costed"));
    oracle::verify(&spec, &result);
}

#[test]
fn resource_controls_round_trip_and_refuse_unintegrated_consumers() {
    for model in [spectral(0.02), thc(2)] {
        let mut spec = job(&model, "MP2", false);
        spec.task.prop = "RESOURCE".into();
        let canonical = canonical_spec(&spec).unwrap();
        assert_eq!(canonical_spec(&canonical).unwrap(), canonical);
        assert!(canonical.task.precision.unwrap() > 0.0);
        assert!(canonical.task.encoding.is_some());
        assert!(canonical.engine.cholesky_threshold.is_none());
        assert_eq!(
            canonical_spec(&JobSpec::from_toml(&canonical.to_toml().unwrap()).unwrap()).unwrap(),
            canonical
        );
        for (pointer, value) in [
            ("/task/precision", json!(0.0)),
            ("/task/encoding/thc", json!({"rank":3})),
            ("/task/encoding/parallel_factory", json!({"factories":0})),
            (
                "/task/active_space",
                json!({"electrons":2,"orbitals":2,"selection":"unknown"}),
            ),
            (
                "/task/encoding/df_allocation",
                json!({"algorithm_target_ha":0.01,"thresholds_ha":[0.1,0.0]}),
            ),
        ] {
            let mut wire = serde_json::to_value(&canonical).unwrap();
            let (parent, key) = pointer.rsplit_once('/').unwrap();
            wire.pointer_mut(parent)
                .unwrap()
                .as_object_mut()
                .unwrap()
                .insert(key.into(), value);
            let invalid: JobSpec = serde_json::from_value(wire).unwrap();
            assert!(canonical_spec(&invalid).is_err(), "accepted {pointer}");
            let mut store = ProbeStore {
                lookups: std::cell::Cell::new(0),
            };
            assert!(execute_cached(&Ctx::new(), &invalid, Some(&mut store)).is_err());
            assert_eq!(store.lookups.get(), 0, "looked up invalid {pointer}");
        }
        let mut changed = canonical.clone();
        changed.task.precision = Some(0.002);
        assert_ne!(
            CacheKey::of(&changed).unwrap(),
            CacheKey::of(&canonical).unwrap()
        );
    }
}

#[test]
fn resource_payload_and_frame_tampering_are_not_reused() {
    for model in [spectral(0.02), thc(2)] {
        let mut spec = job(&model, "MP2", false);
        spec.task.prop = "resource".into();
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
        let audited =
            execute_cached_verified(&ctx, &spec, &mut store, Verification::default()).unwrap();
        assert_eq!(
            audited.cache_audit.unwrap().outcome,
            qemicore_common::schema::cache::AuditOutcome::Matched
        );
        for pointer in [
            "/resource/lambda",
            "/resource/encodings/0/toffolis",
            "/factorization/interaction/resource/coefficients_hash",
            "/factorization/interaction/resource/request_hash",
        ] {
            let mut wire = serde_json::to_value(&expected).unwrap();
            let slot = wire.pointer_mut(pointer).unwrap();
            *slot = if slot.is_string() {
                json!("0".repeat(64))
            } else if slot.is_u64() {
                json!(slot.as_u64().unwrap() + 1)
            } else {
                json!(slot.as_f64().unwrap() + 0.1)
            };
            let tampered: CalcResult = serde_json::from_value(wire).unwrap();
            store.record(&key, &tampered, None).unwrap();
            let fresh = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
            assert!(!fresh.run.cached, "reused {pointer}");
            assert_eq!(
                serde_json::to_value(fresh.resource).unwrap(),
                serde_json::to_value(&expected.resource).unwrap()
            );
        }
        assert_eq!(ctx.memory().used(), 0);
    }
}
