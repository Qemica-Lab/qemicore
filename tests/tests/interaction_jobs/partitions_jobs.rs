//! Retained fuzzy-cell/basin jobs, native density replay and admission.
use super::*;
use qemicore_common::schema::{bader::BaderResult, job::TaskSpec};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

struct Events {
    references: AtomicUsize,
    atoms: AtomicUsize,
    ions: AtomicUsize,
    cancel: Option<Ctx>,
}
impl qemicore_common::ctx::ProgressSink for Events {
    fn emit(&self, event: &qemicore_common::ctx::Progress) {
        if event.iteration == Some(1)
            && !event.stage.contains("hirshfeld-i/ion/")
            && matches!(
                event.detail,
                qemicore_common::ctx::Detail::ScfIteration { .. }
            )
        {
            self.references.fetch_add(1, Ordering::Relaxed);
        }
        if event.stage.ends_with("hirshfeld-i/ion/evaluate")
            && matches!(event.detail, qemicore_common::ctx::Detail::Enter)
        {
            self.ions.fetch_add(1, Ordering::Relaxed);
        }
        if event.stage.ends_with("native-spherical-atom/iteration")
            && matches!(event.detail, qemicore_common::ctx::Detail::Enter)
        {
            self.atoms.fetch_add(1, Ordering::Relaxed);
        }
        if (event.stage.ends_with("/becke")
            || event.stage.ends_with("/population/bader")
            || event.stage.ends_with("hirshfeld-native/evaluate")
            || event.stage.ends_with("hirshfeld-i/evaluate"))
            && matches!(event.detail, qemicore_common::ctx::Detail::Enter)
            && let Some(ctx) = &self.cancel
        {
            ctx.cancel_token().cancel();
        }
    }
}

#[test]
fn partitions_do_not_repeat_scf_and_live_cancellation_releases_owners() {
    for scheme in ["becke", "bader", "hirshfeld", "hirshfeld-i", "cm5"] {
        let spec = request(&spectral(0.02), "HF", false, scheme);
        let events = Arc::new(Events {
            references: AtomicUsize::new(0),
            atoms: AtomicUsize::new(0),
            ions: AtomicUsize::new(0),
            cancel: None,
        });
        let calculated = run(&Ctx::new().with_progress(events.clone()), &spec);
        assert_eq!(events.references.load(Ordering::Relaxed), 1);
        assert_eq!(
            events.atoms.load(Ordering::Relaxed),
            usize::from(matches!(scheme, "hirshfeld" | "cm5"))
        );
        if scheme == "hirshfeld-i" {
            let Some(qemicore_common::schema::hirshfeld_i::HirshfeldIResult::Computed { data }) =
                &calculated.props.as_ref().unwrap().hirshfeld_i
            else {
                panic!("ionic partition");
            };
            assert_eq!(events.ions.load(Ordering::Relaxed), data.references.len());
        } else {
            assert_eq!(events.ions.load(Ordering::Relaxed), 0);
        }
        let mut plain = spec.clone();
        plain.task = TaskSpec::default();
        assert_eq!(calculated.energy, run(&Ctx::new(), &plain).energy);
        let root =
            Ctx::new().with_memory_limit(plan(&spec, u64::MAX).unwrap().memory.required_bytes);
        let ctx = root.clone().with_progress(Arc::new(Events {
            references: AtomicUsize::new(0),
            atoms: AtomicUsize::new(0),
            ions: AtomicUsize::new(0),
            cancel: Some(root.clone()),
        }));
        let result = execute(&ctx, &spec).unwrap();
        assert_eq!(result.status, Status::Fail);
        assert_eq!(result.error.unwrap().code(), "CANCELLED");
        assert!(result.props.is_none());
        assert_eq!(root.memory().used(), 0);
    }
}

fn request(model: &Value, method: &str, open: bool, scheme: &str) -> JobSpec {
    let mut spec = job(model, method, open);
    spec.task.charges = Some(scheme.into());
    if matches!(scheme, "becke" | "hirshfeld-i") {
        spec.task.charge_grid = Some(serde_json::from_value(json!({"preset":"coarse"})).unwrap());
    } else if scheme == "bader" {
        spec.task.bader = Some(
            serde_json::from_value(json!({
                "spacing":0.8,"padding":2.4,"association_radius":1.0
            }))
            .unwrap(),
        );
    }
    spec
}

#[test]
fn stockholder_mixed_elements_ions_and_pure_bases_keep_native_reference_conventions() {
    for scheme in ["hirshfeld", "hirshfeld-i", "cm5"] {
        stockholder_mixed_elements(scheme);
    }
}

fn stockholder_mixed_elements(scheme: &str) {
    for (geom, charge, name) in [
        ("He 0 0 0\nH 0 0 0.77", 1, "STO-3G"),
        (
            "O 0 0 0\nH 0 0.7572 0.5865\nH 0 -0.7572 0.5865",
            0,
            "cc-pVDZ",
        ),
    ] {
        let mut spec = request(&spectral(0.02), "HF", false, scheme);
        spec.mol.geom = geom.into();
        spec.mol.charge = charge;
        spec.method.basis = name.into();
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
        if scheme == "hirshfeld-i" {
            assert!(
                binding
                    .model
                    .contains("retained-native-ionic-stockholder/1")
            );
            assert!(actual.props.as_ref().unwrap().hirshfeld_i.is_some());
            continue;
        }
        assert!(
            binding
                .model
                .contains("retained-native-neutral-stockholder/1")
        );
        assert!(binding.model.contains("sum of nuclear charges"));
        let partition = actual.props.as_ref().unwrap().hirshfeld.as_ref().unwrap();
        assert_eq!(partition.cm5.is_some(), scheme == "cm5");
        if let Some(corrected) = &partition.cm5 {
            assert_ne!(corrected, &partition.charges);
            assert!(binding.model.contains("retained-native-cm5/1"));
            let mut neutral = spec.clone();
            neutral.task.charges = Some("hirshfeld".into());
            let raw = run(&Ctx::new(), &neutral);
            let raw = raw.props.as_ref().unwrap().hirshfeld.as_ref().unwrap();
            assert_eq!(partition.charges, raw.charges);
            assert_eq!(partition.electrons.to_bits(), raw.electrons.to_bits());
            assert_eq!(
                partition.promolecule_electrons.to_bits(),
                raw.promolecule_electrons.to_bits()
            );
        }
    }
}

#[test]
fn stockholder_and_localization_share_the_full_reference_without_changing_resources() {
    for scheme in ["hirshfeld", "hirshfeld-i", "cm5"] {
        stockholder_localization(scheme);
    }
}

fn stockholder_localization(scheme: &str) {
    let mut spec = allocation_jobs::request(&spectral(0.02), true, "none");
    spec.task.charges = Some(scheme.into());
    spec.task.localize = Some("boys".into());
    let actual = run(&Ctx::new(), &spec);
    oracle::verify(&spec, &actual);
    let key = CacheKey::of(&spec).unwrap();
    let mut store = SqliteStore::in_memory().unwrap();
    store.record(&key, &actual, None).unwrap();
    assert!(
        execute_cached(&Ctx::new(), &spec, Some(&mut store))
            .unwrap()
            .run
            .cached
    );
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
    assert!(binding.occupied_orbitals_hash.is_some());
    assert!(binding.model.contains(if scheme == "hirshfeld-i" {
        "retained-native-ionic-stockholder/1"
    } else {
        "retained-native-neutral-stockholder/1"
    }));
    spec.task.charges = None;
    spec.task.localize = None;
    let plain = run(&Ctx::new(), &spec);
    assert_eq!(plain.energy, actual.energy);
    assert_eq!(plain.resource, actual.resource);
}

#[test]
fn native_partitions_replay_both_providers_and_all_reference_conventions() {
    for scheme in ["becke", "bader", "hirshfeld", "hirshfeld-i", "cm5"] {
        for open in [false, true] {
            for model in [spectral(0.02), thc(if open { 6 } else { 3 })] {
                for method in if open {
                    vec!["UHF", "ROHF", "MP2"]
                } else {
                    vec!["RHF", "MP2"]
                } {
                    let mut spec = request(&model, method, open, scheme);
                    for convention in if method == "ROHF" {
                        vec!["roothaan", "davidson"]
                    } else {
                        vec![""]
                    } {
                        spec.engine.rohf_convention =
                            (!convention.is_empty()).then(|| convention.into());
                        oracle::verify(&spec, &run(&Ctx::new(), &spec));
                    }
                }
            }
        }
    }
}

#[test]
fn transported_rank_selection_and_active_fno_keep_full_partition_density() {
    for scheme in ["becke", "bader", "hirshfeld", "hirshfeld-i", "cm5"] {
        let mut model = thc(3);
        model["replacement_target_ha"] = json!(100.);
        let spec = request(&model, "MP2", false, scheme);
        oracle::verify(&spec, &run(&Ctx::new(), &spec));
        let mut spec = allocation_jobs::request(&spectral(0.02), true, "none");
        let controls = request(&spectral(0.02), "HF", false, scheme);
        spec.task.charges = controls.task.charges;
        spec.task.charge_grid = controls.task.charge_grid;
        spec.task.bader = controls.task.bader;
        let base = run(&Ctx::new(), &spec);
        oracle::verify(&spec, &base);
        spec.method.frozen_core = Some(qemicore_common::schema::job::FrozenCoreSpec::Count(1));
        spec.method.fno_threshold = Some(1e-3);
        assert_eq!(run(&Ctx::new(), &spec).props, base.props);
        spec.task.active_space = None;
        assert_eq!(run(&Ctx::new(), &spec).props, base.props);
    }
}

#[test]
fn partition_aliases_containers_cache_migration_audit_and_threads() {
    for scheme in ["becke", "bader", "hirshfeld", "hirshfeld-i", "cm5"] {
        let spec = request(&spectral(0.02), "MP2", false, scheme);
        let canonical = canonical_spec(&spec).unwrap();
        assert_eq!(canonical_spec(&canonical).unwrap(), canonical);
        let mut alias = spec.clone();
        alias.task.charges = Some(format!(" {} ", scheme.to_uppercase()));
        assert_eq!(canonical_spec(&alias).unwrap(), canonical);
        for copy in vec![
            JobSpec::from_json(&spec.to_json().unwrap()).unwrap(),
            JobSpec::from_toml(&spec.to_toml().unwrap()).unwrap(),
        ]
        .into_boxed_slice()
        {
            assert_eq!(canonical_spec(&copy).unwrap(), canonical);
        }
        let ctx = Ctx::new();
        let base = run(&ctx, &spec);
        let key = CacheKey::of(&spec).unwrap();
        let mut store = SqliteStore::in_memory().unwrap();
        store.record(&key, &base, None).unwrap();
        assert!(
            execute_cached(&ctx, &spec, Some(&mut store))
                .unwrap()
                .run
                .cached
        );
        for pointer in [
            format!(
                "/props/{}",
                match scheme {
                    "cm5" => "hirshfeld",
                    "hirshfeld-i" => "hirshfeld_i",
                    _ => scheme,
                }
            ),
            "/factorization/interaction/properties".into(),
        ] {
            let mut wire = serde_json::to_value(&base).unwrap();
            *wire.pointer_mut(&pointer).unwrap() = Value::Null;
            store
                .record(&key, &serde_json::from_value(wire).unwrap(), None)
                .unwrap();
            let fresh = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
            assert!(!fresh.run.cached);
            assert_eq!(fresh.props, base.props);
        }
        let audit =
            execute_cached_verified(&ctx, &spec, &mut store, Verification::default()).unwrap();
        assert_eq!(
            audit.cache_audit.unwrap().outcome,
            qemicore_common::schema::cache::AuditOutcome::Matched
        );
        for threads in [1, 2, 8] {
            let actual = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| run(&ctx, &spec));
            assert_eq!(actual.props, base.props);
            assert_eq!(actual.factorization, base.factorization);
        }
    }
}

#[test]
fn partition_peaks_are_admitted_before_cache_or_provider_work() {
    for scheme in ["becke", "bader", "hirshfeld", "hirshfeld-i", "cm5"] {
        let spec = request(&spectral(0.02), "HF", false, scheme);
        let bytes = plan(&spec, u64::MAX).unwrap().memory.required_bytes;
        let mut plain = spec.clone();
        plain.task = TaskSpec::default();
        assert!(bytes > plan(&plain, u64::MAX).unwrap().memory.required_bytes);
        let exact = run(&Ctx::new().with_memory_limit(bytes), &spec);
        assert!(
            exact
                .factorization
                .unwrap()
                .interaction
                .unwrap()
                .properties
                .unwrap()
                .failures
                .is_empty()
        );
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
        let ctx = Ctx::new().with_memory_limit(bytes);
        let held = ctx.reserve_memory(1).unwrap();
        assert_eq!(
            execute_cached(&ctx, &spec, Some(&mut store))
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        drop(held);
        ctx.cancel_token().cancel();
        assert_eq!(
            execute_cached(&ctx, &spec, Some(&mut store))
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
        assert_eq!(store.lookups.get(), 0);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn malformed_partition_controls_are_refused_before_lookup() {
    for (scheme, field, value) in [
        ("hirshfeld", "charge_grid", json!({"preset":"coarse"})),
        ("cm5", "charge_grid", json!({"preset":"coarse"})),
        ("cm5", "bader", json!({})),
        ("cm5", "hirshfeld_i", json!({})),
        ("hirshfeld", "bader", json!({})),
        ("hirshfeld", "hirshfeld_i", json!({})),
        ("hirshfeld-i", "hirshfeld_i", json!({"max_iterations":0})),
        ("hirshfeld-i", "hirshfeld_i", json!({"mixing":0.0})),
        ("hirshfeld-i", "hirshfeld_i", json!({"convergence":0.0})),
        ("hirshfeld-i", "charge_grid", json!({"radial":0})),
        ("hirshfeld-i", "bader", json!({})),
        ("becke", "charge_grid", json!({"preset":"x".repeat(33)})),
        ("becke", "charge_grid", json!({"radial":0})),
        ("becke", "charge_grid", json!({"angular_degree":4})),
        ("becke", "bader", json!({})),
        ("bader", "charge_grid", json!({"preset":"coarse"})),
        ("bader", "bader", json!({"spacing":0.0})),
        ("bader", "bader", json!({"spacing":1e-15})),
        (
            "bader",
            "bader_convergence",
            json!({"max_rounds":0,"consecutive_rounds":1,"population_tolerance":0.1,"count_tolerance":0.1,"expansion_cells":1}),
        ),
    ] {
        let mut wire = serde_json::to_value(request(&spectral(0.02), "HF", false, scheme)).unwrap();
        wire["task"][field] = value;
        let spec = serde_json::from_value(wire.clone()).unwrap();
        let mut store = ProbeStore {
            lookups: std::cell::Cell::new(0),
        };
        assert!(
            execute_cached(&Ctx::new(), &spec, Some(&mut store)).is_err(),
            "{wire}"
        );
        assert_eq!(store.lookups.get(), 0);
    }
}

#[test]
fn unavailable_requested_ion_keeps_energy_and_named_failure_without_partial_partition() {
    let mut spec = request(&spectral(0.02), "HF", false, "hirshfeld-i");
    spec.mol.geom = "He 0 0 0\nH 0 0 0.77".into();
    spec.mol.charge = -1;
    // Four electrons fit in the molecular two-AO space. The requested He(3e)
    // ionic reference cannot fit in its single STO-3G atomic function.
    let actual = run(&Ctx::new(), &spec);
    assert!(actual.props.as_ref().unwrap().hirshfeld_i.is_none());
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
    assert_eq!(binding.failures.len(), 1);
    assert_eq!(binding.failures[0].property, "hirshfeld-i");
    assert!(actual.warnings.iter().any(|w| w.code == "RETAINED_PROPERTY_UNAVAILABLE" && w.message.contains("hirshfeld-i")));
    let mut plain = spec.clone();
    plain.task = TaskSpec::default();
    assert_eq!(actual.energy, run(&Ctx::new(), &plain).energy);
    let mut store = SqliteStore::in_memory().unwrap();
    store
        .record(&CacheKey::of(&spec).unwrap(), &actual, None)
        .unwrap();
    let fresh = execute_cached(&Ctx::new(), &spec, Some(&mut store)).unwrap();
    assert!(!fresh.run.cached);
    assert_eq!(fresh.props, actual.props);
}

#[test]
fn bader_refinement_keeps_unmet_evidence_and_never_changes_reference_energy() {
    let mut spec = request(&spectral(0.02), "HF", false, "bader");
    let fixed = run(&Ctx::new(), &spec);
    spec.task.bader_convergence = Some(
        serde_json::from_value(json!({
            "max_rounds":1,"consecutive_rounds":1,"population_tolerance":1e-12,
            "count_tolerance":1e-12,"expansion_cells":1
        }))
        .unwrap(),
    );
    let refined = run(&Ctx::new(), &spec);
    oracle::verify(&spec, &refined);
    assert_eq!(fixed.energy, refined.energy);
    assert_eq!(fixed.unc, refined.unc);
    let Some(BaderResult::Computed { data }) = &refined.props.as_ref().unwrap().bader else {
        panic!("basins")
    };
    let info = data.convergence.as_ref().unwrap();
    assert!(
        refined
            .warnings
            .iter()
            .any(|w| w.code == "BADER_NOT_CONVERGED")
    );
    assert_ne!(
        info.stop,
        qemicore_common::schema::bader_convergence::BaderConvergenceStop::Converged
    );
    assert_eq!(info.history.len(), 1);
    let mut store = SqliteStore::in_memory().unwrap();
    store
        .record(&CacheKey::of(&spec).unwrap(), &refined, None)
        .unwrap();
    let repeated = execute_cached(&Ctx::new(), &spec, Some(&mut store)).unwrap();
    assert!(!repeated.run.cached); // Existing ordinary Bader freshness policy.
    assert_eq!(repeated.props, refined.props);
}
