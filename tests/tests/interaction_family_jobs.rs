//! Ordinary automatic requests use actual retained native molecular calculations.
use qemicore_common::{
    QError,
    ctx::Ctx,
    schema::{
        interaction::InteractionSpec,
        interaction_family::{
            Candidate,
            report::{Outcome, Selection},
        },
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
use serde_json::json;
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

#[path = "interaction_jobs/family_exports.rs"]
mod exports;
#[path = "interaction_jobs/population_ownership.rs"]
mod population_ownership;

#[derive(Default)]
struct References(AtomicUsize);

impl qemicore_common::ctx::ProgressSink for References {
    fn emit(&self, event: &qemicore_common::ctx::Progress) {
        if event.stage.ends_with("/properties/reference")
            && matches!(event.detail, qemicore_common::ctx::Detail::Enter)
        {
            self.0.fetch_add(1, Ordering::Relaxed);
        }
    }
}

fn job(n: usize, method: &str, objective: &str) -> JobSpec {
    let (geometry, multiplicity) = if n == 2 {
        ("H 0 0 0\nH 0 0 0.74", 1)
    } else {
        ("H 0 0 0\nH 0 0 0.85\nH 0 0 1.8", 2)
    };
    JobSpec::from_json(&json!({
        "mol":{"geom":geometry,"mult":multiplicity},
        "method":{"method":method,"basis":"STO-3G"},
        "task":{"prop":"resource","precision":0.001},
        "engine":{"convergence":1e-10,"max_iterations":256,"stability":{"mode":"off"},
            "interaction":{"kind":"automatic","family":{
                "cholesky_threshold":1e-12,"replacement_target_ha":100.,"objective":"logical_toffolis",
                "candidates":[{"kind":"spectral","spectral_threshold":0.02},{"kind":"thc","rank":n},{"kind":"thc","rank":n*(n+1)/2}],
                "thc":{"objective":objective,"max_iterations":0}
            }}}
    }).to_string()).unwrap()
}

fn controls(spec: &mut JobSpec) -> &mut qemicore_common::schema::interaction_family::Spec {
    let Some(InteractionSpec::Automatic { family }) = &mut spec.engine.interaction else {
        panic!("family")
    };
    family
}

#[test]
fn every_actual_family_candidate_uses_funded_population_contractions() {
    for method in ["RHF", "UHF", "ROHF", "MP2"] {
        let open = matches!(method, "UHF" | "ROHF");
        let spec = job(if open { 3 } else { 2 }, method, "factors");
        let bytes = plan(&spec, u64::MAX).unwrap().memory.required_bytes;
        let ctx = Ctx::new().with_memory_limit(bytes);
        let watch = population_ownership::Watch::new(&ctx, None, false);
        let result = run(&ctx.clone().with_progress(watch.clone()), &spec);
        assert!(result.props.is_some());
        assert_eq!(watch.counts(), [3, 3, if open { 3 } else { 0 }]);
        assert_eq!(watch.moment_counts(), [3; 4]);
        assert_eq!(ctx.memory().used(), 0);
        let ctx = Ctx::new().with_memory_limit(bytes);
        let watch = population_ownership::Watch::new(&ctx, None, true);
        let result = execute(&ctx.clone().with_progress(watch.clone()), &spec).unwrap();
        assert_eq!(result.status, Status::Fail);
        assert_eq!(result.error.unwrap().code(), "CANCELLED");
        assert!(result.props.is_none());
        assert_eq!(watch.counts(), [1, 1, 0]);
        assert_eq!(watch.moment_counts(), [0; 4]);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn every_esp_family_candidate_retains_native_funding_and_refunds_cancellation() {
    for method in ["RHF", "UHF", "ROHF", "MP2"] {
        let open = matches!(method, "UHF" | "ROHF");
        for scheme in ["chelpg", "mk", "resp"] {
            let mut spec = job(if open { 3 } else { 2 }, method, "factors");
            spec.task.charges = Some(scheme.into());
            let bytes = plan(&spec, u64::MAX).unwrap().memory.required_bytes;
            for cancel in [false, true] {
                let ctx = Ctx::new().with_memory_limit(bytes);
                let watch = population_ownership::Watch::for_esp(&ctx, None, cancel);
                let result = execute(&ctx.clone().with_progress(watch.clone()), &spec).unwrap();
                assert_eq!(watch.esp_count(), if cancel { 1 } else { 3 });
                if cancel {
                    assert_eq!(result.status, Status::Fail);
                    assert_eq!(result.error.unwrap().code(), "CANCELLED");
                } else {
                    assert_ne!(result.status, Status::Fail, "{:?}", result.error);
                    assert!(result.props.unwrap().esp.is_some());
                }
                assert_eq!(ctx.memory().used(), 0);
            }
        }
    }
}

#[test]
fn automatic_family_keeps_actual_localization_and_replays_corrupt_frames() {
    for scheme in ["boys", "pipek-mezey"] {
        let mut spec = job(2, "HF", "factors");
        spec.task.localize = Some(scheme.into());
        let ctx =
            Ctx::new().with_memory_limit(plan(&spec, u64::MAX).unwrap().memory.required_bytes);
        let actual = run(&ctx, &spec);
        assert_eq!(
            actual
                .props
                .as_ref()
                .unwrap()
                .localized
                .as_ref()
                .unwrap()
                .scheme,
            scheme
        );
        let mut plain = spec.clone();
        plain.task.localize = None;
        let reference = run(&Ctx::new(), &plain);
        assert_eq!(actual.energy, reference.energy);
        assert_eq!(actual.resource, reference.resource);
        let chosen = history(&actual).candidates[history(&actual).selected_candidate].candidate;
        let mut one = spec.clone();
        controls(&mut one).candidates = vec![chosen];
        if matches!(chosen, Candidate::Spectral { .. }) {
            controls(&mut one).thc = None;
        }
        assert_eq!(run(&Ctx::new(), &one).props, actual.props);
        let key = CacheKey::of(&spec).unwrap();
        let mut store = SqliteStore::in_memory().unwrap();
        store.record(&key, &actual, None).unwrap();
        assert!(
            execute_cached(&ctx, &spec, Some(&mut store))
                .unwrap()
                .run
                .cached
        );
        for pointer in [
            "/props/localized/orbitals/0/centroid_bohr/0",
            "/factorization/interaction/properties/occupied_orbitals_hash",
        ] {
            let mut corrupt = serde_json::to_value(&actual).unwrap();
            *corrupt.pointer_mut(pointer).unwrap() = if pointer.ends_with("hash") {
                json!("0".repeat(64))
            } else {
                json!(1.25)
            };
            store
                .record(&key, &serde_json::from_value(corrupt).unwrap(), None)
                .unwrap();
            let refreshed = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
            assert!(!refreshed.run.cached);
            assert_eq!(refreshed.props, actual.props);
        }
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn automatic_family_keeps_native_partition_results_and_replays_tampered_payloads() {
    for (scheme, refine) in [
        ("becke", false),
        ("bader", false),
        ("bader", true),
        ("hirshfeld", false),
        ("hirshfeld-i", false),
        ("cm5", false),
    ] {
        let mut spec = job(2, "HF", "factors");
        spec.task.charges = Some(scheme.into());
        if matches!(scheme, "becke" | "hirshfeld-i") {
            spec.task.charge_grid =
                Some(serde_json::from_value(json!({"preset":"coarse"})).unwrap());
        } else if scheme == "bader" {
            spec.task.bader = Some(
                serde_json::from_value(
                    json!({"spacing":0.8, "padding":2.4, "association_radius":1.0}),
                )
                .unwrap(),
            );
        }
        if refine {
            spec.task.bader_convergence = Some(
                serde_json::from_value(json!({
                    "max_rounds":1,"consecutive_rounds":1,"population_tolerance":1e-12,
                    "count_tolerance":1e-12,"expansion_cells":1
                }))
                .unwrap(),
            );
        }
        let ctx =
            Ctx::new().with_memory_limit(plan(&spec, u64::MAX).unwrap().memory.required_bytes);
        let actual = run(&ctx, &spec);
        let wire = serde_json::to_value(&actual).unwrap();
        let block = match scheme {
            "cm5" => "hirshfeld",
            "hirshfeld-i" => "hirshfeld_i",
            _ => scheme,
        };
        if matches!(scheme, "hirshfeld" | "cm5") {
            assert_eq!(wire["props"][block]["scheme"], scheme);
            assert_eq!(wire["props"][block]["cm5"].is_array(), scheme == "cm5");
        } else {
            assert_eq!(wire["props"][block]["status"], "computed");
        }
        if refine {
            assert!(
                actual
                    .warnings
                    .iter()
                    .any(|w| w.code == "BADER_NOT_CONVERGED")
            );
            assert_eq!(
                wire["props"][scheme]["convergence"]["stop"]["status"],
                "round_limit"
            );
        }
        assert_eq!(
            wire["factorization"]["interaction"]["properties"]["failures"],
            json!([])
        );
        let mut plain = spec.clone();
        plain.task.charges = None;
        plain.task.charge_grid = None;
        plain.task.bader = None;
        plain.task.bader_convergence = None;
        let reference = run(&Ctx::new(), &plain);
        assert_eq!(actual.energy, reference.energy);
        assert_eq!(actual.resource, reference.resource);
        let selected = history(&actual);
        let chosen = selected.candidates[selected.selected_candidate].candidate;
        let mut one = spec.clone();
        controls(&mut one).candidates = vec![chosen];
        if matches!(chosen, Candidate::Spectral { .. }) {
            controls(&mut one).thc = None;
        }
        assert_eq!(run(&Ctx::new(), &one).props, actual.props);
        let key = CacheKey::of(&spec).unwrap();
        let mut store = SqliteStore::in_memory().unwrap();
        store.record(&key, &actual, None).unwrap();
        let hit = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
        assert!(hit.run.cached); // Complete native replay, not metadata-only acceptance.
        assert_eq!(hit.props, actual.props);
        if refine {
            assert!(hit.warnings.iter().any(|w| w.code == "BADER_NOT_CONVERGED"));
        }
        let mut corrupt = wire;
        if scheme == "cm5" {
            corrupt["props"][block]["cm5"][0] = json!(0.125);
        } else {
            corrupt["props"][block]["electrons"] = json!(0.125);
        }
        store
            .record(&key, &serde_json::from_value(corrupt).unwrap(), None)
            .unwrap();
        let refreshed = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
        assert!(!refreshed.run.cached);
        assert_eq!(refreshed.props, actual.props);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn automatic_ionic_cycle_limits_keep_actual_winner_populations_and_warnings() {
    use qemicore_common::schema::hirshfeld_i::{HirshfeldIResult, HirshfeldISpec};
    let mut spec = job(2, "HF", "factors");
    spec.mol.geom = "He 0 0 0\nH 0 0 0.77".into();
    spec.mol.charge = 1;
    spec.task.charges = Some("hirshfeld-i".into());
    spec.task.hirshfeld_i = Some(HirshfeldISpec {
        max_iterations: Some(1),
        convergence: Some(1e-16),
        mixing: Some(0.5),
    });
    let ctx = Ctx::new().with_memory_limit(plan(&spec, u64::MAX).unwrap().memory.required_bytes);
    let actual = run(&ctx, &spec);
    let Some(HirshfeldIResult::Computed { data }) = &actual.props.as_ref().unwrap().hirshfeld_i
    else {
        panic!("ionic partition");
    };
    assert!(!data.converged);
    assert_eq!(data.iterations, 1);
    assert!(
        actual
            .warnings
            .iter()
            .any(|w| w.code == "HIRSHFELD_I_NOT_CONVERGED")
    );
    let selected = history(&actual);
    let chosen = selected.candidates[selected.selected_candidate].candidate;
    let mut one = spec.clone();
    controls(&mut one).candidates = vec![chosen];
    if matches!(chosen, Candidate::Spectral { .. }) {
        controls(&mut one).thc = None;
    }
    assert_eq!(run(&Ctx::new(), &one).props, actual.props);
    let mut store = SqliteStore::in_memory().unwrap();
    store
        .record(&CacheKey::of(&spec).unwrap(), &actual, None)
        .unwrap();
    // A family always re-evaluates its candidates; whether the complete replay
    // reuses a matching payload must not turn nonconverged charges into success.
    let replay = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
    assert_eq!(replay.props, actual.props);
    assert!(
        replay
            .warnings
            .iter()
            .any(|w| w.code == "HIRSHFELD_I_NOT_CONVERGED")
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn automatic_ensemble_rebuilds_each_candidate_recipe_and_replays_the_complete_payload() {
    let mut spec = job(2, "HF", "factors");
    spec.mol.geom = "He 0 0 0\nH 0 0 0.77".into();
    spec.mol.charge = 1;
    spec.task.charges = Some("resp-two-stage".into());
    spec.task.resp = Some(serde_json::from_value(json!({"stage_two_free":[0,1]})).unwrap());
    spec.task.resp_ensemble = Some(
        serde_json::from_value(
            json!({"conformers":[{"geom":"He 0 0 0\nH 0 0 0.9"}],"weights":[1.,3.]}),
        )
        .unwrap(),
    );
    let events = Arc::new(References::default());
    let ctx = Ctx::new()
        .with_memory_limit(plan(&spec, u64::MAX).unwrap().memory.required_bytes)
        .with_progress(events.clone());
    let actual = Box::new(run(&ctx, &spec));
    assert_eq!(events.0.load(Ordering::Relaxed), 3);
    let wire = serde_json::to_value(&*actual).unwrap();
    let refs = wire["props"]["resp"]["ensemble"]["retained"]["references"]
        .as_array()
        .unwrap();
    assert_eq!(refs.len(), 2);
    for r in refs {
        assert_eq!(
            r["source"]["convention"],
            "native-canonical-family-interaction/1"
        );
        assert_eq!(
            r["source"]["request"],
            wire["factorization"]["interaction"]["request"]
        );
    }
    let mut store = SqliteStore::in_memory().unwrap();
    let key = CacheKey::of(&spec).unwrap();
    store.record(&key, &actual, None).unwrap();
    let hit = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
    assert!(hit.run.cached);
    assert_eq!(hit.props, actual.props);
    assert_eq!(events.0.load(Ordering::Relaxed), 6);
    let mut corrupt = wire;
    corrupt["props"]["resp"]["ensemble"]["retained"]["references"][1]["density_hash"] =
        json!("0".repeat(64));
    store
        .record(&key, &serde_json::from_value(corrupt).unwrap(), None)
        .unwrap();
    let fresh = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
    assert!(!fresh.run.cached);
    assert_eq!(fresh.props, actual.props);
    assert_eq!(events.0.load(Ordering::Relaxed), 9);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn automatic_candidates_keep_requested_charge_fits_and_replay_complete_cache_payloads() {
    for scheme in ["chelpg", "resp-two-stage"] {
        let mut spec = job(2, "HF", "factors");
        spec.mol.geom = "He 0 0 0\nH 0 0 0.77".into();
        spec.mol.charge = 1;
        spec.task.charges = Some(scheme.into());
        if scheme == "resp-two-stage" {
            spec.task.resp = Some(qemicore_common::schema::job::RespSpec {
                stage_one_equivalences: vec![],
                stage_two_free: vec![0, 1],
                stage_two_equivalences: vec![],
            });
        }
        let events = Arc::new(References::default());
        let ctx = Ctx::new().with_progress(events.clone());
        let actual = run(&ctx, &spec);
        assert_eq!(events.0.load(Ordering::Relaxed), 3);
        assert_eq!(
            actual.props.as_ref().unwrap().esp.is_some(),
            scheme == "chelpg"
        );
        assert_eq!(
            actual.props.as_ref().unwrap().resp.is_some(),
            scheme == "resp-two-stage"
        );
        let mut store = SqliteStore::in_memory().unwrap();
        let key = CacheKey::of(&spec).unwrap();
        store.record(&key, &actual, None).unwrap();
        let hit = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
        assert!(hit.run.cached);
        assert_eq!(hit.props, actual.props);
        assert_eq!(events.0.load(Ordering::Relaxed), 6);
        let mut corrupt = actual.clone();
        if scheme == "chelpg" {
            corrupt.props.as_mut().unwrap().esp.as_mut().unwrap().rms += 0.125;
        } else if let Some(qemicore_common::schema::result::RespResult::Computed { data }) =
            &mut corrupt.props.as_mut().unwrap().resp
        {
            data.stage_two.rms += 0.125;
        }
        store.record(&key, &corrupt, None).unwrap();
        let replay = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
        assert!(!replay.run.cached);
        assert_eq!(replay.props, actual.props);
        assert_eq!(events.0.load(Ordering::Relaxed), 9);
    }
}

fn history(result: &CalcResult) -> &Selection {
    result
        .factorization
        .as_ref()
        .unwrap()
        .interaction
        .as_ref()
        .unwrap()
        .family
        .as_ref()
        .unwrap()
}

fn run(ctx: &Ctx, spec: &JobSpec) -> CalcResult {
    let result = execute(ctx, spec).unwrap();
    assert_ne!(result.status, Status::Fail, "{:?}", result.error);
    assert_eq!(ctx.memory().used(), 0);
    result
}

#[test]
fn strict_request_canonical_identity_and_shape_only_planning_agree() {
    let spec = job(2, "mp2", "factors");
    let canonical = canonical_spec(&spec).unwrap();
    assert_eq!(canonical_spec(&canonical).unwrap(), canonical);
    assert_eq!(
        canonical_spec(&JobSpec::from_toml(&canonical.to_toml().unwrap()).unwrap()).unwrap(),
        canonical
    );
    assert_eq!(
        CacheKey::of(&spec).unwrap(),
        CacheKey::of(&canonical).unwrap()
    );
    let planned = plan(&spec, u64::MAX).unwrap();
    assert_eq!(planned.memory.fock, "automatic");
    assert_eq!(planned.run_id, canonical.content_hash().unwrap().short());
    assert!(planned.plan.rationale.contains("every declared"));
    let mut reordered = spec.clone();
    controls(&mut reordered).candidates.reverse();
    assert_ne!(
        CacheKey::of(&spec).unwrap(),
        CacheKey::of(&reordered).unwrap()
    );
    for case in 0..6 {
        let mut bad = spec.clone();
        match case {
            0 => bad.task.prop = "energy".into(),
            1 => controls(&mut bad).candidates.clear(),
            2 => {
                let f = controls(&mut bad);
                f.candidates.push(f.candidates[0]);
            }
            3 => controls(&mut bad).candidates[1] = Candidate::Thc { rank: 1 },
            4 => controls(&mut bad).candidates[1] = Candidate::Thc { rank: 4 },
            _ => {
                controls(&mut bad).candidates[0] = Candidate::Spectral {
                    spectral_threshold: f64::NAN,
                }
            }
        }
        assert!(plan(&bad, u64::MAX).is_err(), "case {case}");
    }
    let mut wire = serde_json::to_value(&spec).unwrap();
    wire["engine"]["interaction"]["external_engine"] = json!("pyscf");
    assert!(JobSpec::from_json(&wire.to_string()).is_err());
}

#[test]
fn actual_closed_open_and_rohf_jobs_bind_the_family_not_a_fixed_surrogate() {
    for objective in ["factors", "integrals"] {
        for (n, method, convention) in [
            (2, "MP2", None),
            (3, "UHF", None),
            (3, "ROHF", Some("roothaan")),
            (3, "ROHF", Some("davidson")),
        ] {
            let mut spec = job(n, method, objective);
            spec.engine.rohf_convention = convention.map(str::to_string);
            spec.task.intent = Some("caller intent".into());
            let ctx = Ctx::new();
            let result = run(&ctx, &spec);
            let selection = history(&result);
            assert_eq!(selection.outcome, Outcome::Met);
            let expected = selection
                .candidates
                .iter()
                .enumerate()
                .flat_map(|(i, c)| {
                    c.rows
                        .iter()
                        .enumerate()
                        .map(move |(j, r)| (r.toffolis, r.logical_qubits, r.steps, i, j))
                })
                .min()
                .unwrap();
            assert_eq!(
                (selection.selected_candidate, selection.selected_encoding),
                (expected.3, Some(expected.4))
            );
            let source = result
                .factorization
                .as_ref()
                .unwrap()
                .interaction
                .as_ref()
                .unwrap();
            assert_eq!(source.convention, "native-canonical-family-interaction/1");
            assert!(!matches!(source.request, InteractionSpec::Automatic { .. }));
            let request_hash = canonical_spec(&spec)
                .unwrap()
                .content_hash()
                .unwrap()
                .to_string();
            assert_eq!(
                source.properties.as_ref().unwrap().request_hash,
                request_hash
            );
            assert_eq!(source.resource.as_ref().unwrap().request_hash, request_hash);
            assert_eq!(result.run.intent.as_deref(), Some("caller intent"));
            let selected = &selection.candidates[selection.selected_candidate];
            assert_eq!(selected.retained_hash, source.retained_hash);
            assert_eq!(
                selected.resource_factors_hash,
                source.resource.as_ref().unwrap().factors_hash
            );
            let restored = CalcResult::from_json(&result.to_json().unwrap()).unwrap();
            assert_eq!(history(&restored), selection);
            let markdown = qemicore_common::report::markdown::render(&result).unwrap();
            assert!(markdown.contains("Automatic interaction-family selection"));
            assert!(markdown.contains("logical_toffolis"));
        }
    }
}

#[test]
fn explicit_unmet_allowance_is_warned_without_claiming_success() {
    let mut spec = job(2, "MP2", "factors");
    let family = controls(&mut spec);
    family.candidates = vec![Candidate::Thc { rank: 2 }];
    family.replacement_target_ha = qemicore_common::units::Energy::hartree(1e-30);
    let result = run(&Ctx::new(), &spec);
    assert_eq!(history(&result).outcome, Outcome::UnmetAllowance);
    assert!(!history(&result).provider_met);
    assert!(history(&result).selected_encoding.is_some());
    assert_eq!(
        result.warnings.last().unwrap().code,
        "INTERACTION_FAMILY_UNMET"
    );
    assert!(
        qemicore_common::report::markdown::render(&result)
            .unwrap()
            .contains("unsuccessful — provider allowance unmet")
    );
}

#[test]
fn complete_exact_short_live_admission_and_cancellation_precede_cache_reads() {
    let spec = job(2, "HF", "factors");
    let bytes = plan(&spec, u64::MAX).unwrap().memory.required_bytes;
    run(&Ctx::new().with_memory_limit(bytes), &spec);
    let mut store = ProbeStore(std::cell::Cell::new(0));
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert!(execute_cached(&short, &spec, Some(&mut store)).is_err());
    assert_eq!(store.0.get(), 0);
    let ctx = Ctx::new().with_memory_limit(bytes);
    let held = ctx.reserve_memory(1).unwrap();
    assert!(execute_cached(&ctx, &spec, Some(&mut store)).is_err());
    assert_eq!(store.0.get(), 0);
    drop(held);
    ctx.cancel_token().cancel();
    assert!(matches!(
        execute_cached(&ctx, &spec, Some(&mut store)),
        Err(QError::Cancelled { .. })
    ));
    assert_eq!(store.0.get(), 0);
    assert_eq!(ctx.memory().used(), 0);
}

struct ProbeStore(std::cell::Cell<usize>);
impl ResultStore for ProbeStore {
    fn lookup(&self, _: &CacheKey) -> qemicore_common::Result<Option<CalcResult>> {
        self.0.set(self.0.get() + 1);
        Ok(None)
    }
    fn lookup_bounded(
        &self,
        key: &CacheKey,
        _: u64,
    ) -> qemicore_common::Result<Option<CalcResult>> {
        self.lookup(key)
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
fn active_costs_keep_each_candidates_native_full_reference_and_actual_selected_energy() {
    let mut full = job(4, "MP2", "factors");
    full.mol.geom = "H 0 0 0\nH 0 0 0.74\nH 0 0 2.5\nH 0 0 3.24".into();
    full.mol.mult = 1;
    let ctx = Ctx::new();
    let reference = run(&ctx, &full);
    let mut active = full.clone();
    active.task.active_space = Some(
        serde_json::from_value(json!({"selection":"window","electrons":2,"orbitals":2})).unwrap(),
    );
    let projected = run(&ctx, &active);
    assert_eq!(reference.resource.as_ref().unwrap().orbitals, 4);
    assert_eq!(projected.resource.as_ref().unwrap().orbitals, 2);
    for (a, b) in history(&reference)
        .candidates
        .iter()
        .zip(&history(&projected).candidates)
    {
        assert_eq!(a.candidate, b.candidate);
        assert_eq!(a.replacement_bound_ha, b.replacement_bound_ha);
        assert_eq!(a.retained_hash, b.retained_hash);
        assert_eq!(a.resource_frame_hash, b.resource_frame_hash);
        assert_ne!(a.resource_factors_hash, b.resource_factors_hash);
    }
    for (request, result) in [(&full, &reference), (&active, &projected)] {
        // Independently execute the chosen fixed candidate in the same canonical
        // family frame. Do not send it through the legacy AO-fit dispatch.
        let info = history(result);
        let chosen = info.candidates[info.selected_candidate].candidate;
        let mut one = request.clone();
        controls(&mut one).candidates = vec![chosen];
        if matches!(chosen, Candidate::Spectral { .. }) {
            controls(&mut one).thc = None;
        }
        let individual = run(&ctx, &one);
        assert_eq!(individual.energy, result.energy);
        assert_eq!(individual.props, result.props);
        assert_eq!(individual.diag, result.diag);
    }
}

fn correction_family(selector: &str, objective: &str) -> JobSpec {
    let mut spec = job(7, "MP2", objective);
    spec.mol.geom = "O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587".into();
    spec.mol.mult = 1;
    controls(&mut spec).candidates = vec![
        Candidate::Spectral {
            spectral_threshold: 0.02,
        },
        Candidate::Thc { rank: 28 },
    ];
    let mut active = match selector {
        "avas" => json!({"selection":"avas","atomic_orbitals":["O p"]}),
        "entropy" => json!({"selection":"entropy"}),
        name => json!({"selection":name,"electrons":4,"orbitals":4}),
    };
    active["diagnostic"] = json!("nevpt2");
    spec.task.active_space = Some(serde_json::from_value(active).unwrap());
    spec
}

fn correction_summary(result: &CalcResult) -> &qemicore_common::schema::result::ActiveSpaceInfo {
    use qemicore_common::schema::error_term::{ConfidenceBasis, TermKind};
    assert_ne!(result.status, Status::Fail, "{:?}", result.error);
    let resource = result.resource.as_ref().unwrap();
    let active = resource.active_space.as_ref().unwrap();
    let correction = active.correction.as_ref().unwrap();
    correction.validate().unwrap();
    let expected = qemicore_resource::budget::correlated_active_space(correction).unwrap();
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
        assert_eq!(terms, [&expected]);
        assert_eq!(terms[0].basis, ConfidenceBasis::Heuristic);
        assert!(terms[0].coverage.is_none() && terms[0].calibration.is_none());
    }
    active
}

#[test]
fn automatic_selected_corrections_match_the_actual_winner_for_every_selector() {
    for objective in ["factors", "integrals"] {
        for selector in ["window", "natural", "entropy", "avas"] {
            let spec = correction_family(selector, objective);
            let bytes = plan(&spec, u64::MAX).unwrap().memory.required_bytes;
            let ctx = Ctx::new().with_memory_limit(bytes);
            let actual = run(&ctx, &spec);
            let active = correction_summary(&actual);
            let selection = history(&actual);
            assert_eq!(selection.candidates.len(), 2);
            let chosen = selection.candidates[selection.selected_candidate].candidate;
            let mut one = spec.clone();
            controls(&mut one).candidates = vec![chosen];
            if matches!(chosen, Candidate::Spectral { .. }) {
                controls(&mut one).thc = None;
            }
            // Preserve the family canonical frame; legacy fixed-provider AO
            // initialization is not a substitute for this selected candidate.
            let individual = run(&ctx, &one);
            assert_eq!(active, correction_summary(&individual));
            assert_eq!(actual.energy, individual.energy);
            one.task.active_space.as_mut().unwrap().diagnostic = None;
            let legacy = run(&ctx, &one);
            assert_eq!(legacy.energy, actual.energy);
            let old = legacy
                .resource
                .as_ref()
                .unwrap()
                .active_space
                .as_ref()
                .unwrap();
            assert!(old.correction.is_none());
            assert_eq!(
                old.correlation_outside.unwrap().to_bits(),
                active.correlation_outside.unwrap().to_bits()
            );
        }
    }
}

#[test]
fn automatic_correction_cache_admission_and_worker_identity_are_preserved() {
    let spec = correction_family("natural", "factors");
    let bytes = plan(&spec, u64::MAX).unwrap().memory.required_bytes;
    let ctx = Ctx::new().with_memory_limit(bytes);
    let mut store = SqliteStore::in_memory().unwrap();
    let actual = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
    correction_summary(&actual);
    let hit = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
    assert!(hit.run.cached);
    assert_eq!(hit.resource, actual.resource);
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert_eq!(
        execute_cached(&short, &spec, Some(&mut store))
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);
    let mut stale = actual.clone();
    let correction = stale
        .resource
        .as_mut()
        .unwrap()
        .active_space
        .as_mut()
        .unwrap()
        .correction
        .as_mut()
        .unwrap();
    correction.reference_energy_ha += 0.125;
    correction.total_energy_ha = correction.reference_energy_ha + correction.correction_energy_ha;
    // The report and budget still validate: wire consistency is not evidence
    // that this altered reference belongs to the actual selected calculation.
    correction_summary(&stale);
    store
        .record(&CacheKey::of(&spec).unwrap(), &stale, None)
        .unwrap();
    let refreshed = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
    assert!(!refreshed.run.cached);
    assert_eq!(refreshed.resource, actual.resource);
    assert_eq!(history(&refreshed), history(&actual));
    assert_eq!(ctx.memory().used(), 0);
    for threads in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let repeated = pool.install(|| run(&Ctx::new().with_memory_limit(bytes), &spec));
        assert_eq!(
            serde_json::to_vec(&repeated.resource).unwrap(),
            serde_json::to_vec(&actual.resource).unwrap()
        );
        assert_eq!(history(&repeated), history(&actual));
        assert_eq!(repeated.energy, actual.energy);
    }
}

#[test]
fn actual_allocated_rows_and_factory_reports_survive_winner_transfer() {
    let mut spec = job(2, "MP2", "factors");
    spec.task.encoding = Some(serde_json::from_value(json!({
        "sf_allocation":{"algorithm_target_ha":1.0,"min_bits":14,"max_bits":14},
        "df_allocation":{"algorithm_target_ha":1.0,"thresholds_ha":[0.,0.01],"min_bits":14,"max_bits":14},
        "parallel_factory":{"factories":2}
    })).unwrap());
    let result = run(&Ctx::new(), &spec);
    let info = history(&result);
    let source = &info.candidates[info.selected_candidate];
    let resource = result.resource.as_ref().unwrap();
    assert!(resource.df_allocation.is_some());
    assert!(resource.encodings.iter().any(|r| r.allocation.is_some()));
    assert_eq!(source.rows.len(), resource.encodings.len());
    for (record, row) in source.rows.iter().zip(&resource.encodings) {
        assert_eq!(record.toffolis, row.toffolis);
        assert_eq!(record.logical_qubits, row.logical_qubits);
        assert_eq!(record.steps, row.steps);
        assert!(row.parallel_factory.is_some() && row.factory.is_some());
    }
}

#[test]
fn failed_native_evaluations_return_no_partial_family_or_selected_result() {
    for case in 0..2 {
        let mut spec = job(3, "UHF", "factors");
        if case == 0 {
            spec.engine.max_iterations = Some(1);
        } else {
            spec.engine.linear_dependency_threshold = Some(10.);
        }
        let ctx = Ctx::new();
        let result = execute(&ctx, &spec).unwrap();
        assert_eq!(result.status, Status::Fail);
        assert!(result.error.is_some());
        assert!(result.factorization.is_none());
        assert!(result.resource.is_none());
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn native_cache_replay_preserves_annotations_and_the_stored_entry() {
    let mut spec = job(2, "MP2", "factors");
    let ctx = Ctx::new();
    let mut store = SqliteStore::in_memory().unwrap();
    spec.task.intent = Some("first".into());
    let first = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
    assert_eq!(first.run.intent.as_deref(), Some("first"));
    spec.task.intent = Some("second".into());
    let second = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
    assert!(second.run.cached);
    assert_eq!(second.run.intent.as_deref(), Some("second"));
    assert_eq!(history(&first), history(&second));
    assert_eq!(first.energy, second.energy);
    let stored = store
        .lookup(&CacheKey::of(&spec).unwrap())
        .unwrap()
        .unwrap();
    assert_eq!(
        stored.run.wall_seconds.to_bits(),
        first.run.wall_seconds.to_bits()
    );
    assert_eq!(ctx.memory().used(), 0);
}

fn altered(result: &CalcResult, case: usize) -> CalcResult {
    let mut value = serde_json::to_value(result).unwrap();
    let family = &mut value["factorization"]["interaction"]["family"];
    match case {
        0 => {
            family["candidates"].as_array_mut().unwrap().pop().unwrap();
        }
        1 => family["candidates"][0]["rows"][0]["toffolis"] = json!(1),
        2 => family["candidates"][0]["payload_hash"] = json!("a".repeat(64)),
        3 => family["frame"]["orthogonalizer_hash"] = json!("a".repeat(64)),
        4 => family["candidates"][0]["replacement_bound_ha"] = json!(-0.0),
        5 => value["energy"]["total"] = json!(-123.0),
        6 => value["factorization"]["interaction"]["family"] = serde_json::Value::Null,
        7 => value["factorization"]["interaction"]["retained_hash"] = json!("b".repeat(64)),
        8 => value["props"] = serde_json::Value::Null,
        _ => value["warnings"].as_array_mut().unwrap().push(
            serde_json::to_value(qemicore_common::error::Warning {
                code: "ALTERED_NATIVE_WARNING".into(),
                severity: qemicore_common::error::Severity::Warning,
                stage: "native".into(),
                message: "must remain payload-bound".into(),
            })
            .unwrap(),
        ),
    }
    serde_json::from_value(value).unwrap()
}

#[test]
fn cache_replays_all_candidate_records_frames_and_scientific_payload() {
    let spec = job(2, "MP2", "factors");
    let ctx = Ctx::new();
    let native = run(&ctx, &spec);
    let key = CacheKey::of(&spec).unwrap();
    let mut store = SqliteStore::in_memory().unwrap();
    for case in 0..10 {
        let stale = altered(&native, case);
        store.record(&key, &stale, None).unwrap();
        let fresh = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
        assert!(!fresh.run.cached, "tamper {case}");
        assert_ne!(
            fresh.status,
            Status::Fail,
            "tamper {case}: {:?}",
            fresh.error
        );
        assert_eq!(fresh.energy, native.energy);
        assert_eq!(history(&fresh), history(&native));
        assert_eq!(fresh.props, native.props);
        assert_eq!(fresh.warnings, native.warnings);
        assert_eq!(ctx.memory().used(), 0);
        let hit = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
        assert!(hit.run.cached, "repaired {case}");
    }
}

#[test]
fn native_cache_audit_reuses_replay_and_preserves_matched_or_tampered_records() {
    use qemicore_common::schema::cache::AuditOutcome;
    let spec = job(2, "MP2", "integrals");
    let ctx = Ctx::new();
    let native = run(&ctx, &spec);
    let key = CacheKey::of(&spec).unwrap();
    let mut store = SqliteStore::in_memory().unwrap();
    // Construct one large typed document at a time; do not put a three-result
    // array and all its move temporaries on the default test-thread stack.
    for case in [0, 5, 2] {
        let stale = if case == 0 {
            native.clone()
        } else {
            altered(&native, case)
        };
        store.record(&key, &stale, None).unwrap();
        let before = store.lookup(&key).unwrap().unwrap().to_json().unwrap();
        let result =
            execute_cached_verified(&ctx, &spec, &mut store, Verification::default()).unwrap();
        let audit = result.cache_audit.as_ref().unwrap();
        assert!(!result.run.cached);
        if stale.energy == native.energy && history(&stale) == history(&native) {
            assert_eq!(audit.outcome, AuditOutcome::Matched);
            assert_ne!(result.status, Status::Fail);
        } else {
            assert_eq!(audit.outcome, AuditOutcome::Mismatch);
            assert_eq!(result.status, Status::Fail);
            assert!(matches!(result.error, Some(QError::Numeric { .. })));
            assert!(!audit.differing_fields.is_empty());
        }
        assert_eq!(
            store.lookup(&key).unwrap().unwrap().to_json().unwrap(),
            before
        );
        assert_eq!(ctx.memory().used(), 0);
    }
    let policy = (2..1000)
        .map(|n| Verification::every(n).unwrap())
        .find(|p| !p.selects(&key))
        .unwrap();
    store.record(&key, &native, None).unwrap();
    let hit = execute_cached_verified(&ctx, &spec, &mut store, policy).unwrap();
    assert!(hit.run.cached);
    assert_eq!(hit.cache_audit.unwrap().outcome, AuditOutcome::NotSelected);
    store.record(&key, &altered(&native, 5), None).unwrap();
    let miss = execute_cached_verified(&ctx, &spec, &mut store, policy).unwrap();
    assert!(!miss.run.cached);
    assert_eq!(miss.energy, native.energy);
    assert_eq!(miss.cache_audit.unwrap().outcome, AuditOutcome::NotReused);
}

#[test]
fn cache_admission_covers_simultaneous_owners_and_audit_at_the_exact_plan() {
    use qemicore_common::schema::cache::AuditOutcome;
    let spec = job(2, "HF", "factors");
    let bytes = plan(&spec, u64::MAX).unwrap().memory.required_bytes;
    let ctx = Ctx::new().with_memory_limit(bytes);
    let mut store = SqliteStore::in_memory().unwrap();
    let first = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
    assert_ne!(first.status, Status::Fail, "{:?}", first.error);
    assert!(
        execute_cached(&ctx, &spec, Some(&mut store))
            .unwrap()
            .run
            .cached
    );
    let audited =
        execute_cached_verified(&ctx, &spec, &mut store, Verification::default()).unwrap();
    assert_eq!(audited.cache_audit.unwrap().outcome, AuditOutcome::Matched);
    assert_eq!(ctx.memory().used(), 0);
    let other_profile = Ctx::new().with_memory_limit(bytes + 1);
    assert!(
        !execute_cached(&other_profile, &spec, Some(&mut store))
            .unwrap()
            .run
            .cached
    );
    assert_eq!(other_profile.memory().used(), 0);
}

#[test]
fn unsuccessful_family_warning_is_required_even_on_native_cache_replay() {
    let mut spec = job(2, "HF", "factors");
    let family = controls(&mut spec);
    family.candidates = vec![Candidate::Thc { rank: 2 }];
    family.replacement_target_ha = qemicore_common::units::Energy::hartree(1e-30);
    let ctx = Ctx::new();
    let mut store = SqliteStore::in_memory().unwrap();
    let first = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
    assert_eq!(history(&first).outcome, Outcome::UnmetAllowance);
    assert!(
        execute_cached(&ctx, &spec, Some(&mut store))
            .unwrap()
            .run
            .cached
    );
    let mut bad = first;
    bad.warnings.pop();
    store
        .record(&CacheKey::of(&spec).unwrap(), &bad, None)
        .unwrap();
    let repaired = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
    assert!(!repaired.run.cached);
    assert_eq!(
        repaired.warnings.last().unwrap().code,
        "INTERACTION_FAMILY_UNMET"
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn misses_hits_and_audits_evaluate_each_native_candidate_exactly_once() {
    let spec = job(2, "HF", "factors");
    let references = Arc::new(References::default());
    let ctx = Ctx::new().with_progress(references.clone());
    let native = run(&ctx, &spec);
    assert_eq!(references.0.swap(0, Ordering::Relaxed), 3);
    let mut store = SqliteStore::in_memory().unwrap();
    for case in 0..4 {
        if case == 3 {
            store
                .record(&CacheKey::of(&spec).unwrap(), &altered(&native, 5), None)
                .unwrap();
        }
        let result = if case == 2 {
            execute_cached_verified(&ctx, &spec, &mut store, Verification::default()).unwrap()
        } else {
            execute_cached(&ctx, &spec, Some(&mut store)).unwrap()
        };
        assert_ne!(
            result.status,
            Status::Fail,
            "case {case}: {:?}",
            result.error
        );
        assert_eq!(references.0.swap(0, Ordering::Relaxed), 3, "case {case}");
        assert_eq!(ctx.memory().used(), 0);
    }
}
