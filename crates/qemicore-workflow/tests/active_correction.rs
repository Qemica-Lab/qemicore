//! Selected-space correction handoff; native consistency, not physical calibration.
use qemicore_common::{
    ctx::Ctx,
    schema::{
        active_correction::ActiveCorrectionInput,
        error_term::{ConfidenceBasis, TermKind},
        job::JobSpec,
        plan::CostEstimate,
        result::{CalcResult, Status},
    },
};
use qemicore_workflow::{
    execute, plan,
    settings::canonical_spec,
    store::{CacheKey, ResultStore, SqliteStore, execute_cached},
};
use serde_json::json;

fn job(fock: &str, selection: &str) -> JobSpec {
    let mut active = match selection {
        "avas" => json!({"selection":"avas", "atomic_orbitals":["O p"]}),
        "entropy" => json!({"selection":"entropy"}),
        name => json!({"selection":name, "electrons":4, "orbitals":4}),
    };
    active["diagnostic"] = json!("nevpt2");
    serde_json::from_value(json!({
        "mol":{"geom":"O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587"},
        "method":{"method":"RHF", "basis":"STO-3G"},
        "engine":{"fock":fock, "cholesky_threshold":1e-10, "stability":{"mode":"off"}},
        "task":{"prop":"resource", "active_space":active}
    }))
    .unwrap()
}

fn small(fock: &str) -> JobSpec {
    let mut spec = job(fock, "window");
    spec.mol.geom = "Li 0 0 0\nH 0 0 1.6".into();
    let a = spec.task.active_space.as_mut().unwrap();
    a.electrons = 2;
    a.orbitals = 2;
    spec
}

fn run(ctx: &Ctx, spec: &JobSpec) -> CalcResult {
    let result = execute(ctx, spec).unwrap();
    assert_ne!(result.status, Status::Fail, "{:?}", result.error);
    assert_eq!(ctx.memory().used(), 0);
    result
}

fn verify(result: &CalcResult) {
    let resource = result.resource.as_ref().unwrap();
    let active = resource.active_space.as_ref().unwrap();
    let c = active.correction.as_ref().unwrap();
    c.validate().unwrap();
    assert_eq!(c.core.len(), active.core_orbitals);
    assert_eq!(c.active.len(), active.orbitals);
    assert_eq!(c.alpha_electrons + c.beta_electrons, active.electrons);
    let expected = qemicore_resource::budget::correlated_active_space(c).unwrap();
    for b in std::iter::once(resource.budget.as_ref().unwrap()).chain(
        resource
            .encodings
            .iter()
            .map(|r| r.budget.as_ref().unwrap()),
    ) {
        let terms: Vec<_> = b
            .terms
            .iter()
            .filter(|t| t.kind == TermKind::ActiveSpace)
            .collect();
        assert_eq!(terms, [&expected]);
        assert_eq!(terms[0].basis, ConfidenceBasis::Heuristic);
        assert!(terms[0].coverage.is_none());
    }
    let markdown = qemicore_common::report::markdown::render(result).unwrap();
    assert!(markdown.contains("Selected-space correlated diagnostic"));
    assert!(markdown.contains("not a rigorous/calibrated truncation bound"));
    let restored: CalcResult = serde_json::from_str(&result.to_json().unwrap()).unwrap();
    assert_eq!(restored.resource, result.resource);
}

#[test]
fn identity_defaults_round_trips_and_unsupported_consumers() {
    let spec = small("dense");
    let canonical = canonical_spec(&spec).unwrap();
    assert_eq!(canonical_spec(&canonical).unwrap(), canonical);
    assert_eq!(
        canonical_spec(&JobSpec::from_toml(&canonical.to_toml().unwrap()).unwrap()).unwrap(),
        canonical
    );
    let mut legacy = spec.clone();
    legacy.task.active_space.as_mut().unwrap().diagnostic = None;
    let old = canonical_spec(&legacy).unwrap();
    legacy.task.active_space.as_mut().unwrap().diagnostic = Some("MP2".into());
    assert_eq!(canonical_spec(&legacy).unwrap(), old);
    assert_ne!(CacheKey::of(&spec).unwrap(), CacheKey::of(&legacy).unwrap());
    let mut upper = spec.clone();
    upper.task.active_space.as_mut().unwrap().diagnostic = Some("NEVPT2".into());
    assert_eq!(CacheKey::of(&upper).unwrap(), CacheKey::of(&spec).unwrap());
    for mutation in 0..7 {
        let mut bad = spec.clone();
        match mutation {
            0 => bad.task.prop = "energy".into(),
            1 => bad.task.prop = "dynamics".into(),
            2 => bad.method.method = "UHF".into(),
            3 => bad.method.functional = "PBE".into(),
            4 => bad.task.target = Some("1 kcal/mol".into()),
            5 => bad.task.budget = Some("1 s".into()),
            _ => bad.task.active_space.as_mut().unwrap().diagnostic = Some("unknown".into()),
        }
        assert!(canonical_spec(&bad).is_err(), "mutation {mutation}");
    }
    // Direct Fock without Cholesky still supplies dense resource integrals.
    let mut direct = small("direct");
    direct.engine.cholesky_threshold = None;
    let ctx = Ctx::new();
    let mut store = SqliteStore::in_memory().unwrap();
    let result = execute_cached(&ctx, &direct, Some(&mut store)).unwrap();
    assert_ne!(result.status, Status::Fail, "{:?}", result.error);
    assert_eq!(
        result
            .resource
            .as_ref()
            .unwrap()
            .active_space
            .as_ref()
            .unwrap()
            .correction
            .as_ref()
            .unwrap()
            .input,
        ActiveCorrectionInput::Dense
    );
    assert!(
        execute_cached(&ctx, &direct, Some(&mut store))
            .unwrap()
            .run
            .cached
    );
}

#[test]
fn ordinary_selectors_use_actual_inputs_and_one_heuristic_without_changing_scf() {
    for fock in ["dense", "direct"] {
        for selector in ["window", "natural", "entropy", "avas"] {
            let ctx = Ctx::new();
            let spec = job(fock, selector);
            let result = run(&ctx, &spec);
            verify(&result);
            let mut legacy = spec.clone();
            legacy.task.active_space.as_mut().unwrap().diagnostic = None;
            let reference = run(&ctx, &legacy);
            assert_eq!(result.energy, reference.energy);
            let a = result
                .resource
                .as_ref()
                .unwrap()
                .active_space
                .as_ref()
                .unwrap();
            let b = reference
                .resource
                .as_ref()
                .unwrap()
                .active_space
                .as_ref()
                .unwrap();
            assert_eq!(
                a.correlation_outside.unwrap().to_bits(),
                b.correlation_outside.unwrap().to_bits()
            );
            assert_eq!(
                a.correction.as_ref().unwrap().input == ActiveCorrectionInput::Dense,
                fock == "dense"
            );
            assert!(b.correction.is_none());
            if fock == "direct" {
                let model = &result.resource.as_ref().unwrap().model;
                assert!(model.contains("reconstructs the full selected-frame MO n^4 tensor"));
                assert!(model.contains("budget uses the absolute native fixed-orbital SC-NEVPT2"));
                assert!(!model.contains("never held"));
                assert!(!model.contains("outside-correlation term remains an MP2 heuristic"));
                let legacy_model = &reference.resource.as_ref().unwrap().model;
                assert!(legacy_model.contains("with the n^4 array never held"));
                assert!(legacy_model.contains("outside-correlation term remains an MP2 heuristic"));
            }
        }
    }
}

#[test]
fn fitted_and_automatic_dense_selectors_keep_their_actual_input_and_cache_binding() {
    for fock in [Some("df"), None] {
        for selector in ["window", "natural", "entropy", "avas"] {
            let mut spec = job("dense", selector);
            spec.engine.fock = fock.map(str::to_string);
            let ctx = Ctx::new();
            let mut store = SqliteStore::in_memory().unwrap();
            let result = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
            assert_ne!(
                result.status,
                Status::Fail,
                "{fock:?}/{selector}: {:?}",
                result.error
            );
            verify(&result);
            let canonical = canonical_spec(&spec).unwrap();
            assert_eq!(
                canonical.engine.fock.as_deref(),
                Some(fock.unwrap_or("dense"))
            );
            let active = result
                .resource
                .as_ref()
                .unwrap()
                .active_space
                .as_ref()
                .unwrap();
            match active.correction.as_ref().unwrap().input {
                ActiveCorrectionInput::Dense => assert!(fock.is_none()),
                ActiveCorrectionInput::OrbitalPairFactors { count } => {
                    assert_eq!(fock, Some("df"));
                    assert_eq!(count, result.factorization.as_ref().unwrap().rank);
                }
            }
            let mut legacy = spec.clone();
            legacy.task.active_space.as_mut().unwrap().diagnostic = None;
            let reference = run(&ctx, &legacy);
            assert_eq!(result.energy, reference.energy);
            assert_eq!(
                active.correlation_outside.unwrap().to_bits(),
                reference
                    .resource
                    .as_ref()
                    .unwrap()
                    .active_space
                    .as_ref()
                    .unwrap()
                    .correlation_outside
                    .unwrap()
                    .to_bits()
            );
            let hit = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
            assert!(hit.run.cached, "{fock:?}/{selector}");
            assert_eq!(hit.run.id, result.run.id);
            assert_eq!(hit.resource, result.resource);
            assert_eq!(ctx.memory().used(), 0);
        }
    }
}

#[test]
fn retained_providers_bind_the_actual_partition_and_replay_the_correction() {
    for provider in [
        json!({"kind":"spectral","cholesky_threshold":1e-12,"spectral_threshold":0.02}),
        json!({"kind":"thc","cholesky_threshold":1e-12,"rank":28,"max_iterations":0}),
    ] {
        let mut spec = job("dense", "window");
        spec.engine.fock = None;
        spec.engine.cholesky_threshold = None;
        spec.engine.interaction = Some(serde_json::from_value(provider).unwrap());
        let ctx = Ctx::new();
        let mut store = SqliteStore::in_memory().unwrap();
        let result = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
        assert_ne!(result.status, Status::Fail, "{:?}", result.error);
        verify(&result);
        let active = result
            .resource
            .as_ref()
            .unwrap()
            .active_space
            .as_ref()
            .unwrap();
        let c = active.correction.as_ref().unwrap();
        let binding = result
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
            .as_ref()
            .unwrap();
        assert_eq!(c.core, binding.core);
        assert_eq!(c.active, binding.selected);
        assert_eq!(c.full_orbitals, binding.reference_orbitals);
        assert!(matches!(
            c.input,
            ActiveCorrectionInput::OrbitalPairFactors { .. }
        ));
        let hit = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
        assert!(hit.run.cached);
        assert_eq!(hit.resource, result.resource);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn stale_correction_and_duplicate_budget_terms_are_recomputed() {
    let spec = small("direct");
    let ctx = Ctx::new();
    let key = CacheKey::of(&spec).unwrap();
    let mut store = SqliteStore::in_memory().unwrap();
    let original = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
    assert_ne!(original.status, Status::Fail, "{:?}", original.error);
    assert!(
        execute_cached(&ctx, &spec, Some(&mut store))
            .unwrap()
            .run
            .cached
    );
    let bytes = plan(&spec, u64::MAX).unwrap().memory.required_bytes;
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert_eq!(
        execute_cached(&short, &spec, Some(&mut store))
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);
    for mutation in 0..11 {
        let mut stale = original.clone();
        let a = stale
            .resource
            .as_mut()
            .unwrap()
            .active_space
            .as_mut()
            .unwrap();
        match mutation {
            0 => a.correction = None,
            1 => a.correction.as_mut().unwrap().method = "obsolete".into(),
            2 => a.correction.as_mut().unwrap().input = ActiveCorrectionInput::Dense,
            3 => a.correction.as_mut().unwrap().total_energy_ha += 0.1,
            4 => a.correction.as_mut().unwrap().core.clear(),
            5 => a.correction.as_mut().unwrap().full_orbitals += 1,
            6 => a.atomic_orbitals = Some(vec!["Li s".into()]),
            7 => a.threshold = Some(0.1),
            8 => a.entropies = Some(vec![0.0; a.orbitals]),
            9 => {
                let model = &mut stale.resource.as_mut().unwrap().model;
                *model = model.replace(
                    "reconstructs the full selected-frame MO n^4 tensor",
                    "never held",
                );
            }
            _ => {
                let model = &mut stale.resource.as_mut().unwrap().model;
                *model = model.replace(
                    "budget uses the absolute native fixed-orbital SC-NEVPT2",
                    "budget uses MP2",
                );
            }
        }
        store.record(&key, &stale, None).unwrap();
        let fresh = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
        assert!(!fresh.run.cached, "mutation {mutation}");
        assert_eq!(fresh.resource, original.resource);
    }
    let resource = original.resource.as_ref().unwrap();
    for target in 0..=resource.encodings.len() {
        let mut stale = original.clone();
        let r = stale.resource.as_mut().unwrap();
        let b = if target == 0 {
            r.budget.as_mut().unwrap()
        } else {
            r.encodings[target - 1].budget.as_mut().unwrap()
        };
        let term = b
            .terms
            .iter()
            .find(|t| t.kind == TermKind::ActiveSpace)
            .unwrap()
            .clone();
        b.terms.push(term);
        store.record(&key, &stale, None).unwrap();
        let fresh = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
        assert!(!fresh.run.cached);
        assert_eq!(fresh.resource, original.resource);
    }
}

#[test]
fn planning_admits_the_composition_and_refuses_short_memory_without_fallback() {
    for fock in ["dense", "direct"] {
        let spec = small(fock);
        let p = plan(&spec, u64::MAX).unwrap();
        assert!(matches!(p.cost, CostEstimate::NotYet { .. }));
        let mut legacy = spec.clone();
        legacy.task.active_space.as_mut().unwrap().diagnostic = None;
        assert!(p.memory.required_bytes > plan(&legacy, u64::MAX).unwrap().memory.required_bytes);
        assert!(
            !plan(&spec, p.memory.required_bytes - 1)
                .unwrap()
                .memory
                .fits
        );
        let short = Ctx::new().with_memory_limit(p.memory.required_bytes - 1);
        match execute(&short, &spec) {
            Err(error) => assert_eq!(error.code(), "MEM_EXCEEDED"),
            Ok(result) => {
                assert_eq!(result.status, Status::Fail);
                assert_eq!(result.error.unwrap().code(), "MEM_EXCEEDED");
            }
        }
        assert_eq!(short.memory().used(), 0);
        verify(&run(
            &Ctx::new().with_memory_limit(p.memory.required_bytes),
            &spec,
        ));
    }
}

#[test]
fn worker_counts_preserve_the_complete_correction_report() {
    let spec = small("dense");
    let baseline = run(&Ctx::new(), &spec)
        .resource
        .unwrap()
        .active_space
        .unwrap()
        .correction;
    for threads in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let actual = pool
            .install(|| run(&Ctx::new(), &spec))
            .resource
            .unwrap()
            .active_space
            .unwrap()
            .correction;
        assert_eq!(
            serde_json::to_vec(&actual).unwrap(),
            serde_json::to_vec(&baseline).unwrap()
        );
    }
}

#[test]
fn all_active_zero_and_cancellation_never_fabricate_a_nonzero_uncertainty() {
    let mut spec = small("dense");
    spec.mol.geom = "H 0 0 0\nH 0 0 0.74".into();
    let ctx = Ctx::new();
    let result = run(&ctx, &spec);
    verify(&result);
    let c = result
        .resource
        .as_ref()
        .unwrap()
        .active_space
        .as_ref()
        .unwrap()
        .correction
        .as_ref()
        .unwrap();
    assert_eq!(c.correction_energy_ha.to_bits(), 0.0_f64.to_bits());
    assert_eq!(c.perturber_count, 0);
    assert!(c.minimum_gap_ha.is_none());
    assert_eq!(c.reference_energy_ha.to_bits(), c.total_energy_ha.to_bits());
    // A CASCI electronic reference is not the classical SCF total.
    assert!((c.total_energy_ha - result.energy.scf).abs() > 0.1);
    ctx.cancel_token().cancel();
    match execute(&ctx, &spec) {
        Err(error) => assert_eq!(error.code(), "CANCELLED"),
        Ok(result) => {
            assert_eq!(result.status, Status::Fail);
            assert_eq!(result.error.unwrap().code(), "CANCELLED");
            assert!(result.resource.is_none());
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn dynamic_selection_plan_covers_every_admitted_post_scf_partition() {
    let mut spec = small("direct");
    spec.task.active_space = Some(
        serde_json::from_value(json!({"selection":"entropy", "diagnostic":"nevpt2"})).unwrap(),
    );
    let planned = plan(&spec, u64::MAX).unwrap().memory.required_bytes;
    for n in 2..=6 {
        for core in 0..=2 {
            for active in (2 - core)..=(n - core) {
                let space = qemicore_corr::active::ActiveSpace {
                    core: (0..core).collect(),
                    active: (core..core + active).collect(),
                    electrons: 2 * (2 - core),
                };
                let sector = qemicore_corr::casci::Sector {
                    alpha: 2 - core,
                    beta: 2 - core,
                };
                // The diagnostic's admission: the general NEVPT2's workspace
                // and the rebuilt n^4 frame, rounded up to a mebibyte.
                let frame = (8 * (n.pow(4) + n * n) as u64 + 4096).div_ceil(1 << 20) * (1 << 20);
                // Priced at the plan's fixed worker count (256), so that the
                // plan is the same on any pool.
                if let Ok(native) = qemicore_corr::mrpt::nevpt2::workspace_bytes_for_workers(
                    n,
                    &space,
                    sector,
                    &qemicore_corr::mrpt::nevpt2::Settings::default(),
                    256,
                ) {
                    assert!(
                        planned >= native + frame + 64 * 6_u64.pow(4),
                        "n={n}, core={core}, active={active}"
                    );
                }
            }
        }
    }
}
