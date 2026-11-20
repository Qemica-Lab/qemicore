//! Native spectral resource workflow: independent energies, identity and cache.
use qemicore_common::{
    ctx::Ctx,
    schema::{
        job::{JobSpec, SpectralSpec},
        result::{CalcResult, Status},
        spectral::{SpectralInfo, SpectralStop},
    },
};
use qemicore_tensor::{dense::Matrix, linalg::eigh};
use qemicore_workflow::{
    self as workflow,
    store::{CacheKey, ResultStore, SqliteStore},
};
use serde_json::json;

const H2: &str = "H 0 0 0\nH 0 0 0.74";
const H4: &str = "H 0 0 0\nH 0 0 0.8\nH 0 0 1.6\nH 0 0 2.4";

fn request(geom: &str, basis: &str, fock: &str) -> JobSpec {
    JobSpec::from_json(&json!({"mol":{"geom":geom},"method":{"method":"RHF","basis":basis},"engine":{"fock":fock,"cholesky_threshold":1e-12,"stability":{"mode":"off"}},"task":{"prop":"resource","spectral":{}}}).to_string()).unwrap()
}

fn run(spec: &JobSpec) -> CalcResult {
    let result = workflow::execute(&Ctx::new().with_memory_limit(256 * 1024 * 1024), spec).unwrap();
    assert_ne!(result.status, Status::Fail, "{:?}", result.error);
    assert!(result.diag.converged);
    result
}

fn diagnostic(result: &CalcResult) -> &SpectralInfo {
    result.resource.as_ref().unwrap().spectral.as_ref().unwrap()
}

// Independent alpha-first product-basis Hamiltonian for two active electrons.
// Full n^4 integrals and a dense pair matrix are deliberate test-only oracles.
fn pair_reference(spec: &JobSpec, core: usize, active: usize) -> f64 {
    use qemicore_basis::BasisSet;
    use qemicore_ints::{Derivative, IntegralEngine, MdEngine, OneElectronOperator, Screening};
    use qemicore_scf::rhf;
    let ctx = Ctx::new();
    let mol = qemicore_mol::io::parse(&spec.mol.geom, qemicore_mol::io::Format::Xyz, 0, 1).unwrap();
    let basis = BasisSet::build(&spec.method.basis, &mol).unwrap();
    let engine = MdEngine::new();
    let scf = rhf::run(
        &ctx,
        &mol,
        &basis,
        &engine,
        workflow::settings::resolve(spec).unwrap().scf,
    )
    .unwrap();
    let kinetic = engine
        .one_electron(
            &ctx,
            &mol,
            &basis,
            OneElectronOperator::Kinetic,
            Derivative::Value,
        )
        .unwrap();
    let attraction = engine
        .one_electron(
            &ctx,
            &mol,
            &basis,
            OneElectronOperator::NuclearAttraction,
            Derivative::Value,
        )
        .unwrap();
    let h = qemicore_corr::ao2mo::one_electron(
        &kinetic.axpy(1.0, &attraction).unwrap(),
        &scf.coefficients,
    )
    .unwrap();
    let eri = engine
        .eri_dense(&ctx, &basis, Screening::default(), Derivative::Value)
        .unwrap();
    let eri = qemicore_corr::ao2mo::full(&ctx, &eri, &scf.coefficients).unwrap();
    let n = h.rows();
    let g = |p, q, r, s| eri[((p * n + q) * n + r) * n + s];
    let mut constant = mol.nuclear_repulsion().unwrap();
    for i in 0..core {
        constant += 2.0 * h.get(i, i);
        for j in 0..core {
            constant += 2.0 * g(i, i, j, j) - g(i, j, j, i);
        }
    }
    let folded = |p, q| {
        h.get(p, q)
            + (0..core)
                .map(|i| 2.0 * g(p, q, i, i) - g(p, i, i, q))
                .sum::<f64>()
    };
    let m = active;
    let mut matrix = Matrix::zeros(m * m, m * m);
    for p in 0..m {
        for q in 0..m {
            for r in 0..m {
                for s in 0..m {
                    let mut value = g(p + core, r + core, q + core, s + core);
                    if q == s {
                        value += folded(p + core, r + core);
                    }
                    if p == r {
                        value += folded(q + core, s + core);
                    }
                    matrix.set(p * m + q, r * m + s, value);
                }
            }
        }
    }
    eigh(&ctx, &matrix).unwrap().0[0] + constant
}

#[test]
fn full_and_frozen_core_results_match_independent_pair_hamiltonians() {
    for (geom, core, active) in [(H2, 0, 2), (H4, 1, 2)] {
        let mut spec = request(geom, "STO-3G", "dense");
        if core > 0 {
            spec.task.active_space =
                Some(serde_json::from_value(json!({"electrons":2,"orbitals":active})).unwrap());
        }
        let result = run(&spec);
        let info = diagnostic(&result);
        assert_eq!(info.stop, SpectralStop::ResidualConverged);
        assert_eq!((info.alpha_electrons, info.beta_electrons), (1, 1));
        assert_eq!(info.determinants, active * active);
        assert!((info.total_energy_ha - pair_reference(&spec, core, active)).abs() < 2e-9);
        assert_eq!(
            info.total_energy_ha.to_bits(),
            (info.electronic_energy_ha + (info.nuclear_repulsion_ha + info.core_energy_ha))
                .to_bits()
        );
        assert_eq!(info.core_energy_ha == 0.0, core == 0);
        let mut plain = spec.clone();
        plain.task.spectral = None;
        let baseline = run(&plain);
        assert_eq!(result.energy, baseline.energy);
        assert_eq!(result.unc, baseline.unc);
        let mut resource = result.resource.clone().unwrap();
        resource.spectral = None;
        assert_eq!(Some(resource), baseline.resource);
        assert_ne!(result.run.id, baseline.run.id);
        let report = qemicore_common::report::markdown::render(&result).unwrap();
        assert!(report.contains("Native spectral-sector diagnostic"));
        assert!(report.contains("not a global ground-state"));
        assert!(report.contains("not the fixed-T-prime"));
    }
}

#[test]
fn direct_and_fitted_paths_use_actual_factors_and_preserve_classical_results() {
    let dense = run(&request(H2, "STO-3G", "dense"));
    for fock in ["direct", "df"] {
        let spec = request(H2, "STO-3G", fock);
        let result = run(&spec);
        let info = diagnostic(&result);
        assert_eq!(info.stop, SpectralStop::ResidualConverged);
        let tolerance = if fock == "direct" { 1e-9 } else { 2e-3 };
        assert!((info.total_energy_ha - diagnostic(&dense).total_energy_ha).abs() < tolerance);
        let mut plain = spec;
        plain.task.spectral = None;
        let baseline = run(&plain);
        assert_eq!(result.energy, baseline.energy);
        assert_eq!(
            result.resource.as_ref().unwrap().encodings,
            baseline.resource.unwrap().encodings
        );
    }
    let mut active = request(H4, "STO-3G", "direct");
    active.task.active_space =
        Some(serde_json::from_value(json!({"electrons":2,"orbitals":2})).unwrap());
    let got = run(&active);
    let mut dense = active;
    dense.engine.fock = Some("dense".into());
    assert!(
        (diagnostic(&got).total_energy_ha - diagnostic(&run(&dense)).total_energy_ha).abs() < 1e-9
    );
}

#[test]
fn native_molecular_sector_exceeds_the_dense_solver_orbital_limit() {
    let mut spec = request(H2, "6-31G**", "direct");
    spec.task.spectral = Some(SpectralSpec {
        roots: None,
        residual_tolerance_ha: Some(1e-7),
        max_subspace: Some(24),
        max_iterations: Some(200),
    });
    let result = run(&spec);
    let info = diagnostic(&result);
    assert!(info.orbitals > 6);
    assert_eq!(info.stop, SpectralStop::ResidualConverged);
    let mut reference = spec;
    reference.engine.fock = Some("dense".into());
    assert!((info.total_energy_ha - pair_reference(&reference, 0, info.orbitals)).abs() < 1e-8);
}

#[test]
fn defaults_identity_roundtrips_domains_and_preflight_are_shared() {
    let spec = request(H2, "STO-3G", "direct");
    let canonical = workflow::settings::canonical_spec(&spec).unwrap();
    let fields = canonical.task.spectral.unwrap();
    assert!(
        fields.residual_tolerance_ha.is_some()
            && fields.max_iterations.is_some()
            && fields.max_subspace.is_some()
    );
    assert_eq!(
        CacheKey::of(&spec).unwrap(),
        CacheKey::of(&canonical).unwrap()
    );
    assert_eq!(
        canonical,
        JobSpec::from_toml(&canonical.to_toml().unwrap()).unwrap()
    );
    let mut changed = canonical.clone();
    changed.task.spectral.as_mut().unwrap().max_iterations = Some(1);
    assert_ne!(
        CacheKey::of(&canonical).unwrap(),
        CacheKey::of(&changed).unwrap()
    );
    let plan = workflow::plan(&spec, u64::MAX).unwrap();
    assert_eq!(plan.run_id, run(&spec).run.id);
    assert!(matches!(
        plan.cost,
        qemicore_common::schema::plan::CostEstimate::NotYet { .. }
    ));
    let limited = Ctx::new().with_memory_limit(plan.memory.required_bytes - 1);
    let failure = workflow::execute(&limited, &spec).unwrap();
    assert_eq!(failure.error.as_ref().unwrap().code(), "MEM_EXCEEDED");
    assert_eq!(limited.memory().used(), 0);
    for patch in [
        json!({"task":{"prop":"energy"}}),
        json!({"engine":{"cholesky_threshold":null}}),
        json!({"mol":{"mult":3}}),
        json!({"task":{"target":"1 kcal/mol"}}),
        json!({"task":{"spectral":{"max_iterations":0}}}),
        json!({"task":{"spectral":{"max_subspace":1}}}),
        json!({"task":{"spectral":{"residual_tolerance_ha":0}}}),
    ] {
        let mut value = serde_json::to_value(&spec).unwrap();
        for (block, fields) in patch.as_object().unwrap() {
            for (key, value2) in fields.as_object().unwrap() {
                value[block][key] = value2.clone();
            }
        }
        let bad: JobSpec = serde_json::from_value(value).unwrap();
        assert!(workflow::settings::canonical_spec(&bad).is_err());
    }
    let mut bad = serde_json::to_value(spec).unwrap();
    bad["task"]["spectral"]["unknown"] = json!(true);
    assert!(serde_json::from_value::<JobSpec>(bad).is_err());
}

#[test]
fn nonconvergence_is_reported_and_cached_without_relabeling_scf_energy() {
    let mut spec = request(H2, "STO-3G", "direct");
    spec.task.spectral.as_mut().unwrap().max_iterations = Some(1);
    let ctx = Ctx::new();
    let mut store = SqliteStore::in_memory().unwrap();
    let result = workflow::store::execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
    assert_eq!(diagnostic(&result).stop, SpectralStop::IterationLimit);
    assert!(result.diag.converged);
    assert!(
        result
            .warnings
            .iter()
            .any(|w| w.code == "SPECTRAL_RESIDUAL_NOT_REACHED")
    );
    assert!(
        result
            .remediation
            .iter()
            .any(|r| r.trigger == "SPECTRAL_RESIDUAL_NOT_REACHED")
    );
    let cached = workflow::store::execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
    assert!(cached.run.cached);
    assert_eq!(cached.resource, result.resource);
    let mut stale = result.clone();
    stale
        .warnings
        .retain(|w| w.code != "SPECTRAL_RESIDUAL_NOT_REACHED");
    store
        .record(&CacheKey::of(&spec).unwrap(), &stale, None)
        .unwrap();
    let refreshed = workflow::store::execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
    assert!(!refreshed.run.cached);
    assert!(
        refreshed
            .warnings
            .iter()
            .any(|w| w.code == "SPECTRAL_RESIDUAL_NOT_REACHED")
    );
}

#[test]
fn cancellation_during_spectral_iteration_releases_memory_and_never_caches_success() {
    use qemicore_common::ctx::{Progress, ProgressSink};
    use std::sync::Arc;
    struct CancelSpectral(Ctx);
    impl ProgressSink for CancelSpectral {
        fn emit(&self, progress: &Progress) {
            if progress.stage.contains("resource/spectral") && progress.iteration.is_some() {
                self.0.cancel_token().cancel();
            }
        }
    }
    let base = Ctx::new().with_memory_limit(256 * 1024 * 1024);
    let ctx = base.clone().with_progress(Arc::new(CancelSpectral(base)));
    let spec = request(H2, "STO-3G", "direct");
    let mut store = SqliteStore::in_memory().unwrap();
    let failure = workflow::store::execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
    assert_eq!(failure.error.as_ref().unwrap().code(), "CANCELLED");
    assert!(failure.resource.is_none());
    assert_eq!(ctx.memory().used(), 0);
    let fresh = workflow::store::execute_cached(&Ctx::new(), &spec, Some(&mut store)).unwrap();
    assert!(!fresh.run.cached);
    assert_eq!(diagnostic(&fresh).stop, SpectralStop::ResidualConverged);
}

#[test]
fn cache_rejects_missing_inconsistent_or_wrong_sector_diagnostics() {
    let spec = request(H2, "STO-3G", "dense");
    let ctx = Ctx::new();
    let mut store = SqliteStore::in_memory().unwrap();
    let key = CacheKey::of(&spec).unwrap();
    let first = workflow::store::execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
    assert!(!first.run.cached);
    assert!(
        workflow::store::execute_cached(&ctx, &spec, Some(&mut store))
            .unwrap()
            .run
            .cached
    );
    for mutation in 0..7 {
        let mut stale = first.clone();
        let resource = stale.resource.as_mut().unwrap();
        if mutation == 0 {
            resource.spectral = None;
        } else {
            let info = resource.spectral.as_mut().unwrap();
            match mutation {
                1 => info.method = "obsolete".into(),
                2 => info.total_energy_ha += 1.0,
                3 => info.determinants += 1,
                4 => {
                    info.alpha_electrons = 0;
                    info.beta_electrons = 0;
                    info.determinants = 1;
                }
                5 => info.factor_threshold *= 2.0,
                _ => info.settings.max_iterations = Some(1),
            }
        }
        store.record(&key, &stale, None).unwrap();
        let refreshed = workflow::store::execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
        assert!(!refreshed.run.cached, "mutation {mutation}");
        assert_eq!(refreshed.resource, first.resource);
    }
    let small = Ctx::new().with_memory_limit(1);
    assert_eq!(
        workflow::store::execute_cached(&small, &spec, Some(&mut store))
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    // Older documents are readable, even though they are not current answers.
    let mut old = serde_json::to_value(first).unwrap();
    old["resource"].as_object_mut().unwrap().remove("spectral");
    assert!(
        serde_json::from_value::<CalcResult>(old)
            .unwrap()
            .resource
            .unwrap()
            .spectral
            .is_none()
    );
}

#[test]
fn fresh_workflow_diagnostics_are_bitwise_thread_reproducible() {
    let spec = request(H2, "STO-3G", "direct");
    let mut previous = None;
    for threads in [1, 2, 8] {
        let value = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let result = run(&spec);
                serde_json::to_value(diagnostic(&result)).unwrap()
            });
        if let Some(old) = previous {
            assert_eq!(value, old);
        }
        previous = Some(value);
    }
}

#[test]
fn unrelated_periodic_and_relativistic_jobs_refuse_spectral_controls() {
    let documents = [
        json!({"mol":{"geom":H2},"method":{"method":"X2C-RHF","basis":"STO-3G"}}),
        json!({
            "mol": {"geom":"salt\n1\n2 0 0\n0 2 0\n0 0 2\nNa Cl\n1 1\nDirect\n0 0 0\n.5 .5 .5\n", "format":"poscar"},
            "method": {"method":"EWALD", "basis":"none"},
            "cell": {
                "periodic":[true,true,true], "charges_e":[1.,-1.],
                "ewald": {"screening_length_bohr":1.,"real_cutoff_bohr":6.,"reciprocal_cutoff_hartree":12.,"charge_policy":"require_neutral","max_real_trials":1_000_000,"max_reciprocal_trials":1_000_000}
            }
        }),
    ];
    for value in documents {
        let mut spec: JobSpec = serde_json::from_value(value).unwrap();
        assert!(workflow::settings::canonical_spec(&spec).is_ok());
        spec.task.spectral = Some(SpectralSpec::default());
        assert!(workflow::settings::canonical_spec(&spec).is_err());
        assert!(workflow::plan(&spec, u64::MAX).is_err());
    }
}
