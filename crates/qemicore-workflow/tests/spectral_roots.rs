//! Native multi-root resource diagnostics, without external chemistry runtimes.
use qemicore_common::{
    ctx::{Ctx, Progress, ProgressSink},
    schema::{
        job::JobSpec,
        result::{CalcResult, Status},
        spectral::{SpectralInfo, SpectralStop},
    },
};
use qemicore_workflow::{
    execute,
    settings::canonical_spec,
    store::{
        CacheKey, ResultStore, SqliteStore, Verification, execute_cached, execute_cached_verified,
    },
};
use serde_json::json;
use std::sync::Arc;

fn job(fock: &str) -> JobSpec {
    JobSpec::from_json(&json!({"mol":{"geom":"H 0 0 0\nH 0 0 0.74"},"method":{"method":"RHF","basis":"STO-3G"},"engine":{"fock":fock,"cholesky_threshold":1e-12,"stability":{"mode":"off"}},"task":{"prop":"resource","spectral":{"roots":3,"max_subspace":4}}}).to_string()).unwrap()
}
fn data(result: &CalcResult) -> &SpectralInfo {
    assert_ne!(result.status, Status::Fail, "{:?}", result.error);
    result.resource.as_ref().unwrap().spectral.as_ref().unwrap()
}

#[test]
fn single_root_identity_and_numerics_are_unchanged_and_block_controls_are_distinct() {
    let mut spec = job("dense");
    spec.task.spectral.as_mut().unwrap().roots = None;
    let plain = canonical_spec(&spec).unwrap();
    let baseline = execute(&Ctx::new(), &spec).unwrap();
    spec.task.spectral.as_mut().unwrap().roots = Some(1);
    assert_eq!(plain, canonical_spec(&spec).unwrap());
    assert_eq!(CacheKey::of(&plain).unwrap(), CacheKey::of(&spec).unwrap());
    assert_eq!(data(&baseline), data(&execute(&Ctx::new(), &spec).unwrap()));
    assert!(data(&baseline).roots.is_none());
    assert_ne!(
        CacheKey::of(&spec).unwrap(),
        CacheKey::of(&job("dense")).unwrap()
    );
    for roots in [0, 65] {
        spec.task.spectral.as_mut().unwrap().roots = Some(roots);
        assert!(canonical_spec(&spec).is_err());
    }
    spec = job("dense");
    spec.task.spectral.as_mut().unwrap().roots = Some(5);
    assert!(qemicore_workflow::plan::plan_with_ctx(&Ctx::new(), &spec).is_err());
    spec = job("dense");
    spec.task.spectral.as_mut().unwrap().max_subspace = Some(3);
    assert!(qemicore_workflow::plan::plan_with_ctx(&Ctx::new(), &spec).is_err());
    spec.task.spectral.as_mut().unwrap().roots = Some(4);
    spec.task.spectral.as_mut().unwrap().max_subspace = Some(4);
    assert!(qemicore_workflow::plan::plan_with_ctx(&Ctx::new(), &spec).is_ok());
}

#[test]
fn full_and_active_dense_direct_fitted_paths_preserve_energies_costs_and_profiles() {
    for active in [false, true] {
        for fock in ["dense", "direct", "df"] {
            let mut value = serde_json::to_value(job(fock)).unwrap();
            value["task"]["sparsity"] = json!({});
            if active {
                value["mol"]["geom"] = json!("H 0 0 0\nH 0 0 0.8\nH 0 0 1.6\nH 0 0 2.4");
                value["task"]["active_space"] = json!({"electrons":2,"orbitals":2});
            }
            let spec = JobSpec::from_json(&value.to_string()).unwrap();
            let ctx = Ctx::new();
            let result = execute(&ctx, &spec).unwrap();
            let info = data(&result);
            let roots = info.roots.as_ref().unwrap();
            assert_eq!(roots.states.len(), 3);
            assert_eq!(info.stop, SpectralStop::ResidualConverged);
            assert!(roots.orthogonality_error < 1e-12);
            assert!(roots.states.iter().all(|r| r.residual_norm_ha <= 1e-9));
            assert_eq!(
                info.total_energy_ha.to_bits(),
                roots.states[0].total_energy_ha.to_bits()
            );
            for state in &roots.states {
                assert_eq!(
                    state.total_energy_ha.to_bits(),
                    (state.electronic_energy_ha
                        + (info.nuclear_repulsion_ha + info.core_energy_ha))
                        .to_bits()
                );
            }
            let mut plain = spec;
            plain.task.spectral = None;
            let baseline = execute(&ctx, &plain).unwrap();
            assert_eq!(result.energy, baseline.energy);
            assert_eq!(result.unc, baseline.unc);
            let mut resource = result.resource.clone().unwrap();
            resource.spectral = None;
            assert_eq!(Some(resource), baseline.resource);
            let report = qemicore_common::report::markdown::render(&result).unwrap();
            assert!(report.contains("Native spectral roots") && report.contains("| `0` | `"));
            let mut encoded = serde_json::to_value(&result).unwrap();
            encoded["resource"]["spectral"]["roots"]["future_note"] = json!(true);
            assert_eq!(
                data(&CalcResult::from_json(&encoded.to_string()).unwrap()),
                info
            );
            assert_eq!(ctx.memory().used(), 0);
        }
    }
}

#[test]
fn molecular_roots_match_an_independent_two_electron_pair_matrix() {
    use qemicore_ints::{Derivative, IntegralEngine, MdEngine, OneElectronOperator, Screening};
    use qemicore_tensor::{dense::Matrix, linalg::eigh};
    let spec = job("dense");
    let ctx = Ctx::new();
    let result = execute(&ctx, &spec).unwrap();
    let info = data(&result);
    let mol = qemicore_mol::io::parse(&spec.mol.geom, qemicore_mol::io::Format::Xyz, 0, 1).unwrap();
    let basis = qemicore_basis::BasisSet::build("STO-3G", &mol).unwrap();
    let engine = MdEngine::new();
    let scf = qemicore_scf::rhf::run(
        &ctx,
        &mol,
        &basis,
        &engine,
        qemicore_workflow::settings::resolve(&spec).unwrap().scf,
    )
    .unwrap();
    let t = engine
        .one_electron(
            &ctx,
            &mol,
            &basis,
            OneElectronOperator::Kinetic,
            Derivative::Value,
        )
        .unwrap();
    let v = engine
        .one_electron(
            &ctx,
            &mol,
            &basis,
            OneElectronOperator::NuclearAttraction,
            Derivative::Value,
        )
        .unwrap();
    let h =
        qemicore_corr::ao2mo::one_electron(&t.axpy(1., &v).unwrap(), &scf.coefficients).unwrap();
    let g = engine
        .eri_dense(&ctx, &basis, Screening::default(), Derivative::Value)
        .unwrap();
    let g = qemicore_corr::ao2mo::full(&ctx, &g, &scf.coefficients).unwrap();
    let mut matrix = Matrix::zeros(4, 4);
    for p in 0..2 {
        for q in 0..2 {
            for r in 0..2 {
                for s in 0..2 {
                    let mut value = g[((p * 2 + r) * 2 + q) * 2 + s];
                    if q == s {
                        value += h.get(p, r);
                    }
                    if p == r {
                        value += h.get(q, s);
                    }
                    matrix.set(p * 2 + q, r * 2 + s, value);
                }
            }
        }
    }
    let (expected, _) = eigh(&ctx, &matrix).unwrap();
    for (root, e) in info.roots.as_ref().unwrap().states.iter().zip(expected) {
        assert!((root.total_energy_ha - e - mol.nuclear_repulsion().unwrap()).abs() < 1e-9);
    }
}

#[test]
fn cache_refreshes_incomplete_blocks_and_audits_numerical_differences() {
    let spec = job("dense");
    let ctx = Ctx::new();
    let mut store = SqliteStore::in_memory().unwrap();
    let key = CacheKey::of(&spec).unwrap();
    let original = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
    assert!(
        execute_cached(&ctx, &spec, Some(&mut store))
            .unwrap()
            .run
            .cached
    );
    for variant in 0..3 {
        let mut changed = original.clone();
        let info = changed
            .resource
            .as_mut()
            .unwrap()
            .spectral
            .as_mut()
            .unwrap();
        if variant == 0 {
            info.roots = None;
        } else if variant == 1 {
            info.roots.as_mut().unwrap().states.pop();
        } else {
            info.roots.as_mut().unwrap().coordinate_completions = usize::MAX;
        }
        store.record(&key, &changed, None).unwrap();
        let fresh = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
        assert!(!fresh.run.cached);
        assert_eq!(data(&fresh), data(&original));
    }
    let mut changed = original.clone();
    changed
        .resource
        .as_mut()
        .unwrap()
        .spectral
        .as_mut()
        .unwrap()
        .roots
        .as_mut()
        .unwrap()
        .orthogonality_error += 1e-10;
    store.record(&key, &changed, None).unwrap();
    let checked =
        execute_cached_verified(&ctx, &spec, &mut store, Verification::default()).unwrap();
    assert_eq!(checked.status, Status::Fail);
    assert_eq!(checked.cache_audit.unwrap().differing_fields, ["/resource"]);
    assert_eq!(
        store.lookup(&key).unwrap().unwrap().resource,
        changed.resource
    );
}

#[test]
fn unconverged_roots_remain_reported_and_cache_hits_recheck_memory() {
    let mut spec = job("dense");
    spec.task.spectral.as_mut().unwrap().max_iterations = Some(1);
    let ctx = Ctx::new();
    let mut store = SqliteStore::in_memory().unwrap();
    let result = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
    let info = data(&result);
    assert_eq!(info.stop, SpectralStop::IterationLimit);
    assert_eq!(info.roots.as_ref().unwrap().states.len(), 3);
    assert!(
        result
            .warnings
            .iter()
            .any(|w| w.code == "SPECTRAL_RESIDUAL_NOT_REACHED")
    );
    assert!(
        execute_cached(&ctx, &spec, Some(&mut store))
            .unwrap()
            .run
            .cached
    );
    let plan = qemicore_workflow::plan::plan_with_ctx(&ctx, &spec).unwrap();
    let small = Ctx::new().with_memory_limit(plan.memory.required_bytes - 1);
    assert_eq!(
        execute_cached(&small, &spec, Some(&mut store))
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
}

#[test]
fn cancellation_during_block_iteration_returns_no_success_or_leaked_memory() {
    struct Cancel(Ctx);
    impl ProgressSink for Cancel {
        fn emit(&self, p: &Progress) {
            if p.stage.ends_with("/resource/spectral") && p.iteration.is_some() {
                self.0.cancel_token().cancel();
            }
        }
    }
    let base = Ctx::new();
    let live = base.clone().with_progress(Arc::new(Cancel(base.clone())));
    let result = execute(&live, &job("dense")).unwrap();
    assert_eq!(result.status, Status::Fail);
    assert_eq!(result.error.unwrap().code(), "CANCELLED");
    assert!(base.check_cancelled().is_err());
    assert_eq!(base.memory().used(), 0);
}
