//! Native ordered-coefficient profiles, distinct from pruning or circuit costs.
use qemicore_common::{
    ctx::{Ctx, Detail, Progress, ProgressSink},
    schema::{
        job::{JobSpec, SparsitySpec},
        result::{CalcResult, Status},
        sparsity::SparsityInfo,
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
    JobSpec::from_json(&json!({"mol":{"geom":"H 0 0 0\nH 0 0 0.74"},"method":{"method":"RHF","basis":"STO-3G"},"engine":{"fock":fock,"cholesky_threshold":1e-12,"stability":{"mode":"off"}},"task":{"prop":"resource","sparsity":{"thresholds_ha":[0.,1e-8,0.1,10.]}}}).to_string()).unwrap()
}
fn data(result: &CalcResult) -> &SparsityInfo {
    assert_ne!(result.status, Status::Fail, "{:?}", result.error);
    result.resource.as_ref().unwrap().sparsity.as_ref().unwrap()
}

#[test]
fn default_jobs_remain_sparse_and_profile_controls_are_canonical_identity() {
    let spec = job("dense");
    let first = canonical_spec(&spec).unwrap();
    let mut reordered = spec.clone();
    reordered.task.sparsity.as_mut().unwrap().thresholds_ha = Some(vec![10., 0.1, 1e-8, -0.]);
    assert_eq!(first, canonical_spec(&reordered).unwrap());
    assert_eq!(
        CacheKey::of(&spec).unwrap(),
        CacheKey::of(&reordered).unwrap()
    );
    let mut plain = spec.clone();
    plain.task.sparsity = None;
    assert!(
        serde_json::to_value(&plain).unwrap()["task"]
            .get("sparsity")
            .is_none()
    );
    assert_ne!(CacheKey::of(&plain).unwrap(), CacheKey::of(&spec).unwrap());
    reordered.task.sparsity.as_mut().unwrap().max_entries = Some(200);
    assert_ne!(
        CacheKey::of(&reordered).unwrap(),
        CacheKey::of(&spec).unwrap()
    );
    for thresholds in [vec![], vec![0., -0.], vec![-1.], vec![f64::NAN]] {
        let mut bad = spec.clone();
        bad.task.sparsity.as_mut().unwrap().thresholds_ha = Some(thresholds);
        assert!(canonical_spec(&bad).is_err());
    }
    let mut defaults = spec.clone();
    defaults.task.sparsity = Some(SparsitySpec::default());
    let materialized = canonical_spec(&defaults).unwrap();
    assert_eq!(
        CacheKey::of(&defaults).unwrap(),
        CacheKey::of(&materialized).unwrap()
    );
    for field in ["target", "budget"] {
        let mut document = serde_json::to_value(&spec).unwrap();
        document["task"][field] = json!("1 kcal/mol");
        assert!(canonical_spec(&JobSpec::from_json(&document.to_string()).unwrap()).is_err());
    }
    let mut zero = spec.clone();
    zero.task.sparsity.as_mut().unwrap().max_entries = Some(0);
    assert!(canonical_spec(&zero).is_err());
    let mut bad = spec;
    bad.task.prop = "energy".into();
    assert!(canonical_spec(&bad).is_err());
}

#[test]
fn full_dense_direct_and_fitted_profiles_leave_every_existing_cost_unchanged() {
    for fock in ["dense", "direct", "df"] {
        let ctx = Ctx::new();
        let spec = job(fock);
        let result = execute(&ctx, &spec).unwrap();
        let s = data(&result);
        assert_eq!(s.one_body.entries, 4);
        assert_eq!(s.two_body.entries, 16);
        assert_eq!(
            s.source,
            if fock == "dense" {
                "dense-mo"
            } else {
                "factor-reconstructed-mo"
            }
        );
        assert_eq!(s.one_body.cuts.last().unwrap().kept, 0);
        assert_eq!(s.two_body.cuts.last().unwrap().kept, 0);
        let mut plain = spec;
        plain.task.sparsity = None;
        let baseline = execute(&ctx, &plain).unwrap();
        assert_eq!(result.energy, baseline.energy);
        assert_eq!(result.unc, baseline.unc);
        let mut resource = result.resource.clone().unwrap();
        resource.sparsity = None;
        assert_eq!(Some(resource), baseline.resource);
        let round = CalcResult::from_json(&result.to_json().unwrap()).unwrap();
        assert_eq!(data(&round), s);
        let report = qemicore_common::report::markdown::render(&result).unwrap();
        assert!(
            report.contains("Native Hamiltonian sparsity")
                && report.contains("No coefficient is pruned")
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn dense_molecular_profiles_match_independent_integral_counts() {
    use qemicore_ints::{Derivative, IntegralEngine, MdEngine, OneElectronOperator, Screening};
    let ctx = Ctx::new();
    let spec = job("dense");
    let result = execute(&ctx, &spec).unwrap();
    let s = data(&result);
    let mol = qemicore_mol::io::parse(
        &spec.mol.geom,
        qemicore_mol::io::Format::classify(&spec.mol.geom).unwrap(),
        spec.mol.charge,
        spec.mol.mult,
    )
    .unwrap();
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
    for (channel, values) in [(&s.one_body, h.as_slice()), (&s.two_body, g.as_slice())] {
        for cut in &channel.cuts {
            let kept = values
                .iter()
                .filter(|v| **v != 0. && v.abs() >= cut.threshold_ha)
                .count() as u64;
            assert_eq!(cut.kept, kept);
            let mut lost = 0.;
            for v in values {
                if v.abs() < cut.threshold_ha {
                    lost += v.abs();
                }
            }
            assert!((cut.discarded_l1_ha - lost).abs() < 1e-12);
        }
    }
}

#[test]
fn active_space_profiles_use_selected_dimensions_and_folded_one_body() {
    for fock in ["dense", "direct", "df"] {
        let mut value = serde_json::to_value(job(fock)).unwrap();
        value["mol"]["geom"] = json!("H 0 0 0\nH 0 0 0.8\nH 0 0 1.6\nH 0 0 2.4");
        value["task"]["active_space"] = json!({"electrons":2,"orbitals":2});
        let spec = JobSpec::from_json(&value.to_string()).unwrap();
        let result = execute(&Ctx::new(), &spec).unwrap();
        let s = data(&result);
        assert_eq!(s.orbitals, 2);
        assert_eq!(s.one_body.entries, 4);
        assert_eq!(s.two_body.entries, 16);
        let resource = result.resource.as_ref().unwrap();
        assert!(resource.active_space.as_ref().unwrap().core_energy.abs() > 0.);
        assert_eq!(
            (2. * s.one_body.l1_ha).to_bits(),
            resource.lambda_one_body.to_bits()
        );
        let mut baseline = spec;
        baseline.task.sparsity = None;
        let baseline = execute(&Ctx::new(), &baseline).unwrap();
        let mut same = result.resource.clone().unwrap();
        same.sparsity = None;
        assert_eq!(Some(same), baseline.resource);
    }
}

#[test]
fn stale_profiles_refresh_and_numerical_cache_audit_preserves_tampered_evidence() {
    let ctx = Ctx::new();
    let spec = job("dense");
    let key = CacheKey::of(&spec).unwrap();
    let mut store = SqliteStore::in_memory().unwrap();
    let original = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
    assert!(
        execute_cached(&ctx, &spec, Some(&mut store))
            .unwrap()
            .run
            .cached
    );
    for variant in 0..3 {
        let mut corrupt = original.clone();
        let resource = corrupt.resource.as_mut().unwrap();
        if variant == 0 {
            resource.sparsity = None;
        } else {
            let s = resource.sparsity.as_mut().unwrap();
            if variant == 1 {
                s.method = "old".into();
            } else {
                s.two_body.entries += 1;
            }
        }
        store.record(&key, &corrupt, None).unwrap();
        let fresh = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
        assert!(!fresh.run.cached);
        assert_eq!(data(&fresh), data(&original));
    }
    let mut corrupt = original.clone();
    corrupt
        .resource
        .as_mut()
        .unwrap()
        .sparsity
        .as_mut()
        .unwrap()
        .one_body
        .maximum_ha += 0.01;
    store.record(&key, &corrupt, None).unwrap();
    let checked =
        execute_cached_verified(&ctx, &spec, &mut store, Verification::default()).unwrap();
    assert_eq!(checked.status, Status::Fail);
    assert_eq!(checked.cache_audit.unwrap().differing_fields, ["/resource"]);
    assert_eq!(
        store.lookup(&key).unwrap().unwrap().resource,
        corrupt.resource
    );
}

struct Cancel(Ctx);

#[test]
fn unsupported_domains_refuse_profiles_without_changing_legacy_support() {
    let mut spec = job("dense");
    spec.mol.mult = 2;
    assert!(canonical_spec(&spec).is_err());
    spec = job("dense");
    spec.method.method = "X2C-RHF".into();
    spec.engine = qemicore_common::schema::job::EngineSpec::default();
    spec.task.prop = "energy".into();
    assert!(canonical_spec(&spec).is_err());
    spec.task.sparsity = None;
    assert!(canonical_spec(&spec).is_ok());
    let document = json!({
        "mol": {"geom": "salt\n1\n2 0 0\n0 2 0\n0 0 2\nNa Cl\n1 1\nDirect\n0 0 0\n.5 .5 .5\n", "format": "poscar"},
        "method": {"method": "EWALD", "basis": "none"},
        "cell": {
            "periodic": [true, true, true], "charges_e": [1.0, -1.0],
            "ewald": {
                "screening_length_bohr": 1.0, "real_cutoff_bohr": 6.0,
                "reciprocal_cutoff_hartree": 12.0, "charge_policy": "require_neutral",
                "max_real_trials": 1_000_000, "max_reciprocal_trials": 1_000_000
            }
        },
        "task": {"sparsity": {}}
    });
    let mut spec = JobSpec::from_json(&document.to_string()).unwrap();
    assert!(canonical_spec(&spec).is_err());
    spec.task.sparsity = None;
    assert!(canonical_spec(&spec).is_ok());
}

impl ProgressSink for Cancel {
    fn emit(&self, p: &Progress) {
        if p.stage.ends_with("/resource/sparsity") && matches!(p.detail, Detail::Enter) {
            self.0.cancel_token().cancel();
        }
    }
}
#[test]
fn planning_work_ceiling_memory_and_live_cancellation_are_enforced_on_hits_too() {
    let spec = job("dense");
    let ctx = Ctx::new();
    let live = ctx.clone().with_progress(Arc::new(Cancel(ctx.clone())));
    let failed = execute(&live, &spec).unwrap();
    assert_eq!(failed.status, Status::Fail);
    assert_eq!(failed.error.unwrap().code(), "CANCELLED");
    assert!(ctx.check_cancelled().is_err());
    assert_eq!(ctx.memory().used(), 0);
    let mut small = spec.clone();
    small.task.sparsity = Some(SparsitySpec {
        thresholds_ha: Some(vec![0.]),
        max_entries: Some(19),
    });
    assert!(qemicore_workflow::plan::plan_with_ctx(&Ctx::new(), &small).is_err());
    let mut store = SqliteStore::in_memory().unwrap();
    execute_cached(&Ctx::new(), &spec, Some(&mut store)).unwrap();
    let plan = qemicore_workflow::plan::plan_with_ctx(&Ctx::new(), &spec).unwrap();
    let small = Ctx::new().with_memory_limit(plan.memory.required_bytes - 1);
    assert_eq!(
        execute_cached(&small, &spec, Some(&mut store))
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
}
