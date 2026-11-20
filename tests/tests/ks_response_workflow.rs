//! Native analytic DFT jobs: independent fields, admission, identity and cache.
use qemicore_common::{
    QError,
    ctx::Ctx,
    schema::{
        job::JobSpec,
        result::{CalcResult, Status},
    },
};
use qemicore_workflow::store::{CacheKey, ResultStore, SqliteStore, execute_cached};
use serde_json::json;

fn job(open: bool, functional: &str, fock: &str) -> JobSpec {
    let scale = qemicore_common::units::BOHR_PER_ANGSTROM;
    let geom = if open {
        format!(
            "Li 0 0 0\nH {} {} {}",
            1.2 / scale,
            0.3 / scale,
            2.7 / scale
        )
    } else {
        format!(
            "H {} {} {}\nH {} {} {}",
            -0.3 / scale,
            -0.2 / scale,
            -0.6 / scale,
            0.3 / scale,
            0.2 / scale,
            0.6 / scale
        )
    };
    JobSpec::from_json(&json!({"mol":{"geom":geom,"charge":i32::from(open),"mult":if open {2} else {1}},
        "method":{"method":if open {"UHF"} else {"RHF"},"basis":"6-31G","functional":functional},
        "task":{"prop":"polarizability"},"engine":{"response":"analytic","fock":fock,"grid":{"radial":35,"angular_degree":17,"prune":true},"convergence":1e-11,"max_iterations":200,"stability":{"mode":"off"}}}).to_string()).unwrap()
}

fn run(ctx: &Ctx, spec: &JobSpec) -> CalcResult {
    let result = qemicore_workflow::execute(ctx, spec).unwrap();
    assert_ne!(result.status, Status::Fail, "{:?}", result.warnings);
    assert_eq!(ctx.memory().used(), 0);
    result
}

#[test]
fn native_ks_jobs_match_fields_and_preserve_representations() {
    for open in [false, true] {
        for (functional, fock) in [
            ("SVWN", "dense"),
            ("PBE", "dense"),
            ("PBE0", "dense"),
            ("B3LYP", "dense"),
            ("PBE0", "direct"),
            ("PBE0", "df"),
        ] {
            let spec = job(open, functional, fock);
            let result = run(&Ctx::new(), &spec);
            let a = result.polarizability.as_ref().unwrap();
            let ks = a.kohn_sham.as_ref().unwrap();
            assert_eq!(ks.reference, if open { "UKS" } else { "RKS" });
            assert_eq!(ks.algorithm, "native-cpks-gmres-fixed-screen-v2");
            assert!(ks.relative_residual <= ks.tolerance && ks.relative_residual.is_finite());
            assert_eq!(ks.tolerance.to_bits(), 1e-9_f64.to_bits());
            assert_eq!(a.field_au.to_bits(), 0.0_f64.to_bits());
            assert_eq!(a.iterations.as_ref().unwrap().len(), 3);
            let plan = qemicore_workflow::plan(&spec, u64::MAX).unwrap();
            assert_eq!(plan.memory.fock, fock);
            assert_eq!(plan.run_id, result.run.id);
            for h in [1e-5, 5e-6] {
                let mut field = spec.clone();
                field.engine.response = Some("finite-field".into());
                field.engine.field = Some(h);
                let finite = run(&Ctx::new(), &field).polarizability.unwrap();
                assert!(finite.kohn_sham.is_none());
                for (i, row) in a.au.iter().enumerate() {
                    for (j, &value) in row.iter().enumerate() {
                        assert_eq!(
                            value.to_bits(),
                            (0.5 * (ks.raw_au[i][j] + ks.raw_au[j][i])).to_bits()
                        );
                        let numeric = finite.au[i][j];
                        assert!(
                            (value - numeric).abs() <= 3e-5 + 1e-6 * value.abs().max(numeric.abs()),
                            "{functional}/{fock}, open={open}, h={h}, ({i},{j}): {value} vs {numeric}"
                        );
                    }
                }
            }
            let restored = CalcResult::from_json(&result.to_json().unwrap()).unwrap();
            assert_eq!(restored.polarizability, result.polarizability);
            let report = qemicore_common::report::markdown::render(&result).unwrap();
            assert!(
                report.contains("raw unsymmetrized")
                    && report.contains("true relative orbital-equation residual")
            );
            assert!(!report.contains("which is the solver's own residue"));
        }
    }
}

#[test]
fn analytic_ks_memory_identity_mixtures_and_thread_bytes() {
    let spec = job(false, "PBE0", "direct");
    let plan = qemicore_workflow::plan(&spec, u64::MAX).unwrap();
    assert!(
        plan.memory.required_bytes
            > qemicore_scf::cpks::workspace_bytes(plan.basis.functions, 3).unwrap()
    );
    let low = plan.memory.required_bytes - 1;
    assert!(!qemicore_workflow::plan(&spec, low).unwrap().memory.fits);
    let ctx = Ctx::new().with_memory_limit(low);
    // Once a run identity exists, execution returns a typed failure document.
    let refused = qemicore_workflow::execute(&ctx, &spec).unwrap();
    assert_eq!(refused.status, Status::Fail);
    assert_eq!(refused.error.as_ref().unwrap().code(), "MEM_EXCEEDED");
    assert_eq!(refused.run.id, plan.run_id);
    assert!(refused.polarizability.is_none());
    assert_eq!(ctx.memory().used(), 0);
    let exact = Ctx::new().with_memory_limit(plan.memory.required_bytes);
    let result = run(&exact, &spec);
    assert!(
        qemicore_workflow::settings::resolve(&spec)
            .unwrap()
            .field
            .is_none()
    );
    let mut fine = spec.clone();
    fine.engine.grid = Some(
        serde_json::from_value(json!({"radial":90,"angular_degree":41,"prune":true})).unwrap(),
    );
    assert!(
        qemicore_workflow::plan(&fine, u64::MAX)
            .unwrap()
            .memory
            .required_bytes
            > plan.memory.required_bytes
    );
    assert_ne!(CacheKey::of(&fine).unwrap(), CacheKey::of(&spec).unwrap());
    let mut field = spec.clone();
    field.engine.response = None;
    assert_ne!(CacheKey::of(&field).unwrap(), CacheKey::of(&spec).unwrap());
    let mut mixed = serde_json::to_value(&spec).unwrap();
    mixed["method"]["functional"] = json!("");
    mixed["method"]["xc"] =
        json!({"label":"native-PBE0-mixture","exact":0.25,"terms":[[0.75,"pbe-x"],[1.0,"pbe-c"]]});
    let mixed = JobSpec::from_json(&mixed.to_string()).unwrap();
    for threads in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let next = pool.install(|| run(&Ctx::new(), &spec));
        assert_eq!(
            serde_json::to_vec(&result.polarizability).unwrap(),
            serde_json::to_vec(&next.polarizability).unwrap()
        );
        let mixture = pool
            .install(|| run(&Ctx::new(), &mixed))
            .polarizability
            .unwrap();
        for (a, b) in result
            .polarizability
            .as_ref()
            .unwrap()
            .au
            .iter()
            .flatten()
            .zip(mixture.au.iter().flatten())
        {
            assert!((a - b).abs() < 1e-10);
        }
    }
    let capability = qemicore_workflow::capabilities::capabilities_document().unwrap();
    assert_eq!(capability["analytic_polarizability"]["xc_kernel"], true);
    assert_eq!(
        capability["analytic_polarizability"]["global_stability_certified"],
        false
    );
}

#[test]
fn ks_cache_requires_current_raw_response_and_obeys_resource_guards() {
    let spec = job(false, "PBE0", "dense");
    let mut store = SqliteStore::in_memory().unwrap();
    let result = execute_cached(&Ctx::new(), &spec, Some(&mut store)).unwrap();
    assert_ne!(result.status, Status::Fail);
    let hit = execute_cached(&Ctx::new(), &spec, Some(&mut store)).unwrap();
    assert!(hit.run.cached);
    assert_eq!(result.polarizability, hit.polarizability);
    let key = CacheKey::of(&spec).unwrap();
    for mode in 0..3 {
        let mut stale = result.clone();
        let block = stale.polarizability.as_mut().unwrap();
        match mode {
            0 => block.kohn_sham = None,
            1 => block.kohn_sham.as_mut().unwrap().algorithm = "native-cpks-gmres-v1".into(),
            _ => block.kohn_sham.as_mut().unwrap().raw_au[0][0] += 1.0,
        }
        store.record(&key, &stale, None).unwrap();
        let fresh = execute_cached(&Ctx::new(), &spec, Some(&mut store)).unwrap();
        assert!(!fresh.run.cached);
        assert_eq!(fresh.polarizability, result.polarizability);
    }
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert!(matches!(
        execute_cached(&cancelled, &spec, Some(&mut store)),
        Err(QError::Cancelled { .. })
    ));
    let bytes = qemicore_workflow::plan(&spec, u64::MAX)
        .unwrap()
        .memory
        .required_bytes;
    let low = Ctx::new().with_memory_limit(bytes - 1);
    assert!(matches!(
        execute_cached(&low, &spec, Some(&mut store)),
        Err(QError::MemoryExceeded { .. })
    ));
    assert_eq!(low.memory().used(), 0);
}

#[test]
fn enabling_ks_does_not_enable_unsupported_response_jobs() {
    let spec = job(false, "PBE0", "dense");
    for method in ["ROHF", "MP2", "X2C-RKS"] {
        let mut invalid = spec.clone();
        invalid.method.method = method.into();
        assert!(qemicore_workflow::settings::resolve(&invalid).is_err());
    }
    let mut invalid = spec.clone();
    invalid.engine.field = Some(1e-5);
    assert!(qemicore_workflow::settings::resolve(&invalid).is_err());
    invalid = spec.clone();
    invalid.task.prop = "hyperpolarizability".into();
    assert!(qemicore_workflow::settings::resolve(&invalid).is_err());
    invalid = spec.clone();
    invalid.task.prop = "frequencies".into();
    invalid.engine.response = None;
    invalid.engine.raman_step = Some(0.005);
    invalid.method.method = "ROHF".into();
    assert!(qemicore_workflow::settings::resolve(&invalid).is_err());
    invalid = spec.clone();
    invalid.task.target = Some("1 kcal/mol".into());
    assert!(qemicore_workflow::settings::resolve(&invalid).is_err());
    invalid = spec;
    invalid.method.functional = "unavailable".into();
    assert!(qemicore_workflow::plan(&invalid, u64::MAX).is_err());
}
