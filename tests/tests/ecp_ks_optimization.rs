//! Native KS geometry searches preserve every trial and exact final replay.
use qemicore_common::{
    ctx::Ctx,
    schema::{
        job::JobSpec,
        result::{CalcResult, Status},
    },
};
use qemicore_workflow::{
    execute,
    plan::plan_with_ctx,
    settings::canonical_spec,
    store::{self, CacheKey, ResultStore, SqliteStore, Verification},
};
use serde_json::{Value, json};

#[path = "ecp_ks_optimization/guards.rs"]
mod guards;
#[path = "ecp_ks_optimization/reference.rs"]
mod reference;

fn job() -> JobSpec {
    serde_json::from_value(json!({"mol":{"geom":"Na 0 0 0\nH 1.85 0.1 -0.05"},
        "method":{"method":"ECP-RKS","basis":"LANL2DZ+6-31G","functional":"PBE0"},
        "task":{"prop":"optimize"},"engine":{"grid":{"preset":"coarse"},"opt":{"max_cycles":1}}}))
    .unwrap()
}
fn atom() -> JobSpec {
    let mut job = job();
    job.method.method = "ECP-UKS".into();
    job.mol.geom = "Na 0 0 0".into();
    job.mol.mult = 2;
    job
}
fn checked(r: &CalcResult) {
    assert!(r.diag.converged, "{:?}", r.error);
    let e = r.ecp.as_ref().unwrap();
    let j = e.optimization.as_ref().unwrap();
    let o = r.opt.as_ref().unwrap();
    assert_eq!(
        e.plan.identity.convention,
        "native-paired-valence-ks-optimization/1"
    );
    assert_eq!(
        j.convention,
        "paired-ecp-valence-ks-cartesian-optimization/1"
    );
    assert_eq!(
        e.gradient.as_ref().unwrap().convention,
        "native-paired-valence-ks-stationary-finest-mesh/1"
    );
    assert!(e.ks.is_some() && e.plan.ks.is_some());
    assert!(!j.minimum_verified && !e.physical_accuracy_certified && !e.stability_analyzed);
    assert!(o.verification.is_none() && e.dipole.is_none() && e.quadrupole.is_none());
    let last = j.cycles.last().map_or(0, |c| c.accepted);
    assert_eq!(last + 1, j.evaluations.len());
    assert_eq!(j.final_evaluation, j.evaluations[last]);
    assert_eq!(j.final_evaluation.geometry, o.geometry);
    assert_eq!(
        j.final_evaluation.energy.to_bits(),
        r.energy.total.to_bits()
    );
    assert_eq!(
        j.final_evaluation.gradient,
        r.gradient.as_ref().unwrap().components
    );
    assert_eq!(
        j.evaluations[0].energy.to_bits(),
        o.initial_energy.to_bits()
    );
    assert!(
        r.unc
            .omitted
            .iter()
            .any(|s| s.contains("grid/orientation") || s.contains("finite-grid orientation"))
    );
    assert!(
        r.unc
            .omitted
            .iter()
            .any(|s| s.contains("core-density corrections"))
    );
    let report = qemicore_common::report::markdown::render(r).unwrap();
    assert!(
        report.contains("Valence ECP-DFT")
            && report.contains("independent exact final-state replay")
    );
}

#[test]
fn molecular_restricted_open_and_empty_beta_trials_match_independent_native_gradients() {
    for (charge, mult, method, functional) in [
        (0, 1, "ECP-RKS", "PBE0"),
        (-1, 2, "ECP-UKS", "PBE"),
        (1, 2, "ECP-UKS", "PBE0"),
    ] {
        let mut job = job();
        job.mol.charge = charge;
        job.mol.mult = mult;
        job.method.method = method.into();
        job.method.functional = functional.into();
        let ctx = Ctx::new();
        let plan = plan_with_ctx(&ctx, &job).unwrap();
        let mut db = SqliteStore::in_memory().unwrap();
        let result = store::execute_cached(&ctx, &job, Some(&mut db)).unwrap();
        checked(&result);
        assert_eq!(result.status, Status::Fail);
        assert_eq!(result.error.as_ref().unwrap().code(), "OPT_NO_CONV");
        let e = result.ecp.as_ref().unwrap();
        let j = e.optimization.as_ref().unwrap();
        assert_eq!(result.opt.as_ref().unwrap().cycles, 1);
        assert_ne!(j.requested_geometry, j.final_evaluation.geometry);
        assert_ne!(e.plan.basis_hash, plan.ecp.unwrap().basis_hash);
        assert!(db.lookup(&CacheKey::of(&job).unwrap()).unwrap().is_none());
        // `checked` held the final evaluation to be the last row.
        for (i, row) in j.evaluations.iter().enumerate() {
            let last = i + 1 == j.evaluations.len();
            reference::matches(&job, row, last.then_some(&result));
        }
        let mut restart = job.clone();
        restart.mol.geom = reference::geometry(&job, &j.final_evaluation.geometry);
        let continued = execute(&ctx, &restart).unwrap();
        checked(&continued);
        assert!((continued.opt.unwrap().initial_energy - result.energy.total).abs() < 1e-10);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn custom_composition_shift_constraints_identity_and_workers_remain_fixed() {
    let mut request = job();
    request.method.functional.clear();
    request.method.xc = Some(
        serde_json::from_value(
            json!({"label":"same-label","exact":0.37,"terms":[[0.63,"pbe-x"],[0.81,"pbe-c"]]}),
        )
        .unwrap(),
    );
    request.engine.level_shift = Some(0.3);
    let mut value = serde_json::to_value(&request).unwrap();
    value["engine"]["opt"]["constraints"] = json!([{"kind":"BOND","atoms":[1,2],"value":1.9}]);
    request = serde_json::from_value(value).unwrap();
    let canonical = canonical_spec(&request).unwrap();
    assert_eq!(canonical_spec(&canonical).unwrap(), canonical);
    assert_eq!(canonical.engine.convergence, Some(1e-11));
    assert_eq!(canonical.engine.max_iterations, Some(256));
    let mut alias = request.clone();
    alias.task.prop = "OPTIMIZE".into();
    alias.method.method = "ecp-rks".into();
    assert_eq!(canonical_spec(&alias).unwrap(), canonical);
    let ctx = Ctx::new();
    let result = execute(&ctx, &request).unwrap();
    checked(&result);
    assert_eq!(result.status, Status::Warn);
    assert!(result.opt.as_ref().unwrap().converged);
    let e = result.ecp.as_ref().unwrap();
    let j = e.optimization.as_ref().unwrap();
    let g = &j.evaluations[0].geometry;
    let distance = (0..3)
        .map(|i| (g[0][i] - g[1][i]).powi(2))
        .sum::<f64>()
        .sqrt();
    assert!((distance - 1.9 * qemicore_common::units::BOHR_PER_ANGSTROM).abs() < 1e-9);
    reference::matches(&request, &j.final_evaluation, Some(&result));
    for workers in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap();
        let next = pool.install(|| execute(&ctx, &request).unwrap());
        assert_eq!(next.ecp, result.ecp);
        assert_eq!(next.opt, result.opt);
        assert_eq!(next.unc, result.unc);
    }
    let mut other = request.clone();
    other.method.xc.as_mut().unwrap().terms[1].0 = 0.62;
    assert_ne!(
        CacheKey::of(&other).unwrap(),
        CacheKey::of(&request).unwrap()
    );
    let different = execute(&ctx, &other).unwrap();
    checked(&different);
    assert_ne!(
        different.energy.total.to_bits(),
        result.energy.total.to_bits()
    );
    for prop in ["energy", "gradient", "dipole", "quadrupole"] {
        let mut prior = request.clone();
        prior.task.prop = prop.into();
        prior.engine.opt = None;
        assert_ne!(
            canonical_spec(&prior).unwrap().method.ecp,
            canonical.method.ecp
        );
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn unconstrained_molecular_search_converges_after_nonzero_native_steps() {
    let mut request = job();
    request.engine.opt.as_mut().unwrap().max_cycles = Some(32);
    let ctx = Ctx::new();
    let result = execute(&ctx, &request).unwrap();
    checked(&result);
    assert_eq!(result.status, Status::Warn, "{:?}", result.error);
    let opt = result.opt.as_ref().unwrap();
    assert!(opt.converged && opt.cycles > 0);
    let journal = result.ecp.as_ref().unwrap().optimization.as_ref().unwrap();
    assert_ne!(
        journal.requested_geometry,
        journal.final_evaluation.geometry
    );
    assert!(result.energy.total < opt.initial_energy);
    reference::matches(&request, &journal.final_evaluation, Some(&result));
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn complete_optimization_cache_replay_attests_trajectory_and_final_ks_diagnostics() {
    let ctx = Ctx::new();
    let request = atom();
    let key = CacheKey::of(&request).unwrap();
    let mut db = SqliteStore::in_memory().unwrap();
    let clean = store::execute_cached(&ctx, &request, Some(&mut db)).unwrap();
    checked(&clean);
    assert_eq!(clean.status, Status::Warn);
    assert!(
        store::execute_cached(&ctx, &request, Some(&mut db))
            .unwrap()
            .run
            .cached
    );
    let base = serde_json::to_value(&clean).unwrap();
    for (pointer, value) in [
        ("/ecp/optimization/convention", json!("wrong")),
        ("/ecp/optimization/evaluations/0/energy", json!(2.)),
        (
            "/ecp/optimization/evaluations/0/diagnostics_hash",
            json!("wrong"),
        ),
        ("/ecp/optimization/final_evaluation/gradient/0/0", json!(2.)),
        ("/ecp/optimization/final_evaluation/geometry/0/1", json!(2.)),
        ("/ecp/ks/xc_energy", json!(2.)),
        ("/ecp/plan/ks/functional_hash", json!("wrong")),
        ("/ecp/optimization", Value::Null),
        ("/opt/geometry/0/0", json!(2.)),
    ] {
        let mut altered = base.clone();
        *altered.pointer_mut(pointer).unwrap() = value;
        db.record(&key, &serde_json::from_value(altered).unwrap(), None)
            .unwrap();
        let fresh = store::execute_cached(&ctx, &request, Some(&mut db)).unwrap();
        checked(&fresh);
        assert!(!fresh.run.cached, "{pointer}");
        assert_eq!(fresh.ecp, clean.ecp);
    }
    let mut changed = clean.clone();
    changed.ecp.as_mut().unwrap().ks.as_mut().unwrap().xc_energy = 2.;
    db.record(&key, &changed, None).unwrap();
    let audit =
        store::execute_cached_verified(&ctx, &request, &mut db, Verification::default()).unwrap();
    assert_eq!(audit.status, Status::Fail);
    assert_eq!(db.lookup(&key).unwrap().unwrap().ecp, changed.ecp);
    assert_eq!(ctx.memory().used(), 0);
}
