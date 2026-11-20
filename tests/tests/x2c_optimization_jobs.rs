//! Standalone analytic X2C geometry searches and complete native replay.
#[path = "x2c_optimization_jobs/oracle.rs"]
mod oracle;
#[path = "x2c_optimization_jobs/safety.rs"]
mod safety;
#[path = "x2c_optimization_jobs/verification.rs"]
mod verification;
use qemicore_common::{
    ctx::Ctx,
    schema::{
        job::JobSpec,
        result::{CalcResult, Status},
    },
};
use qemicore_workflow::{execute, plan::plan_with_ctx, settings::canonical_spec};
use serde_json::json;

fn job(family: &str, finite: bool, direct: bool) -> JobSpec {
    let open = matches!(family, "X2C-UHF" | "X2C-ROHF" | "X2C-UKS");
    let mut v = json!({"mol":{"geom":"H 0 0 0\nH 0 0 0.9", "charge":i32::from(open), "mult":if open {2} else {1}},
        "method":{"method":family,"basis":"STO-3G"}, "task":{"prop":"optimize"},
        "engine":{"convergence":1e-10,"max_iterations":128,"fock":if direct {"direct"} else {"dense"},"opt":{"max_cycles":32}}});
    if finite {
        v["method"]["nuclei"] = json!({"model":"gaussian","rms_radii_bohr":[0.1,0.2]});
    }
    if family.ends_with("KS") {
        v["method"]["functional"] = json!("PBE0");
        v["engine"]["grid"] = json!({"radial":12,"angular_degree":9,"prune":false});
    }
    serde_json::from_value(v).unwrap()
}

fn run(spec: &JobSpec) -> CalcResult {
    let bytes = plan_with_ctx(&Ctx::new(), spec)
        .unwrap()
        .memory
        .required_bytes;
    let ctx = Ctx::new().with_memory_limit(bytes);
    let result = execute(&ctx, spec).unwrap();
    assert_eq!(result.status, Status::Warn, "{:?}", result.error);
    assert!(result.opt.as_ref().unwrap().converged);
    assert_eq!(ctx.memory().used(), 0);
    assert_eq!(result.run.memory_limit_bytes, bytes);
    result
}

#[test]
fn all_five_families_nuclear_models_and_fock_builds_replay_every_trial() {
    for family in ["X2C-RHF", "X2C-UHF", "X2C-ROHF", "X2C-RKS", "X2C-UKS"] {
        for finite in [false, true] {
            for direct in [false, true] {
                let s = job(family, finite, direct);
                let result = run(&s);
                oracle::check(&s, &result);
            }
        }
    }
}

#[test]
fn both_rohf_conventions_and_constrained_nonzero_forces_remain_explicit() {
    for family in ["X2C-RHF", "X2C-ROHF", "X2C-RKS"] {
        for convention in ["roothaan", "davidson"] {
            let mut v = serde_json::to_value(job(family, true, true)).unwrap();
            if family == "X2C-ROHF" {
                v["engine"]["rohf_convention"] = json!(convention);
            }
            v["engine"]["opt"]["constraints"] = json!([{"kind":"bond","atoms":[1,2],"value":1.2}]);
            let s: JobSpec = serde_json::from_value(v).unwrap();
            let r = run(&s);
            oracle::check(&s, &r);
            let x = r.x2c.as_ref().unwrap();
            let o = x.optimization.as_ref().unwrap();
            let g = &o.final_evaluation.geometry;
            let distance = ((g[0][0] - g[1][0]).powi(2)
                + (g[0][1] - g[1][1]).powi(2)
                + (g[0][2] - g[1][2]).powi(2))
            .sqrt();
            assert!((distance - 1.2 * qemicore_common::units::BOHR_PER_ANGSTROM).abs() < 1e-8);
            assert!(r.gradient.as_ref().unwrap().max_component > 1e-4);
            assert!(!o.minimum_verified);
            if family == "X2C-ROHF" {
                assert_eq!(x.rohf.as_ref().unwrap().diagonal_convention, convention);
            }
        }
    }
}

#[test]
fn implicit_bond_angle_and_dihedral_targets_freeze_the_requested_geometry() {
    let mut value = serde_json::to_value(job("X2C-RHF", false, true)).unwrap();
    value["mol"] = json!({"geom":"H 0 0 0\nH 0 0 0.8\nH 0.8 0 1.2\nH 0.9 0.7 1.8", "charge":2});
    value["engine"]["opt"]["constraints"] = json!([
        {"kind":"BOND","atoms":[1,2]},
        {"kind":"bond","atoms":[2,3]},
        {"kind":"bond","atoms":[3,4]},
        {"kind":"ANGLE","atoms":[1,2,3]},
        {"kind":"angle","atoms":[2,3,4]},
        {"kind":"DIHEDRAL","atoms":[1,2,3,4]}
    ]);
    let spec: JobSpec = serde_json::from_value(value).unwrap();
    let canonical = canonical_spec(&spec).unwrap();
    assert_eq!(canonical, canonical_spec(&canonical).unwrap());
    let result = run(&spec);
    oracle::check(&spec, &result);
    let o = result.x2c.as_ref().unwrap().optimization.as_ref().unwrap();
    assert!(
        o.controls
            .constraints
            .as_ref()
            .unwrap()
            .iter()
            .all(|c| c.value.is_some())
    );
    assert!(
        o.requested_geometry
            .iter()
            .flatten()
            .zip(o.final_evaluation.geometry.iter().flatten())
            .all(|(a, b)| (a - b).abs() < 1e-8)
    );
    assert!(result.gradient.as_ref().unwrap().max_component > 1e-4);
}

#[test]
fn exhausted_cycles_keep_complete_best_state_without_claiming_convergence_or_caching() {
    use qemicore_workflow::store::{self, SqliteStore};
    for family in ["X2C-RHF", "X2C-RKS"] {
        let mut s = job(family, false, false);
        s.engine.opt.as_mut().unwrap().max_cycles = Some(1);
        let ctx = Ctx::new();
        let mut db = SqliteStore::in_memory().unwrap();
        let r = store::execute_cached(&ctx, &s, Some(&mut db)).unwrap();
        assert_eq!(r.status, Status::Fail);
        assert!(matches!(
            r.error,
            Some(qemicore_common::QError::OptNoConvergence { .. })
        ));
        assert!(!r.opt.as_ref().unwrap().converged);
        assert!(
            r.x2c
                .as_ref()
                .unwrap()
                .optimization
                .as_ref()
                .unwrap()
                .residual_energy
                .is_none()
        );
        oracle::check(&s, &r);
        assert_eq!(db.len().unwrap(), 0);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn canonical_controls_aliases_identity_and_unsupported_combinations_are_strict() {
    let s = job("X2C-RHF", true, false);
    let c = canonical_spec(&s).unwrap();
    assert_eq!(c, canonical_spec(&c).unwrap());
    assert_eq!(
        c,
        canonical_spec(&JobSpec::from_toml(&c.to_toml().unwrap()).unwrap()).unwrap()
    );
    let mut alias = s.clone();
    alias.task.prop = "OPTIMIZE".into();
    alias.method.method = "x2c-rhf".into();
    assert_eq!(canonical_spec(&alias).unwrap(), c);
    let mut gradient = s.clone();
    gradient.task.prop = "gradient".into();
    gradient.engine.opt = None;
    assert_ne!(
        c.content_hash().unwrap(),
        canonical_spec(&gradient).unwrap().content_hash().unwrap()
    );
    for patch in [
        json!({"coordinates":"internal"}),
        json!({"follow":0}),
        json!({"recompute_hessian":1}),
        json!({"max_cycles":257}),
        json!({"max_cycles":0}),
        json!({"max_force":0.0}),
        json!({"bonds":[[0,1]]}),
        json!({"fragment_completion":true}),
    ] {
        let mut v = serde_json::to_value(&s).unwrap();
        v["engine"]["opt"] = patch;
        let parsed = serde_json::from_value::<JobSpec>(v);
        assert!(parsed.is_err() || canonical_spec(&parsed.unwrap()).is_err());
    }
    let mut bad = s.clone();
    bad.task.charges = Some("bader".into());
    assert!(canonical_spec(&bad).is_err());
    let mut bad = s.clone();
    bad.task.prop = "energy".into();
    assert!(canonical_spec(&bad).is_err());
    let caps = qemicore_workflow::capabilities::capabilities_document().unwrap();
    assert_eq!(caps["x2c"]["optimization"]["external_runtime"], false);
}
