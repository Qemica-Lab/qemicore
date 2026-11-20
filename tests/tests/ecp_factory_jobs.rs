//! Additional physical models on actual paired workloads, never new energy terms.
#[path = "ecp_factory_jobs/replay.rs"]
mod replay;
#[path = "ecp_factory_jobs/safety.rs"]
mod safety;
use qemicore_common::{
    ctx::Ctx,
    schema::{
        job::JobSpec,
        result::{CalcResult, Status},
    },
};
use qemicore_workflow::{execute, plan::plan_with_ctx, settings::canonical_spec};
use serde_json::json;

fn job(family: &str, enclosed: bool) -> JobSpec {
    let open = matches!(family, "ECP-UHF" | "ECP-ROHF" | "ECP-UKS");
    let mut v = if enclosed {
        serde_json::from_str(include_str!(
            "../../doc/examples/ecp-na-enclosed-joint-allocation.json"
        ))
        .unwrap()
    } else {
        json!({"mol":{"geom":"Na 0 0 0","charge":if open {0} else {-1},"mult":if open {2} else {1}},
            "method":{"method":family,"basis":"LANL2DZ"},"task":{"prop":"resource"}})
    };
    v["method"]["method"] = json!(family);
    if family.ends_with("KS") {
        v["method"]["functional"] = json!("PBE0");
        v["engine"]["grid"] = json!({"radial":12,"angular_degree":9,"prune":false});
    }
    serde_json::from_value(v).unwrap()
}
fn request(mut s: JobSpec, mask: u8, objective: &str) -> JobSpec {
    let mut e = serde_json::to_value(s.task.encoding.unwrap_or_default()).unwrap();
    let model = json!({"error_rate":0.0,"injection_error":0.0});
    if mask & 1 != 0 {
        e["parallel_factory"] = json!({"factories":2,"error_rate":0.0,"injection_error":0.0});
    }
    if mask & 2 != 0 {
        e["factory_optimization"] = json!({"factories":[1,4],"levels":[1,2],"distances":[3,7],"objective":objective,"model":model});
    }
    if mask & 4 != 0 {
        e["heterogeneous_optimization"] = json!({"factories":[1,3],"levels":[1,2],"distances":[3,5],"data_distances":[3,7],"objective":objective,"model":model});
    }
    s.task.encoding = Some(serde_json::from_value(e).unwrap());
    s
}
fn run(s: &JobSpec) -> CalcResult {
    let bytes = plan_with_ctx(&Ctx::new(), s).unwrap().memory.required_bytes;
    let ctx = Ctx::new().with_memory_limit(bytes);
    let r = execute(&ctx, s).unwrap();
    assert_eq!(r.status, Status::Warn, "{:?}", r.error);
    assert_eq!(ctx.memory().used(), 0);
    assert_eq!(r.run.memory_limit_bytes, bytes);
    r
}
fn unchanged(actual: &CalcResult, base: &CalcResult) {
    assert_eq!(actual.energy, base.energy);
    assert_eq!(actual.diag, base.diag);
    assert_eq!(actual.unc, base.unc);
    assert_eq!(
        actual.ecp.as_ref().unwrap().ks,
        base.ecp.as_ref().unwrap().ks
    );
    let mut r = actual.resource.clone().unwrap();
    for row in &mut r.encodings {
        row.parallel_factory = None;
        row.factory_optimization = None;
        row.heterogeneous_optimization = None;
    }
    assert_eq!(Some(r), base.resource);
    let mut source = actual.ecp.as_ref().unwrap().resource.clone().unwrap();
    let previous = base.ecp.as_ref().unwrap().resource.as_ref().unwrap();
    source.frame_hash.clone_from(&previous.frame_hash);
    assert_eq!(&source, previous);
}

#[test]
fn paired_factory_all_five_families_and_every_scenario_subset_preserve_science() {
    for family in ["ECP-RHF", "ECP-UHF", "ECP-ROHF", "ECP-RKS", "ECP-UKS"] {
        let base = job(family, false);
        let before = run(&base);
        for mask in 1..=7 {
            for objective in ["qubits", "expected_seconds"] {
                let s = request(base.clone(), mask, objective);
                let r = run(&s);
                replay::check(&s, &r);
                unchanged(&r, &before);
            }
        }
    }
}

#[test]
fn paired_factory_all_restricted_selectors_bind_final_joint_workloads() {
    for family in ["ECP-RHF", "ECP-RKS"] {
        for selector in ["window", "natural", "avas", "entropy"] {
            let mut v = serde_json::to_value(job(family, true)).unwrap();
            v["task"]["active_space"] = match selector {
                "avas" => json!({"selection":selector,"atomic_orbitals":["Na s"],"threshold":0.1}),
                "entropy" => json!({"selection":selector,"threshold":0.1}),
                _ => json!({"selection":selector,"electrons":2,"orbitals":2}),
            };
            v["task"]["active_space"]["diagnostic"] = json!("enclosed");
            v["task"]["active_space"]["construction"] = json!("enclosed-hermitian");
            // Obtain the actual dynamic dimension without an invalid guessed THC rank.
            let mut probe = v.clone();
            probe["task"]["encoding"] = json!({});
            let n = run(&serde_json::from_value(probe).unwrap())
                .resource
                .unwrap()
                .orbitals;
            v["task"]["encoding"]["thc"]["rank"] = json!(n);
            v["task"]["encoding"]["thc_allocation"]["rank_window"] = json!([n, n + 1]);
            let base: JobSpec = serde_json::from_value(v).unwrap();
            let before = run(&base);
            for objective in ["qubits", "expected_seconds"] {
                let s = request(base.clone(), 7, objective);
                let r = run(&s);
                replay::check(&s, &r);
                unchanged(&r, &before);
            }
        }
    }
}

#[test]
fn paired_factory_failed_and_capped_scenarios_keep_logical_winners() {
    let base = job("ECP-RHF", true);
    let before = run(&base);
    for mode in ["above_threshold", "failure_target", "qubit_cap", "time_cap"] {
        let mut v = serde_json::to_value(request(base.clone(), 7, "qubits")).unwrap();
        for key in ["factory_optimization", "heterogeneous_optimization"] {
            let e = &mut v["task"]["encoding"][key];
            match mode {
                "above_threshold" => e["model"]["error_rate"] = json!(1.0),
                "failure_target" => {
                    e["model"]["injection_error"] = json!(0.1);
                    e["model"]["target_failure"] = json!(1e-30);
                }
                "qubit_cap" => e["max_qubits"] = json!(0),
                _ => e["max_expected_seconds"] = json!(0.),
            }
        }
        v["task"]["encoding"]["parallel_factory"]["error_rate"] = json!(1.0);
        let s = serde_json::from_value(v).unwrap();
        let r = run(&s);
        replay::check(&s, &r);
        unchanged(&r, &before);
        for row in &r.resource.as_ref().unwrap().encodings {
            let a = row.factory_optimization.as_ref().unwrap();
            let b = row.heterogeneous_optimization.as_ref().unwrap();
            assert!(a.selected.is_none() && a.frontier.is_empty());
            assert!(b.selected.is_none() && b.frontier.is_empty());
            assert!(!a.candidates.is_empty() && !b.candidates.is_empty());
            assert!(matches!(
                row.parallel_factory.as_ref().unwrap().estimate,
                qemicore_common::schema::parallel_factory::Estimate::Unavailable { .. }
            ));
        }
    }
}

#[test]
fn paired_factory_canonical_identity_and_strict_controls() {
    let s = request(job("ECP-RHF", true), 7, "qubits");
    let c = canonical_spec(&s).unwrap();
    assert_eq!(canonical_spec(&c).unwrap(), c);
    assert_eq!(
        canonical_spec(&JobSpec::from_toml(&c.to_toml().unwrap()).unwrap()).unwrap(),
        c
    );
    assert_ne!(
        c.content_hash().unwrap(),
        canonical_spec(&job("ECP-RHF", true))
            .unwrap()
            .content_hash()
            .unwrap()
    );
    for (path, value) in [
        ("/task/prop", json!("energy")),
        ("/task/encoding/parallel_factory/factories", json!(0)),
        (
            "/task/encoding/factory_optimization/distances",
            json!([4, 7]),
        ),
        (
            "/task/encoding/heterogeneous_optimization/max_candidates",
            json!(0),
        ),
        (
            "/task/encoding/factory_optimization/model/cycle_seconds",
            json!(-1.),
        ),
    ] {
        let mut v = serde_json::to_value(&c).unwrap();
        *v.pointer_mut(path).unwrap() = value;
        assert!(
            canonical_spec(&serde_json::from_value(v).unwrap()).is_err(),
            "{path}"
        );
    }
    for key in [
        "parallel_factory",
        "factory_optimization",
        "heterogeneous_optimization",
    ] {
        let mut v = serde_json::to_value(&c).unwrap();
        v["task"]["encoding"][key]["unknown"] = json!(true);
        assert!(serde_json::from_value::<JobSpec>(v).is_err());
    }
}
