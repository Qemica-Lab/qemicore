//! Native shared-conformer job identity, execution, diagnostics and cache contracts.
use qemicore_basis::BasisSet;
use qemicore_common::{
    ctx::Ctx,
    schema::{
        job::JobSpec,
        result::{CalcResult, RespBlock, RespResult},
    },
};
use qemicore_ints::MdEngine;
use qemicore_props::esp::resp::{self, ensemble};
use qemicore_workflow::{
    execute,
    settings::canonical_spec,
    store::{CacheKey, ResultStore, SqliteStore, execute_cached},
};
use serde_json::{Value, json};

const WATER: &str = "O 0 0 0\nH 0.7586 0 0.5043\nH -0.7586 0 0.5043";
const BENT: &str = "O 0.2 0 0\nH 0.95 0.1 0.56\nH -0.53 -0.1 0.56";
fn request() -> Value {
    json!({"mol":{"geom":WATER},"method":{"method":"RHF","basis":"STO-3G"},
        "engine":{"stability":{"mode":"off"}},
        "task":{"charges":"resp-two-stage","resp":{"stage_two_free":[0,1,2],"stage_two_equivalences":[[1,2]]},
        "resp_ensemble":{"conformers":[{"geom":BENT}],"weights":[1.0,3.0]}}})
}
fn spec(v: &Value) -> JobSpec {
    JobSpec::from_json(&v.to_string()).unwrap()
}
fn block(result: &CalcResult) -> &RespBlock {
    match result
        .props
        .as_ref()
        .and_then(|p| p.resp.as_ref())
        .unwrap_or_else(|| panic!("missing RESP: {result:?}"))
    {
        RespResult::Computed { data } => data,
        other @ RespResult::Unavailable { .. } => panic!("expected computed joint RESP: {other:?}"),
        RespResult::ComputedMapped { .. } => panic!("expected shared-conformer charges"),
    }
}

#[test]
fn canonical_weights_formats_and_json_toml_identity_are_idempotent() {
    let value = request();
    let canonical = canonical_spec(&spec(&value)).unwrap();
    assert_eq!(canonical, canonical_spec(&canonical).unwrap());
    assert_eq!(
        canonical.task.resp_ensemble.as_ref().unwrap().weights,
        [1.0 / 3.0, 1.0]
    );
    let mut scaled = value.clone();
    scaled["task"]["resp_ensemble"]["weights"] = json!([2.0, 6.0]);
    scaled["task"]["resp_ensemble"]["conformers"][0]["format"] = json!(".XYZ");
    assert_eq!(
        CacheKey::of(&spec(&value)).unwrap(),
        CacheKey::of(&spec(&scaled)).unwrap()
    );
    scaled["task"]["resp_ensemble"]["weights"] = json!([3.0, 2.0]);
    assert_ne!(
        CacheKey::of(&spec(&value)).unwrap(),
        CacheKey::of(&spec(&scaled)).unwrap()
    );
    let toml = format!(
        "[mol]\ngeom = '''{WATER}'''\n[method]\nmethod = 'RHF'\nbasis = 'STO-3G'\n[engine.stability]\nmode = 'off'\n[task]\ncharges = 'resp-two-stage'\n[task.resp]\nstage_two_free = [0,1,2]\nstage_two_equivalences = [[1,2]]\n[task.resp_ensemble]\nweights = [1.0,3.0]\n[[task.resp_ensemble.conformers]]\ngeom = '''{BENT}'''\n"
    );
    assert_eq!(
        canonical,
        canonical_spec(&JobSpec::from_toml(&toml).unwrap()).unwrap()
    );
    let mut single = value;
    single["task"]
        .as_object_mut()
        .unwrap()
        .remove("resp_ensemble");
    assert!(
        serde_json::to_value(canonical_spec(&spec(&single)).unwrap()).unwrap()["task"]
            .get("resp_ensemble")
            .is_none()
    );
    assert_ne!(
        CacheKey::of(&canonical).unwrap(),
        CacheKey::of(&spec(&single)).unwrap()
    );
}

#[test]
fn joint_job_matches_native_densities_and_preserves_primary_energy() {
    let ctx = Ctx::new().with_memory_limit(128 << 20);
    let job = spec(&request());
    let result = execute(&ctx, &job).unwrap();
    let data = block(&result);
    let ensemble = data.ensemble.as_ref().unwrap();
    assert_eq!(data.method, ensemble::METHOD);
    assert_eq!(ensemble.conformers.len(), 2);
    assert_eq!(ensemble.conformers[0].weight.to_bits(), 0.25_f64.to_bits());
    assert_eq!(ensemble.conformers[1].weight.to_bits(), 0.75_f64.to_bits());
    assert!(ensemble.conformers[0].scf.is_none());
    assert_eq!(
        ensemble.conformers[1].scf.as_ref().unwrap().stability,
        "unchecked"
    );
    let molecules: Vec<_> = [WATER, BENT]
        .iter()
        .map(|s| qemicore_mol::io::xyz::parse(s, 0, 1).unwrap())
        .collect();
    let bases: Vec<_> = molecules
        .iter()
        .map(|m| BasisSet::build("STO-3G", m).unwrap())
        .collect();
    let settings = qemicore_scf::ScfSettings {
        stability: qemicore_scf::stability::StabilitySettings {
            mode: qemicore_scf::stability::StabilityMode::Off,
            ..Default::default()
        },
        ..Default::default()
    };
    let refs: Vec<_> = molecules
        .iter()
        .zip(&bases)
        .map(|(m, b)| {
            qemicore_scf::rhf::run_with(&ctx, m, b, &MdEngine::new(), settings, None).unwrap()
        })
        .collect();
    let densities: Vec<_> = molecules
        .iter()
        .zip(&bases)
        .zip(&refs)
        .zip([1.0, 3.0])
        .map(|(((m, b), r), weight)| ensemble::Density {
            molecule: m,
            basis: b,
            density: &r.density,
            weight,
        })
        .collect();
    let fit = ensemble::fit_densities(
        &ctx,
        &densities,
        &resp::Settings {
            stage_one_equivalences: vec![],
            stage_two_free: vec![0, 1, 2],
            stage_two_equivalences: vec![vec![1, 2]],
        },
    )
    .unwrap();
    assert_eq!(data.stage_one.charges, fit.stage_one.charges);
    assert_eq!(data.stage_two.charges, fit.stage_two.charges);
    assert_eq!(data.stage_two.rms.to_bits(), fit.stage_two.rms.to_bits());
    for (a, b) in ensemble.conformers.iter().zip(fit.conformers) {
        assert_eq!(a.dipole_au.map(f64::to_bits), b.dipole_au.map(f64::to_bits));
        assert_eq!(a.stage_one_rms.to_bits(), b.stage_one.rms.to_bits());
        assert_eq!(
            a.stage_two_relative_rms.to_bits(),
            b.stage_two.relative_rms.to_bits()
        );
    }
    let mut ordinary = job.clone();
    ordinary.task.resp_ensemble = None;
    let single = execute(&ctx, &ordinary).unwrap();
    assert_eq!(result.energy, single.energy);
    assert!(block(&single).ensemble.is_none());
    ordinary.task.resp_ensemble = Some(qemicore_common::schema::job::RespEnsembleSpec {
        variables: None,
        conformers: vec![],
        weights: vec![4.0],
    });
    let degenerate = execute(&ctx, &ordinary).unwrap();
    assert_eq!(
        block(&degenerate).stage_one.charges,
        block(&single).stage_one.charges
    );
    assert_eq!(
        block(&degenerate).stage_two.charges,
        block(&single).stage_two.charges
    );
    assert_eq!(
        CalcResult::from_json(&result.to_json().unwrap())
            .unwrap()
            .props,
        result.props
    );
    let markdown = qemicore_common::report::markdown::render(&result).unwrap();
    assert!(markdown.contains("Shared-conformer fit"));
    assert!(markdown.contains("not an ensemble average"));
    assert!(markdown.contains("Native reference SCF"));
    assert!(!result.warnings.iter().any(|w| w.code == "RESP_UNAVAILABLE"));
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn native_open_shell_and_topological_ensembles_keep_shared_charge_contract() {
    let ctx = Ctx::new();
    for method in ["UHF", "ROHF", "PBE", "MP2"] {
        let mut v = request();
        v["method"]["method"] = json!(method);
        v["mol"] = json!({"geom":"H 0 0 0\nH 0 0 0.9","charge":1,"mult":2});
        if matches!(method, "PBE" | "MP2") {
            v["mol"]["charge"] = json!(0);
            v["mol"]["mult"] = json!(1);
        }
        if method == "PBE" {
            v["method"]["functional"] = json!("PBE");
            v["engine"]["grid"] = json!({"preset":"coarse"});
            // The public contract names the reference separately from its XC functional.
            v["method"]["method"] = json!("RHF");
        }
        v["task"]["resp"] = json!({"stage_two_free":[0,1]});
        v["task"]["resp_ensemble"]["conformers"] = json!([{"geom":"H 0 0 0\nH 0 0 1.0"}]);
        let result = execute(&ctx, &spec(&v)).unwrap();
        let b = block(&result);
        let charge = if matches!(method, "PBE" | "MP2") {
            0.0
        } else {
            1.0
        };
        assert!((b.stage_two.charges.iter().sum::<f64>() - charge).abs() < 1e-12);
        assert!(b.ensemble.as_ref().unwrap().conformers[1].scf.is_some());
    }
    let mut v = request();
    v["task"].as_object_mut().unwrap().remove("resp");
    v["task"]["resp_topology"] = json!({"bonds":[[0,1,1],[0,2,1]]});
    let result = execute(&ctx, &spec(&v)).unwrap();
    let b = block(&result);
    assert!(b.topology.is_some() && b.stage_two_skipped);
    assert_eq!(b.stage_one.charges, b.stage_two.charges);
    assert!(b.stage_two.conditioning.is_none());
}

#[test]
fn malformed_ensembles_and_uncovered_geometry_changing_jobs_are_refused() {
    let mut budget = request();
    budget["task"]["budget"] = json!("60s");
    assert_eq!(
        canonical_spec(&spec(&budget)).unwrap_err().code(),
        "UNSUPPORTED"
    );
    budget["task"]["target"] = json!("1 kcal/mol");
    assert_eq!(
        canonical_spec(&spec(&budget)).unwrap_err().code(),
        "UNSUPPORTED"
    );
    for bad in [
        json!([]),
        json!([1.0]),
        json!([0.0, 1.0]),
        json!([-1.0, 1.0]),
        json!([5e-324, 1e308]),
    ] {
        let mut v = request();
        v["task"]["resp_ensemble"]["weights"] = bad;
        assert_eq!(
            canonical_spec(&spec(&v)).unwrap_err().code(),
            "INVALID_INPUT"
        );
    }
    for geometry in [
        "H 0 0 0",
        "H 0 0 0\nO 0 0 1\nH 0 1 0",
        "O 0 0 0\nH nan 0 1\nH 0 1 0",
    ] {
        let mut v = request();
        v["task"]["resp_ensemble"]["conformers"][0]["geom"] = json!(geometry);
        assert!(canonical_spec(&spec(&v)).is_err());
    }
    let mut v = request();
    v["task"]["resp_ensemble"]["conformers"] = json!(vec![json!({"geom":BENT}); 64]);
    v["task"]["resp_ensemble"]["weights"] = json!(vec![1.0; 65]);
    assert!(canonical_spec(&spec(&v)).is_err());
    for text in [
        "x".repeat((1 << 20) + 1),
        "x\n".repeat(4097),
        "x".repeat(4097),
    ] {
        let mut v = request();
        v["task"]["resp_ensemble"]["conformers"][0]["geom"] = json!(text);
        assert!(canonical_spec(&spec(&v)).is_err());
    }
    let mut v = request();
    v["task"]["resp_ensemble"]["conformers"][0]["charge"] = json!(1);
    assert!(JobSpec::from_json(&v.to_string()).is_err());
    let mut v = request();
    v["task"]["charges"] = json!("resp");
    v["task"].as_object_mut().unwrap().remove("resp");
    assert!(canonical_spec(&spec(&v)).is_err());
    for prop in ["optimize", "saddle", "irc", "neb"] {
        let mut v = request();
        v["task"]["prop"] = json!(prop);
        assert!(canonical_spec(&spec(&v)).is_err());
    }
}

#[test]
fn cache_refreshes_missing_or_inconsistent_conformer_evidence() {
    let job = spec(&request());
    let ctx = Ctx::new();
    let path =
        std::env::temp_dir().join(format!("qemicore-resp-ensemble-{}.qdb", std::process::id()));
    let mut store = SqliteStore::open(&path).unwrap();
    let fresh = execute_cached(&ctx, &job, Some(&mut store)).unwrap();
    assert!(
        execute_cached(&ctx, &job, Some(&mut store))
            .unwrap()
            .run
            .cached
    );
    for variant in 0..9 {
        let mut stale = fresh.clone();
        let Some(RespResult::Computed { data }) = &mut stale.props.as_mut().unwrap().resp else {
            panic!()
        };
        match variant {
            0 => data.ensemble = None,
            1 => data
                .ensemble
                .as_mut()
                .unwrap()
                .conformers
                .pop()
                .map(|_| ())
                .unwrap(),
            2 => data.ensemble.as_mut().unwrap().conformers[1].weight = 0.5,
            3 => data.ensemble.as_mut().unwrap().conformers[1]
                .molecule_hash
                .clear(),
            4 => data.ensemble.as_mut().unwrap().conformers[1].dipole_au[0] += 0.1,
            5 => data.ensemble.as_mut().unwrap().conformers[1].scf = None,
            6 => data.ensemble.as_mut().unwrap().basis = "6-31G".into(),
            7 => data.ensemble.as_mut().unwrap().input.weights.reverse(),
            _ => data.points += 1,
        }
        store
            .record(&CacheKey::of(&job).unwrap(), &stale, None)
            .unwrap();
        let refreshed = execute_cached(&ctx, &job, Some(&mut store)).unwrap();
        assert!(!refreshed.run.cached, "variant {variant}");
        assert_eq!(refreshed.props, fresh.props);
    }
    drop(store);
    std::fs::remove_file(path).unwrap();
}

#[test]
fn planning_memory_refusal_cancellation_and_thread_bits_are_explicit() {
    let job = spec(&request());
    let plan = qemicore_workflow::plan(&job, 128 << 20).unwrap();
    assert!(plan.memory.required_bytes >= (16 << 20) + 64 * 4096 * 6);
    assert!(
        serde_json::to_value(&plan.cost)
            .unwrap()
            .to_string()
            .contains("multiple SCFs")
    );
    let ctx = Ctx::new().with_memory_limit(16 << 20);
    let result = execute(&ctx, &job).unwrap();
    assert_eq!(result.status, qemicore_common::schema::result::Status::Fail);
    assert_eq!(result.error.as_ref().unwrap().code(), "MEM_EXCEEDED");
    assert!(result.props.is_none());
    assert_eq!(ctx.memory().used(), 0);
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    let failure = execute(&cancelled, &job).unwrap();
    assert_eq!(failure.error.as_ref().unwrap().code(), "CANCELLED");
    assert_eq!(
        failure.status,
        qemicore_common::schema::result::Status::Fail
    );
    let run = |n| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build()
            .unwrap()
            .install(|| execute(&Ctx::new(), &job).unwrap())
    };
    assert_eq!(run(1).props, run(3).props);
}
