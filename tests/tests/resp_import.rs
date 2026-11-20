//! Native structure topology import reaches canonical jobs and cache guards.
use qemicore_common::{
    ctx::Ctx,
    schema::{
        job::JobSpec,
        result::{CalcResult, RespResult},
    },
};
use qemicore_workflow::{
    execute,
    settings::canonical_spec,
    store::{CacheKey, ResultStore, SqliteStore, execute_cached},
};
use serde_json::{Value, json};
use std::fmt::Write as _;

#[path = "resp_import/v3000.rs"]
mod v3000;

fn sdf() -> String {
    let mut text = "water\nqemicore\nfixture\n  3  2  0  0  0  0  0  0  0  0999 V2000\n".to_owned();
    for (s, x, y, z) in [
        ("O", 0.0, 0.0, 0.0),
        ("H", 0.7586, 0.0, 0.5043),
        ("H", -0.7586, 0.0, 0.5043),
    ] {
        writeln!(
            text,
            "{x:10.4}{y:10.4}{z:10.4} {s:<3} 0  0  0  0  0  0  0  0  0  0  0  0"
        )
        .unwrap();
    }
    text + "  1  2  1  0  0  0  0\n  1  3  1  0  0  0  0\nM  ISO  1   2   2\nM  END\n"
}
const MOL2: &str = "@<TRIPOS>MOLECULE\nmethanol\n6 5 0 0 0\nSMALL\nNO_CHARGES\n@<TRIPOS>ATOM\n10 C1 0 0 0 C.3\n20 O1 1.43 0 0 O.3\n30 H1 -0.36 1.03 0 H\n40 H2 -0.36 -0.515 0.892 H\n50 H3 -0.36 -0.515 -0.892 H\n60 H4 1.75 0.90 0 H\n@<TRIPOS>BOND\n1 10 20 1\n2 10 30 1\n3 10 40 1\n4 10 50 1\n5 20 60 1\n";
fn request(mol2: bool) -> Value {
    json!({"mol":{"geom":if mol2 {MOL2.to_owned()} else {sdf()},"format":if mol2 {"mol2"} else {"sdf"}},
        "method":{"method":"RHF","basis":"STO-3G"},"engine":{"stability":{"mode":"off"}},
        "task":{"charges":"resp-two-stage","resp_import":{}}})
}
fn spec(v: &Value) -> JobSpec {
    JobSpec::from_json(&v.to_string()).unwrap()
}

#[test]
fn imported_jobs_equal_explicit_graph_jobs_in_identity_properties_and_charge_bits() {
    let ctx = Ctx::new().with_memory_limit(128 << 20);
    for mol2 in [false, true] {
        let job = spec(&request(mol2));
        let canonical = canonical_spec(&job).unwrap();
        assert!(canonical.task.resp_import.is_none());
        assert_eq!(canonical, canonical_spec(&canonical).unwrap());
        assert_eq!(
            CacheKey::of(&job).unwrap(),
            CacheKey::of(&canonical).unwrap()
        );
        let mut named = request(mol2);
        named["mol"].as_object_mut().unwrap().remove("format");
        assert_eq!(canonical_spec(&spec(&named)).unwrap().task, canonical.task);
        let result = execute(&ctx, &job).unwrap();
        let explicit = execute(&ctx, &canonical).unwrap();
        assert_eq!(result.energy, explicit.energy);
        assert_eq!(result.props, explicit.props);
        let Some(RespResult::Computed { data }) = &result.props.as_ref().unwrap().resp else {
            panic!("missing imported RESP")
        };
        assert_eq!(data.stage_two_skipped, !mol2);
        let Some(RespResult::Computed { data: other }) = &explicit.props.as_ref().unwrap().resp
        else {
            panic!()
        };
        for (a, b) in data.stage_two.charges.iter().zip(&other.stage_two.charges) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        assert_eq!(
            data.topology.as_ref().unwrap().input,
            canonical.task.resp_topology.unwrap()
        );
        if !mol2 {
            assert_eq!(data.topology.as_ref().unwrap().input.isotopes, [0, 2, 0]);
        }
        assert_eq!(
            CalcResult::from_json(&result.to_json().unwrap())
                .unwrap()
                .props,
            result.props
        );
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn unresolved_import_requests_cannot_bypass_graph_cache_freshness_checks() {
    let job = spec(&request(true));
    let ctx = Ctx::new();
    let path =
        std::env::temp_dir().join(format!("qemicore-resp-import-{}.qdb", std::process::id()));
    let mut store = SqliteStore::open(&path).unwrap();
    let fresh = execute_cached(&ctx, &job, Some(&mut store)).unwrap();
    assert!(
        execute_cached(&ctx, &job, Some(&mut store))
            .unwrap()
            .run
            .cached
    );
    for variant in 0..3 {
        let mut old = fresh.clone();
        let resp = &mut old.props.as_mut().unwrap().resp;
        if variant == 0 {
            *resp = None;
        } else if let Some(RespResult::Computed { data }) = resp {
            if variant == 1 {
                data.topology.as_mut().unwrap().orbits.clear();
            } else {
                data.topology.as_mut().unwrap().input.bonds.clear();
            }
        }
        store
            .record(&CacheKey::of(&job).unwrap(), &old, None)
            .unwrap();
        let refresh = execute_cached(&ctx, &job, Some(&mut store)).unwrap();
        assert!(!refresh.run.cached);
        assert_eq!(refresh.props, fresh.props);
    }
    drop(store);
    std::fs::remove_file(path).unwrap();
}

#[test]
fn import_requests_reject_ambiguity_bad_labels_unknown_fields_and_missing_bond_formats() {
    let value = request(false);
    for (field, bad) in [
        ("resp", json!({"stage_two_free":[0]})),
        ("resp_topology", json!({"bonds":[]})),
        ("charges", json!("resp")),
        ("resp_import", json!({"isotopes":[0,0,0]})),
        ("resp_import", json!({"max_search_nodes":0})),
    ] {
        let mut v = value.clone();
        v["task"][field] = bad;
        assert!(canonical_spec(&spec(&v)).is_err());
    }
    let mut v = value.clone();
    v["mol"] = json!({"geom":"H 0 0 0\nH 0 0 0.74"});
    assert_eq!(canonical_spec(&spec(&v)).unwrap_err().code(), "UNSUPPORTED");
    let mut v = value;
    v["task"]["resp_import"]["partial_charges"] = json!([0, 0, 0]);
    assert!(JobSpec::from_json(&v.to_string()).is_err());
}

#[test]
fn imported_fits_keep_thread_bits_and_typed_search_refusals() {
    let mut value = request(true);
    let job = spec(&value);
    let run = |n| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build()
            .unwrap()
            .install(|| execute(&Ctx::new(), &job).unwrap())
    };
    assert_eq!(run(1).props, run(3).props);
    value["task"]["resp_import"]["max_search_nodes"] = json!(1);
    let result = execute(&Ctx::new(), &spec(&value)).unwrap();
    match result.props.as_ref().unwrap().resp.as_ref().unwrap() {
        RespResult::Unavailable { error } => assert_eq!(error.code(), "NUMERIC"),
        RespResult::Computed { .. } | RespResult::ComputedMapped { .. } => {
            panic!("expected exact-search refusal")
        }
    }
    assert!(result.warnings.iter().any(|w| w.code == "RESP_UNAVAILABLE"));
}
