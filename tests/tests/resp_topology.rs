//! Exact native topology assignment, molecular fits and persisted contracts.
use qemicore_common::{
    ctx::Ctx,
    schema::{
        job::JobSpec,
        result::{CalcResult, RespBlock, RespResult},
    },
};
use qemicore_mol::{
    Atom, Molecule, Point,
    topology::{Bond, Topology},
};
use qemicore_props::esp::resp;
use qemicore_workflow::{
    execute,
    settings::canonical_spec,
    store::{CacheKey, ResultStore, SqliteStore, execute_cached},
};
use serde_json::{Value, json};

fn request() -> Value {
    json!({"mol":{"geom":"C 0 0 0\nO 1.43 0 0\nH -0.36 1.03 0\nH -0.36 -0.515 0.892\nH -0.36 -0.515 -0.892\nH 1.75 0.90 0"},
        "method":{"method":"RHF","basis":"STO-3G"},"engine":{"stability":{"mode":"off"}},
        "task":{"charges":"resp-two-stage","resp_topology":{"bonds":[[0,1,1],[0,2,1],[0,3,1],[0,4,1],[1,5,1]]}}})
}
fn water() -> Value {
    let mut v = request();
    v["mol"]["geom"] = json!("O 0 0 0\nH 0.7586 0 0.5043\nH -0.7586 0 0.5043");
    v["task"]["resp_topology"]["bonds"] = json!([[0, 1, 1], [0, 2, 1]]);
    v
}
fn spec(v: &Value) -> JobSpec {
    JobSpec::from_json(&v.to_string()).unwrap()
}
fn block(r: &CalcResult) -> &RespBlock {
    match r.props.as_ref().unwrap().resp.as_ref().unwrap() {
        RespResult::Computed { data } => data,
        RespResult::Unavailable { error } => panic!("{error}"),
        RespResult::ComputedMapped { .. } => panic!("expected topology shared charges"),
    }
}

#[test]
fn methanol_assignment_matches_manual_fit_bitwise_and_preserves_energy() {
    let ctx = Ctx::new().with_memory_limit(128 << 20);
    let mut value = request();
    let auto = execute(&ctx, &spec(&value)).unwrap();
    let data = block(&auto);
    assert_eq!(data.method, resp::TOPOLOGICAL_METHOD);
    assert_eq!(data.settings.stage_two_free, [0, 2, 3, 4]);
    assert_eq!(data.settings.stage_two_equivalences, [vec![2, 3, 4]]);
    assert!(data.settings.stage_one_equivalences.is_empty());
    assert!(!data.stage_two_skipped);
    assert_eq!(
        data.topology.as_ref().unwrap().orbits,
        [vec![0], vec![1], vec![2, 3, 4], vec![5]]
    );
    value["task"] = json!({"charges":"resp-two-stage","resp":data.settings});
    let manual = execute(&ctx, &spec(&value)).unwrap();
    assert_eq!(data.stage_one, block(&manual).stage_one);
    assert_eq!(data.stage_two, block(&manual).stage_two);
    for (a, b) in data
        .stage_two
        .charges
        .iter()
        .zip(&block(&manual).stage_two.charges)
    {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    assert_eq!(auto.energy, manual.energy);
    let mut ap = auto.props.clone().unwrap();
    let mut mp = manual.props.clone().unwrap();
    ap.resp = None;
    mp.resp = None;
    assert_eq!(ap, mp);
    assert_eq!(
        CalcResult::from_json(&auto.to_json().unwrap())
            .unwrap()
            .props,
        auto.props
    );
    let report = qemicore_common::report::markdown::render(&auto).unwrap();
    assert!(report.contains("labelled-bond-automorphisms/1"));
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn no_selected_groups_skip_second_stage_without_inventing_a_condition_number() {
    let result = execute(&Ctx::new(), &spec(&water())).unwrap();
    let data = block(&result);
    assert_eq!(data.settings.stage_one_equivalences, [vec![1, 2]]);
    assert!(data.settings.stage_two_free.is_empty());
    assert!(data.stage_two_skipped);
    assert_eq!(data.stage_two.iterations, 0);
    assert_eq!(data.stage_two.conditioning, None);
    assert!(data.stage_one.conditioning.is_some());
    for (a, b) in data.stage_one.charges.iter().zip(&data.stage_two.charges) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    let json: Value = serde_json::from_str(&result.to_json().unwrap()).unwrap();
    assert!(
        json["props"]["resp"]["stage_two"]
            .get("conditioning")
            .is_none()
    );
    assert!(
        qemicore_common::report::markdown::render(&result)
            .unwrap()
            .contains("skipped")
    );
    assert_eq!(
        CalcResult::from_json(&result.to_json().unwrap())
            .unwrap()
            .props,
        result.props
    );
}

#[test]
fn methyl_methylene_and_isotope_labels_resolve_distinct_constraints() {
    // Explicit ethanol graph: geometry is irrelevant to assignment.
    let atoms = ["C", "C", "O", "H", "H", "H", "H", "H", "H"]
        .iter()
        .enumerate()
        .map(|(i, s)| Atom::new(s, Point::bohr(i as f64, 0.0, 0.0)).unwrap())
        .collect();
    let mol = Molecule::new(atoms, 0, 1).unwrap();
    let bonds: Vec<_> = [
        [0, 1],
        [1, 2],
        [0, 3],
        [0, 4],
        [0, 5],
        [1, 6],
        [1, 7],
        [2, 8],
    ]
    .into_iter()
    .map(|atoms| Bond { atoms, order: 1 })
    .collect();
    let ctx = Ctx::new();
    let graph = Topology::new(&mol, &bonds, &[], &[]).unwrap();
    let a = resp::assign_topology(&ctx, &mol, &graph, 100_000).unwrap();
    assert_eq!(a.settings.stage_two_free, [0, 1, 3, 4, 5, 6, 7]);
    assert_eq!(
        a.settings.stage_two_equivalences,
        [vec![3, 4, 5], vec![6, 7]]
    );
    assert!(a.settings.stage_one_equivalences.is_empty());
    let mut isotopes = vec![0; 9];
    isotopes[3] = 2;
    let graph = Topology::new(&mol, &bonds, &[], &isotopes).unwrap();
    let a = resp::assign_topology(&ctx, &mol, &graph, 100_000).unwrap();
    assert_eq!(a.settings.stage_two_equivalences, [vec![4, 5], vec![6, 7]]);

    // Ethane's two heavy atoms are equivalent in both stages, while all six
    // hydrogens are equivalent only in stage two.
    let atoms = ["C", "C", "H", "H", "H", "H", "H", "H"]
        .iter()
        .enumerate()
        .map(|(i, s)| Atom::new(s, Point::bohr(i as f64, 0.0, 0.0)).unwrap())
        .collect();
    let mol = Molecule::new(atoms, 0, 1).unwrap();
    let bonds = [[0, 1], [0, 2], [0, 3], [0, 4], [1, 5], [1, 6], [1, 7]]
        .map(|atoms| Bond { atoms, order: 1 });
    let graph = Topology::new(&mol, &bonds, &[], &[]).unwrap();
    let a = resp::assign_topology(&ctx, &mol, &graph, 100_000).unwrap();
    assert_eq!(a.settings.stage_one_equivalences, [vec![0, 1]]);
    assert_eq!(
        a.settings.stage_two_equivalences,
        [vec![0, 1], vec![2, 3, 4, 5, 6, 7]]
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn canonical_identity_ignores_bond_ordering_but_keeps_graph_labels_and_search_limits() {
    let value = request();
    let original = spec(&value);
    let key = CacheKey::of(&original).unwrap();
    let canonical = canonical_spec(&original).unwrap();
    assert_eq!(canonical, canonical_spec(&canonical).unwrap());
    let mut reordered = value.clone();
    reordered["task"]["resp_topology"] = json!({"bonds":[[5,1,1],[4,0,1],[3,0,1],[2,0,1],[1,0,1]],
        "formal_charges":[0,0,0,0,0,0],"isotopes":[0,0,0,0,0,0],"max_search_nodes":1_000_000});
    assert_eq!(key, CacheKey::of(&spec(&reordered)).unwrap());
    for (field, changed) in [
        (
            "bonds",
            json!([[0, 1, 2], [0, 2, 1], [0, 3, 1], [0, 4, 1], [1, 5, 1]]),
        ),
        ("isotopes", json!([0, 0, 2, 0, 0, 0])),
        ("formal_charges", json!([1, -1, 0, 0, 0, 0])),
        ("max_search_nodes", json!(999_999)),
    ] {
        let mut changed_value = value.clone();
        changed_value["task"]["resp_topology"][field] = changed;
        assert_ne!(key, CacheKey::of(&spec(&changed_value)).unwrap());
    }
}

#[test]
fn malformed_topologies_and_ambiguous_requests_are_refused_before_execution() {
    let value = request();
    for bad in [
        json!({"bonds":[[0,0,1]]}),
        json!({"bonds":[[0,6,1]]}),
        json!({"bonds":[[0,1,0]]}),
        json!({"bonds":[[0,1,5]]}),
        json!({"bonds":[[0,1,1],[1,0,2]]}),
        json!({"bonds":[],"formal_charges":[0]}),
        json!({"bonds":[],"formal_charges":[1,0,0,0,0,0]}),
        json!({"bonds":[],"isotopes":[1,0,0,0,0,0]}),
        json!({"bonds":[],"max_search_nodes":0}),
        json!({"bonds":[],"max_search_nodes":10_000_001}),
    ] {
        let mut v = value.clone();
        v["task"]["resp_topology"] = bad;
        assert_eq!(
            canonical_spec(&spec(&v)).unwrap_err().code(),
            "INVALID_INPUT"
        );
    }
    let mut v = value.clone();
    v["task"]["resp"] = json!({"stage_two_free":[0]});
    assert!(canonical_spec(&spec(&v)).is_err());
    v["task"].as_object_mut().unwrap().remove("resp_topology");
    v["task"]["resp"]["stage_two_free"] = json!([]);
    match canonical_spec(&spec(&v)).unwrap_err() {
        qemicore_common::QError::InvalidInput { field, .. } => {
            assert_eq!(field, "task.resp.stage_two_free");
        }
        error => panic!("{error}"),
    }
    let mut v = value.clone();
    v["task"]["charges"] = json!("resp");
    assert!(canonical_spec(&spec(&v)).is_err());
    let mut v = value;
    v["task"]["resp_topology"]["guess_bonds"] = json!(true);
    assert!(JobSpec::from_json(&v.to_string()).is_err());
}

#[test]
fn exhausted_exact_search_retains_energy_and_returns_no_approximate_assignment() {
    let mut v = request();
    v["task"]["resp_topology"]["max_search_nodes"] = json!(1);
    let ctx = Ctx::new().with_memory_limit(128 << 20);
    let result = execute(&ctx, &spec(&v)).unwrap();
    match result.props.as_ref().unwrap().resp.as_ref().unwrap() {
        RespResult::Unavailable { error } => assert_eq!(error.code(), "NUMERIC"),
        RespResult::Computed { .. } | RespResult::ComputedMapped { .. } => {
            panic!("search should exhaust")
        }
    }
    assert!(result.warnings.iter().any(|w| w.code == "RESP_UNAVAILABLE"));
    v["task"] = json!({"prop":"energy"});
    assert_eq!(result.energy, execute(&ctx, &spec(&v)).unwrap().energy);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn cache_revalidates_exact_assignments_and_skipped_stage_contracts() {
    let ctx = Ctx::new();
    let path = std::env::temp_dir().join(format!(
        "qemicore-resp-topology-cache-{}.qdb",
        std::process::id()
    ));
    let mut store = SqliteStore::open(&path).unwrap();
    for value in [water(), request()] {
        let job = spec(&value);
        let fresh = execute(&ctx, &job).unwrap();
        let key = CacheKey::of(&job).unwrap();
        for variant in 0..7 {
            let mut old = fresh.clone();
            let Some(RespResult::Computed { data }) = &mut old.props.as_mut().unwrap().resp else {
                panic!()
            };
            match variant {
                0 => data.topology = None,
                1 => data.topology.as_mut().unwrap().orbits = vec![],
                2 => data.topology.as_mut().unwrap().orbit_method = "old".into(),
                3 => data.topology.as_mut().unwrap().input.bonds.clear(),
                4 => data.stage_two_skipped = !data.stage_two_skipped,
                5 => {
                    data.stage_two.conditioning = if data.stage_two_skipped {
                        Some(1.0)
                    } else {
                        None
                    }
                }
                _ => data.settings.stage_one_equivalences = vec![vec![0, 1]],
            }
            store.record(&key, &old, None).unwrap();
            let refreshed = execute_cached(&ctx, &job, Some(&mut store)).unwrap();
            assert!(!refreshed.run.cached, "variant {variant}");
            assert_eq!(refreshed.props, fresh.props);
            assert!(
                execute_cached(&ctx, &job, Some(&mut store))
                    .unwrap()
                    .run
                    .cached
            );
        }
    }
    drop(store);
    std::fs::remove_file(path).unwrap();
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn topology_and_charge_results_are_bitwise_identical_across_thread_counts() {
    let job = spec(&request());
    let run = |n| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build()
            .unwrap()
            .install(|| execute(&Ctx::new(), &job).unwrap())
    };
    let one = run(1);
    let three = run(3);
    assert_eq!(one.props, three.props);
    for (a, b) in block(&one)
        .stage_two
        .charges
        .iter()
        .zip(&block(&three).stage_two.charges)
    {
        assert_eq!(a.to_bits(), b.to_bits());
    }
}
