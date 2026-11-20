//! Opt-in logical counts over final encoding rows: identity, native and hand
//! arithmetic, worker-count identity, cache guards and explicit route refusals.
use qemicore_common::{
    QError,
    ctx::Ctx,
    schema::{
        job::JobSpec,
        result::{CalcResult, Status},
    },
};
use qemicore_workflow::{
    execute,
    settings::canonical_spec,
    store::{CacheKey, ResultStore, SqliteStore, execute_cached},
};
use serde_json::{Value, json};

const WATER: &str = "O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587";

fn request(fock: &str, active: bool) -> Value {
    let mut v = json!({"mol":{"geom":if active {WATER} else {"H 0 0 0\nH 0 0 0.74"}},
        "method":{"method":"RHF","basis":"STO-3G"},"engine":{"fock":fock,"cholesky_threshold":0.01,"stability":{"mode":"off"}},
        "task":{"prop":"resource","precision":0.001,"encoding":{"logical_counts":true}}});
    if active {
        v["task"]["active_space"] = json!({"selection":"window","electrons":2,"orbitals":2});
    }
    v
}
fn spec(v: &Value) -> JobSpec {
    JobSpec::from_json(&v.to_string()).unwrap()
}
fn run_spec(s: &JobSpec) -> CalcResult {
    let ctx = Ctx::new();
    let result = execute(&ctx, s).unwrap();
    assert_ne!(result.status, Status::Fail, "{:?}", result.error);
    assert_eq!(ctx.memory().used(), 0);
    result
}
fn run(v: &Value) -> CalcResult {
    run_spec(&spec(v))
}
fn example() -> JobSpec {
    JobSpec::from_toml(include_str!(
        "../../../doc/examples/water-logical-counts.toml"
    ))
    .unwrap()
}

/// Every reported row against the native call on its own final totals, and
/// against arithmetic written out here rather than taken from that call.
fn check_rows(result: &CalcResult) {
    let resource = result.resource.as_ref().unwrap();
    assert!(!resource.encodings.is_empty());
    assert_eq!(resource.system_qubits, 2 * resource.orbitals as u64);
    for row in &resource.encodings {
        let c = row.logical_counts.as_ref().expect(&row.encoding);
        let native = qemicore_resource::counts::analyze(
            row.toffolis,
            row.logical_qubits,
            resource.system_qubits,
        )
        .unwrap();
        assert_eq!(*c, native, "{}", row.encoding);
        assert_eq!(
            (c.toffolis, c.logical_qubits, c.system_qubits),
            (row.toffolis, row.logical_qubits, resource.system_qubits)
        );
        assert_eq!(c.toffolis, row.toffolis_per_step * row.steps);
        assert_eq!(
            c.ancilla_qubits + 2 * resource.orbitals as u64,
            row.logical_qubits
        );
        assert_eq!(c.t_count, row.toffolis * 4);
        assert_eq!(c.t_depth_serial, row.toffolis);
        let per_layer = row.logical_qubits / 3;
        assert!(c.width_layer_count * per_layer >= row.toffolis);
        assert!((c.width_layer_count - 1) * per_layer < row.toffolis);
        // The serial factory scenario counts the same four T states per Toffoli.
        if let Some(qemicore_common::schema::result::FactoryInfo::Estimated { resources, .. }) =
            &row.factory
        {
            assert_eq!(resources.t_states, c.t_count);
        }
        let azure = serde_json::to_value(&c.azure).unwrap();
        assert_eq!(
            azure["counts"],
            json!({"numQubits":row.logical_qubits,"tCount":0,"rotationCount":0,
                "rotationDepth":0,"cczCount":row.toffolis,"ccixCount":0})
        );
        assert_eq!(azure["counts"].as_object().unwrap().len(), 6);
        assert_eq!(azure["omitted"], json!(["measurementCount"]));
        assert_eq!(azure["t_states"], json!(row.toffolis * 4));
        assert_eq!(azure["logical_time_steps_lower"], json!(row.toffolis * 3));
        let q = row.logical_qubits;
        let root = c.azure.layout_qubits - 2 * q - 1;
        assert!(root * root >= 8 * q && (root - 1) * (root - 1) < 8 * q);
    }
}

fn stripped(result: &CalcResult) -> qemicore_common::schema::result::ResourceInfo {
    let mut resource = result.resource.clone().unwrap();
    for row in &mut resource.encodings {
        assert!(row.logical_counts.take().is_some(), "{}", row.encoding);
    }
    resource
}

#[test]
fn identity_is_unchanged_when_omitted_and_distinct_only_when_true() {
    let v = request("direct", false);
    let canonical = canonical_spec(&spec(&v)).unwrap();
    assert_eq!(canonical_spec(&canonical).unwrap(), canonical);
    assert_eq!(
        canonical.task.encoding.as_ref().unwrap().logical_counts,
        Some(true)
    );
    let key = CacheKey::of(&canonical).unwrap();
    assert_eq!(CacheKey::of(&spec(&v)).unwrap(), key);

    // Omission, null and an explicit false are one job, and that job's
    // canonical document does not mention the control at all.
    let mut none = v.clone();
    none["task"]["encoding"] = json!({});
    let absent = canonical_spec(&spec(&none)).unwrap();
    assert!(
        !serde_json::to_string(&absent)
            .unwrap()
            .contains("logical_counts")
    );
    let absent_key = CacheKey::of(&absent).unwrap();
    assert_ne!(absent_key, key);
    for off in [Value::Null, json!(false)] {
        none["task"]["encoding"]["logical_counts"] = off;
        let same = canonical_spec(&spec(&none)).unwrap();
        assert_eq!(same, absent);
        assert_eq!(same.content_hash().unwrap(), absent.content_hash().unwrap());
        assert_eq!(CacheKey::of(&spec(&none)).unwrap(), absent_key);
    }
    none["task"].as_object_mut().unwrap().remove("encoding");
    assert_eq!(canonical_spec(&spec(&none)).unwrap(), absent);
    assert_eq!(
        qemicore_workflow::plan(&spec(&none), 1 << 28)
            .unwrap()
            .run_id,
        qemicore_workflow::plan(&absent, 1 << 28).unwrap().run_id
    );
    assert_ne!(
        qemicore_workflow::plan(&spec(&v), 1 << 28).unwrap().run_id,
        qemicore_workflow::plan(&absent, 1 << 28).unwrap().run_id
    );

    for bad in [json!("yes"), json!(1), json!({"enabled":true})] {
        let mut wrong = v.clone();
        wrong["task"]["encoding"]["logical_counts"] = bad;
        assert!(JobSpec::from_json(&wrong.to_string()).is_err());
    }
    // No factorized rows to count: refused, never accepted and dropped.
    let mut unfactorized = v.clone();
    unfactorized["engine"]
        .as_object_mut()
        .unwrap()
        .remove("cholesky_threshold");
    let mut refused = vec![unfactorized];
    for prop in ["energy", "gradient"] {
        let mut other = v.clone();
        other["task"]["prop"] = json!(prop);
        other["task"].as_object_mut().unwrap().remove("precision");
        refused.push(other);
    }
    for bad in refused {
        match canonical_spec(&spec(&bad)) {
            Err(QError::InvalidInput { field, message }) => {
                assert_eq!(field, "task.encoding", "{message}");
            }
            other => panic!("{other:?}"),
        }
        assert!(execute(&Ctx::new(), &spec(&bad)).is_err());
    }
}

#[test]
fn full_active_dense_direct_fitted_jobs_add_counts_and_change_nothing_else() {
    for fock in ["dense", "direct", "df"] {
        for active in [false, true] {
            let mut v = request(fock, active);
            let result = run(&v);
            check_rows(&result);
            assert_eq!(
                result.run.id,
                qemicore_workflow::plan(&spec(&v), 1 << 28).unwrap().run_id
            );
            v["task"]["encoding"]
                .as_object_mut()
                .unwrap()
                .remove("logical_counts");
            let baseline = run(&v);
            assert!(!baseline.to_json().unwrap().contains("logical_counts"));
            assert_eq!(result.energy, baseline.energy);
            assert_eq!(result.unc, baseline.unc);
            // Byte comparison: no estimate, budget or model string moved.
            assert_eq!(
                serde_json::to_vec(&stripped(&result)).unwrap(),
                serde_json::to_vec(&baseline.resource).unwrap()
            );
            let report = qemicore_common::report::markdown::render(&result).unwrap();
            assert!(report.contains("single-factorization logical counts"));
            assert!(report.contains("not a compiled or minimal T-depth"));
            assert!(report.contains("not a T-depth lower bound"));
            assert!(report.contains("| `cczCount` |"));
            assert!(!report.contains("| `measurementCount` |"));
            let plain = qemicore_common::report::markdown::render(&baseline).unwrap();
            assert!(!plain.contains("logical counts"));
            let back = CalcResult::from_json(&result.to_json().unwrap()).unwrap();
            assert_eq!(back.resource, result.resource);
        }
    }
}

fn selected_rows() -> Value {
    let mut v = request("direct", false);
    v["task"]["encoding"]["sf_allocation"] = json!({"algorithm_target_ha":100.0,"max_bits":6});
    v["task"]["encoding"]["df_allocation"] = json!({"algorithm_target_ha":100.0,
        "thresholds_ha":[0.0,0.01,1_000_000.0],"min_bits":2,"max_bits":6,
        "min_rotation_bits":3,"max_rotation_bits":5});
    v["task"]["encoding"]["thc"] =
        json!({"rank":3,"objective":"integrals","replacement_target_ha":1e-8});
    v
}

#[test]
fn selected_sf_df_and_thc_rows_are_counted_at_their_final_totals() {
    let mut v = selected_rows();
    v["task"]["encoding"]["parallel_factory"] = json!({"factories":2});
    let result = run(&v);
    let r = result.resource.as_ref().unwrap();
    assert_eq!(
        r.encodings
            .iter()
            .map(|e| e.encoding.as_str())
            .collect::<Vec<_>>(),
        [
            "single-factorization",
            "double-factorization",
            "tensor-hypercontraction"
        ]
    );
    assert!(
        r.encodings[0]
            .allocation
            .as_ref()
            .unwrap()
            .selected
            .is_some()
    );
    assert!(r.df_allocation.as_ref().unwrap().selected.is_some());
    check_rows(&result);
    v["task"]["encoding"]
        .as_object_mut()
        .unwrap()
        .remove("logical_counts");
    let baseline = run(&v);
    assert_eq!(
        serde_json::to_vec(&stripped(&result)).unwrap(),
        serde_json::to_vec(&baseline.resource).unwrap()
    );
}

/// The two wrappers that run the whole job and then add their own records:
/// the counts must already be on the rows they replay and compare.
#[test]
fn optimized_factory_and_joint_decisions_keep_and_replay_the_counted_rows() {
    let mut optimized = request("direct", false);
    optimized["task"]["encoding"]["factory_optimization"] = json!({
        "factories":[1,4],"levels":[1,3],"distances":[3,31],"objective":"qubits"});
    let preparation = json!({"min_root_bits":6,"max_root_bits":7,"min_conditional_bits":6,"max_conditional_bits":7});
    let joint = json!({"mol":{"geom":"H 0 0 0\nH 0 0 0.74"},"method":{"method":"RHF","basis":"STO-3G"},
        "engine":{"fock":"direct","cholesky_threshold":0.01,"stability":{"mode":"off"}},
        "task":{"prop":"resource","encoding":{"joint_allocation":true,"logical_counts":true,
            "sf_allocation":{"algorithm_target_ha":100.0,"min_bits":6,"max_bits":7,"uniform_preparation":preparation},
            "df_allocation":{"algorithm_target_ha":100.0,"thresholds_ha":[0.0,0.04,10.0],"min_bits":6,"max_bits":7,"min_rotation_bits":6,"max_rotation_bits":7,"uniform_preparation":preparation},
            "thc":{"rank":2,"max_iterations":0},
            "thc_allocation":{"algorithm_target_ha":100.0,"coefficient_bits":[6,7],"rotation_bits":[6,7],"preparation_bits":[6,7]}}}});
    for (name, mut v) in [("factory", optimized), ("joint", joint)] {
        let result = run(&v);
        check_rows(&result);
        let r = result.resource.as_ref().unwrap();
        if name == "joint" {
            assert!(r.joint_allocation.is_some());
            assert_eq!(r.encodings.len(), 3);
        } else {
            assert!(r.encodings.iter().all(|e| e.factory_optimization.is_some()));
        }
        let root = std::env::temp_dir().join(format!(
            "qemicore-logical-counts-{name}-{}",
            std::process::id()
        ));
        std::fs::create_dir(&root).unwrap();
        let path = root.join("cache.qdb");
        let mut store = SqliteStore::open(&path).unwrap();
        let first = execute_cached(&Ctx::new(), &spec(&v), Some(&mut store)).unwrap();
        assert_eq!(first.resource, result.resource, "{name}");
        let hit = execute_cached(&Ctx::new(), &spec(&v), Some(&mut store)).unwrap();
        assert!(hit.run.cached, "{name}");
        assert_eq!(hit.resource, result.resource, "{name}");
        drop(store);
        std::fs::remove_file(path).unwrap();
        std::fs::remove_dir(root).unwrap();

        v["task"]["encoding"]
            .as_object_mut()
            .unwrap()
            .remove("logical_counts");
        let baseline = run(&v);
        assert_eq!(
            serde_json::to_vec(&stripped(&result)).unwrap(),
            serde_json::to_vec(&baseline.resource).unwrap(),
            "{name}"
        );
    }
}

#[test]
fn explicit_uniform_preparation_changes_the_rows_the_counts_follow() {
    let mut v = request("dense", false);
    let plain = run(&v);
    v["task"]["encoding"]["uniform_preparation"] = json!({"root_bits":9,"conditional_bits":9});
    let uniform = run(&v);
    check_rows(&plain);
    check_rows(&uniform);
    let totals = |r: &CalcResult| {
        r.resource
            .as_ref()
            .unwrap()
            .encodings
            .iter()
            .map(|e| (e.toffolis, e.logical_qubits))
            .collect::<Vec<_>>()
    };
    // Otherwise this would not show that the counts are attached last.
    assert_ne!(totals(&plain), totals(&uniform));
}

#[test]
fn worker_counts_preserve_every_byte_of_the_example_and_the_three_row_job() {
    for request in vec![example(), spec(&selected_rows())].into_boxed_slice() {
        let baseline = run_spec(&request);
        check_rows(&baseline);
        let expected = serde_json::to_vec(&baseline.resource).unwrap();
        for workers in [1, 2, 8] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(workers)
                .build()
                .unwrap();
            let actual = pool.install(|| run_spec(&request));
            assert_eq!(
                serde_json::to_vec(&actual.resource).unwrap(),
                expected,
                "{workers}"
            );
            assert_eq!(actual.energy, baseline.energy);
        }
    }
    // The documented example is the two-row SF/DF job over all 13 orbitals.
    let result = run_spec(&example());
    let r = result.resource.as_ref().unwrap();
    assert_eq!(
        (r.orbitals, r.system_qubits, r.encodings.len()),
        (13, 26, 2)
    );
}

#[test]
fn retained_interaction_rows_are_counted_and_bound_into_the_result() {
    let mut s = JobSpec::from_toml(include_str!(
        "../../../doc/examples/shared-interaction-active.toml"
    ))
    .unwrap();
    let baseline = run_spec(&s);
    assert!(
        baseline
            .resource
            .as_ref()
            .unwrap()
            .encodings
            .iter()
            .all(|e| e.logical_counts.is_none())
    );
    s.task.encoding = Some(serde_json::from_value(json!({"logical_counts":true})).unwrap());
    let canonical = canonical_spec(&s).unwrap();
    assert_eq!(
        canonical.task.encoding.as_ref().unwrap().logical_counts,
        Some(true)
    );
    let result = run_spec(&s);
    check_rows(&result);
    assert_eq!(result.energy, baseline.energy);
    assert_eq!(
        serde_json::to_vec(&stripped(&result)).unwrap(),
        serde_json::to_vec(&baseline.resource).unwrap()
    );
    // Stored, served, and refused once the counted block is altered.
    let root = std::env::temp_dir().join(format!(
        "qemicore-logical-counts-retained-{}",
        std::process::id()
    ));
    std::fs::create_dir(&root).unwrap();
    let path = root.join("cache.qdb");
    let mut store = SqliteStore::open(&path).unwrap();
    let first = execute_cached(&Ctx::new(), &s, Some(&mut store)).unwrap();
    assert_eq!(first.resource, result.resource);
    let hit = execute_cached(&Ctx::new(), &s, Some(&mut store)).unwrap();
    assert!(hit.run.cached);
    assert_eq!(hit.resource, result.resource);
    for (field, value) in [("/t_count", json!(1)), ("", Value::Null)] {
        let mut tampered = serde_json::to_value(&first).unwrap();
        *tampered
            .pointer_mut(&format!("/resource/encodings/0/logical_counts{field}"))
            .unwrap() = value;
        assert_refresh(&mut store, &s, &first, &tampered, field);
    }
    drop(store);
    std::fs::remove_file(path).unwrap();
    std::fs::remove_dir(root).unwrap();
}

fn enclosed(engine: &Value, encoding: &Value) -> Value {
    json!({"mol":{"geom":"H 0 0 0\nH 0 0 0.74"},"method":{"method":"RHF","basis":"STO-3G"},
        "engine":engine,
        "task":{"prop":"resource","encoding":encoding,
            "active_space":{"selection":"window","electrons":2,"orbitals":2,
                "diagnostic":"enclosed","construction":"enclosed-hermitian"}}})
}

/// Fixed widths, a THC row, a spectral provider and a joint decision: the
/// branches of the two enclosed builders that bind rows before they are counted.
fn enclosed_cases() -> [(&'static str, Value); 4] {
    let cholesky = json!({"fock":"direct","cholesky_threshold":1e-5,"stability":{"mode":"off"}});
    let provider = |interaction: Value| {
        json!({"interaction":interaction,"convergence":1e-10,"max_iterations":256,
            "stability":{"mode":"off"}})
    };
    let preparation = json!({"min_root_bits":7,"max_root_bits":8,
        "min_conditional_bits":7,"max_conditional_bits":8});
    [
        (
            "factors",
            enclosed(
                &cholesky,
                &json!({"logical_counts":true,"coefficient_bits":8,"rotation_bits":8,
                    "df_rotation_precision":true,
                    "uniform_preparation":{"root_bits":8,"conditional_bits":8}}),
            ),
        ),
        (
            "factors-thc",
            enclosed(
                &cholesky,
                &json!({"logical_counts":true,"coefficient_bits":8,"rotation_bits":8,
                    "thc":{"rank":3,"max_iterations":0},"thc_rotation_precision":true}),
            ),
        ),
        (
            "retained",
            enclosed(
                &provider(
                    json!({"kind":"spectral","cholesky_threshold":1e-8,"spectral_threshold":0.02}),
                ),
                &json!({"logical_counts":true}),
            ),
        ),
        (
            "retained-joint",
            enclosed(
                &provider(
                    json!({"kind":"thc","cholesky_threshold":1e-8,"rank":3,"max_iterations":0}),
                ),
                &json!({"logical_counts":true,"coefficient_bits":8,"rotation_bits":8,
                    "joint_allocation":true,
                    "sf_allocation":{"algorithm_target_ha":10000.0,"min_bits":7,"max_bits":8,
                        "uniform_preparation":preparation},
                    "df_allocation":{"algorithm_target_ha":10000.0,"thresholds_ha":[0.0,0.1,1000.0],
                        "min_bits":7,"max_bits":8,"min_rotation_bits":7,"max_rotation_bits":8,
                        "uniform_preparation":preparation},
                    "thc_allocation":{"algorithm_target_ha":10000.0,"coefficient_bits":[7,8],
                        "rotation_bits":[7,8],"preparation_bits":[7,8]}}),
            ),
        ),
    ]
}

/// Enclosed active-space jobs validate their encoding block against their own
/// list of controls, once for Cholesky factors and once for retained
/// providers. Both lists admit the counts, and the block follows the rows
/// after their finite-register certificates, a THC row and a joint decision
/// are bound.
#[test]
fn enclosed_active_space_rows_are_counted_on_the_factor_and_retained_routes() {
    for (name, mut v) in enclosed_cases() {
        let counted = spec(&v);
        assert_eq!(
            canonical_spec(&counted)
                .unwrap()
                .task
                .encoding
                .as_ref()
                .unwrap()
                .logical_counts,
            Some(true),
            "{name}"
        );
        let result = run_spec(&counted);
        let r = result.resource.as_ref().unwrap();
        let bound = r.active_space.as_ref().unwrap().bound.as_ref().unwrap();
        assert_eq!(bound.retained_input.is_some(), name.starts_with("retained"));
        assert_eq!(bound.factor_input.is_some(), name.starts_with("factors"));
        // The single-factorization row carries its enclosed certificate.
        assert!(r.encodings[0].sf_operator_bound.is_some(), "{name}");
        let thc = r
            .encodings
            .iter()
            .find(|e| e.encoding == "tensor-hypercontraction");
        assert_eq!(
            thc.is_some(),
            name.ends_with("thc") || name.ends_with("joint")
        );
        assert!(
            thc.is_none_or(|row| row.thc_operator_bound.is_some()),
            "{name}"
        );
        assert_eq!(r.joint_allocation.is_some(), name.ends_with("joint"));
        check_rows(&result);

        // Whole-job native replay: stored, served, refused once altered.
        let root = std::env::temp_dir().join(format!(
            "qemicore-logical-counts-enclosed-{name}-{}",
            std::process::id()
        ));
        std::fs::create_dir(&root).unwrap();
        let path = root.join("cache.qdb");
        let mut store = SqliteStore::open(&path).unwrap();
        let first = execute_cached(&Ctx::new(), &counted, Some(&mut store)).unwrap();
        assert_eq!(first.resource, result.resource, "{name}");
        let hit = execute_cached(&Ctx::new(), &counted, Some(&mut store)).unwrap();
        assert!(hit.run.cached, "{name}");
        assert_eq!(hit.resource, result.resource, "{name}");
        let mut tampered = serde_json::to_value(&first).unwrap();
        *tampered
            .pointer_mut("/resource/encodings/0/logical_counts/t_count")
            .unwrap() = json!(1);
        assert_refresh(&mut store, &counted, &first, &tampered, name);
        drop(store);
        std::fs::remove_file(path).unwrap();
        std::fs::remove_dir(root).unwrap();

        // An explicit false is the job without the control, here as elsewhere.
        v["task"]["encoding"]["logical_counts"] = json!(false);
        let off = canonical_spec(&spec(&v)).unwrap();
        v["task"]["encoding"]
            .as_object_mut()
            .unwrap()
            .remove("logical_counts");
        assert_eq!(off, canonical_spec(&spec(&v)).unwrap(), "{name}");
        assert!(
            !serde_json::to_string(&off)
                .unwrap()
                .contains("logical_counts")
        );
        let baseline = run(&v);
        assert_eq!(result.energy, baseline.energy, "{name}");
        assert_eq!(
            serde_json::to_vec(&stripped(&result)).unwrap(),
            serde_json::to_vec(&baseline.resource).unwrap(),
            "{name}"
        );
    }
}

/// The automatic family runs every candidate through the same builder; the
/// reported winner must carry the counts like a fixed retained model does.
#[test]
fn automatic_family_winner_rows_are_counted() {
    let mut s = JobSpec::from_toml(include_str!(
        "../../../doc/examples/shared-interaction-family.toml"
    ))
    .unwrap();
    let baseline = run_spec(&s);
    s.task.encoding = Some(serde_json::from_value(json!({"logical_counts":true})).unwrap());
    let result = run_spec(&s);
    check_rows(&result);
    assert_eq!(result.energy, baseline.energy);
    assert_eq!(
        serde_json::to_vec(&stripped(&result)).unwrap(),
        serde_json::to_vec(&baseline.resource).unwrap()
    );
}

#[test]
fn cache_recomputes_every_count_and_refuses_missing_or_unrequested_blocks() {
    let root = std::env::temp_dir().join(format!(
        "qemicore-logical-counts-cache-{}",
        std::process::id()
    ));
    std::fs::create_dir(&root).unwrap();
    let path = root.join("cache.qdb");
    let mut store = SqliteStore::open(&path).unwrap();
    let v = request("dense", false);
    let request = spec(&v);
    let first = execute_cached(&Ctx::new(), &request, Some(&mut store)).unwrap();
    check_rows(&first);
    let hit = execute_cached(&Ctx::new(), &request, Some(&mut store)).unwrap();
    assert!(hit.run.cached);
    assert_eq!(first.resource, hit.resource);
    let block = "/resource/encodings/0/logical_counts";
    for (field, value) in [
        ("", Value::Null),
        ("/system_qubits", json!(2)),
        ("/ancilla_qubits", json!(0)),
        ("/logical_qubits", json!(1)),
        ("/toffolis", json!(0)),
        ("/t_count", json!(0)),
        ("/t_depth_serial", json!(1)),
        ("/width_layer_count", json!(1)),
        ("/model", json!("obsolete model")),
        ("/azure/counts/numQubits", json!(1)),
        ("/azure/counts/tCount", json!(4)),
        ("/azure/counts/rotationCount", json!(1)),
        ("/azure/counts/rotationDepth", json!(1)),
        ("/azure/counts/cczCount", json!(0)),
        ("/azure/counts/ccixCount", json!(1)),
        ("/azure/omitted", json!([])),
        ("/azure/key_names", json!("another release")),
        ("/azure/layout_qubits", json!(0)),
        ("/azure/logical_time_steps_lower", json!(0)),
        ("/azure/t_states", json!(0)),
    ] {
        let mut tampered = serde_json::to_value(&first).unwrap();
        *tampered.pointer_mut(&format!("{block}{field}")).unwrap() = value;
        assert_refresh(&mut store, &request, &first, &tampered, field);
    }
    // The second row is guarded as well as the first.
    let mut tampered = serde_json::to_value(&first).unwrap();
    *tampered
        .pointer_mut("/resource/encodings/1/logical_counts/t_count")
        .unwrap() = json!(1);
    assert_refresh(&mut store, &request, &first, &tampered, "row 1");

    // A document carrying counts nobody asked for is not this job's answer.
    let mut without = v.clone();
    without["task"]["encoding"]
        .as_object_mut()
        .unwrap()
        .remove("logical_counts");
    let plain_request = spec(&without);
    let plain = execute_cached(&Ctx::new(), &plain_request, Some(&mut store)).unwrap();
    assert!(!plain.run.cached);
    let mut carried = serde_json::to_value(&plain).unwrap();
    carried["resource"]["encodings"][0]["logical_counts"] =
        serde_json::to_value(&first).unwrap()["resource"]["encodings"][0]["logical_counts"].clone();
    assert_refresh(&mut store, &plain_request, &plain, &carried, "unrequested");
    drop(store);
    std::fs::remove_file(path).unwrap();
    std::fs::remove_dir(root).unwrap();
}

fn assert_refresh(
    store: &mut SqliteStore,
    request: &JobSpec,
    expected: &CalcResult,
    tampered: &Value,
    field: &str,
) {
    let stale = CalcResult::from_json(&tampered.to_string()).unwrap();
    store
        .record(&CacheKey::of(request).unwrap(), &stale, None)
        .unwrap();
    let fresh = execute_cached(&Ctx::new(), request, Some(store)).unwrap();
    assert!(!fresh.run.cached, "{field}");
    assert_eq!(fresh.resource, expected.resource, "{field}");
}

#[test]
fn ecp_and_x2c_resource_routes_refuse_the_control_by_name() {
    let example = |text: &str| serde_json::from_str::<Value>(text).unwrap();
    // The plain and the enclosed example of each route.
    for (route, mut v) in [
        (
            "paired ECP",
            example(include_str!("../../../doc/examples/ecp-nah-resource.json")),
        ),
        (
            "paired ECP",
            example(include_str!(
                "../../../doc/examples/ecp-na-enclosed-resource.json"
            )),
        ),
        (
            "X2C",
            example(include_str!("../../../doc/examples/x2c-heh-resource.json")),
        ),
        (
            "X2C",
            example(include_str!(
                "../../../doc/examples/x2c-lih-enclosed-resource.json"
            )),
        ),
    ] {
        // Accepted as written, and an explicit false is that same job.
        let written = canonical_spec(&spec(&v)).unwrap();
        if v["task"]["encoding"].is_null() {
            v["task"]["encoding"] = json!({});
        }
        v["task"]["encoding"]["logical_counts"] = json!(false);
        let off = canonical_spec(&spec(&v)).unwrap();
        assert_eq!(off, written, "{route}");
        assert_eq!(off.task.encoding.as_ref().unwrap().logical_counts, None);
        assert_eq!(
            CacheKey::of(&spec(&v)).unwrap(),
            CacheKey::of(&written).unwrap(),
            "{route}"
        );

        v["task"]["encoding"]["logical_counts"] = json!(true);
        for attempt in [
            canonical_spec(&spec(&v)).map(|_| ()),
            execute(&Ctx::new(), &spec(&v)).map(|_| ()),
            execute_cached(&Ctx::new(), &spec(&v), None).map(|_| ()),
        ] {
            match attempt {
                Err(QError::InvalidInput { field, message }) => {
                    assert_eq!(field, "task.encoding.logical_counts", "{route}");
                    assert!(
                        message.contains(&format!("not integrated on {route} resource rows")),
                        "{message}"
                    );
                }
                other => panic!("{route}: {other:?}"),
            }
        }
    }
}

/// Off the resource property there are no rows at all, on any route: the
/// control is refused with its block instead of riding along unused.
#[test]
fn jobs_without_resource_rows_refuse_the_control_on_every_route() {
    let mut ecp: Value =
        serde_json::from_str(include_str!("../../../doc/examples/ecp-nah-resource.json")).unwrap();
    let mut x2c: Value =
        serde_json::from_str(include_str!("../../../doc/examples/x2c-heh-resource.json")).unwrap();
    for v in [&mut ecp, &mut x2c] {
        v["task"] = json!({"prop":"energy","encoding":{"logical_counts":true}});
        v["engine"]
            .as_object_mut()
            .unwrap()
            .remove("cholesky_threshold");
    }
    let mut retained = JobSpec::from_toml(include_str!(
        "../../../doc/examples/shared-interaction-active.toml"
    ))
    .unwrap();
    retained.task.prop = "energy".into();
    retained.task.precision = None;
    retained.task.active_space = None;
    retained.task.encoding = Some(serde_json::from_value(json!({"logical_counts":true})).unwrap());
    let mut periodic =
        JobSpec::from_toml(include_str!("../../../doc/examples/periodic-density.toml")).unwrap();
    periodic.task.encoding = retained.task.encoding.clone();
    let refused = |refusal: &str, s: &JobSpec| {
        match canonical_spec(s) {
            Err(QError::InvalidInput { field, .. }) => assert_eq!(field, refusal),
            Err(QError::Unsupported { what, .. }) => {
                assert_eq!(refusal, "unsupported");
                assert!(what.contains("periodic jobs support only"), "{what}");
            }
            other => panic!("{refusal}: {other:?}"),
        }
        assert!(execute(&Ctx::new(), s).is_err(), "{refusal}");
    };
    refused("ecp.request", &spec(&ecp));
    refused("x2c.request", &spec(&x2c));
    refused("engine.interaction", &retained);
    refused("unsupported", &periodic);
}

#[test]
fn capabilities_state_the_routes_the_pin_and_what_is_not_claimed() {
    let cap = qemicore_workflow::capabilities_document().unwrap();
    let c = &cap["resource_encoding"]["logical_counts"];
    assert_eq!(c["request"], "task.encoding.logical_counts");
    assert_eq!(c["path"], "resource.encodings[].logical_counts");
    assert_eq!(c["default"], false);
    assert_eq!(c["model"], qemicore_resource::counts::METHOD);
    assert_eq!(
        c["routes"],
        json!({"ordinary":true,"retained_interaction":true,"enclosed_active_space":true,
            "ecp":false,"x2c":false})
    );
    assert_eq!(c["refused_at"], "task.encoding.logical_counts");
    // The enclosed route's own list of admitted controls names it too.
    let listed = &cap["active_bound"]["factorized"]["encoding_controls"];
    assert!(
        listed
            .as_array()
            .is_some_and(|controls| controls.contains(&json!("logical_counts"))),
        "{listed}"
    );
    assert_eq!(c["t_depth"]["compiled"], false);
    assert_eq!(c["t_depth"]["lower_bound"], false);
    assert_eq!(c["t_count"]["t_per_toffoli"], 4);
    assert_eq!(
        c["azure"]["key_names"],
        qemicore_resource::counts::AZURE_KEY_NAMES
    );
    assert_eq!(c["azure"]["key_names_verified_against_release"], false);
    assert_eq!(c["azure"]["omitted_keys"], json!(["measurementCount"]));
    assert_eq!(c["azure"]["estimator_run"], false);
    assert_eq!(c["azure"]["estimator_compared"], false);
    // The advertised key list is the one a result actually serializes.
    let counts = qemicore_resource::counts::analyze(7, 10, 4).unwrap();
    let serialized = serde_json::to_value(counts.azure.counts).unwrap();
    let mut keys: Vec<&str> = serialized
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect();
    let mut advertised: Vec<&str> = c["azure"]["keys"]
        .as_array()
        .unwrap()
        .iter()
        .map(|k| k.as_str().unwrap())
        .collect();
    keys.sort_unstable();
    advertised.sort_unstable();
    assert_eq!(keys, advertised);
}
