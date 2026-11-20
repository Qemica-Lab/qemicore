//! The generated JSON Schema describes the documents the engine actually reads
//! and writes.
//!
//! Real documents only: the time-capsule archive's requests and results (each
//! written by the engine at release), every job example in `doc/examples`, the
//! graph documents the CLI tests run (`cli/qemicore-cli/tests/graph.rs`), and
//! the documents a current `qemicore run`/`plan`/`graph` wrote for the Python
//! fixtures. Each is checked twice — the document as stored, and the document
//! after a parse-and-reserialize through the Rust type, which is what the
//! engine writes today — against the matching contract, with every key the
//! document carries required to be described by the schema.
//!
//! The validator is `py_models_gen::validate`, which refuses any schema keyword
//! it does not implement, so a pass here cannot come from a skipped keyword.
//! The tests at the bottom show it rejecting what it should.

use std::path::{Path, PathBuf};

use py_models_gen::schema::{Contract, document};
use py_models_gen::validate::{Options, validate};
use qemicore_common::schema::graph::{GraphPlan, GraphResult, GraphSpec};
use qemicore_common::schema::job::JobSpec;
use qemicore_common::schema::plan::PlanDocument;
use qemicore_common::schema::result::CalcResult;
use serde_json::{Value, json};

const STRICT: Options = Options { strict_keys: true };

fn root() -> PathBuf {
    py_models_gen::default_root()
}

fn fixtures() -> PathBuf {
    root().join("bindings/qemicore-py/python/tests/fixtures")
}

fn read(path: &Path) -> String {
    std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

fn json_file(path: &Path) -> Value {
    serde_json::from_str(&read(path)).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

fn assert_valid(bundle: &Value, root: &str, value: &Value, label: &str) {
    let errors = validate(bundle, root, value, STRICT);
    assert!(
        errors.is_empty(),
        "{label} does not fit `{root}`:\n{}",
        errors
            .iter()
            .take(20)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n")
    );
}

fn capsule_records() -> Vec<(String, Value)> {
    let archive = root().join("tests/fixtures/capsule/archive");
    let mut records = Vec::new();
    for release in std::fs::read_dir(&archive).expect("capsule archive") {
        for platform in std::fs::read_dir(release.unwrap().path()).unwrap() {
            for entry in std::fs::read_dir(platform.unwrap().path()).unwrap() {
                let path = entry.unwrap().path();
                let record = json_file(&path);
                if record.get("request").is_some() {
                    let name = path.file_name().unwrap().to_string_lossy().into_owned();
                    records.push((name, record));
                }
            }
        }
    }
    records.sort_by(|a, b| a.0.cmp(&b.0));
    records
}

#[test]
fn every_capsule_request_and_result_fits_the_schema() {
    let de = document(Contract::Deserialize);
    let ser = document(Contract::Serialize);
    let records = capsule_records();
    assert!(records.len() >= 10, "the capsule archive holds ten records");
    for (name, record) in &records {
        let request = &record["request"];
        let result = &record["result"];
        assert_valid(&de, "JobSpec", request, &format!("{name} request"));
        assert_valid(&ser, "CalcResult", result, &format!("{name} result"));
        // And as today's engine writes the same documents.
        let spec = JobSpec::from_json(&request.to_string()).unwrap();
        let spec: Value = serde_json::from_str(&spec.to_json().unwrap()).unwrap();
        assert_valid(
            &ser,
            "JobSpec",
            &spec,
            &format!("{name} request, rewritten"),
        );
        let parsed = CalcResult::from_json(&result.to_string()).unwrap();
        let rewritten: Value = serde_json::from_str(&parsed.to_json().unwrap()).unwrap();
        assert_valid(
            &ser,
            "CalcResult",
            &rewritten,
            &format!("{name} result, rewritten"),
        );
    }
}

#[test]
fn every_job_example_fits_the_schema() {
    let de = document(Contract::Deserialize);
    let ser = document(Contract::Serialize);
    let mut count = 0;
    let mut paths: Vec<PathBuf> = std::fs::read_dir(root().join("doc/examples"))
        .unwrap()
        .map(|e| e.unwrap().path())
        .collect();
    paths.sort();
    for path in paths {
        let label = path.display().to_string();
        let text = read(&path);
        let spec = match path.extension().and_then(|e| e.to_str()) {
            Some("json") => {
                // The hand-written JSON, as the deserialize contract reads it.
                assert_valid(
                    &de,
                    "JobSpec",
                    &serde_json::from_str(&text).unwrap(),
                    &label,
                );
                JobSpec::from_json(&text)
            }
            Some("toml") => JobSpec::from_toml(&text),
            _ => continue,
        }
        .unwrap_or_else(|e| panic!("{label}: {e}"));
        let written: Value = serde_json::from_str(&spec.to_json().unwrap()).unwrap();
        assert_valid(&ser, "JobSpec", &written, &format!("{label}, as written"));
        assert_valid(&de, "JobSpec", &written, &format!("{label}, read back"));
        count += 1;
    }
    assert!(count >= 80, "doc/examples holds {count} job documents");
}

#[test]
fn the_fixture_results_plans_and_graphs_fit_the_schema() {
    let de = document(Contract::Deserialize);
    let ser = document(Contract::Serialize);
    let dir = fixtures();
    for name in ["h2-mp2", "h2o-frequencies", "unknown-basis"] {
        let request = json_file(&dir.join(format!("{name}.request.json")));
        assert_valid(&de, "JobSpec", &request, name);
        let result = json_file(&dir.join(format!("{name}.result.json")));
        assert_valid(&ser, "CalcResult", &result, name);
        // A current document: the Rust type reads it and writes it back unchanged.
        let parsed = CalcResult::from_json(&result.to_string()).unwrap();
        assert_eq!(serde_json::to_value(&parsed).unwrap(), result, "{name}");
    }
    // `qemicore plan` prints a `PlanDocument` with one key spliced in after
    // serialization: `uncertainty_report`, a `qemicore-workflow` type that
    // `qemicore-common` cannot describe. It is the one key of any fixture the
    // schema does not cover, and this pins that it stays the only one.
    let mut plan = json_file(&dir.join("h2-mp2.plan.json"));
    let errors = validate(&ser, "PlanDocument", &plan, STRICT);
    assert_eq!(
        errors,
        ["/uncertainty_report: key not described by the schema"],
        "the plan's only undescribed key"
    );
    plan.as_object_mut().unwrap().remove("uncertainty_report");
    assert_valid(&ser, "PlanDocument", &plan, "plan");
    let parsed: PlanDocument = serde_json::from_value(plan.clone()).unwrap();
    assert_eq!(serde_json::to_value(&parsed).unwrap(), plan);

    for name in ["chain", "network"] {
        let spec = GraphSpec::from_toml(&read(&dir.join(format!("{name}.graph.toml")))).unwrap();
        let spec: Value = serde_json::from_str(&spec.to_json().unwrap()).unwrap();
        assert_valid(&ser, "GraphSpec", &spec, name);
        assert_valid(&de, "GraphSpec", &spec, name);
        let result = json_file(&dir.join(format!("{name}.graph-result.json")));
        assert_valid(&ser, "GraphResult", &result, name);
        let parsed = GraphResult::from_json(&result.to_string()).unwrap();
        assert_eq!(serde_json::to_value(&parsed).unwrap(), result, "{name}");
    }
    let graph_plan = json_file(&dir.join("chain.graph-plan.json"));
    assert_valid(&ser, "GraphPlan", &graph_plan, "graph plan");
    let parsed: GraphPlan = serde_json::from_value(graph_plan.clone()).unwrap();
    assert_eq!(serde_json::to_value(&parsed).unwrap(), graph_plan);
}

#[test]
fn a_document_built_in_rust_fits_the_schema() {
    // The failure document the bindings build when a request is refused before
    // it runs: NaN energies written as `null`, the case `nan_on_null` exists for.
    let ser = document(Contract::Serialize);
    let spec = JobSpec::from_json(&read(&fixtures().join("h2-mp2.request.json"))).unwrap();
    let run = qemicore_common::schema::result::RunInfo {
        id: "00000000".into(),
        cached: false,
        version: "0.1.0".into(),
        numerical_convention: None,
        engine: "native-md".into(),
        wall_seconds: 0.0,
        determinism: "strong/fp64".into(),
        memory_limit_bytes: 0,
        intent: None,
        experiment: None,
        distributed: None,
        files: Vec::new(),
    };
    let failed = CalcResult::failed(
        run,
        String::new(),
        qemicore_common::QError::Unsupported {
            what: "a test".into(),
            hint: None,
        },
    );
    let value = serde_json::to_value(&failed).unwrap();
    assert!(value["energy"]["total"].is_null());
    assert_valid(&ser, "CalcResult", &value, "failed document");
    let spec = serde_json::to_value(&spec).unwrap();
    assert_valid(&ser, "JobSpec", &spec, "spec");
}

#[test]
fn the_contracts_differ_where_serde_defaults_differ() {
    // `method.basis` has a serde default: a reader may omit it, the engine
    // always writes it. The two schemas must say exactly that.
    let de = document(Contract::Deserialize);
    let ser = document(Contract::Serialize);
    let required = |bundle: &Value| bundle["$defs"]["MethodSpec"]["required"].clone();
    assert_eq!(required(&de), json!(null));
    assert_eq!(required(&ser), json!(["method", "basis"]));
    assert_eq!(
        de["$defs"]["MethodSpec"]["properties"]["basis"]["default"],
        "STO-3G"
    );
    // And a field skipped when empty is optional on both sides.
    let job_required = ser["$defs"]["JobSpec"]["required"].as_array().unwrap();
    assert!(!job_required.iter().any(|k| k == "engine"));
}

#[test]
fn serde_renames_tags_and_flattening_reach_the_schema() {
    let ser = document(Contract::Serialize);
    let defs = &ser["$defs"];
    // `#[serde(rename = "SCF_NO_CONV")]` on an internally tagged error.
    let codes: Vec<&str> = defs["QError"]["oneOf"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v["properties"]["code"]["const"].as_str().unwrap())
        .collect();
    assert!(codes.contains(&"SCF_NO_CONV") && codes.contains(&"INVALID_INPUT"));
    // `#[serde(flatten)]` of a boxed block into a `status`-tagged variant.
    let computed = &defs["RespResult"]["oneOf"][0];
    assert_eq!(computed["properties"]["status"]["const"], "computed");
    assert!(computed["properties"].get("stage_one").is_some());
    // `deny_unknown_fields` is `additionalProperties: false`; its absence is open.
    assert_eq!(defs["MethodSpec"]["additionalProperties"], false);
    assert!(defs["CalcResult"].get("additionalProperties").is_none());
    // Module-qualified names instead of schemars' `Info2`, `Info3` ….
    assert!(defs.get("ThcAllocationInfo").is_some());
    assert!(defs.as_object().unwrap().keys().all(|k| {
        let base = k.trim_end_matches(|c: char| c.is_ascii_digit());
        base == k || !defs.as_object().unwrap().contains_key(base)
    }));
}

// ── The validator rejects what it should ─────────────────────────────────────

fn h2_result() -> Value {
    json_file(&fixtures().join("h2-mp2.result.json"))
}

fn errors_for(root: &str, value: &Value) -> Vec<String> {
    validate(&document(Contract::Serialize), root, value, STRICT)
}

#[test]
fn a_missing_required_key_is_rejected() {
    let mut result = h2_result();
    result["energy"].as_object_mut().unwrap().remove("scf");
    let errors = errors_for("CalcResult", &result);
    assert!(
        errors
            .iter()
            .any(|e| e.contains("/energy: missing required key `scf`")),
        "{errors:?}"
    );
}

#[test]
fn a_wrong_type_is_rejected() {
    let mut result = h2_result();
    result["energy"]["total"] = json!("-1.14");
    assert!(!errors_for("CalcResult", &result).is_empty());
    let mut result = h2_result();
    result["diag"]["iterations"] = json!(5.0);
    assert!(
        !errors_for("CalcResult", &result).is_empty(),
        "5.0 is not an integer"
    );
    let mut result = h2_result();
    result["diag"]["iterations"] = json!(-1);
    assert!(
        !errors_for("CalcResult", &result).is_empty(),
        "a usize is not negative"
    );
}

#[test]
fn an_unknown_key_is_rejected_open_or_closed() {
    let mut spec = json_file(&fixtures().join("h2-mp2.request.json"));
    spec["method"]["bassis"] = json!("STO-3G");
    let closed = validate(
        &document(Contract::Deserialize),
        "JobSpec",
        &spec,
        Options::default(),
    );
    assert!(!closed.is_empty(), "MethodSpec denies unknown fields");
    let mut result = h2_result();
    result["surplus"] = json!(1);
    assert!(
        validate(
            &document(Contract::Serialize),
            "CalcResult",
            &result,
            Options::default()
        )
        .is_empty(),
        "CalcResult is open in JSON Schema terms"
    );
    assert!(
        errors_for("CalcResult", &result)
            .iter()
            .any(|e| e.contains("/surplus: key not described")),
        "strict keys catch an undescribed key on an open type"
    );
}

#[test]
fn an_unknown_tag_is_rejected() {
    let mut result = json_file(&fixtures().join("unknown-basis.result.json"));
    result["error"]["code"] = json!("NOT_A_CODE");
    assert!(!errors_for("CalcResult", &result).is_empty());
}

#[test]
fn an_unimplemented_keyword_is_refused_not_skipped() {
    let bundle = json!({"$defs": {"T": {"type": "string", "contentEncoding": "base64"}}});
    let errors = validate(&bundle, "T", &json!("x"), STRICT);
    assert!(
        errors
            .iter()
            .any(|e| e.contains("`contentEncoding` is not implemented")),
        "{errors:?}"
    );
}
