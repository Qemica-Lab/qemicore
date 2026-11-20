//! Standalone THC allocation publication and full-native audit contracts.
use qemicore::{
    common::schema::{job::JobSpec, result::CalcResult, thc_allocation::Report},
    workflow::store::{CacheKey, ResultStore, SqliteStore},
};
use serde_json::{Value, json};
use std::{
    fs,
    path::PathBuf,
    process::{Command, Output},
};

struct Harness(PathBuf, u64);
impl Harness {
    fn new(label: &str) -> Self {
        let path = std::env::temp_dir().join(format!(
            "qemicore-thc-allocation-cli-{}-{label}",
            std::process::id()
        ));
        fs::create_dir(&path).unwrap();
        Self(path, 4)
    }
    fn write(&self, value: &Value) -> JobSpec {
        let spec = JobSpec::from_json(&value.to_string()).unwrap();
        fs::write(self.0.join("request.json"), value.to_string()).unwrap();
        fs::write(self.0.join("request.toml"), spec.to_toml().unwrap()).unwrap();
        spec
    }
    fn command(&self, workers: &str) -> Command {
        let mut command = Command::new(env!("CARGO_BIN_EXE_qemicore"));
        command
            .current_dir(&self.0)
            .env_clear()
            .env("PATH", "")
            .env("RAYON_NUM_THREADS", workers);
        command
    }
    fn invoke(&self, extension: &str, workers: &str) -> Output {
        self.command(workers)
            .args([
                "run",
                "--request",
                &format!("request.{extension}"),
                "--output",
                "result.json",
                "--report",
                "report.md",
                "--store",
                "cache.qdb",
                "--verify-cache",
                "--memory-gib",
                &self.1.to_string(),
            ])
            .output()
            .unwrap()
    }
    fn result(&self) -> CalcResult {
        CalcResult::from_json(&fs::read_to_string(self.0.join("result.json")).unwrap()).unwrap()
    }
    fn run(&self, extension: &str, workers: &str) -> CalcResult {
        let done = self.invoke(extension, workers);
        assert!(done.status.success(), "{done:?}");
        self.result()
    }
    fn replay(&self, value: &Value) -> CalcResult {
        self.write(value);
        let first = self.run("json", "1");
        for (extension, workers) in [("json", "2"), ("toml", "8")] {
            let next = self.run(extension, workers);
            assert_eq!(next.run.id, first.run.id);
            assert_eq!(next.resource, first.resource);
            assert_eq!(next.energy, first.energy);
            assert_eq!(next.factorization, first.factorization);
            assert_eq!(
                serde_json::to_value(next.cache_audit).unwrap()["outcome"],
                "matched"
            );
        }
        assert!(
            fs::read_to_string(self.0.join("report.md"))
                .unwrap()
                .contains("THC algorithmic allocation")
        );
        first
    }
}
impl Drop for Harness {
    fn drop(&mut self) {
        for entry in fs::read_dir(&self.0).unwrap() {
            fs::remove_file(entry.unwrap().path()).unwrap();
        }
        fs::remove_dir(&self.0).unwrap();
    }
}

fn request(kind: &str) -> Value {
    let mut value = json!({"mol":{"geom":"H 0 0 0\nH 0 0 0.74"},"method":{"method":"RHF","basis":"STO-3G"},
        "engine":{"fock":"direct","cholesky_threshold":0.01,"stability":{"mode":"off"}},
        "task":{"prop":"resource","encoding":{"thc":{"rank":2,"max_iterations":0},
            "parallel_factory":{"factories":2},
            "thc_allocation":{"algorithm_target_ha":100.0,"coefficient_bits":[6,7],"rotation_bits":[6,7],"preparation_bits":[6,7]}}}});
    if kind == "family" {
        value["task"]["encoding"]["thc_allocation"]["rank_window"] = json!([2, 3]);
    } else if kind == "retained" || kind == "automatic" {
        value["engine"].as_object_mut().unwrap().remove("fock");
        value["engine"]
            .as_object_mut()
            .unwrap()
            .remove("cholesky_threshold");
        value["task"]["encoding"]
            .as_object_mut()
            .unwrap()
            .remove("thc");
        value["engine"]["interaction"] = if kind == "retained" {
            json!({"kind":"thc","rank":3,"cholesky_threshold":0.01,"max_iterations":0})
        } else {
            json!({"kind":"automatic","family":{"cholesky_threshold":1e-12,"replacement_target_ha":100.0,"objective":"logical_toffolis","candidates":[{"kind":"thc","rank":2},{"kind":"thc","rank":3}],"thc":{"objective":"factors","max_iterations":0}}})
        };
    }
    value
}

fn row(result: &CalcResult) -> &qemicore::common::schema::result::EncodingInfo {
    result
        .resource
        .as_ref()
        .unwrap()
        .encodings
        .iter()
        .find(|r| r.encoding == "tensor-hypercontraction")
        .unwrap()
}

#[test]
fn standalone_fixed_family_retained_and_automatic_jobs_replay_json_toml_and_workers() {
    for kind in ["fixed", "family", "retained", "automatic"] {
        let harness = Harness::new(kind);
        let first = harness.replay(&request(kind));
        let row = row(&first);
        let (info, selected) = row.thc_allocation.as_ref().unwrap().selected().unwrap();
        assert_eq!(info.candidates.len(), 8);
        assert_eq!(row.rank, info.rank);
        assert_eq!(row.coefficient_bits, Some(selected.bits[0]));
        assert_eq!(row.rotation_bits, Some(selected.bits[1]));
        assert_eq!(row.preparation_rotation_bits, Some(selected.bits[2]));
        assert!(selected.non_qpe_bound + selected.qpe_precision.unwrap() <= info.settings.target);
        assert!(row.parallel_factory.is_some());
        if kind == "retained" || kind == "automatic" {
            assert!(row.thc_fit.is_none());
        }
        if kind == "family" {
            let Report::Family { history } = row.thc_allocation.as_ref().unwrap() else {
                panic!("family history")
            };
            assert_eq!(history.ranks.len(), 2);
        }
    }
}

#[test]
fn standalone_exhaustion_and_conflicting_controls_remain_explicit() {
    let harness = Harness::new("refusals");
    let mut value = request("family");
    value["task"]["encoding"]["thc_allocation"]["algorithm_target_ha"] = json!(1e-30);
    let failed_search = harness.replay(&value);
    assert!(
        row(&failed_search)
            .thc_allocation
            .as_ref()
            .unwrap()
            .selected()
            .is_none()
    );
    assert!(
        failed_search
            .warnings
            .iter()
            .any(|w| w.code == "THC_ALLOCATION_TARGET_NOT_REACHED")
    );
    for case in 0..4 {
        let mut value = request(if case == 3 { "retained" } else { "family" });
        let encoding = &mut value["task"]["encoding"];
        match case {
            0 => encoding["thc_rotation_precision"] = json!(false),
            1 => encoding["thc_preparation_bits"] = json!(7),
            2 => encoding["thc_allocation"]["coefficient_bits"] = json!([0, 64]),
            _ => encoding["thc_allocation"]["rank_window"] = json!([2, 3]),
        }
        harness.write(&value);
        let refused = harness.invoke("json", "2");
        assert_eq!(refused.status.code(), Some(2), "case {case}: {refused:?}");
        let failed = harness.result();
        assert_eq!(failed.error.as_ref().unwrap().code(), "INVALID_INPUT");
        assert!(failed.resource.is_none());
    }
}

#[test]
fn standalone_audit_rejects_unselected_history_mutation_and_preserves_evidence() {
    let harness = Harness::new("mutation");
    let spec = harness.write(&request("family"));
    let first = harness.run("json", "1");
    let key = CacheKey::of(&spec).unwrap();
    let path = harness.0.join("cache.qdb");
    let evidence = {
        let mut store = SqliteStore::open(&path).unwrap();
        let mut changed = store.lookup(&key).unwrap().unwrap();
        let e = changed
            .resource
            .as_mut()
            .unwrap()
            .encodings
            .iter_mut()
            .find(|e| e.thc_allocation.is_some())
            .unwrap();
        let Report::Family { history } = e.thc_allocation.as_mut().unwrap() else {
            panic!("family history")
        };
        let (rank, width) = history.selected.unwrap();
        let other = (width + 1) % history.ranks[rank].allocation.candidates.len();
        history.ranks[rank].allocation.candidates[other].coefficient_bound += 1.0;
        store.record(&key, &changed, None).unwrap();
        store.lookup(&key).unwrap().unwrap().to_json().unwrap()
    };
    let done = harness.invoke("toml", "8");
    assert_eq!(done.status.code(), Some(20), "{done:?}");
    let failed = harness.result();
    assert_eq!(failed.error.as_ref().unwrap().code(), "NUMERIC");
    assert_eq!(failed.resource, first.resource);
    assert_eq!(
        SqliteStore::open(&path)
            .unwrap()
            .lookup(&key)
            .unwrap()
            .unwrap()
            .to_json()
            .unwrap(),
        evidence
    );
}

#[test]
fn standalone_capabilities_disclose_scope_and_external_independence() {
    let harness = Harness::new("capabilities");
    let done = harness.command("2").arg("capabilities").output().unwrap();
    assert!(done.status.success(), "{done:?}");
    let capabilities: Value = serde_json::from_slice(&done.stdout).unwrap();
    let allocation = &capabilities["resource_encoding"]["thc_allocation"];
    assert_eq!(allocation["external_runtime"], false);
    assert_eq!(allocation["physical_accuracy_certified"], false);
    assert_eq!(allocation["verification_in_progress"], false);
    assert!(
        allocation["cache_policy"]
            .as_str()
            .unwrap()
            .contains("complete native recomputation")
    );
    let joint = &capabilities["resource_encoding"]["joint_allocation"];
    assert_eq!(joint["external_runtime"], false);
    assert_eq!(joint["physical_accuracy_certified"], false);
    assert_eq!(joint["verification_in_progress"], false);
    assert_eq!(joint["default"], false);
}

#[test]
fn standalone_joint_decisions_replay_json_toml_workers_and_reject_corrupted_winners() {
    for kind in ["family", "retained", "automatic"] {
        let mut harness = Harness::new(&format!("joint-{kind}"));
        // Complete simultaneous histories and exact cache owners are admitted
        // conservatively; the workflow tests separately pin exact/short limits.
        harness.1 = 16;
        let mut value = request(kind);
        let encoding = &mut value["task"]["encoding"];
        encoding["joint_allocation"] = json!(true);
        let preparation = json!({"min_root_bits":6,"max_root_bits":7,"min_conditional_bits":6,"max_conditional_bits":7});
        encoding["sf_allocation"] = json!({"algorithm_target_ha":100.0,"min_bits":6,"max_bits":7,"uniform_preparation":preparation});
        encoding["df_allocation"] = json!({"algorithm_target_ha":100.0,"thresholds_ha":[0.0,0.04,10.0],"min_bits":6,"max_bits":7,"min_rotation_bits":6,"max_rotation_bits":7,"uniform_preparation":preparation});
        let first = harness.replay(&value);
        let joint = first
            .resource
            .as_ref()
            .unwrap()
            .joint_allocation
            .as_ref()
            .unwrap();
        assert_eq!(joint.families.len(), 3);
        assert!(joint.selected.is_some());
        assert!(
            fs::read_to_string(harness.0.join("report.md"))
                .unwrap()
                .contains("Joint allocation")
        );
        let spec = JobSpec::from_json(&value.to_string()).unwrap();
        let key = CacheKey::of(&spec).unwrap();
        let path = harness.0.join("cache.qdb");
        let mut bad = first.clone();
        bad.resource
            .as_mut()
            .unwrap()
            .joint_allocation
            .as_mut()
            .unwrap()
            .selected = None;
        SqliteStore::open(&path)
            .unwrap()
            .record(&key, &bad, None)
            .unwrap();
        let done = harness.invoke("toml", "8");
        assert_eq!(done.status.code(), Some(20), "{done:?}");
        assert_eq!(harness.result().resource, first.resource);
        assert_eq!(
            SqliteStore::open(&path)
                .unwrap()
                .lookup(&key)
                .unwrap()
                .unwrap()
                .resource,
            bad.resource
        );
    }
}
