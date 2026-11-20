//! Explicit native benchmark transfer never certifies new-job coverage.
use qemicore_common::{
    Result,
    ctx::{Ctx, Detail, Progress, ProgressSink},
    schema::{
        error_term::{CalibrationStatus, ConfidenceBasis, TermKind},
        job::JobSpec,
        result::{CalcResult, Status},
    },
};
use qemicore_workflow::{
    execute, plan,
    store::{CacheKey, ResultStore, SqliteStore, execute_cached},
};
use serde_json::{Value, json};
use std::{cell::Cell, path::Path, sync::Arc};

fn job() -> JobSpec {
    let artifact: Value =
        serde_json::from_str(include_str!("../fixtures/split-calibration-synthetic.json")).unwrap();
    serde_json::from_value(json!({
        "mol":{"geom":"H 0 0 0\nH 0 0 0.74"},
        "method":{"method":"RHF","basis":"STO-3G"},
        "engine":{"stability":{"mode":"off"}},
        "task":{"split_calibration":{"artifact":artifact}}
    }))
    .unwrap()
}

#[test]
fn seven_native_energy_variants_transfer_only_the_method_term_with_exact_plan_admission() {
    for (method, functional, mult, geom, model) in [
        ("HF", "", 1, "H 0 0 0\nH 0 0 0.74", "RHF"),
        ("UHF", "", 2, "H 0 0 0", "UHF"),
        ("ROHF", "", 2, "Li 0 0 0", "ROHF"),
        ("RHF", "PBE", 1, "H 0 0 0\nH 0 0 0.74", "RKS-PBE"),
        ("UHF", "PBE", 2, "H 0 0 0", "UKS-PBE"),
        ("MP2", "", 1, "H 0 0 0\nH 0 0 0.74", "RMP2"),
        ("MP2", "", 2, "Li 0 0 0", "UMP2"),
    ] {
        let mut spec = job();
        spec.method.method = method.into();
        spec.method.functional = functional.into();
        spec.mol.mult = mult;
        spec.mol.geom = geom.into();
        let mut plain = spec.clone();
        plain.task.split_calibration = None;
        let baseline = execute(&Ctx::new(), &plain).unwrap();
        let planned = plan(&spec, u64::MAX).unwrap();
        let ctx = Ctx::new().with_memory_limit(planned.memory.required_bytes);
        let result = execute(&ctx, &spec).unwrap();
        assert_eq!(baseline.status, Status::Ok, "{model}: {:?}", baseline.error);
        assert_eq!(result.status, Status::Ok, "{model}: {:?}", result.error);
        assert_eq!(result.energy, baseline.energy);
        assert_eq!(
            serde_json::to_string(&result.energy).unwrap(),
            serde_json::to_string(&baseline.energy).unwrap()
        );
        assert_eq!(result.run.id, planned.run_id);
        assert_ne!(result.run.id, baseline.run.id);
        let other = |r: &CalcResult| {
            r.unc
                .terms
                .iter()
                .filter(|t| t.kind != TermKind::Method)
                .cloned()
                .collect::<Vec<_>>()
        };
        assert_eq!(other(&result), other(&baseline));
        assert_eq!(result.unc.omitted, baseline.unc.omitted);
        let terms: Vec<_> = result
            .unc
            .terms
            .iter()
            .filter(|t| t.kind == TermKind::Method)
            .collect();
        assert_eq!(terms.len(), 1);
        let term = terms[0];
        assert_eq!(term.basis, ConfidenceBasis::Heuristic);
        assert_eq!(term.coverage, None);
        assert_eq!(term.minus.to_bits(), 13.0_f64.to_bits());
        assert_eq!(term.plus.to_bits(), 10.0_f64.to_bits());
        let info = term.calibration.as_ref().unwrap();
        assert_eq!(info.model, format!("{model}/STO-3G"));
        assert_eq!(info.status, CalibrationStatus::Unverified);
        assert_eq!(planned.calibration, vec![info.clone()]);
        assert_eq!(info.sample_count, 12);
        assert_eq!(info.split_artifact.as_ref().unwrap().covered_count, 0);
        assert!(
            result
                .warnings
                .iter()
                .any(|w| w.code == "CALIBRATION_UNVERIFIED")
        );
        let report = qemicore_common::report::markdown::render(&result).unwrap();
        assert!(report.contains("Explicit split artifact"));
        assert!(report.contains("0/8 validation observations covered"));
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn scientific_failure_keeps_failure_status_without_applying_split_evidence() {
    let mut spec = job();
    spec.mol.geom = "O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587".into();
    spec.engine.max_iterations = Some(1);
    let mut plain = spec.clone();
    plain.task.split_calibration = None;
    let baseline = execute(&Ctx::new(), &plain).unwrap();
    let ctx = Ctx::new();
    let result = execute(&ctx, &spec).unwrap();
    assert_eq!(baseline.status, Status::Fail);
    assert_eq!(result.status, baseline.status);
    assert_eq!(result.error, baseline.error);
    // Scientific failure uses NaN sentinels, which are unequal even to
    // themselves. Compare their exact representations, not numeric equality.
    assert_eq!(
        result.energy.total.to_bits(),
        baseline.energy.total.to_bits()
    );
    assert_eq!(result.energy.scf.to_bits(), baseline.energy.scf.to_bits());
    assert_eq!(
        result.energy.nuclear.to_bits(),
        baseline.energy.nuclear.to_bits()
    );
    assert_eq!(result.energy.correlation, baseline.energy.correlation);
    assert_eq!(result.unc, baseline.unc);
    assert!(result.unc.terms.iter().all(|term| {
        term.calibration
            .as_ref()
            .is_none_or(|info| info.split_artifact.is_none())
    }));
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn artifacts_are_identity_bearing_and_round_trip_json_toml_and_results() {
    let spec = job();
    assert_eq!(JobSpec::from_json(&spec.to_json().unwrap()).unwrap(), spec);
    assert_eq!(JobSpec::from_toml(&spec.to_toml().unwrap()).unwrap(), spec);
    let canonical = qemicore_workflow::settings::canonical_spec(&spec).unwrap();
    let second = qemicore_workflow::settings::canonical_spec(&canonical).unwrap();
    assert_eq!(canonical, second);
    let mut changed = spec.clone();
    changed.task.split_calibration.as_mut().unwrap().artifact["plan"]["groups"]["r00"] =
        "different".into();
    assert_ne!(
        spec.content_hash().unwrap(),
        changed.content_hash().unwrap()
    );
    let result = execute(&Ctx::new(), &spec).unwrap();
    let back: CalcResult = serde_json::from_value(serde_json::to_value(&result).unwrap()).unwrap();
    assert_eq!(result, back);
    let mut legacy = spec;
    legacy.task.split_calibration = None;
    assert!(!legacy.to_json().unwrap().contains("split_calibration"));
    let mut invalid = serde_json::to_value(&canonical).unwrap();
    invalid["task"]["split_calibration"]["unknown"] = true.into();
    assert!(JobSpec::from_json(&invalid.to_string()).is_err());
}

struct Store {
    value: CalcResult,
    reads: Cell<usize>,
    writes: usize,
}
impl ResultStore for Store {
    fn lookup(&self, _: &CacheKey) -> Result<Option<CalcResult>> {
        self.reads.set(self.reads.get() + 1);
        Ok(Some(self.value.clone()))
    }
    fn record(&mut self, _: &CacheKey, value: &CalcResult, _: Option<&Path>) -> Result<()> {
        self.value = value.clone();
        self.writes += 1;
        Ok(())
    }
    fn backend(&self) -> &'static str {
        "split-test"
    }
}

#[test]
fn cache_replays_term_and_evidence_and_admits_before_lookup() {
    let spec = job();
    let bytes = plan(&spec, u64::MAX).unwrap().memory.required_bytes;
    let ctx = Ctx::new().with_memory_limit(bytes);
    let fresh = execute(&ctx, &spec).unwrap();
    let mut store = Store {
        value: fresh.clone(),
        reads: Cell::new(0),
        writes: 0,
    };
    assert!(
        execute_cached(&ctx, &spec, Some(&mut store))
            .unwrap()
            .run
            .cached
    );
    for mutation in 0..9 {
        store.value = fresh.clone();
        let index = store
            .value
            .unc
            .terms
            .iter()
            .position(|t| t.kind == TermKind::Method)
            .unwrap();
        let term = &mut store.value.unc.terms[index];
        match mutation {
            0 => term.minus += 1.0,
            1 => term.calibration.as_mut().unwrap().split_artifact = None,
            2 => {
                term.calibration
                    .as_mut()
                    .unwrap()
                    .split_artifact
                    .as_mut()
                    .unwrap()
                    .source_plan_hash = "0".repeat(64);
            }
            3 => {
                term.calibration
                    .as_mut()
                    .unwrap()
                    .split_artifact
                    .as_mut()
                    .unwrap()
                    .covered_count = 8;
            }
            4 => {
                term.calibration
                    .as_mut()
                    .unwrap()
                    .estimator
                    .as_mut()
                    .unwrap()
                    .request_hash = "0".repeat(64);
            }
            5 => term.coverage = Some(0.75),
            6 => term.basis = ConfidenceBasis::Calibrated,
            7 => {
                store.value.unc.terms.remove(index);
            }
            _ => {
                let duplicate = store.value.unc.terms[index].clone();
                store.value.unc.terms.push(duplicate);
            }
        }
        let result = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
        assert!(!result.run.cached, "mutation {mutation}");
        assert_eq!(result.unc, fresh.unc);
        assert_eq!(ctx.memory().used(), 0);
    }
    for occupied in [0, 1 << 20] {
        let short = Ctx::new().with_memory_limit(bytes + occupied - 1);
        let held = (occupied != 0).then(|| short.reserve_memory(occupied).unwrap());
        let reads = store.reads.get();
        assert_eq!(
            execute_cached(&short, &spec, Some(&mut store))
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(store.reads.get(), reads);
        assert_eq!(short.memory().used(), occupied);
        drop(held);
    }
    let mut sqlite = SqliteStore::in_memory().unwrap();
    assert!(
        !execute_cached(&ctx, &spec, Some(&mut sqlite))
            .unwrap()
            .run
            .cached
    );
    assert!(
        execute_cached(&ctx, &spec, Some(&mut sqlite))
            .unwrap()
            .run
            .cached
    );
    assert_unrequested_evidence_recomputes(&spec, &fresh, &mut store);
}

fn assert_unrequested_evidence_recomputes(spec: &JobSpec, fresh: &CalcResult, store: &mut Store) {
    // A legacy empirical record must not accept unrequested split evidence,
    // even when its original native model/request/widths are untouched.
    let mut plain = spec.clone();
    plain.task.split_calibration = None;
    plain.method.method = "MP2".into();
    let baseline = execute(&Ctx::new(), &plain).unwrap();
    store.value = baseline.clone();
    let extra = fresh
        .unc
        .terms
        .iter()
        .find_map(|t| t.calibration.as_ref()?.split_artifact.clone())
        .unwrap();
    store
        .value
        .unc
        .terms
        .iter_mut()
        .find(|t| t.kind == TermKind::Method)
        .unwrap()
        .calibration
        .as_mut()
        .unwrap()
        .split_artifact = Some(extra);
    let refreshed = execute_cached(&Ctx::new(), &plain, Some(store)).unwrap();
    assert!(!refreshed.run.cached);
    assert_eq!(refreshed.unc, baseline.unc);
}

#[test]
fn unsupported_or_corrupt_requests_refuse_without_store_access() {
    let fresh = execute(&Ctx::new(), &job()).unwrap();
    let mut store = Store {
        value: fresh,
        reads: Cell::new(0),
        writes: 0,
    };
    for mutation in 0..9 {
        let mut spec = job();
        match mutation {
            0 => spec.task.prop = "gradient".into(),
            1 => spec.task.target = Some("25 kcal/mol".into()),
            2 => spec.method.basis = "cc-pV[DT]Z".into(),
            3 => spec.method.basis = "6-31G".into(),
            4 => spec.method.functional = "B3LYP".into(),
            5 => spec.method.fno_threshold = Some(1e-5),
            6 => {
                spec.task.split_calibration.as_mut().unwrap().artifact["coverage_verified"] =
                    true.into();
            }
            7 => {
                spec.task.split_calibration.as_mut().unwrap().artifact["models"]["RHF/STO-3G"]["half_width"] =
                    0.0.into();
            }
            _ => spec.method.method = "X2C-RHF".into(),
        }
        assert!(plan(&spec, u64::MAX).is_err(), "plan {mutation}");
        assert!(execute(&Ctx::new(), &spec).is_err(), "execute {mutation}");
        assert!(
            execute_cached(&Ctx::new(), &spec, Some(&mut store)).is_err(),
            "cache {mutation}"
        );
        assert_eq!(store.reads.get(), 0);
        assert_eq!(store.writes, 0);
    }
}

#[test]
fn cancellation_at_replay_edges_never_publishes_or_accesses_cache() {
    struct Cancel(Ctx, bool);
    impl ProgressSink for Cancel {
        fn emit(&self, p: &Progress) {
            let edge = if self.1 {
                matches!(p.detail, Detail::Leave { .. })
            } else {
                matches!(p.detail, Detail::Enter)
            };
            if p.stage.ends_with("calibration/split") && edge {
                self.0.cancel_token().cancel();
            }
        }
    }
    let spec = job();
    let fresh = execute(&Ctx::new(), &spec).unwrap();
    for exit in [false, true] {
        let root = Ctx::new();
        let ctx = root
            .clone()
            .with_progress(Arc::new(Cancel(root.clone(), exit)));
        let mut store = Store {
            value: fresh.clone(),
            reads: Cell::new(0),
            writes: 0,
        };
        assert_eq!(
            execute_cached(&ctx, &spec, Some(&mut store))
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
        assert_eq!(store.reads.get(), 0);
        assert_eq!(store.writes, 0);
        assert_eq!(root.memory().used(), 0);
    }
}
