//! Native applicability screening: benchmark coverage never becomes a
//! certificate merely because a method/basis name matches.
use qemicore::common::ctx::Ctx;
use qemicore::common::schema::error_term::{CalibrationStatus, ConfidenceBasis, TermKind};
use qemicore::common::schema::job::{JobSpec, MethodSpec};
use qemicore::common::schema::result::CalcResult;
use qemicore::workflow;
use qemicore::workflow::store::{CacheKey, ResultStore, SqliteStore, execute_cached};

fn job(geom: &str, basis: &str, charge: i32, mult: u32) -> JobSpec {
    JobSpec::from_json(
        &serde_json::json!({
            "mol": {"geom": geom, "charge": charge, "mult": mult},
            "method": {"method": "MP2", "basis": basis}
        })
        .to_string(),
    )
    .expect("job")
}

const H2: &str = "H 0 0 0\nH 0 0 0.74\n";
const WATER: &str = "O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587\n";

#[test]
fn measured_families_are_unverified_not_certified() {
    // The fitted family at a fitted bond length passes every screen and is
    // still unverified; the same family stretched to 2.5 Å has a bonded
    // distance no fitted molecule has, which the geometry envelope names.
    for (geom, status) in [
        (H2, CalibrationStatus::Unverified),
        ("H 0 0 0\nH 0 0 2.5\n", CalibrationStatus::OutOfDomain),
    ] {
        let spec = job(geom, "STO-3G", 0, 1);
        let plan = workflow::plan(&spec, 1 << 30).expect("plan");
        let info = &plan.calibration[0];
        assert_eq!(info.status, status);
        assert_eq!(info.sample_count, 11);
        assert_eq!(info.nominal_coverage.to_bits(), 0.9_f64.to_bits());
        assert!(info.reasons.iter().any(|r| r.contains("single-reference")));
        assert!(
            info.reasons
                .iter()
                .any(|r| r.starts_with("bonded-distance screen")),
            "{:?}",
            info.reasons
        );
    }
    let spec = job(H2, "STO-3G", 0, 1);
    let result = workflow::execute(&Ctx::new(), &spec).expect("run");
    assert!(result.error.is_none(), "{:?}", result.error);
    let term = result
        .unc
        .terms
        .iter()
        .find(|t| t.kind == TermKind::Method)
        .expect("method");
    assert_eq!(term.basis, ConfidenceBasis::Heuristic);
    assert_eq!(term.coverage, None);
    assert_eq!(
        term.calibration.as_ref().expect("assessment").status,
        CalibrationStatus::Unverified
    );
    let measured =
        workflow::contract::mp2_method_term(result.energy.correlation.expect("correlation"))
            .expect("model");
    assert_eq!(term.minus.to_bits(), measured.minus.to_bits());
    assert_eq!(term.plus.to_bits(), measured.plus.to_bits());
    assert!(
        result
            .warnings
            .iter()
            .any(|w| w.code == "CALIBRATION_UNVERIFIED")
    );
    let report = qemicore::common::report::markdown::render(&result).expect("report");
    assert!(report.contains("not certified coverage for this job"));
}

#[test]
fn absent_chemistry_basis_and_spin_are_out_of_domain() {
    for (geom, basis, charge, mult) in [
        (WATER, "STO-3G", 0, 1),
        (H2, "cc-pVDZ", 0, 1),
        (H2, "STO-3G", 1, 2),
        (
            "H 0 0 0\nH 1.23 0 0\nH 1.23 1.23 0\nH 0 1.23 0\n",
            "STO-3G",
            0,
            1,
        ),
    ] {
        let spec = job(geom, basis, charge, mult);
        let plan = workflow::plan(&spec, 1 << 30).expect("plan");
        assert_eq!(plan.calibration[0].status, CalibrationStatus::OutOfDomain);
        assert!(plan.calibration[0].reasons.len() > 1);
    }
    let result = workflow::execute(&Ctx::new(), &job(WATER, "STO-3G", 0, 1)).expect("run");
    assert!(result.error.is_none(), "{:?}", result.error);
    assert!(
        result
            .warnings
            .iter()
            .any(|w| w.code == "CALIBRATION_OUT_OF_DOMAIN")
    );
    assert!(result.unc.terms.iter().all(|t| t.coverage.is_none()));
}

#[test]
fn a_contract_exposes_benchmark_statistics_without_claiming_job_coverage() {
    let mut spec = job(H2, "STO-3G", 0, 1);
    spec.method = MethodSpec::default();
    spec.task.target = Some("100 kcal/mol".into());
    let plan = workflow::plan(&spec, 1 << 30).expect("plan");
    let result = workflow::execute(&Ctx::new(), &spec).expect("run");
    assert!(result.error.is_none(), "{:?}", result.error);
    assert_eq!(plan.plan, result.plan);
    let contract = result.plan.contract.as_ref().expect("contract");
    assert!(contract.met, "the numerical planning verdict is unchanged");
    assert!(!contract.coverage_verified);
    for term in std::iter::once(&contract.level).chain(contract.reference.iter()) {
        assert_eq!(term.basis, ConfidenceBasis::Heuristic);
        assert_eq!(term.coverage, None);
        assert_eq!(
            term.calibration.as_ref().expect("metadata").status,
            CalibrationStatus::Unverified
        );
    }
    assert!(result.plan.rationale.contains("no coverage is certified"));
    let mut legacy = serde_json::to_value(&result).expect("json");
    let block = legacy["plan"]["contract"].as_object_mut().expect("block");
    block.remove("coverage_verified");
    block["level"]
        .as_object_mut()
        .expect("term")
        .remove("calibration");
    let restored: CalcResult = serde_json::from_value(legacy).expect("legacy file");
    let old = restored.plan.contract.expect("old contract");
    assert!(!old.coverage_verified);
    assert!(old.level.calibration.is_none());
}

#[test]
fn stale_calibrated_cache_entries_are_recomputed() {
    let spec = job(H2, "STO-3G", 0, 1);
    let mut store = SqliteStore::in_memory().expect("store");
    let mut old = workflow::execute(&Ctx::new(), &spec).expect("run");
    let method = old
        .unc
        .terms
        .iter_mut()
        .find(|t| t.kind == TermKind::Method)
        .expect("method");
    method.calibration = None;
    method.basis = ConfidenceBasis::Calibrated;
    method.coverage = Some(0.9);
    store
        .record(&CacheKey::of(&spec).expect("key"), &old, None)
        .expect("record old");
    let fresh = execute_cached(&Ctx::new(), &spec, Some(&mut store)).expect("refresh");
    assert!(!fresh.run.cached);
    let hit = execute_cached(&Ctx::new(), &spec, Some(&mut store)).expect("hit");
    assert!(hit.run.cached);
    assert_eq!(hit.unc, fresh.unc);
}

#[test]
fn query_and_explain_retain_applicability_from_the_payload() {
    let path =
        std::env::temp_dir().join(format!("qemicore-calibration-{}.qdb", std::process::id()));
    let mut store = SqliteStore::open(&path).expect("store");
    let spec = job(H2, "STO-3G", 0, 1);
    let result = execute_cached(&Ctx::new(), &spec, Some(&mut store)).expect("run");
    let rows = workflow::query::query(&path, &workflow::Query::default()).expect("query");
    let row = rows
        .iter()
        .find(|r| r.run_id == result.run.id)
        .expect("row");
    assert_eq!(row.terms, result.unc.terms);
    let explained = workflow::query::explain(&path, &result.run.id)
        .expect("explain")
        .expect("found");
    assert_eq!(explained.row.terms, result.unc.terms);
    assert_eq!(explained.result.unc, result.unc);
    drop(store);
    std::fs::remove_file(path).expect("remove test store");
}
