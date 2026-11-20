//! `task.intent` and `task.experiment`: provenance, not identity.

use qemicore::common::ctx::Ctx;
use qemicore::common::schema::job::JobSpec;
use qemicore::workflow;

const WATER: &str = "3\nwater\nO 0.0 0.0 0.0\nH 0.0 0.757 0.587\nH 0.0 -0.757 0.587\n";

fn spec(task_extra: &str) -> JobSpec {
    let json = format!(
        r#"{{"mol":{{"charge":0,"mult":1,"geom":{geom}}},"task":{{"prop":"energy"{task_extra}}},"method":{{"method":"RHF","basis":"STO-3G"}}}}"#,
        geom = serde_json::to_string(WATER).expect("geometry"),
    );
    JobSpec::from_json(&json).expect("job document")
}

/// **The same calculation whatever the reason**: the id does not move, the
/// plan's canonical spec does not carry the fields, and the result does.
#[test]
fn intent_rides_on_the_result_and_not_on_the_identity() {
    let plain = spec("");
    let stated =
        spec(r#","intent":"screen the water dimer's monomer","experiment":"dimer-2026-09""#);
    let a = workflow::execute(&Ctx::new(), &plain).expect("execute");
    let b = workflow::execute(&Ctx::new(), &stated).expect("execute");
    assert_eq!(a.run.id, b.run.id, "the intent is not part of the identity");
    assert_eq!(a.energy.total.to_bits(), b.energy.total.to_bits());
    assert!(a.run.intent.is_none() && a.run.experiment.is_none());
    assert_eq!(
        b.run.intent.as_deref(),
        Some("screen the water dimer's monomer")
    );
    assert_eq!(b.run.experiment.as_deref(), Some("dimer-2026-09"));

    let plan = workflow::plan(&stated, 1 << 30).expect("plan");
    assert_eq!(plan.run_id, b.run.id);
    assert!(plan.spec.task.intent.is_none() && plan.spec.task.experiment.is_none());

    let report = qemicore::common::report::markdown::render(&b).expect("report");
    assert!(
        report.contains("dimer-2026-09") && report.contains("monomer"),
        "{report}"
    );
    let json = serde_json::to_value(&b).expect("json");
    assert_eq!(json["run"]["experiment"], "dimer-2026-09");
    let json = serde_json::to_value(&a).expect("json");
    assert!(json["run"].get("intent").is_none(), "absent, not null");
}

/// A store hit carries the current caller's intent, not the stored run's.
#[test]
fn a_cache_hit_carries_the_current_intent() {
    let dir = std::env::temp_dir().join(format!("qemicore-intent-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("scratch dir");
    let path = dir.join("store.qdb");
    let mut store = workflow::store::SqliteStore::open(&path).expect("store");
    let first = spec(r#","intent":"first reason""#);
    let second = spec(r#","intent":"second reason""#);
    let a =
        workflow::store::execute_cached(&Ctx::new(), &first, Some(&mut store)).expect("execute");
    let b =
        workflow::store::execute_cached(&Ctx::new(), &second, Some(&mut store)).expect("execute");
    assert!(!a.run.cached && b.run.cached, "the second call is a hit");
    assert_eq!(a.run.id, b.run.id);
    assert_eq!(a.run.intent.as_deref(), Some("first reason"));
    assert_eq!(b.run.intent.as_deref(), Some("second reason"));
    drop(store);
    let _ = std::fs::remove_dir_all(&dir);
}
