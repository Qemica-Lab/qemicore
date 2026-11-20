//! Failure injection for the payload/index/error-term transaction.
use super::*;
use qemicore_common::schema::error_term::{ConfidenceBasis, ErrorTerm, TermKind};
use rusqlite::types::Value;

fn fixture() -> (CacheKey, CalcResult) {
    let spec = JobSpec::from_json(
        r#"{"mol":{"geom":"H 0 0 0\nH 0 0 0.74"},"method":{"method":"RHF","basis":"STO-3G"}}"#,
    )
    .unwrap();
    let mut result = crate::execute(&Ctx::new(), &spec).unwrap();
    result.unc.terms = [0.01, 0.02, 0.03]
        .map(|value| ErrorTerm::symmetric(TermKind::Numeric, value, ConfidenceBasis::Bound))
        .to_vec();
    (CacheKey::of(&spec).unwrap(), result)
}

fn rows(connection: &Connection, table: &str) -> Vec<Vec<Value>> {
    let mut statement = connection
        .prepare(&format!("SELECT * FROM {table} ORDER BY 1, 2, 3"))
        .unwrap();
    let columns = statement.column_count();
    statement
        .query_map([], |row| (0..columns).map(|i| row.get(i)).collect())
        .unwrap()
        .collect::<rusqlite::Result<_>>()
        .unwrap()
}

fn seeded(key: &CacheKey, result: &CalcResult, replace: bool) -> SqliteStore {
    let mut store = SqliteStore::in_memory().unwrap();
    let unrelated = CacheKey {
        spec_hash: "unrelated-key".into(),
        engine_version: key.engine_version.clone(),
    };
    store.record(&unrelated, result, None).unwrap();
    if replace {
        store
            .record(key, result, Some(Path::new("before.json")))
            .unwrap();
    }
    store
}

fn assert_rollback_and_retry(
    store: &mut SqliteStore,
    key: &CacheKey,
    original: &CalcResult,
    trigger: &str,
) {
    let payloads = rows(&store.connection, "cached_result");
    let terms = rows(&store.connection, "unc_term");
    let mut replacement = original.clone();
    replacement.energy.total += 0.5;
    replacement.formula = "replacement fixture".into();
    replacement.unc.terms[0].plus = 0.25;
    replacement.unc.terms[1].source = Some("replacement term".into());
    store.connection.execute_batch(trigger).unwrap();
    let error = store
        .record(key, &replacement, Some(Path::new("after.json")))
        .unwrap_err();
    assert_eq!(error.code(), "IO");
    assert!(store.connection.is_autocommit());
    assert_eq!(rows(&store.connection, "cached_result"), payloads);
    assert_eq!(rows(&store.connection, "unc_term"), terms);
    // Removal of the injected fault must allow a complete replacement without
    // reopening the store; a failed transaction must not retain a write lock.
    store
        .connection
        .execute_batch("DROP TRIGGER record_fault")
        .unwrap();
    store
        .record(key, &replacement, Some(Path::new("after.json")))
        .unwrap();
    assert_eq!(
        store.lookup(key).unwrap().unwrap().to_json().unwrap(),
        replacement.to_json().unwrap()
    );
    let count: usize = store
        .connection
        .query_row(
            "SELECT COUNT(*) FROM unc_term WHERE spec_hash = ?1 AND engine_version = ?2",
            params![key.spec_hash, key.engine_version],
            |row| row.get(0),
        )
        .unwrap();
    assert_eq!(count, replacement.unc.terms.len());
    let first_plus: f64 = store.connection.query_row(
        "SELECT plus FROM unc_term WHERE spec_hash = ?1 AND engine_version = ?2 AND ordinal = 0",
        params![key.spec_hash, key.engine_version], |row| row.get(0),
    ).unwrap();
    assert_eq!(
        first_plus.to_bits(),
        replacement.unc.terms[0].plus.to_bits()
    );
    let source: String = store.connection.query_row(
        "SELECT source FROM unc_term WHERE spec_hash = ?1 AND engine_version = ?2 AND ordinal = 1",
        params![key.spec_hash, key.engine_version], |row| row.get(0),
    ).unwrap();
    assert_eq!(Some(source), replacement.unc.terms[1].source);
}

#[test]
fn failed_term_insert_rolls_back_new_and_replaced_payloads_and_partial_terms() {
    let (key, result) = fixture();
    for replace in [false, true] {
        let mut store = seeded(&key, &result, replace);
        assert_rollback_and_retry(
            &mut store,
            &key,
            &result,
            "CREATE TRIGGER record_fault BEFORE INSERT ON unc_term
             WHEN NEW.ordinal = 1 BEGIN SELECT RAISE(ABORT, 'term write fault'); END;",
        );
    }
}

#[test]
fn payload_and_term_delete_failures_preserve_existing_rows() {
    let (key, result) = fixture();
    for event in ["INSERT ON cached_result", "DELETE ON unc_term"] {
        let mut store = seeded(&key, &result, true);
        assert_rollback_and_retry(
            &mut store,
            &key,
            &result,
            &format!(
                "CREATE TRIGGER record_fault BEFORE {event}
             BEGIN SELECT RAISE(ABORT, 'statement fault'); END;"
            ),
        );
    }
}

#[test]
fn deferred_commit_failure_rolls_back_and_releases_the_transaction() {
    let (key, result) = fixture();
    for replace in [false, true] {
        let mut store = seeded(&key, &result, replace);
        store
            .connection
            .execute_batch(
                "PRAGMA foreign_keys = ON;
             CREATE TABLE fault_parent (id INTEGER PRIMARY KEY);
             CREATE TABLE fault_child (
                 parent_id INTEGER REFERENCES fault_parent(id) DEFERRABLE INITIALLY DEFERRED
             );",
            )
            .unwrap();
        assert_rollback_and_retry(
            &mut store,
            &key,
            &result,
            "CREATE TRIGGER record_fault AFTER INSERT ON unc_term
             WHEN NEW.ordinal = 1 BEGIN INSERT INTO fault_child VALUES (123); END;",
        );
        let children: usize = store
            .connection
            .query_row("SELECT COUNT(*) FROM fault_child", [], |row| row.get(0))
            .unwrap();
        assert_eq!(children, 0);
    }
}
