//! Quantum results in the result store's file.
//!
//! A quantum document is not a `JobSpec` run and has no row in the store's
//! result tables; its id is the content hash of its resolved request
//! ([`super::Response::content_hash`]), and its short form the first eight
//! hex digits, as a run id is. This module keeps each result in a table of
//! its own in the same SQLite file, keyed by that hash and the engine
//! version, so the served `query` lists it and `explain` finds it by id —
//! the provenance an agent cites for a hardware import or a simulation.
//!
//! The table is created on first use: a file that never held a quantum
//! result has no trace of it, and a build that predates it opens a file that
//! has it without noticing. Recording the same request again replaces the
//! earlier document. A failed result is recorded too: its document is the
//! record of what was refused.

use std::path::Path;

use qemicore_common::{QError, Result};
use rusqlite::{Connection, OptionalExtension, params};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::container::sqlite::Campaign;
use crate::store::SqliteStore;

fn io(operation: &str, error: &rusqlite::Error) -> QError {
    QError::Io {
        path: "store".into(),
        message: format!("{operation}: {error}"),
    }
}

fn create(connection: &Connection) -> Result<()> {
    connection
        .execute_batch(
            "CREATE TABLE IF NOT EXISTS quantum_document (
                 content_hash   TEXT NOT NULL,
                 engine_version TEXT NOT NULL,
                 id             TEXT NOT NULL,
                 verb           TEXT NOT NULL,
                 status         TEXT NOT NULL,
                 payload        TEXT NOT NULL,
                 PRIMARY KEY (content_hash, engine_version)
             );
             CREATE INDEX IF NOT EXISTS quantum_document_id ON quantum_document(id);",
        )
        .map_err(|e| io("create the quantum table", &e))
}

fn exists(connection: &Connection) -> Result<bool> {
    let count: i64 = connection
        .query_row(
            "SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' AND name = 'quantum_document'",
            [],
            |row| row.get(0),
        )
        .map_err(|e| io("look for the quantum table", &e))?;
    Ok(count > 0)
}

/// One recorded quantum result, as a listing gives it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuantumRow {
    /// The short id: the first eight hex digits of the content hash.
    pub run_id: String,
    /// The content hash of the resolved request.
    pub spec_hash: String,
    /// The engine version that produced it.
    pub engine_version: String,
    /// The verb: `compile`, `simulate`, `import_results`, ...
    pub verb: String,
    /// `ok` or `fail`.
    pub status: String,
    /// Always `quantum`, beside the `campaign` and `store` rows of a query.
    pub origin: String,
}

/// The short id of a quantum result.
#[must_use]
pub fn short(content_hash: &str) -> String {
    content_hash.chars().take(8).collect()
}

/// Record `document` (a serialized [`super::Response`]) in `store`,
/// replacing an earlier record of the same request and engine version.
/// Returns the bytes of the payload written.
///
/// # Errors
/// [`QError::Io`] when the write fails; [`QError::InvalidInput`] for a
/// document that is not a quantum result.
pub fn record(store: &SqliteStore, document: &Value) -> Result<u64> {
    let text = |key: &str| {
        document
            .get(key)
            .and_then(Value::as_str)
            .map(str::to_owned)
            .ok_or_else(|| QError::InvalidInput {
                field: "quantum result".into(),
                message: format!("the document has no `{key}`"),
            })
    };
    let hash = text("content_hash")?;
    let version = text("version")?;
    let status = text("status")?;
    let verb = document
        .pointer("/identity/task/verb")
        .and_then(Value::as_str)
        .unwrap_or("unknown")
        .to_owned();
    let payload = document.to_string();
    let connection = store.connection();
    create(connection)?;
    connection
        .execute(
            "INSERT OR REPLACE INTO quantum_document
                 (content_hash, engine_version, id, verb, status, payload)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            params![hash, version, short(&hash), verb, status, payload],
        )
        .map_err(|e| io("record a quantum result", &e))?;
    Ok(payload.len() as u64)
}

/// The recorded quantum result with `id` (short or full), the most recently
/// recorded where several engine versions ran it.
///
/// # Errors
/// [`QError::Io`] on a database error; a payload that is not JSON.
pub fn find_in(connection: &Connection, id: &str) -> Result<Option<Value>> {
    if !exists(connection)? {
        return Ok(None);
    }
    let payload: Option<String> = connection
        .query_row(
            "SELECT payload FROM quantum_document
             WHERE id = ?1 OR content_hash = ?1
             ORDER BY rowid DESC LIMIT 1",
            params![id],
            |row| row.get(0),
        )
        .optional()
        .map_err(|e| io("look a quantum result up", &e))?;
    payload
        .map(|text| {
            serde_json::from_str(&text).map_err(|e| QError::InvalidInput {
                field: "quantum result".into(),
                message: format!("a stored quantum result is not JSON: {e}"),
            })
        })
        .transpose()
}

/// [`find_in`] on the container at `path`.
///
/// # Errors
/// Whatever opening the container would return, and as [`find_in`].
pub fn find(path: &Path, id: &str) -> Result<Option<Value>> {
    let campaign = Campaign::open(path)?;
    find_in(campaign.connection(), id)
}

/// The quantum result recorded for exactly `content_hash` under
/// `engine_version`, in the container at `path`: what a reader that must not
/// depend on the order the file was filled in asks for.
///
/// # Errors
/// Whatever opening the container would return; [`QError::Io`] on a
/// database error; a payload that is not JSON.
pub fn find_recorded(
    path: &Path,
    content_hash: &str,
    engine_version: &str,
) -> Result<Option<Value>> {
    let campaign = Campaign::open(path)?;
    let connection = campaign.connection();
    if !exists(connection)? {
        return Ok(None);
    }
    let payload: Option<String> = connection
        .query_row(
            "SELECT payload FROM quantum_document
             WHERE content_hash = ?1 AND engine_version = ?2",
            params![content_hash, engine_version],
            |row| row.get(0),
        )
        .optional()
        .map_err(|e| io("look a quantum result up", &e))?;
    payload
        .map(|text| {
            serde_json::from_str(&text).map_err(|e| QError::InvalidInput {
                field: "quantum result".into(),
                message: format!("a stored quantum result is not JSON: {e}"),
            })
        })
        .transpose()
}

/// Every recorded quantum result in the container at `path`, most recent
/// first, at most `limit`.
///
/// # Errors
/// Whatever opening the container would return, and [`QError::Io`] on a
/// database error.
pub fn list(path: &Path, limit: Option<usize>) -> Result<Vec<QuantumRow>> {
    let campaign = Campaign::open(path)?;
    let connection = campaign.connection();
    if !exists(connection)? {
        return Ok(Vec::new());
    }
    let limit = limit.map_or(-1, |n| i64::try_from(n).unwrap_or(i64::MAX));
    let mut statement = connection
        .prepare(
            "SELECT id, content_hash, engine_version, verb, status
             FROM quantum_document ORDER BY rowid DESC LIMIT ?1",
        )
        .map_err(|e| io("prepare the quantum listing", &e))?;
    let rows = statement
        .query_map(params![limit], |row| {
            Ok(QuantumRow {
                run_id: row.get(0)?,
                spec_hash: row.get(1)?,
                engine_version: row.get(2)?,
                verb: row.get(3)?,
                status: row.get(4)?,
                origin: "quantum".into(),
            })
        })
        .map_err(|e| io("list quantum results", &e))?;
    rows.collect::<std::result::Result<Vec<_>, _>>()
        .map_err(|e| io("read a quantum row", &e))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn a_recorded_result_is_found_by_its_short_and_full_id_and_listed() {
        let dir =
            std::env::temp_dir().join(format!("qemicore-quantum-store-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("dir");
        let path = dir.join("store.qdb");
        let _ = std::fs::remove_file(&path);
        let store = SqliteStore::open(&path).expect("store");
        assert!(list(&path, None).expect("empty").is_empty());
        let hash = "0123456789abcdef".repeat(4);
        let document = json!({
            "schema": "qemicore.quantum-result/1",
            "version": "0.1.0",
            "content_hash": hash,
            "status": "ok",
            "identity": {"task": {"verb": "import_results"}},
        });
        record(&store, &document).expect("record");
        record(&store, &document).expect("again, replaced");
        assert_eq!(
            find(&path, "01234567").expect("find"),
            Some(document.clone())
        );
        assert_eq!(find(&path, &hash).expect("find"), Some(document));
        assert_eq!(find(&path, "ffffffff").expect("miss"), None);
        let rows = list(&path, None).expect("list");
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].verb, "import_results");
        assert_eq!(rows[0].run_id, "01234567");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
