//! Graph results in the result store's file.
//!
//! A step's result is an ordinary cached result, keyed by its job's content
//! hash. The graph result is a different kind of thing — a list of run ids
//! and what was derived from several of them together — and it is kept in a
//! table of its own in the same SQLite file, keyed by the graph's identity
//! and the engine version, so `explain` can find a graph the way it finds a
//! run.
//!
//! Beside each result the document that was run is kept, in a second table
//! keyed by the graph's full identity, so a recorded graph can be read back
//! and run again from the file alone ([`find_spec`], and
//! [`super::execute_recorded`]): the document is engine-version independent
//! — the identity is a hash of what it resolves to — and is the one the
//! graph was checked from, so reading it back and checking it again gives
//! the same identity, or a refusal saying the resolution has moved.
//!
//! The two tables are created on first use and are the only things this
//! module adds to a container: a file that never held a graph has no trace
//! of them, and a build that predates graphs opens a file that has them
//! without noticing. A graph recorded by a build that kept only its result
//! has no document to read back, and is refused by name.
//!
//! Unlike a failed calculation, a failed graph **is** recorded. Its document
//! is the record of which steps failed and which were blocked; the steps
//! that failed are not cached, so recording it serves nothing stale.
//! Recording the same graph again replaces the earlier document.

use std::path::Path;

use qemicore_common::schema::graph::{GraphResult, GraphSpec};
use qemicore_common::{QError, Result};
use rusqlite::{Connection, OptionalExtension, params};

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
            "CREATE TABLE IF NOT EXISTS graph_document (
                 graph_hash     TEXT    NOT NULL,
                 engine_version TEXT    NOT NULL,
                 graph_id       TEXT    NOT NULL,
                 status         TEXT    NOT NULL,
                 steps          INTEGER NOT NULL,
                 payload        TEXT    NOT NULL,
                 PRIMARY KEY (graph_hash, engine_version)
             );
             CREATE INDEX IF NOT EXISTS graph_document_id ON graph_document(graph_id);
             CREATE TABLE IF NOT EXISTS graph_spec (
                 graph_hash TEXT NOT NULL PRIMARY KEY,
                 graph_id   TEXT NOT NULL,
                 spec       TEXT NOT NULL
             );
             CREATE INDEX IF NOT EXISTS graph_spec_id ON graph_spec(graph_id);",
        )
        .map_err(|e| io("create the graph table", &e))
}

fn table_exists(connection: &Connection, table: &str) -> Result<bool> {
    let count: i64 = connection
        .query_row(
            "SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' AND name = ?1",
            params![table],
            |row| row.get(0),
        )
        .map_err(|e| io("look for the graph table", &e))?;
    Ok(count > 0)
}

fn exists(connection: &Connection) -> Result<bool> {
    table_exists(connection, "graph_document")
}

fn status_word(result: &GraphResult) -> &'static str {
    match result.status {
        qemicore_common::schema::result::Status::Ok => "ok",
        qemicore_common::schema::result::Status::Warn => "warn",
        qemicore_common::schema::result::Status::Fail => "fail",
    }
}

/// Record a graph result under its identity, replacing an earlier one for
/// the same graph and engine version.
///
/// # Errors
/// [`QError::Io`] when the write fails, and [`QError::Internal`] if the
/// document will not serialize.
pub fn record(store: &SqliteStore, result: &GraphResult) -> Result<()> {
    let connection = store.connection();
    create(connection)?;
    let payload = result.to_json()?;
    connection
        .execute(
            "INSERT OR REPLACE INTO graph_document
                 (graph_hash, engine_version, graph_id, status, steps, payload)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            params![
                result.graph_hash,
                result.engine_version,
                result.graph_id,
                status_word(result),
                i64::try_from(result.steps.len()).unwrap_or(i64::MAX),
                payload
            ],
        )
        .map_err(|e| io("record a graph", &e))?;
    Ok(())
}

/// Record the document a graph was run from under the identity its result
/// carries, replacing an earlier copy: the same identity is the same
/// resolved graph, so the copy kept is the latest wording of it.
///
/// # Errors
/// [`QError::Io`] when the write fails, and [`QError::Internal`] if the
/// document will not serialize.
pub fn record_spec(store: &SqliteStore, result: &GraphResult, spec: &GraphSpec) -> Result<()> {
    let connection = store.connection();
    create(connection)?;
    let text = spec.to_json()?;
    connection
        .execute(
            "INSERT OR REPLACE INTO graph_spec (graph_hash, graph_id, spec)
             VALUES (?1, ?2, ?3)",
            params![result.graph_hash, result.graph_id, text],
        )
        .map_err(|e| io("record a graph's document", &e))?;
    Ok(())
}

/// A recorded graph's document as it was stored, with the full identity it
/// was recorded under.
#[derive(Debug, Clone, PartialEq)]
pub struct StoredSpec {
    /// The identity the graph had when it was run, in full.
    pub graph_hash: String,
    /// The document.
    pub spec: GraphSpec,
}

/// [`find_spec`] over an open connection.
///
/// # Errors
/// [`QError::Io`] on a database error, and a stored document this build
/// cannot read.
pub fn find_spec_in(connection: &Connection, id: &str) -> Result<Option<StoredSpec>> {
    if !table_exists(connection, "graph_spec")? {
        return Ok(None);
    }
    let row: Option<(String, String)> = connection
        .query_row(
            "SELECT graph_hash, spec FROM graph_spec
             WHERE graph_id = ?1 OR graph_hash = ?1
             ORDER BY rowid DESC LIMIT 1",
            params![id],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .optional()
        .map_err(|e| io("look a graph's document up", &e))?;
    row.map(|(graph_hash, text)| {
        Ok(StoredSpec {
            graph_hash,
            spec: GraphSpec::from_json(&text)?,
        })
    })
    .transpose()
}

/// The document a recorded graph was run from, by its id or full hash.
///
/// # Errors
/// Whatever opening the container would return, and as [`find_spec_in`]. A
/// graph the file holds no document for is `Ok(None)`.
pub fn find_spec(path: &Path, id: &str) -> Result<Option<StoredSpec>> {
    let campaign = Campaign::open(path)?;
    find_spec_in(campaign.connection(), id)
}

/// One recorded graph, as a listing shows it.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct GraphRow {
    /// The graph's identity, abbreviated.
    pub graph_id: String,
    /// The same in full.
    pub graph_hash: String,
    /// Engine version that ran it.
    pub engine_version: String,
    /// `ok`, `warn` or `fail`.
    pub status: String,
    /// How many steps it has.
    pub steps: usize,
}

/// [`find`] over an open connection.
///
/// # Errors
/// [`QError::Io`] on a database error; a payload this build cannot read is
/// passed through.
pub fn find_in(connection: &Connection, id: &str) -> Result<Option<GraphResult>> {
    if !exists(connection)? {
        return Ok(None);
    }
    let payload: Option<String> = connection
        .query_row(
            "SELECT payload FROM graph_document
             WHERE graph_id = ?1 OR graph_hash = ?1
             ORDER BY rowid DESC LIMIT 1",
            params![id],
            |row| row.get(0),
        )
        .optional()
        .map_err(|e| io("look a graph up", &e))?;
    payload
        .map(|text| GraphResult::from_json(&text))
        .transpose()
}

/// The recorded result of a graph, by its id or by the full hash the id
/// abbreviates: the most recently recorded, where several engine versions
/// ran it.
///
/// # Errors
/// Whatever opening the container would return, and as [`find_in`]. A graph
/// the file does not hold is `Ok(None)`.
pub fn find(path: &Path, id: &str) -> Result<Option<GraphResult>> {
    let campaign = Campaign::open(path)?;
    find_in(campaign.connection(), id)
}

/// Every recorded graph in the container at `path`, most recent first.
///
/// # Errors
/// Whatever opening the container would return, and [`QError::Io`] on a
/// database error.
pub fn list(path: &Path) -> Result<Vec<GraphRow>> {
    let campaign = Campaign::open(path)?;
    let connection = campaign.connection();
    if !exists(connection)? {
        return Ok(Vec::new());
    }
    let mut statement = connection
        .prepare(
            "SELECT graph_id, graph_hash, engine_version, status, steps
             FROM graph_document ORDER BY rowid DESC",
        )
        .map_err(|e| io("prepare the graph listing", &e))?;
    let rows = statement
        .query_map([], |row| {
            Ok(GraphRow {
                graph_id: row.get(0)?,
                graph_hash: row.get(1)?,
                engine_version: row.get(2)?,
                status: row.get(3)?,
                steps: usize::try_from(row.get::<_, i64>(4)?).unwrap_or(0),
            })
        })
        .map_err(|e| io("list graphs", &e))?;
    rows.collect::<std::result::Result<Vec<_>, _>>()
        .map_err(|e| io("read a graph row", &e))
}
