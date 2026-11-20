//! The queryable half of the result store.
//!
//! The store's motivating sentence is a query: *every ωB97M-V/def2-TZVP energy
//! in this campaign with error below 1 kcal/mol*. Until now that was a parsing
//! script over a directory of documents, which is exactly the interface
//! high-throughput and ML-training users do not want. It is a `WHERE`
//! clause here.
//!
//! # What is queried
//!
//! One file holds two populations of finished calculations — the store's
//! content-addressed cache, written by `qemicore run --store`, and the
//! campaign's results, written by `qemicore campaign`. They are one population
//! to a user asking about their results, so the `finished_result` view unions
//! them and `origin` says which side a row came from.
//!
//! A calculation that is in both is **one result, not two**: the key is the
//! resolved spec hash and the engine version, exactly as the cache's key is, and
//! a duplicate is collapsed after filtering and uncertainty ordering. At equal
//! uncertainty the campaign's row is preferred, then its earliest submission.
//! Its indexed summary and canonical payload always come from that same row.
//!
//! # Why the filter is on a column and not on the payload
//!
//! Every filter here reads a column that the container's index module derived
//! from the payload at write time. Nothing in this module parses a result
//! document to decide whether it matches — a query over a million results that
//! deserialized a million documents would be the parsing script with extra
//! steps. The terms come back with the rows they belong to because a bare
//! interval is not actionable: "which approximation dominates this" is the
//! question that makes the error budget usable at campaign scale.
//!
//! # The one-sided number
//!
//! `unc_total` is the *worse* side of the reported two-sided interval. A query
//! for results within 1 kcal/mol that admitted a result whose upper deviation
//! was three would be answering a question nobody asked.
//!
//! # Time is a sequence, not a clock
//!
//! Result documents deliberately carry no timestamps (they would make two runs
//! of one job differ), so "what did this campaign find since I last looked" is
//! asked of each origin's insertion sequence instead: the campaign's job id,
//! and the store's SQLite row id, which `INSERT OR REPLACE` renews when an
//! entry is rewritten. `sequence` is on every row; `after` keeps rows past a
//! sequence an earlier query returned, within `origin` when one is named.
//!
//! # Blocks
//!
//! `has_block` keeps results whose document carries a top-level block such as
//! `gradient`, `freq`, `opt` or `answer` — the property a job computed, which
//! the store's columns do not otherwise hold. It is the one filter evaluated
//! on the payload, by SQLite's JSON functions rather than by deserializing
//! anything, so it scans; the name must be a plain field name (lower-case
//! letters, digits and underscores) before it reaches the query.

use std::{collections::BTreeSet, path::Path};

use qemicore_common::schema::error_term::{ConfidenceBasis, ErrorTerm, TermKind};
use qemicore_common::{QError, Result};
use rusqlite::types::Value as SqlValue;
use rusqlite::{Connection, OptionalExtension, params};
use serde::{Deserialize, Serialize};

use crate::container::sqlite::Campaign;

// Unlike the public index-only view, query assembly needs the exact source
// row's payload. Looking it up later by calculation hash loses the identity of
// repeated campaign submissions (and can mix their budgets or provenance).
const DOCUMENT_ROWS: &str = "
    SELECT j.spec_hash, r.engine_version, 'campaign' AS origin,
           r.run_id, r.level, r.formula, r.outcome AS status,
           r.e_total, r.e_corr, r.unc_total, r.unc_confidence,
           r.dominant, r.experiment, r.wall_seconds, NULL AS of_record,
           r.method, r.basis, r.payload, r.job_id AS source_id,
           r.job_id AS sequence
    FROM result r JOIN job j ON j.id = r.job_id
    UNION ALL
    SELECT spec_hash, engine_version, 'store', run_id, level, formula, status,
           e_total, e_corr, unc_total, unc_confidence, dominant, experiment,
           wall_seconds, of_record, method, basis, payload, 0, rowid
    FROM cached_result";

const ROW_COLUMNS: &str = "spec_hash, engine_version, origin, run_id, level,
    formula, status, e_total, e_corr, unc_total, unc_confidence, dominant,
    experiment, wall_seconds, of_record, payload, sequence";

/// What to select. Every field is a conjunctive filter; `None` does not filter.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Query {
    /// Exact level of theory as it ran, e.g. `MP2/cc-pVDZ`.
    pub level: Option<String>,
    /// Method half of the level, e.g. `MP2` or `PBE`.
    pub method: Option<String>,
    /// Basis half of the level, e.g. `cc-pVDZ`.
    pub basis: Option<String>,
    /// Molecular formula, as the result reports it.
    pub formula: Option<String>,
    /// The `task.experiment` grouping key.
    pub experiment: Option<String>,
    /// Outcome: `ok`, `warn` or `fail`.
    pub status: Option<String>,
    /// Keep results whose worse-sided total error is at most this, in Hartree.
    pub max_uncertainty: Option<f64>,
    /// Keep results whose largest single term is of this kind.
    pub dominant: Option<TermKind>,
    /// Keep results whose budget is at least this well founded.
    pub confidence: Option<ConfidenceBasis>,
    /// Keep rows of this origin: `campaign` or `store`.
    pub origin: Option<String>,
    /// Keep rows whose insertion sequence is above this, within their origin.
    pub after: Option<i64>,
    /// Keep results whose document carries this top-level block, e.g.
    /// `gradient` or `answer`.
    pub has_block: Option<String>,
    /// Stop after this many rows.
    pub limit: Option<usize>,
}

/// One finished calculation, as a query returns it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QueryRow {
    /// Content hash of the resolved specification — the cache key's first half.
    pub spec_hash: String,
    /// Engine version that produced it — the cache key's second half.
    pub engine_version: String,
    /// `campaign` or `store`.
    pub origin: String,
    /// Run id, the short form of `spec_hash`.
    pub run_id: String,
    /// Level of theory as it ran.
    pub level: String,
    /// Molecular formula.
    pub formula: String,
    /// Outcome: `ok`, `warn` or `fail`.
    pub status: String,
    /// Total energy in Hartree.
    /// NaN (JSON null) when no energy was computed, including supplied-density jobs.
    #[serde(deserialize_with = "unknown_on_null")]
    pub e_total: f64,
    /// Correlation energy, when a correlated method ran.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub e_corr: Option<f64>,
    /// Worse side of the reported interval, in Hartree.
    /// NaN (JSON null) denotes unavailable or explicitly incomplete uncertainty.
    #[serde(deserialize_with = "unknown_on_null")]
    pub unc_total: f64,
    /// Weakest confidence basis across the terms; absent when there are none.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub unc_confidence: Option<String>,
    /// Kind of the largest single term; absent when there are none.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dominant: Option<String>,
    /// The `task.experiment` grouping key, when one was given.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub experiment: Option<String>,
    /// Wall time of the original calculation, in seconds.
    pub wall_seconds: f64,
    /// Path of the result file, when the caller wrote one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub of_record: Option<String>,
    /// The error budget's terms, in the order the budget declares them.
    pub terms: Vec<ErrorTerm>,
    /// Insertion sequence within `origin`: the campaign's job id, or the
    /// store's row id.
    #[serde(default)]
    pub sequence: i64,
}

/// Run a query against the container at `path`.
///
/// # Errors
/// Returns whatever opening the container would — a foreign file, a newer
/// schema, or a migration this build cannot perform — and [`QError::Io`] on a
/// database error.
pub fn query(path: &Path, request: &Query) -> Result<Vec<QueryRow>> {
    let campaign = Campaign::open(path)?;
    select(campaign.connection(), request)
}

/// Run a query against an open connection.
///
/// # Errors
/// Returns [`QError::Io`] on a database error, or the payload parsing error
/// when a selected record cannot be read without losing its error terms.
pub fn select(connection: &Connection, request: &Query) -> Result<Vec<QueryRow>> {
    if request.limit == Some(0) {
        return Ok(Vec::new());
    }
    check_block(request.has_block.as_deref())?;
    if let Some(origin) = request.origin.as_deref()
        && origin != "campaign"
        && origin != "store"
    {
        return Err(QError::InvalidInput {
            field: "query.origin".into(),
            message: format!("{origin:?} is neither `campaign` nor `store`"),
        });
    }
    let (clauses, values) = predicates(request);
    let where_clause = if clauses.is_empty() {
        String::new()
    } else {
        format!(" WHERE {}", clauses.join(" AND "))
    };
    // Ordered by the number the query is usually about, then by a key, so two
    // runs of the same query over the same file return the same list in the
    // same order — the determinism rule applied to reading.
    let sql = format!(
        "SELECT {ROW_COLUMNS}
         FROM ({DOCUMENT_ROWS}){where_clause}
         ORDER BY unc_total IS NULL, unc_total ASC, spec_hash ASC,
                  engine_version ASC, origin ASC, source_id ASC"
    );
    let mut statement = connection
        .prepare(&sql)
        .map_err(|e| io("prepare the query", &e))?;
    let rows = statement
        .query_map(rusqlite::params_from_iter(values), |row| {
            Ok((row_of(row)?, row.get::<_, String>(15)?))
        })
        .map_err(|e| io("run the query", &e))?;

    let mut selected: Vec<QueryRow> = Vec::new();
    // Membership must not scan all earlier results: a distinct-result campaign
    // would otherwise do quadratic work. The tree is only a membership index;
    // SQL ordering, not key ordering, still selects and orders whole records.
    let mut seen = BTreeSet::new();
    for row in rows {
        let (mut row, payload) = row.map_err(|e| io("read a row", &e))?;
        // One calculation is one result. A spec that both the campaign and the
        // store hold shares calculation identity. Different submissions may
        // nevertheless carry different provenance or execution profiles; the
        // entire selected record must come from this exact occurrence.
        if !seen.insert((row.spec_hash.clone(), row.engine_version.clone())) {
            continue;
        }
        row.terms = terms_of(&payload)?;
        selected.push(row);
        if request.limit.is_some_and(|n| selected.len() >= n) {
            break;
        }
    }
    Ok(selected)
}

/// One stored calculation, found by its run id: the row a query would return
/// and the whole document behind it.
///
/// What "explain this run" means over a store: the plan the run followed,
/// its warnings and refusals with their remediations, its error terms, and
/// every number it reported — the document, not a summary of it, because
/// the summary is what the row already is.
#[derive(Debug, Clone, Serialize)]
pub struct Explained {
    /// The row, as `query` would list it.
    pub row: QueryRow,
    /// The result document as it was stored.
    pub result: qemicore_common::schema::result::CalcResult,
}

/// Find a finished calculation in the container at `path` by its run id, or
/// by the full content hash the id abbreviates.
///
/// # Errors
/// As [`query`]: opening the container, or a database error. A run id the
/// file does not hold is `Ok(None)`.
pub fn explain(path: &Path, run_id: &str) -> Result<Option<Explained>> {
    let campaign = Campaign::open(path)?;
    explain_in(campaign.connection(), run_id)
}

/// [`explain`] over an open connection.
///
/// # Errors
/// Returns [`QError::Io`] on a database error, and passes through a payload
/// this build cannot read.
pub fn explain_in(connection: &Connection, run_id: &str) -> Result<Option<Explained>> {
    let mut statement = connection
        .prepare(&format!(
            "SELECT {ROW_COLUMNS}
             FROM ({DOCUMENT_ROWS})
             WHERE run_id = ?1 OR spec_hash = ?1
             ORDER BY unc_total IS NULL, unc_total ASC, spec_hash ASC,
                      origin ASC, source_id ASC, engine_version ASC
             LIMIT 1",
        ))
        .map_err(|e| io("prepare the lookup", &e))?;
    let found = statement
        .query_row(params![run_id], |row| {
            Ok((row_of(row)?, row.get::<_, String>(15)?))
        })
        .optional()
        .map_err(|e| io("look a run up", &e))?;
    let Some((mut row, payload)) = found else {
        return Ok(None);
    };
    let result = qemicore_common::schema::result::CalcResult::from_json(&payload)?;
    row.terms.clone_from(&result.unc.terms);
    Ok(Some(Explained { row, result }))
}

/// The resolved specification a store row was recorded with
/// ([`crate::store::ResultStore::record_spec`]), by the row's `spec_hash` and
/// engine version; `None` for a row written before specifications were kept,
/// or by a backend that keeps none.
///
/// # Errors
/// Opening the container, a database error, or a stored specification this
/// build cannot read.
pub fn stored_spec(
    path: &Path,
    spec_hash: &str,
    engine_version: &str,
) -> Result<Option<qemicore_common::schema::job::JobSpec>> {
    let campaign = Campaign::open(path)?;
    let payload: Option<String> = campaign
        .connection()
        .query_row(
            "SELECT payload FROM cached_spec WHERE spec_hash = ?1 AND engine_version = ?2",
            params![spec_hash, engine_version],
            |row| row.get(0),
        )
        .optional()
        .map_err(|e| io("look a specification up", &e))?;
    payload
        .map(|text| qemicore_common::schema::job::JobSpec::from_json(&text))
        .transpose()
}

/// Refuse a block name that is not a plain top-level field name.
fn check_block(block: Option<&str>) -> Result<()> {
    let Some(block) = block else { return Ok(()) };
    let plain = !block.is_empty()
        && block.len() <= 64
        && block.starts_with(|c: char| c.is_ascii_lowercase())
        && block
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_');
    if plain {
        Ok(())
    } else {
        Err(QError::InvalidInput {
            field: "query.has_block".into(),
            message: format!(
                "{block:?} is not a result block name: lower-case letters, digits and underscores, \
                 such as `gradient` or `answer`"
            ),
        })
    }
}

/// A [`Query`] from the served tool's arguments: the same fields, except that
/// `max_error` takes a string with a unit, as `task.target` does, where the
/// type's `max_uncertainty` is in Hartree.
///
/// # Errors
/// A sentence naming the argument that does not parse: an unknown filter is
/// refused rather than silently ignored.
pub fn request_from_arguments(arguments: &serde_json::Value) -> std::result::Result<Query, String> {
    let mut copy = arguments.clone();
    let max_error = copy.as_object_mut().and_then(|o| o.remove("max_error"));
    let mut request: Query = serde_json::from_value(copy).map_err(|e| e.to_string())?;
    match max_error {
        None | Some(serde_json::Value::Null) => {}
        Some(serde_json::Value::String(text)) => {
            request.max_uncertainty =
                Some(crate::contract::parse_target(&text).map_err(|e| e.to_string())?);
        }
        Some(other) => {
            return Err(format!(
                "max_error wants a string with a unit, such as \"1 kcal/mol\"; got {other}"
            ));
        }
    }
    Ok(request)
}

/// The served `query` tool's argument schema.
#[must_use]
pub fn arguments_schema() -> serde_json::Value {
    serde_json::json!({"type": "object", "properties": {
        "level": {"type": "string", "description": "exact level of theory as it ran, e.g. MP2/cc-pVDZ"},
        "method": {"type": "string", "description": "method half of the level"},
        "basis": {"type": "string", "description": "basis half of the level"},
        "formula": {"type": "string", "description": "molecular formula as the result reports it"},
        "experiment": {"type": "string", "description": "the task.experiment grouping key"},
        "status": {"type": "string", "enum": ["ok", "warn", "fail"]},
        "max_error": {"type": "string", "description": "ceiling on the worse side of the reported interval, in the units task.target takes, e.g. \"1 kcal/mol\""},
        "dominant": {"type": "string", "description": "kind of the largest single error term, spelled as a result document spells it"},
        "confidence": {"type": "string", "enum": ["bound", "calibrated", "heuristic"], "description": "keep results whose budget is at least this well founded"},
        "origin": {"type": "string", "enum": ["campaign", "store"]},
        "after": {"type": "integer", "description": "keep rows whose insertion sequence is above this, within their origin; results carry no timestamps"},
        "has_block": {"type": "string", "description": "keep results whose document carries this top-level block, e.g. gradient, freq, answer"},
        "limit": {"type": "integer", "minimum": 1}
    }})
}

/// The `WHERE` clauses and their bound values, in one place so a clause can
/// never be added without its value.
fn predicates(request: &Query) -> (Vec<String>, Vec<SqlValue>) {
    let mut clauses = Vec::new();
    let mut values: Vec<SqlValue> = Vec::new();
    let mut equals = |column: &str, value: Option<&String>| {
        if let Some(value) = value {
            clauses.push(format!("{column} = ?{}", values.len() + 1));
            values.push(SqlValue::from(value.clone()));
        }
    };
    equals("level", request.level.as_ref());
    equals("method", request.method.as_ref());
    equals("basis", request.basis.as_ref());
    equals("formula", request.formula.as_ref());
    equals("experiment", request.experiment.as_ref());
    equals("status", request.status.as_ref());
    equals("origin", request.origin.as_ref());

    if let Some(after) = request.after {
        clauses.push(format!("sequence > ?{}", values.len() + 1));
        values.push(SqlValue::from(after));
    }
    if let Some(block) = request.has_block.as_ref() {
        clauses.push(format!(
            "json_type(payload, '$.' || ?{}) NOT IN ('null')",
            values.len() + 1
        ));
        values.push(SqlValue::from(block.clone()));
    }

    if let Some(ceiling) = request.max_uncertainty {
        clauses.push(format!("unc_total <= ?{}", values.len() + 1));
        values.push(SqlValue::from(ceiling));
    }
    if let Some(kind) = request.dominant {
        clauses.push(format!("dominant = ?{}", values.len() + 1));
        values.push(SqlValue::from(tag(&kind)));
    }
    if let Some(floor) = request.confidence {
        // "At least this well founded" is a set rather than a comparison: the
        // three bases are ordered by how much they may be trusted, not by any
        // number, and spelling the set out keeps that ordering in one place.
        let admitted = match floor {
            ConfidenceBasis::Bound => vec![ConfidenceBasis::Bound],
            ConfidenceBasis::Calibrated => {
                vec![ConfidenceBasis::Bound, ConfidenceBasis::Calibrated]
            }
            ConfidenceBasis::Heuristic => vec![
                ConfidenceBasis::Bound,
                ConfidenceBasis::Calibrated,
                ConfidenceBasis::Heuristic,
            ],
        };
        let first = values.len() + 1;
        let holes = (first..first + admitted.len())
            .map(|i| format!("?{i}"))
            .collect::<Vec<_>>()
            .join(", ");
        clauses.push(format!("unc_confidence IN ({holes})"));
        values.extend(admitted.iter().map(|basis| SqlValue::from(tag(basis))));
    }
    (clauses, values)
}

fn unknown_on_null<'de, D: serde::Deserializer<'de>>(d: D) -> std::result::Result<f64, D::Error> {
    Ok(Option::<f64>::deserialize(d)?.unwrap_or(f64::NAN))
}
fn row_of(row: &rusqlite::Row<'_>) -> rusqlite::Result<QueryRow> {
    Ok(QueryRow {
        spec_hash: row.get(0)?,
        engine_version: row.get(1)?,
        origin: row.get(2)?,
        run_id: row.get::<_, Option<String>>(3)?.unwrap_or_default(),
        level: row.get::<_, Option<String>>(4)?.unwrap_or_default(),
        formula: row.get::<_, Option<String>>(5)?.unwrap_or_default(),
        status: row.get::<_, Option<String>>(6)?.unwrap_or_default(),
        e_total: row.get::<_, Option<f64>>(7)?.unwrap_or(f64::NAN),
        e_corr: row.get(8)?,
        unc_total: row.get::<_, Option<f64>>(9)?.unwrap_or(f64::NAN),
        unc_confidence: row.get(10)?,
        dominant: row.get(11)?,
        experiment: row.get(12)?,
        wall_seconds: row.get::<_, Option<f64>>(13)?.unwrap_or_default(),
        of_record: row.get(14)?,
        terms: Vec::new(),
        sequence: row.get::<_, Option<i64>>(16)?.unwrap_or_default(),
    })
}

/// The error terms of one calculation, in the order the budget declared them.
fn terms_of(payload: &str) -> Result<Vec<ErrorTerm>> {
    // Filtering still uses indexed columns; deserialize only selected records.
    // The shared hash-keyed term index can have been replaced by another
    // invocation. All term fields must come from the selected payload together.
    // An unreadable budget is refused, never silently returned with terms gone.
    qemicore_common::schema::result::CalcResult::from_json(payload).map(|r| r.unc.terms)
}

/// A fieldless enum's serde spelling, which is the spelling in the column.
fn tag<T: Serialize>(value: &T) -> String {
    serde_json::to_value(value)
        .ok()
        .and_then(|value| value.as_str().map(std::borrow::ToOwned::to_owned))
        .unwrap_or_default()
}

fn io(operation: &str, error: &rusqlite::Error) -> QError {
    QError::Io {
        path: "query".into(),
        message: format!("{operation}: {error}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::{CacheKey, ResultStore, SqliteStore};
    use qemicore_common::ctx::Ctx;
    use qemicore_common::schema::job::JobSpec;
    use qemicore_common::schema::result::CalcResult;

    fn fixture() -> (JobSpec, CalcResult) {
        let spec = JobSpec::from_json(
            r#"{"mol":{"geom":"H 0 0 0\nH 0 0 0.74"},"method":{"method":"RHF","basis":"STO-3G"}}"#,
        )
        .unwrap();
        let mut result = crate::execute(&Ctx::new(), &spec).unwrap();
        result.unc.terms = vec![ErrorTerm::symmetric(
            TermKind::Numeric,
            0.01,
            ConfidenceBasis::Bound,
        )];
        result.run.experiment = Some("first".into());
        (spec, result)
    }

    #[test]
    fn repeated_campaign_queries_keep_the_selected_occurrences_budget() {
        let (mut spec, first) = fixture();
        let mut campaign = Campaign::in_memory().unwrap();
        spec.task.experiment = Some("first".into());
        let a = campaign.add(&spec).unwrap();
        campaign.finish(a, &first).unwrap();
        spec.task.experiment = Some("second".into());
        let b = campaign.add(&spec).unwrap();
        let mut second = first.clone();
        second.run.experiment = Some("second".into());
        second.run.intent = Some("second submission".into());
        second.energy.total += 0.25;
        second.unc.terms[0].plus = 0.2;
        second.unc.terms.push(ErrorTerm::symmetric(
            TermKind::Numeric,
            0.3,
            ConfidenceBasis::Heuristic,
        ));
        campaign.finish(b, &second).unwrap();
        for (experiment, expected) in [(None, &first), (Some("second"), &second)] {
            let rows = select(
                campaign.connection(),
                &Query {
                    experiment: experiment.map(str::to_owned),
                    ..Query::default()
                },
            )
            .unwrap();
            assert_eq!(rows.len(), 1);
            assert_eq!(rows[0].terms, expected.unc.terms);
            assert_eq!(rows[0].experiment, expected.run.experiment);
            assert_eq!(rows[0].e_total.to_bits(), expected.energy.total.to_bits());
            let (minus, plus) = expected.unc.total();
            assert_eq!(rows[0].unc_total.to_bits(), minus.max(plus).to_bits());
        }
        let explained = explain_in(campaign.connection(), &first.run.id)
            .unwrap()
            .unwrap();
        assert_eq!(explained.row.terms, first.unc.terms);
        assert_eq!(
            explained.result.to_json().unwrap(),
            first.to_json().unwrap()
        );
        // Equal-budget duplicates still choose one deterministic whole record.
        second.unc = first.unc.clone();
        campaign.finish(b, &second).unwrap();
        let rows = select(campaign.connection(), &Query::default()).unwrap();
        assert_eq!(rows[0].experiment, first.run.experiment);
    }

    #[test]
    fn cache_replacement_cannot_replace_a_campaign_rows_error_terms() {
        let (spec, first) = fixture();
        let dir =
            std::env::temp_dir().join(format!("qemicore-query-source-{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let path = dir.join("results.qdb");
        let mut campaign = Campaign::open(&path).unwrap();
        let id = campaign.add(&spec).unwrap();
        campaign.finish(id, &first).unwrap();
        let mut store = SqliteStore::open(&path).unwrap();
        let key = CacheKey::of(&spec).unwrap();
        let mut replacement = first.clone();
        replacement.run.experiment = Some("store".into());
        replacement.unc.terms[0].plus = 0.4;
        store.record(&key, &replacement, None).unwrap();
        let rows = select(campaign.connection(), &Query::default()).unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].origin, "campaign");
        assert_eq!(rows[0].terms, first.unc.terms);
        let rows = select(
            campaign.connection(),
            &Query {
                experiment: Some("store".into()),
                ..Query::default()
            },
        )
        .unwrap();
        assert_eq!(rows[0].origin, "store");
        assert_eq!(rows[0].terms, replacement.unc.terms);
        let explained = explain_in(campaign.connection(), &first.run.id)
            .unwrap()
            .unwrap();
        assert_eq!(explained.row.terms, explained.result.unc.terms);
        assert_eq!(
            explained.result.to_json().unwrap(),
            first.to_json().unwrap()
        );
        drop(store);
        drop(campaign);
        std::fs::remove_file(path).unwrap();
        std::fs::remove_dir(dir).unwrap();
    }

    #[test]
    fn a_zero_query_limit_returns_no_rows() {
        let (spec, result) = fixture();
        let mut campaign = Campaign::in_memory().unwrap();
        let id = campaign.add(&spec).unwrap();
        campaign.finish(id, &result).unwrap();
        assert!(
            select(
                campaign.connection(),
                &Query {
                    limit: Some(0),
                    ..Query::default()
                }
            )
            .unwrap()
            .is_empty()
        );
    }

    #[test]
    fn duplicate_membership_preserves_order_versions_and_unique_row_limits() {
        let (mut spec, template) = fixture();
        let mut campaign = Campaign::in_memory().unwrap();
        let mut expected = Vec::new();
        // Synthetic query fixtures: no claim that copied energies represent
        // these geometries or engine versions. Reverse insertion and repeated
        // occurrences distinguish query order from insertion/key-set order.
        for index in (0..48).rev() {
            spec.mol.geom = format!("H 0 0 0\nH 0 0 {}", 1 + index);
            let hash = CacheKey::of(&spec).unwrap().spec_hash;
            for version in ["fixture-b", "fixture-a"] {
                for occurrence in 0..3 {
                    let mut result = template.clone();
                    result.run.id = format!("fixture-{index}-{version}");
                    result.run.version = version.into();
                    result.run.experiment = Some(format!("occurrence-{occurrence}"));
                    result.unc.terms[0].minus = f64::from(index + 1);
                    result.unc.terms[0].plus = f64::from(index + 1);
                    let id = campaign.add(&spec).unwrap();
                    campaign.finish(id, &result).unwrap();
                }
                expected.push((index, hash.clone(), version.to_owned()));
            }
        }
        expected.sort();
        let rows = select(campaign.connection(), &Query::default()).unwrap();
        assert_eq!(rows.len(), expected.len());
        for (row, (index, hash, version)) in rows.iter().zip(&expected) {
            assert_eq!(&row.spec_hash, hash);
            assert_eq!(&row.engine_version, version);
            assert_eq!(row.unc_total.to_bits(), f64::from(index + 1).to_bits());
            assert_eq!(row.experiment.as_deref(), Some("occurrence-0"));
            assert_eq!(row.origin, "campaign");
        }
        for limit in [0, 1, 2, 17, 96, 100] {
            let limited = select(
                campaign.connection(),
                &Query {
                    limit: Some(limit),
                    ..Query::default()
                },
            )
            .unwrap();
            assert_eq!(limited, rows[..limit.min(rows.len())]);
        }
    }

    #[test]
    fn an_unknown_payload_term_is_refused_instead_of_silently_dropped() {
        let (spec, result) = fixture();
        let mut campaign = Campaign::in_memory().unwrap();
        let id = campaign.add(&spec).unwrap();
        campaign.finish(id, &result).unwrap();
        let mut payload: serde_json::Value =
            serde_json::from_str(&result.to_json().unwrap()).unwrap();
        payload["unc"]["terms"][0]["kind"] = "future_term".into();
        campaign
            .connection()
            .execute(
                "UPDATE result SET payload = ?1 WHERE job_id = ?2",
                params![payload.to_string(), id],
            )
            .unwrap();
        assert!(select(campaign.connection(), &Query::default()).is_err());
        assert!(explain_in(campaign.connection(), &result.run.id).is_err());
    }
}
