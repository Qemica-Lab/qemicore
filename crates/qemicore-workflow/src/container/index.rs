//! The queryable half of the result store: derived columns and the error terms as rows.
//!
//! # Why this exists
//!
//! The store's memoization half was nearly free, because the provenance layer
//! already content-hashes the resolved specification and a cache is an index
//! plus a lookup. The other half is not free, and its own motivating query
//! says why: *every result in this campaign with error below 1 kcal/mol* cannot
//! be answered from a `payload` column, because the error terms live inside the
//! JSON. Answering it means the terms are columns, which is a schema expansion
//! and the first migration this container has needed.
//!
//! # The rule this module inherits
//!
//! [`super::sqlite`] principle 1: **the payload is canonical and the columns are
//! a cache of it.** Nothing here is a second definition of a result. Every
//! column is derived from the same [`CalcResult`] that was serialized into
//! `payload` on the same statement, and a reader that wants a field the columns
//! do not have reads the payload. That is what makes the backfill in
//! [`super::sqlite`] correct rather than a guess: it re-derives from the payload
//! exactly what a fresh write would have derived.
//!
//! # Spelling
//!
//! `kind` and `confidence` are written with the spelling `serde` gives them in
//! the result document, obtained by serializing rather than by a second table of
//! names. A user who reads `unc.terms[0].kind` out of a `result.json` and pastes
//! it into a query gets a match; a hand-written `match` arm would eventually not.
//!
//! The first sketch of this table was `unc_term (result_id, kind, value, unit,
//! basis)`. Three deviations, all forced by the type that actually exists:
//! intervals here are asymmetric, so `value` is `minus` and `plus`; the unit is
//! always Hartree, so a `unit` column would record one constant a million times;
//! and `basis` is spelled `confidence`, because in a schema whose other tables
//! carry basis *sets* a column named `basis` holding `heuristic` is a trap.

use qemicore_common::schema::error_term::{Budget, ErrorTerm};
use qemicore_common::schema::result::CalcResult;
use rusqlite::types::Value as SqlValue;

/// Columns both result tables gained in container schema 2.
///
/// One list, read by the `CREATE TABLE` that a fresh database gets and by the
/// `ALTER TABLE` that an old one gets, so the two cannot drift. A test asserts
/// that a migrated container and a fresh one have identical column layouts, and
/// this list is why that assertion can hold.
pub(crate) const INDEX_COLUMNS: &[(&str, &str)] = &[
    ("level", "TEXT"),
    ("method", "TEXT"),
    ("basis", "TEXT"),
    ("formula", "TEXT"),
    ("e_corr", "REAL"),
    ("unc_total", "REAL"),
    ("unc_confidence", "TEXT"),
    ("dominant", "TEXT"),
    ("experiment", "TEXT"),
    ("run_id", "TEXT"),
    ("wall_seconds", "REAL"),
];

/// Columns only the campaign's `result` needs, because the store's row already
/// carries them in its primary key or its own `status`.
///
/// `outcome` is not `result.status`: that column holds the *queue* state
/// (`done`/`failed`), and a job that finished with warnings is `done` there
/// while its result document says `warn`. Querying the queue state for the
/// calculation's outcome would silently merge the two.
pub(crate) const RESULT_ONLY_COLUMNS: &[(&str, &str)] =
    &[("engine_version", "TEXT"), ("outcome", "TEXT")];

/// `",\n name TYPE"` for each column — leading comma, so the list can follow
/// the fixed columns of a `CREATE TABLE` body without one of them having to
/// know how many derived columns come after it.
pub(crate) fn declarations(columns: &[(&str, &str)]) -> String {
    use std::fmt::Write as _;
    columns.iter().fold(String::new(), |mut out, (name, ty)| {
        let _ = write!(out, ",\n                     {name} {ty}");
        out
    })
}

/// `"a, b, c"` — the column names, for an `INSERT` list.
pub(crate) fn names(columns: &[(&str, &str)]) -> String {
    columns
        .iter()
        .map(|(name, _)| *name)
        .collect::<Vec<_>>()
        .join(", ")
}

/// `"?4, ?5, ?6"` — positional placeholders starting at `first`.
pub(crate) fn placeholders(columns: &[(&str, &str)], first: usize) -> String {
    (first..first + columns.len())
        .map(|i| format!("?{i}"))
        .collect::<Vec<_>>()
        .join(", ")
}

/// The derived columns of one result, in [`INDEX_COLUMNS`] order.
///
/// Infallible by construction: a result that deserialized has every field this
/// reads, and a fieldless enum cannot serialize to anything but a string. Both
/// are handled by falling back to `NULL` rather than by panicking, because a
/// store write must not be the thing that ends a campaign.
pub(crate) fn indexed(result: &CalcResult) -> Vec<SqlValue> {
    let (minus, plus) = result.unc.total();
    // The reported interval is two-sided and a filter is one number, so the
    // column is the worse side. A query for "below 1 kcal/mol" that passed a
    // result whose upper deviation was 3 would be answering a question nobody
    // asked.
    let unc_total = minus.max(plus);
    let (method, basis) = split_level(&result.plan.level);
    vec![
        SqlValue::from(result.plan.level.clone()),
        SqlValue::from(method),
        SqlValue::from(basis),
        SqlValue::from(result.formula.clone()),
        result
            .energy
            .correlation
            .map_or(SqlValue::Null, SqlValue::from),
        if unc_total.is_finite() {
            SqlValue::from(unc_total)
        } else {
            SqlValue::Null
        },
        weakest(&result.unc).map_or(SqlValue::Null, SqlValue::from),
        dominant(&result.unc).map_or(SqlValue::Null, SqlValue::from),
        result
            .run
            .experiment
            .clone()
            .map_or(SqlValue::Null, SqlValue::from),
        SqlValue::from(result.run.id.clone()),
        SqlValue::from(result.run.wall_seconds),
    ]
}

/// `"MP2/cc-pVDZ"` into its two halves.
///
/// Split at the **last** separator, not the first: a basis name may carry
/// brackets (`cc-pV[DT]Z`) and a functional label may carry a hyphen, but
/// neither carries a slash, so the last one is the level's own.
fn split_level(level: &str) -> (String, String) {
    level.rsplit_once('/').map_or_else(
        || (level.to_owned(), String::new()),
        |(method, basis)| (method.to_owned(), basis.to_owned()),
    )
}

/// The kind of the largest single term, or `None` when there are no terms.
///
/// "Which approximation dominates this number" is the question the error budget exists to
/// make answerable at campaign scale, and it is a column rather than a join so
/// that asking it does not require reading a million payloads.
fn dominant(budget: &Budget) -> Option<String> {
    budget.dominant().and_then(|term| tag(&term.kind))
}

/// The weakest confidence basis across the terms, which is the budget's own.
fn weakest(budget: &Budget) -> Option<String> {
    tag(&budget.basis()?)
}

/// A fieldless enum's serde spelling, so the column matches the document.
fn tag<T: serde::Serialize>(value: &T) -> Option<String> {
    match serde_json::to_value(value).ok()? {
        serde_json::Value::String(text) => Some(text),
        _ => None,
    }
}

/// One error term as its row, in the column order [`TERM_COLUMNS`] declares.
pub(crate) fn term_values(ordinal: usize, term: &ErrorTerm) -> Vec<SqlValue> {
    vec![
        SqlValue::from(i64::try_from(ordinal).unwrap_or(i64::MAX)),
        tag(&term.kind).map_or(SqlValue::Null, SqlValue::from),
        SqlValue::from(term.minus),
        SqlValue::from(term.plus),
        tag(&term.basis).map_or(SqlValue::Null, SqlValue::from),
        term.coverage.map_or(SqlValue::Null, SqlValue::from),
        term.source.clone().map_or(SqlValue::Null, SqlValue::from),
    ]
}
