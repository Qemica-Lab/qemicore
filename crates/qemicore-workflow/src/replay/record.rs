//! The replay record: a result together with everything needed to run it
//! again and to say which build ran it the first time.
//!
//! A `result.json` names its request by an eight-character run id and its
//! build by a version number. That is enough to *identify* a calculation and
//! not enough to *repeat* it: the request is not in the file. A record is the
//! unit that can be replayed — the resolved request, the result it produced,
//! the release identity and platform of the build, and the memory ceiling the
//! run was given, which is part of what the result reports.
//!
//! # What a record changes about the result it holds
//!
//! One thing: `run.wall_seconds` is written as zero, `run.cached` as false
//! and `cache_audit` is dropped. Those describe one invocation and are
//! excluded from every comparison (see [`crate::replay`]); leaving the clock
//! in would make two records of one calculation differ in their bytes for a
//! reason nobody caused, and an archive of records could then never be
//! checked by regenerating it. Every other member is the result as computed.
//!
//! # Requests and results are held as JSON, not as typed values
//!
//! A record must stay readable by a later release, whose `JobSpec` and
//! `CalcResult` will have grown. Holding the two documents as JSON means a
//! record always parses; whether this build can *replay* it is then a
//! question the replay answers with a reason, rather than a parse error
//! about a member the reader has never heard of.

use qemicore_common::ctx::Ctx;
use qemicore_common::schema::job::JobSpec;
use qemicore_common::schema::result::CalcResult;
use qemicore_common::{QError, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::release::{self, Release};

/// The schema of a replay record.
pub const RECORD_SCHEMA: &str = "qemicore.replay-record/1";

/// Which door a record's request goes through.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    /// A `JobSpec`, run by [`crate::execute()`]: every molecular and cell
    /// calculation and every resource estimate of one.
    Job,
    /// A quantum request (`qemicore.quantum-request/1`), run by
    /// [`crate::quantum::execute`].
    Quantum,
}

/// A recorded run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Record {
    /// [`RECORD_SCHEMA`].
    pub schema: String,
    /// Which door the request goes through.
    pub kind: Kind,
    /// The build that produced the result.
    pub release: Release,
    /// The platform class of that build ([`release::platform`]).
    pub platform: String,
    /// The memory ceiling the run was given, in bytes. A job's result repeats
    /// it under `run`; a quantum result does not, so it is recorded here for
    /// both.
    pub memory_limit_bytes: u64,
    /// Full content hash of the resolved request. A job's run id is its
    /// first eight characters.
    pub request_hash: String,
    /// The resolved request: every setting spelled out, so that replaying it
    /// under a build with different defaults is still the same calculation.
    pub request: Value,
    /// The result document, invocation-only members cleared as the module
    /// documentation says.
    pub result: Value,
}

fn internal(location: &str, error: &serde_json::Error) -> QError {
    QError::Internal {
        location: format!("replay::record::{location}"),
        message: error.to_string(),
    }
}

impl Record {
    /// Parse a record.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for text that is not a record of
    /// [`RECORD_SCHEMA`], naming what the reader stopped at.
    pub fn from_json(text: &str) -> Result<Self> {
        let record: Self = serde_json::from_str(text).map_err(|e| QError::InvalidInput {
            field: "replay.record".into(),
            message: format!("not a replay record: {e}"),
        })?;
        if record.schema != RECORD_SCHEMA {
            return Err(QError::InvalidInput {
                field: "replay.record".into(),
                message: format!(
                    "record schema {:?}; this build reads {RECORD_SCHEMA:?}",
                    record.schema
                ),
            });
        }
        Ok(record)
    }

    /// Render a record: pretty-printed, members in a fixed order, with a
    /// trailing newline. The bytes are a function of the record alone.
    ///
    /// # Errors
    /// [`QError::Internal`] if serialization fails.
    pub fn to_json(&self) -> Result<String> {
        serde_json::to_string_pretty(self)
            .map(|text| format!("{text}\n"))
            .map_err(|e| internal("to_json", &e))
    }

    /// BLAKE3, in hex, of the result document in its compact serialization:
    /// what a capsule index lists as the result's hash. Bit-exact — unlike a
    /// request's content hash it does not fold the two zeros together,
    /// because here they are different results.
    ///
    /// # Errors
    /// [`QError::Internal`] if serialization fails.
    pub fn result_hash(&self) -> Result<String> {
        let bytes = serde_json::to_vec(&self.result).map_err(|e| internal("result_hash", &e))?;
        Ok(blake3::hash(&bytes).to_hex().to_string())
    }
}

/// Run a job and record it.
///
/// The request is resolved first and the *resolved* document is what runs
/// and what is recorded, so the record's request is exactly the input of the
/// result beside it.
///
/// # Errors
/// What [`crate::execute()`] refuses — a request that cannot run has no
/// result to record — and [`QError::Internal`] if the resolved request does
/// not hash to the id the run reports, which would mean resolution is not a
/// fixed point for this request and a replay could never find it.
pub fn job(ctx: &Ctx, spec: &JobSpec) -> Result<Record> {
    let canonical = crate::settings::canonical_spec(spec)?;
    let request_hash = canonical.content_hash()?;
    let mut result = crate::execute(ctx, &canonical)?;
    if result.run.id != request_hash.short() {
        return Err(QError::Internal {
            location: "replay::record::job".into(),
            message: format!(
                "the resolved request hashes to {} but its run reports id {}",
                request_hash.short(),
                result.run.id
            ),
        });
    }
    clear_invocation(&mut result);
    Ok(Record {
        schema: RECORD_SCHEMA.into(),
        kind: Kind::Job,
        release: release::running()?,
        platform: release::platform(),
        memory_limit_bytes: ctx.memory().limit(),
        request_hash: request_hash.to_string(),
        request: serde_json::to_value(&canonical).map_err(|e| internal("job/request", &e))?,
        result: serde_json::to_value(&result).map_err(|e| internal("job/result", &e))?,
    })
}

/// Clear the members of a result that describe one invocation.
pub(super) fn clear_invocation(result: &mut CalcResult) {
    result.run.wall_seconds = 0.0;
    result.run.cached = false;
    result.cache_audit = None;
}

/// Run a quantum request and record it.
///
/// # Errors
/// What [`crate::quantum::parse`], [`crate::quantum::resolve`] and
/// [`crate::quantum::execute`] refuse before a request has an identity.
pub fn quantum(ctx: &Ctx, request_text: &str) -> Result<Record> {
    let resolved = crate::quantum::resolve(&crate::quantum::parse(request_text)?)?;
    let response = crate::quantum::execute(ctx, &resolved)?;
    Ok(Record {
        schema: RECORD_SCHEMA.into(),
        kind: Kind::Quantum,
        release: release::running()?,
        platform: release::platform(),
        memory_limit_bytes: ctx.memory().limit(),
        request_hash: response.content_hash.clone(),
        request: serde_json::to_value(&resolved).map_err(|e| internal("quantum/request", &e))?,
        result: serde_json::to_value(&response).map_err(|e| internal("quantum/result", &e))?,
    })
}

/// Record a request document of either kind: a quantum request is known by
/// its `schema` member, and everything else is read as a job in the
/// container `path` names (TOML or JSON).
///
/// # Errors
/// As [`job`] and [`quantum`], and a job document that does not parse.
pub fn document(ctx: &Ctx, path: &std::path::Path, text: &str) -> Result<Record> {
    let is_quantum = serde_json::from_str::<Value>(text)
        .ok()
        .and_then(|value| {
            value
                .get("schema")
                .and_then(Value::as_str)
                .map(str::to_owned)
        })
        .is_some_and(|schema| schema == crate::quantum::REQUEST_SCHEMA);
    if is_quantum {
        quantum(ctx, text)
    } else {
        job(ctx, &JobSpec::from_container(path, text)?)
    }
}
