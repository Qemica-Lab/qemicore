//! Invocation-local evidence from native cache recomputation audits.
use serde::{Deserialize, Serialize};

/// An audit never labels an unselected or unreused entry as verified.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum AuditOutcome {
    /// No reusable entry was returned; normal calculation/freshness rules ran.
    NotReused,
    /// A reusable entry was outside this deterministic sample.
    NotSelected,
    /// Every compared typed scientific field matched the native recomputation.
    Matched,
    /// At least one field differed; the audit fails without replacing the entry.
    Mismatch,
    /// Native recomputation failed; its original error is retained.
    RecomputeFailed,
}

/// Small, additive report. This describes this invocation, not a permanent
/// certification of the database or of physical accuracy.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct CacheAudit {
    /// Versioned comparison and sampling convention.
    pub method: String,
    /// One selected key bucket in this many; one audits every reusable entry.
    pub sample_every: u64,
    /// Whether an entry was selected and how its recomputation ended.
    pub outcome: AuditOutcome,
    /// Number of typed top-level scientific fields compared.
    pub compared_fields: usize,
    /// Fingerprint of the sampled cached scientific fields, when inspected.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cached_digest: Option<String>,
    /// Fingerprint of the successful native recomputation, when available.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recomputed_digest: Option<String>,
    /// Top-level JSON pointers naming differing fields (not their values).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub differing_fields: Vec<String>,
    /// Compared representation, excluded invocation fields and limitations.
    pub model: String,
}
