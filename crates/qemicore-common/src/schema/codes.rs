//! The published error-code catalogue as a document.
//!
//! Qemica maps codes to remediation policy, and the list ships
//! as a versioned artifact from the first release — so that a GUI build can be
//! written against a code list it can see, rather than against whatever the
//! engine happens to emit.
//!
//! # Nothing volatile may appear here
//!
//! The document is committed and byte-compared by a gate, the same discipline
//! `manual-gen` states for the method reference: no timestamp, no git hash, no
//! absolute path — **and no package version**, which is the one that is tempting.
//! A version in the body would fail the gate on every release bump, and a gate
//! that fails for a reason nobody caused is switched off within a week.
//!
//! The artifact is versioned two ways that do not have that problem: the
//! [`CODES_SCHEMA`](crate::schema::version::CODES_SCHEMA) field, and the release
//! asset filename.

use serde::{Deserialize, Serialize};

/// The published catalogue.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct CodeCatalogue {
    /// Document schema version, e.g. `codes/0.1`.
    pub schema: String,
    /// Every code, in catalogue order.
    pub codes: Vec<CodeEntry>,
}

/// One error code, its exit status, and what it means.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct CodeEntry {
    /// Stable code, e.g. `SCF_NO_CONV`.
    pub code: String,
    /// Process exit status this code produces.
    pub exit_code: i32,
    /// What it means, and the remediation where there is one.
    pub meaning: String,
}
