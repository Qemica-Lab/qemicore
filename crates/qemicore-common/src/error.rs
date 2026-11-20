//! Structured error taxonomy.
//!
//! Three properties make this a public contract rather than an implementation
//! detail, and all three constrain how it may evolve:
//!
//! 1. **Stable string codes.** `SCF_NO_CONV` appears identically in JSON, in the
//!    campaign database, in `report.md`, and in the published code list that
//!    Qemica's remediation policy keys off. The code is decoupled from the Rust
//!    variant name so renaming a variant is not a breaking change for the GUI.
//! 2. **Structured context, not formatted strings.** Callers branch on fields;
//!    only the `Display` impl renders prose.
//! 3. **`#[non_exhaustive]`.** New variants are additive and do not break
//!    downstream `match`es.

use serde::{Deserialize, Serialize};

/// Convenience alias used throughout the workspace.
pub type Result<T, E = QError> = std::result::Result<T, E>;

/// Severity of a diagnostic. A `Warning` never fails a job but is always
/// surfaced: silent degradation is not allowed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "lowercase")]
pub enum Severity {
    /// Informational; recorded in provenance only.
    Info,
    /// Degraded capability. The job succeeds; the warning is reported.
    Warning,
    /// The job did not produce a usable result.
    Error,
}

/// The workspace error type.
///
/// Serializable in both directions: Qemicore writes it into `result.json` and
/// Qemica reads it back, so `Deserialize` is part of the contract too.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, thiserror::Error, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(tag = "code")]
pub enum QError {
    /// SCF reached the iteration limit without meeting the convergence criterion.
    #[error(
        "SCF did not converge in {iterations} iterations \
             (residual {residual:e} > {threshold:e}) at {stage}"
    )]
    #[serde(rename = "SCF_NO_CONV")]
    ScfNoConvergence {
        /// Iterations performed before giving up.
        iterations: u32,
        /// Achieved convergence measure.
        residual: f64,
        /// Requested convergence threshold.
        threshold: f64,
        /// Scope path where the failure occurred, e.g. `scf/diis`.
        stage: String,
    },

    /// The SCF converged to a saddle point rather than a minimum.
    #[error("SCF solution is unstable: {lowest_eigenvalue:e} < 0 in the {kind} Hessian")]
    #[serde(rename = "SCF_UNSTABLE")]
    ScfUnstable {
        /// Which stability Hessian was tested (e.g. `internal`, `external`).
        kind: String,
        /// Most negative eigenvalue found.
        lowest_eigenvalue: f64,
    },

    /// A geometry optimization reached its cycle limit without meeting every
    /// convergence criterion.
    ///
    /// Distinct from [`QError::ScfNoConvergence`] and not a wrapper around it:
    /// every SCF along the way converged, and what failed is the search over
    /// nuclear positions. A caller that retries an SCF failure by loosening the
    /// threshold or changing the guess would be doing nothing useful here,
    /// where the answer is a different starting structure or more cycles.
    #[error(
        "geometry optimization did not converge in {cycles} cycles \
             (max force {max_force:e} > {force_threshold:e}, \
              max displacement {max_displacement:e} > {displacement_threshold:e})"
    )]
    #[serde(rename = "OPT_NO_CONV")]
    OptNoConvergence {
        /// Cycles taken before giving up.
        cycles: u32,
        /// Largest gradient component reached, Hartree per Bohr.
        max_force: f64,
        /// Threshold it was tested against.
        force_threshold: f64,
        /// Largest displacement of the last step, Bohr.
        max_displacement: f64,
        /// Threshold it was tested against.
        displacement_threshold: f64,
    },

    /// The requested accuracy could not be reached within the compute budget
    /// (the accuracy contract failing honestly rather than silently
    /// returning a number that misses its target).
    #[error(
        "target uncertainty {target} not reachable within budget \
             (best achieved {achieved})"
    )]
    #[serde(rename = "TARGET_UNREACHABLE")]
    TargetUnreachable {
        /// Requested tolerance, rendered with units.
        target: String,
        /// Best tolerance achievable within the budget.
        achieved: String,
    },

    /// A job exceeded its declared memory budget (admission control).
    #[error("memory budget exceeded: requested {requested_bytes} B, {available_bytes} B available")]
    #[serde(rename = "MEM_EXCEEDED")]
    MemoryExceeded {
        /// Bytes the allocation asked for.
        requested_bytes: u64,
        /// Bytes remaining in the budget.
        available_bytes: u64,
    },

    /// The job was cancelled through [`crate::ctx::CancelToken`].
    #[error("cancelled at {stage}")]
    #[serde(rename = "CANCELLED")]
    Cancelled {
        /// Scope path at the point of cancellation.
        stage: String,
    },

    /// Malformed or self-inconsistent input (bad geometry, impossible
    /// charge/multiplicity combination, unknown basis).
    #[error("invalid input: {field}: {message}")]
    #[serde(rename = "INVALID_INPUT")]
    InvalidInput {
        /// Dotted path of the offending field, e.g. `mol.mult`.
        field: String,
        /// What is wrong with it.
        message: String,
    },

    /// A capability was requested that this build does not provide (a
    /// feature-gated backend, a method not yet implemented).
    #[error("unsupported: {what}{}", .hint.as_deref().map(|h| format!(" ({h})")).unwrap_or_default())]
    #[serde(rename = "UNSUPPORTED")]
    Unsupported {
        /// The capability that was requested.
        what: String,
        /// Optional guidance, e.g. which feature flag enables it.
        hint: Option<String>,
    },

    /// Numerical failure from the tensor layer (singular matrix, non-convergent
    /// decomposition). Kept generic because `qemicore-common` must not depend on
    /// `qemicore-tensor`.
    #[error("numerical failure in {operation}: {message}")]
    #[serde(rename = "NUMERIC")]
    Numeric {
        /// Operation that failed, e.g. `cholesky`.
        operation: String,
        /// Detail.
        message: String,
    },

    /// Filesystem or serialization failure. `std::io::Error` is not
    /// serializable, so it is captured structurally at the boundary.
    #[error("io error at {path}: {message}")]
    #[serde(rename = "IO")]
    Io {
        /// Path involved, or a description of the stream.
        path: String,
        /// Underlying message.
        message: String,
    },

    /// A bug in Qemicore. Distinct from every other variant because it is never
    /// the user's fault and never has a remediation.
    #[error("internal error at {location}: {message}")]
    #[serde(rename = "INTERNAL")]
    Internal {
        /// Source location or scope path.
        location: String,
        /// Detail.
        message: String,
    },
}

impl QError {
    /// The stable identifier published in the error-code list.
    ///
    /// This string is an API. Changing one is a breaking change for the GUI
    /// and for any pipeline branching on exit codes.
    #[must_use]
    pub fn code(&self) -> &'static str {
        match self {
            Self::ScfNoConvergence { .. } => "SCF_NO_CONV",
            Self::OptNoConvergence { .. } => "OPT_NO_CONV",
            Self::ScfUnstable { .. } => "SCF_UNSTABLE",
            Self::TargetUnreachable { .. } => "TARGET_UNREACHABLE",
            Self::MemoryExceeded { .. } => "MEM_EXCEEDED",
            Self::Cancelled { .. } => "CANCELLED",
            Self::InvalidInput { .. } => "INVALID_INPUT",
            Self::Unsupported { .. } => "UNSUPPORTED",
            Self::Numeric { .. } => "NUMERIC",
            Self::Io { .. } => "IO",
            Self::Internal { .. } => "INTERNAL",
        }
    }

    /// Position of this variant in the published catalogue.
    ///
    /// # Why an index rather than a test
    ///
    /// The catalogue that `qemicore codes` prints — and that ships as a
    /// versioned release artifact — is a hand-built
    /// `vec![]` in `qemicore_workflow`. A new `QError` variant added without a
    /// catalogue entry is invisible: the test guarding it was named
    /// `the_code_catalogue_covers_every_variant_uniquely` and actually checked
    /// only for duplicates and `len() >= 10`, so it passed for any new variant.
    ///
    /// This match is exhaustive and lives in the crate that defines the enum,
    /// where `#[non_exhaustive]` does not apply — so a new variant **fails to
    /// compile** until it is given a position. That is the only construct that
    /// turns "the catalogue is complete" into a fact rather than a hope, given
    /// that the catalogue itself is written by hand.
    #[must_use]
    pub fn catalogue_index(&self) -> usize {
        match self {
            Self::ScfNoConvergence { .. } => 0,
            Self::ScfUnstable { .. } => 1,
            Self::TargetUnreachable { .. } => 2,
            Self::MemoryExceeded { .. } => 3,
            Self::Cancelled { .. } => 4,
            Self::InvalidInput { .. } => 5,
            Self::Unsupported { .. } => 6,
            Self::Numeric { .. } => 7,
            Self::Io { .. } => 8,
            Self::Internal { .. } => 9,
            // Appended rather than slotted in beside `ScfNoConvergence` where
            // it reads best. These indices are the published order of
            // `doc/error-codes.json`, so they are append-only: renumbering to
            // keep the enum tidy would silently reorder a shipped artifact that
            // consumers index into.
            Self::OptNoConvergence { .. } => 10,
        }
    }

    /// Number of variants in the published catalogue.
    ///
    /// Bumping this is the second half of adding a variant; the first is the
    /// arm [`QError::catalogue_index`] will not compile without.
    pub const CATALOGUE_LEN: usize = 11;

    /// Process exit code, so pipelines branch on failure *class* without
    /// parsing anything.
    #[must_use]
    pub fn exit_code(&self) -> i32 {
        match self {
            Self::ScfNoConvergence { .. }
            | Self::ScfUnstable { .. }
            | Self::OptNoConvergence { .. } => 10,
            Self::TargetUnreachable { .. } => 11,
            Self::MemoryExceeded { .. } => 12,
            Self::Cancelled { .. } => 130,
            Self::InvalidInput { .. } => 2,
            Self::Unsupported { .. } => 3,
            Self::Numeric { .. } => 20,
            Self::Io { .. } => 74,
            Self::Internal { .. } => 70,
        }
    }

    /// Build an [`QError::Io`] from a `std::io::Error`, which is not itself
    /// serializable.
    pub fn io(path: impl Into<String>, err: &std::io::Error) -> Self {
        Self::Io {
            path: path.into(),
            message: err.to_string(),
        }
    }
}

/// A non-fatal diagnostic attached to a successful result.
///
/// A degraded capability appends here; it never returns success with
/// an unexplained gap. Mirrors the `warnings` channel Qemica already surfaces.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct Warning {
    /// Stable identifier, same namespace as [`QError::code`].
    pub code: String,
    /// Severity; `Warning` by construction for this type.
    pub severity: Severity,
    /// Scope path where it arose.
    pub stage: String,
    /// Human-readable detail.
    pub message: String,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The code list is an API. This test exists so that renaming a variant
    /// cannot silently change a published identifier.
    #[test]
    fn codes_are_stable() {
        let e = QError::ScfNoConvergence {
            iterations: 60,
            residual: 4.1e-5,
            threshold: 1e-8,
            stage: "scf/diis".into(),
        };
        assert_eq!(e.code(), "SCF_NO_CONV");
        assert_eq!(e.exit_code(), 10);
    }

    #[test]
    fn round_trips_through_json() {
        let e = QError::InvalidInput {
            field: "mol.mult".into(),
            message: "must be >= 1".into(),
        };
        let json = serde_json::to_string(&e).expect("serialize");
        assert!(
            json.contains("INVALID_INPUT"),
            "tag must be the stable code: {json}"
        );
        let back: QError = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(back.code(), e.code());
    }
}
