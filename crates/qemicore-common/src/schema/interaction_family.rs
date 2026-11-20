//! Nonrecursive controls for comparing retained interaction candidates.
//! These types prepare the family workflow; they do not by themselves add an
//! automatic variant to the ordinary job's `InteractionSpec` dispatch.
use crate::units::Energy;
use serde::{Deserialize, Serialize};

pub mod report;

/// Bounded ordered candidate history admitted by the family workflow.
pub const MAX_CANDIDATES: usize = 128;

/// Explicit optimization quantity, never an unmeasured classical-runtime proxy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[cfg_attr(
    feature = "json-schema",
    schemars(rename = "InteractionFamilyObjective")
)]
#[serde(rename_all = "snake_case")]
pub enum Objective {
    /// Actual final candidate encoding Toffolis, then qubits, steps and input order.
    LogicalToffolis,
}

/// One fixed candidate; nested searches and per-candidate fit-control overrides
/// are intentionally not representable. Input order determines the last tie-break.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[cfg_attr(
    feature = "json-schema",
    schemars(rename = "InteractionFamilyCandidate")
)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Candidate {
    /// C41 truncation in the common full-rank canonical source frame.
    Spectral {
        /// Nonnegative finite eigenvalue-weight threshold, not an error bound.
        spectral_threshold: f64,
    },
    /// One local THC fit; this rank is not a first-passing search ceiling.
    Thc {
        /// Positive leaf count, at least the full spatial dimension for costing.
        rank: usize,
    },
}

/// The existing native THC local objectives, separate from the family cost objective.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum FitObjective {
    /// Relative factor-space residual.
    Factors,
    /// Relative reconstructed integral-tensor residual.
    Integrals,
}

/// Shared local-fit controls. Omission/null resolves to existing native defaults.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct ThcSettings {
    /// Factor or full-integral objective; omission uses factors.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub objective: Option<FitObjective>,
    /// Accepted step ceiling; zero evaluates the initial leaves only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_iterations: Option<usize>,
    /// Relative residual target, not an energy allowance.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub residual_target: Option<f64>,
    /// Positive finite tangent-gradient tolerance.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gradient_tolerance: Option<f64>,
    /// Admitted product-metric eigenvalue ratio.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metric_cutoff: Option<f64>,
}

/// Explicit ordered retained-provider comparison request.
/// Positive/finite controls, duplicates, candidate count and basis-dependent
/// shape are checked by the workflow before source work, not by deserialization.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[cfg_attr(feature = "json-schema", schemars(rename = "InteractionFamilySpec"))]
#[serde(deny_unknown_fields)]
pub struct Spec {
    /// Positive finite native AO source Cholesky threshold, in Hartree.
    pub cholesky_threshold: f64,
    /// Provider-only replacement allowance in the canonical comparison frame.
    pub replacement_target_ha: Energy,
    /// Explicit objective; no implicit best-model or runtime heuristic.
    pub objective: Objective,
    /// One through 128 unique fixed candidates; order is meaningful.
    pub candidates: Vec<Candidate>,
    /// Shared THC controls; refused when no THC candidate exists.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thc: Option<ThcSettings>,
}
