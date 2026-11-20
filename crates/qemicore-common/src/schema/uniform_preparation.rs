//! Explicit finite-uniform preparation controls and additive diagnostics.
use serde::{Deserialize, Serialize};

/// Both widths are required; absence of the whole block preserves legacy costs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[cfg_attr(feature = "json-schema", schemars(rename = "UniformPreparationSpec"))]
#[serde(deny_unknown_fields)]
pub struct Spec {
    /// Root preparation angle width, 3..=64 dyadic-turn bits.
    pub root_bits: u32,
    /// Conditional preparation angle width, 3..=64 dyadic-turn bits.
    pub conditional_bits: u32,
}

/// Explicit inclusive preparation windows for an automatic allocation search.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Window {
    /// Smallest root preparation width, 3..=64.
    pub min_root_bits: u32,
    /// Largest root width, at least min_root_bits and at most 64.
    pub max_root_bits: u32,
    /// Smallest conditional preparation width, 3..=64.
    pub min_conditional_bits: u32,
    /// Largest conditional width, at least min_conditional_bits and at most 64.
    pub max_conditional_bits: u32,
}

/// Additive result counterpart of Window; future fields remain readable.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct WindowInfo {
    /// Inclusive minimum root width.
    pub min_root_bits: u32,
    /// Inclusive maximum root width.
    pub max_root_bits: u32,
    /// Inclusive minimum conditional width.
    pub min_conditional_bits: u32,
    /// Inclusive maximum conditional width.
    pub max_conditional_bits: u32,
}

/// Actual preparation widths and uniform-only error for one allocation candidate.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct AllocationInfo {
    /// Actual root width used for both analysis and native logical costs.
    pub root_bits: u32,
    /// Actual conditional width used for both analysis and native logical costs.
    pub conditional_bits: u32,
    /// Uniform-only replacement bound in Hartree, before assigning QPE.
    pub bound: f64,
}

/// Physical padded-register preparation, without postselection.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[cfg_attr(
    feature = "json-schema",
    schemars(rename = "UniformPreparationRegister")
)]
pub struct Register {
    /// Number of indices satisfying the predicate, including zero-weight rows.
    pub valid_states: u64,
    /// Register size is two to this power.
    pub index_bits: u32,
    /// Explicit nearest-dyadic-turn angle width.
    pub angle_bits: u32,
    /// Direct probability of the failed flag.
    pub failure_probability: f64,
    /// Direct probability of the successful flag.
    pub success_probability: f64,
    /// Measured normalization residual, not an enclosure.
    pub normalization_residual: f64,
    /// Whether one ideal amplification round can reach certainty.
    pub exact_target_reachable: bool,
}

/// One-body label zero, followed by actual (possibly compact) factor labels.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[cfg_attr(feature = "json-schema", schemars(rename = "UniformPreparationBranch"))]
pub struct Branch {
    /// Original diagnostic label; empty DF factors are absent.
    pub label: usize,
    /// Actual finite-alias root probability.
    pub probability: f64,
    /// Conditional register and failure diagnostics.
    pub preparation: Register,
    /// Dimensionless conditional operator envelope before root weighting.
    pub operator_bound: f64,
    /// Root-success-weighted contribution in Hartree.
    pub weighted_bound: f64,
}

/// Uniform-only term; coefficient and optional orbital errors remain separate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[cfg_attr(feature = "json-schema", schemars(rename = "UniformPreparationInfo"))]
pub struct Info {
    /// Versioned register/composition adapter.
    pub method: String,
    /// Version of the explicit-width native cost variant.
    pub cost_method: String,
    /// Requested root width, including an unused all-valid register angle.
    pub root_bits: u32,
    /// Requested shared conditional width.
    pub conditional_bits: u32,
    /// Actual padded root preparation.
    pub root: Register,
    /// Compact root-alias output order.
    pub branches: Vec<Branch>,
    /// Root-only replacement contribution in Hartree.
    pub root_bound: f64,
    /// Sum of weighted conditional contributions in Hartree.
    pub conditional_bound: f64,
    /// Point-arithmetic uniform-only sum; descriptive when enclosure is present.
    pub bound: f64,
    /// Explicit circuit and remaining-error conventions.
    pub convention: String,
    /// Optional outward enclosure bound to the actual pre-uniform SF/DF operator.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enclosure: Option<super::uniform_bound::Info>,
}
