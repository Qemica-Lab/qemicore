//! Source-replayed uniform-only enclosure, separate from pre-uniform evidence.
use serde::{Deserialize, Serialize};

/// Version of the public source/control binding.
pub const METHOD: &str = "native-job-flagged-uniform-enclosure/1";
/// Scope of the final comparison, not a compiled-circuit certificate.
pub const MODEL: &str = "Exact integer-controlled flagged uniform preparation at the same finite SF/DF successful Hermitian contractions, root aliases, lambda and restoration; identity on failure and positive inner reflection. Base SF/DF evidence is the pre-uniform reference. Only the explicit combined AO/active/encoding/uniform correction uses outward addition; synthesis, QPE and physical accuracy are not certified.";

/// Exact register controls with inclusive probability endpoints.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[cfg_attr(feature = "json-schema", schemars(rename = "UniformBoundRegister"))]
pub struct Register {
    /// Predicate cardinality.
    pub valid_states: u64,
    /// Padded register width.
    pub index_bits: u32,
    /// Exact dyadic-turn width.
    pub angle_bits: u32,
    /// Decimal integer numerator; absent iff every index is valid.
    pub numerator: Option<String>,
    /// Inclusive failure probability endpoints.
    pub failure: [f64; 2],
    /// Inclusive success probability endpoints.
    pub success: [f64; 2],
}

/// One actual compact root-alias row.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[cfg_attr(feature = "json-schema", schemars(rename = "UniformBoundBranch"))]
pub struct Branch {
    /// Original factor label (zero is one-body).
    pub label: usize,
    /// Exact alias numerator as decimal, without binary64 truncation.
    pub count: String,
    /// Inclusive exact alias probability endpoints.
    pub probability: [f64; 2],
    /// Actual conditional preparation.
    pub preparation: Register,
    /// Dimensionless conditional envelope upper bound.
    pub operator_upper: f64,
    /// Root-success-weighted contribution in Hartree.
    pub weighted_upper_ha: f64,
}

/// Uniform replacement only; base coefficient/orbital error is not counted twice.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[cfg_attr(feature = "json-schema", schemars(rename = "UniformBoundInfo"))]
pub struct Info {
    /// Public binding convention.
    pub method: String,
    /// Native exact-control enclosure convention.
    pub native_method: String,
    /// Explicit model scope.
    pub model: String,
    /// Method of the pre-uniform SF/DF evidence.
    pub base_method: String,
    /// Actual spatial orbital count.
    pub orbitals: usize,
    /// Root alias keep width.
    pub coefficient_bits: u32,
    /// Fixed actual point normalization, interpreted as an exact real.
    pub lambda_ha: f64,
    /// Unchanged actual scalar restoration.
    pub restored_total_ha: f64,
    /// Exact shared root-alias denominator as decimal.
    pub denominator: String,
    /// Actual root register.
    pub root: Register,
    /// Actual compact row order.
    pub branches: Vec<Branch>,
    /// Root-only outward contribution.
    pub root_upper_ha: f64,
    /// Outward sum of conditional contributions.
    pub conditional_upper_ha: f64,
    /// Uniform-only outward norm upper bound.
    pub operator_norm_upper_ha: f64,
    /// Outward final AO/active/encoding/uniform lower correction magnitude.
    pub combined_minus_ha: f64,
    /// Outward final AO/active/encoding/uniform upper correction magnitude.
    pub combined_plus_ha: f64,
}
