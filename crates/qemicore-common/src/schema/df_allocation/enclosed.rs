//! Source-enclosed ordinary DF histories, separate from legacy point diagnostics.
use crate::schema::{
    allocation::SfAllocationCounts, uniform_bound, uniform_preparation::WindowInfo,
};
use serde::{Deserialize, Serialize};

/// Public original-source family binding convention.
pub const METHOD: &str = "native-job-enclosed-df-allocation/1";
/// Named allowance, actual controls and exclusions.
pub const MODEL: &str = "Original-source enclosed DF allocation: outward AO/active prior, then one finite DF discrepancy including truncation, numerical control generation, coefficients, integer orbital angles, normal ordering and actual restoration once, then optional actual flagged uniform-only preparation. Positive remaining QPE rounded downward and costed at selected widths. Complete declared threshold/coefficient/orbital/root/conditional family only; independent encoding searches are not cross-representation selection. Prior provenance requires full native source replay before cache reuse. Earlier AO generation/screening, physical orthonormality and accuracy, catalyst initialization, synthesis and QPE validity are not certified.";

/// Complete resource-level history, including when no DF row can be costed.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[cfg_attr(feature = "json-schema", schemars(rename = "DfAllocationEnclosedInfo"))]
pub struct Info {
    /// Public binding convention.
    pub method: String,
    /// Native supplied-source allocator.
    pub native_method: String,
    /// Explicit scientific scope.
    pub model: String,
    /// Requested total named allowance, Hartree.
    pub target_ha: f64,
    /// Declared strictly increasing C41 thresholds.
    pub thresholds_ha: Vec<f64>,
    /// Inclusive actual comparator widths.
    pub coefficient_bits: [u32; 2],
    /// Inclusive actual orbital widths; equal endpoints for fixed explicit width.
    pub rotation_bits: [u32; 2],
    /// Optional finite-preparation windows; None means ideal uniform operations.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uniform_preparation: Option<WindowInfo>,
    /// Complete actual reference factor count, unrecompressed for retained sources.
    pub reference_factors: usize,
    /// Directional outward AO/active prior, Hartree.
    pub prior_correction_ha: [f64; 2],
    /// Maximum directional prior; excludes DF and uniform discrepancies.
    pub prior_bound_ha: f64,
    /// Every threshold/coefficient/orbital/root/conditional candidate, in order.
    pub candidates: Vec<Candidate>,
    /// Complete-family minimum, absent when no representable candidate is feasible.
    pub selected: Option<usize>,
}

/// One actual declared representation, including unsupported empty spectra.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[cfg_attr(
    feature = "json-schema",
    schemars(rename = "DfAllocationEnclosedCandidate")
)]
pub struct Candidate {
    /// Position in the threshold family.
    pub threshold_index: usize,
    /// Applied threshold, Hartree; not itself an error bound.
    pub threshold_ha: f64,
    /// Retained nonempty factors.
    pub rank: usize,
    /// Retained eigenvalues.
    pub eigenvectors: usize,
    /// Actual comparator width.
    pub coefficient_bits: u32,
    /// Actual integer-turn orbital width.
    pub rotation_bits: u32,
    /// Root/conditional widths retained even for unsupported empty candidates.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preparation_bits: Option<[u32; 2]>,
    /// Actual native binary64 restoration with separate core/common constants.
    pub restored_total_ha: f64,
    /// Original-source finite DF comparison, absent for no retained factors.
    pub operator: Option<Operator>,
    /// Additional exact-control uniform evidence, never a point-probability proxy.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preparation: Option<Preparation>,
    /// Outward prior + DF + optional uniform-only discrepancy, in that order.
    pub non_qpe_bound_ha: Option<f64>,
    /// Downward positive remaining QPE allowance, Hartree.
    pub qpe_precision_ha: Option<f64>,
    /// feasible, no_retained_factors, allowance_exhausted or cost_unavailable.
    pub outcome: String,
    /// Actual logical counts, only when feasible.
    pub counts: Option<SfAllocationCounts>,
}

/// Native source comparison before optional uniform preparation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct Operator {
    /// Spatial source dimension.
    pub orbitals: usize,
    /// Actual native point normalization, Hartree.
    pub lambda_ha: f64,
    /// Scalar, one-body and two-body discrepancy upper bounds, Hartree.
    pub components_ha: [f64; 3],
    /// Outward component sum, Hartree.
    pub operator_norm_upper_ha: f64,
}

/// Exact compact root aliases and branch-specific preparation controls.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[cfg_attr(
    feature = "json-schema",
    schemars(rename = "DfAllocationEnclosedPreparation")
)]
pub struct Preparation {
    /// Exact common integer denominator, decimal encoded.
    pub denominator: String,
    /// Exact root controls and enclosed probabilities.
    pub root: uniform_bound::Register,
    /// Compact original labels, exact counts and branch evidence.
    pub branches: Vec<uniform_bound::Branch>,
    /// Root failure contribution, Hartree.
    pub root_upper_ha: f64,
    /// Root-weighted conditional failure contribution, Hartree.
    pub conditional_upper_ha: f64,
    /// Uniform-only operator bound, excluding source DF and prior errors.
    pub operator_norm_upper_ha: f64,
}
