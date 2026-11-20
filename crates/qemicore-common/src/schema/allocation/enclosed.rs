//! Original-source SF allocation; decoding is not source authentication.
use serde::{Deserialize, Serialize};

/// Original-source enclosed prefix/width allocation convention.
pub const METHOD: &str = "native-job-enclosed-sf-allocation/1";
/// Named allowance and omitted accuracy claims.
pub const MODEL: &str = "Original-source enclosed SF allocation: outward AO/active prior plus one finite SF operator discrepancy, including omitted factors, fixed-T-prime normal ordering, coefficients and actual scalar restoration once. Positive remaining QPE rounded downward and used for native logical costs; minimum over the declared ordered-prefix/coefficient family only. Uniform/spin/swap/SELECT/reflection operations remain ideal. Earlier AO integral generation/screening, physical orthonormality, basis/physical accuracy, omitted sectors, synthesis and QPE validity are not certified. Cache reuse requires full native source replay.";

/// Enclosed allocation including explicit root/conditional preparation widths.
pub const UNIFORM_METHOD: &str = "native-job-enclosed-sf-uniform-allocation/1";
/// Finite-preparation search scope, distinct from the ideal-uniform convention.
pub const UNIFORM_MODEL: &str = "Original-source enclosed SF/uniform allocation: outward AO/active prior, then one finite SF operator discrepancy, then actual integer-controlled flagged uniform preparation at fixed aliases, lambda and restoration. Each contribution enters once; positive QPE remainder rounded downward and costed at the actual root/conditional angle widths. Complete declared prefix/coefficient/root/conditional family only. Identity on failed flags, positive inner reflection and ideal spin/swap/SELECT operations; catalyst initialization, synthesis, QPE validity, earlier AO generation/screening and physical accuracy are not certified. Full native source replay authenticates cache reuse.";

/// Complete rank-major, coefficient-major result. Result fields are additive.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[cfg_attr(feature = "json-schema", schemars(rename = "AllocationEnclosedInfo"))]
pub struct Info {
    /// Binding convention.
    pub method: String,
    /// Explicit scope and omissions.
    pub model: String,
    /// Total named allowance, Hartree.
    pub target_ha: f64,
    /// Inclusive actual rank window, clipped to the source count.
    pub ranks: [usize; 2],
    /// Inclusive coefficient window.
    pub coefficient_bits: [u32; 2],
    /// Explicit inclusive preparation windows, absent for ideal-uniform search.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uniform_preparation: Option<crate::schema::uniform_preparation::WindowInfo>,
    /// Original source count, not the retained prefix length.
    pub reference_factors: usize,
    /// Outward directional AO/active correction, Hartree.
    pub prior_correction_ha: [f64; 2],
    /// Maximum directional prior, excluding the SF discrepancy.
    pub prior_bound_ha: f64,
    /// Every candidate, including unsuccessful ones.
    pub candidates: Vec<Candidate>,
    /// Minimum (Toffolis, qubits, steps, rank, coefficient bits), or none.
    pub selected: Option<usize>,
}

/// A single actual prefix/width operator and its remaining cost allowance.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[cfg_attr(
    feature = "json-schema",
    schemars(rename = "AllocationEnclosedCandidate")
)]
pub struct Candidate {
    /// Number of encoded factors, including zero factors within the prefix.
    pub rank: usize,
    /// Actual root and conditional comparator width.
    pub coefficient_bits: u32,
    /// Actual point normalization, Hartree.
    pub lambda_ha: f64,
    /// Actual binary64 total restoration, Hartree.
    pub restored_total_ha: f64,
    /// Scalar, one-body and two-body discrepancy upper bounds, Hartree.
    pub components_ha: [f64; 3],
    /// Outward sum of the three components, Hartree.
    pub operator_norm_upper_ha: f64,
    /// Exact preparation controls and uniform-only enclosure, if searched.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uniform_preparation: Option<Preparation>,
    /// Outward prior + SF discrepancy + optional uniform-only error, in order.
    pub non_qpe_bound_ha: f64,
    /// Downward-rounded positive target remainder, absent when exhausted.
    pub qpe_precision_ha: Option<f64>,
    /// feasible, allowance_exhausted or cost_unavailable.
    pub outcome: String,
    /// Native counts at the actual remainder, only when feasible.
    pub counts: Option<super::SfAllocationCounts>,
}

/// Same conditional register on every SF branch, including zero-weight labels.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[cfg_attr(
    feature = "json-schema",
    schemars(rename = "AllocationEnclosedPreparation")
)]
pub struct Preparation {
    /// Actual root register and enclosed failure probability.
    pub root: crate::schema::uniform_bound::Register,
    /// Actual triangular-pair register shared by all conditionals.
    pub conditional: crate::schema::uniform_bound::Register,
    /// Root failure contribution, Hartree.
    pub root_upper_ha: f64,
    /// Actual-alias-weighted conditional contribution, Hartree.
    pub conditional_upper_ha: f64,
    /// Outward uniform-only total, Hartree; excludes SF/source errors.
    pub operator_norm_upper_ha: f64,
    /// Outward SF plus uniform-only total, before the prior, Hartree.
    pub total_operator_upper_ha: f64,
}
