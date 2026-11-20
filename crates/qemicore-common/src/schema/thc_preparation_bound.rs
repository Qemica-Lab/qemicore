//! Actual source/control binding for finite THC and flagged preparation.
use serde::{Deserialize, Serialize};

/// Public source/control and nonduplicated-budget convention.
pub const METHOD: &str = "native-job-thc-preparation-enclosure/1";
/// Scope of the final comparison; the separate base evidence stays unchanged.
pub const MODEL: &str = "Actual live padded triangular/sentinel THC preparation controls bound to the source-replayed finite-THC operator, fixed lambda and unchanged scalar restoration. Exact integer turns enclose success/failure and positive identity on failure. The total replaces base THC and legacy preparation terms; fitting, coefficients, orbital angles and preparation are counted once. Base THC evidence is the pre-preparation reference and point diagnostics are descriptive. Only the explicit combined AO/active/THC/preparation correction uses outward addition. Ideal spin/pair-order/SELECT; synthesis, QPE and physical accuracy are not certified. Cache reuse requires full native source replay.";

/// Wire declarations are authenticated by complete native job replay only.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[cfg_attr(feature = "json-schema", schemars(rename = "ThcPreparationBoundInfo"))]
pub struct Info {
    /// Public binding convention.
    pub method: String,
    /// Native preparation enclosure convention.
    pub native_method: String,
    /// Explicit scope and omissions.
    pub model: String,
    /// Method of the unchanged pre-preparation THC evidence.
    pub base_method: String,
    /// Actual active spatial count.
    pub orbitals: usize,
    /// Actual selected retained leaf count.
    pub leaves: usize,
    /// Actual fixed normalization in Hartree.
    pub lambda_ha: f64,
    /// Unchanged actual total scalar restoration in Hartree.
    pub restored_total_ha: f64,
    /// Exact padded-register controls and inclusive probability endpoints.
    pub register: super::uniform_bound::Register,
    /// Inclusive positive identity coefficient on failure in Hartree.
    pub failure_identity_ha: [f64; 2],
    /// Preparation-only outward discrepancy upper bound.
    pub preparation_upper_ha: f64,
    /// Outward sum of base THC and preparation discrepancies, counted once.
    pub operator_norm_upper_ha: f64,
    /// Outward final AO/active/THC/preparation lower correction magnitude.
    pub combined_minus_ha: f64,
    /// Outward final AO/active/THC/preparation upper correction magnitude.
    pub combined_plus_ha: f64,
}
