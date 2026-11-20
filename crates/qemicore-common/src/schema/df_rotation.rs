//! Additive metadata for native DF orbital-angle replacement diagnostics.
use serde::{Deserialize, Serialize};

/// One-body branch followed by each original factor, including empty factors.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct DfRotationBranchInfo {
    /// Actual finite root weight in Hartree.
    pub encoded_weight: f64,
    /// Finite conditional coefficient L1 norm.
    pub encoded_norm: f64,
    /// Bound on the spin-summed conditional operator change.
    pub conditional_bound: f64,
    /// Weighted rotation-only contribution in Hartree.
    pub bound: f64,
    /// Measured ideal-angle reconstruction residual, not an error enclosure.
    pub reconstruction_residual: f64,
    /// Number of adjacent-plane angles across retained orbital columns.
    pub angles: usize,
}

/// Rotation-only budget term alongside the existing DF coefficient budget.
/// Unknown fields remain readable under the additive result-schema policy.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct DfRotationPrecisionInfo {
    /// Version of the composed native coefficient/rotation model.
    pub method: String,
    /// Root and conditional alias width used by this DF row.
    pub coefficient_bits: u32,
    /// Nearest-dyadic-turn angle width used by this DF row.
    pub rotation_bits: u32,
    /// One-body and original-factor-order diagnostics.
    pub branches: Vec<DfRotationBranchInfo>,
    /// Existing coefficient-only contribution, not added a second time.
    pub coefficient_bound: f64,
    /// Sum of rotation-only contributions; added once to the DF budget.
    pub rotation_bound: f64,
    /// Coefficient plus rotation error, not a complete accuracy certificate.
    pub combined_bound: f64,
    /// Operator, quantization, scalar restoration and omission conventions.
    pub convention: String,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rotation_metadata_round_trips_and_accepts_future_result_fields() {
        let value = serde_json::json!({
            "method":"test", "coefficient_bits":10, "rotation_bits":16,
            "branches":[{"encoded_weight":0.0,"encoded_norm":0.0,
                "conditional_bound":0.0,"bound":0.0,"reconstruction_residual":0.0,
                "angles":0,"future_branch":true}],
            "coefficient_bound":0.01,"rotation_bound":0.001,
            "combined_bound":0.011,"convention":"fixed restoration","future":true
        });
        let a: DfRotationPrecisionInfo = serde_json::from_value(value).unwrap();
        let b: DfRotationPrecisionInfo =
            serde_json::from_str(&serde_json::to_string(&a).unwrap()).unwrap();
        assert_eq!(a, b);
        assert_eq!(a.branches[0].angles, 0);
    }
}
