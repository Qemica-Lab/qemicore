//! Original-source enclosure histories. Declarations require full native replay;
//! decoding is neither scientific validation nor source authentication.
use super::{FitSettings, Outcome, Spec};
use crate::schema::uniform_bound::Register;
use serde::{Deserialize, Serialize};

/// Result-side controls accept additive fields; input [`Spec`] stays strict.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[cfg_attr(
    feature = "json-schema",
    schemars(rename = "ThcAllocationEnclosedSettings")
)]
pub struct Settings {
    /// Total named finite-model allowance including remaining QPE.
    pub algorithm_target_ha: crate::units::Energy,
    /// Inclusive comparator window.
    pub coefficient_bits: [u32; 2],
    /// Inclusive orbital window.
    pub rotation_bits: [u32; 2],
    /// Inclusive preparation window.
    pub preparation_bits: [u32; 2],
    /// Optional inclusive independent rank family.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rank_window: Option<[usize; 2]>,
}
impl From<Spec> for Settings {
    fn from(s: Spec) -> Self {
        Self {
            algorithm_target_ha: s.algorithm_target_ha,
            coefficient_bits: s.coefficient_bits,
            rotation_bits: s.rotation_bits,
            preparation_bits: s.preparation_bits,
            rank_window: s.rank_window,
        }
    }
}

/// Public ordinary-job binding convention.
pub const METHOD: &str = "native-job-enclosed-thc-allocation/1";
/// Actual transported-provider widths; no newly fitted rank family.
pub const RETAINED_METHOD: &str = "native-job-retained-enclosed-thc-allocation/1";
/// Actual paired active/factor prior, distinct from an AO Cholesky source.
pub const PAIRED_METHOD: &str = "native-paired-enclosed-thc-allocation/1";
/// Original paired finite-input source and complete native allocation scope.
pub const PAIRED_MODEL: &str = "Paired original-source enclosed THC allocation: actual directional AO-to-active comparison plus active-tensor-minus-Hermitian-factor prior, followed by one finite THC/flagged-preparation discrepancy against ALL original active factors. Native fitted J/K correction, fixed normal-ordered h and actual electronic-core/common-ion restoration count fitting and finite controls once. All declared rank/width candidates are retained; positive QPE remainder is rounded downward and native costs determine a deterministic winner. Exhaustion retains the reference row with explicit unmet status. SF/DF searches are independent, not joint representation optimization. No invented AO Cholesky source, global nonlinear optimum, physical ECP/basis accuracy, omitted-sector, catalyst, synthesis or QPE-validity certificate. Full native source/history replay is mandatory.";
/// Separate retained-source allocation scope, not an ordinary MO-fit claim.
pub const RETAINED_MODEL: &str = "Original-source enclosed retained THC width allocation: authenticated original AO/retained/active prior plus one actual transported finite THC/preparation discrepancy, including restoration once. No provider or winner refit, no fresh rank family and no fabricated MO-fit diagnostics. Complete declared coefficient/orbital/preparation widths; positive remaining QPE rounded downward and costed at actual controls, with original lambda and scalar restoration retained. Earlier AO generation, physical orthonormality and accuracy, omitted sectors, synthesis and QPE validity are not certified. Full native source replay authenticates every candidate before cache reuse.";
/// Explicit scope of the allowance and cost model.
pub const MODEL: &str = "Original-source enclosed THC allocation: outward AO/active prior plus one finite THC/preparation operator discrepancy, including fitting and restoration once; positive remaining QPE rounded downward and used for native logical costs. Complete declared rank/width family only, not global nonlinear optimality. Earlier AO integral generation/screening, physical orthonormality, basis/physical accuracy, omitted sectors, synthesis and QPE validity are not certified. Cache reuse requires full native source replay.";

/// Every width candidate, including exhausted and unrepresentable costs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[cfg_attr(
    feature = "json-schema",
    schemars(rename = "ThcAllocationEnclosedCandidate")
)]
pub struct Candidate {
    /// Comparator, orbital and preparation widths.
    pub bits: [u32; 3],
    /// Inclusive actual integer preparation controls and probabilities.
    pub register: Register,
    /// Scalar, one-body and two-body discrepancy bounds before preparation.
    pub base_components_ha: [f64; 3],
    /// Outward pre-preparation total, including fitting once.
    pub base_operator_upper_ha: f64,
    /// Inclusive failure-identity energy endpoints.
    pub failure_identity_ha: [f64; 2],
    /// Preparation-only outward bound.
    pub preparation_upper_ha: f64,
    /// Outward base plus preparation discrepancy, counted once.
    pub operator_norm_upper_ha: f64,
    /// Outward prior plus total operator discrepancy used for allocation.
    pub non_qpe_bound: f64,
    /// Downward-rounded remaining allowance, absent when exhausted.
    pub qpe_precision: Option<f64>,
    /// Coupled counts or an explicit unsuccessful outcome.
    pub outcome: Outcome,
}

/// Actual rank-specific fit and restoration, with complete ordered widths.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[cfg_attr(
    feature = "json-schema",
    schemars(rename = "ThcAllocationEnclosedRank")
)]
pub struct Rank {
    /// Actual number of retained leaves.
    pub rank: usize,
    /// Actual ideal normalization, unchanged across widths.
    pub lambda_ha: f64,
    /// Actual electronic restoration before separate common/core constants.
    pub electronic_offset_ha: f64,
    /// Actual `(electronic + common) + reference`, with rounding enclosed.
    pub restored_total_ha: f64,
    /// Local stop and residual diagnostics for independently fitted ranks only.
    /// The replacement bound is descriptive, never an added allowance.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fit: Option<Fit>,
    /// Coefficient-major, orbital-major, preparation-major complete history.
    pub candidates: Vec<Candidate>,
    /// Best representable candidate within this rank, if any.
    pub selected: Option<usize>,
}

/// Local-fit diagnostics, not a global optimization certificate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[cfg_attr(feature = "json-schema", schemars(rename = "ThcAllocationEnclosedFit"))]
pub struct Fit {
    /// Native local termination reason.
    pub stop: String,
    /// Actual accepted nonlinear steps.
    pub accepted_steps: usize,
    /// Relative residual of the chosen objective.
    pub relative_residual: f64,
    /// Relative factor residual, also for integral objectives.
    pub factor_relative_residual: f64,
    /// Legacy point fit discrepancy; descriptive and not added again.
    pub replacement_bound_ha: f64,
}

/// Complete original-source allocation history for an ordinary enclosed job.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[cfg_attr(
    feature = "json-schema",
    schemars(rename = "ThcAllocationEnclosedInfo")
)]
pub struct Info {
    /// Public binding convention.
    pub method: String,
    /// Native width or rank/width selection convention.
    pub native_method: String,
    /// Allowance scope and remaining omissions.
    pub model: String,
    /// Actual explicit request, including an optional independent rank window.
    pub settings: Settings,
    /// Actual target-frame dimension.
    pub orbitals: usize,
    /// Original target-frame factor count, not a fitted proxy.
    pub reference_factors: usize,
    /// Outward earlier AO/active directional correction magnitudes.
    pub prior_correction_ha: [f64; 2],
    /// Maximum of the directional prior corrections.
    pub prior_bound_ha: f64,
    /// Separate electronic/core scalar of the reference model.
    pub reference_scalar_ha: f64,
    /// Separate nuclear/common scalar.
    pub common_scalar_ha: f64,
    /// Explicit fitting controls only for independently searched rank families.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fit: Option<FitSettings>,
    /// One fixed fit or all independently fitted ranks, without pruning.
    pub ranks: Vec<Rank>,
    /// Global rank/width indices; absence explicitly means no feasible winner.
    pub selected: Option<(usize, usize)>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn result_controls_accept_additions_while_requests_remain_strict() {
        let input = serde_json::json!({"algorithm_target_ha":0.02,"coefficient_bits":[1,64],
            "rotation_bits":[3,64],"preparation_bits":[3,64],"rank_window":[2,3]});
        let request: Spec = serde_json::from_value(input.clone()).unwrap();
        let settings = Settings::from(request);
        let mut future = input;
        future["future"] = serde_json::json!(true);
        assert!(serde_json::from_value::<Spec>(future.clone()).is_err());
        assert_eq!(
            serde_json::from_value::<Settings>(future).unwrap(),
            settings
        );
        assert_eq!(
            serde_json::from_str::<Settings>(&serde_json::to_string(&settings).unwrap()).unwrap(),
            settings
        );
    }
}
