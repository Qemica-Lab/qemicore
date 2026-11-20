//! Bounded comparison provenance for native retained interaction families.
//! Wire types alone do not enable automatic jobs or validate cached calculations.
use super::{Candidate, FitObjective, Spec};
use crate::units::Energy;
use serde::{Deserialize, Serialize};

/// Cost-selection outcome, separate from the provider's replacement allowance.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[cfg_attr(
    feature = "json-schema",
    schemars(rename = "InteractionFamilyReportOutcome")
)]
#[serde(rename_all = "snake_case")]
pub enum Outcome {
    /// An allowance-satisfying candidate supplied the selected encoding row.
    Met,
    /// Costable candidates exist, but none meets the provider allowance.
    UnmetAllowance,
    /// No candidate has an eligible costable encoding under the active policy.
    /// No row is selected, even if unallocated reference rows carry costs.
    NoCostableEncoding,
}

/// Native logical encoding identifier; no arbitrary external cost model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub enum Encoding {
    /// Single factorization.
    #[serde(rename = "single-factorization")]
    SingleFactorization,
    /// Double factorization.
    #[serde(rename = "double-factorization")]
    DoubleFactorization,
    /// Tensor hypercontraction.
    #[serde(rename = "tensor-hypercontraction")]
    TensorHypercontraction,
}

/// Explicit opt-in union of enclosed searches, separate from provider allowance.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct AllocationPolicy {
    /// Requested searches in fixed SF, DF, transported-THC order.
    /// Unrequested reference rows cannot win; THC needs an actual THC provider.
    pub requested: [bool; 3],
    /// Each candidate also binds a preparation-aware joint decision.
    pub joint: bool,
}

/// Eligibility of an actual encoding row under the explicit allocation policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum AllocationEligibility {
    /// No allocation was requested for this row; it cannot win this search.
    Reference,
    /// The requested search selected a feasible, costable candidate.
    Feasible,
    /// The requested search has no feasible costable candidate; keep its history.
    Exhausted,
}

/// Logical decision inputs from one actually evaluated candidate encoding row.
/// Nested allocation/factory reports are bound by the candidate payload digest.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Row {
    /// Absent on legacy/fixed-control comparisons; never inferred from cost alone.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub allocation: Option<AllocationEligibility>,
    /// Native encoding in original report order.
    pub encoding: Encoding,
    /// Actual factor/leaf count used by this row.
    pub rank: usize,
    /// Retained eigenvectors for DF only.
    pub eigenvectors: Option<usize>,
    /// Actual normalization in the candidate's resource frame.
    pub lambda: f64,
    /// Total logical Toffolis, compared as an integer.
    pub toffolis: u64,
    /// Logical qubits, including encoded ancillas.
    pub logical_qubits: u64,
    /// Number of walk steps.
    pub steps: u64,
    /// Toffolis per step.
    pub toffolis_per_step: u64,
}

/// Local optimizer termination is not provider-allowance success.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[cfg_attr(
    feature = "json-schema",
    schemars(rename = "InteractionFamilyReportStop")
)]
#[serde(rename_all = "snake_case")]
pub enum Stop {
    /// Relative local residual target reached.
    ResidualTarget,
    /// Projected gradient small, possibly at a poor stationary point.
    Stationary,
    /// Accepted-iteration ceiling reached.
    IterationLimit,
    /// No admissible decreasing step survived backtracking.
    LineSearchStalled,
}

/// Fixed-size summary of the actual local fit; full diagnostics are digest-bound.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[cfg_attr(
    feature = "json-schema",
    schemars(rename = "InteractionFamilyReportFit")
)]
#[serde(deny_unknown_fields)]
pub struct Fit {
    /// Local objective, independent of the family logical-cost objective.
    pub objective: FitObjective,
    /// Measured termination reason.
    pub stop: Stop,
    /// Accepted local steps.
    pub accepted_steps: usize,
    /// Relative objective residual.
    pub relative_residual: f64,
    /// Factor-space residual, also for integral-objective fits.
    pub factor_relative_residual: f64,
    /// Final tangent-gradient norm.
    pub gradient_norm: f64,
    /// Final product-metric minimum/maximum eigenvalue ratio.
    pub metric_ratio: f64,
}

/// One completed evaluation; failed calculations are errors, not history entries.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[cfg_attr(
    feature = "json-schema",
    schemars(rename = "InteractionFamilyReportEvaluation")
)]
#[serde(deny_unknown_fields)]
pub struct Evaluation {
    /// Fixed candidate controls, with order supplied by the containing vector.
    pub candidate: Candidate,
    /// Native fixed-normal-ordered-h bound in the shared canonical source frame.
    pub replacement_bound_ha: Energy,
    /// Whether this provider meets its own allowance, even when uncostable.
    pub provider_met: bool,
    /// Local THC diagnostics; absent for spectral candidates.
    pub fit: Option<Fit>,
    /// Actual retained spectral eigenvector count; absent for THC candidates.
    pub spectral_eigenvectors: Option<usize>,
    /// Ordered AO retained-factor identity.
    pub retained_hash: String,
    /// Actual full SCF reference-frame identity used by resource preparation.
    pub resource_frame_hash: String,
    /// Actual full/active target-factor identity.
    pub resource_factors_hash: String,
    /// Complete deterministic calculation payload, not elapsed time/cache flags.
    pub payload_hash: String,
    /// Every available native row, in actual report order; at most three.
    pub rows: Vec<Row>,
    /// Best row within this candidate, absent when uncostable.
    pub best_row: Option<usize>,
}

/// Full canonical source frame; no overlap direction may be projected away.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[cfg_attr(
    feature = "json-schema",
    schemars(rename = "InteractionFamilyReportFrame")
)]
#[serde(deny_unknown_fields)]
pub struct Frame {
    /// Full spatial-orbital dimension.
    pub orbitals: usize,
    /// Requested native overlap eigenvalue cutoff.
    pub linear_dependency_threshold: f64,
    /// Checked identity tolerance, not an outward-rounded error bound.
    pub identity_tolerance: f64,
    /// Maximum deviation of Qᵀ S Q from identity.
    pub metric_residual: f64,
    /// Maximum deviation of inverse-map identities.
    pub inverse_residual: f64,
    /// Ordered Q identity.
    pub orthogonalizer_hash: String,
    /// Ordered inverse-map identity.
    pub inverse_map_hash: String,
}

/// Actual deterministic comparison outcome, not a complete physical-error budget.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Selection {
    /// Absent preserves the legacy cost-only comparison protocol.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub allocation: Option<AllocationPolicy>,
    /// Versioned native construction, comparison and digest protocol.
    pub method: String,
    /// Canonical ordered controls and explicitly named logical objective.
    pub request: Spec,
    /// Common full canonical source frame for provider replacement bounds.
    pub frame: Frame,
    /// Complete ordered candidate/row comparison history.
    pub candidates: Vec<Evaluation>,
    /// Index of the retained actual calculation result.
    pub selected_candidate: usize,
    /// Selected row in that candidate, absent when none is costable.
    pub selected_encoding: Option<usize>,
    /// Separate provider-allowance status of the selected candidate.
    pub provider_met: bool,
    /// Whether logical-cost selection met its contract.
    pub outcome: Outcome,
    /// Explicit source, SCF-root, correlation and physical-accuracy limitations.
    pub limitations: String,
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn legacy_rows_omit_eligibility_and_new_rows_round_trip_strictly() {
        let value = serde_json::json!({"encoding":"single-factorization","rank":2,"eigenvectors":null,
            "lambda":1.,"toffolis":10,"logical_qubits":5,"steps":2,"toffolis_per_step":5});
        let mut row: Row = serde_json::from_value(value.clone()).unwrap();
        assert_eq!(serde_json::to_value(&row).unwrap(), value);
        for eligibility in [
            AllocationEligibility::Reference,
            AllocationEligibility::Feasible,
            AllocationEligibility::Exhausted,
        ] {
            row.allocation = Some(eligibility);
            assert_eq!(
                serde_json::from_value::<Row>(serde_json::to_value(&row).unwrap()).unwrap(),
                row
            );
        }
        let mut bad = value;
        bad["allocation"] = serde_json::json!("unknown");
        assert!(serde_json::from_value::<Row>(bad).is_err());
    }
    #[test]
    fn unavailable_joint_family_is_additive_and_distinct_from_exhaustion() {
        use crate::schema::joint_allocation::FamilyDecision;
        let old = serde_json::json!({"representation":"thc","candidate":null,"rank_index":null,"counts":null});
        let mut family: FamilyDecision = serde_json::from_value(old.clone()).unwrap();
        assert!(!family.unavailable);
        assert_eq!(serde_json::to_value(&family).unwrap(), old);
        family.unavailable = true;
        let wire = serde_json::to_value(&family).unwrap();
        assert_eq!(wire["unavailable"], true);
        assert_eq!(
            serde_json::from_value::<FamilyDecision>(wire).unwrap(),
            family
        );
    }
}
