//! Complete factory optimization records. Additive readers do not validate
//! numerical consistency: replay requires trusted workload and model controls.
use super::parallel_factory::Resources;
use serde::{Deserialize, Serialize};

/// Explicit finite family for an additional physical workflow scenario.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[cfg_attr(feature = "json-schema", schemars(rename = "FactoryOptimizationSpec"))]
#[serde(deny_unknown_fields)]
pub struct Spec {
    /// Inclusive factory-count interval within 1–4.
    pub factories: [u32; 2],
    /// Inclusive level interval within 1–8; upper endpoint is the model ceiling.
    pub levels: [u32; 2],
    /// Inclusive odd-distance endpoints within 3–255; upper is the model ceiling.
    pub distances: [u32; 2],
    /// Primary objective, explicitly requested.
    pub objective: Objective,
    /// Optional exact physical-qubit cap.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_qubits: Option<u64>,
    /// Optional upper-expectation cap in seconds, not a deadline.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_expected_seconds: Option<f64>,
    /// Optional model controls; canonicalization materializes every default.
    #[serde(default)]
    pub model: Model,
}

/// Native noise/schedule inputs; absent values use the existing native defaults.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Model {
    /// Raw independent state-error probability.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub injection_error: Option<f64>,
    /// Modeled failure target.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_failure: Option<f64>,
    /// Consumption time per Toffoli in d-cycle steps.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub toffoli_steps: Option<u32>,
    /// Physical operation error rate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error_rate: Option<f64>,
    /// Syndrome-extraction cycle duration in seconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cycle_seconds: Option<f64>,
    /// Surface-code threshold.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub threshold: Option<f64>,
    /// Surface-code logical-error prefactor.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefactor: Option<f64>,
}

/// Primary objective; the other cost and declared coordinates break ties.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[cfg_attr(
    feature = "json-schema",
    schemars(rename = "FactoryOptimizationObjective")
)]
#[serde(rename_all = "snake_case")]
pub enum Objective {
    /// Exact total physical qubits.
    Qubits,
    /// Upper model expectation in seconds, not a deadline.
    ExpectedSeconds,
}

/// Complete resolved workload, noise law, schedule and declared search family.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[cfg_attr(
    feature = "json-schema",
    schemars(rename = "FactoryOptimizationControls")
)]
pub struct Controls {
    /// Actual logical data register.
    pub logical_qubits: u64,
    /// Actual four-state Toffoli consumptions.
    pub toffolis: u64,
    /// Independent raw-state error probability.
    pub injection_error: f64,
    /// Modeled failure target, not an energy-error bound.
    pub target_failure: f64,
    /// Native concatenation ceiling.
    pub max_levels: u32,
    /// Native odd common-distance ceiling.
    pub max_distance: u32,
    /// Consumption time in d-cycle steps per Toffoli.
    pub toffoli_steps: u32,
    /// Physical operation error probability.
    pub error_rate: f64,
    /// Syndrome-extraction cycle duration in seconds.
    pub cycle_seconds: f64,
    /// Surface-code threshold.
    pub threshold: f64,
    /// Surface-code logical-error prefactor.
    pub prefactor: f64,
    /// Inclusive independent-factory window, within 1–4.
    pub factories: [u32; 2],
    /// Inclusive concatenation-level window, within the native ceiling.
    pub levels: [u32; 2],
    /// Inclusive odd common-distance endpoints, within the native ceiling.
    pub distances: [u32; 2],
    /// Primary selection objective.
    pub objective: Objective,
    /// Inclusive integer physical-qubit cap; absence means no cap.
    pub max_qubits: Option<u64>,
    /// Inclusive upper-expectation cap in seconds, not a deadline.
    pub max_expected_seconds: Option<f64>,
}

/// Costs exist only when the native failure target is met.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[cfg_attr(
    feature = "json-schema",
    schemars(rename = "FactoryOptimizationOutcome")
)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum Outcome {
    /// Meets the modeled failure target and all optional caps.
    Feasible {
        /// Actual physical counts and complete preparation profiles.
        resources: Resources,
    },
    /// Meets the modeled failure target but exceeds a requested resource cap.
    Limited {
        /// Native resources are retained even for excluded candidates.
        resources: Resources,
        /// Whether the physical-qubit cap is exceeded.
        qubits: bool,
        /// Whether the upper expected-time cap is exceeded.
        expected_time: bool,
    },
    /// The device lies outside the below-threshold model domain.
    AboveThreshold,
    /// This level/distance fails the modeled failure target.
    FailureTarget,
}

/// One requested coordinate, even when zero work uses no active factories.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[cfg_attr(
    feature = "json-schema",
    schemars(rename = "FactoryOptimizationCandidate")
)]
pub struct Candidate {
    /// Requested independent factories.
    pub factories: u32,
    /// Requested concatenation level.
    pub level: u32,
    /// Requested common code distance.
    pub distance: u32,
    /// Actual feasibility/cap disposition and available costs.
    pub outcome: Outcome,
}

/// Complete native decision, not a hardware certificate or authenticated input.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[cfg_attr(feature = "json-schema", schemars(rename = "FactoryOptimizationInfo"))]
pub struct Info {
    /// Versioned optimization policy.
    pub method: String,
    /// Workload and controls actually used for this search.
    pub controls: Controls,
    /// Complete count/level/distance-major history.
    pub candidates: Vec<Candidate>,
    /// Feasible minimum; absent when the family is exhausted.
    pub selected: Option<usize>,
    /// First representatives of nondominated feasible qubit/time pairs.
    pub frontier: Vec<usize>,
    /// Expectation, numerical and physical scope, including omissions.
    pub convention: String,
}

#[cfg(test)]
mod tests;
